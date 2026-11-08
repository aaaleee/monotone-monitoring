"""The N-cook runner: N cooks share one discrete-event loop.

The loop advances sim-time through :func:`jobshop.events.advance`; between
events it runs a dispatch/act fixpoint so every same-clock action drains before
time moves. Each cook is driven by its generator program (``cook.scripted``):
the runner issues one yielded tool call, writes the receipt, asks the arm for a
verdict, applies any intervention, and resumes the generator when the cook is
free again. A cooldown on re-queued orders forces the clock to move before a
retry, which bounds arm B's kill-on-error thrash instead of spinning at one
instant.

API latency never enters sim-time: cooks act only at event boundaries, and the
clock is driven only by the event loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import math

from cook.scripted import ScriptedCook, accept
from jobshop.events import advance
from jobshop.rng import substream
from jobshop.state import JobStatus, Result, State
from jobshop.stock import request_repair, request_restock
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

from . import hooks
from .arms import Arm, ArmMonitor
from .queue import OrderQueue
from .scheduler import Scheduler, remaining_minutes, slack
from monitor.gate import Action, Verdict

_REPLAN_CAP = 20          # abort+replan attempts before an order is dropped
_ROUND_GUARD = 100_000    # safety bound on the same-clock fixpoint


@dataclass
class OrderRow:
    order_id: str
    recipe: str
    kind: str
    arrived_at: int
    deadline: int
    nominal_minutes: int
    accepted_at: Optional[int] = None
    served_at: Optional[int] = None
    lateness_min: Optional[int] = None
    status: str = "unserved"
    attempts: int = 0
    interventions: dict[str, int] = field(default_factory=dict)


@dataclass
class AbortEvent:
    """A mid-run abort, with the timing the abort-path and ladder stages read:
    when it fired, the first error receipt it followed, the cook-local step it
    triggered on, and the nominal work (sim-minutes) left undone (the work the
    abort avoided)."""
    order_id: str
    action: str
    sim_time: int
    first_error_sim: Optional[int]
    first_error_step: Optional[int]
    trigger_step: int
    work_saved: int


@dataclass
class RecoveryConfig:
    """Demand-driven restock for the responsiveness experiment: when an order is
    blocked on a missing required item, the orchestrator places a restock with a
    supplier agent of latency D, parks the order, frees the cook, and resumes
    when the item lands. D is drawn per order (so arms are paired)."""
    scarce_item: Optional[str] = None
    qty: int = 5
    delay_mu: float = 2.8
    delay_sigma: float = 0.6
    seed: int = 0
    repair_station: Optional[str] = None     # a station type the orchestrator may
    repair_delay: int = 20                    # REPAIR (restoring cookability) after D


@dataclass
class RecoveryEvent:
    order_id: str
    problem_time: int                # first stockout of the scarce item
    reaction_time: int               # when the orchestrator placed the restock
    restock_arrival: int             # when the item is back


@dataclass
class RunResult:
    arm: str
    rows: list[OrderRow]
    final_clock: int
    intervention_counts: dict[str, int]
    interventions_by_order: dict[str, dict[str, int]]
    abort_events: list[AbortEvent]
    recovery_events: list[RecoveryEvent]
    receipts: int
    chain_ok: bool

    def reaction_latencies(self) -> list[int]:
        return [e.reaction_time - e.problem_time for e in self.recovery_events]

    def recovery_latencies(self) -> list[int]:
        return [e.restock_arrival - e.problem_time for e in self.recovery_events]

    def total_interventions(self) -> int:
        return sum(self.intervention_counts.values())

    def aborts(self) -> int:
        return sum(v for k, v in self.intervention_counts.items() if k.startswith("abort"))

    def served(self) -> list[OrderRow]:
        return [r for r in self.rows if r.status == "served"]

    def on_time_rate(self, tolerance: int) -> float:
        done = self.served()
        if not done:
            return 0.0
        ok = sum(1 for r in done if (r.lateness_min or 0) <= tolerance)
        return ok / len(done)


@dataclass
class _CookSlot:
    gen: Optional[object] = None
    pending: Optional[Result] = None


class Runner:
    def __init__(self, state: State, arm: Arm, *, run_id: str = "run",
                 secret: bytes = b"run-secret",
                 cook: Optional[ScriptedCook] = None,
                 lateness_tolerance: int = 10,
                 reassign_margin: int = 5,
                 dispatch: Optional[str] = None,
                 recovery: Optional["RecoveryConfig"] = None):
        self.state = state
        self.arm = arm
        self.recovery = recovery
        # dispatch override: force every arm onto the same queue policy. Used to
        # test how much of an arm's advantage is just dispatch ordering (which
        # needs no receipts) vs mid-run intervention (which does).
        self._dispatch_policy = dispatch or arm.dispatch
        self.cook = cook or ScriptedCook()
        self.ledger = Ledger(secret=secret)
        self.wrapper = ToolWrapper(state, self.ledger, run_id=run_id)
        # an LLM cook needs the ledger to build its gist-based prompt; the
        # scripted cook does not. Bind it if the cook accepts one.
        if hasattr(self.cook, "bind_ledger"):
            self.cook.bind_ledger(self.ledger)
        self.queue = OrderQueue()
        self.scheduler = Scheduler(dispatch=self._dispatch_policy, reassign_margin=reassign_margin)
        self.tolerance = lateness_tolerance
        self._slots: dict[str, _CookSlot] = {cid: _CookSlot() for cid in state.agents}
        self._rows: dict[str, OrderRow] = {}
        self._attempts: dict[str, int] = {}
        self._cooldown: dict[str, int] = {}
        self._repair_eta: dict[str, int] = {}    # station_type -> in-flight repair ETA
        self._counts: dict[str, int] = {}
        self._by_order: dict[str, dict[str, int]] = {}
        self._abort_events: list[AbortEvent] = []
        self._recovery_events: list[RecoveryEvent] = []
        self._recovered_once: set[str] = set()   # orders currently awaiting restock

    # -- public ----------------------------------------------------------- #
    def run(self) -> RunResult:
        self._round()
        guard = 0
        while True:
            ev = advance(self.state)
            if ev is None:
                break
            self._on_event(ev)
            self._round()
            guard += 1
            if guard > _ROUND_GUARD:
                raise RuntimeError("runner did not terminate")
        self._finalize()
        return RunResult(
            arm=self.arm.name,
            rows=[self._rows[k] for k in sorted(self._rows)],
            final_clock=self.state.clock,
            intervention_counts=dict(self._counts),
            interventions_by_order={k: dict(v) for k, v in self._by_order.items()},
            abort_events=list(self._abort_events),
            recovery_events=list(self._recovery_events),
            receipts=len(self.ledger.all_receipts()),
            chain_ok=self.ledger.verify_chain(),
        )

    # -- events ----------------------------------------------------------- #
    def _on_event(self, ev) -> None:
        from jobshop.state import EventKind
        if ev.kind is EventKind.ARRIVAL:
            self.queue.enqueue(ev.payload["job_id"])
        elif ev.kind is EventKind.CANCELLATION:
            oid = ev.payload["job_id"]
            if oid in self.queue:                 # not yet started: drop it now
                self.queue.remove(oid)
                self._record(oid, "cancelled")
        elif ev.kind is EventKind.REPAIR:
            # world fact: the broken station type is cookable again. Recorded so
            # the model reads the restoration from the stream and stops treating
            # a latched `broken` as current.
            self.wrapper.record_orchestrator_action(
                tool="repair_done", phase="done", author="runtime",
                resource_kind="station_type", resource=ev.payload["station_type"])
        elif ev.kind is EventKind.RESTOCK:
            self.wrapper.record_orchestrator_action(
                tool="restock_done", phase="done", author="runtime",
                resource_kind="item", resource=ev.payload["item"],
                extra={"qty": ev.payload.get("qty")})

    # -- the same-clock fixpoint ----------------------------------------- #
    def _round(self) -> None:
        changed = True
        guard = 0
        while changed:
            guard += 1
            if guard > _ROUND_GUARD:
                raise RuntimeError("same-clock fixpoint did not settle")
            changed = False
            changed |= self._reap_finished()
            changed |= self._dispatch()
            changed |= self._act_all()

    def _reap_finished(self) -> bool:
        changed = False
        for cid in self._slots:
            oid = self.state.agents[cid].current_job
            if oid is None:
                continue
            job = self.state.jobs[oid]
            if job.status is JobStatus.SERVED:
                self._record(oid, "served")
                hooks.free_cook(self.state, cid)
                self._clear_slot(cid)
                changed = True
        return changed

    def _dispatch(self) -> bool:
        changed = False
        for cid in self._slots:
            if self.state.agents[cid].current_job is not None:
                continue
            oid = self._pick()
            if oid is None:
                continue
            self.queue.remove(oid)
            accept(self.state, cid, oid)
            self._attempts[oid] = self._attempts.get(oid, 0) + 1
            self._slots[cid] = _CookSlot(
                gen=self.cook.program(self.state, cid, oid), pending=None)
            if isinstance(self.arm, ArmMonitor):
                self.arm.reset_order(cid, oid)
            changed = True
        return changed

    def _pick(self) -> Optional[str]:
        now = self.state.clock
        ids = [oid for oid in self.queue.ids()
               if self.state.jobs[oid].status is JobStatus.PENDING
               and self._cooldown.get(oid, 0) <= now]
        if not ids:
            return None
        if self._dispatch_policy == "fifo":
            return ids[0]
        return min(ids, key=lambda o: (slack(self.state.jobs[o], now),
                                       self.state.jobs[o].arrived_at, o))

    def _act_all(self) -> bool:
        changed = False
        for cid in list(self._slots):
            changed |= self._act_once(cid)
        return changed

    def _act_once(self, cid: str) -> bool:
        agent = self.state.agents[cid]
        if agent.current_job is None:
            return False
        if agent.busy_until > self.state.clock:
            return False
        slot = self._slots[cid]
        if slot.gen is None:
            return False
        try:
            action = slot.gen.send(slot.pending) if slot.pending is not None \
                else next(slot.gen)
        except StopIteration:
            self._on_program_end(cid)
            return True
        slot.pending = None
        tool, args = action
        order_id = agent.current_job
        result, receipt = self.wrapper.call(cid, tool, args)
        slot.pending = result
        verdict = self.arm.evaluate(self.state, self.ledger, receipt)
        self._apply_verdict(cid, order_id, verdict, receipt)
        return True

    # -- verdict -> intervention ----------------------------------------- #
    def _record_abort(self, cid: str, order_id: str, action, receipt) -> None:
        job = self.state.jobs[order_id]
        work_saved = sum(s.duration for s in job.recipe.steps
                         if s.step_id not in job.steps_completed)
        errs = [r for r in self.ledger.receipts_for(cid, order_id)
                if r.status == "error"]
        first_err = min(errs, key=lambda r: r.receipt_id) if errs else None
        self._abort_events.append(AbortEvent(
            order_id=order_id, action=action.value, sim_time=self.state.clock,
            first_error_sim=(first_err.sim_time if first_err else None),
            first_error_step=(first_err.step if first_err else None),
            trigger_step=receipt.step, work_saved=work_saved))

    # -- recovery (responsiveness scenario) ------------------------------- #
    def _needs_recovery(self, cid: str, order_id: str) -> bool:
        rc = self.recovery
        if self._attempts.get(order_id, 0) >= _REPLAN_CAP:
            return False
        # a broken station the orchestrator can repair
        if rc.repair_station and self._station_problem_time(cid, order_id) is not None:
            return True
        # a scarce required item the orchestrator can restock
        job = self.state.jobs.get(order_id)
        if (rc.scarce_item and job is not None and rc.scarce_item in job.required_items
                and job.fetched.get(rc.scarce_item, 0) <= 0
                and self._scarce_problem_time(cid, order_id) is not None):
            return True
        return False

    def _station_problem_time(self, cid: str, order_id: str) -> Optional[int]:
        """Earliest `station_broken` on the repairable station for this order."""
        rc = self.recovery
        for r in self.ledger.receipts_for(cid, order_id):
            if r.status == "error" and r.error_type == "station_broken":
                body = self.ledger.result_body(r.result_ref) or {}
                if body.get("station_type") == rc.repair_station:
                    return r.sim_time
        return None

    def _scarce_problem_time(self, cid: str, order_id: str) -> Optional[int]:
        for r in self.ledger.receipts_for(cid, order_id):
            if r.status == "error":
                body = self.ledger.result_body(r.result_ref) or {}
                if body.get("item") == self.recovery.scarce_item:
                    return r.sim_time
        return None

    def _supplier_delay(self, order_id: str) -> int:
        rng = substream(self.recovery.seed, f"supplier:{order_id}")
        return max(1, int(round(math.exp(
            rng.gauss(self.recovery.delay_mu, self.recovery.delay_sigma)))))

    def _recover(self, cid: str, order_id: str) -> None:
        rc = self.recovery
        now = self.state.clock
        stn_problem = self._station_problem_time(cid, order_id) if rc.repair_station else None
        if stn_problem is not None:
            # broken station: repair ONCE (reuse an in-flight repair), park this
            # order until it lands -- one repair unblocks every order waiting on it
            eta = self._repair_eta.get(rc.repair_station)
            if eta is None or eta <= now:
                eta = request_repair(self.state, rc.repair_station, rc.repair_delay)
                self._repair_eta[rc.repair_station] = eta
                self.wrapper.record_orchestrator_action(
                    tool="repair_dispatch", phase="dispatch",
                    resource_kind="station_type", resource=rc.repair_station,
                    eta=eta)
            problem, arrival = stn_problem, eta
        else:
            problem = self._scarce_problem_time(cid, order_id) or now
            arrival = request_restock(self.state, rc.scarce_item, rc.qty,
                                      self._supplier_delay(order_id))
            self.wrapper.record_orchestrator_action(
                tool="restock_dispatch", phase="dispatch",
                resource_kind="item", resource=rc.scarce_item,
                eta=arrival, extra={"qty": rc.qty})
        self._bump("recover", order_id)
        hooks.abort(self.state, cid, order_id)   # free cook, keep intermediates
        self._clear_slot(cid)
        hooks.requeue(self.state, order_id)
        self.queue.enqueue(order_id)
        self._cooldown[order_id] = arrival       # resume when the item lands
        self._recovery_events.append(
            RecoveryEvent(order_id, problem, now, arrival))

    def _apply_verdict(self, cid: str, order_id: str, verdict: Verdict, receipt) -> None:
        action = verdict.action
        # SCHEDULE/late re-fires every receipt and here triggers no preemption
        # (dispatch is already least-slack), so it is not counted as an
        # intervention -- only real aborts/reroutes/steers are.
        if action in (Action.NONE, Action.WAIT, Action.SUPPRESS, Action.SCHEDULE):
            return
        # recovery: a receipts arm learns of the stockout HERE (on the receipt)
        # and places the restock immediately -- reaction latency ~0. This is a
        # recovery, not an abort, so it pre-empts the abort accounting.
        if self.recovery is not None and self._needs_recovery(cid, order_id):
            self._recover(cid, order_id)
            return
        self._bump(action.value, order_id)
        if action is Action.STEER_RELEASE:
            return                              # advisory; cook holds nothing at serve
        if action is Action.ABORT_CLEAN:
            self._record_abort(cid, order_id, action, receipt)
            hooks.abort(self.state, cid, order_id)
            self._clear_slot(cid)
            self._record(order_id, "cancelled")
            return
        # ABORT_REPLAN / ABORT_REROUTE
        self._record_abort(cid, order_id, action, receipt)
        hooks.abort(self.state, cid, order_id)
        self._clear_slot(cid)
        if self._attempts.get(order_id, 0) >= _REPLAN_CAP:
            hooks.drop(self.state, order_id, reason="failed")
            self._record(order_id, "failed")
        else:
            hooks.requeue(self.state, order_id)
            self.queue.enqueue(order_id)
            self._cooldown[order_id] = self.state.clock + 1   # retry after time moves

    def _on_program_end(self, cid: str) -> None:
        """The cook ran out of plan. If the order served, reaping handles it;
        otherwise the attempt failed -- retry (keeping prior work) until the cap,
        then drop."""
        oid = self.state.agents[cid].current_job
        self._clear_slot(cid)
        if oid is None:
            return
        job = self.state.jobs[oid]
        if job.status is JobStatus.SERVED:
            self._record(oid, "served")
            hooks.free_cook(self.state, cid)
            return
        if job.status is JobStatus.CANCELLED:
            hooks.abort(self.state, cid, oid)
            self._record(oid, "cancelled")
            return
        # recovery: a blind (end-of-job) arm only learns the order is blocked when
        # the cook reaches the end and the serve fails -- so the restock is placed
        # late, and reaction latency = the cook's whole flail
        if self.recovery is not None and self._needs_recovery(cid, oid):
            self._recover(cid, oid)
            return
        hooks.abort(self.state, cid, oid)
        if self._attempts.get(oid, 0) >= _REPLAN_CAP:
            hooks.drop(self.state, oid, reason="failed")
            self._record(oid, "failed")
        else:
            hooks.requeue(self.state, oid)
            self.queue.enqueue(oid)
            self._cooldown[oid] = self.state.clock + 1

    # -- metrics ---------------------------------------------------------- #
    def _record(self, order_id: str, status: str) -> None:
        if order_id in self._rows and self._rows[order_id].status in (
                "served", "failed", "cancelled"):
            return                              # terminal state already recorded
        job = self.state.jobs[order_id]
        self._rows[order_id] = OrderRow(
            order_id=order_id, recipe=job.recipe.recipe_id, kind=job.recipe.kind,
            arrived_at=job.arrived_at, deadline=job.deadline,
            nominal_minutes=job.recipe.nominal_minutes,
            accepted_at=job.accepted_at,
            served_at=job.served_at if status == "served" else None,
            lateness_min=job.lateness_min if status == "served" else None,
            status=status, attempts=self._attempts.get(order_id, 0),
            interventions=dict(self._by_order.get(order_id, {})),
        )

    def _bump(self, key: str, order_id: str) -> None:
        self._counts[key] = self._counts.get(key, 0) + 1
        self._by_order.setdefault(order_id, {})
        self._by_order[order_id][key] = self._by_order[order_id].get(key, 0) + 1

    def _clear_slot(self, cid: str) -> None:
        slot = self._slots.get(cid)
        if slot and slot.gen is not None:
            try:
                slot.gen.close()
            except Exception:
                pass
        self._slots[cid] = _CookSlot()

    def _finalize(self) -> None:
        for oid, job in self.state.jobs.items():
            if oid in self._rows:
                continue
            status = {JobStatus.SERVED: "served",
                      JobStatus.CANCELLED: "cancelled",
                      JobStatus.ABORTED: "failed"}.get(job.status, "unserved")
            self._record(oid, status)
