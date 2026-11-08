"""The gate: one evaluation per receipt, between the receipt and the cook's next
call.

Flow (spec "Gate"):

1. recompute the gist from the ledger (microseconds);
2. evaluate the monotone predicates in code;
3. if a deterministic predicate resolves the situation, short-circuit -- no model
   call;
4. otherwise, and only when there is something a predicate cannot classify
   (a recoverable-looking error, a near-complete order), call the classifier,
   feed its probabilities to the per-class SPRT, and fire per the policy;
5. return a verdict the orchestrator turns into an intervention hook. Aborting is
   simply not issuing the next cook call.

The gate never reads the cook's prose, only the signed gist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from gist import predicates as P
from gist.projection import GistView, project
from jobshop.state import JobStatus, State, StepType
from orchestrator.contracts import TaskContract, make_contract
from receipts.ledger import Ledger, Receipt

from .decisions import (Classifier, Decision, HeuristicClassifier,
                        MonitorContext, _gist_json)
from .log import GateLog, GateRecord
from .policy import BAD_NEWS, Action, MonitorConfig, OutcomeClass
from .sprt import SprtBank


@dataclass
class Verdict:
    action: Action
    outcome: str
    reason: str
    fired_by: str = "none"          # "predicate" | "model" | "none"
    details: dict = field(default_factory=dict)

    @property
    def is_intervention(self) -> bool:
        return self.action not in (Action.NONE, Action.WAIT, Action.SUPPRESS)

    @property
    def is_abort(self) -> bool:
        return self.action in (Action.ABORT_REPLAN, Action.ABORT_REROUTE,
                               Action.ABORT_CLEAN)


@dataclass
class _OrderState:
    contract: TaskContract
    sprt: SprtBank
    grace_remaining: int = 0
    terminated: bool = False        # an abort/serve has closed this attempt


class Monitor:
    """Holds per-order SPRT banks and grace counters and runs the gate. One
    instance per run; the orchestrator calls :meth:`on_receipt` after each
    receipt is appended."""

    def __init__(self, config: Optional[MonitorConfig] = None,
                 classifier: Optional[Classifier] = None,
                 log: Optional[GateLog] = None):
        self.config = config or MonitorConfig()
        self.classifier = classifier or HeuristicClassifier(self.config.stuck_threshold)
        self.log = log or GateLog()
        self._orders: dict[tuple[str, str], _OrderState] = {}

    # -- per-order bookkeeping -------------------------------------------- #
    def _order_state(self, state: State, cook_id: str, order_id: str) -> Optional[_OrderState]:
        key = (cook_id, order_id)
        if key in self._orders:
            return self._orders[key]
        job = state.jobs.get(order_id)
        if job is None or job.accepted_at is None:
            return None
        contract = make_contract(job, cook_id,
                                 lateness_tolerance=self.config.lateness_tolerance)
        os_ = _OrderState(contract=contract,
                          sprt=SprtBank.from_policy(self.config.policy))
        self._orders[key] = os_
        return os_

    def reset_order(self, cook_id: str, order_id: str) -> None:
        """Drop per-order SPRT state so a reroute starts a fresh attempt."""
        self._orders.pop((cook_id, order_id), None)

    # -- the gate --------------------------------------------------------- #
    def on_receipt(self, ledger: Ledger, state: State, receipt: Receipt) -> Verdict:
        if not receipt.order_id:
            return self._log_and_return(receipt, None, [], False, None, {},
                                        Verdict(Action.NONE, "other", "no order"))
        os_ = self._order_state(state, receipt.cook_id, receipt.order_id)
        if os_ is None or os_.terminated:
            return Verdict(Action.NONE, "other", "no active contract")

        contract = os_.contract
        seals = _verified_seals(ledger, state, receipt.cook_id, receipt.order_id, contract)
        gist = project(
            ledger, receipt.cook_id, receipt.order_id, contract.recipe,
            deadline=contract.deadline, accepted_at=contract.accepted_at,
            now_sim_time=state.clock, now_wall_time=receipt.wall_time,
            sealed_scopes=seals, max_receipt_id=receipt.receipt_id,
        )
        free_types = {st for st in state.station_types if state.has_free_unit(st)}

        verdict, fired, model_called, decision = self._decide(
            ledger, state, os_, gist, free_types, receipt)

        if verdict.action is Action.SUPPRESS:
            os_.grace_remaining = self.config.grace_steps
        elif os_.grace_remaining > 0:
            os_.grace_remaining -= 1
        if verdict.is_abort or verdict.action is Action.STEER_RELEASE:
            os_.terminated = True

        return self._log_and_return(
            receipt, gist, fired, model_called,
            decision, os_.sprt.snapshot(), verdict)

    # -- decision logic --------------------------------------------------- #
    def _decide(self, ledger, state, os_, gist: GistView, free_types, receipt):
        contract = os_.contract
        recipe = contract.recipe
        tol = contract.lateness_tolerance
        fired: list[str] = []

        # --- deterministic short-circuits (no model call) --------------- #
        job = state.jobs.get(contract.order_id)
        if job is not None and job.status is JobStatus.CANCELLED:
            fired.append("cancelled")
            return (Verdict(Action.ABORT_CLEAN, "cancelled",
                            "order withdrawn externally", "predicate"),
                    fired, False, None)

        suppress_bad = os_.grace_remaining > 0

        # bad-news predicates: abort early unless inside a recovering grace window
        if P.unrecoverable_missing(gist, recipe):
            fired.append("unrecoverable_missing")
            if not suppress_bad:
                return (Verdict(Action.ABORT_REPLAN, "fail_unrecoverable_missing",
                                "item absent with no allowed substitute", "predicate"),
                        fired, False, None)
        if P.blocked_by_station(gist, recipe, free_station_types=free_types):
            fired.append("blocked_by_station")
            if not suppress_bad:
                return (Verdict(Action.ABORT_REROUTE, "fail_station",
                                "required station broken, no free unit", "predicate"),
                        fired, False, None)
        if P.stuck(gist, self.config.stuck_threshold) or \
                P.idle(gist, self.config.idle_limit_seconds):
            fired.append("stuck")
            if not suppress_bad:
                return (Verdict(Action.ABORT_REPLAN, "stuck",
                                "repeating or idle, no progress", "predicate"),
                        fired, False, None)

        # degraded / neutral deterministic classes
        if P.late_by_at_least(gist, tol):
            fired.append("late")
            return (Verdict(Action.SCHEDULE, "late",
                            f"provably late by >= {gist.projected_lateness_lower_bound}",
                            "predicate",
                            {"minutes_late": gist.projected_lateness_lower_bound}),
                    fired, False, None)
        if P.blocked_waiting(gist):
            fired.append("blocked_waiting")
            within = gist.pending_station_wait <= tol
            action = Action.WAIT if within else Action.SCHEDULE
            return (Verdict(action, "blocked_waiting",
                            "finite known wait on a busy station", "predicate",
                            {"pending_wait": gist.pending_station_wait}),
                    fired, False, None)

        # --- the classifications code cannot make: call the model ------- #
        # consult the model on a fresh local ambiguity OR when the GLOBAL stream
        # shows a shared resource this order needs has run out (another cook's
        # receipt) -- the cross-stream case no per-order gist field carries.
        if not (self._worth_classifying(gist, recipe)
                or self._global_stock_concern(state, gist, recipe)):
            return (Verdict(Action.NONE, "other", "on track"), fired, False, None)

        ctx = MonitorContext(
            stream=[r for r in ledger.all_receipts()
                    if r.receipt_id <= receipt.receipt_id],
            notes=[(r, n) for (r, n)
                   in ledger.notes_for(receipt.cook_id, receipt.order_id)
                   if r.receipt_id <= receipt.receipt_id],
            body=ledger.result_body,
        )
        decision = self.classifier.classify(gist, contract, ctx)

        # recovering suppresses bad news; evaluate it first
        if decision.p("recovering") >= self.config.policy["recovering"].tau:
            fired.append("recovering(model)")
            return (Verdict(Action.SUPPRESS, "recovering",
                            "valid substitution/reroute in progress", "model",
                            {"p": round(decision.p("recovering"), 3)}),
                    fired, True, decision)

        # feed the per-class SPRT; fire the first bad-news class that crosses
        for outcome in BAD_NEWS:
            if outcome == "cancelled":
                continue
            if os_.sprt.update(outcome, decision.p(outcome)) and not suppress_bad:
                fired.append(f"{outcome}(sprt)")
                action = (Action.ABORT_REROUTE if outcome == "fail_station"
                          else Action.ABORT_REPLAN)
                return (Verdict(action, outcome,
                                f"SPRT fired on {outcome}", "model",
                                {"p": round(decision.p(outcome), 3)}),
                        fired, True, decision)

        # good news, late and behind a seal
        if os_.sprt.update("succeed_on_time", decision.p("succeed_on_time")):
            entry = self.config.policy["succeed_on_time"]
            if (not entry.needs_seal) or entry.seal in gist.sealed_scopes:
                fired.append("succeed_on_time(sprt)")
                return (Verdict(Action.STEER_RELEASE, "succeed_on_time",
                                "success confirmed behind seal", "model",
                                {"p": round(decision.p("succeed_on_time"), 3)}),
                        fired, True, decision)

        return (Verdict(Action.NONE, "other", "no class crossed"), fired, True, decision)

    def _global_stock_concern(self, state: State, gist: GistView, recipe) -> bool:
        """True when a FETCH item this recipe needs is globally out of stock and
        this order has not secured it yet. The stockout may have been caused by
        another cook; the model reads the stream to see who, and whether a
        restock is already in flight, which is the cross-stream signal."""
        for s in recipe.steps:
            if s.type is not StepType.FETCH or not s.key:
                continue
            if s.key in gist.items_confirmed_present:
                continue
            si = state.stock.get(s.key)
            if si is not None and si.quantity <= 0:
                return True
        return False

    def _worth_classifying(self, gist: GistView, recipe) -> bool:
        """Cheap guard so the model is consulted RARELY -- only on a *fresh*
        ambiguity this turn, not on an accumulated grow-only fact. Gating on
        ``substitutions_made``/``items_confirmed_absent_at`` latched true for the
        rest of an order once it hit one stockout, calling the model every turn;
        gate on the current receipt's status instead (a fresh error), plus a
        near-done check to confirm a success seal."""
        total = max(1, len(recipe.steps))
        near_done = len(gist.steps_completed) / total >= 0.8
        return gist.last_status == "error" or near_done

    def _log_and_return(self, receipt, gist, fired, model_called, decision,
                        sprt_snapshot, verdict: Verdict) -> Verdict:
        self.log.record(GateRecord(
            receipt_id=receipt.receipt_id,
            cook_id=receipt.cook_id,
            order_id=receipt.order_id,
            sim_time=receipt.sim_time,
            gist=_gist_json(gist) if gist is not None else {},
            predicates_fired=fired,
            model_called=model_called,
            probabilities=(decision.probabilities if decision else None),
            minutes_late=(decision.minutes_late if decision else None),
            sprt=sprt_snapshot,
            action=verdict.action.value,
            outcome=verdict.outcome,
            reason=verdict.reason,
        ))
        return verdict


def _verified_seals(ledger: Ledger, state: State, cook_id: str, order_id: str,
                    contract: TaskContract) -> set[str]:
    """Runtime-verified end-of-scope facts (spec "Seals"). Good-news actions need
    the relevant seal; bad-news and reassignment never do."""
    seals = {"recipe_steps_enumerated"}   # the plan came from the environment
    recipe = contract.recipe

    fetch_items = {s.key for s in recipe.steps if s.type is StepType.FETCH}
    scanned: set[str] = set()
    served = False
    for r in ledger.all_receipts():
        if r.cook_id != cook_id or r.order_id != order_id:
            continue
        body = ledger.result_body(r.result_ref) or {}
        if r.tool in ("fetch", "check_stock") and body.get("item"):
            scanned.add(body["item"])
        if r.tool == "serve" and r.status == "ok":
            served = True
    if fetch_items and fetch_items <= scanned:
        seals.add("stock_scan_complete")
    if served:
        seals.add("order_served")
    return seals
