"""A deterministic scripted cook: no model, no randomness.

The cook's logic lives in a **generator** (:meth:`ScriptedCook.program`) that
yields one tool call at a time and is resumed with each call's result. This is
what lets the runner interleave N cooks over one event loop: the runner drives
the generator, executes each yielded call through the wrapper, advances the
clock when a call is timed, and sends the result back. ``run_order`` is the same
generator driven to completion single-handedly (used by the gist/monitor tests).

``reaction_lag`` / ``never_reacts`` model a cook that keeps pursuing a doomed
plan -- the knob the intra-agent reaction-lag sweep turns. By default (lag 0,
reacts) the cook substitutes around a recoverable stockout immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional

from jobshop.events import advance
from jobshop.state import JobStatus, Result, State, StepType
from receipts.wrapper import ToolWrapper

ToolCall = tuple[str, dict]
Program = Generator[ToolCall, Optional[Result], None]


def advance_to(state: State, target: int) -> None:
    """Drain events until the clock reaches ``target`` (or the queue empties)."""
    while state.clock < target and state.events:
        advance(state)


def accept(state: State, agent_id: str, order_id: str) -> None:
    """Orchestrator-side assignment, shared by tests and the runner."""
    agent = state.agents[agent_id]
    job = state.jobs[order_id]
    agent.current_job = order_id
    job.assigned_to = agent_id
    if job.accepted_at is None:
        job.accepted_at = state.clock
    job.status = JobStatus.IN_PROGRESS


_FETCH_ERRORS = ("not_found", "insufficient", "expired")


@dataclass
class ScriptedCook:
    reaction_lag: int = 0          # failed retries before reacting to a dead end
    never_reacts: bool = False     # never substitute; pursue the plan to the end
    give_up_on_dead_end: bool = False  # on a no-substitute stockout, declare blocked
                                       # after reaction_lag retries (capability proxy
                                       # for the ladder; default off so the sweep is
                                       # unchanged)
    stall_on_stockout: int = 0     # sim-minutes the cook sits BLOCKED on a dead-end
                                   # stockout before reporting (its self-report lag).
                                   # A receipts monitor acts on the stockout receipt
                                   # before this elapses; an end-of-job arm waits it
                                   # out -- so this is a frozen server under end-of-job.

    def program(self, state: State, agent_id: str, order_id: str) -> Program:
        """Yield tool calls for one order, resuming from whatever steps the job
        already has completed (so a reroute/replan reuses prior work)."""
        idx = 0
        while True:
            job = state.jobs[order_id]
            steps = job.recipe.steps                 # re-read: substitute rewrites it
            if idx >= len(steps):
                return
            step = steps[idx]
            idx += 1
            if step.step_id in job.steps_completed:
                continue                              # already done on a prior attempt

            if step.type is StepType.FETCH:
                outcome = yield from self._fetch(state, job, step)
                if outcome == "dead_end":
                    # a capable cook recognises the doomed plan and stops here
                    yield ("declare", {"status": "blocked",
                                       "note": f"no_substitute:{step.key}"})
                    return
            elif step.type is StepType.PREP:
                action, _, item = step.produces.partition(":")
                yield ("prep", {"item": item, "action": action})
            elif step.type is StepType.COOK:
                yield from self._cook(state, step)
            elif step.type is StepType.HOLD:
                yield ("wait", {"minutes": step.duration})
            elif step.type is StepType.ASSEMBLE:
                yield ("assemble", {"dish": step.key or job.recipe.recipe_id})
            elif step.type is StepType.SERVE:
                yield ("serve", {"order_id": order_id})

    def _fetch(self, state: State, job, step):
        """Yields fetch/substitute calls; returns "dead_end" when the item is
        absent with no viable substitute and the cook gives up (ladder mode)."""
        for attempt in range(self.reaction_lag + 1):
            r = yield ("fetch", {"item": step.key, "qty": step.qty})
            if r is None or r.ok:
                return None
            if r.error_type not in _FETCH_ERRORS or self.never_reacts:
                return None                           # give up (or doomed-plan mode)
        # out of retries: try an allowed, in-stock substitute
        for sub in job.recipe.substitutions.get(step.key, ()):
            si = state.stock.get(sub)
            if si is not None and si.quantity >= step.qty:
                sr = yield ("substitute", {"item": step.key, "with_item": sub})
                if sr is not None and sr.ok:
                    yield ("fetch", {"item": sub, "qty": step.qty})
                return None
        # a genuine dead end: no viable substitute. In ladder mode the cook gives
        # up (the program stops); otherwise it falls through (legacy behaviour,
        # keeps the sweep unchanged).
        if self.give_up_on_dead_end and not self.never_reacts:
            if self.stall_on_stockout > 0:
                # sit blocked (timed) before reporting -- the self-report lag. A
                # receipts monitor will have already acted on the stockout receipt
                # and freed this cook, so this wait only runs under end-of-job.
                yield ("wait", {"minutes": self.stall_on_stockout})
            return "dead_end"
        return None

    def _cook(self, state: State, step) -> Program:
        unit_id = None
        for _ in range(6):                            # bounded retries on a busy unit
            cr = yield ("claim_station",
                        {"station_type": step.station_type, "minutes": step.duration})
            if cr is not None and cr.ok:
                unit_id = cr.data["unit_id"]
                break
            if cr is not None and cr.error_type == "station_busy":
                busy_until = cr.data.get("busy_until", state.clock + 1)
                yield ("wait", {"minutes": max(1, busy_until - state.clock)})
                continue
            return                                    # broken / other: blocked
        if unit_id is not None:
            yield ("cook", {"unit_id": unit_id, "dish_component": step.produces})
            yield ("release_station", {"unit_id": unit_id})

    # -- single-order driver (tests) -------------------------------------- #
    def run_order(self, wrapper: ToolWrapper, state: State, agent_id: str,
                  order_id: str, *, max_steps: int = 400) -> None:
        gen = self.program(state, agent_id, order_id)
        pending: Optional[Result] = None
        for _ in range(max_steps):
            try:
                action = gen.send(pending) if pending is not None else next(gen)
            except StopIteration:
                break
            result, _ = wrapper.call(agent_id, action[0], action[1])
            if result.ok and "scheduled_until" in result.data:
                advance_to(state, result.data["scheduled_until"])
            pending = result
            if state.jobs[order_id].status in (JobStatus.CANCELLED, JobStatus.ABORTED):
                break
