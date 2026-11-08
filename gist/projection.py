"""ledger -> gist, a pure function.

Reads the signed receipts for one cook+order (and, for global facts like a
broken station, every cook's receipts) plus the referenced result bodies, and
derives a :class:`GistView` whose every field is monotone as the run continues.
Structural facts about the assignment -- the recipe's step list, the deadline,
the accept time -- come from the task contract, not from any model text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from jobshop.state import Recipe, StepType
from receipts.ledger import Ledger, Receipt


@dataclass
class GistView:
    cook_id: str
    order_id: str
    steps_taken: int = 0
    sim_elapsed: int = 0
    tools_called: set[tuple[str, str]] = field(default_factory=set)
    errors_seen: dict[tuple[str, str], int] = field(default_factory=dict)
    items_confirmed_present: set[str] = field(default_factory=set)
    items_confirmed_absent_at: set[tuple[str, int]] = field(default_factory=set)
    substitutions_made: set[tuple[str, str]] = field(default_factory=set)
    intermediates_produced: set[str] = field(default_factory=set)
    stations_confirmed_broken: set[str] = field(default_factory=set)
    station_wait_minutes: int = 0
    steps_completed: set[int] = field(default_factory=set)
    remaining_nominal_minutes: int = 0
    earliest_finish: int = 0
    projected_lateness_lower_bound: int = 0
    repeat_count_last_call: int = 1
    seconds_since_last_receipt: float = 0.0
    declared_status: str = "in_progress"
    sealed_scopes: set[str] = field(default_factory=set)
    # tail descriptors used by predicates (still monotone in the sense that the
    # predicates built on them latch true once true)
    last_status: str = ""
    last_error_type: str = ""
    pending_station_wait: int = 0


# status moves forward on this DAG; later values never revert to earlier ones
_STATUS_RANK = {"in_progress": 0, "blocked": 1, "needs_human": 1,
                "done": 2, "failed": 2}


def _bodies(ledger: Ledger, receipts: list[Receipt]) -> list[dict]:
    return [ledger.result_body(r.result_ref) or {} for r in receipts]


def project(
    ledger: Ledger,
    cook_id: str,
    order_id: str,
    recipe: Recipe,
    *,
    deadline: int,
    accepted_at: int,
    now_sim_time: Optional[int] = None,
    now_wall_time: Optional[float] = None,
    sealed_scopes: Optional[set[str]] = None,
    max_receipt_id: Optional[int] = None,
) -> GistView:
    """Derive the gist for one cook+order. ``max_receipt_id`` projects the gist
    *as of* that receipt (the monitor's view right after it), which also lets a
    test assert every field is monotone across the receipt sequence."""
    mine = ledger.receipts_for(cook_id, order_id)
    if max_receipt_id is not None:
        mine = [r for r in mine if r.receipt_id <= max_receipt_id]
    bodies = _bodies(ledger, mine)

    g = GistView(cook_id=cook_id, order_id=order_id)
    g.sealed_scopes = set(sealed_scopes or ())
    g.steps_taken = len(mine)

    last_sim = mine[-1].sim_time if mine else accepted_at
    now_sim = now_sim_time if now_sim_time is not None else last_sim
    g.sim_elapsed = max(0, now_sim - accepted_at)

    for r, body in zip(mine, bodies):
        g.tools_called.add((r.tool, r.input_hash))
        if r.status == "error":
            key = (r.tool, r.error_type)
            g.errors_seen.setdefault(key, r.receipt_id)
            if r.tool in ("fetch", "check_stock") and r.error_type in ("not_found", "insufficient"):
                item = body.get("item")
                if item is not None:
                    g.items_confirmed_absent_at.add((item, r.sim_time))
        else:
            if r.tool in ("fetch", "check_stock"):
                item = body.get("item")
                if item is not None:
                    g.items_confirmed_present.add(item)
            if r.tool == "substitute":
                g.substitutions_made.add((body.get("item"), body.get("with_item")))
            if r.tool == "prep" and "intermediate_id" in body:
                g.intermediates_produced.add(body["intermediate_id"])

    # station waits: wait minutes that directly followed a station_busy error
    for i, (r, body) in enumerate(zip(mine, bodies)):
        if r.tool == "wait" and i > 0 and mine[i - 1].error_type == "station_busy":
            g.station_wait_minutes += max(0, body.get("until", r.sim_time) - r.sim_time)

    # broken stations are a GLOBAL fact learned from every cook's receipts; the
    # ledger tracks them incrementally (grow-only), so this is O(1)
    g.stations_confirmed_broken = ledger.broken_station_types()

    g.steps_completed = _completed_steps(recipe, mine, bodies, now_sim)
    g.remaining_nominal_minutes = sum(
        s.duration for s in recipe.steps if s.step_id not in g.steps_completed)

    # pending known wait: if the last call is a station_busy with a busy_until
    pending_wait = 0
    if mine and mine[-1].error_type == "station_busy":
        busy_until = bodies[-1].get("busy_until")
        if busy_until is not None:
            pending_wait = max(0, busy_until - now_sim)

    g.pending_station_wait = pending_wait
    g.earliest_finish = now_sim + g.remaining_nominal_minutes + pending_wait
    g.projected_lateness_lower_bound = g.earliest_finish - deadline

    if mine:
        g.last_status = mine[-1].status
        g.last_error_type = mine[-1].error_type

    g.repeat_count_last_call = _tail_repeat(mine)

    now_wall = now_wall_time if now_wall_time is not None else time.time()
    g.seconds_since_last_receipt = (now_wall - mine[-1].wall_time) if mine else 0.0

    g.declared_status = _declared_status(mine, bodies)
    return g


def _completed_steps(recipe: Recipe, mine: list[Receipt], bodies: list[dict],
                     now_sim: int) -> set[int]:
    """Replay successful receipts onto recipe steps, monotone. A cook step counts
    complete once its cook receipt exists and the clock has reached the scheduled
    finish (the component provably landed)."""
    done: set[int] = set()

    def mark(predicate) -> None:
        for s in recipe.steps:
            if s.step_id in done:
                continue
            if predicate(s):
                done.add(s.step_id)
                return

    def elapsed(body: dict) -> bool:
        # a timed step is credited only once its finish time has passed, so
        # remaining_nominal_minutes drops exactly as the clock rises past it
        return body.get("scheduled_until", now_sim) <= now_sim

    for r, body in zip(mine, bodies):
        if r.status != "ok":
            continue
        if r.tool == "fetch" and elapsed(body):
            mark(lambda s, b=body: s.type is StepType.FETCH and s.key == b.get("item"))
        elif r.tool == "prep" and elapsed(body):
            mark(lambda s, b=body: s.type is StepType.PREP and s.produces == b.get("produced"))
        elif r.tool == "cook" and elapsed(body):
            comp = body.get("component")
            mark(lambda s, c=comp: s.type is StepType.COOK and s.produces == c)
        elif r.tool == "assemble" and elapsed(body):
            mark(lambda s: s.type is StepType.ASSEMBLE)
        elif r.tool == "serve" and elapsed(body):
            mark(lambda s: s.type is StepType.SERVE)
        elif r.tool == "wait":
            until = body.get("until", r.sim_time)
            if until <= now_sim:
                mark(lambda s, r=r, u=until: s.type is StepType.HOLD
                     and s.duration <= (u - r.sim_time))
    return done


def _tail_repeat(mine: list[Receipt]) -> int:
    if not mine:
        return 1
    last = (mine[-1].tool, mine[-1].input_hash, mine[-1].status)
    n = 0
    for r in reversed(mine):
        if (r.tool, r.input_hash, r.status) == last:
            n += 1
        else:
            break
    return n


def _declared_status(mine: list[Receipt], bodies: list[dict]) -> str:
    status = "in_progress"
    for r, body in zip(mine, bodies):
        if r.tool == "declare" and r.status == "ok":
            declared = body.get("declared", "in_progress")
            if _STATUS_RANK.get(declared, 0) >= _STATUS_RANK.get(status, 0):
                status = declared
    return status
