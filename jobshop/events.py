"""The discrete-event loop.

The clock moves *only* here. :func:`advance` pops the next scheduled event,
moves ``clock`` to its time, applies the event's internal consequence to the
world (a component appears, an agent wakes, stock restocks, a unit breaks, an
order is cancelled, an order arrives) and returns the event so a driver -- the
orchestrator or a test -- can react. API/wall-clock latency never enters here,
so sim-time is uncontaminated.
"""

from __future__ import annotations

import heapq
from typing import Optional

from .state import EventKind, Event, JobStatus, State


def advance(state: State) -> Optional[Event]:
    """Advance to the next event, apply its internal effect, and return it.

    Returns ``None`` when the event queue is empty. The clock never moves
    backwards: events are drained in ``(time, seq)`` order.
    """
    if not state.events:
        return None
    event = heapq.heappop(state.events)
    assert event.time >= state.clock, "event loop moved the clock backwards"
    state.clock = event.time
    _apply_event(state, event)
    return event


def run_until_empty(state: State):
    """Yield every event in order until the queue drains. For engine tests and
    scripted drivers that react to each event."""
    while True:
        event = advance(state)
        if event is None:
            return
        yield event


def _apply_event(state: State, event: Event) -> None:
    kind = event.kind
    p = event.payload

    if kind is EventKind.COOK_DONE:
        job = state.jobs.get(p["job_id"])
        if job is not None and job.status is JobStatus.IN_PROGRESS:
            component = p["component"]
            job.components.add(component)
            if p.get("step_id") is not None:
                job.steps_completed.add(p["step_id"])
        # the holding unit stays claimed until the cook releases it
        agent = state.agents.get(p["agent_id"])
        if agent is not None and agent.busy_until <= state.clock:
            agent.busy_until = state.clock

    elif kind is EventKind.WAKE:
        agent = state.agents.get(p["agent_id"])
        if agent is not None and agent.busy_until <= state.clock:
            agent.busy_until = state.clock

    elif kind is EventKind.RESTOCK:
        si = state.stock.get(p["item"])
        if si is not None:
            si.quantity += p["qty"]
            if p.get("expiry_at") is not None:
                si.expiry_at = p["expiry_at"]

    elif kind is EventKind.REPAIR:
        # the orchestrator's station analogue of a restock: restore every broken
        # unit of this station type, so cookability returns after the repair delay
        for uid in state.station_types.get(p["station_type"], []):
            unit = state.stations.get(uid)
            if unit is not None and unit.broken:
                unit.broken = False
                unit.remaining_uses = None       # restored; no longer wear-prone

    elif kind is EventKind.BREAKAGE:
        unit = state.stations.get(p["unit_id"])
        if unit is not None:
            unit.broken = True

    elif kind is EventKind.CANCELLATION:
        job = state.jobs.get(p["job_id"])
        if job is not None and job.status in (JobStatus.PENDING, JobStatus.IN_PROGRESS):
            job.cancelled = True
            job.status = JobStatus.CANCELLED

    elif kind is EventKind.ARRIVAL:
        job = state.jobs.get(p["job_id"])
        if job is not None:
            job.status = JobStatus.PENDING

    else:  # pragma: no cover - exhaustive over EventKind
        raise ValueError(f"unknown event kind {kind}")
