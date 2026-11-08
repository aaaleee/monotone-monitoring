"""Intervention hooks.

Every hook is "do not issue the next cook call; issue a different one" -- nothing
is cancelled mid-stream, and the kitchen is never mutated by an intervention
because only the harness mutates state. Each hook works on live
:class:`~jobshop.state.State` and records what it did so the runner can account
for it. Intermediates stay with the order (``keep intermediates``) so a reroute
reuses the first cook's prep work.
"""

from __future__ import annotations

from jobshop.state import Agent, Job, JobStatus, State


def release_units(state: State, agent: Agent) -> list[str]:
    """Release every station unit the cook holds; return the freed unit ids."""
    freed = []
    for uid in list(agent.held_units):
        unit = state.stations.get(uid)
        if unit is not None and unit.held_by == agent.agent_id:
            unit.held_by = None
            freed.append(uid)
    agent.held_units.clear()
    return freed


def abort(state: State, cook_id: str, order_id: str) -> None:
    """Mark the attempt aborted, release the cook's units, keep intermediates
    with the order, and detach the cook. Side-effect-free for the kitchen."""
    agent = state.agents[cook_id]
    release_units(state, agent)
    if agent.current_job == order_id:
        agent.current_job = None


def free_cook(state: State, cook_id: str) -> None:
    """Detach a cook from its order without touching the order (used after a
    clean serve/declare)."""
    agent = state.agents[cook_id]
    release_units(state, agent)
    agent.current_job = None


def requeue(state: State, order_id: str) -> None:
    """Return an order to the queue for a fresh attempt. ``steps_completed`` and
    intermediates persist, so the next cook resumes rather than restarts."""
    job = state.jobs[order_id]
    job.assigned_to = None
    job.status = JobStatus.PENDING


def drop(state: State, order_id: str, *, reason: str) -> None:
    """Give up on an order permanently (dead-end stockout, cancellation, or
    replan budget exhausted)."""
    job = state.jobs[order_id]
    if reason == "cancelled":
        job.status = JobStatus.CANCELLED
    else:
        job.status = JobStatus.ABORTED


def release_station(state: State, unit_id: str) -> bool:
    """Good-news action: free a specific unit for a waiting cook. Returns whether
    it was held."""
    unit = state.stations.get(unit_id)
    if unit is not None and unit.held_by is not None:
        unit.held_by = None
        return True
    return False
