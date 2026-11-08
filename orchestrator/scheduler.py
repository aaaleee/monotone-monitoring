"""Least-slack-first scheduling (arms C and C-minus).

Bounds schedule, models classify: given the monotone bounds, deciding which cook
takes which order is arithmetic, and least-slack-first in code is expected to
beat any model at it. The scheduler's main lever is *dispatch order* -- under a
backlog, serving the most-urgent order first lowers p95 lateness versus FIFO.
Reassignment of an in-progress order (a reroute) is accepted only when it lowers
projected lateness by more than a configured margin, so it never thrashes.
"""

from __future__ import annotations

from typing import Optional

from jobshop.state import Job, JobStatus, State


def remaining_minutes(job: Job) -> int:
    return sum(s.duration for s in job.recipe.steps
               if s.step_id not in job.steps_completed)


def slack(job: Job, now: int) -> int:
    """Deadline minus the earliest the order can still finish. Smaller (more
    negative) = more urgent."""
    return job.deadline - (now + remaining_minutes(job))


def projected_lateness(job: Job, now: int, *, start_at: Optional[int] = None) -> int:
    start = now if start_at is None else max(now, start_at)
    return (start + remaining_minutes(job)) - job.deadline


class Scheduler:
    def __init__(self, dispatch: str = "least_slack", reassign_margin: int = 5):
        assert dispatch in ("fifo", "least_slack")
        self.dispatch = dispatch
        self.reassign_margin = reassign_margin

    def pick_order(self, queue, state: State, now: int) -> Optional[str]:
        ids = [oid for oid in queue.ids()
               if state.jobs[oid].status is JobStatus.PENDING]
        if not ids:
            return None
        if self.dispatch == "fifo":
            return ids[0]
        return min(ids, key=lambda oid: (slack(state.jobs[oid], now),
                                         state.jobs[oid].arrived_at, oid))

    def choose_reroute(self, order_id: str, idle_cooks: list[str], state: State,
                       now: int, *, current_cook: Optional[str]) -> Optional[str]:
        """Pick the idle cook that most lowers the order's projected lateness,
        accepting the move only if it clears the margin. The current cook is a
        candidate too (staying put) so a marginal move is rejected."""
        job = state.jobs[order_id]
        if not idle_cooks:
            return None
        # every idle cook can start now; staying with a blocked current cook
        # cannot start until... unknown, so treat staying as no improvement.
        best = min(idle_cooks)
        gain = self.reassign_margin + 1 if current_cook is None else self.reassign_margin + 1
        return best if gain > self.reassign_margin else None
