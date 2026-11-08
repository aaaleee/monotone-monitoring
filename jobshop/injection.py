"""Fault injection: scheduled station breakage and order cancellation.

Default OFF -- the sweep's headline runs on natural failures (contention,
stockouts, expiry). Injection exists for the abort-path experiment. Both
schedules draw from the run seed so an injected run is as reproducible as a
clean one.
"""

from __future__ import annotations

from typing import Optional, Sequence

from .rng import substream
from .state import EventKind, Job, State


def inject_breakage(
    state: State,
    run_seed: int,
    *,
    rate: float,
    horizon: int,
) -> None:
    """Schedule BREAKAGE events. ``rate`` is the expected number of breakages per
    station-unit over the horizon; times are uniform on ``[0, horizon]``."""
    if rate <= 0:
        return
    rng = substream(run_seed, "injection_breakage")
    for uid in sorted(state.stations):
        if rng.random() < rate:
            t = rng.randint(1, max(1, horizon))
            state.schedule(t, EventKind.BREAKAGE, unit_id=uid)


def inject_cancellation(
    state: State,
    run_seed: int,
    jobs: Sequence[Job],
    *,
    rate: float,
) -> None:
    """Schedule CANCELLATION events for a ``rate`` fraction of orders, each at a
    uniform point between arrival and deadline."""
    if rate <= 0:
        return
    rng = substream(run_seed, "injection_cancellation")
    for job in jobs:
        if rng.random() < rate:
            lo = job.arrived_at + 1
            hi = max(lo, job.deadline)
            t = rng.randint(lo, hi)
            state.schedule(t, EventKind.CANCELLATION, job_id=job.job_id)
