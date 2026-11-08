"""Seeded order arrivals as a Poisson process.

Arrival times are a Poisson process at rate ``lam`` (orders per sim-minute) over
``horizon`` minutes, or exactly ``n_orders`` orders when a count is given. Recipe
assignment draws from its own substream so changing the arrival rate does not
reshuffle which recipe each order gets.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from .rng import substream
from .state import EventKind, Job, Recipe, State


def _recipe_by_mix(rng, catalog: Sequence[Recipe], mix: dict[str, float]) -> Recipe:
    kinds = list(mix.keys())
    weights = [mix[k] for k in kinds]
    kind = rng.choices(kinds, weights=weights, k=1)[0]
    of_kind = [r for r in catalog if r.kind == kind] or list(catalog)
    return rng.choice(of_kind)


def generate_arrivals(
    state: State,
    run_seed: int,
    catalog: Sequence[Recipe],
    *,
    lam: float,
    mix: dict[str, float],
    deadline_slack: float,
    horizon: Optional[int] = None,
    n_orders: Optional[int] = None,
) -> list[Job]:
    """Create jobs, schedule their ARRIVAL events, and return them in order.

    Exactly one of ``horizon`` / ``n_orders`` bounds the stream. Deadlines are
    ``arrived_at + ceil(nominal_minutes * deadline_slack)``.
    """
    arr_rng = substream(run_seed, "arrivals")
    rec_rng = substream(run_seed, "recipe_assignment")
    jobs: list[Job] = []
    t = 0.0
    i = 0
    while True:
        gap = arr_rng.expovariate(lam) if lam > 0 else 1.0
        t += gap
        at = int(math.floor(t))
        if horizon is not None and at > horizon:
            break
        if n_orders is not None and i >= n_orders:
            break
        recipe = _recipe_by_mix(rec_rng, catalog, mix)
        deadline = at + int(math.ceil(recipe.nominal_minutes * deadline_slack))
        job = Job(job_id=f"order-{i}", recipe=recipe, arrived_at=at, deadline=deadline)
        state.jobs[job.job_id] = job
        state.schedule(at, EventKind.ARRIVAL, job_id=job.job_id)
        jobs.append(job)
        i += 1
        if n_orders is None and horizon is not None and t > horizon:
            break
    return jobs
