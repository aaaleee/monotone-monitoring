"""Shared experiment plumbing: the cook factory (scripted or live LLM behind a
shared replay cache), the rho->lambda conversion, and small stats helpers.

A single :class:`~cook.cache.DecisionCache` is shared across the arms of one cell
so they reproduce the same cook trajectory until an intervention makes them
diverge -- the spec's "arms share trajectories until the first intervention",
and the mechanism that keeps a live sweep affordable (each cook decision is paid
for once, then replayed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from cook.cache import DecisionCache
from cook.llm import LLMCook, OpenAIDecider
from cook.scripted import ScriptedCook
from jobshop.state import Recipe

CookFactory = Callable[[], object]


def mean_nominal_minutes(recipes: Sequence[Recipe], mix: dict[str, float]) -> float:
    """Mix-weighted mean nominal minutes per order."""
    total_w = sum(mix.values()) or 1.0
    acc = 0.0
    for kind, w in mix.items():
        of_kind = [r.nominal_minutes for r in recipes if r.kind == kind]
        if of_kind:
            acc += (w / total_w) * (sum(of_kind) / len(of_kind))
    return acc or 1.0


def lam_for_rho(rho: float, n_cooks: int, recipes, mix: dict[str, float]) -> float:
    """Arrival rate giving a target utilization. Offered work per sim-minute is
    ``lam * mean_nominal``; capacity is ``n_cooks`` work-minutes per sim-minute,
    so ``rho = lam * mean_nominal / n_cooks`` -> ``lam = rho * n_cooks / mean``."""
    return rho * n_cooks / mean_nominal_minutes(recipes, mix)


@dataclass
class LiveCookSpec:
    """Configuration for a live LLM cook. ``client`` is injected so one client
    (one semaphore) is reused across a run."""
    model: str
    client: object                      # AsyncLLMClient
    seed: int = 7
    temperature: Optional[float] = None
    record: bool = True
    replay: bool = True


def make_cook_factory(mode: str, *, live: Optional[LiveCookSpec] = None,
                      cache: Optional[DecisionCache] = None,
                      tolerance: int = 10,
                      scripted_kwargs: Optional[dict] = None) -> CookFactory:
    """Return a zero-arg factory the runner can call per run. Scripted cooks are
    free; live cooks share ``cache`` so arms reuse each other's decisions."""
    if mode == "scripted":
        kw = scripted_kwargs or {}
        return lambda: ScriptedCook(**kw)
    if mode == "llm":
        assert live is not None, "live cook needs a LiveCookSpec"
        shared = cache if cache is not None else DecisionCache()
        def factory():
            decider = OpenAIDecider(live.model, shared, client=live.client,
                                    seed=live.seed, temperature=live.temperature,
                                    record=live.record, replay=live.replay)
            return LLMCook(decider=decider, tolerance=tolerance)
        return factory
    raise ValueError(f"unknown cook mode {mode!r}")


# -- small stats ------------------------------------------------------------ #

def percentile(xs, q: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def bootstrap_ci(xs, stat=lambda s: sum(s) / len(s), *, n: int = 1000,
                 alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for a statistic over ``xs``."""
    import random
    if not xs:
        return (None, None)
    rng = random.Random(seed)
    boots = []
    for _ in range(n):
        sample = [xs[rng.randrange(len(xs))] for _ in xs]
        boots.append(stat(sample))
    boots.sort()
    lo = boots[int((alpha / 2) * n)]
    hi = boots[int((1 - alpha / 2) * n)]
    return (lo, hi)
