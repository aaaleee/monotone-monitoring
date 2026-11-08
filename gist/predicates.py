"""Monotone predicates over the gist (spec section "Monotone projection").

Each predicate is true-once, true-forever as the run continues: it reads only
grow-only sets, rising/shrinking bounds and latched tail descriptors. The
deterministic ones (``late_by_at_least``, ``blocked_waiting``, ``stuck``,
``idle``) short-circuit the monitor; the decision model is called only for the
classifications code cannot make.
"""

from __future__ import annotations

from typing import Optional

from jobshop.state import Recipe
from .projection import GistView


def late_by_at_least(g: GistView, minutes: int) -> bool:
    """Provably late by at least ``minutes``. Computable from nominal durations
    and the clock before any tool reports lateness -- the scheduling signal."""
    return g.projected_lateness_lower_bound >= minutes


def blocked_waiting(g: GistView) -> bool:
    """Last call hit a busy station with a finite known wait; the bound already
    reflects it, so this is neutral (do not abort)."""
    return g.last_error_type == "station_busy" and g.pending_station_wait > 0


def stuck(g: GistView, threshold: int = 3) -> bool:
    """Same erroring call repeated ``threshold`` times with no progress."""
    return g.repeat_count_last_call >= threshold and g.last_status == "error"


def idle(g: GistView, idle_limit: float) -> bool:
    return g.seconds_since_last_receipt > idle_limit


def unrecoverable_missing(g: GistView, recipe: Recipe) -> bool:
    """An item confirmed absent, with no substitute in the recipe table and no
    substitution already made that covers it."""
    substituted_away = {item for item, _with in g.substitutions_made}
    for item, _t in g.items_confirmed_absent_at:
        if item in substituted_away:
            continue
        if recipe.substitutions.get(item):      # non-empty list => recoverable
            continue
        return True
    return False


def recoverable_missing(g: GistView, recipe: Recipe) -> bool:
    """A missing item that *does* have an allowed substitute not yet applied.
    The calibrated case the decision model is meant to separate from a dead end."""
    substituted_away = {item for item, _with in g.substitutions_made}
    for item, _t in g.items_confirmed_absent_at:
        if item in substituted_away:
            continue
        if recipe.substitutions.get(item):
            return True
    return False


def blocked_by_station(
    g: GistView,
    recipe: Recipe,
    *,
    free_station_types: Optional[set[str]] = None,
) -> bool:
    """A station type the recipe requires is confirmed broken with no alternative
    unit free. ``free_station_types`` carries live availability from the monitor;
    when absent, a confirmed-broken required type is treated as blocking."""
    required = {s.station_type for s in recipe.steps if s.station_type}
    for st in g.stations_confirmed_broken:
        if st not in required:
            continue
        if free_station_types is not None and st in free_station_types:
            continue
        return True
    return False
