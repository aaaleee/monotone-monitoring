"""Seeded initial stock and restock schedule.

Initial quantities and expiries come from the skin config; restocks are
scheduled RESTOCK events so stock rises again mid-run and stockouts emerge from
load rather than from a hard wall. Randomised quantities draw from the ``stock``
substream.
"""

from __future__ import annotations

from typing import Optional

from .rng import substream
from .state import EventKind, State, StockItem


def request_restock(state: State, item: str, qty: int, delay: int,
                    expiry_at: Optional[int] = None) -> int:
    """Demand-driven restock: schedule a RESTOCK ``delay`` sim-minutes out and
    return its arrival time. Models a supplier agent with its own latency -- the
    downstream recovery the responsiveness experiment measures."""
    arrival = state.clock + max(0, delay)
    state.schedule(arrival, EventKind.RESTOCK, item=item, qty=qty, expiry_at=expiry_at)
    return arrival


def request_repair(state: State, station_type: str, delay: int) -> int:
    """Demand-driven repair: schedule a REPAIR ``delay`` sim-minutes out that
    restores every broken unit of ``station_type``, and return its completion
    time. The orchestrator's station analogue of :func:`request_restock` -- a
    repair crew with its own latency, restoring cookability mid-run."""
    done = state.clock + max(0, delay)
    state.schedule(done, EventKind.REPAIR, station_type=station_type)
    return done


def build_stock(
    state: State,
    run_seed: int,
    items: dict[str, dict],
    *,
    horizon: Optional[int] = None,
) -> None:
    """Populate ``state.stock`` and schedule restocks.

    Each ``items[item]`` entry may carry: ``qty`` (int or [lo, hi]),
    ``expiry_at`` (int or None), ``restock_every`` (minutes), ``restock_qty``
    (int), ``restock_expiry_offset`` (minutes added to restock time).
    """
    rng = substream(run_seed, "stock")
    for item, spec in items.items():
        qty_spec = spec.get("qty", 0)
        if isinstance(qty_spec, (list, tuple)):
            qty = rng.randint(int(qty_spec[0]), int(qty_spec[1]))
        else:
            qty = int(qty_spec)
        si = StockItem(item=item, quantity=qty, expiry_at=spec.get("expiry_at"))
        state.stock[item] = si

        every = spec.get("restock_every")
        if every and horizon:
            rqty = int(spec.get("restock_qty", qty))
            offset = spec.get("restock_expiry_offset")
            t = int(every)
            while t <= horizon:
                exp = (t + int(offset)) if offset is not None else None
                state.schedule(t, EventKind.RESTOCK, item=item, qty=rqty, expiry_at=exp)
                si.restocks.append((t, rqty, exp))
                t += int(every)
