"""Engine invariants: the clock moves only through events, every tool error is
typed, and reads/failed calls do not mutate the world outside apply's contract.
"""

import pytest

from jobshop.events import advance
from jobshop.state import (Agent, JobStatus, Result, State, apply)
from kitchen.build import build_kitchen
from cook.scripted import accept


def _tiny():
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=3, horizon=480)
    # move clock to the first arrival so an order is pending
    while k.state.events and all(j.status is JobStatus.PENDING for j in k.state.jobs.values()) is False:
        advance(k.state)
    return k


def test_clock_advances_only_via_events():
    # a bare world with a single agent isolates the clock invariant from the
    # restock/arrival events a full kitchen also schedules
    s = State()
    s.agents["c"] = Agent(agent_id="c")

    before = s.clock
    apply(s, "c", "check_stock", {"item": "nope"})   # synchronous, read-only
    assert s.clock == before, "synchronous tools must not move the clock"

    r = apply(s, "c", "wait", {"minutes": 7})
    assert r.ok and s.clock == before, "wait schedules an event; clock unmoved until advance"
    advance(s)
    assert s.clock == before + 7, "the WAKE event moved the clock"


def test_every_tool_error_is_typed():
    s = State()
    s.agents["c"] = Agent(agent_id="c")
    known = {"not_found", "insufficient", "expired", "no_substitute", "tool_broken",
             "station_busy", "station_broken", "wrong_station", "no_claim",
             "missing_component", "missing_ingredient", "missing_input",
             "not_ready", "cancelled", "parse_error", "no_such_agent"}
    # a grab-bag of calls that must fail, each with a typed error_type
    for tool, args in [
        ("check_stock", {"item": "nope"}),
        ("fetch", {"item": "nope", "qty": 1}),
        ("cook", {"unit_id": "ghost", "dish_component": "x"}),
        ("serve", {"order_id": "ghost"}),
        ("assemble", {"dish": "x"}),
        ("declare", {"status": "banana"}),
        ("frobnicate", {}),
    ]:
        r = apply(s, "c", tool, args)
        assert isinstance(r, Result) and not r.ok
        assert r.error_type in known, f"{tool} -> untyped error {r.error_type!r}"


def test_failed_call_does_not_mutate_stock():
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=480)
    s = k.state
    s.agents["cook-0"].current_job = None
    qty_before = s.stock["eggs"].quantity
    r = apply(s, "cook-0", "fetch", {"item": "eggs", "qty": 10_000})
    assert not r.ok and r.error_type == "insufficient"
    assert s.stock["eggs"].quantity == qty_before


def test_request_repair_restores_a_broken_station():
    from jobshop.stock import request_repair
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=480)
    s = k.state
    ovens = list(s.station_types["oven"])
    for u in ovens:
        s.stations[u].broken = True
    assert not s.has_free_unit("oven"), "all ovens broken -> none free"

    done = request_repair(s, "oven", 30)       # orchestrator schedules a repair
    assert done == s.clock + 30
    while s.clock < done and s.events:
        advance(s)
    assert not any(s.stations[u].broken for u in ovens), "repair clears the break"
    assert s.has_free_unit("oven"), "oven is cookable again after the repair"


def test_check_stock_is_read_only():
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=480)
    s = k.state
    before = s.stock["eggs"].quantity
    apply(s, "cook-0", "check_stock", {"item": "eggs"})
    assert s.stock["eggs"].quantity == before
