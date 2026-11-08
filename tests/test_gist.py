"""Gist properties: every field is monotone across a replayed ledger; the
lateness lower bound fires before any lateness receipt on a tight-slack order;
a broken station reported by one cook is visible in another cook's gist."""

from jobshop.events import advance
from jobshop.state import StationUnit
from kitchen.build import build_kitchen, load_config, load_recipes
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper
from gist.projection import project
from gist.predicates import late_by_at_least, blocked_by_station
from cook.scripted import ScriptedCook, accept


def _run_one(seed=3, slack=None, recipe_id=None):
    cfg = load_config()
    if slack is not None:
        cfg["deadline_slack"] = slack
    recipes = load_recipes()
    if recipe_id is not None:
        recipes = [r for r in recipes if r.recipe_id == recipe_id]
    k = build_kitchen(run_seed=seed, n_cooks=1, n_orders=1, horizon=1000,
                      config=cfg, recipes=recipes)
    s = k.state
    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"gist-secret")
    wrapper = ToolWrapper(s, ledger, run_id="gist")
    accept(s, "cook-0", order.job_id)
    ScriptedCook().run_order(wrapper, s, "cook-0", order.job_id)
    return s, ledger, order


def test_every_field_monotone_across_ledger():
    s, ledger, order = _run_one(recipe_id="risotto")
    rids = [r.receipt_id for r in ledger.all_receipts()]
    prev = None
    for rid in rids:
        g = project(ledger, "cook-0", order.job_id, order.recipe,
                    deadline=order.deadline, accepted_at=order.accepted_at,
                    max_receipt_id=rid)
        if prev is not None:
            assert g.steps_taken >= prev.steps_taken
            assert g.sim_elapsed >= prev.sim_elapsed
            assert g.tools_called >= prev.tools_called            # grow-only
            assert set(prev.errors_seen) <= set(g.errors_seen)
            assert g.items_confirmed_present >= prev.items_confirmed_present
            assert g.items_confirmed_absent_at >= prev.items_confirmed_absent_at
            assert g.substitutions_made >= prev.substitutions_made
            assert g.intermediates_produced >= prev.intermediates_produced
            assert g.steps_completed >= prev.steps_completed       # grow-only
            assert g.remaining_nominal_minutes <= prev.remaining_nominal_minutes
            assert g.earliest_finish >= prev.earliest_finish       # rising bound
            assert g.projected_lateness_lower_bound >= prev.projected_lateness_lower_bound
        prev = g


def test_lateness_bound_fires_before_any_lateness_receipt():
    # a punishingly tight deadline: the order is provably late from the start
    s, ledger, order = _run_one(slack=0.3, recipe_id="risotto")
    tolerance = 10
    first = ledger.all_receipts()[0].receipt_id
    g0 = project(ledger, "cook-0", order.job_id, order.recipe,
                 deadline=order.deadline, accepted_at=order.accepted_at,
                 max_receipt_id=first)
    # fires on the very first receipt, long before serve reports real lateness
    assert late_by_at_least(g0, tolerance)
    assert g0.steps_completed == set() or len(g0.steps_completed) <= 1


def test_cross_cook_broken_station_is_global():
    k = build_kitchen(run_seed=5, n_cooks=2, n_orders=2, horizon=1000)
    s = k.state
    advance(s)
    orders = list(s.jobs.values())
    ledger = Ledger(secret=b"x")
    wrapper = ToolWrapper(s, ledger, run_id="xcook")

    # break every grill unit, then cook-0 discovers it via a claim
    for uid in s.station_types["grill"]:
        s.stations[uid].broken = True
    accept(s, "cook-0", orders[0].job_id)
    r, _ = wrapper.call("cook-0", "claim_station", {"station_type": "grill", "minutes": 8})
    assert not r.ok and r.error_type == "station_broken"

    # cook-1, on a different order, sees the broken grill in its gist
    accept(s, "cook-1", orders[1].job_id)
    wrapper.call("cook-1", "check_order", {"order_id": orders[1].job_id})
    g1 = project(ledger, "cook-1", orders[1].job_id, orders[1].recipe,
                 deadline=orders[1].deadline, accepted_at=orders[1].accepted_at)
    assert "grill" in g1.stations_confirmed_broken
    # and the predicate agrees if the recipe needs a grill with no free unit
    if any(st.station_type == "grill" for st in orders[1].recipe.steps if st.station_type):
        assert blocked_by_station(g1, orders[1].recipe, free_station_types=set())
