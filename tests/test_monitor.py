"""Monitor behaviour: SPRT hysteresis in isolation, and the gate's verdicts
driven by the scripted cook under tight deadlines, dead-end stockouts,
recoverable stockouts, cancellation, and a clean on-time order."""

from jobshop.events import advance
from jobshop.state import EventKind, JobStatus
from kitchen.build import build_kitchen, load_config, load_recipes
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper
from cook.scripted import ScriptedCook, accept

from monitor.gate import Monitor
from monitor.policy import Action, MonitorConfig
from monitor.sprt import SequentialTest, sprt_bounds
from monitor.decisions import (ChainClassifier, DecisionsAPIClassifier,
                              DecisionsUnavailable, HeuristicClassifier)


# --------------------------------------------------------------------------- #
# SPRT unit tests
# --------------------------------------------------------------------------- #

def test_sprt_bounds_sign():
    A, B = sprt_bounds(alpha=0.05, beta=0.05)
    assert A > 0 > B


def test_sprt_hysteresis_needs_n_consecutive():
    t = SequentialTest(alpha=0.05, beta=0.05, tau=0.5, n_consecutive=2)
    assert t.update(0.9) is False     # one reading above tau: not yet
    assert t.update(0.9) is True      # second consecutive: fire
    assert t.fired


def test_sprt_resets_on_dip():
    t = SequentialTest(alpha=0.05, beta=0.05, tau=0.5, n_consecutive=2)
    assert t.update(0.9) is False
    assert t.update(0.4) is False     # dip resets the consecutive counter
    assert t.consecutive == 0
    assert t.update(0.9) is False     # back to one


# --------------------------------------------------------------------------- #
# gate integration helpers
# --------------------------------------------------------------------------- #

def _run_with_monitor(recipe_id, *, seed=3, slack=None, zero_stock=None,
                      config=None):
    cfg = load_config()
    if slack is not None:
        cfg["deadline_slack"] = slack
    recipes = [r for r in load_recipes() if r.recipe_id == recipe_id]
    k = build_kitchen(run_seed=seed, n_cooks=1, n_orders=1, horizon=2000,
                      config=cfg, recipes=recipes)
    s = k.state
    for item in (zero_stock or []):
        s.stock[item].quantity = 0
        s.stock[item].restocks.clear()
    # drop pending restock events for zeroed items so they stay out
    s.events = [e for e in s.events
                if not (e.kind is EventKind.RESTOCK and e.payload.get("item") in (zero_stock or []))]
    import heapq
    heapq.heapify(s.events)

    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"mon")
    monitor = Monitor(config=config or MonitorConfig())
    wrapper = ToolWrapper(s, ledger, run_id="mon",
                          observer=lambda st, lg, rc: monitor.on_receipt(lg, st, rc))
    accept(s, "cook-0", order.job_id)
    ScriptedCook().run_order(wrapper, s, "cook-0", order.job_id)
    return s, order, ledger, monitor


def _outcomes(monitor, action):
    return [r for r in monitor.log.records if r.action == action.value]


def test_late_fires_deterministically_before_serve():
    s, order, ledger, monitor = _run_with_monitor("risotto", slack=0.3)
    sched = _outcomes(monitor, Action.SCHEDULE)
    assert sched, "a punishing deadline must trigger the deterministic late path"
    assert all(r.outcome == "late" for r in sched)
    assert all(not r.model_called for r in sched), "late is deterministic, no model call"
    # fired before the order was served (if it served at all)
    serve_ids = [r.receipt_id for r in ledger.all_receipts() if r.tool == "serve"]
    if serve_ids:
        assert sched[0].receipt_id < serve_ids[0]


def test_unrecoverable_missing_aborts_without_model():
    # parmesan has an empty substitution list in risotto -> a dead end
    s, order, ledger, monitor = _run_with_monitor("risotto", zero_stock=["parmesan"])
    aborts = _outcomes(monitor, Action.ABORT_REPLAN)
    assert any(r.outcome == "fail_unrecoverable_missing" for r in aborts)
    assert any(not r.model_called and "unrecoverable_missing" in r.predicates_fired
               for r in aborts)


def test_recoverable_stockout_is_suppressed_not_aborted():
    # saffron is out but turmeric substitutes -> recovering, not a failure
    s, order, ledger, monitor = _run_with_monitor("risotto", zero_stock=["saffron"])
    suppressed = _outcomes(monitor, Action.SUPPRESS)
    assert suppressed, "a recoverable stockout should raise P(recovering) -> suppress"
    assert all(r.outcome == "recovering" and r.model_called for r in suppressed)
    # and it must NOT be aborted as unrecoverable
    assert not any(r.outcome == "fail_unrecoverable_missing"
                   for r in _outcomes(monitor, Action.ABORT_REPLAN))


def test_cancelled_order_aborts_clean():
    cfg = load_config()
    recipes = [r for r in load_recipes() if r.recipe_id == "omelette"]
    k = build_kitchen(run_seed=4, n_cooks=1, n_orders=1, horizon=2000,
                      config=cfg, recipes=recipes)
    s = k.state
    advance(s)
    order = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"c")
    monitor = Monitor()
    wrapper = ToolWrapper(s, ledger, run_id="c",
                          observer=lambda st, lg, rc: monitor.on_receipt(lg, st, rc))
    accept(s, "cook-0", order.job_id)
    # withdraw the order, then the cook makes one more call
    order.status = JobStatus.CANCELLED
    order.cancelled = True
    wrapper.call("cook-0", "check_order", {"order_id": order.job_id})
    assert _outcomes(monitor, Action.ABORT_CLEAN), "cancelled must abort cleanly"


def test_clean_on_time_order_has_no_false_abort():
    s, order, ledger, monitor = _run_with_monitor("toast", slack=2.0)
    assert order.status is JobStatus.SERVED
    # no aborts and no reassignment on an order that served comfortably on time
    assert not _outcomes(monitor, Action.ABORT_REPLAN)
    assert not _outcomes(monitor, Action.ABORT_REROUTE)
    assert not _outcomes(monitor, Action.SCHEDULE)


def test_model_is_called_only_when_warranted():
    s, order, ledger, monitor = _run_with_monitor("toast", slack=2.0)
    # on a clean order most receipts are resolved by predicates with no model call
    assert monitor.log.model_calls() < len(monitor.log.records)


# --------------------------------------------------------------------------- #
# classifier chain
# --------------------------------------------------------------------------- #

def test_decisions_api_builds_questions_and_needs_a_client():
    clf = DecisionsAPIClassifier()
    from orchestrator.contracts import make_contract
    from kitchen.build import build_kitchen as bk
    k = bk(run_seed=1, n_cooks=1, n_orders=1, horizon=500)
    advance(k.state)
    job = next(iter(k.state.jobs.values()))
    accept(k.state, "cook-0", job.job_id)
    contract = make_contract(job, "cook-0", lateness_tolerance=10)
    from gist.projection import GistView
    g = GistView(cook_id="cook-0", order_id=job.job_id)
    qs = clf.build_questions(contract)
    assert {q["name"] for q in qs} == {"outcome", "minutes_late", "recoverable"}
    assert all("instructions" in q for q in qs)        # the real API requires these
    # the choice lists every outcome with a description
    choice = next(q for q in qs if q["name"] == "outcome")
    assert {c["value"] for c in choice["choices"]} == set(contract.outcome_space)
    # without a client, it reports unavailable so the chain can fall through
    import pytest
    with pytest.raises(DecisionsUnavailable):
        clf.classify(g, contract)


def test_chain_falls_through_to_heuristic():
    s, order, ledger, monitor = _run_with_monitor(
        "risotto", zero_stock=["saffron"],
        config=MonitorConfig())
    # swap in a chain and re-run a single classify to prove fallthrough works
    chain = ChainClassifier([DecisionsAPIClassifier(), HeuristicClassifier()])
    from orchestrator.contracts import make_contract
    contract = make_contract(order, "cook-0", lateness_tolerance=10)
    from gist.projection import project
    g = project(ledger, "cook-0", order.job_id, order.recipe,
                deadline=order.deadline, accepted_at=order.accepted_at,
                now_sim_time=s.clock)
    decision = chain.classify(g, contract)
    assert decision.source == "heuristic"
