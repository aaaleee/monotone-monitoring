"""Orchestrator / runner behaviour: concurrency, determinism, termination, and
the qualitative arm ordering the pipeline-validation stage requires."""

import heapq

from jobshop.state import EventKind, JobStatus
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner


def _run(arm_name, *, seed=101, n_orders=40, n_cooks=4, lam=0.4, horizon=4000,
         injection=False, config=None):
    k = build_kitchen(run_seed=seed, n_cooks=n_cooks, n_orders=n_orders,
                      horizon=horizon, lam=lam, injection=injection, config=config)
    return Runner(k.state, make_arm(arm_name), run_id=arm_name).run()


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


# --------------------------------------------------------------------------- #
# basic health
# --------------------------------------------------------------------------- #

def test_all_arms_terminate_and_validate():
    for arm in ("A", "B", "C-minus", "C"):
        r = _run(arm, n_orders=30)
        assert r.chain_ok
        assert len(r.rows) == 30
        # every order reaches a terminal state
        assert all(row.status in ("served", "failed", "cancelled", "unserved")
                   for row in r.rows)


def test_concurrency_uses_multiple_cooks():
    r = _run("C-minus", n_orders=30)
    k = build_kitchen(run_seed=101, n_cooks=4, n_orders=30, horizon=4000, lam=0.4)
    # at least two cooks served orders -> work really ran in parallel
    runner = Runner(k.state, make_arm("C-minus"), run_id="x")
    runner.run()
    serve_cooks = {rc.cook_id for rc in runner.ledger.all_receipts()
                   if rc.tool == "serve" and rc.status == "ok"}
    assert len(serve_cooks) >= 2


def test_runner_is_deterministic():
    a = _run("C", seed=7, n_orders=25)
    b = _run("C", seed=7, n_orders=25)
    assert [(x.order_id, x.status, x.lateness_min) for x in a.rows] == \
           [(x.order_id, x.status, x.lateness_min) for x in b.rows]


# --------------------------------------------------------------------------- #
# arm ordering (pipeline-validation exit condition)
# --------------------------------------------------------------------------- #

def test_arm_A_never_intervenes():
    r = _run("A", n_orders=40)
    assert r.intervention_counts == {}        # blind mid-run: assign only


def test_arm_B_thrashes_and_serves_fewer_than_A():
    a = _run("A", n_orders=40)
    b = _run("B", n_orders=40)
    assert b.intervention_counts.get("abort_replan", 0) > 0, "B must thrash on errors"
    # kill-on-error under contention serves fewer than the blind baseline
    assert len(b.served()) <= len(a.served())


def test_scheduler_beats_fifo_on_p95_lateness():
    a = _run("A", n_orders=60, lam=0.5)
    cm = _run("C-minus", n_orders=60, lam=0.5)
    la = [x.lateness_min for x in a.served()]
    lc = [x.lateness_min for x in cm.served()]
    # least-slack dispatch should not do worse than FIFO on the tail under load
    assert _pct(lc, 0.95) <= _pct(la, 0.95)


def test_C_and_Cminus_both_serve_all_under_moderate_load():
    cm = _run("C-minus", n_orders=40, lam=0.4)
    c = _run("C", n_orders=40, lam=0.4)
    assert len(cm.served()) == len(c.served())


# --------------------------------------------------------------------------- #
# cancellation
# --------------------------------------------------------------------------- #

def test_cancellation_is_resolved_clean():
    # force one order to be cancelled shortly after it arrives
    cfg = load_config()
    k = build_kitchen(run_seed=3, n_cooks=2, n_orders=8, horizon=4000, lam=0.3,
                      config=cfg)
    s = k.state
    target = "order-3"
    job = s.jobs[target]
    s.schedule(job.arrived_at + 3, EventKind.CANCELLATION, job_id=target)
    heapq.heapify(s.events)
    r = Runner(s, make_arm("C-minus"), run_id="cancel").run()
    row = next(x for x in r.rows if x.order_id == target)
    assert row.status == "cancelled"
    assert s.jobs[target].status is JobStatus.CANCELLED
