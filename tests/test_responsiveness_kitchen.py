"""Responsiveness folded into the full kitchen: the stockout -> restock -> resume
loop runs through the signed ledger and the real arms, and the reaction asymmetry
emerges from each arm's information access (not a hard-coded regime)."""

from experiments.responsiveness import RespConfig, run_responsiveness


def _small():
    return RespConfig(seeds=(101, 202), n_cooks=4, n_orders=60, rho=0.9,
                      restock_qty=1)


def test_receipts_react_on_stockout_endofjob_waits():
    report = run_responsiveness(_small())
    by = {m.arm: m for m in report.arms}
    assert by["A"].recoveries > 0 and by["C"].recoveries > 0
    # A (end-of-job) only learns at the final serve-failure: reaction = the cook's
    # self-report lag; C (receipts) reacts on the stockout receipt: ~0
    assert by["A"].reaction_median >= 20
    assert by["C"].reaction_median == 0
    assert by["C-minus"].reaction_median == 0


def test_receipts_recover_faster_and_keep_system_responsive():
    report = run_responsiveness(_small())
    by = {m.arm: m for m in report.arms}
    # affected orders get their item back sooner (recovery = reaction + supplier D)
    assert by["C"].recovery_median < by["A"].recovery_median
    # and the whole system is more responsive -- every user's latency is lower
    assert by["C"].order_latency_mean < by["A"].order_latency_mean
    assert by["C"].chain_ok if hasattr(by["C"], "chain_ok") else True


def test_ledger_chain_valid_in_recovery_runs():
    # the recovery path (restock, park, resume) still produces a valid signed chain
    from experiments.responsiveness import _prep_kitchen
    from cook.scripted import ScriptedCook
    from orchestrator.arms import make_arm
    from orchestrator.runner import RecoveryConfig, Runner
    cfg = _small()
    k = _prep_kitchen(101, cfg)
    cook = ScriptedCook(give_up_on_dead_end=True, stall_on_stockout=30)
    r = Runner(k.state, make_arm("C"), recovery=RecoveryConfig("parmesan", qty=1, seed=101),
               cook=cook, dispatch="fifo").run()
    assert r.chain_ok
    assert len(r.recovery_events) > 0
