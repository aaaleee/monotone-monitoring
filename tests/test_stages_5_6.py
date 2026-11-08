"""Stages 5 (abort path) and 6 (capability ladder) run offline (scripted) and
produce the expected qualitative shape."""

from experiments.abort_path import AbortConfig, run_abort_path
from experiments.ladder import LadderConfig, run_ladder


def test_abort_path_contrast_B_vs_C():
    cfg = AbortConfig(seeds=(101, 202), n_cooks=3, n_orders=24, horizon=6000)
    report = run_abort_path(cfg)
    byarm = {s.arm: s for s in report.summaries}
    # A never aborts mid-run
    assert byarm["A"].aborts == 0
    # B kill-on-error aborts far more and far less discriminately than C
    assert byarm["B"].aborts > byarm["C"].aborts
    assert byarm["B"].false_interventions > byarm["C"].false_interventions
    # the calibrated arms keep success up vs naive B
    assert byarm["C"].success_rate >= byarm["B"].success_rate


def test_ladder_reaction_lag_rises_for_A_flat_for_C():
    report = run_ladder(LadderConfig(seeds=(101, 202), n_cooks=3, n_orders=30,
                                     horizon=6000))
    rungs = {r.level: r for r in report.rungs}
    # arm A's intra-agent reaction lag rises with the lag knob (strong -> weak)
    assert rungs["lag0"].a_reaction_lag_median is not None
    assert rungs["lag5"].a_reaction_lag_median >= rungs["lag0"].a_reaction_lag_median
    # the weakest cook never reacts on its own
    assert rungs["never"].a_never_reacted == 1.0
    # the monitor's reaction stays small across the whole ladder (doesn't grow
    # with cook weakness the way A's does)
    c_lags = [r.c_reaction_lag_median for r in report.rungs
              if r.c_reaction_lag_median is not None]
    assert c_lags and max(c_lags) <= 5
    # and at the weakest finite rung the monitor reacts faster than the cook
    assert rungs["lag5"].c_reaction_lag_median <= rungs["lag5"].a_reaction_lag_median
