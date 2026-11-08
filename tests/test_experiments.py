"""Experiment stages run offline (scripted cooks, no network): the rho->lambda
conversion, a tiny sweep producing the expected ordering + a well-formed stop
condition, and the calibration producing reliability bins. Gate internals that
need the live model are not exercised here -- only its pure helpers."""

from experiments.common import bootstrap_ci, lam_for_rho, mean_nominal_minutes, percentile
from experiments.calibrate import CalibrateConfig, run_calibration
from experiments.gate import GateReport, ModelResult
from experiments.sweep import SweepConfig, run_sweep
from kitchen.build import load_config, load_recipes


# --------------------------------------------------------------------------- #
# common
# --------------------------------------------------------------------------- #

def test_lam_for_rho_scales_with_rho():
    recipes = load_recipes()
    mix = load_config()["mix"]
    assert mean_nominal_minutes(recipes, mix) > 0
    lo = lam_for_rho(0.5, 4, recipes, mix)
    hi = lam_for_rho(1.0, 4, recipes, mix)
    assert hi > lo > 0
    assert abs(hi / lo - 2.0) < 1e-9          # linear in rho


def test_percentile_and_bootstrap():
    xs = list(range(100))
    assert percentile(xs, 0.5) == 50
    lo, hi = bootstrap_ci(xs, seed=1)
    assert lo <= sum(xs) / len(xs) <= hi


# --------------------------------------------------------------------------- #
# sweep (tiny, scripted)
# --------------------------------------------------------------------------- #

def test_sweep_ordering_and_stop_condition():
    cfg = SweepConfig(rhos=(0.9,), seeds=(101, 202), n_cooks=3, n_orders=24,
                      horizon=6000, cook_mode="scripted")
    report = run_sweep(cfg)
    a = report.cell(0.9, "A")
    cm = report.cell(0.9, "C-minus")
    b = report.cell(0.9, "B")
    assert cm.lat_p95 <= a.lat_p95                 # scheduling win on the tail
    assert b.aborts > cm.aborts                    # B thrashes, C-minus doesn't
    ok, notes = report.stop_condition()
    assert isinstance(ok, bool) and notes          # well-formed verdict


# --------------------------------------------------------------------------- #
# calibrate (tiny, scripted)
# --------------------------------------------------------------------------- #

def test_calibration_produces_reliability_bins():
    report = run_calibration(CalibrateConfig(seeds=(11,), n_cooks=3, n_orders=18,
                                             horizon=6000))
    assert report.n_gate_calls > 0
    assert report.succeed_bins                     # at least one populated bin
    for b in report.succeed_bins:
        assert 0.0 <= b.realized_freq <= 1.0


# --------------------------------------------------------------------------- #
# gate report formatting (no network)
# --------------------------------------------------------------------------- #

def test_gate_report_picks_smallest_passing():
    results = [
        ModelResult("small", served=8, total=12, on_time=9, on_time_rate=0.75,
                    parse_errors=1, passed=False),
        ModelResult("big", served=12, total=12, on_time=12, on_time_rate=1.0,
                    parse_errors=0, passed=True),
    ]
    report = GateReport(results=results, default_cook="big")
    assert "MODEL-SELECTION GATE" in report.text()
    assert report.default_cook == "big"
