"""Stage-1 validation runs end to end on a small config, passes its hard checks,
and writes its output files."""

import json
import os

from experiments.validate import ValidationConfig, run_validation, write_outputs


def _small() -> ValidationConfig:
    return ValidationConfig(seeds=(101, 202, 303), n_cooks=3, n_orders=18,
                            horizon=5000, load_lam=0.4, fault_lam=0.28)


def test_validation_passes_hard_checks():
    report = run_validation(_small())
    failed = [c.name for c in report.checks if c.hard and not c.passed]
    assert report.passed, f"hard checks failed: {failed}\n{report.summary_text()}"


def test_validation_arm_ordering_holds():
    report = run_validation(_small())
    # A is blind mid-run; B thrashes more than C
    assert report.load["A"].interventions == 0
    assert report.faults["B"].aborts > report.faults["C"].aborts
    # scheduling win on the load tail
    assert report.load["C-minus"].lat_p95 <= report.load["A"].lat_p95


def test_validation_writes_outputs(tmp_path):
    report = run_validation(_small())
    write_outputs(report, str(tmp_path))
    assert os.path.exists(tmp_path / "orders.csv")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["passed"] is report.passed
    assert set(summary["faults"].keys()) == {"A", "B", "C-minus", "C"}
