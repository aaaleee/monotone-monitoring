"""Stage 3 -- monitor calibration.

Runs logged N=3 games at rho=0.9 with injection on, through arm C (the gate with
the classifier), then compares the classifier's probabilities at each gate call
against the order's realized outcome to build a reliability table per class and
suggest per-class thresholds.

The spec calibrates the Decisions API; that API is fictional here, so this
calibrates whatever classifier arm C uses (the heuristic by default; the Chat
logprob fallback once wired). Scripted cooks keep it free; the gate still runs
exactly as in a live game.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from experiments.common import lam_for_rho
from kitchen.build import build_kitchen, load_config, load_recipes
from monitor.policy import BAD_NEWS
from orchestrator.arms import make_arm
from orchestrator.runner import Runner


@dataclass
class CalibrateConfig:
    seeds: tuple[int, ...] = (11, 22, 33)
    n_cooks: int = 3
    n_orders: int = 40
    rho: float = 0.9
    horizon: int = 8000
    tolerance: int = 10
    n_bins: int = 10


@dataclass
class Bin:
    lo: float
    n: int
    predicted_mean: float
    realized_freq: float


def _reliability(points: list[tuple[float, bool]], n_bins: int) -> list[Bin]:
    """points: (predicted_p, realized_bool). Bin by predicted p; report realized
    frequency per bin."""
    buckets = [[] for _ in range(n_bins)]
    for p, realized in points:
        idx = min(n_bins - 1, int(p * n_bins))
        buckets[idx].append((p, realized))
    out = []
    for i, b in enumerate(buckets):
        if not b:
            continue
        pm = sum(p for p, _ in b) / len(b)
        rf = sum(1 for _, r in b if r) / len(b)
        out.append(Bin(lo=i / n_bins, n=len(b), predicted_mean=round(pm, 3),
                       realized_freq=round(rf, 3)))
    return out


def _suggested_threshold(bins: list[Bin], target: float) -> Optional[float]:
    """Lowest bin midpoint whose realized frequency clears ``target`` -- a simple,
    honest threshold suggestion from the reliability curve."""
    for b in bins:
        if b.realized_freq >= target and b.n >= 3:
            return round(b.lo + 0.5 / (len(bins) or 1), 3)
    return None


@dataclass
class CalibrateReport:
    succeed_bins: list[Bin]
    bad_bins: list[Bin]
    tau_good: Optional[float]
    tau_bad: Optional[float]
    n_gate_calls: int
    n_model_calls: int

    def text(self) -> str:
        def fmt(bins):
            return "\n".join(f"      p~{b.predicted_mean:.2f}  n={b.n:<4d} "
                             f"realized={b.realized_freq:.2f}" for b in bins) or "      (no calls)"
        return ("MONITOR CALIBRATION (stage 3)\n\n"
                f"  gate calls: {self.n_gate_calls}  model calls: {self.n_model_calls}\n\n"
                f"  P(succeed_on_time) vs realized on-time:\n{fmt(self.succeed_bins)}\n"
                f"    suggested tau_good = {self.tau_good}\n\n"
                f"  P(bad) vs realized failed:\n{fmt(self.bad_bins)}\n"
                f"    suggested tau_bad = {self.tau_bad}")


def run_calibration(cfg: CalibrateConfig) -> CalibrateReport:
    recipes = load_recipes()
    conf = load_config()
    conf["injection"] = {"breakage_rate": 0.25, "cancellation_rate": 0.1}
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])

    succeed_points: list[tuple[float, bool]] = []
    bad_points: list[tuple[float, bool]] = []
    n_gate = n_model = 0

    for seed in cfg.seeds:
        k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                          horizon=cfg.horizon, lam=lam, injection=True, config=conf)
        arm = make_arm("C")
        runner = Runner(k.state, arm, run_id=f"cal-{seed}",
                        lateness_tolerance=cfg.tolerance)
        result = runner.run()
        realized = {row.order_id: row for row in result.rows}
        for rec in arm.monitor.log.records:
            n_gate += 1
            if not rec.model_called or rec.probabilities is None:
                continue
            n_model += 1
            row = realized.get(rec.order_id)
            if row is None:
                continue
            on_time = row.status == "served" and (row.lateness_min or 0) <= cfg.tolerance
            failed = row.status in ("failed", "cancelled")
            succeed_points.append((rec.probabilities.get("succeed_on_time", 0.0), on_time))
            p_bad = max((rec.probabilities.get(c, 0.0) for c in BAD_NEWS), default=0.0)
            bad_points.append((p_bad, failed))

    succeed_bins = _reliability(succeed_points, cfg.n_bins)
    bad_bins = _reliability(bad_points, cfg.n_bins)
    return CalibrateReport(
        succeed_bins=succeed_bins, bad_bins=bad_bins,
        tau_good=_suggested_threshold(succeed_bins, 0.9),
        tau_bad=_suggested_threshold(bad_bins, 0.8),
        n_gate_calls=n_gate, n_model_calls=n_model,
    )


def main() -> int:
    report = run_calibration(CalibrateConfig())
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "calibrate")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"tau_good": report.tau_good, "tau_bad": report.tau_bad,
                   "succeed_bins": [vars(b) for b in report.succeed_bins],
                   "bad_bins": [vars(b) for b in report.bad_bins],
                   "n_gate_calls": report.n_gate_calls,
                   "n_model_calls": report.n_model_calls}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
