"""Stage 5 -- the abort path.

Stage 4 at rho=0.9 with breakage and cancellation injection on (rates 0.1 and
0.05). This is where the SPRT thresholds earn their keep: a good abort stops a
doomed order early (saving the sim-minutes it would have cooked), a bad abort
throws away an order that would have served. We report, per arm: success rate,
abort count, time-to-abort (sim-minutes from the first error receipt to the
abort), work saved (undone nominal minutes at the abort), and false interventions
versus arm A.

Expected shape: A never aborts mid-run (wastes the doomed run); B aborts on the
first error (fast but indiscriminate -> many false aborts); C/C-minus abort the
genuinely doomed orders early and leave the recoverable ones alone.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from experiments.common import lam_for_rho, percentile
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner, RunResult

ARMS = ("A", "B", "C-minus", "C")


@dataclass
class AbortConfig:
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    n_cooks: int = 4
    n_orders: int = 60
    rho: float = 0.9
    horizon: int = 8000
    tolerance: int = 10
    breakage_rate: float = 0.1
    cancellation_rate: float = 0.05


@dataclass
class ArmAbort:
    arm: str
    served: int
    total: int
    success_rate: float
    aborts: int
    time_to_abort_median: Optional[int]
    work_saved_total: int
    false_interventions: int


def _false(byseed, a_by_seed, tol):
    f = 0
    for seed, r in byseed.items():
        a_ok = {row.order_id for row in a_by_seed[seed].served()
                if (row.lateness_min or 0) <= tol}
        for oid, counts in r.interventions_by_order.items():
            if oid in a_ok:
                f += sum(counts.values())
    return f


def run_abort_path(cfg: AbortConfig) -> "AbortReport":
    recipes = load_recipes()
    conf = load_config()
    conf["injection"] = {"breakage_rate": cfg.breakage_rate,
                         "cancellation_rate": cfg.cancellation_rate}
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])

    results: dict[str, dict[int, RunResult]] = {a: {} for a in ARMS}
    for seed in cfg.seeds:
        for arm in ARMS:
            k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                              horizon=cfg.horizon, lam=lam, injection=True, config=conf)
            results[arm][seed] = Runner(
                k.state, make_arm(arm), run_id=f"abort-{arm}-{seed}",
                lateness_tolerance=cfg.tolerance).run()

    a_by_seed = results["A"]
    summaries = []
    for arm in ARMS:
        byseed = results[arm]
        served = sum(len(r.served()) for r in byseed.values())
        total = sum(len(r.rows) for r in byseed.values())
        ttas = [e.sim_time - e.first_error_sim
                for r in byseed.values() for e in r.abort_events
                if e.first_error_sim is not None]
        work = sum(e.work_saved for r in byseed.values() for e in r.abort_events)
        summaries.append(ArmAbort(
            arm=arm, served=served, total=total,
            success_rate=served / total if total else 0.0,
            aborts=sum(len(r.abort_events) for r in byseed.values()),
            time_to_abort_median=percentile(ttas, 0.5),
            work_saved_total=work,
            false_interventions=_false(byseed, a_by_seed, cfg.tolerance),
        ))
    return AbortReport(summaries=summaries)


@dataclass
class AbortReport:
    summaries: list[ArmAbort]

    def text(self) -> str:
        lines = ["ABORT PATH (stage 5, rho=0.9, injection on)", "",
                 f"  {'arm':8s} {'succ':>5s} {'aborts':>7s} {'tta_med':>8s} "
                 f"{'work_saved':>11s} {'false':>6s}"]
        for s in self.summaries:
            lines.append(f"  {s.arm:8s} {s.success_rate:5.0%} {s.aborts:7d} "
                         f"{str(s.time_to_abort_median):>8s} {s.work_saved_total:11d} "
                         f"{s.false_interventions:6d}")
        lines += ["", "tta_med = median sim-minutes from first error receipt to abort",
                  "work_saved = total undone nominal minutes at abort (cooking avoided)"]
        return "\n".join(lines)


def main() -> int:
    report = run_abort_path(AbortConfig())
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "abort_path")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"arms": [vars(s) for s in report.summaries]}, fh, indent=2)
    print(f"\nwrote {outdir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
