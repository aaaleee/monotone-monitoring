"""Stage 4 -- the utilization sweep (the headline).

rho x arms x repetitions. For each utilization rho we solve for the arrival rate,
run every arm on the same seeds (sharing a decision cache per seed when cooks are
live, so arms share a trajectory until they diverge), and report lateness p50/p95,
on-time rate, throughput, thrash and the false-intervention rate versus arm A.

Default cooks are scripted (free, fast) -- the scheduling claim does not depend
on cook quality, so this produces the real headline numbers at no cost; pass
``cook_mode="llm"`` to drive the live model through the shared cache.

Stop condition to continue past stage 4: C and C-minus beat A on p95 lateness at
rho >= 0.9 with a false-intervention rate <= 10%, and C beats B on thrash.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from cook.cache import DecisionCache
from experiments.common import (LiveCookSpec, lam_for_rho, make_cook_factory,
                                percentile)
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner, RunResult

ARMS = ("A", "B", "C-minus", "C")


@dataclass
class SweepConfig:
    rhos: tuple[float, ...] = (0.5, 0.7, 0.9, 1.0, 1.2)
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    n_cooks: int = 4
    n_orders: int = 60
    horizon: int = 8000
    tolerance: int = 10
    cook_mode: str = "scripted"
    live: Optional[LiveCookSpec] = None


@dataclass
class CellSummary:
    rho: float
    arm: str
    served: int
    total: int
    on_time_rate: float
    lat_p50: Optional[int]
    lat_p95: Optional[int]
    throughput_per_hour: float
    aborts: int
    false_interventions: int


def _false_interventions(results_by_seed, a_by_seed, tolerance):
    false = 0
    for seed, r in results_by_seed.items():
        a_ok = {row.order_id for row in a_by_seed[seed].served()
                if (row.lateness_min or 0) <= tolerance}
        for oid, counts in r.interventions_by_order.items():
            if oid in a_ok:
                false += sum(counts.values())
    return false


def run_sweep(cfg: SweepConfig) -> "SweepReport":
    recipes = load_recipes()
    conf = load_config()
    summaries: list[CellSummary] = []
    rows: list[dict] = []

    for rho in cfg.rhos:
        lam = lam_for_rho(rho, cfg.n_cooks, recipes, conf["mix"])
        # run every (arm, seed); share one cache per seed across arms (live mode)
        results: dict[str, dict[int, RunResult]] = {a: {} for a in ARMS}
        for seed in cfg.seeds:
            cache = DecisionCache() if cfg.cook_mode == "llm" else None
            for arm in ARMS:
                k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks,
                                  n_orders=cfg.n_orders, horizon=cfg.horizon,
                                  lam=lam, injection=False)
                factory = make_cook_factory(
                    cfg.cook_mode, tolerance=cfg.tolerance, cache=cache,
                    live=cfg.live)
                runner = Runner(k.state, make_arm(arm),
                                run_id=f"r{rho}-{arm}-{seed}",
                                lateness_tolerance=cfg.tolerance, cook=factory())
                results[arm][seed] = runner.run()
        a_by_seed = results["A"]
        for arm in ARMS:
            byseed = results[arm]
            lat = [row.lateness_min for r in byseed.values() for row in r.served()
                   if row.lateness_min is not None]
            on_time = sum(1 for x in lat if x <= cfg.tolerance)
            served = sum(len(r.served()) for r in byseed.values())
            total = sum(len(r.rows) for r in byseed.values())
            thru = sum((len(r.served()) / r.final_clock * 60) if r.final_clock else 0
                       for r in byseed.values()) / len(byseed)
            summaries.append(CellSummary(
                rho=rho, arm=arm, served=served, total=total,
                on_time_rate=(on_time / len(lat)) if lat else 0.0,
                lat_p50=percentile(lat, 0.5), lat_p95=percentile(lat, 0.95),
                throughput_per_hour=round(thru, 3),
                aborts=sum(r.aborts() for r in byseed.values()),
                false_interventions=_false_interventions(byseed, a_by_seed, cfg.tolerance),
            ))
            for seed, r in byseed.items():
                for row in r.rows:
                    rows.append({"rho": rho, "arm": arm, "seed": seed,
                                 "order_id": row.order_id, "recipe": row.recipe,
                                 "status": row.status, "lateness_min": row.lateness_min,
                                 "deadline": row.deadline})
    return SweepReport(cfg=cfg, summaries=summaries, rows=rows)


@dataclass
class SweepReport:
    cfg: SweepConfig
    summaries: list[CellSummary]
    rows: list[dict]

    def cell(self, rho: float, arm: str) -> CellSummary:
        return next(s for s in self.summaries if s.rho == rho and s.arm == arm)

    def stop_condition(self) -> tuple[bool, list[str]]:
        """C and C-minus beat A on p95 at rho>=0.9 with FI-rate<=10%, and C beats
        B on thrash (fewer aborts)."""
        notes = []
        ok = True
        for rho in [r for r in self.cfg.rhos if r >= 0.9]:
            a, b, cm, c = (self.cell(rho, x) for x in ARMS)
            for arm_s in (cm, c):
                beat = (arm_s.lat_p95 is not None and a.lat_p95 is not None
                        and arm_s.lat_p95 <= a.lat_p95)
                fi_rate = (arm_s.false_interventions / max(1, arm_s.served))
                within = fi_rate <= 0.10
                ok = ok and beat and within
                notes.append(f"rho={rho} {arm_s.arm}: p95 {arm_s.lat_p95} vs A "
                             f"{a.lat_p95} ({'ok' if beat else 'FAIL'}), "
                             f"fi/served={fi_rate:.0%} ({'ok' if within else 'FAIL'})")
            thrash_ok = c.aborts <= b.aborts
            ok = ok and thrash_ok
            notes.append(f"rho={rho} thrash: C aborts {c.aborts} <= B {b.aborts} "
                         f"({'ok' if thrash_ok else 'FAIL'})")
        return ok, notes

    def text(self) -> str:
        lines = ["UTILIZATION SWEEP (stage 4)", "",
                 f"  {'rho':>4s} {'arm':8s} {'succ':>5s} {'ontime':>6s} "
                 f"{'p50':>5s} {'p95':>5s} {'thru/h':>7s} {'aborts':>7s} {'false':>6s}"]
        for s in self.summaries:
            lines.append(f"  {s.rho:>4.1f} {s.arm:8s} "
                         f"{(s.served/s.total if s.total else 0):5.0%} "
                         f"{s.on_time_rate:6.0%} {str(s.lat_p50):>5s} {str(s.lat_p95):>5s} "
                         f"{s.throughput_per_hour:7.2f} {s.aborts:7d} "
                         f"{s.false_interventions:6d}")
        ok, notes = self.stop_condition()
        lines += ["", "STOP CONDITION (continue past stage 4?):"]
        lines += [f"  {n}" for n in notes]
        lines += ["", f"RESULT: {'PASS' if ok else 'FAIL'}"]
        return "\n".join(lines)


def write_outputs(report: SweepReport, outdir: str) -> None:
    import csv
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "orders.csv"), "w", newline="") as fh:
        if report.rows:
            w = csv.DictWriter(fh, fieldnames=list(report.rows[0].keys()))
            w.writeheader()
            w.writerows(report.rows)
    ok, notes = report.stop_condition()
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"stop_condition_pass": ok, "notes": notes,
                   "cells": [vars(s) for s in report.summaries]}, fh, indent=2)


def main() -> int:
    report = run_sweep(SweepConfig())
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "sweep")
    write_outputs(report, outdir)
    print(f"\nwrote {outdir}/orders.csv and summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
