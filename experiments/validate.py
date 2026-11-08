"""Stage 1 -- pipeline validation, no API.

Runs the scripted deterministic cook through all four arms on a seeded synthetic
failure set and asserts the metrics code, the hash chain and the replay/
determinism behave, and that the arms produce the expected ordering. Two
scenarios separate the two claims cleanly:

* **load** (injection off): pure contention. The scheduling claim -- least-slack
  dispatch (C/C-minus) beats FIFO (A) on the p95 lateness tail, A never
  intervenes, everyone serves.
* **faults** (breakage + cancellation on): the failure-handling claim -- naive
  kill-on-error (B) thrashes and fires on orders A served on time (high
  false-intervention rate), while the calibrated/monotone arms keep success up
  with far fewer, better-targeted interventions.

Exit (the gate for every later stage): all hard checks pass. ``run_validation``
returns a :class:`ValidationReport`; ``main`` prints it and writes per-order CSV
plus a JSON summary.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from cook.scripted import ScriptedCook
from kitchen.build import build_kitchen, load_config
from orchestrator.arms import make_arm
from orchestrator.runner import Runner, RunResult

ARMS = ("A", "B", "C-minus", "C")


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #

@dataclass
class ValidationConfig:
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505)
    n_cooks: int = 4
    n_orders: int = 40
    horizon: int = 6000
    load_lam: float = 0.45          # heavy enough to make a backlog
    fault_lam: float = 0.30
    tolerance: int = 10
    breakage_rate: float = 0.25
    cancellation_rate: float = 0.10
    c_false_intervention_ceiling: float = 0.5   # soft: reported, lenient bound


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def pct(xs, q: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


@dataclass
class ArmSummary:
    arm: str
    total: int
    served: int
    success_rate: float
    on_time_rate: float
    lat_p50: Optional[int]
    lat_p95: Optional[int]
    aborts: int
    interventions: int
    false_interventions: int
    false_intervention_rate: float


def _pool_lateness(results: list[RunResult]) -> list[int]:
    return [row.lateness_min for r in results for row in r.served()
            if row.lateness_min is not None]


def summarize(arm: str, results: list[RunResult],
              a_by_seed: dict[int, RunResult], seeds, tolerance: int) -> ArmSummary:
    total = sum(len(r.rows) for r in results)
    served = sum(len(r.served()) for r in results)
    lat = _pool_lateness(results)
    on_time = sum(1 for x in lat if x <= tolerance)
    aborts = sum(r.aborts() for r in results)
    interventions = sum(r.total_interventions() for r in results)
    false, total_int = _false_intervention_counts(
        dict(zip(seeds, results)), a_by_seed, tolerance)
    return ArmSummary(
        arm=arm, total=total, served=served,
        success_rate=served / total if total else 0.0,
        on_time_rate=(on_time / len(lat)) if lat else 0.0,
        lat_p50=pct(lat, 0.5), lat_p95=pct(lat, 0.95),
        aborts=aborts, interventions=interventions,
        false_interventions=false,
        false_intervention_rate=(false / total_int) if total_int else 0.0,
    )


def _false_intervention_counts(by_seed: dict[int, RunResult],
                               a_by_seed: dict[int, RunResult],
                               tolerance: int) -> tuple[int, int]:
    """(false, total) interventions: false = aborts/reroutes on orders arm A
    served within tolerance on the same seed. The absolute false count is the
    robust comparison -- a rate over a handful of C interventions is noise."""
    false = 0
    total = 0
    for seed, result in by_seed.items():
        a_ok = {row.order_id for row in a_by_seed[seed].served()
                if (row.lateness_min or 0) <= tolerance}
        for oid, counts in result.interventions_by_order.items():
            n = sum(counts.values())
            total += n
            if oid in a_ok:
                false += n
    return false, total


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #

def run_cell(seed: int, arm_name: str, *, injection: bool, cfg: ValidationConfig,
             cook: Optional[ScriptedCook] = None) -> Runner:
    kconf = load_config()
    kconf["injection"] = {"breakage_rate": cfg.breakage_rate,
                          "cancellation_rate": cfg.cancellation_rate}
    k = build_kitchen(
        run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
        horizon=cfg.horizon,
        lam=cfg.fault_lam if injection else cfg.load_lam,
        injection=injection, config=kconf,
    )
    runner = Runner(k.state, make_arm(arm_name), run_id=f"{arm_name}-{seed}",
                    lateness_tolerance=cfg.tolerance, cook=cook or ScriptedCook())
    runner.result = runner.run()        # cache for the caller
    return runner


def _run_scenario(injection: bool, cfg: ValidationConfig) -> dict[str, dict[int, Runner]]:
    return {arm: {seed: run_cell(seed, arm, injection=injection, cfg=cfg)
                  for seed in cfg.seeds}
            for arm in ARMS}


def _summaries(runners: dict[str, dict[int, Runner]], cfg: ValidationConfig
               ) -> dict[str, ArmSummary]:
    a_by_seed = {s: runners["A"][s].result for s in cfg.seeds}
    out = {}
    for arm in ARMS:
        results = [runners[arm][s].result for s in cfg.seeds]
        out[arm] = summarize(arm, results, a_by_seed, cfg.seeds, cfg.tolerance)
    return out


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    hard: bool = True


@dataclass
class ValidationReport:
    load: dict[str, ArmSummary]
    faults: dict[str, ArmSummary]
    checks: list[Check]
    rows: list[dict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.hard)

    def summary_text(self) -> str:
        lines = ["PIPELINE VALIDATION (stage 1)", ""]
        for name, table in (("LOAD (injection off)", self.load),
                            ("FAULTS (injection on)", self.faults)):
            lines.append(name)
            lines.append(f"  {'arm':8s} {'succ':>5s} {'ontime':>6s} "
                         f"{'p50':>5s} {'p95':>5s} {'aborts':>7s} "
                         f"{'false':>6s} {'fi-rate':>7s}")
            for arm in ARMS:
                s = table[arm]
                lines.append(f"  {arm:8s} {s.success_rate:5.0%} {s.on_time_rate:6.0%} "
                             f"{str(s.lat_p50):>5s} {str(s.lat_p95):>5s} "
                             f"{s.aborts:7d} {s.false_interventions:6d} "
                             f"{s.false_intervention_rate:7.0%}")
            lines.append("")
        lines.append("CHECKS")
        for c in self.checks:
            mark = "PASS" if c.passed else ("FAIL" if c.hard else "warn")
            lines.append(f"  [{mark}] {c.name}: {c.detail}")
        lines.append("")
        lines.append(f"RESULT: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #

def _chains_ok(runners) -> bool:
    return all(r.result.chain_ok for byseed in runners.values()
               for r in byseed.values())


def _trajectory_shared_until_first_error(a_runner: Runner, b_runner: Runner) -> tuple[bool, str]:
    """A and B share a FIFO trajectory until B's first error receipt (where B
    first diverges by aborting). Compare (tool, input_hash, status) prefixes."""
    a = a_runner.ledger.all_receipts()
    b = b_runner.ledger.all_receipts()
    first_err = next((i for i, r in enumerate(b) if r.status == "error"), None)
    if first_err is None:
        return True, "B hit no error (nothing to diverge on)"
    n = first_err + 1
    a_pre = [(r.tool, r.input_hash, r.status) for r in a[:n]]
    b_pre = [(r.tool, r.input_hash, r.status) for r in b[:n]]
    return a_pre == b_pre, f"shared prefix of {n} receipts up to B's first error"


def _build_checks(load, faults, load_runners, fault_runners, cfg) -> list[Check]:
    checks: list[Check] = []

    checks.append(Check("chains_valid_load", _chains_ok(load_runners),
                        "every load-scenario ledger verifies"))
    checks.append(Check("chains_valid_faults", _chains_ok(fault_runners),
                        "every faults-scenario ledger verifies"))

    # A never intervenes mid-run
    a_int = load["A"].interventions + faults["A"].interventions
    checks.append(Check("A_blind_midrun", a_int == 0,
                        f"arm A interventions = {a_int} (expected 0)"))

    # scheduling win on the load tail
    for arm in ("C-minus", "C"):
        ok = (load[arm].lat_p95 is not None and load["A"].lat_p95 is not None
              and load[arm].lat_p95 <= load["A"].lat_p95)
        checks.append(Check(f"{arm}_beats_FIFO_p95",
                            ok, f"{arm} p95={load[arm].lat_p95} vs A p95={load['A'].lat_p95}"))

    # everyone serves under pure load (soft: horizon may clip a few)
    all_serve = all(load[a].success_rate >= 0.95 for a in ARMS)
    checks.append(Check("load_success_high", all_serve,
                        "all arms serve >=95% under pure load",
                        hard=False))

    # B thrashes relative to C
    thrash = faults["B"].aborts > faults["C"].aborts and faults["B"].aborts > 0
    checks.append(Check("B_thrashes", thrash,
                        f"B aborts={faults['B'].aborts} > C aborts={faults['C'].aborts}"))

    # B makes far more false interventions than C in absolute terms (the price
    # of kill-on-error). Rates are noise at C's tiny intervention count.
    fi = faults["B"].false_interventions > faults["C"].false_interventions
    checks.append(Check("B_more_false_interventions", fi,
                        f"B false={faults['B'].false_interventions} "
                        f"> C false={faults['C'].false_interventions} "
                        f"(B rate {faults['B'].false_intervention_rate:.0%}, "
                        f"C rate {faults['C'].false_intervention_rate:.0%})"))

    # calibrated arms keep success up versus naive killing
    for arm in ("C", "C-minus"):
        ok = faults[arm].success_rate >= faults["B"].success_rate
        checks.append(Check(f"{arm}_success_ge_B", ok,
                            f"{arm} success={faults[arm].success_rate:.0%} "
                            f">= B success={faults['B'].success_rate:.0%}"))

    # C's false-intervention rate under a lenient ceiling (soft/reported)
    checks.append(Check("C_false_intervention_controlled",
                        faults["C"].false_intervention_rate <= cfg.c_false_intervention_ceiling,
                        f"C fi-rate={faults['C'].false_intervention_rate:.0%} "
                        f"<= {cfg.c_false_intervention_ceiling:.0%}", hard=False))

    # determinism: re-run one cell, identical rows
    s0 = cfg.seeds[0]
    r2 = run_cell(s0, "C", injection=True, cfg=cfg).result
    r1 = fault_runners["C"][s0].result
    same = [(x.order_id, x.status, x.lateness_min) for x in r1.rows] == \
           [(x.order_id, x.status, x.lateness_min) for x in r2.rows]
    checks.append(Check("determinism", same, "re-running arm C on one seed is identical"))

    # trajectory sharing (A vs B, FIFO, until B's first error)
    shared, detail = _trajectory_shared_until_first_error(
        load_runners["A"][s0], load_runners["B"][s0])
    checks.append(Check("A_B_share_trajectory", shared, detail))

    return checks


def _collect_rows(scenario: str, runners) -> list[dict]:
    rows = []
    for arm, byseed in runners.items():
        for seed, runner in byseed.items():
            for row in runner.result.rows:
                rows.append({
                    "scenario": scenario, "arm": arm, "seed": seed,
                    "order_id": row.order_id, "recipe": row.recipe, "kind": row.kind,
                    "arrived_at": row.arrived_at, "deadline": row.deadline,
                    "nominal_minutes": row.nominal_minutes,
                    "accepted_at": row.accepted_at, "served_at": row.served_at,
                    "lateness_min": row.lateness_min, "status": row.status,
                    "attempts": row.attempts,
                    "interventions": json.dumps(row.interventions),
                })
    return rows


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #

def run_validation(cfg: Optional[ValidationConfig] = None) -> ValidationReport:
    cfg = cfg or ValidationConfig()
    load_runners = _run_scenario(False, cfg)
    fault_runners = _run_scenario(True, cfg)
    load = _summaries(load_runners, cfg)
    faults = _summaries(fault_runners, cfg)
    checks = _build_checks(load, faults, load_runners, fault_runners, cfg)
    rows = _collect_rows("load", load_runners) + _collect_rows("faults", fault_runners)
    return ValidationReport(load=load, faults=faults, checks=checks, rows=rows)


def write_outputs(report: ValidationReport, outdir: str) -> None:
    import csv
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "orders.csv"), "w", newline="") as fh:
        if report.rows:
            w = csv.DictWriter(fh, fieldnames=list(report.rows[0].keys()))
            w.writeheader()
            w.writerows(report.rows)
    summary = {
        "passed": report.passed,
        "checks": [{"name": c.name, "passed": c.passed, "hard": c.hard,
                    "detail": c.detail} for c in report.checks],
        "load": {a: vars(report.load[a]) for a in report.load},
        "faults": {a: vars(report.faults[a]) for a in report.faults},
    }
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


def main() -> int:
    cfg = ValidationConfig()
    report = run_validation(cfg)
    print(report.summary_text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                          "results", "validate")
    write_outputs(report, outdir)
    print(f"\nwrote per-order rows and summary to {outdir}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
