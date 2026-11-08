"""Stage 6 -- the capability ladder.

The experiment's sharpest claim: as cooks get stronger, their *intra-agent*
reaction lag (how long one cook pursues a doomed plan before giving up) falls
toward zero, but the *inter-agent* benefit -- the monitor/orchestrator reacting
on one cook's receipts, and the A-vs-C lateness gap -- does not, because it does
not depend on cook strength.

Cook capability is swept with the scripted cook's ``reaction_lag`` /
``never_reacts`` knobs (a free, deterministic stand-in for a model ladder; the
same stage runs live by swapping in LLM cooks of different sizes). Reaction lag
is measured in cook-local steps, because a dead-end's retries cost ~0 sim-time --
it is the number of steps, not minutes, that a weak cook wastes.

Expected: arm A's reaction lag rises with the lag knob while arm C's stays flat
(the monitor aborts on the first provable receipt regardless of the cook), and
the A-vs-C p95 lateness gap is roughly constant across the ladder.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from cook.scripted import ScriptedCook
from experiments.common import lam_for_rho, percentile
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner


# capability rungs, strongest first: how many dead-end retries before giving up
LEVELS: tuple[tuple[str, dict], ...] = (
    ("lag0", {"reaction_lag": 0, "give_up_on_dead_end": True}),
    ("lag2", {"reaction_lag": 2, "give_up_on_dead_end": True}),
    ("lag5", {"reaction_lag": 5, "give_up_on_dead_end": True}),
    ("never", {"never_reacts": True, "give_up_on_dead_end": True}),
)


@dataclass
class LadderConfig:
    seeds: tuple[int, ...] = (101, 202, 303)
    n_cooks: int = 4
    n_orders: int = 50
    rho: float = 0.9
    horizon: int = 8000
    tolerance: int = 10
    # a guaranteed dead end isolates the reaction_lag knob: this no-substitute
    # item is emptied, so every order needing it is doomed by a stock dead-end
    # (not by station breakage, which the cook's capability knob doesn't govern).
    dead_end_item: str = "parmesan"


@dataclass
class Rung:
    level: str
    a_reaction_lag_median: Optional[int]   # cook-local steps
    a_never_reacted: float
    c_reaction_lag_median: Optional[int]
    a_p95: Optional[int]
    c_p95: Optional[int]
    gap_p95: Optional[int]                 # A p95 - C p95


def _empty_item(state, item: str) -> None:
    """Drain a stock item and cancel its restocks, so orders needing it dead-end."""
    import heapq
    from jobshop.state import EventKind
    if item in state.stock:
        state.stock[item].quantity = 0
        state.stock[item].restocks.clear()
    state.events = [e for e in state.events
                    if not (e.kind is EventKind.RESTOCK and e.payload.get("item") == item)]
    heapq.heapify(state.events)


def _first_doom_step(ledger, order_id, item) -> Optional[int]:
    """Cook step of the first error on the dead-end item -- the moment the plan
    is provably doomed (that item has no substitute). Earlier recoverable
    stockouts (e.g. saffron, which has a substitute) don't count."""
    errs = []
    for r in ledger.all_receipts():
        if r.order_id != order_id or r.status != "error":
            continue
        if (ledger.result_body(r.result_ref) or {}).get("item") == item:
            errs.append(r)
    return min(errs, key=lambda r: r.receipt_id).step if errs else None


def _declare_step(ledger, order_id) -> Optional[int]:
    decs = [r for r in ledger.all_receipts()
            if r.order_id == order_id and r.tool == "declare" and r.status == "ok"]
    return min(decs, key=lambda r: r.receipt_id).step if decs else None


def _arm_a_reaction(runner, result, item) -> tuple[list[int], int, int]:
    """Reaction lag for arm A (no monitor): the cook's own reaction. Population
    is every order that hit a dead-end fetch; the cook either gives up (declare,
    lag = declare_step - doom_step) or never does. Returns (lags, never, doomed).
    Whether the order later serves via the engine's unenforced consumes is
    irrelevant -- this measures reaction to the dead-end signal."""
    lags, never, doomed = [], 0, 0
    for row in result.rows:
        fe = _first_doom_step(runner.ledger, row.order_id, item)
        if fe is None:
            continue
        doomed += 1
        dec = _declare_step(runner.ledger, row.order_id)
        if dec is not None and dec >= fe:
            lags.append(dec - fe)
        else:
            never += 1
    return lags, never, doomed


def _arm_c_reaction(runner, result, item) -> list[int]:
    """Reaction lag for arm C: the monitor aborts on the first dead-end receipt,
    so lag = abort trigger step - doom step, regardless of the cook."""
    # keep the FIRST abort per order (attempt 1): its trigger step and the first
    # doom step are the same cook's lifetime step counter, so their difference is
    # meaningful (step is per-cook, not per-order)
    by_order: dict[str, int] = {}
    for e in result.abort_events:
        by_order.setdefault(e.order_id, e.trigger_step)
    lags = []
    for oid, trig in by_order.items():
        fe = _first_doom_step(runner.ledger, oid, item)
        if fe is not None and trig >= fe:
            lags.append(trig - fe)
    return lags


def run_ladder(cfg: LadderConfig) -> "LadderReport":
    recipes = load_recipes()
    conf = load_config()
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])

    rungs = []
    lag_rows: list[dict] = []           # per-doomed-order reaction lags, for the survival curve
    for level, cook_kw in LEVELS:
        a_lags, a_never, a_doomed = [], 0, 0
        c_lags = []
        a_lat, c_lat = [], []
        for seed in cfg.seeds:
            # arm A
            ka = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                               horizon=cfg.horizon, lam=lam, injection=False, config=conf)
            _empty_item(ka.state, cfg.dead_end_item)
            ra = Runner(ka.state, make_arm("A"), run_id=f"lad-A-{level}-{seed}",
                        lateness_tolerance=cfg.tolerance, cook=ScriptedCook(**cook_kw))
            resa = ra.run()
            lags, never, doomed = _arm_a_reaction(ra, resa, cfg.dead_end_item)
            a_lags += lags; a_never += never; a_doomed += doomed
            a_lat += [row.lateness_min for row in resa.served() if row.lateness_min is not None]
            # arm C
            kc = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                               horizon=cfg.horizon, lam=lam, injection=False, config=conf)
            _empty_item(kc.state, cfg.dead_end_item)
            rc = Runner(kc.state, make_arm("C"), run_id=f"lad-C-{level}-{seed}",
                        lateness_tolerance=cfg.tolerance, cook=ScriptedCook(**cook_kw))
            resc = rc.run()
            c_lags += _arm_c_reaction(rc, resc, cfg.dead_end_item)
            c_lat += [row.lateness_min for row in resc.served() if row.lateness_min is not None]
        # emit raw lags (reacted) and the never-reacted as censored rows
        for lag in a_lags:
            lag_rows.append({"level": level, "arm": "A", "reaction_lag": lag, "reacted": 1})
        for _ in range(a_never):
            lag_rows.append({"level": level, "arm": "A", "reaction_lag": "", "reacted": 0})
        for lag in c_lags:
            lag_rows.append({"level": level, "arm": "C", "reaction_lag": lag, "reacted": 1})
        a_p95, c_p95 = percentile(a_lat, 0.95), percentile(c_lat, 0.95)
        rungs.append(Rung(
            level=level,
            a_reaction_lag_median=percentile(a_lags, 0.5),
            a_never_reacted=(a_never / a_doomed) if a_doomed else 0.0,
            c_reaction_lag_median=percentile(c_lags, 0.5),
            a_p95=a_p95, c_p95=c_p95,
            gap_p95=(a_p95 - c_p95) if (a_p95 is not None and c_p95 is not None) else None,
        ))
    return LadderReport(rungs=rungs, lag_rows=lag_rows)


@dataclass
class LadderReport:
    rungs: list[Rung]
    lag_rows: list[dict] = field(default_factory=list)

    def text(self) -> str:
        lines = ["CAPABILITY LADDER (stage 6, rho=0.9, injection on)", "",
                 f"  {'level':7s} {'A_lag':>6s} {'A_never':>8s} {'C_lag':>6s} "
                 f"{'A_p95':>6s} {'C_p95':>6s} {'gap':>5s}",
                 "  (A_lag/C_lag = median intra-agent reaction lag in cook steps)"]
        for r in self.rungs:
            lines.append(f"  {r.level:7s} {str(r.a_reaction_lag_median):>6s} "
                         f"{r.a_never_reacted:8.0%} {str(r.c_reaction_lag_median):>6s} "
                         f"{str(r.a_p95):>6s} {str(r.c_p95):>6s} {str(r.gap_p95):>5s}")
        lines += ["", "expected: A_lag rises up the ladder, C_lag stays flat, gap ~constant"]
        return "\n".join(lines)


def main() -> int:
    report = run_ladder(LadderConfig())
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "ladder")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"rungs": [vars(r) for r in report.rungs]}, fh, indent=2)
    import csv
    with open(os.path.join(outdir, "lags.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["level", "arm", "reaction_lag", "reacted"])
        w.writeheader()
        w.writerows(report.lag_rows)
    print(f"\nwrote {outdir}/summary.json and lags.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
