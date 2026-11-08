"""Loaded multi-cook system: does live repair RECLAIM real time, not just a proxy?

Running orders one-at-a-time, "reclaimed time" is only potential -- a freed cook
has nothing to do. Here N cooks share contended stations (one oven, limited
stoves) under Poisson load, and the single oven is BROKEN from the start, so every
oven dish (roast_chicken's 40-min bake, tasting_menu) is a head-of-line blocker.

Two arms on the identical workload (paired by seed):
* no-arch: the orchestrator cannot act mid-run (recovery off). A cook hits the
  broken oven, gives up the bake, and the order never completes; oven dishes are
  lost and their cooks/queue slots churn.
* arch: the orchestrator reads the `station_broken` receipt, schedules ONE repair
  (delay D), parks the affected orders and frees their cooks to pivot; when the
  oven returns, the parked oven dishes resume and complete.

We report, per arm and as arch-vs-no-arch recovery:
* average subagent run time  -- mean per-order residence (arrival -> served, or ->
  end-of-sim if never served);
* total sim run time         -- the run's final clock;
* recovered time per run     -- mean per-order residence saved by the architecture;
* recovered time whole sim   -- total residence saved, and the goodput gained.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from experiments.common import lam_for_rho
from jobshop.state import StepType
from kitchen.build import build_kitchen, load_config, load_recipes
from monitor.gate import Action, Verdict
from orchestrator.arms import make_arm
from orchestrator.runner import RecoveryConfig, Runner

class ArmRecoverOnReceipt:
    """Early-detection controller. It fires on EXACTLY the condition the late arm
    recovers at end-of-job -- a `station_broken` on the repairable station, or a
    depletion of the scarce required item -- but at the moment that receipt lands,
    not at end-of-job. Everything else returns NONE, so the cook is never aborted
    for a transient or non-recoverable receipt (which would otherwise confound
    'earlier detection' with 'more aggressive aborting'). Same recovery powers as
    the late arm; only the detection TIMING differs -- the quantity 5.5 isolates."""
    name = "early-recovery"
    dispatch = "fifo"

    def __init__(self, repair_station=None, scarce_item=None):
        self.repair_station = repair_station
        self.scarce_item = scarce_item

    def evaluate(self, state, ledger, receipt) -> Verdict:
        if receipt.status == "error":
            body = ledger.result_body(receipt.result_ref) or {}
            broken = (receipt.error_type == "station_broken"
                      and body.get("station_type") == self.repair_station)
            depleted = (receipt.error_type in ("insufficient", "not_found")
                        and body.get("item") == self.scarce_item)
            if broken or depleted:
                return Verdict(Action.ABORT_REPLAN, "stuck",
                               "recoverable blocker on the receipt", "recover")
        return Verdict(Action.NONE, "other", "ok / not a recoverable blocker")


@dataclass
class LCfg:
    seeds: tuple = (101, 202, 303, 404, 505)
    n_cooks: int = 4
    n_orders: int = 60
    rho: float = 0.8
    horizon: int = 6000
    repair_delay: int = 25
    scarce_item: str = "parmesan"        # no substitute -> forces a restock, not a swap


def _fetches(recipe, item):
    return any(s.type is StepType.FETCH and s.key == item for s in recipe.steps)


def _build(seed: int, cfg: LCfg, conf: dict, lam: float):
    conf = dict(conf)
    conf["stock"] = dict(conf["stock"])
    conf["stock"][cfg.scarce_item] = {"qty": 0}          # scarce, no auto-restock
    k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                      horizon=cfg.horizon, lam=lam, injection=False, config=conf)
    for uid in k.state.station_types.get("oven", []):    # the one oven is down
        k.state.stations[uid].broken = True
    for job in k.state.jobs.values():                    # scarce item is REQUIRED,
        if _fetches(job.recipe, cfg.scarce_item):        # so serve blocks until a
            job.required_items = set(job.required_items) | {cfg.scarce_item}  # restock
    return k


def _run_arm(k, arm, recovery):
    # force identical FIFO dispatch across arms, so the only differences are (a)
    # whether recovery tools exist and (b) WHEN the blocker is detected -- never
    # the scheduling/dispatch policy.
    r = Runner(k.state, arm, run_id="loaded", recovery=recovery,
               lateness_tolerance=10, dispatch="fifo")
    r.result = r.run()
    return r


def _residences(res, oven_recipes, scarce_recipes):
    """Per order: arrival->served, or arrival->end-of-sim if never served. Flag
    oven dishes (blocked by the broken oven) and scarce dishes (blocked by the
    out-of-stock item) -- the two blockers repair and restock respectively clear."""
    out = {}
    for row in res.rows:
        if row.arrived_at is None:
            continue
        end = row.served_at if row.status == "served" else res.final_clock
        out[row.order_id] = dict(res=max(0, end - row.arrived_at),
                                 served=row.status == "served",
                                 oven=row.recipe in oven_recipes,
                                 scarce=row.recipe in scarce_recipes)
    return out


def run_loaded(cfg: LCfg = None) -> dict:
    cfg = cfg or LCfg()
    recipes = load_recipes()
    conf = load_config()
    oven_recipes = {r.recipe_id for r in recipes
                    if any(s.station_type == "oven" for s in r.steps)}
    scarce_recipes = {r.recipe_id for r in recipes if _fetches(r, cfg.scarce_item)}
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])

    def _recovery():
        return RecoveryConfig(repair_station="oven", scarce_item=cfg.scarce_item,
                              repair_delay=cfg.repair_delay)

    # Three arms on the IDENTICAL workload (paired by seed), identical FIFO dispatch:
    #   none  -- no recovery tools at all (reference)
    #   late  -- recovery tools, detection only at end-of-job (ArmA, blind mid-run)
    #   early -- recovery tools, detection on the blocking receipt
    # late - none isolates "recovery tools help"; early - late isolates "earlier
    # DETECTION helps, holding tools fixed" -- the quantity 5.5 must report.
    arms = [("none", None, lambda: make_arm("A")),
            ("late", True, lambda: make_arm("A")),
            ("early", True, lambda: ArmRecoverOnReceipt(repair_station="oven",
                                                        scarce_item=cfg.scarce_item))]

    agg = {n: [] for n, _, _ in arms}
    finals = {n: [] for n, _, _ in arms}
    recoveries = {n: 0 for n, _, _ in arms}
    res_by_seed = {n: {} for n, _, _ in arms}      # seed -> {oid: residence dict}
    for seed in cfg.seeds:
        for name, rec_on, mk in arms:
            rec = _recovery() if rec_on else None
            r = _run_arm(_build(seed, cfg, conf, lam), mk(), rec)
            res = _residences(r.result, oven_recipes, scarce_recipes)
            agg[name].append(res)
            finals[name].append(r.result.final_clock)
            recoveries[name] += len(r.result.recovery_events)
            res_by_seed[name][seed] = res

    def arm_stats(name):
        allo = [o for seed in agg[name] for o in seed.values()]
        def gp(sub):
            s = [o for o in allo if o[sub]]
            return round(sum(o["served"] for o in s) / max(1, len(s)), 3)
        n = len(allo)
        return dict(n_orders=n, avg_run_time=round(sum(o["res"] for o in allo) / max(1, n), 1),
                    total_sim_time=round(sum(finals[name]) / len(finals[name]), 0),
                    goodput=round(sum(o["served"] for o in allo) / max(1, n), 3),
                    oven_goodput=gp("oven"), scarce_goodput=gp("scarce"))

    def paired(a, b):
        """Mean (and total) per-order residence REDUCTION from arm a to arm b, over
        orders present in both arms at the same seed."""
        diffs = []
        for seed in cfg.seeds:
            ra, rb = res_by_seed[a][seed], res_by_seed[b][seed]
            for oid in ra.keys() & rb.keys():
                diffs.append(ra[oid]["res"] - rb[oid]["res"])
        return dict(per_run=round(sum(diffs) / max(1, len(diffs)), 1),
                    whole_sim=round(sum(diffs), 0), n=len(diffs))

    out = {"cfg": vars(cfg), "recoveries_issued": recoveries,
           "arms": {n: arm_stats(n) for n, _, _ in arms},
           "recovered_tools_late_vs_none": paired("none", "late"),
           "recovered_timing_early_vs_late": paired("late", "early")}
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "loaded")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    a = ev["arms"]
    def row(label, key, fmt):
        return f"  {label:28s} {a['none'][key]:>10{fmt}} {a['late'][key]:>10{fmt}} {a['early'][key]:>10{fmt}}"
    tools, timing = ev["recovered_tools_late_vs_none"], ev["recovered_timing_early_vs_late"]
    L = [f"LOADED MULTI-COOK (broken oven + scarce {ev['cfg']['scarce_item']}, "
         f"{ev['cfg']['n_cooks']} cooks, rho={ev['cfg']['rho']}) -- recovery tools held fixed;",
         "  only detection TIMING differs between 'late' (end-of-job) and 'early' (on the receipt).",
         f"  {'metric':28s} {'none':>10s} {'late':>10s} {'early':>10s}",
         row("avg subagent run time", "avg_run_time", ".1f"),
         row("total sim run time", "total_sim_time", ".0f"),
         row("goodput (all)", "goodput", ".2f"),
         row("goodput (oven, repair)", "oven_goodput", ".2f"),
         row("goodput (scarce, restock)", "scarce_goodput", ".2f"),
         "",
         f"  recovery TOOLS (late - none)       : {tools['per_run']:.1f} sim-min/order "
         f"({tools['whole_sim']:.0f} total over n={tools['n']})",
         f"  earlier DETECTION (early - late)   : {timing['per_run']:.1f} sim-min/order "
         f"({timing['whole_sim']:.0f} total over n={timing['n']})  <- isolates the receipt timing"]
    return "\n".join(L)


def main() -> int:
    print(report_text(run_loaded()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
