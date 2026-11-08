"""Four-arm ledger on the axis that matters: latency / interactivity, not just
success rate.

Efficiency: wasted cook-minutes (time spent on orders that never served) and
reclaimed-vs-baseline (how much less the arm wastes than A, the no-architecture
baseline).

Interactivity, measured directly rather than inferred from a sum:
* engagement interval -- sim-time the orchestrator leaves a subagent unwatched.
  A only engages at completion (one long gap per order); streaming arms engage
  at every receipt (short gaps). mean + p95.
* reaction p95 -- the worst stretch a subagent spends off-track (from its first
  error receipt to the orchestrator acting, or to end-of-job if it never does).
* duty cycle -- fraction of cook-time spent on work that led to a served order
  (guards against B: tight cadence but thrash => low duty cycle).

Scripted cooks + injection on, so there are real failures to react to; free.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from experiments.common import lam_for_rho, percentile
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner

ARMS = ("A", "B", "C-minus", "C")
_TIMED_TOOLS = {"fetch", "prep", "cook", "assemble", "serve", "wait"}


@dataclass
class ICfg:
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 110)
    n_cooks: int = 6
    n_orders: int = 150
    rho: float = 0.9
    horizon: int = 20000
    tolerance: int = 10
    breakage_rate: float = 0.1
    cancellation_rate: float = 0.05
    real_api: bool = False          # arm C uses the real Decisions API (gated to
                                    # ambiguous turns by the gate) instead of the heuristic


def _build_arm(arm: str, real_api: bool):
    if arm == "C" and real_api:
        from openai import OpenAI
        from monitor.decisions import (ChainClassifier, DecisionsAPIClassifier,
                                        HeuristicClassifier)
        am = make_arm("C")
        # real Decisions API first, heuristic as the fallback if the beta API errs;
        # the gate still only consults it on turns a predicate can't settle
        am.monitor.classifier = ChainClassifier(
            [DecisionsAPIClassifier(client=OpenAI()), HeuristicClassifier()])
        return am
    return make_arm(arm)


# --------------------------------------------------------------------------- #
# per-order measurements from the signed ledger
# --------------------------------------------------------------------------- #

def _by_order(ledger) -> dict:
    """Index the ledger once (avoids an O(receipts^2) rescan per order)."""
    idx: dict = {}
    for r in ledger.all_receipts():
        idx.setdefault(r.order_id, []).append(r)
    return idx

def _cook_minutes(ledger, receipts) -> int:
    total = 0
    for r in receipts:
        if r.status == "ok" and r.tool in _TIMED_TOOLS:
            b = ledger.result_body(r.result_ref) or {}
            total += max(0, b.get("scheduled_until", r.sim_time) - r.sim_time)
    return total

def _first_error_sim(receipts) -> Optional[int]:
    errs = [r.sim_time for r in receipts if r.status == "error"]
    return min(errs) if errs else None

def _engagement_gaps(receipts, arm_name) -> list[int]:
    sims = sorted(r.sim_time for r in receipts)
    if len(sims) < 2:
        return []
    if arm_name == "A":
        return [sims[-1] - sims[0]]            # unwatched for the whole run
    return [b - a for a, b in zip(sims, sims[1:])]


@dataclass
class ArmIC:
    arm: str
    served: int
    total: int
    wasted_cook_min: int
    reclaimed_vs_A: int
    engage_mean: float
    engage_p95: Optional[int]
    reaction_p95: Optional[int]
    duty_cycle: float
    aborts: int
    false_aborts: int
    model_calls: int = 0            # classifier invocations (= API calls for real-api C)


def run_interactivity(cfg: Optional[ICfg] = None) -> "ICReport":
    cfg = cfg or ICfg()
    recipes = load_recipes()
    conf = load_config()
    # abundant stock so the ONLY failures are injected breakage/cancellation --
    # otherwise load-induced transient stockouts cascade (now that dead-ends are
    # real) and swamp the signal we want: reaction to a subagent going wrong.
    for it in list(conf["stock"]):
        conf["stock"][it] = {"qty": 9999, "restock_every": 60, "restock_qty": 9999}
    conf["injection"] = {"breakage_rate": cfg.breakage_rate,
                         "cancellation_rate": cfg.cancellation_rate}
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])

    if cfg.real_api:
        from config.env import load_env
        load_env()
    runners = {a: {} for a in ARMS}
    for seed in cfg.seeds:
        for arm in ARMS:
            k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                              horizon=cfg.horizon, lam=lam, injection=True, config=conf)
            r = Runner(k.state, _build_arm(arm, cfg.real_api), run_id=f"ic-{arm}-{seed}",
                       lateness_tolerance=cfg.tolerance)
            r.result = r.run()
            runners[arm][seed] = r

    wasted_A = sum(_wasted(runners["A"][s]) for s in cfg.seeds)
    a_ontime = {s: {row.order_id for row in runners["A"][s].result.served()
                    if (row.lateness_min or 0) <= cfg.tolerance} for s in cfg.seeds}

    out = []
    for arm in ARMS:
        served = total = wasted = aborts = false_ab = model_calls = 0
        gaps, reactions, prod_min, all_min = [], [], 0, 0
        for seed in cfg.seeds:
            run = runners[arm][seed]
            res = run.result
            served += len(res.served()); total += len(res.rows)
            aborts += res.aborts()
            if hasattr(run.arm, "monitor"):
                model_calls += run.arm.monitor.log.model_calls()
            inter_sim = _intervention_sims(res)
            idx = _by_order(run.ledger)
            for row in res.rows:
                rcpts = idx.get(row.order_id, [])
                cm = _cook_minutes(run.ledger, rcpts)
                all_min += cm
                if row.status == "served":
                    prod_min += cm
                else:
                    wasted += cm
                gaps += _engagement_gaps(rcpts, arm)
                fe = _first_error_sim(rcpts)
                if fe is not None and row.status != "served":   # genuinely off-track
                    react_at = inter_sim.get(row.order_id)
                    if react_at is None:            # never acted mid-run: learns at end
                        sims = [r.sim_time for r in rcpts]
                        react_at = max(sims) if sims else fe
                    reactions.append(max(0, react_at - fe))
                if row.order_id in a_ontime[seed] and (res.interventions_by_order.get(row.order_id)):
                    false_ab += 1
        out.append(ArmIC(
            arm=arm, served=served, total=total, wasted_cook_min=wasted,
            reclaimed_vs_A=wasted_A - wasted,
            engage_mean=round(sum(gaps) / len(gaps), 1) if gaps else 0.0,
            engage_p95=percentile(gaps, 0.95), reaction_p95=percentile(reactions, 0.95),
            duty_cycle=round(prod_min / all_min, 3) if all_min else 0.0,
            aborts=aborts, false_aborts=false_ab, model_calls=model_calls))
    return ICReport(cfg=cfg, arms=out)


def _wasted(runner) -> int:
    idx = _by_order(runner.ledger)
    return sum(_cook_minutes(runner.ledger, idx.get(row.order_id, []))
               for row in runner.result.rows if row.status != "served")

def _intervention_sims(res) -> dict:
    """earliest orchestrator action per order (abort or recovery)."""
    m = {}
    for e in res.abort_events:
        m[e.order_id] = min(m.get(e.order_id, e.sim_time), e.sim_time)
    for e in res.recovery_events:
        m[e.order_id] = min(m.get(e.order_id, e.reaction_time), e.reaction_time)
    return m


@dataclass
class ICReport:
    cfg: ICfg
    arms: list[ArmIC]

    def text(self) -> str:
        lines = ["FOUR-ARM LEDGER: efficiency + interactivity (rho=0.9, injection on)",
                 "  'without architecture' = A; 'with' = C-minus / C", "",
                 f"  {'arm':8s} {'succ':>5s} {'wasted':>7s} {'reclaimed':>9s} "
                 f"{'engage_mean':>11s} {'engage_p95':>10s} {'react_p95':>9s} "
                 f"{'duty':>5s} {'aborts':>7s} {'false':>6s} {'mdlcalls':>8s}"]
        for m in self.arms:
            lines.append(f"  {m.arm:8s} {(m.served/m.total if m.total else 0):5.0%} "
                         f"{m.wasted_cook_min:7d} {m.reclaimed_vs_A:9d} "
                         f"{m.engage_mean:11.1f} {str(m.engage_p95):>10s} "
                         f"{str(m.reaction_p95):>9s} {m.duty_cycle:5.0%} "
                         f"{m.aborts:7d} {m.false_aborts:6d} {m.model_calls:8d}")
        lines += ["",
                  "wasted/reclaimed = cook-minutes on non-served orders (vs A baseline);",
                  "engage = sim-min the orchestrator leaves a subagent unwatched (lower=more interactive);",
                  "react_p95 = worst stretch a subagent runs off-track before the orchestrator acts;",
                  "duty = cook-time fraction that led to a served order (guards vs thrash)."]
        return "\n".join(lines)


def main() -> int:
    report = run_interactivity()
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "interactivity")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"arms": [vars(a) for a in report.arms]}, fh, indent=2)
    print(f"\nwrote {outdir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
