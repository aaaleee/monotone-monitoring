"""Responsiveness, in the full kitchen -- through the signed ledger and the real
arms, not a standalone sim.

A scarce, no-substitute item (parmesan) is kept empty. Any order needing it
stocks out mid-recipe. Recovery is a demand-driven restock with supplier latency
D (jobshop.stock.request_restock); the order parks and resumes when the item
lands. The reaction asymmetry is NOT hard-coded -- it falls out of each arm's
information access:

* C / C-minus read receipts, so the gate fires on the stockout receipt and the
  restock is placed immediately (reaction ~0);
* A sees only the final report, so it learns the order is blocked only when the
  cook finishes the recipe and the serve fails -- the restock is placed late.

Metrics are latency/interactivity: reaction latency (stockout -> restock placed),
recovery latency (stockout -> item back), and system order latency (arrival ->
served) across ALL orders -- what every user feels when a cook is tied up.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from typing import Optional

from experiments.common import lam_for_rho, percentile
from kitchen.build import build_kitchen, load_config, load_recipes
from cook.scripted import ScriptedCook
from orchestrator.arms import make_arm
from orchestrator.runner import RecoveryConfig, Runner

ARMS = ("A", "B", "C-minus", "C")


@dataclass
class RespConfig:
    scarce_item: str = "parmesan"
    seeds: tuple[int, ...] = (101, 202, 303)
    n_cooks: int = 4
    n_orders: int = 80
    rho: float = 0.9
    horizon: int = 12000
    delay_mu: float = 2.8
    delay_sigma: float = 0.6
    stall_lag: int = 30            # cook self-report lag (frozen under end-of-job)
    restock_qty: int = 1           # low -> each order stocks out (real stockout pressure)


def _prep_kitchen(seed: int, cfg: RespConfig):
    conf = copy.deepcopy(load_config())
    recipes = load_recipes()
    # Make EVERY item abundant except the scarce one, so the only stockout in the
    # whole run is the designated scarce item. (The scripted cook treats any
    # unsubstitutable item as a dead end, so a transient stockout of an ordinary
    # ingredient would otherwise fail unrelated orders and muddy the comparison.)
    for it in list(conf["stock"]):
        conf["stock"][it] = {"qty": 9999, "restock_every": 60, "restock_qty": 9999}
    conf["stock"][cfg.scarce_item] = {"qty": 0}
    lam = lam_for_rho(cfg.rho, cfg.n_cooks, recipes, conf["mix"])
    k = build_kitchen(run_seed=seed, n_cooks=cfg.n_cooks, n_orders=cfg.n_orders,
                      horizon=cfg.horizon, lam=lam, config=conf, recipes=recipes)
    # mark every order that needs the scarce item so its serve is blocked on it
    for job in k.state.jobs.values():
        if any(s.key == cfg.scarce_item for s in job.recipe.steps):
            job.required_items.add(cfg.scarce_item)
    return k


@dataclass
class ArmResp:
    arm: str
    recoveries: int
    reaction_median: Optional[int]
    reaction_p95: Optional[int]
    recovery_median: Optional[int]
    order_latency_mean: Optional[float]
    order_latency_p95: Optional[int]
    served: int
    total: int


def run_responsiveness(cfg: Optional[RespConfig] = None) -> "RespReport":
    cfg = cfg or RespConfig()
    rows = {a: [] for a in ARMS}
    for arm in ARMS:
        react, recov, olat, served, total, nrec = [], [], [], 0, 0, 0
        for seed in cfg.seeds:
            k = _prep_kitchen(seed, cfg)
            rec = RecoveryConfig(scarce_item=cfg.scarce_item, qty=cfg.restock_qty,
                                 delay_mu=cfg.delay_mu, delay_sigma=cfg.delay_sigma,
                                 seed=seed)
            cook = ScriptedCook(give_up_on_dead_end=True, stall_on_stockout=cfg.stall_lag)
            # FIFO for every arm: least-slack dispatch needs a duration prior and
            # is a confound (and harmful here), so the only thing that differs is
            # WHEN each arm reacts to the stockout -- the responsiveness question.
            r = Runner(k.state, make_arm(arm), run_id=f"resp-{arm}-{seed}",
                       recovery=rec, cook=cook, dispatch="fifo").run()
            react += r.reaction_latencies()
            recov += r.recovery_latencies()
            nrec += len(r.recovery_events)
            olat += [row.served_at - row.arrived_at for row in r.served()
                     if row.served_at is not None]
            served += len(r.served()); total += len(r.rows)
        rows[arm] = ArmResp(
            arm=arm, recoveries=nrec,
            reaction_median=percentile(react, 0.5), reaction_p95=percentile(react, 0.95),
            recovery_median=percentile(recov, 0.5),
            order_latency_mean=(sum(olat) / len(olat)) if olat else None,
            order_latency_p95=percentile(olat, 0.95),
            served=served, total=total)
    return RespReport(cfg=cfg, arms=[rows[a] for a in ARMS])


@dataclass
class RespReport:
    cfg: RespConfig
    arms: list[ArmResp]

    def text(self) -> str:
        lines = ["RESPONSIVENESS IN THE KITCHEN (signed ledger, real arms)", "",
                 f"  scarce item: {self.cfg.scarce_item} (no substitute, kept empty)", "",
                 f"  {'arm':8s} {'recov':>6s} {'react_med':>10s} {'react_p95':>10s} "
                 f"{'recov_med':>10s} {'ordlat_mean':>12s} {'ordlat_p95':>11s} {'served':>8s}"]
        for m in self.arms:
            lines.append(f"  {m.arm:8s} {m.recoveries:>6d} "
                         f"{str(m.reaction_median):>10s} {str(m.reaction_p95):>10s} "
                         f"{str(m.recovery_median):>10s} "
                         f"{(('%.1f' % m.order_latency_mean) if m.order_latency_mean is not None else '-'):>12s} "
                         f"{str(m.order_latency_p95):>11s} {f'{m.served}/{m.total}':>8s}")
        lines += ["",
                  "react = stockout -> restock placed (the control-loop latency);",
                  "ordlat = arrival -> served across all orders (what every user feels)."]
        return "\n".join(lines)


def main() -> int:
    report = run_responsiveness()
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "responsiveness")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"arms": [vars(a) for a in report.arms]}, fh, indent=2)
    print(f"\nwrote {outdir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
