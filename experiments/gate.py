"""Stage 2 -- model-selection gate.

For each cook model on the ladder (smallest first), run N=1, arm A, a batch of
clean orders (no injection, low utilization) and measure the on-time success
rate and tool-call reliability. Keep every model at or above the bar (default
90%); the smallest that clears is the default cook. If none clears, simplify the
recipes before touching the monitor.

This is the first stage that actually calls the model, so it is kept cheap by
default (fewer orders than the spec's 50; override on the CLI). Decisions are
cached, so a re-run of a cleared model is free.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from config.env import ModelLadder, have_api_key, load_env
from cook.cache import DecisionCache
from cook.client import AsyncLLMClient
from experiments.common import LiveCookSpec, lam_for_rho, make_cook_factory
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.arms import make_arm
from orchestrator.runner import Runner


@dataclass
class GateConfig:
    models: tuple[str, ...] = ("gpt-5-nano", "gpt-5-mini")
    n_orders: int = 12                 # spec uses 50; kept small for cost
    rho: float = 0.5
    horizon: int = 4000
    tolerance: int = 10
    seed: int = 7
    pass_bar: float = 0.90
    cache_dir: str = "results/gate/cache"


@dataclass
class ModelResult:
    model: str
    served: int
    total: int
    on_time: int
    on_time_rate: float
    parse_errors: int
    passed: bool


def run_model(model: str, cfg: GateConfig,
              client: Optional[AsyncLLMClient] = None) -> ModelResult:
    recipes = load_recipes()
    conf = load_config()
    lam = lam_for_rho(cfg.rho, 1, recipes, conf["mix"])
    client = client or AsyncLLMClient(model=model, max_concurrency=4)
    k = build_kitchen(run_seed=cfg.seed, n_cooks=1, n_orders=cfg.n_orders,
                      horizon=cfg.horizon, lam=lam, injection=False)
    cache = DecisionCache(os.path.join(cfg.cache_dir, f"{model}.json"))
    factory = make_cook_factory("llm", tolerance=cfg.tolerance, cache=cache,
                                live=LiveCookSpec(model=model, client=client,
                                                  seed=cfg.seed))
    runner = Runner(k.state, make_arm("A"), run_id=f"gate-{model}",
                    lateness_tolerance=cfg.tolerance, cook=factory())
    result = runner.run()
    served = result.served()
    on_time = sum(1 for r in served if (r.lateness_min or 0) <= cfg.tolerance)
    parse_errors = sum(1 for rc in runner.ledger.all_receipts()
                       if rc.error_type == "parse_error")
    rate = (on_time / len(result.rows)) if result.rows else 0.0
    return ModelResult(model=model, served=len(served), total=len(result.rows),
                       on_time=on_time, on_time_rate=rate, parse_errors=parse_errors,
                       passed=rate >= cfg.pass_bar)


@dataclass
class GateReport:
    results: list[ModelResult]
    default_cook: Optional[str]

    def text(self) -> str:
        lines = ["MODEL-SELECTION GATE (stage 2)", "",
                 f"  {'model':14s} {'served':>7s} {'ontime':>7s} {'rate':>6s} "
                 f"{'parse_err':>9s} {'pass':>5s}"]
        for r in self.results:
            lines.append(f"  {r.model:14s} {r.served:>3d}/{r.total:<3d}   "
                         f"{r.on_time:>7d} {r.on_time_rate:6.0%} {r.parse_errors:>9d} "
                         f"{'yes' if r.passed else 'no':>5s}")
        lines.append("")
        lines.append(f"default cook: {self.default_cook or '(none cleared the bar)'}")
        return "\n".join(lines)


def run_gate(cfg: GateConfig) -> GateReport:
    results = []
    default = None
    for model in cfg.models:               # one client per model string
        r = run_model(model, cfg)
        results.append(r)
        if r.passed and default is None:
            default = r.model
    return GateReport(results=results, default_cook=default)


def main() -> int:
    load_env()
    if not have_api_key():
        print("No OPENAI_API_KEY; the gate needs the live model. Aborting.")
        return 2
    cfg = GateConfig()
    report = run_gate(cfg)
    print(report.text())
    outdir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "gate")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump({"default_cook": report.default_cook,
                   "results": [vars(r) for r in report.results]}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
