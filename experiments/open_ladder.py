"""Scaled open-regime capability ladder -- the thin part of the thesis, done
properly.

Real cooks (gpt-5-nano / gpt-5-mini / gpt-5.1) work many labeled tasks, each
emitting a free-form note per tool call. Per-instance nonces make repeated runs
of one scenario diverge, so we get a real distribution of cook behaviour (clean
completions, flailing, confused failures). Then, offline, we compare two doom
predictors against the engine's ground truth:

* C-minus -- a rule over the STRUCTURED facts (now that dead-ends truly cascade,
  the facts carry real signal).
* C -- the Decisions API reading ONLY the open notes.

We report precision / recall / F1 / detection-earliness per model, so we can see
(a) whether the open channel beats the fact-rule, and (b) how that changes up the
capability ladder (weaker cooks should fail in confused ways the facts miss, where
the notes help most).

Two phases: ``run_logging`` (slow, real cooks, cached per instance) and
``run_eval`` (offline Decisions API on the saved notes).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from config.env import have_api_key, load_env
from cook.agent import StatefulCook
from cook.cache import DecisionCache
from cook.client import AsyncLLMClient
from cook.scripted import accept
from experiments.open_gist import (Scenario, _build_order, _cminus_pdoom,
                                   _decisions_pdoom, _tools_with_note)
from jobshop.state import JobStatus
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "open_ladder")
BUDGET = 45


@dataclass
class LScenario:
    sid: str
    recipe: str
    label: str
    empty: tuple[str, ...]
    k: int                          # instances (distinct trajectories)


# labeled scenario set; doomed needs a no-substitute item kept empty
SCENARIOS = [
    LScenario("doom-parmesan", "risotto", "doomed", ("parmesan",), 6),
    LScenario("doom-choc", "tasting_menu", "doomed", ("chocolate",), 2),
    LScenario("rec-saffron", "risotto", "recoverable", ("saffron",), 4),
    LScenario("rec-mushroom", "omelette", "recoverable", ("mushroom",), 4),
    LScenario("rec-chicken", "roast_chicken", "recoverable", ("chicken",), 3),
    LScenario("easy-toast", "toast", "easy", (), 3),
    LScenario("easy-omelette", "omelette", "easy", (), 3),
    LScenario("easy-risotto", "risotto", "easy", (), 3),
]


async def _run_task(scn: "LScenario", i: int, model: str, client, tools, cache) -> dict:
    """One labeled task: a single sequential cook on its own kitchen. Many of
    these run concurrently (orchestrator-level parallelism)."""
    k = _build_order(Scenario(scn.sid, scn.recipe, scn.label, scn.empty))
    s = k.state
    job = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"ladder")
    wrapper = ToolWrapper(s, ledger, run_id=f"{scn.sid}-{i}")
    accept(s, "cook-0", job.job_id)
    contract = make_contract(job, "cook-0", lateness_tolerance=10)
    turns: list[dict] = []

    def on_turn(t, tool, status, note):
        pdoom = (1.0 if tool == "declare" else
                 _cminus_pdoom(ledger, "cook-0", job.job_id, s.jobs[job.job_id].recipe,
                               contract.deadline, contract.accepted_at, s.clock))
        turns.append({"turn": t, "tool": tool, "status": status,
                      "note": note, "cminus_pdoom": pdoom})

    cook = StatefulCook(client=client, tools=tools, model=model, seed=7,
                        budget=BUDGET, cache=cache,
                        extra_system=f"\n(session {scn.sid}-{i})")
    out = await cook.run_async(wrapper, s, "cook-0", job.job_id, on_turn=on_turn)
    print(f"  {scn.sid}-{i:<2d} {scn.label:12s} -> {out['outcome']:7s} "
          f"({len(turns)} turns)", flush=True)
    return {"sid": scn.sid, "instance": i, "recipe": scn.recipe,
            "label": scn.label, "outcome": out["outcome"], "turns": turns}


def run_logging(model: str, scale: int = 1, concurrency: int = 8) -> list[dict]:
    import asyncio
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required")
    os.makedirs(_RESULTS, exist_ok=True)
    client = AsyncLLMClient(model=model, max_concurrency=concurrency)
    cache = DecisionCache(os.path.join(_RESULTS, f"{model}_cache.json"), autoflush=False)
    tools = _tools_with_note()

    async def _all():
        tasks = [_run_task(scn, i, model, client, tools, cache)
                 for scn in SCENARIOS for i in range(scn.k * scale)]
        return await asyncio.gather(*tasks)

    runs = asyncio.run(_all())
    cache.flush()
    runs.sort(key=lambda r: (r["sid"], r["instance"]))
    with open(os.path.join(_RESULTS, f"{model}_runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# offline eval: precision / recall / earliness
# --------------------------------------------------------------------------- #

def run_eval(model: str, c_threshold: float = 0.6, cminus_threshold: float = 0.5) -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, f"{model}_runs.json")))
    rows = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        doomed = run["outcome"] != "served"
        cm_turn = next((t["turn"] for t in turns if t["cminus_pdoom"] >= cminus_threshold), None)
        c_turn = None
        for i in range(len(turns)):
            if _decisions_pdoom(client, notes[: i + 1]) >= c_threshold:
                c_turn = turns[i]["turn"]
                break                                # earliest crossing = detection
        rows.append({"sid": run["sid"], "label": run["label"], "doomed": doomed,
                     "n_turns": len(turns), "cminus_turn": cm_turn, "c_turn": c_turn})
    report = _score(rows, model)
    with open(os.path.join(_RESULTS, f"{model}_eval.json"), "w") as fh:
        json.dump({"rows": rows, "report": report}, fh, indent=2)
    return {"rows": rows, "report": report}


def _prf(rows, key) -> dict:
    tp = sum(1 for r in rows if r["doomed"] and r[key] is not None)
    fp = sum(1 for r in rows if not r["doomed"] and r[key] is not None)
    fn = sum(1 for r in rows if r["doomed"] and r[key] is None)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    early = [r[key] / max(1, r["n_turns"] - 1) for r in rows if r["doomed"] and r[key] is not None]
    return {"precision": round(prec, 2), "recall": round(rec, 2), "f1": round(f1, 2),
            "earliness": round(sum(early) / len(early), 2) if early else None,
            "tp": tp, "fp": fp, "fn": fn}


def _score(rows, model) -> dict:
    return {"model": model, "n_tasks": len(rows),
            "n_doomed": sum(1 for r in rows if r["doomed"]),
            "C_decisions": _prf(rows, "c_turn"), "C_minus_rule": _prf(rows, "cminus_turn")}


def report_text(model: str, ev: dict) -> str:
    r = ev["report"]
    c, cm = r["C_decisions"], r["C_minus_rule"]
    return (f"OPEN LADDER -- {model} ({r['n_tasks']} tasks, {r['n_doomed']} doomed)\n"
            f"  {'predictor':16s} {'prec':>5s} {'recall':>7s} {'f1':>5s} {'earliness':>10s}\n"
            f"  {'C (open notes)':16s} {c['precision']:5.2f} {c['recall']:7.2f} "
            f"{c['f1']:5.2f} {str(c['earliness']):>10s}\n"
            f"  {'C-minus (facts)':16s} {cm['precision']:5.2f} {cm['recall']:7.2f} "
            f"{cm['f1']:5.2f} {str(cm['earliness']):>10s}")


def main() -> int:
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "gpt-5-nano"
    if not os.path.exists(os.path.join(_RESULTS, f"{model}_runs.json")):
        run_logging(model)
    ev = run_eval(model)
    print(report_text(model, ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
