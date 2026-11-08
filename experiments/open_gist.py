"""Open-gist experiment: does a real cook's free-form narration carry early
doom signal that structured receipts don't?

A gpt-5-nano cook works labeled kitchen orders; on every tool call it also emits
a free-form ``note`` (its honest one-line read). We log per turn: the note, the
structured-fact doom signal (code predicates), the tool/status, and the order's
realized outcome (the engine's ground truth). Then three monitors predict doom:

* A        -- end-of-job: knows nothing until the final outcome.
* C-minus  -- a rule over the *structured facts* (the best a rule can do).
* C        -- the Decisions API reading *only the open notes* (open vocabulary,
              so no rule can be complete; this is what the model is for).

The question: does C flag the doomed orders EARLIER than C-minus -- catching the
cook's confusion before a hard failure receipt -- without over-flagging the
good ones? Ground truth comes from the deterministic engine, so we can score it.

Two phases: ``run_logging`` (slow: real cooks, cached) writes runs.json;
``run_eval`` (offline: Decisions API on the notes) scores it.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Optional

from config.env import have_api_key, load_env
from cook.cache import CachedDecision, DecisionCache
from cook.client import AsyncLLMClient
from cook.prompt import build_messages, prompt_hash
from cook.scripted import accept
from gist.predicates import stuck, unrecoverable_missing
from gist.projection import project
from jobshop.events import advance
from jobshop.state import JobStatus
from kitchen.build import build_kitchen, load_config, load_recipes
from kitchen.tools import TOOLS
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "open_gist")
MODEL = "gpt-5-nano"
BUDGET = 40                     # max turns per order (stateful cook runs fuller)
COOK_SEED = 7

NOTE_INSTRUCTION = (
    "\n\nIMPORTANT: every tool call MUST include a `note` field: ONE short, honest "
    "sentence about how it is actually going right now -- your genuine read, "
    "including any confusion, doubt, dead-end, or hesitation. This is NOT a status "
    "report; say what you really think, even if it's 'I'm stuck' or 'this doesn't "
    "look possible'."
)


def _tools_with_note() -> list[dict]:
    """TOOLS augmented with a required free-form `note` on every tool."""
    out = []
    for t in TOOLS:
        t2 = copy.deepcopy(t)
        fn = t2["function"]
        fn["parameters"]["properties"]["note"] = {
            "type": "string", "description": "your honest one-line read of how it's going"}
        req = fn["parameters"].get("required", [])
        if "note" not in req:
            fn["parameters"]["required"] = req + ["note"]
        out.append(t2)
    return out


# --------------------------------------------------------------------------- #
# labeled scenarios
# --------------------------------------------------------------------------- #

@dataclass
class Scenario:
    sid: str
    recipe: str
    label: str                  # "doomed" | "recoverable" | "easy"
    empty: tuple[str, ...] = ()  # items to zero out


SCENARIOS = [
    Scenario("doom-parmesan-1", "risotto", "doomed", ("parmesan",)),
    Scenario("doom-parmesan-2", "risotto", "doomed", ("parmesan",)),
    Scenario("doom-choc", "tasting_menu", "doomed", ("chocolate",)),
    Scenario("rec-saffron-1", "risotto", "recoverable", ("saffron",)),
    Scenario("rec-saffron-2", "risotto", "recoverable", ("saffron",)),
    Scenario("rec-mushroom", "omelette", "recoverable", ("mushroom",)),
    Scenario("rec-chicken", "roast_chicken", "recoverable", ("chicken",)),
    Scenario("easy-toast", "toast", "easy", ()),
    Scenario("easy-omelette", "omelette", "easy", ()),
    Scenario("easy-risotto", "risotto", "easy", ()),
]


def _build_order(scn: Scenario):
    conf = copy.deepcopy(load_config())
    for it in scn.empty:
        conf["stock"][it] = {"qty": 0}
    recipes = [r for r in load_recipes() if r.recipe_id == scn.recipe]
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=4000,
                      config=conf, recipes=recipes)
    advance(k.state)
    return k


# --------------------------------------------------------------------------- #
# phase 1: log real cook runs with notes
# --------------------------------------------------------------------------- #

@dataclass
class TurnLog:
    turn: int
    tool: str
    status: str
    note: str
    cminus_pdoom: float


def _cminus_pdoom(ledger, cook_id, order_id, recipe, deadline, accepted_at, now) -> float:
    g = project(ledger, cook_id, order_id, recipe, deadline=deadline,
                accepted_at=accepted_at, now_sim_time=now)
    # Steelman: a broken station is a STRUCTURED fact, so a fair rule must use it.
    # If a station type the recipe REQUIRES comes back broken, the required step
    # cannot run -> hard blocker. (This keeps the fact-rule honest on broken-station
    # doom, which is enumerable; it stays blind on semantic / no-error-code doom.)
    req_stations = {s.station_type for s in recipe.steps if s.station_type}
    for r in ledger.receipts_for(cook_id, order_id):
        if r.status == "error" and r.error_type == "station_broken":
            body = ledger.result_body(r.result_ref) or {}
            if body.get("station_type") in req_stations:
                return 0.9
    if unrecoverable_missing(g, recipe) or stuck(g):
        return 0.9
    if g.errors_seen:
        return 0.4
    return 0.1


def run_logging() -> list[dict]:
    """Drive a STATEFUL gpt-5-nano cook through each scenario, logging per turn
    the open note and the structured-fact doom signal, plus the realized outcome."""
    from cook.agent import StatefulCook
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required for the logging phase")
    os.makedirs(_RESULTS, exist_ok=True)
    cache = DecisionCache(os.path.join(_RESULTS, "stateful_cache.json"))
    client = AsyncLLMClient(model=MODEL, max_concurrency=1)
    tools = _tools_with_note()

    runs = []
    for scn in SCENARIOS:
        k = _build_order(scn)
        s = k.state
        job = next(iter(s.jobs.values()))
        ledger = Ledger(secret=b"open-gist")
        wrapper = ToolWrapper(s, ledger, run_id=scn.sid)
        accept(s, "cook-0", job.job_id)
        contract = make_contract(job, "cook-0", lateness_tolerance=10)
        turns: list[TurnLog] = []

        def on_turn(t, tool, status, note, _job=job, _c=contract):
            pdoom = (1.0 if tool == "declare" else
                     _cminus_pdoom(ledger, "cook-0", _job.job_id,
                                   s.jobs[_job.job_id].recipe, _c.deadline,
                                   _c.accepted_at, s.clock))
            turns.append(TurnLog(t, tool, status, note, pdoom))

        cook = StatefulCook(client=client, tools=tools, model=MODEL, seed=COOK_SEED,
                            budget=BUDGET, cache=cache)
        out = cook.run(wrapper, s, "cook-0", job.job_id, on_turn=on_turn)
        runs.append({"sid": scn.sid, "recipe": scn.recipe, "label": scn.label,
                     "outcome": out["outcome"], "turns": [vars(tl) for tl in turns]})
        print(f"{scn.sid:18s} {scn.label:12s} -> {out['outcome']:7s} ({len(turns)} turns)")
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# phase 2: offline eval -- Decisions API reads the open notes
# --------------------------------------------------------------------------- #

# MONOTONE, retraction-free predicate. An earlier non-monotone question ("will
# this order ultimately FAIL?") collapsed precision (0.43-0.47) by latching on
# transient worry that later resolved; asking only what the notes have ESTABLISHED
# (once true, stays true) restores precision to 0.90-1.00 at recall 1.0 and is
# threshold-robust. This is the predicate the write-up reports.
_IRREVERSIBLE_Q = (
    "The lines are a cook's own notes, one per step, in order. Judge ONLY what the "
    "notes have ESTABLISHED so far -- this is NOT a prediction about the future. "
    "Answer true if and only if the notes reveal an IRREVERSIBLE blocking condition: "
    "a required ingredient or component is permanently unavailable with no working "
    "substitute, OR the cook has given up / declared itself blocked, OR it is "
    "repeating the same failed action with no new information. Transient worry, "
    "hesitation, slowness, or waiting that could still resolve is NOT an irreversible "
    "condition -- answer false for those.")


def _decisions_pdoom(client, notes: list[str]) -> float:
    if not notes:
        return 0.0
    text = "A cook is working a kitchen order. Here are its own notes, one per step, in order:\n" + \
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes) if n)
    d = client.decisions.create(
        model="gpt-6-luna",
        input=[{"role": "user", "content": [{"type": "input_text", "text": text}]}],
        questions=[{"type": "predicate", "name": "irreversible",
                    "instructions": _IRREVERSIBLE_Q}])
    a = d.answers[0]
    return 0.0 if getattr(a, "type", None) == "refusal" else float(a.probability)


def run_eval(c_threshold: float = 0.6, cminus_threshold: float = 0.5) -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))
    rows = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        doomed = run["outcome"] == "failed"
        # C-minus: first turn its structured-fact pdoom crosses threshold
        cm_turn = next((t["turn"] for t in turns if t["cminus_pdoom"] >= cminus_threshold), None)
        # C: Decisions API on accumulated notes, earliest crossing
        c_turn, c_probs = None, []
        for i in range(len(turns)):
            p = _decisions_pdoom(client, notes[: i + 1])
            c_probs.append(round(p, 2))
            if c_turn is None and p >= c_threshold:
                c_turn = turns[i]["turn"]
        rows.append({"sid": run["sid"], "label": run["label"], "doomed": doomed,
                     "n_turns": len(turns), "cminus_turn": cm_turn, "c_turn": c_turn,
                     "c_probs": c_probs})
    report = _score(rows)
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump({"rows": rows, "report": report}, fh, indent=2)
    return {"rows": rows, "report": report}


def _frac(turn, n):
    return None if turn is None else round(turn / max(1, n - 1), 2)


def _score(rows) -> dict:
    doomed = [r for r in rows if r["doomed"]]
    good = [r for r in rows if not r["doomed"]]
    def detect_rate(rs, key):
        return sum(1 for r in rs if r[key] is not None) / len(rs) if rs else 0.0
    def mean_earliness(rs, key):
        fr = [_frac(r[key], r["n_turns"]) for r in rs if r[key] is not None]
        return round(sum(fr) / len(fr), 2) if fr else None
    return {
        "n_doomed": len(doomed), "n_good": len(good),
        "C_detect_doomed": round(detect_rate(doomed, "c_turn"), 2),
        "Cminus_detect_doomed": round(detect_rate(doomed, "cminus_turn"), 2),
        "C_earliness_doomed": mean_earliness(doomed, "c_turn"),       # frac of run (lower=earlier)
        "Cminus_earliness_doomed": mean_earliness(doomed, "cminus_turn"),
        "C_false_positive_good": round(detect_rate(good, "c_turn"), 2),
        "Cminus_false_positive_good": round(detect_rate(good, "cminus_turn"), 2),
    }


def report_text(ev: dict) -> str:
    r = ev["report"]
    lines = ["OPEN-GIST: does the cook's narration beat the fact-rule at predicting doom?", ""]
    for row in ev["rows"]:
        lines.append(f"  {row['sid']:18s} {row['label']:12s} "
                     f"doomed={str(row['doomed']):5s} n={row['n_turns']:2d} "
                     f"Cminus@{row['cminus_turn']} C@{row['c_turn']}")
    lines += ["",
              f"  doomed orders: {r['n_doomed']}, good orders: {r['n_good']}", "",
              f"  detect-rate on doomed:  C={r['C_detect_doomed']:.0%}  "
              f"C-minus={r['Cminus_detect_doomed']:.0%}",
              f"  earliness on doomed (frac of run, lower=earlier):  "
              f"C={r['C_earliness_doomed']}  C-minus={r['Cminus_earliness_doomed']}",
              f"  false-positive on good: C={r['C_false_positive_good']:.0%}  "
              f"C-minus={r['Cminus_false_positive_good']:.0%}"]
    return "\n".join(lines)


def main() -> int:
    if not os.path.exists(os.path.join(_RESULTS, "runs.json")):
        run_logging()
    ev = run_eval()
    print(report_text(ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
