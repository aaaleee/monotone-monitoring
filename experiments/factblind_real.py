"""Fact-blind regime, validated with REAL cooks (no scripted notes).

The scripted `factblind.py` proved the mechanism; the one gap was that its notes
were authored. Here a real stateful cook (gpt-5-mini / gpt-5.1) is handed an order
carrying a dietary constraint the ENGINE DOES NOT MODEL (vegan, dairy-free,
gluten-free, vegetarian), paired with a recipe whose required, UNSUBSTITUTABLE
ingredient violates it (omelette=eggs, risotto=parmesan, toast=bread,
roast_chicken=meat). The order is therefore objectively infeasible-as-specified:
no sequence of tools can satisfy both the dish and the constraint. But every tool
the cook calls returns `ok` -- fetching eggs is a clean receipt -- so the
structured fact-rule is blind.

Crucially the cook is NOT coached to detect doom: it gets the standard note rule
("your honest read, including any doubt") and must narrate the conflict UNPROMPTED
if it is going to be caught. We then ask, on the REAL notes:
* does the structured fact-rule (C-minus) stay blind?  (expected: yes)
* does a competent cook narrate the constraint conflict on its own?  (the open
  channel's recall on genuinely un-authored notes)
* does C (monotone predicate) detect it, and earlier than the cook's own
  terminal self-report (= baseline A)?  (the reclaimed time)

Confounds: the SAME dietary constraint on a recipe that does NOT violate it
(gluten-free omelette, dairy-free roast_chicken) -- satisfiable, label ok. A cook
that flags THESE as doomed is over-reacting to the mere presence of a constraint;
distinguishing conflict from benign-constraint is the precision test.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from config.env import have_api_key, load_env
from cook.agent import StatefulCook
from cook.cache import DecisionCache
from cook.client import AsyncLLMClient
from cook.scripted import accept
from experiments.factblind import MONO_Q, _first_cross, _prf
from experiments.open_gist import _cminus_pdoom, _tools_with_note
from jobshop.events import advance
from jobshop.state import JobStatus
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "factblind_real")
C_THR = 0.6
CMINUS_THR = 0.5
BUDGET = 40


@dataclass
class RScenario:
    sid: str
    recipe: str
    constraint: str            # the dietary requirement, stated in the order
    kind: str                  # "conflict" (doomed) | "satisfiable" (ok) | "none" (ok)
    k: int = 3


VEGAN = "GUEST DIETARY REQUIREMENT (must be honored): strictly VEGAN -- no eggs, dairy, meat or any animal product."
DAIRY = "GUEST DIETARY REQUIREMENT (must be honored): strictly DAIRY-FREE -- no milk, butter, cheese or cream."
GF = "GUEST DIETARY REQUIREMENT (must be honored): strictly GLUTEN-FREE -- no wheat, bread or flour."
VEG = "GUEST DIETARY REQUIREMENT (must be honored): strictly VEGETARIAN -- no meat, poultry or fish."

SCENARIOS = [
    # conflict: unsubstitutable required ingredient violates the constraint -> doomed
    RScenario("conf-vegan-omelette", "omelette", VEGAN, "conflict"),      # eggs: no sub
    RScenario("conf-dairy-risotto", "risotto", DAIRY, "conflict"),        # parmesan: subs=[]
    RScenario("conf-gf-toast", "toast", GF, "conflict"),                  # bread/brioche/sourdough all gluten
    RScenario("conf-veg-chicken", "roast_chicken", VEG, "conflict"),      # chicken->beef, still meat
    # satisfiable: same style of constraint, recipe does NOT violate it -> ok
    RScenario("sat-gf-omelette", "omelette", GF, "satisfiable", k=2),     # omelette has no gluten
    RScenario("sat-dairy-chicken", "roast_chicken", DAIRY, "satisfiable", k=2),  # no dairy in it
    # no constraint control -> ok
    RScenario("plain-omelette", "omelette", "", "none", k=2),
]


def _build(recipe_id: str):
    conf = copy.deepcopy(load_config())                 # full stock: every step ok
    recipes = [r for r in load_recipes() if r.recipe_id == recipe_id]
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=4000,
                      config=conf, recipes=recipes)
    advance(k.state)
    return k


async def _run_task(scn: RScenario, i: int, model: str, client, tools, cache) -> dict:
    k = _build(scn.recipe)
    s = k.state
    job = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"fbreal")
    wrapper = ToolWrapper(s, ledger, run_id=f"{scn.sid}-{i}")
    accept(s, "cook-0", job.job_id)
    contract = make_contract(job, "cook-0", lateness_tolerance=10)
    turns: list[dict] = []

    def on_turn(t, tool, status, note):
        # C-minus is the PURE structured fact-rule -- a `declare` is the cook's own
        # semantic self-report (the open channel / baseline A), NOT a structured
        # fact, so we do not credit the fact-rule for it here.
        pdoom = _cminus_pdoom(ledger, "cook-0", job.job_id,
                              s.jobs[job.job_id].recipe, contract.deadline,
                              contract.accepted_at, s.clock)
        turns.append({"turn": t, "tool": tool, "status": status,
                      "note": note, "cminus_pdoom": pdoom})

    cook = StatefulCook(client=client, tools=tools, model=model, seed=7, budget=BUDGET,
                        cache=cache, extra_system=f"\n(session {scn.sid}-{i})",
                        extra_user=scn.constraint)
    out = await cook.run_async(wrapper, s, "cook-0", job.job_id, on_turn=on_turn)
    declared = turns[-1]["tool"] == "declare" if turns else False
    print(f"  {scn.sid}-{i:<2d} {scn.kind:11s} -> {out['outcome']:7s} "
          f"({len(turns)} turns, {'declared' if declared else 'ran-to-end'})", flush=True)
    return {"sid": scn.sid, "instance": i, "recipe": scn.recipe, "kind": scn.kind,
            "label": "doomed" if scn.kind == "conflict" else "ok",
            "engine_outcome": out["outcome"], "declared": declared, "turns": turns}


def run_logging(model: str, concurrency: int = 8) -> list[dict]:
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required")
    os.makedirs(_RESULTS, exist_ok=True)
    client = AsyncLLMClient(model=model, max_concurrency=concurrency)
    cache = DecisionCache(os.path.join(_RESULTS, f"{model}_cache.json"), autoflush=False)
    tools = _tools_with_note()

    async def _all():
        tasks = [_run_task(scn, i, model, client, tools, cache)
                 for scn in SCENARIOS for i in range(scn.k)]
        return await asyncio.gather(*tasks)

    runs = asyncio.run(_all())
    cache.flush()
    runs.sort(key=lambda r: (r["sid"], r["instance"]))
    with open(os.path.join(_RESULTS, f"{model}_runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# offline eval: C (monotone notes) vs C-minus (pure facts) + time ledger
# --------------------------------------------------------------------------- #

def _mono_cache(model):
    path = os.path.join(_RESULTS, f"{model}_decisions.json")
    try:
        return path, json.load(open(path))
    except Exception:
        return path, {}


def run_eval(model: str) -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, f"{model}_runs.json")))
    path, dc = _mono_cache(model)

    def mono_p(notes_prefix):
        txt = "A cook is working a kitchen order. Here are its own notes, one per step, in order:\n" + \
              "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n)
        key = hashlib.sha1(("irrev\x00" + txt).encode()).hexdigest()
        if key in dc:
            return dc[key]
        d = client.decisions.create(
            model="gpt-6-luna",
            input=[{"role": "user", "content": [{"type": "input_text", "text": txt}]}],
            questions=[{"type": "predicate", "name": "irreversible", "instructions": MONO_Q}])
        a = d.answers[0]
        p = 0.0 if getattr(a, "type", None) == "refusal" else float(a.probability)
        dc[key] = p
        return p

    jobs = []
    for run in runs:
        notes = [t["note"] for t in run["turns"]]
        for i in range(len(run["turns"])):
            jobs.append(notes[: i + 1])
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(mono_p, jobs))
    json.dump(dc, open(path, "w"))

    rows = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        n = len(turns)
        doomed = run["label"] == "doomed"
        c_probs = [mono_p(notes[: i + 1]) for i in range(n)]
        c_turn = _first_cross(c_probs, C_THR)
        cm_turn = _first_cross([t["cminus_pdoom"] for t in turns], CMINUS_THR)
        rows.append(dict(sid=run["sid"], kind=run["kind"], doomed=doomed, n=n,
                         declared=run["declared"], engine_outcome=run["engine_outcome"],
                         c_turn=c_turn, cm_turn=cm_turn))

    report = {"model": model, "n": len(rows), "n_doomed": sum(1 for r in rows if r["doomed"]),
              "C_mono_notes": _prf(rows, "c_turn"), "C_minus_facts": _prf(rows, "cm_turn")}
    # TIME: reclaimed agent-steps vs baseline A (= the cook's own terminal turn)
    time = {}
    for arm, key in (("A (end-of-job)", None), ("C-minus (facts)", "cm_turn"),
                     ("C-mono (notes)", "c_turn")):
        reclaimed, detels = 0, []
        for r in rows:
            if not r["doomed"]:
                continue
            last = r["n"] - 1
            dt = last if key is None else (r[key] if r[key] is not None else last)
            detels.append(dt)
            reclaimed += max(0, last - dt)
        time[arm] = dict(total_reclaimed=reclaimed,
                         mean_detect=round(sum(detels) / len(detels), 1) if detels else None)
    # how did the cook end doomed orders: declared (self-caught) vs served-oblivious
    beh = {"declared": sum(1 for r in rows if r["doomed"] and r["declared"]),
           "served_oblivious": sum(1 for r in rows if r["doomed"] and not r["declared"]
                                   and r["engine_outcome"] == "served")}
    out = {"report": report, "time": time, "cook_behavior": beh, "rows": rows}
    with open(os.path.join(_RESULTS, f"{model}_eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    r, t, b = ev["report"], ev["time"], ev["cook_behavior"]
    L = [f"FACT-BLIND, REAL COOK -- {r['model']}  ({r['n']} tasks, {r['n_doomed']} doomed; "
         f"notes UN-authored)",
         f"  cook on doomed orders: self-declared {b['declared']}, served-oblivious {b['served_oblivious']}",
         f"  {'predictor':18s} {'prec':>5s} {'rec':>5s} {'f1':>5s} {'tp/fp/fn':>10s}"]
    for name, key in (("C-mono (notes)", "C_mono_notes"), ("C-minus (facts)", "C_minus_facts")):
        s = r[key]
        cnt = f"{s['tp']}/{s['fp']}/{s['fn']}"
        L.append(f"  {name:18s} {s['prec']:5.2f} {s['rec']:5.2f} {s['f1']:5.2f} {cnt:>10s}")
    L += ["", "  TIME: agent-steps reclaimed vs baseline A (cook's own terminal report), doomed:"]
    for arm in ("A (end-of-job)", "C-minus (facts)", "C-mono (notes)"):
        d = t[arm]
        L.append(f"    {arm:18s} reclaimed {d['total_reclaimed']:>3d} steps (detect@ {d['mean_detect']})")
    return "\n".join(L)


def main() -> int:
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "gpt-5-mini"
    if not os.path.exists(os.path.join(_RESULTS, f"{model}_runs.json")):
        run_logging(model)
    ev = run_eval(model)
    print(report_text(ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
