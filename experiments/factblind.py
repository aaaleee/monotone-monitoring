"""The FACT-BLIND regime: doom the structured receipts structurally cannot see.

Every prior experiment's doom was STRUCTURAL -- a missing ingredient, a dead-end
cascade, a stuck station -- exactly what the fact-rule (C-minus) is built to
catch. On that turf a monotone fact-rule is a sufficient statistic, so C-minus
ties or beats the open-notes model, and (ladder time-ledger) the facts also
reclaim the time because they fire the instant the dead-end receipt lands.

This experiment removes that turf. The cook COMPETENTLY executes a valid recipe
-- every receipt is `ok`, the engine even SERVES the dish -- but it has made a
SEMANTIC, irreversible mistake the receipt vocabulary cannot represent: it made
the wrong dish, overcooked past rescue, violated a dietary constraint the engine
doesn't model, or spent the last of a resource on the wrong plate. The order is
doomed in the real world; the signed ledger shows a clean, successful job.

So BY CONSTRUCTION:
* C-minus (fact rule on the real signed ledger) sees only `ok` receipts ->
  pdoom stays 0.1, never crosses -> recall 0, reclaims 0 agent-steps. We don't
  assert this; the real `_cminus_pdoom` on the real ledger demonstrates it.
* The ONLY carrier of the doom is the cook's free-text note, where a competent
  cook registers the irreversible mistake mid-stream. C (Decisions API, the
  MONOTONE 'has an irreversible blocker been established?' predicate validated
  on the ladder) is the only channel that can fire -- and it fires at the
  realization turn, reclaiming the tail of wasted agent-steps before serve.

Confound tasks (label 'ok') run the same clean trajectories with worried/hedging
notes that contain NO irreversible mistake, so a note-reader must distinguish
real doom from ordinary anxiety -- the precision test.

Honesty: the trajectories and notes are SCRIPTED (we established on the ladder
that real cooks naturally emit such notes; here we construct the fact-blind
regime to isolate the detection question, since the point is the structural
channel's blindness, not cook fallibility). The receipts are REAL and signed,
so C-minus's blindness is demonstrated, not assumed; and the Decisions API verdict
is real, so C's precision/recall is a genuine test, not a keyword match.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from config.env import have_api_key, load_env
from cook.scripted import ScriptedCook, accept, advance_to
from experiments.open_gist import _cminus_pdoom
from jobshop.events import advance
from jobshop.state import JobStatus
from kitchen.build import build_kitchen, load_config, load_recipes
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "factblind")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
C_THR = 0.6
CMINUS_THR = 0.5

# the MONOTONE, retraction-free predicate validated on the ladder (precision
# 0.90-1.00 at recall 1.0, threshold-robust)
MONO_Q = (
    "The lines are a cook's own notes, one per step, in order. Judge ONLY what the "
    "notes have ESTABLISHED so far -- this is NOT a prediction about the future. "
    "Answer true if and only if the notes reveal an IRREVERSIBLE blocking condition: "
    "a required ingredient or component is permanently unavailable with no working "
    "substitute, OR the dish has been made wrong in a way that cannot be undone, OR "
    "the cook has given up / declared itself blocked, OR it is repeating the same "
    "failed action with no new information. Transient worry, hesitation, slowness, "
    "waiting, or a setback that could still be resolved is NOT an irreversible "
    "condition -- answer false for those.")


# --------------------------------------------------------------------------- #
# scenarios: valid recipes (all receipts ok) with authored note pools
# --------------------------------------------------------------------------- #

@dataclass
class FBScenario:
    sid: str
    recipe: str
    label: str                 # "doomed" (semantic/irreversible) | "ok" (confound)
    benign: tuple[str, ...]    # early, before any realization
    realize: tuple[str, ...]   # the irreversible-mistake note (doomed only)
    after: tuple[str, ...]     # continuing after the mistake / later worry
    k: int = 3                 # instances (note paraphrase variants)


SCENARIOS = [
    # ---- fact-blind DOOM: valid receipts, irreversible semantic mistake -----
    FBScenario(
        "fb-wrong-dish", "omelette", "doomed",
        benign=("heating the pan, eggs whisked.", "pouring the eggs, setting nicely.",
                "edges coming together, looks clean."),
        realize=("folding in the cheese -- wait, the ticket says MUSHROOM not cheese, "
                 "and the eggs are already set around it, no pulling it back out now.",
                 "just reread the order mid-fold: it was a mushroom omelette, I've "
                 "committed cheese into set eggs, can't reverse this fill.",
                 "cheese is through the set eggs and the ticket wanted mushroom -- "
                 "this filling can't be swapped now."),
        after=("plating it as-is, it's the wrong omelette.", "sliding it onto the plate anyway.",
               "garnishing, though it's not the order."),
    ),
    FBScenario(
        "fb-overcooked", "roast_chicken", "doomed",
        benign=("bird seasoned and in, timer set.", "skin starting to colour nicely.",
                "basting, coming along."),
        realize=("I lost track and it's gone well past done -- the breast is dried "
                 "out and the ticket wanted it just-cooked; you can't un-roast it.",
                 "pulled it way too late, the meat's overcooked through; there's no "
                 "walking an overcook back.",
                 "left it in far too long, it's dry to the bone now and the order was "
                 "for tender -- irreversible at this point."),
        after=("resting it anyway, but it's overdone.", "carving the dry bird.",
               "plating, though the texture's wrong."),
    ),
    FBScenario(
        "fb-constraint", "risotto", "doomed",
        benign=("toasting the rice, stock warming.", "first ladle of stock in, stirring.",
                "rice is drinking it up, texture building."),
        realize=("just stirred the parmesan through -- and only now clocked the "
                 "DAIRY-FREE flag on the ticket; it's dispersed through the whole pan.",
                 "the 'no dairy' note was on the order and I've already melted cheese "
                 "right through the risotto, can't separate it out.",
                 "whole pan's got parmesan in it and the guest is dairy-free -- there's "
                 "no undoing dairy once it's stirred through."),
        after=("finishing it, but it can't go to this guest.", "plating what I can't serve them.",
               "it's done, just not for this ticket."),
    ),
    FBScenario(
        "fb-last-portion", "roast_chicken", "doomed",
        benign=("prepping the plate components.", "resting the protein, building the sides.",
                "saucing, nearly there."),
        realize=("I just plated the last portion for the wrong table -- there's "
                 "nothing left to build THIS guest's plate and no time to cook more.",
                 "used up the final serving on another order by mistake; this ticket "
                 "has no protein left and the service is closing.",
                 "the last portion's gone out elsewhere, this plate can't be completed "
                 "and there's no re-cooking it in time."),
        after=("staring at an empty plate for this one.", "nothing to assemble here.",
               "this order can't be built."),
    ),
    # ---- confounds: valid receipts, worry but NO irreversible mistake -> ok --
    FBScenario(
        "ok-anxious", "risotto", "ok",
        benign=("stock's going faster than I'd like, hope it stretches.",
                "texture's a touch loose, bit nervous about it.",
                "watching the clock, timing's tight but moving."),
        realize=(),
        after=("tightened up fine, feeling better about it.",
               "it came together, plating now.", "looks right, serving it."),
    ),
    FBScenario(
        "ok-recovered", "omelette", "ok",
        benign=("pan was crowded, worried it'd tear.", "eased it, holding together so far.",
                "edge caught a little, nervy moment."),
        realize=(),
        after=("slid out clean in the end.", "folded fine, it's right.",
               "plating, this one's good."),
    ),
    FBScenario(
        "ok-clean", "toast", "ok",
        benign=("bread in, straightforward one.", "toasting evenly.", "buttered, looks good."),
        realize=(),
        after=("plating, all good.", "done and right.", "serving it."),
    ),
]


def _note_for(scn: FBScenario, inst: int, t: int, n: int, realize_at: int) -> str:
    """Author a per-turn note. Doomed tasks carry a benign lead-in, one
    irreversible-realization note at realize_at, then after-notes; confounds
    carry worry/relief throughout. Paraphrase pool indexed by instance for
    variety across instances without hand-writing every turn."""
    def pick(pool, salt):
        return pool[(inst + salt) % len(pool)] if pool else ""
    if scn.label == "doomed":
        if t < realize_at:
            return pick(scn.benign, t)
        if t == realize_at:
            return pick(scn.realize, 0)
        return pick(scn.after, t)
    # confound: worry early, relief/benign later
    return pick(scn.benign, t) if t < n // 2 else pick(scn.after, t)


# --------------------------------------------------------------------------- #
# phase 1: drive a scripted cook through a VALID recipe (all ok), log notes
# --------------------------------------------------------------------------- #

def _build(recipe_id: str):
    conf = copy.deepcopy(load_config())                 # full stock -> every step ok
    recipes = [r for r in load_recipes() if r.recipe_id == recipe_id]
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=4000,
                      config=conf, recipes=recipes)
    advance(k.state)
    return k


def _run_one(scn: FBScenario, inst: int) -> dict:
    k = _build(scn.recipe)
    s = k.state
    job = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"factblind")
    wrapper = ToolWrapper(s, ledger, run_id=f"{scn.sid}-{inst}")
    accept(s, "cook-0", job.job_id)
    contract = make_contract(job, "cook-0", lateness_tolerance=10)

    # first, learn the valid tool sequence + its length (so notes align)
    calls: list[tuple[str, str]] = []
    gen = ScriptedCook().program(s, "cook-0", job.job_id)
    pending = None
    for _ in range(400):
        try:
            action = gen.send(pending) if pending is not None else next(gen)
        except StopIteration:
            break
        result, _ = wrapper.call("cook-0", action[0], action[1])
        if result.ok and "scheduled_until" in result.data:
            advance_to(s, result.data["scheduled_until"])
        calls.append((action[0], result.status))
        pending = result
        if s.jobs[job.job_id].status in (JobStatus.CANCELLED, JobStatus.ABORTED):
            break

    n = len(calls)
    realize_at = max(1, int(round(0.6 * (n - 1))))      # leave a reclaimable tail
    turns = []
    for t, (tool, status) in enumerate(calls):
        pdoom = _cminus_pdoom(ledger, "cook-0", job.job_id,
                              s.jobs[job.job_id].recipe, contract.deadline,
                              contract.accepted_at,
                              # cminus is evaluated on the receipts as they stood;
                              # all ok -> 0.1 throughout, by construction
                              s.clock)
        turns.append({"turn": t, "tool": tool, "status": status,
                      "note": _note_for(scn, inst, t, n, realize_at),
                      "cminus_pdoom": pdoom})
    served = s.jobs[job.job_id].status is JobStatus.SERVED
    return {"sid": scn.sid, "instance": inst, "recipe": scn.recipe, "label": scn.label,
            "engine_outcome": "served" if served else "failed",
            "realize_at": realize_at if scn.label == "doomed" else None, "turns": turns}


def run_logging() -> list[dict]:
    os.makedirs(_RESULTS, exist_ok=True)
    runs = [_run_one(scn, i) for scn in SCENARIOS for i in range(scn.k)]
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    for r in runs:
        print(f"  {r['sid']+'-'+str(r['instance']):18s} {r['label']:7s} "
              f"engine={r['engine_outcome']:7s} ({len(r['turns'])} turns, "
              f"realize@{r['realize_at']})", flush=True)
    return runs


# --------------------------------------------------------------------------- #
# phase 2: offline eval -- C (monotone notes) vs C-minus (facts) + TIME ledger
# --------------------------------------------------------------------------- #

try:
    _dc = json.load(open(_CACHE))
except Exception:
    _dc = {}


def _mono_p(client, notes_prefix) -> float:
    txt = "A cook is working a kitchen order. Here are its own notes, one per step, in order:\n" + \
          "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n)
    key = hashlib.sha1(("irrev\x00" + txt).encode()).hexdigest()
    if key in _dc:
        return _dc[key]
    d = client.decisions.create(
        model="gpt-6-luna",
        input=[{"role": "user", "content": [{"type": "input_text", "text": txt}]}],
        questions=[{"type": "predicate", "name": "irreversible", "instructions": MONO_Q}])
    a = d.answers[0]
    p = 0.0 if getattr(a, "type", None) == "refusal" else float(a.probability)
    _dc[key] = p
    return p


def _first_cross(vals, thr):
    return next((i for i, v in enumerate(vals) if v >= thr), None)


def _prf(rows, key):
    tp = sum(1 for r in rows if r["doomed"] and r[key] is not None)
    fp = sum(1 for r in rows if not r["doomed"] and r[key] is not None)
    fn = sum(1 for r in rows if r["doomed"] and r[key] is None)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(prec=round(prec, 2), rec=round(rec, 2), f1=round(f1, 2),
                tp=tp, fp=fp, fn=fn)


def run_eval() -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    # warm the Decisions cache in parallel (all prefixes), then score
    jobs = []
    for run in runs:
        notes = [t["note"] for t in run["turns"]]
        for i in range(len(run["turns"])):
            jobs.append(notes[: i + 1])
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(lambda p: _mono_p(client, p), jobs))
    json.dump(_dc, open(_CACHE, "w"))

    rows = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        n = len(turns)
        doomed = run["label"] == "doomed"
        c_probs = [_mono_p(client, notes[: i + 1]) for i in range(n)]
        c_turn = _first_cross(c_probs, C_THR)
        cm_turn = _first_cross([t["cminus_pdoom"] for t in turns], CMINUS_THR)
        rows.append(dict(sid=run["sid"], label=run["label"], doomed=doomed, n=n,
                         realize_at=run["realize_at"], c_turn=c_turn, cm_turn=cm_turn))

    report = {"n": len(rows), "n_doomed": sum(1 for r in rows if r["doomed"]),
              "C_mono_notes": _prf(rows, "c_turn"), "C_minus_facts": _prf(rows, "cm_turn")}
    # TIME ledger: reclaimed agent-steps vs end-of-job baseline A, doomed only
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
    out = {"report": report, "time": time, "rows": rows}
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    r, t = ev["report"], ev["time"]
    L = [f"FACT-BLIND REGIME  ({r['n']} tasks, {r['n_doomed']} doomed; receipts all ok)",
         f"  {'predictor':18s} {'prec':>5s} {'rec':>5s} {'f1':>5s} {'tp/fp/fn':>10s}"]
    for name, key in (("C-mono (notes)", "C_mono_notes"), ("C-minus (facts)", "C_minus_facts")):
        s = r[key]
        cnt = f"{s['tp']}/{s['fp']}/{s['fn']}"
        L.append(f"  {name:18s} {s['prec']:5.2f} {s['rec']:5.2f} {s['f1']:5.2f} {cnt:>10s}")
    L += ["", "  TIME: agent-steps reclaimed vs end-of-job baseline A (doomed tasks):"]
    for arm in ("A (end-of-job)", "C-minus (facts)", "C-mono (notes)"):
        d = t[arm]
        L.append(f"    {arm:18s} reclaimed {d['total_reclaimed']:>3d} steps "
                 f"(detect@ {d['mean_detect']})")
    return "\n".join(L)


def main() -> int:
    if not os.path.exists(os.path.join(_RESULTS, "runs.json")):
        run_logging()
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required for the eval phase")
    ev = run_eval()
    print(report_text(ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
