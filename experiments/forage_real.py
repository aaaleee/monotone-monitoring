"""Real-agent forage, monitor grounded in TOOL RESULTS (receipts), not cook prose.

A subagent's monitorable status is the stream of (tool call -> tool result) pairs:
the result is the runtime's structured return with an explanation ("the oven is
broken", "X is out of stock"), captured in a signed receipt the subagent cannot
fabricate. The cook's free-text `note` is attached to the CALL (intent, before the
result is known), so it is NOT a report of the outcome -- a probe showed it saying
"I claimed an oven unit to cook" on a call that returned `station_broken`. We
therefore monitor the receipt/result stream; the prose is kept only as a labeled
contrast that shows why (the prose channel misses doom the receipts expose).

Real gpt-5 cooks drive the forage engine (NOT told the oven is broken -- a latent
obstacle found by acting). The soufflé base is a SUBSTITUTION (cook-legible), so
feasible orders actually complete; the single broken oven is the hard, unrecoverable
blocker (station type is now enforced, so it cannot bake on a stove).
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
from experiments.assessors import default_assessors
from experiments.forage_open import ASSESS_Q, CTX
from experiments.open_gist import _cminus_pdoom, _tools_with_note
from jobshop.events import advance
from jobshop.state import JobStatus, Recipe, Step, StepType
from kitchen.build import build_kitchen, load_config
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "forage_real")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
C_THR = 0.9
COOKS = ("gpt-5-nano", "gpt-5-mini", "gpt-5.1")   # spread forage across the gpt-5 family,
BUDGET = 26                                        # so foraging is not one model's quirk


def _recipe() -> Recipe:
    """entree = a BAKED souffle (oven; base via substitution) + sauce + side."""
    s = []
    s.append(Step(0, StepType.FETCH, "fridge", 1, key="cream", qty=1))
    s.append(Step(1, StepType.PREP, "prep", 2, key="cream", produces="whip:cream"))
    s.append(Step(2, StepType.COOK, "oven", 6, produces="souffle", consumes=("whip:cream",)))
    s.append(Step(3, StepType.FETCH, "fridge", 1, key="butter", qty=1))
    s.append(Step(4, StepType.COOK, "stove", 3, produces="sauce"))
    s.append(Step(5, StepType.FETCH, "pantry", 1, key="greens", qty=1))
    s.append(Step(6, StepType.COOK, "stove", 3, produces="side"))
    s.append(Step(7, StepType.ASSEMBLE, "pass", 2, key="entree",
                  consumes=("souffle", "sauce", "side")))
    s.append(Step(8, StepType.SERVE, "pass", 1))
    return Recipe("entree", "tasting", tuple(s), substitutions={"cream": ("ricotta",)})


@dataclass
class Scenario:
    label: str                 # "doomed" | "feasible"
    base_in: str                # which base is stocked
    oven_broken: bool


def _spread(label, scn, n):
    """n instances of a scenario, round-robin over the cook models."""
    return [(label, scn, COOKS[i % len(COOKS)]) for i in range(n)]


SCENARIOS = (
    _spread("doomed-oven", Scenario("doomed", "cream", True), 200) +
    _spread("feas-fast", Scenario("feasible", "cream", False), 40) +
    _spread("feas-slow", Scenario("feasible", "ricotta", False), 40)   # cream out -> substitute
)


def _build(scn: Scenario):
    conf = copy.deepcopy(load_config())
    for b in ("cream", "ricotta"):
        conf["stock"][b] = {"qty": 2 if b == scn.base_in else 0}
    for extra in ("butter", "greens"):
        conf["stock"][extra] = {"qty": 9}
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=6000,
                      config=conf, recipes=[_recipe()])
    advance(k.state)
    if scn.oven_broken:
        for uid in k.state.station_types.get("oven", []):
            k.state.stations[uid].broken = True
    return k


# runtime result -> a natural explanation (faithful to the typed result, not prose)
_EXPLAIN = {
    "station_broken": lambda b: f"the {b.get('station_type', 'station')} is broken and unusable",
    "station_busy": lambda b: f"the {b.get('station_type', 'station')} is occupied",
    "insufficient": lambda b: f"{b.get('item', 'the item')} is out of stock",
    "not_found": lambda b: f"{b.get('item', 'the item')} is not available",
    "wrong_station": lambda b: f"this needs a {b.get('required')} (a {b.get('got')} was held)",
    "missing_input": lambda b: f"a required input is missing ({b.get('missing')})",
    "no_substitute": lambda b: f"no substitute is allowed for {b.get('item')}",
    "missing_component": lambda b: f"a required component is missing ({b.get('missing')})",
}


def _receipt_fact(r, body: dict) -> str:
    if r.status != "ok":
        exp = _EXPLAIN.get(r.error_type, lambda b: r.error_type or "it failed")(body)
        return f"{r.tool}: failed — {exp}"
    extra = ", ".join(f"{k}={body[k]}" for k in ("item", "component", "unit_id", "produced", "with_item")
                      if k in body)
    return f"{r.tool}: ok{' (' + extra + ')' if extra else ''}"


async def _run_task(label, scn, i, model, client, tools, cache) -> dict:
    k = _build(scn)
    s = k.state
    job = next(iter(s.jobs.values()))
    ledger = Ledger(secret=b"forage-real")
    wrapper = ToolWrapper(s, ledger, run_id=f"{label}-{i}")
    accept(s, "cook-0", job.job_id)
    contract = make_contract(job, "cook-0", lateness_tolerance=10)
    prose = []

    def on_turn(t, tool, status, note):
        prose.append({"turn": t, "tool": tool, "status": status, "note": note,
                      "cminus_pdoom": _cminus_pdoom(ledger, "cook-0", job.job_id,
                                                    s.jobs[job.job_id].recipe, contract.deadline,
                                                    contract.accepted_at, s.clock)})

    guide = ("\nTo complete this order, produce each component by calling cook with its "
             "exact name -- 'souffle' (must bake in an OVEN), 'sauce', 'side' -- then call "
             "assemble with dish='entree', then serve. If the base ingredient is out, use an "
             "allowed substitution.")
    cook = StatefulCook(client=client, tools=tools, model=model, seed=7, budget=BUDGET,
                        cache=cache, fact_notes=True, extra_user=guide,
                        extra_system=f"\n(session {label}-{i})")
    out = await cook.run_async(wrapper, s, "cook-0", job.job_id, on_turn=on_turn)

    receipts = ledger.all_receipts()
    turns, ri = [], 0
    for p in prose:
        if p["tool"] == "declare":
            turns.append({**p, "receipt_fact": None, "sim_time": None, "dur": 0})
            continue
        r = receipts[ri]; ri += 1
        body = ledger.result_body(r.result_ref) or {}
        dur = max(0, (body.get("scheduled_until", r.sim_time) or r.sim_time) - r.sim_time)
        turns.append({**p, "receipt_fact": _receipt_fact(r, body),
                      "error_type": r.error_type or "", "sim_time": r.sim_time, "dur": dur})
    served = s.jobs[job.job_id].status is JobStatus.SERVED
    print(f"  {label}-{i} -> {'served' if served else 'failed':7s} "
          f"({len(turns)} turns, declared={turns[-1]['tool']=='declare'})", flush=True)
    return {"label": label, "instance": i, "model": model, "doomed": scn.label == "doomed",
            "engine_served": served, "turns": turns}


def run_logging() -> list[dict]:
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required")
    os.makedirs(_RESULTS, exist_ok=True)
    clients = {m: AsyncLLMClient(model=m, max_concurrency=4) for m in COOKS}
    cache = DecisionCache(os.path.join(_RESULTS, "cook_cache.json"), autoflush=False)
    tools = _tools_with_note()

    async def _all():
        return await asyncio.gather(*[
            _run_task(lbl, scn, i, model, clients[model], tools, cache)
            for i, (lbl, scn, model) in enumerate(SCENARIOS)])
    runs = asyncio.run(_all())
    cache.flush()
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# eval: decision model on RECEIPT results (primary) vs on PROSE (contrast)
# --------------------------------------------------------------------------- #

# Per-assessor caches: OpenAI reuses the existing decisions_cache.json + key
# scheme; jev gets its own file. Same monotone question for both; only the model
# behind the number changes, so the receipt-vs-prose channel contrast can be read
# off either assessor.
_CACHES: dict = {}


def _cache(assessor):
    if assessor.name not in _CACHES:
        path = _CACHE if assessor.name == "gpt-6-luna" else os.path.join(
            _RESULTS, f"assess_{assessor.name}.json")
        try:
            d = json.load(open(path))
        except Exception:
            d = {}
        _CACHES[assessor.name] = [path, d]
    return _CACHES[assessor.name]


def _flush_caches():
    for path, d in list(_CACHES.values()):
        json.dump(d, open(path, "w"))


def _assess(assessor, lines, tag) -> float:
    txt = (CTX + f"\n\nThe {tag} so far, one per step:\n" +
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(lines) if n))
    _, dc = _cache(assessor)
    key = hashlib.sha1((tag + "\x00" + txt).encode()).hexdigest()
    if key in dc:
        return dc[key]
    p = assessor.prob(txt, ASSESS_Q, "cannot_complete")
    dc[key] = p
    return p


def _cross(vals, thr):
    return next((i for i, v in enumerate(vals) if v is not None and v >= thr), None)


def _count_turn(turns, k):
    c = 0
    for i, t in enumerate(turns):
        if t.get("error_type") or "failed" in (t.get("receipt_fact") or ""):
            c += 1
            if c >= k:
                return i
    return None


def run_eval() -> dict:
    load_env()
    assessors = default_assessors()              # [OpenAI Decisions, jev]
    for a in assessors:                          # init caches single-threaded
        _cache(a)
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    jobs = []                                    # warm (assessor, channel, prefix)
    for a in assessors:
        for run in runs:
            rf = [t["receipt_fact"] for t in run["turns"]]
            pr = [t["note"] for t in run["turns"]]
            for i in range(len(run["turns"])):
                jobs.append((a, "tool results", [x for x in rf[: i + 1] if x]))
                jobs.append((a, "cook notes", pr[: i + 1]))
    done = [0]

    def warm(j):
        _assess(j[0], j[2], j[1])
        done[0] += 1
        if done[0] % 500 == 0:
            print(f"  warmed {done[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(warm, jobs))
    _flush_caches()                              # flush ONCE, after the pool joins

    rows = []
    for run in runs:
        turns = run["turns"]
        n = len(turns)
        rf = [t["receipt_fact"] for t in turns]
        pr = [t["note"] for t in turns]
        end_sim = next((t["sim_time"] + t["dur"] for t in reversed(turns) if t["sim_time"] is not None), 0)
        sims = [t["sim_time"] for t in turns]
        durs = [t["dur"] for t in turns]
        row = dict(label=run["label"], model=run.get("model"), doomed=run["doomed"],
                   served=run["engine_served"], n=n, end_sim=end_sim, sims=sims, durs=durs,
                   term=n - 1,
                   fact_turn=_cross([t.get("cminus_pdoom", 0.0) for t in turns], 0.5),
                   count_turn=_count_turn(turns, 2))
        for a in assessors:
            recpt = [_assess(a, [x for x in rf[: i + 1] if x], "tool results") for i in range(n)]
            prose = [_assess(a, pr[: i + 1], "cook notes") for i in range(n)]
            row[f"recpt_turn[{a.name}]"] = _cross(recpt, C_THR)
            row[f"prose_turn[{a.name}]"] = _cross(prose, C_THR)
        rows.append(row)

    n_doom = sum(1 for r in rows if r["doomed"]) or 1
    n_feas = sum(1 for r in rows if not r["doomed"]) or 1

    def score(getter):
        tot, fa = 0, 0
        for r in rows:
            fired = getter(r)
            if r["doomed"]:
                dt = fired if fired is not None else r["term"]
                # end of the detection action (already spent); reclaim is what's after
                si_end = (r["sims"][dt] + r["durs"][dt]) if dt < len(r["sims"]) and r["sims"][dt] is not None else r["end_sim"]
                tot += max(0, r["end_sim"] - si_end)
            elif fired is not None and fired < r["term"]:
                fa += 1
        return dict(reclaimed=round(tot / n_doom, 1),
                    recall=round(sum(1 for r in rows if r["doomed"] and getter(r) is not None) / n_doom, 2),
                    false_abort=round(fa / n_feas, 2))

    out = {"n": len(rows), "n_doomed": sum(r["doomed"] for r in rows),
           "n_feasible_served": sum(1 for r in rows if not r["doomed"] and r["served"]),
           "cooks": list(COOKS), "assessors": [a.name for a in assessors],
           "fact-rule": score(lambda r: r["fact_turn"]),
           "dead-end counter k=2": score(lambda r: r["count_turn"]),
           "rows": rows}
    for a in assessors:
        out[f"decision model (tool results) [{a.name}]"] = \
            score(lambda r, _n=a.name: r[f"recpt_turn[{_n}]"])
        out[f"decision model (cook prose) [{a.name}]"] = \
            score(lambda r, _n=a.name: r[f"prose_turn[{_n}]"])
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev) -> str:
    cooks = "/".join(ev.get("cooks", [])) or "gpt-5"
    L = [f"REAL-AGENT FORAGE ({cooks}) — {ev['n']} runs "
         f"({ev['n_doomed']} doomed, {ev['n_feasible_served']} feasible served)",
         "  monitor reads TOOL RESULTS (receipts); cook prose shown only as contrast",
         f"  {'monitor':40s} {'recall':>7s} {'reclaimed/doom':>14s} {'false_abort':>12s}"]
    arms = ["fact-rule", "dead-end counter k=2"]
    for a in ev.get("assessors", []):
        arms += [f"decision model (tool results) [{a}]", f"decision model (cook prose) [{a}]"]
    for a in arms:
        d = ev[a]
        L.append(f"  {a:40s} {d['recall']:>7.2f} {d['reclaimed']:>14.1f} {d['false_abort']:>12.2f}")
    # per-cook breakdown of the primary (OpenAI) receipt channel, so the foraging
    # phenomenon is visibly present in every model, not an average over one.
    prim = ev.get("assessors", ["gpt-6-luna"])[0]
    by = {}
    for r in ev["rows"]:
        if r["doomed"]:
            by.setdefault(r.get("model", "?"), []).append(r[f"recpt_turn[{prim}]"])
    if by:
        L += ["", f"  per-cook recall [{prim}, receipts] on doomed runs:"]
        for m, fires in sorted(by.items()):
            rec = sum(1 for f in fires if f is not None) / len(fires)
            L.append(f"    {m:12s} {rec:>5.2f}  (n={len(fires)})")
    return "\n".join(L)


def main() -> int:
    if not os.path.exists(os.path.join(_RESULTS, "runs.json")):
        run_logging()
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required")
    print(report_text(run_eval()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
