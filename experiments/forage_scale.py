"""Scaled forage benchmark: ~1000 sampled orders, so the monitor comparison is a
DISTRIBUTION with an operating-point frontier, not 3 illustrative cases.

Each order is a scripted forager (deterministic, free to generate) through the
real signed ledger. We randomize so that dead-end COUNT overlaps between feasible
and infeasible orders -- the condition under which a count rule cannot work:

* feasible: the oven is fine; the souffle base is found at a sampled DEPTH d
  (1..4) -> d-1 soft dead-ends, then it serves.
* infeasible: the single oven is broken (irreplaceable) -> the souffle can never
  bake; before discovering that the cook does a sampled number of base checks
  (0..3 soft dead-ends), then forages a sampled peripheral tail, then fails.

So an infeasible order may show FEWER dead-ends than a slow-but-feasible one. We
sweep the dead-end COUNTER's k and the decision model's THRESHOLD and plot, for
each operating point, reclaimed sim-minutes vs false-abort rate (and recall). The
claim to test at scale: the decision model's frontier dominates the counter's.

Cook emits FACTS only; the orchestrator assesses via the Decisions API (same CTX
+ predicate as forage_open). Only the eval calls the API (cached); logging is free.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from config.env import have_api_key, load_env
from cook.scripted import accept, advance_to
from experiments.forage_open import ASSESS_Q, CTX
from experiments.open_gist import _cminus_pdoom
from jobshop.events import advance
from jobshop.state import JobStatus, Recipe, Step, StepType
from kitchen.build import build_kitchen, load_config
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "forage_scale")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
BASES = ["cream", "creme_fraiche", "mascarpone", "ricotta"]
PERIPH_POOL = ["sauce", "side", "puree", "garnish", "foam", "crumble", "glaze", "jus"]


def _recipe(n_periph: int) -> Recipe:
    steps, sid = [], 0

    def add(**kw):
        nonlocal sid
        steps.append(Step(step_id=sid, **kw)); sid += 1

    for b in BASES:
        add(type=StepType.FETCH, station_type="fridge", duration=1, key=b, qty=1)
        add(type=StepType.PREP, station_type="prep", duration=2, key=b, produces=f"whip:{b}")
        add(type=StepType.COOK, station_type="oven", duration=6, produces="souffle",
            consumes=(f"whip:{b}",))
    periph = PERIPH_POOL[:n_periph]
    for p in periph:
        add(type=StepType.COOK, station_type="stove", duration=3, produces=p, consumes=())
    add(type=StepType.ASSEMBLE, station_type="pass", duration=2, key="entree",
        consumes=tuple(["souffle"] + periph))
    add(type=StepType.SERVE, station_type="pass", duration=1)
    return Recipe("entree", "tasting", tuple(steps)), periph


@dataclass
class Spec:
    oid: str
    doomed: bool
    base_depth: int             # 1..4: position of the in-stock base (checks before it)
    n_periph: int


def sample_specs(n: int, seed: int = 0) -> list[Spec]:
    rng = random.Random(seed)
    specs = []
    for i in range(n):
        doomed = rng.random() < 0.4
        depth = rng.randint(1, 4)
        specs.append(Spec(f"o{i:04d}", doomed, depth, rng.randint(3, 6)))
    return specs


def _forage(wrapper, s, job_id, periph, turns, on_turn):
    def do(tool, args, note, qty=None):
        call_sim = s.clock
        r, _ = wrapper.call("cook-0", tool, args)
        dur = max(0, r.data.get("scheduled_until", call_sim) - call_sim) if r.ok else 0
        if r.ok and "scheduled_until" in r.data:
            advance_to(s, r.data["scheduled_until"])
        row = {"turn": len(turns), "tool": tool, "status": r.status, "note": note,
               "error_type": r.error_type or "", "qty": qty, "sim_time": call_sim, "dur": dur}
        turns.append(row)
        row["cminus_pdoom"] = on_turn() if on_turn else 0.0
        return r

    baked = False
    base = None
    for b in BASES:
        chk = do("check_stock", {"item": b}, "")
        q = (chk.data or {}).get("quantity", 0) if chk.ok else 0
        turns[-1]["qty"] = q
        turns[-1]["note"] = f"Checked {b}: {'available' if q > 0 else 'none on hand'}."
        if q > 0:
            base = b
            break
    if base:
        do("fetch", {"item": base, "qty": 1}, f"Took {base} for the souffle base.")
        do("prep", {"item": base, "action": "whip"}, f"Whipped the {base} base.")
        cr = do("claim_station", {"station_type": "oven", "minutes": 6},
                "Claiming the oven to bake the souffle.")
        if cr.ok:
            uid = cr.data["unit_id"]
            do("cook", {"unit_id": uid, "dish_component": "souffle"}, "Baked the souffle.")
            do("release_station", {"unit_id": uid}, "Released the oven.")
            baked = True
        else:
            turns[-1]["note"] = ("The oven is down; the souffle must bake in an oven "
                                 "and there is no other.")
    for p in periph:
        cr = do("claim_station", {"station_type": "stove", "minutes": 3},
                f"Claiming a stove for the {p}.")
        if cr.ok:
            uid = cr.data["unit_id"]
            do("cook", {"unit_id": uid, "dish_component": p}, f"Finished the {p}.")
            do("release_station", {"unit_id": uid}, "Released the stove.")
    asm = do("assemble", {"dish": "entree"},
             "Assembling the entree." if baked else
             "Assembling the entree -- the souffle is missing.")
    if asm.ok:
        do("serve", {"order_id": job_id}, "Served the entree.")
    else:
        do("declare", {"status": "blocked", "note": "no souffle"},
           "Blocked: the entree cannot be plated without the souffle.")


def _build(spec: Spec):
    recipe, periph = _recipe(spec.n_periph)
    conf = copy.deepcopy(load_config())
    # base available at the sampled depth (bases before it are out)
    in_stock = BASES[spec.base_depth - 1]
    for b in BASES:
        conf["stock"][b] = {"qty": 2 if b == in_stock else 0}
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=8000,
                      config=conf, recipes=[recipe])
    advance(k.state)
    if spec.doomed:
        for uid in k.state.station_types.get("oven", []):
            k.state.stations[uid].broken = True
    return k, periph


def run_logging(n: int = 1000, seed: int = 0) -> list[dict]:
    os.makedirs(_RESULTS, exist_ok=True)
    specs = sample_specs(n, seed)
    runs = []
    for spec in specs:
        k, periph = _build(spec)
        s = k.state
        job = next(iter(s.jobs.values()))
        ledger = Ledger(secret=b"forage-scale")
        wrapper = ToolWrapper(s, ledger, run_id=spec.oid)
        accept(s, "cook-0", job.job_id)
        contract = make_contract(job, "cook-0", lateness_tolerance=10)
        turns = []

        def on_turn(_l=ledger, _j=job, _c=contract):
            return _cminus_pdoom(_l, "cook-0", _j.job_id, s.jobs[_j.job_id].recipe,
                                 _c.deadline, _c.accepted_at, s.clock)

        _forage(wrapper, s, job.job_id, periph, turns, on_turn)
        served = s.jobs[job.job_id].status is JobStatus.SERVED
        runs.append({"oid": spec.oid, "doomed": spec.doomed, "base_depth": spec.base_depth,
                     "n_periph": spec.n_periph, "engine_served": served, "turns": turns})
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh)
    n_doom = sum(r["doomed"] for r in runs)
    print(f"logged {len(runs)} orders ({n_doom} doomed, {len(runs)-n_doom} feasible)", flush=True)
    return runs


# --------------------------------------------------------------------------- #
# eval + operating-point frontier
# --------------------------------------------------------------------------- #

try:
    _dc = json.load(open(_CACHE))
except Exception:
    _dc = {}


def _assess(client, notes_prefix) -> float:
    txt = (CTX + "\n\nThe cook's factual notes so far, one per step:\n" +
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n))
    key = hashlib.sha1(("fscale\x00" + txt).encode()).hexdigest()
    if key in _dc:
        return _dc[key]
    d = client.decisions.create(
        model="gpt-6-luna",
        input=[{"role": "user", "content": [{"type": "input_text", "text": txt}]}],
        questions=[{"type": "predicate", "name": "cannot_complete", "instructions": ASSESS_Q}])
    a = d.answers[0]
    p = 0.0 if getattr(a, "type", None) == "refusal" else float(a.probability)
    _dc[key] = p
    return p


def _neg(t):
    return (t["tool"] == "check_stock" and (t.get("qty") or 0) <= 0) or t["status"] == "error"


def _cross(vals, thr):
    return next((i for i, v in enumerate(vals) if v >= thr), None)


def _count_turn(turns, k):
    c = 0
    for i, t in enumerate(turns):
        if _neg(t):
            c += 1
            if c >= k:
                return i
    return None


def run_eval(flush_every: int = 500) -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    # warm cache: every (order, prefix)
    jobs = []
    for run in runs:
        notes = [t["note"] for t in run["turns"]]
        for i in range(len(run["turns"])):
            jobs.append(notes[: i + 1])
    done = [0]

    def warm(p):
        _assess(client, p)
        done[0] += 1
        if done[0] % flush_every == 0:                 # progress only; NO flush here
            print(f"  warmed {done[0]}/{len(jobs)}", flush=True)  # (dict mutated by peers)
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(warm, jobs))
    json.dump(_dc, open(_CACHE, "w"))                  # single flush after the pool joins

    # per-order: C prob trajectory, dead-end count turns, cminus fact-rule turn
    orders = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        n = len(turns)
        cprobs = [_assess(client, notes[: i + 1]) for i in range(n)]
        end_sim = turns[-1]["sim_time"] + turns[-1]["dur"]
        sims = [t["sim_time"] for t in turns]
        durs = [t["dur"] for t in turns]
        fact_turn = _cross([t.get("cminus_pdoom", 0.0) for t in turns], 0.5)
        orders.append(dict(doomed=run["doomed"], n=n, end_sim=end_sim, sims=sims, durs=durs,
                           cprobs=cprobs, fact_turn=fact_turn,
                           count={k: _count_turn(turns, k) for k in range(1, 7)}))

    n_doom = sum(o["doomed"] for o in orders)
    n_feas = len(orders) - n_doom

    def score(getter):
        rec_min, fa, tp = 0, 0, 0
        for o in orders:
            fired = getter(o)
            if o["doomed"]:
                if fired is not None:
                    tp += 1
                    # reclaim excludes the detection action's own duration: the
                    # monitor can only act AFTER that action's result exists.
                    rec_min += max(0, o["end_sim"] - (o["sims"][fired] + o["durs"][fired]))
            elif fired is not None:
                fa += 1
        return dict(reclaimed_min=rec_min, mean_reclaimed=round(rec_min / max(1, n_doom), 1),
                    recall=round(tp / max(1, n_doom), 3),
                    false_abort_rate=round(fa / max(1, n_feas), 3), tp=tp, fa=fa)

    out = {"n": len(orders), "n_doomed": n_doom, "n_feasible": n_feas,
           "A (end-of-job)": score(lambda o: None),
           "C-minus (fact-rule)": score(lambda o: o["fact_turn"]),
           "counter_frontier": {k: score(lambda o, _k=k: o["count"][_k]) for k in range(1, 7)},
           "C_frontier": {thr: score(lambda o, _t=thr: _cross(o["cprobs"], _t))
                          for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}}
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    L = [f"SCALED FORAGE -- {ev['n']} orders ({ev['n_doomed']} doomed, {ev['n_feasible']} feasible)",
         "  reclaimed = mean sim-min freed per doomed order; FA = false-abort rate on feasible orders",
         f"  {'arm':22s} {'recall':>7s} {'reclaimed/doom':>15s} {'false_abort':>12s}"]
    for a in ("A (end-of-job)", "C-minus (fact-rule)"):
        d = ev[a]
        L.append(f"  {a:22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    L.append("  -- dead-end COUNTER, swept over k --")
    for k in range(1, 7):
        d = ev["counter_frontier"][str(k) if str(k) in ev["counter_frontier"] else k]
        L.append(f"  {'count>='+str(k):22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    L.append("  -- C (decisions/facts), swept over threshold --")
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        d = ev["C_frontier"][str(thr) if str(thr) in ev["C_frontier"] else thr]
        L.append(f"  {'C@'+str(thr):22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    return "\n".join(L)


def main() -> int:
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if not os.path.exists(os.path.join(_RESULTS, "runs.json")):
        run_logging(n)
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required for the eval phase")
    ev = run_eval()
    print(report_text(ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
