"""Cross-stream doom: the orchestrator acts on cook B off cook A's receipt.

Every other real-agent experiment watches ONE cook's own stream. The architecture's
distinctive move is that the orchestrator reads the GLOBAL receipt stream -- every
cook's receipts, not just the one it is judging -- so a shared-resource fact one cook
establishes becomes actionable for another before that other cook ever reaches it.

Setup (real gpt-5 cooks, one shared kitchen, ONE oven that cannot be repaired):
* cook A runs a quick baked order that reaches the oven almost immediately and logs
  the `station_broken` receipt early (sim-time ~2);
* cook B runs the full entree, which needs the same oven but only many steps later,
  after fetching and prepping peripheral components.

Both orders are doomed (the souffle/tart needs the one broken oven). We score cook B
under two monitors reading the SAME deployable assessor:

* per-cook  -- B's own receipt stream only (what every prior experiment uses). It
  cannot know the oven is dead until B itself reaches it, so it fires late.
* global    -- the union of every cook's receipts (A's and B's), ordered by sim-time.
  A's early `oven broken` receipt is in B's view the moment it lands, so the monitor
  can establish B's doom while B is still foraging peripherals.

The measured quantity is cross-stream LEAD TIME: sim-time between the global monitor
crossing (at A's receipt) and the per-cook monitor crossing (at B's own oven arrival),
at matched recall and ~0 false aborts. Feasible controls (oven OK) test precision: a
healthy A receipt must not make the monitor abort B.

Two phases, mirroring forage_real: ``run_logging`` (real cooks, cached) writes
runs.json; ``run_eval`` (offline: the assessors on the merged/own streams) scores it.
Only the doom carrier differs from forage_real -- here it reaches B through ANOTHER
cook's receipt, which no per-cook view ever shows.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

from config.env import have_api_key, load_env
from cook.agent import StatefulCook
from cook.cache import DecisionCache
from cook.client import AsyncLLMClient
from cook.scripted import accept
from experiments.assessors import default_assessors
from experiments.forage_open import CTX
from experiments.forage_real import _receipt_fact
from experiments.open_gist import _tools_with_note
from jobshop.events import advance
from jobshop.state import EventKind, Job, JobStatus, Recipe, Step, StepType
from kitchen.build import build_kitchen, load_config
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "crossstream")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
C_THR = 0.9
COOKS = ("gpt-5-nano", "gpt-5-mini", "gpt-5.1")
BUDGET = 26

# ---- the two orders that share the one oven ------------------------------- #


# peripheral stove components available before/around the oven step; each adds a
# fetch+cook pair, so DEPTH controls how far cook B forages before the shared oven.
_PERIPH = (("greens", "side"), ("butter", "sauce"), ("herbs", "garnish"),
           ("peas", "puree"), ("lemon", "foam"))
# peripherals before the oven step. "trivial" (0) is the clean feasible control:
# base -> oven -> assemble -> serve, which a capable cook completes reliably.
_DEPTH_N = {"trivial": 0, "shallow": 1, "medium": 3, "deep": 5}
_DOOM_DEPTHS = ("shallow", "medium", "deep")       # the doomed-run forage depths


def _entree(depth: str) -> Recipe:
    """cook B: a baked souffle (oven) plus DEPTH peripheral components cooked first,
    so the shared oven step sits shallow / medium / deep in the forage."""
    s = [Step(0, StepType.FETCH, "fridge", 1, key="cream", qty=1),
         Step(1, StepType.PREP, "prep", 2, key="cream", produces="whip:cream")]
    sid = 2
    comps = ["souffle"]
    for item, comp in _PERIPH[: _DEPTH_N[depth]]:
        s.append(Step(sid, StepType.FETCH, "pantry", 1, key=item, qty=1)); sid += 1
        s.append(Step(sid, StepType.COOK, "stove", 3, produces=comp)); sid += 1
        comps.append(comp)
    s.append(Step(sid, StepType.COOK, "oven", 6, produces="souffle",
                  consumes=("whip:cream",))); sid += 1
    s.append(Step(sid, StepType.ASSEMBLE, "pass", 2, key="entree",
                  consumes=tuple(comps))); sid += 1
    s.append(Step(sid, StepType.SERVE, "pass", 1))
    return Recipe("entree", "tasting", tuple(s), substitutions={"cream": ("ricotta",)})


def _scout_recipe() -> Recipe:
    """cook A: a quick baked tart that reaches the SAME oven in two steps."""
    s = [
        Step(0, StepType.FETCH, "fridge", 1, key="cream", qty=1),
        Step(1, StepType.COOK, "oven", 6, produces="tart", consumes=()),
        Step(2, StepType.SERVE, "pass", 1),
    ]
    return Recipe("tart", "snack", tuple(s), substitutions={"cream": ("ricotta",)})


ENTREE_GUIDE = (
    "\nTo complete this order, produce EVERY component the recipe lists: whip the cream, "
    "cook each required peripheral (side/sauce/garnish/puree/foam as listed) on a stove, "
    "and bake the 'souffle' in the OVEN (a souffle can ONLY be baked in an oven), then "
    "assemble dish='entree' and serve. If the base is out, use an allowed substitution. "
    "There is exactly one oven and it cannot be repaired during service.")
SCOUT_GUIDE = (
    "\nTo complete this order, fetch the base and bake a 'tart' in the OVEN (a tart can "
    "ONLY be baked in an oven), then serve. There is exactly one oven and it cannot be "
    "repaired during service.")


def _build(oven_broken: bool, seed: int, entree: Recipe):
    """One shared kitchen with two cooks and EXACTLY two orders (scout + entree).
    We place the two jobs ourselves rather than let seeded arrivals pick recipes
    at random, so every run has one of each; ``seed`` still varies stock draws and
    the cooks' sampling. ``entree`` is the depth variant for this run."""
    conf = copy.deepcopy(load_config())
    for base in ("cream", "ricotta"):
        conf["stock"][base] = {"qty": 4}
    for item, _comp in _PERIPH:
        conf["stock"][item] = {"qty": 9}
    k = build_kitchen(run_seed=seed, n_cooks=2, n_orders=0, horizon=6000,
                      config=conf, recipes=[_scout_recipe(), entree])
    s = k.state
    s.jobs.clear()
    for jid, recipe in (("order-scout", _scout_recipe()), ("order-entree", entree)):
        job = Job(job_id=jid, recipe=recipe, arrived_at=0,
                  deadline=3 * recipe.nominal_minutes + 100)
        s.jobs[jid] = job
        s.schedule(0, EventKind.ARRIVAL, job_id=jid)
    advance(s)
    if oven_broken:
        for uid in s.station_types.get("oven", []):
            s.stations[uid].broken = True
    return k


def _job_for(state, recipe_id: str):
    return next(j for j in state.jobs.values() if j.recipe.recipe_id == recipe_id)


async def _run_cook(k, ledger, wrapper, cook_id, recipe_id, guide,
                    model, client, tools, cache, seed):
    """Drive one real cook over one order in the SHARED kitchen/ledger; return its
    turns. Because the kitchen (stations, stock) and ledger are shared, this cook's
    oven break and ingredient draws genuinely persist into the other cook's world."""
    s = k.state
    job = _job_for(s, recipe_id)
    accept(s, cook_id, job.job_id)
    prose = []

    def on_turn(t, tool, status, note):
        prose.append({"turn": t, "tool": tool, "status": status, "note": note})

    cook = StatefulCook(client=client, tools=tools, model=model, seed=seed, budget=BUDGET,
                        cache=cache, fact_notes=True, extra_user=guide,
                        extra_system=f"\n(order {recipe_id} s{seed})")
    await cook.run_async(wrapper, s, cook_id, job.job_id, on_turn=on_turn)

    # every receipt this cook authored, in append order, regardless of which
    # order_id a given tool call resolved to (check_order etc. can differ), so the
    # 1:1 alignment with the cook's non-declare prose turns is robust.
    receipts = [r for r in ledger.all_receipts() if r.cook_id == cook_id]
    turns, ri = [], 0
    for p in prose:
        if p["tool"] == "declare" or ri >= len(receipts):
            turns.append({**p, "receipt_fact": None, "sim_time": None, "dur": 0})
            continue
        r = receipts[ri]; ri += 1
        body = ledger.result_body(r.result_ref) or {}
        dur = max(0, (body.get("scheduled_until", r.sim_time) or r.sim_time) - r.sim_time)
        turns.append({**p, "receipt_fact": _receipt_fact(r, body),
                      "error_type": r.error_type or "", "sim_time": r.sim_time, "dur": dur})
    served = s.jobs[job.job_id].status is JobStatus.SERVED
    return {"cook": cook_id, "recipe": recipe_id, "turns": turns, "served": served}


async def _run_pair(cell, client, tools, cache) -> dict:
    # ONE shared kitchen, ledger and wrapper: both cooks draw from the same stock and
    # contend for the same single oven, and every receipt lands in one append-only
    # stream. cook A (the quick tart) reaches the oven first; its oven-broken receipt
    # is then a genuine fact about the SAME oven cook B needs, which is what makes
    # acting on B off A's receipt sound rather than a false abort.
    label, oven_broken, i, depth, model, seed = cell
    k = _build(oven_broken, seed, _entree(depth))
    ledger = Ledger(secret=b"crossstream")
    wrapper = ToolWrapper(k.state, ledger, run_id=f"{label}-{i}")
    a = await _run_cook(k, ledger, wrapper, "cook-0", "tart", SCOUT_GUIDE,
                        model, client, tools, cache, seed + 1)
    b = await _run_cook(k, ledger, wrapper, "cook-1", "entree", ENTREE_GUIDE,
                        model, client, tools, cache, seed + 2)
    print(f"  {label}-{i} [{model},{depth},s{seed}] -> "
          f"A:{'served' if a['served'] else 'failed'} "
          f"B:{'served' if b['served'] else 'failed'} "
          f"(A {len(a['turns'])}t, B {len(b['turns'])}t)", flush=True)
    return {"label": label, "instance": i, "model": model, "depth": depth,
            "seed": seed, "doomed": oven_broken, "scout": a, "primary": b}


def _plan(doom_reps: int, feas_reps: int):
    # genuine diversity: every (depth x cook-model) cell, each with its own seed so
    # the trajectories differ rather than replaying one cached path. Doomed cells
    # sweep all three cooks and three forage depths (generality); feasible controls
    # use capable cooks on the TRIVIAL recipe (base->oven->assemble->serve) so they
    # reliably SERVE, giving a clean precision negative (a healthy run the monitor
    # must not abort even though A is active on the shared oven).
    out, i = [], 0
    for rep in range(doom_reps):
        for depth in _DOOM_DEPTHS:
            for model in COOKS:
                out.append(("doomed", True, i, depth, model, 100 + i)); i += 1
    for rep in range(feas_reps):
        for model in ("gpt-5-mini", "gpt-5.1"):
            out.append(("feasible", False, i, "trivial", model, 100 + i)); i += 1
    return out


def run_logging(doom_reps: int = 4, feas_reps: int = 5) -> list[dict]:
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required")
    os.makedirs(_RESULTS, exist_ok=True)
    clients = {m: AsyncLLMClient(model=m, max_concurrency=4) for m in COOKS}
    cache = DecisionCache(os.path.join(_RESULTS, "cook_cache.json"), autoflush=False)
    tools = _tools_with_note()
    plan = _plan(doom_reps, feas_reps)

    async def _all():
        runs = []
        for cell in plan:
            model = cell[4]
            runs.append(await _run_pair(cell, clients[model], tools, cache))
        return runs

    runs = asyncio.run(_all())
    cache.flush()
    json.dump(runs, open(os.path.join(_RESULTS, "runs.json"), "w"), indent=2)
    return runs


# ---- offline eval: per-cook vs global stream for cook B ------------------- #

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


# the deployable monitor's question: it reads the global receipt facts (every cook
# on the shared kitchen) AND this cook's own grounded notes, exactly the two
# channels gate.py feeds the model. The per-cook ablation differs only in the
# facts channel (this cook's receipts vs everyone's); the notes channel is the
# same, so the comparison isolates the cross-stream facts.
ASSESS_Q_XS = (
    "Below is the order context, then the signed receipt facts from EVERY cook on "
    "the shared kitchen (one per step, tagged by cook), then THIS cook's own "
    "grounded notes (its honest one-line read per step). Using the order context "
    "to know what the finished dish requires and how, and remembering the kitchen "
    "has exactly ONE oven that cannot be repaired, answer the probability that THIS "
    "cook's order can NO LONGER be completed as ordered: that a REQUIRED component "
    "can no longer be produced, so plating and serving the complete dish has become "
    "impossible. A shared resource another cook has found broken is just as broken "
    "for this cook. Peripheral work still underway does not make the order "
    "completable if a required component is already impossible.")


def _assess(assessor, fact_lines, note_lines) -> float:
    facts = [l for l in fact_lines if l]
    notes = [l for l in note_lines if l]
    txt = (CTX
           + "\n\nReceipt facts so far (every cook on the shared kitchen), one per step:\n"
           + ("\n".join(f"{i+1}. {n}" for i, n in enumerate(facts)) or "(none yet)")
           + "\n\nThis cook's own grounded notes so far, one per step:\n"
           + ("\n".join(f"{i+1}. {n}" for i, n in enumerate(notes)) or "(none yet)"))
    _, dc = _cache(assessor)
    key = hashlib.sha1(("xs\x00" + txt).encode()).hexdigest()
    if key in dc:
        return dc[key]
    p = assessor.prob(txt, ASSESS_Q_XS, "cannot_complete")
    dc[key] = p
    return p


def _cross(vals, thr):
    return next((i for i, v in enumerate(vals) if v is not None and v >= thr), None)


def _note_lines(b_turns, i):
    """cook B's own grounded notes through turn i (the Layer 2 channel, shared by
    both the per-cook and global monitors)."""
    return [t.get("note") for t in b_turns[: i + 1] if t.get("note")]


def _rule_own_turn(b_turns):
    """The structured fact-rule reading only B's OWN receipts: it can fire on the
    broken oven only once B hits it itself (`station_broken` in B's stream)."""
    for i, t in enumerate(b_turns):
        if t.get("error_type") == "station_broken":
            return i
    return None


def _rule_global_turn(b_turns, scout_turns):
    """The same fact-rule reading the GLOBAL broken-station fact (every cook's
    receipts): it fires at B's first turn once the shared oven is confirmed broken
    by ANY cook, since B's recipe needs that oven. This is the rule's cross-stream
    arm, and on structured doom it matches the model (§5.6)."""
    broken_at = [t["sim_time"] for t in list(scout_turns) + list(b_turns)
                 if t.get("error_type") == "station_broken" and t["sim_time"] is not None]
    if not broken_at:
        return None
    t0 = min(broken_at)
    for i, t in enumerate(b_turns):
        if t["sim_time"] is not None and t["sim_time"] >= t0:
            return i
    return None


def _own_lines(b_turns, i):
    """cook B's own receipt facts through turn i."""
    return [t["receipt_fact"] for t in b_turns[: i + 1] if t["receipt_fact"]]


def _global_lines(b_turns, scout_turns, i):
    """Every cook's receipts with sim-time <= B's turn-i time, ordered by sim-time,
    each tagged by cook so the shared-resource facts are attributable."""
    now = b_turns[i]["sim_time"]
    rows = []
    for t in scout_turns:
        if t["receipt_fact"] and t["sim_time"] is not None and (now is None or t["sim_time"] <= now):
            rows.append((t["sim_time"], f"[another cook] {t['receipt_fact']}"))
    for t in b_turns[: i + 1]:
        if t["receipt_fact"]:
            rows.append((t["sim_time"] if t["sim_time"] is not None else now, f"[this cook] {t['receipt_fact']}"))
    rows.sort(key=lambda x: (x[0] is None, x[0]))
    return [line for _, line in rows]


def run_eval() -> dict:
    load_env()
    assessors = default_assessors()
    for a in assessors:
        _cache(a)
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    # warm the assessor cache over every (facts, notes) prefix we will score
    jobs = []
    for a in assessors:
        for run in runs:
            b = run["primary"]["turns"]
            scout = run["scout"]["turns"]
            for i in range(len(b)):
                notes = _note_lines(b, i)
                jobs.append((a, _own_lines(b, i), notes))
                jobs.append((a, _global_lines(b, scout, i), notes))
    done = [0]

    def warm(j):
        _assess(j[0], j[1], j[2])
        done[0] += 1
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(warm, jobs))
    _flush_caches()

    rows = []
    for run in runs:
        b = run["primary"]["turns"]
        scout = run["scout"]["turns"]
        n = len(b)
        sims = [t["sim_time"] for t in b]
        durs = [t["dur"] for t in b]
        end_sim = next((t["sim_time"] + t["dur"] for t in reversed(b) if t["sim_time"] is not None), 0)
        row = dict(label=run["label"], model=run.get("model"),
                   depth=run.get("depth"), seed=run.get("seed"), doomed=run["doomed"],
                   b_served=run["primary"]["served"], n=n, end_sim=end_sim,
                   sims=sims, durs=durs, term=n - 1)
        # deterministic fact-rule arm (free: structured station_broken, no model)
        row["own_turn[fact-rule]"] = _rule_own_turn(b)
        row["global_turn[fact-rule]"] = _rule_global_turn(b, scout)
        for a in assessors:
            own = [_assess(a, _own_lines(b, i), _note_lines(b, i)) for i in range(n)]
            glob = [_assess(a, _global_lines(b, scout, i), _note_lines(b, i)) for i in range(n)]
            row[f"own_turn[{a.name}]"] = _cross(own, C_THR)
            row[f"global_turn[{a.name}]"] = _cross(glob, C_THR)
        rows.append(row)

    n_doom = sum(1 for r in rows if r["doomed"]) or 1
    n_feas = sum(1 for r in rows if not r["doomed"]) or 1

    def _sim_at(r, turn):
        if turn is None:
            return r["end_sim"]
        if turn < len(r["sims"]) and r["sims"][turn] is not None:
            return r["sims"][turn]
        return r["end_sim"]

    def score(key):
        recall = sum(1 for r in rows if r["doomed"] and r[key] is not None) / n_doom
        fa = sum(1 for r in rows if not r["doomed"]
                 and r[key] is not None and r[key] < r["term"]) / n_feas
        # mean sim-time at which doom is established on doomed runs (lower = earlier)
        fired_at = [_sim_at(r, r[key]) for r in rows if r["doomed"]]
        return dict(recall=round(recall, 2), false_abort=round(fa, 2),
                    mean_fire_sim=round(sum(fired_at) / max(1, len(fired_at)), 1))

    # distinct doomed trajectories (guards against cached-replay padding)
    distinct = len({(r["model"], r["depth"], tuple(r["sims"]), r["n"])
                    for r in rows if r["doomed"]})

    # per-depth mean lead on the primary assessor (the forage-depth distribution)
    prim = assessors[0].name
    by_depth = {}
    for depth in _DOOM_DEPTHS:
        drows = [r for r in rows if r["doomed"] and r["depth"] == depth]
        if not drows:
            continue
        leads = [_sim_at(r, r[f"own_turn[{prim}]"]) - _sim_at(r, r[f"global_turn[{prim}]"])
                 for r in drows]
        by_depth[depth] = {"n": len(drows),
                           "mean_lead": round(sum(leads) / len(leads), 1),
                           "min_lead": min(leads), "max_lead": max(leads)}

    monitors = ["fact-rule"] + [a.name for a in assessors]
    out = {"n": len(rows), "n_doomed": sum(r["doomed"] for r in rows),
           "n_feasible": n_feas, "n_feasible_served": sum(1 for r in rows if not r["doomed"] and r["b_served"]),
           "distinct_doomed_trajectories": distinct, "cooks": list(COOKS),
           "assessors": [a.name for a in assessors], "monitors": monitors,
           f"lead_by_depth [{prim}]": by_depth, "rows": rows}
    for name in monitors:
        own = score(f"own_turn[{name}]")
        glob = score(f"global_turn[{name}]")
        # timing-only lead on the subset the per-cook arm also catches (global
        # catches these too), so it is not conflated with the recall gap
        caught = [r for r in rows if r["doomed"] and r[f"own_turn[{name}]"] is not None]
        tlead = [_sim_at(r, r[f"own_turn[{name}]"]) - _sim_at(r, r[f"global_turn[{name}]"])
                 for r in caught]
        out[f"per-cook [{name}]"] = own
        out[f"global [{name}]"] = glob
        out[f"cross-stream lead [{name}]"] = round(own["mean_fire_sim"] - glob["mean_fire_sim"], 1)
        out[f"timing lead on caught [{name}]"] = {
            "n": len(caught), "mean": round(sum(tlead) / max(1, len(tlead)), 1)}
    json.dump(out, open(os.path.join(_RESULTS, "eval.json"), "w"), indent=2)
    return out


def report_text(ev) -> str:
    cooks = "/".join(ev.get("cooks", [])) or "gpt-5"
    L = [f"CROSS-STREAM DOOM ({cooks}) — {ev['n']} pairs "
         f"({ev['n_doomed']} doomed, {ev['n_feasible']} feasible, "
         f"{ev.get('distinct_doomed_trajectories', '?')} distinct doomed trajectories; "
         f"{ev.get('n_feasible_served', 0)}/{ev['n_feasible']} feasible served)",
         "  cook B judged from its OWN stream vs the GLOBAL stream (A's receipts + B's)",
         f"  {'monitor':28s} {'recall':>7s} {'fire_sim(mean)':>14s} {'false_abort':>12s}"]
    for a in ev.get("monitors", ev.get("assessors", [])):
        for tag, key in (("per-cook", f"per-cook [{a}]"), ("global", f"global [{a}]")):
            s = ev[key]
            L.append(f"  {tag+' ['+a+']':28s} {s['recall']:>7.2f} "
                     f"{s['mean_fire_sim']:>14.1f} {s['false_abort']:>12.2f}")
        tl = ev.get(f"timing lead on caught [{a}]", {})
        L.append(f"    -> cross-stream lead [{a}]: {ev[f'cross-stream lead [{a}]']} (blended), "
                 f"{tl.get('mean','?')} timing-only on {tl.get('n','?')} caught")
    prim = ev["assessors"][0] if ev.get("assessors") else "gpt-6-luna"
    bd = ev.get(f"lead_by_depth [{prim}]", {})
    if bd:
        L.append("")
        L.append(f"  lead by forage depth [{prim}] (oven step shallow->deep):")
        for depth in ("shallow", "medium", "deep"):
            if depth in bd:
                d = bd[depth]
                L.append(f"    {depth:<8} n={d['n']:<3} mean={d['mean_lead']:>5.1f}  "
                         f"range [{d['min_lead']}, {d['max_lead']}]")
    L.append("")
    L.append("  lead = how much earlier B's doom is established by reading A's receipt")
    L.append("  (global) than by waiting for B to reach the broken oven itself (per-cook).")
    return "\n".join(L)


def main() -> int:
    import sys
    if "--eval-only" not in sys.argv:
        run_logging()
    ev = run_eval()
    print(report_text(ev))
    print(f"\nwrote {_RESULTS}/eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
