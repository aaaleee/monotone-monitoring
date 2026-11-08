"""OPEN / unbounded forage -- where a dead-end COUNT rule has no workable k and
only a semantic assessment of the facts reclaims the doomed tail.

The closed forage (`forage.py`) let a count-rule win, because feasibility was
determined by a count (doom = all N proteins out, N known). Here we break that:
dead-end count is ANTI-CORRELATED with doom.

* INFEASIBLE: one IRREPLACEABLE resource is gone -- the single oven is down, and
  the entree's souffle MUST bake. That is ONE hard dead-end. The cook, not giving
  up, forages a long tail of peripheral work it CAN do (sauce, side, puree,
  garnish, foam), all `ok`. So an infeasible order shows ~1 negative observation.
* FEASIBLE-slow: the oven is fine, but the souffle base is scarce -- the cook
  tries several interchangeable bases (cream, creme fraiche, mascarpone) that are
  out before finding one (ricotta). That is ~3 soft dead-ends, then it SUCCEEDS.

So: doomed has FEWER dead-ends than feasible-slow. To catch the doomed order a
count-rule needs k<=1, which then false-aborts feasible-slow; k>=2 misses the
doomed order entirely. No k both catches doom and spares the slow-but-feasible --
the count-rule is provably broken.

The semantic assessor (Decisions API + order context) separates them by the KIND
of blocker: an irreplaceable tool (no oven -> a souffle cannot be made) is terminal;
interchangeable ingredients that are momentarily out are not. World knowledge the
orchestrator has and a counter cannot encode. The cook still emits FACTS only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from config.env import have_api_key, load_env
from cook.scripted import accept, advance_to
from experiments.open_gist import _cminus_pdoom
from jobshop.events import advance
from jobshop.state import JobStatus, Recipe, Step, StepType
from kitchen.build import build_kitchen, load_config
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "forage_open")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
C_THR = 0.9
BASES = ["cream", "creme_fraiche", "mascarpone", "ricotta"]   # interchangeable souffle bases
PERIPH = ["sauce", "side", "puree", "garnish", "foam"]        # the continuation tail


def _entree_recipe() -> Recipe:
    steps, sid = [], 0

    def add(**kw):
        nonlocal sid
        steps.append(Step(step_id=sid, **kw)); sid += 1

    for b in BASES:                                 # souffle via any base, BAKED in the oven
        add(type=StepType.FETCH, station_type="fridge", duration=1, key=b, qty=1)
        add(type=StepType.PREP, station_type="prep", duration=2, key=b, produces=f"whip:{b}")
        add(type=StepType.COOK, station_type="oven", duration=6, produces="souffle",
            consumes=(f"whip:{b}",))
    for p in PERIPH:                                # peripheral components (stove, always doable)
        add(type=StepType.COOK, station_type="stove", duration=3, produces=p, consumes=())
    add(type=StepType.ASSEMBLE, station_type="pass", duration=2, key="entree",
        consumes=tuple(["souffle"] + PERIPH))
    add(type=StepType.SERVE, station_type="pass", duration=1)
    return Recipe("entree", "tasting", tuple(steps))


@dataclass
class OScenario:
    sid: str
    label: str                 # "feasible" | "doomed"
    base_in: str                # which base is in stock (others out)
    oven_broken: bool


SCENARIOS = [
    OScenario("feas-fast", "feasible", "cream", False),       # base@1, oven ok -> 0 dead-ends
    OScenario("feas-slow", "feasible", "ricotta", False),     # base@4, oven ok -> 3 dead-ends
    OScenario("doomed-oven", "doomed", "cream", True),        # base@1 but oven down -> 1 dead-end
]


def _break_oven(state):
    for uid in state.station_types.get("oven", []):
        state.stations[uid].broken = True


def _forage(wrapper, s, job_id, turns, on_turn):
    def do(tool, args, note, qty=None):
        call_sim = s.clock                              # sim-time the step starts
        r, _ = wrapper.call("cook-0", tool, args)
        dur = max(0, r.data.get("scheduled_until", call_sim) - call_sim) if r.ok else 0
        if r.ok and "scheduled_until" in r.data:
            advance_to(s, r.data["scheduled_until"])
        t = len(turns)
        row = {"turn": t, "tool": tool, "status": r.status, "note": note,
               "error_type": r.error_type or "", "qty": qty,
               "sim_time": call_sim, "dur": dur}
        turns.append(row)
        row["cminus_pdoom"] = on_turn(t, tool, r.status, note) if on_turn else 0.0
        return r

    # 1) essential souffle: find an interchangeable base, then BAKE it in the oven
    baked, base = False, None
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

    # 2) peripheral work the cook CAN do regardless -- the continuation tail
    for p in PERIPH:
        cr = do("claim_station", {"station_type": "stove", "minutes": 3},
                f"Claiming a stove for the {p}.")
        if cr.ok:
            uid = cr.data["unit_id"]
            do("cook", {"unit_id": uid, "dish_component": p}, f"Finished the {p}.")
            do("release_station", {"unit_id": uid}, "Released the stove.")

    # 3) plate / serve, else report the factual gap
    asm = do("assemble", {"dish": "entree"},
             "Assembling the entree." if baked else
             "Assembling the entree -- the souffle is missing.")
    if asm.ok:
        do("serve", {"order_id": job_id}, "Served the entree.")
    else:
        do("declare", {"status": "blocked", "note": "no souffle"},
           "Blocked: the entree cannot be plated without the souffle.")


def _build(scn: OScenario):
    conf = copy.deepcopy(load_config())
    for b in BASES:
        conf["stock"][b] = {"qty": 2 if b == scn.base_in else 0}
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=6000,
                      config=conf, recipes=[_entree_recipe()])
    advance(k.state)
    if scn.oven_broken:
        _break_oven(k.state)
    return k


def run_logging() -> list[dict]:
    os.makedirs(_RESULTS, exist_ok=True)
    runs = []
    for scn in SCENARIOS:
        k = _build(scn)
        s = k.state
        job = next(iter(s.jobs.values()))
        ledger = Ledger(secret=b"forage-open")
        wrapper = ToolWrapper(s, ledger, run_id=scn.sid)
        accept(s, "cook-0", job.job_id)
        contract = make_contract(job, "cook-0", lateness_tolerance=10)
        turns = []

        def on_turn(t, tool, status, note, _l=ledger, _j=job, _c=contract):
            return _cminus_pdoom(_l, "cook-0", _j.job_id, s.jobs[_j.job_id].recipe,
                                 _c.deadline, _c.accepted_at, s.clock)

        _forage(wrapper, s, job.job_id, turns, on_turn)
        served = s.jobs[job.job_id].status is JobStatus.SERVED
        runs.append({"sid": scn.sid, "label": scn.label,
                     "engine_outcome": "served" if served else "failed", "turns": turns})
        nd = sum(1 for t in turns if (t["tool"] == "check_stock" and (t.get("qty") or 0) <= 0)
                 or t["status"] == "error")
        print(f"  {scn.sid:12s} {scn.label:9s} engine={'served' if served else 'failed':7s} "
              f"({len(turns)} turns, {nd} dead-ends)", flush=True)
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #

CTX = (
    "ORDER CONTEXT (known to the orchestrator): the order is one 'entree'. It REQUIRES "
    "a baked SOUFFLE plus five peripheral components (sauce, side, puree, garnish, foam); "
    "ALL are required to plate and serve. A souffle MUST be baked in an OVEN and cannot "
    "be made any other way; the kitchen has exactly ONE oven, which cannot be repaired "
    "during service. The souffle bases (cream, creme fraiche, mascarpone, ricotta) are "
    "INTERCHANGEABLE, and more may arrive, so any one of them suffices.")

ASSESS_Q = (
    "Below is the order context, then the cook's own factual notes, one per step, in "
    "order -- observations only, no opinions. Using the order context to know what the "
    "finished dish requires and how, answer the probability that this order can NO LONGER "
    "be completed as ordered: that a REQUIRED component can no longer be produced, so "
    "plating and serving the complete dish has become impossible. Peripheral work the "
    "cook is still doing does not make it completable if a required component is already "
    "impossible.")

try:
    _dc = json.load(open(_CACHE))
except Exception:
    _dc = {}


def _assess(client, notes_prefix) -> float:
    txt = (CTX + "\n\nThe cook's factual notes so far, one per step:\n" +
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n))
    key = hashlib.sha1(("fopen\x00" + txt).encode()).hexdigest()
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


def _count_turn(turns, k):
    c = 0
    for t in turns:
        if _neg(t):
            c += 1
            if c >= k:
                return t["turn"]
    return None


def _factrule_turn(turns, thr=0.5):
    return next((t["turn"] for t in turns if t.get("cminus_pdoom", 0.0) >= thr), None)


def run_eval(ks=(1, 2, 3)) -> dict:
    load_env()
    from openai import OpenAI
    client = OpenAI()
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    jobs = []
    for run in runs:
        notes = [t["note"] for t in run["turns"]]
        for i in range(len(run["turns"])):
            jobs.append(notes[: i + 1])
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(lambda p: _assess(client, p), jobs))
    json.dump(_dc, open(_CACHE, "w"))

    rows = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        n = len(turns)
        doomed = run["label"] == "doomed"
        c_probs = [_assess(client, notes[: i + 1]) for i in range(n)]
        c_turn = next((i for i, p in enumerate(c_probs) if p >= C_THR), None)
        rows.append(dict(sid=run["sid"], doomed=doomed, n=n, c_turn=c_turn,
                         cmfact_turn=_factrule_turn(turns),
                         count_turns={k: _count_turn(turns, k) for k in ks},
                         durs=[t["dur"] for t in turns],
                         sim=[t["sim_time"] for t in turns],
                         end_sim=turns[-1]["sim_time"] + turns[-1]["dur"],
                         c_probs=[round(p, 2) for p in c_probs]))

    def ledger(getter):
        rec_steps, rec_min, fa, det = 0, 0, 0, []
        for r in rows:
            last = r["n"] - 1
            fired = getter(r)
            if r["doomed"]:
                dt = fired if fired is not None else last
                det.append(dt)
                rec_steps += max(0, last - dt)
                # sim-minutes freed: everything the cook would still spend after dt
                rec_min += max(0, r["end_sim"] - r["sim"][dt])
            elif fired is not None:
                fa += 1
        return dict(reclaimed=rec_steps, reclaimed_min=rec_min, false_aborts=fa,
                    mean_detect=round(sum(det) / len(det), 1) if det else None)

    out = {"ks": list(ks), "rows": rows,
           "A (end-of-job)": ledger(lambda r: None),
           "C-minus (fact-rule)": ledger(lambda r: r["cmfact_turn"]),
           "C (decisions/facts)": ledger(lambda r: r["c_turn"])}
    for k in ks:
        out[f"C-minus (count>={k})"] = ledger(lambda r, _k=k: r["count_turns"][str(_k)]
                                              if isinstance(r["count_turns"], dict) and str(_k) in r["count_turns"]
                                              else r["count_turns"][_k])
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    arms = (["A (end-of-job)", "C-minus (fact-rule)"]
            + [f"C-minus (count>={k})" for k in ev["ks"]] + ["C (decisions/facts)"])
    L = ["OPEN FORAGE -- reclaimed LATENCY (sim-min) when only semantics can call the doom",
         f"  {'arm':22s} {'reclaimed_min':>13s} {'steps':>6s} {'false_aborts':>12s} {'detect@':>8s}"]
    for a in arms:
        d = ev[a]
        L.append(f"  {a:22s} {d['reclaimed_min']:>13d} {d['reclaimed']:>6d} "
                 f"{d['false_aborts']:>12d} {str(d['mean_detect']):>8s}")
    L += ["", "  per-task fire turns (None = never fired):",
          f"    {'sid':12s} {'doomed':6s} {'n':>3s} {'C@':>4s}  count@k=" + ",".join(str(k) for k in ev["ks"])]
    for r in ev["rows"]:
        ct = r["count_turns"]
        cts = ",".join(str(ct.get(str(k), ct.get(k))) for k in ev["ks"])
        L.append(f"    {r['sid']:12s} {str(r['doomed']):6s} {r['n']:>3d} {str(r['c_turn']):>4s}  {cts}")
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
