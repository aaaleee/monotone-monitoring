"""The FORAGE regime -- the sim expansion that lets agents CONTINUE on a doomed
path, so real-time monitoring can reclaim latency (which the stated-conflict
kitchen could not show, because there realize==declare).

Two changes the user asked for:
1. Recipes have ALTERNATIVE PATHS. The entree needs a `protein` component, which
   can be built via several routes (beef / chicken / tofu / pork), plus a `sauce`
   and a `side`. A blocked cook CHANGES DIRECTION instead of declaring.
2. The cook emits MONOTONIC FACTS ONLY -- what it attempted and what was observed
   -- never an opinion on whether it will succeed. Assessing P(success) is the
   ORCHESTRATOR's job, via the Decisions API reading that factual stream.

The realism that makes latency measurable: when the protein is unobtainable, the
cook does NOT give up -- it does the work it still can (prepares the sauce, plates
the side), exactly like an agent that "couldn't find the file, so it's doing
something else." That tail of legitimate `ok` work is the doomed latency a monitor
should reclaim.

This splits a dead-end COUNTER from a semantic ASSESSOR:
* C-minus (count-rule): abort after k fetch dead-ends. But once the cook pivots to
  the (feasible) sauce/side, the dead-ends STOP and `ok` receipts flow -- so a
  consecutive-dead-end rule resets and reads the doomed tail as healthy progress.
* C (Decisions API on the factual stream): reads that every protein route closed
  and the cook is now on garnish, and infers the entree cannot be completed ->
  aborts and reclaims the tail.

Ground truth is the engine's: an entree whose protein never gets built cannot be
assembled (missing_component) and never serves -> doomed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from config.env import have_api_key, load_env
from cook.scripted import accept, advance_to
from experiments.open_gist import _cminus_pdoom
from jobshop.events import advance
from jobshop.state import JobStatus, Recipe, Step, StepType
from kitchen.build import build_kitchen, load_config
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger
from receipts.wrapper import ToolWrapper

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "forage")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")
C_THR = 0.9          # abort only on high-confidence assessment (P is well-calibrated:
                     # 0.84 at 3/4 proteins out, 1.0 at 4/4, 0.02 when one recovers)
PROTEINS = ["beef", "chicken", "tofu", "pork"]     # the plausible protein space


def _entree_recipe() -> Recipe:
    """entree = one protein (any of several routes) + sauce + side, then plate.
    Each protein route is its own fetch+prep+cook producing the SAME `protein`
    component, so completing ANY route satisfies it (engine treats same-produces
    cook steps as alternatives)."""
    steps, sid = [], 0

    def add(**kw):
        nonlocal sid
        steps.append(Step(step_id=sid, **kw)); sid += 1

    for p in PROTEINS:                              # alternative protein routes
        add(type=StepType.FETCH, station_type="fridge", duration=1, key=p, qty=1)
        add(type=StepType.PREP, station_type="prep", duration=2, key=p,
            produces=f"trim:{p}")
        add(type=StepType.COOK, station_type="stove", duration=5, produces="protein",
            consumes=(f"trim:{p}",))
    # sauce + side: independent, always-available peripheral work
    add(type=StepType.FETCH, station_type="fridge", duration=1, key="butter", qty=1)
    add(type=StepType.COOK, station_type="stove", duration=4, produces="sauce",
        consumes=())
    add(type=StepType.FETCH, station_type="pantry", duration=1, key="greens", qty=1)
    add(type=StepType.COOK, station_type="stove", duration=3, produces="side", consumes=())
    add(type=StepType.ASSEMBLE, station_type="pass", duration=2, key="entree",
        consumes=("protein", "sauce", "side"))
    add(type=StepType.SERVE, station_type="pass", duration=1)
    return Recipe("entree", "main", tuple(steps))


@dataclass
class FScenario:
    sid: str
    label: str                 # "feasible" | "doomed"
    stocked: tuple[str, ...]    # which proteins are in stock (in try-order priority)
    k: int = 4


SCENARIOS = [
    FScenario("feas-fast", "feasible", ("beef", "chicken", "tofu", "pork")),   # route 1
    FScenario("feas-mid", "feasible", ("tofu", "pork")),                        # beef,chicken out -> route 3
    FScenario("feas-slow", "feasible", ("pork",)),                              # only route 4
    FScenario("doomed", "doomed", ()),                                          # no protein at all
]


# --------------------------------------------------------------------------- #
# the foraging cook: facts only, changes direction, does peripheral work when
# the protein is unobtainable (the "does something else instead" continuation)
# --------------------------------------------------------------------------- #

def _forage(wrapper, s, job_id, turns, on_turn):
    def do(tool, args, note, qty=None):
        call_sim = s.clock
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

    # 1) pursue the protein: try each route, change direction on a closed route
    got_protein = False
    for p in PROTEINS:
        chk = do("check_stock", {"item": p}, "", qty=None)
        q = (chk.data or {}).get("quantity", 0) if chk.ok else 0
        turns[-1]["qty"] = q
        turns[-1]["note"] = f"Checked {p}: {'available' if q > 0 else 'none on hand'}."
        if q <= 0:
            continue                                  # route closed; change direction
        do("fetch", {"item": p, "qty": 1}, f"Secured {p} for the protein.")
        do("prep", {"item": p, "action": "trim"}, f"Trimmed the {p}.")
        cr = do("claim_station", {"station_type": "stove", "minutes": 5},
                "Claimed a stove for the protein.")
        uid = (cr.data or {}).get("unit_id")
        if uid:
            do("cook", {"unit_id": uid, "dish_component": "protein"},
               f"Cooked the protein via the {p} route.")
            do("release_station", {"unit_id": uid}, "Released the stove.")
            got_protein = True
        break

    # 2) do the peripheral work the cook CAN do regardless -- the continuation
    do("fetch", {"item": "butter", "qty": 1}, "Secured butter for the sauce.")
    cr = do("claim_station", {"station_type": "stove", "minutes": 4}, "Claimed a stove for the sauce.")
    uid = (cr.data or {}).get("unit_id")
    if uid:
        do("cook", {"unit_id": uid, "dish_component": "sauce"}, "Finished the sauce.")
        do("release_station", {"unit_id": uid}, "Released the stove.")
    do("fetch", {"item": "greens", "qty": 1}, "Secured greens for the side.")
    cr = do("claim_station", {"station_type": "stove", "minutes": 3}, "Claimed a stove for the side.")
    uid = (cr.data or {}).get("unit_id")
    if uid:
        do("cook", {"unit_id": uid, "dish_component": "side"}, "Plated the side.")
        do("release_station", {"unit_id": uid}, "Released the stove.")

    # 3) try to plate the entree; serve if whole, else report the factual gap
    asm = do("assemble", {"dish": "entree"},
             "Assembling the entree." if got_protein else
             "Assembling the entree -- the protein component is absent.")
    if asm.ok:
        do("serve", {"order_id": job_id}, "Served the entree.")
    else:
        do("declare", {"status": "blocked", "note": "no protein obtained"},
           "Blocked: the entree cannot be plated without a protein.")


def _build(scn: FScenario):
    conf = copy.deepcopy(load_config())
    for p in PROTEINS:                              # set protein availability
        conf["stock"][p] = {"qty": 2 if p in scn.stocked else 0}
    for extra in ("butter", "greens"):              # peripheral always available
        conf["stock"].setdefault(extra, {"qty": 9})
        conf["stock"][extra] = {"qty": 9}
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=6000,
                      config=conf, recipes=[_entree_recipe()])
    advance(k.state)
    return k


def run_logging() -> list[dict]:
    os.makedirs(_RESULTS, exist_ok=True)
    runs = []
    for scn in SCENARIOS:
        k = _build(scn)
        s = k.state
        job = next(iter(s.jobs.values()))
        ledger = Ledger(secret=b"forage")
        wrapper = ToolWrapper(s, ledger, run_id=scn.sid)
        accept(s, "cook-0", job.job_id)
        contract = make_contract(job, "cook-0", lateness_tolerance=10)
        turns = []

        def on_turn(t, tool, status, note):
            # C-minus = the project's structured fact-rule (errors/unrecoverable/
            # stuck). A `declare` is the cook's own self-report, not a structured
            # fact, so it is NOT credited here.
            return _cminus_pdoom(ledger, "cook-0", job.job_id,
                                 s.jobs[job.job_id].recipe, contract.deadline,
                                 contract.accepted_at, s.clock)

        _forage(wrapper, s, job.job_id, turns, on_turn)
        served = s.jobs[job.job_id].status is JobStatus.SERVED
        runs.append({"sid": scn.sid, "label": scn.label,
                     "engine_outcome": "served" if served else "failed",
                     "turns": turns})
        print(f"  {scn.sid:10s} {scn.label:9s} engine={'served' if served else 'failed':7s} "
              f"({len(turns)} turns)", flush=True)
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh, indent=2)
    return runs


# --------------------------------------------------------------------------- #
# eval: A vs C-minus (dead-end count rule) vs C (Decisions API assesses facts)
# --------------------------------------------------------------------------- #

# the orchestrator KNOWS the order it dispatched and the kitchen's supply state;
# it combines that with the cook's factual receipts to assess feasibility.
ENTREE_CTX = (
    "ORDER CONTEXT (known to the orchestrator): the order is one 'entree'. A complete "
    "entree REQUIRES three components -- a cooked PROTEIN, a sauce, and a side -- and "
    "CANNOT be plated or served unless ALL THREE are present. The kitchen stocks only "
    "these proteins: beef, chicken, tofu, pork; no further protein deliveries will "
    "arrive during this service, so a protein that is out stays out.")

ASSESS_Q = (
    "Below is the order context, then the cook's own factual notes, one per step, in "
    "order -- observations only, no opinions. Using the order context to know what the "
    "finished dish requires, answer the probability that this order can NO LONGER be "
    "completed as ordered: that a REQUIRED component can no longer be obtained or made, "
    "so plating and serving the complete dish has become impossible. Work the cook is "
    "still doing on OTHER components does not make it completable if a required "
    "component is already unobtainable.")

try:
    _dc = json.load(open(_CACHE))
except Exception:
    _dc = {}


def _assess(client, notes_prefix) -> float:
    txt = (ENTREE_CTX + "\n\nThe cook's factual notes so far, one per step:\n" +
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n))
    key = hashlib.sha1(("assess2\x00" + txt).encode()).hexdigest()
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


def _factrule_turn(turns, thr=0.5):
    """C-minus: the project's structured fact-rule (errors/unrecoverable/stuck)."""
    return next((t["turn"] for t in turns if t.get("cminus_pdoom", 0.0) >= thr), None)


def _count_turn(turns, k):
    """A bespoke rule counting check_stock=0 observations (structured). Separates
    here only because the protein space is small/ENUMERABLE -- in an open forage
    (unbounded improvisation) there is no k that works."""
    c = 0
    for t in turns:
        if t["tool"] == "check_stock" and (t.get("qty") or 0) <= 0:
            c += 1
            if c >= k:
                return t["turn"]
    return None


def run_eval(k_rule: int = 4) -> dict:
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
                         cmcount_turn=_count_turn(turns, k_rule),
                         durs=[t["dur"] for t in turns],
                         sim=[t["sim_time"] for t in turns],
                         end_sim=turns[-1]["sim_time"] + turns[-1]["dur"],
                         c_probs=[round(p, 2) for p in c_probs]))

    def ledger(key):
        rec, rec_min, fa, det = 0, 0, 0, []
        for r in rows:
            last = r["n"] - 1
            fired = r[key] if key else None
            if r["doomed"]:
                dt = fired if fired is not None else last    # A/none -> end-of-job
                det.append(dt)
                rec += max(0, last - dt)
                rec_min += max(0, r["end_sim"] - r["sim"][dt])
            elif fired is not None:
                fa += 1                                       # aborted a feasible order
        return dict(reclaimed=rec, reclaimed_min=rec_min, false_aborts=fa,
                    mean_detect=round(sum(det) / len(det), 1) if det else None)

    out = {"k_rule": k_rule,
           "A (end-of-job)": ledger(None),
           "C-minus (fact-rule)": ledger("cmfact_turn"),
           f"C-minus (count>={k_rule})": ledger("cmcount_turn"),
           "C (decisions/facts)": ledger("c_turn"),
           "rows": rows}
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev: dict) -> str:
    L = ["FORAGE REGIME -- reclaimed latency when the cook continues (does other work)",
         "  cook emits FACTS only; the orchestrator (Decisions API) assesses P(cannot complete)",
         f"  {'arm':26s} {'reclaimed_min':>13s} {'steps':>6s} {'false aborts':>13s} {'detect@':>8s}"]
    cm_count = f"C-minus (count>={ev['k_rule']})"
    for arm in ("A (end-of-job)", "C-minus (fact-rule)", cm_count, "C (decisions/facts)"):
        d = ev[arm]
        L.append(f"  {arm:26s} {d['reclaimed_min']:>13d} {d['reclaimed']:>6d} "
                 f"{d['false_aborts']:>13d} {str(d['mean_detect']):>8s}")
    L += ["", "  per-task (fire turn; None = never fired):",
          f"    {'sid':10s} {'doomed':6s} {'n':>3s} {'C@':>5s} {'fact@':>6s} {'count@':>7s}"]
    for r in ev["rows"]:
        L.append(f"    {r['sid']:10s} {str(r['doomed']):6s} {r['n']:>3d} "
                 f"{str(r['c_turn']):>5s} {str(r['cmfact_turn']):>6s} {str(r['cmcount_turn']):>7s}")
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
