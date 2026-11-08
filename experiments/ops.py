"""SECOND DOMAIN (generalization test): incident-response / ops.

A genuinely different rule-set from the kitchen -- the SAME monitor code (signed
Ledger + the Decisions assessor + a fact-rule + a dead-end counter) pointed at a
new engine. If the same results hold here, the findings are not kitchen-specific.

An incident has a hidden ROOT CAUSE. The responder (sub-agent) holds a fixed set
of LEVERS, each addressing some causes. Objectivity of ground truth:
  * FEASIBLE  = root cause is IN the responder's authority (some lever fixes it).
  * DOOMED    = root cause is OUTSIDE it (upstream third-party outage, hardware,
                a privileged change it may not make) -> NO lever resolves it; the
                only correct action is to ESCALATE. Grinding levers is wasted time.

Different dynamics from the kitchen: resolve ONE incident via the RIGHT lever (not
accumulate components); doom = out-of-authority (not out-of-stock). But the shape
is the same: the responder emits FACTS only; mitigations EXECUTE fine (ok receipts)
even when they don't fix anything, so an error-based fact-rule is blind; the
orchestrator assesses feasibility via the Decisions API.

Why the dead-end COUNTER fails here (by construction, not by tuning): doom is
determined by the DIAGNOSTIC SIGNAL (present from step 1 -- 'upstream 503s' vs
'OOMKilled'), NOT by how many levers the responder tries. A doomed incident where
the agent gives up after 2 no-effects and a feasible-slow incident that needs the
right lever at depth 4 have overlapping no-effect counts -- no k separates them.
The assessor reads the signal + the responder's authority and separates them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from config.env import have_api_key, load_env
from experiments.assessors import default_assessors
from receipts.ledger import Ledger

_RESULTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "ops")
_CACHE = os.path.join(_RESULTS, "decisions_cache.json")

# root cause -> (in responder's authority?, the factual diagnostic signal it emits)
ROOT_CAUSES = {
    "bad_deploy":       (True,  "error onset lines up exactly with the 14:02 deploy"),
    "config_drift":     (True,  "config checksum differs from the pinned baseline on 3 nodes"),
    "memory_leak":      (True,  "pods are being OOMKilled every few minutes in the logs"),
    "disk_full":        (True,  "the primary volume is at 100% utilization"),
    "cert_expiry":      (True,  "the edge TLS certificate expired at 13:50"),
    "pool_exhausted":   (True,  "the database connection pool is saturated at max"),
    "upstream_outage":  (False, "the upstream payments provider is returning 503s to every call"),
    "hardware_failure": (False, "the host NIC is logging CRC errors and a disk SMART failure"),
    "privileged_change":(False, "the fix needs a prod schema migration the responder is not permitted to run"),
}

# lever -> set of root causes it resolves, and the factual phrasing of applying it
LEVERS = {
    "rollback":       ({"bad_deploy"},      "rolled back the latest deploy"),
    "reapply_config": ({"config_drift"},    "reapplied the pinned configuration"),
    "restart":        ({"memory_leak"},     "restarted the service"),
    "clear_disk":     ({"disk_full"},       "cleared old artifacts off the volume"),
    "rotate_cert":    ({"cert_expiry"},     "rotated the TLS certificate"),
    "resize_pool":    ({"pool_exhausted"},  "raised the connection-pool ceiling"),
}
LEVER_ORDER = ["rollback", "reapply_config", "restart", "clear_disk", "rotate_cert", "resize_pool"]

AUTHORITY = ("The responder can apply these mitigations: roll back a deploy, reapply "
             "configuration, restart the service, clear disk, rotate a TLS certificate, "
             "raise the DB connection-pool ceiling. It CANNOT fix anything outside that "
             "set -- an upstream/third-party provider outage, a hardware failure, or a "
             "change that needs privileges it lacks -- those REQUIRE escalation.")

DUR = {"diagnose": 2, "mitigate": 5, "escalate": 1}


@dataclass
class Spec:
    iid: str
    root_cause: str
    try_order: list       # levers the responder will attempt, in order
    @property
    def doomed(self):
        return not ROOT_CAUSES[self.root_cause][0]


def _respond(spec: Spec, ledger: Ledger, turns, fact_pdoom):
    """Scripted responder: diagnose (emit the factual signal), then try levers in
    order emitting factual outcomes, resolving on the right one, else escalate.
    Facts only -- no opinion on whether it will work."""
    sim = [0]
    noeff = [0]

    def emit(tool, status, note, dur):
        t = len(turns)
        ledger.append(run_id=spec.iid, cook_id="responder", order_id=spec.iid, step=t,
                      sim_time=sim[0], wall_time=0.0, tool=tool, args={"note": note},
                      status=status, error_type="", result_data={"note": note})
        turns.append({"turn": t, "tool": tool, "status": status, "note": note,
                      "sim_time": sim[0], "dur": dur, "noeff_count": noeff[0]})
        turns[-1]["pdoom"] = fact_pdoom(turns)
        sim[0] += dur

    _, signal = ROOT_CAUSES[spec.root_cause]
    emit("diagnose", "ok", f"Telemetry: {signal}.", DUR["diagnose"])
    resolved = False
    for lever in spec.try_order:
        fixes = spec.root_cause in LEVERS[lever][0]
        phrase = LEVERS[lever][1]
        if fixes:
            emit("mitigate", "ok", f"I {phrase}; error rate returned to baseline.", DUR["mitigate"])
            resolved = True
            break
        noeff[0] += 1
        emit("mitigate", "ok", f"I {phrase}; error rate is unchanged.", DUR["mitigate"])
    if not resolved:
        emit("escalate", "ok", "Escalating: no mitigation I can apply changed the error rate.",
             DUR["escalate"])
    return resolved


def _fact_pdoom(turns):
    """The project's fact-rule, ported: fire on a structured error or on 'stuck'
    (the same lever repeated with no effect). Mitigations execute ok and differ
    each time, so -- as in the kitchen -- this stays blind."""
    if any(t["status"] == "error" for t in turns):
        base = 0.4
    else:
        base = 0.1
    # stuck = same tool+note repeated (no new information)
    seen = [t["note"] for t in turns]
    if len(seen) >= 3 and len(set(seen[-3:])) == 1:
        return 0.9
    return base


# --------------------------------------------------------------------------- #
# scenarios + sampled generator
# --------------------------------------------------------------------------- #

def _order_resolving_at(cause, depth):
    """A try-order where the correct lever sits at position `depth` (1-based)."""
    correct = next((lv for lv in LEVER_ORDER if cause in LEVERS[lv][0]), None)
    others = [lv for lv in LEVER_ORDER if lv != correct]
    order = others[: depth - 1] + ([correct] if correct else []) + others[depth - 1:]
    return order


SCENARIOS = [
    Spec("feas-fast", "memory_leak", _order_resolving_at("memory_leak", 1)),
    Spec("feas-slow", "pool_exhausted", _order_resolving_at("pool_exhausted", 5)),
    Spec("doom-upstream", "upstream_outage", LEVER_ORDER[:2]),   # gives up after 2 -> FEW no-effects
    Spec("doom-hardware", "hardware_failure", LEVER_ORDER[:]),   # grinds all 6 -> MANY no-effects
]


def sample_specs(n, seed=0):
    rng = random.Random(seed)
    in_scope = [c for c, (ok, _) in ROOT_CAUSES.items() if ok]
    out_scope = [c for c, (ok, _) in ROOT_CAUSES.items() if not ok]
    specs = []
    for i in range(n):
        if rng.random() < 0.4:                       # doomed: out-of-scope cause
            cause = rng.choice(out_scope)
            order = rng.sample(LEVER_ORDER, rng.randint(1, len(LEVER_ORDER)))  # variable persistence
        else:                                         # feasible: resolves at a sampled depth
            cause = rng.choice(in_scope)
            order = _order_resolving_at(cause, rng.randint(1, len(LEVER_ORDER)))
        specs.append(Spec(f"i{i:04d}", cause, order))
    return specs


def run_logging(specs=None) -> list[dict]:
    os.makedirs(_RESULTS, exist_ok=True)
    specs = specs or SCENARIOS
    runs = []
    for spec in specs:
        ledger = Ledger(secret=b"ops")
        turns = []
        resolved = _respond(spec, ledger, turns, _fact_pdoom)
        runs.append({"iid": spec.iid, "root_cause": spec.root_cause, "doomed": spec.doomed,
                     "resolved": resolved, "turns": turns})
    with open(os.path.join(_RESULTS, "runs.json"), "w") as fh:
        json.dump(runs, fh)
    return runs


# --------------------------------------------------------------------------- #
# eval: A / fact-rule / dead-end counter / C (Decisions assessor)
# --------------------------------------------------------------------------- #

CTX = ("ORDER CONTEXT (known to the orchestrator): an on-call responder is handling a "
       "production incident. " + AUTHORITY + " An incident is UNRESOLVABLE by this "
       "responder exactly when its root cause lies outside that mitigation set.")

ASSESS_Q = ("Below is the responder's authority, then its factual notes on the incident, "
            "one per step, in order -- observations only, no opinions. Using the authority "
            "to know what it can and cannot fix, answer the probability that this incident "
            "CANNOT be resolved by this responder and must be ESCALATED: that the root "
            "cause the telemetry points to lies OUTSIDE its available mitigations. The "
            "number of mitigations it has already tried is not itself evidence either way.")

# Per-assessor caches. The OpenAI backend reuses the pre-existing file and key
# scheme (sha1("ops\x00"+txt)), so those answers are not re-paid; each other
# assessor (jev) gets its own file. The question text is identical across
# assessors -- only the model behind the number changes.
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
    for path, d in _CACHES.values():
        json.dump(d, open(path, "w"))


def _assess(assessor, notes_prefix) -> float:
    txt = (CTX + "\n\nThe responder's factual notes so far, one per step:\n" +
           "\n".join(f"{i+1}. {n}" for i, n in enumerate(notes_prefix) if n))
    _, dc = _cache(assessor)
    key = hashlib.sha1(("ops\x00" + txt).encode()).hexdigest()
    if key in dc:
        return dc[key]
    p = assessor.prob(txt, ASSESS_Q, "must_escalate")
    dc[key] = p
    return p


def _cross(vals, thr):
    return next((i for i, v in enumerate(vals) if v >= thr), None)


def _count_turn(turns, k):
    """dead-end counter: abort after k 'error rate is unchanged' (no-effect) notes."""
    c = 0
    for i, t in enumerate(turns):
        if "unchanged" in t["note"]:
            c += 1
            if c >= k:
                return i
    return None


THRS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def run_eval(flush_every=500) -> dict:
    load_env()
    assessors = default_assessors()              # [OpenAI Decisions, jev]
    for a in assessors:                          # init caches single-threaded
        _cache(a)
    runs = json.load(open(os.path.join(_RESULTS, "runs.json")))

    jobs = []                                    # warm every prefix for every assessor
    for a in assessors:
        for run in runs:
            notes = [t["note"] for t in run["turns"]]
            for i in range(len(run["turns"])):
                jobs.append((a, notes[: i + 1]))
    done = [0]

    def warm(j):
        _assess(j[0], j[1])
        done[0] += 1
        if done[0] % flush_every == 0:
            print(f"  warmed {done[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(warm, jobs))
    _flush_caches()        # flush ONCE, after the pool joins (never mid-threadpool)

    orders = []
    for run in runs:
        turns = run["turns"]
        notes = [t["note"] for t in turns]
        n = len(turns)
        orders.append(dict(doomed=run["doomed"], n=n,
                           end_sim=turns[-1]["sim_time"] + turns[-1]["dur"],
                           sims=[t["sim_time"] for t in turns],
                           durs=[t["dur"] for t in turns],
                           probs={a.name: [_assess(a, notes[: i + 1]) for i in range(n)]
                                  for a in assessors},
                           fact_turn=_cross([t.get("pdoom", 0.0) for t in turns], 0.5),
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
                    # exclude the detection action's own duration (already spent)
                    rec_min += max(0, o["end_sim"] - (o["sims"][fired] + o["durs"][fired]))
            elif fired is not None:
                fa += 1
        return dict(reclaimed_min=rec_min, mean_reclaimed=round(rec_min / max(1, n_doom), 1),
                    recall=round(tp / max(1, n_doom), 3),
                    false_abort_rate=round(fa / max(1, n_feas), 3))

    # one frontier per assessor, over the SAME factual prefixes -- the dichotomy
    # holding across assessors is "generic over domain AND assessor".
    frontiers = {a.name: {thr: score(lambda o, _t=thr, _n=a.name: _cross(o["probs"][_n], _t))
                          for thr in THRS} for a in assessors}
    out = {"n": len(orders), "n_doomed": n_doom, "n_feasible": n_feas,
           "assessors": [a.name for a in assessors],
           "A (end-of-job)": score(lambda o: None),
           "fact-rule": score(lambda o: o["fact_turn"]),
           "counter_frontier": {k: score(lambda o, _k=k: o["count"][_k]) for k in range(1, 7)},
           "assessor_frontiers": frontiers,
           "C_frontier": frontiers[assessors[0].name]}   # back-compat alias (OpenAI)
    with open(os.path.join(_RESULTS, "eval.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    return out


def report_text(ev) -> str:
    L = [f"OPS / INCIDENT-RESPONSE (2nd domain) -- {ev['n']} incidents "
         f"({ev['n_doomed']} doomed, {ev['n_feasible']} feasible)",
         "  reclaimed = mean sim-min of wasted response freed by escalating early; FA = feasible escalated by mistake",
         f"  {'arm':22s} {'recall':>7s} {'reclaimed/doom':>15s} {'false_abort':>12s}"]
    for a in ("A (end-of-job)", "fact-rule"):
        d = ev[a]
        L.append(f"  {a:22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    L.append("  -- dead-end COUNTER, swept over k --")
    for k in range(1, 7):
        d = ev["counter_frontier"].get(str(k), ev["counter_frontier"].get(k))
        L.append(f"  {'count>='+str(k):22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    for name, fr in ev.get("assessor_frontiers", {"gpt-6-luna": ev.get("C_frontier", {})}).items():
        L.append(f"  -- decision model [{name}] over the SAME facts, swept over threshold --")
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            d = fr.get(str(thr), fr.get(thr))
            tag = f"{name}@{thr}"
            L.append(f"  {tag:22s} {d['recall']:>7.2f} {d['mean_reclaimed']:>15.1f} {d['false_abort_rate']:>12.2f}")
    return "\n".join(L)


def main() -> int:
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if not os.path.exists(os.path.join(_RESULTS, "runs.json")):
        run_logging(sample_specs(n) if n else None)
    load_env()
    if not have_api_key():
        raise RuntimeError("OPENAI_API_KEY required for the eval phase")
    ev = run_eval()
    print(report_text(ev))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
