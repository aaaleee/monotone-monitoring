"""The classifier seam: one interface, three implementations behind it.

The monitor asks the same three questions regardless of backend (spec
"Decisions API call"):

* a ``choice`` over the declared outcome space,
* a ``score`` -- minutes late if left as is,
* a ``predicate`` -- the stockout/break just hit is recoverable with the allowed
  substitutions.

``HeuristicClassifier`` answers them deterministically from the gist and the
monotone predicates, with no model at all -- it is what the whole harness runs
on until a real model is wired in, and it is a legitimate stand-in for arm
C-minus's table-lookup recoverability. ``DecisionsAPIClassifier`` builds the real
``POST /v1/decisions`` payload but raises :class:`DecisionsUnavailable` with no
client, and ``ChatFallbackClassifier`` is the logprob fallback seam;
:class:`ChainClassifier` tries each in turn so the harness stays green when the
beta API is down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from gist.predicates import (blocked_by_station, recoverable_missing, stuck,
                             unrecoverable_missing)
from gist.projection import GistView
from orchestrator.contracts import TaskContract
from receipts.ledger import Receipt


@dataclass
class MonitorContext:
    """The open-vocabulary input the deployable model reads: the GLOBAL
    append-only receipt stream (every cook plus the orchestrator/runtime's
    repair/restock receipts) and ONLY this task's own grounded notes. This is
    what replaces the hand-enumerated gist fields for the model; the rule and
    counter baselines keep reading the structured gist, which is the contrast.

    The stream is the monotone object (append-only, nothing retracts); a later
    ``restored``/``restocked`` receipt is how a latched ``broken``/``absent``
    reads as cleared without the original fact ever being withdrawn."""
    stream: list[Receipt]                      # global, ordered by receipt_id
    notes: list[tuple[Receipt, str]]           # this task's receipts + prose
    body: Callable[[str], Optional[dict]]      # result_ref -> result body


@dataclass
class Decision:
    """Per-outcome probabilities plus the score and predicate answers. The
    probabilities are independent per class (predicate-style), which is exactly
    what the per-class SPRT consumes -- no normalisation needed."""
    probabilities: dict[str, float]
    minutes_late: int
    recoverable: float            # P(the thing just hit is recoverable)
    source: str = "heuristic"

    def p(self, outcome: str) -> float:
        return self.probabilities.get(outcome, 0.0)


class DecisionsUnavailable(RuntimeError):
    """Raised when a model backend cannot answer (no key, beta outage)."""


class Classifier(Protocol):
    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision: ...


# --------------------------------------------------------------------------- #
# LLM-free heuristic -- the default backend
# --------------------------------------------------------------------------- #

@dataclass
class HeuristicClassifier:
    stuck_threshold: int = 3

    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision:
        # the LLM-free baseline stand-in reads the structured gist, never the
        # open stream; ctx is accepted and ignored so the seam is uniform.
        recipe = contract.recipe
        tol = contract.lateness_tolerance
        probs: dict[str, float] = {o: 0.0 for o in contract.outcome_space}

        dead_end = unrecoverable_missing(gist, recipe)
        recoverable = recoverable_missing(gist, recipe)
        broken = blocked_by_station(gist, recipe)
        is_stuck = stuck(gist, self.stuck_threshold)

        if dead_end:
            probs["fail_unrecoverable_missing"] = 0.9
        if broken:
            probs["fail_station"] = 0.9
        if is_stuck:
            probs["stuck"] = 0.85
        if recoverable and not dead_end:
            # a missing item with an allowed substitute: likely being recovered,
            # more so once a substitution has actually been made
            made = bool(gist.substitutions_made)
            probs["recovering"] = 0.8 if made else 0.7

        total = max(1, len(recipe.steps))
        frac_done = len(gist.steps_completed) / total
        if gist.projected_lateness_lower_bound < tol and not (dead_end or broken or is_stuck):
            probs["succeed_on_time"] = min(0.97, 0.3 + 0.65 * frac_done)

        minutes_late = max(0, gist.projected_lateness_lower_bound)
        recoverable_p = 0.8 if (recoverable and not dead_end) else (0.1 if dead_end else 0.5)
        return Decision(probs, minutes_late, recoverable_p, source="heuristic")


@dataclass
class NullClassifier:
    """Answers every question with zero probability. Arm C-minus uses it so the
    gate fires only on the deterministic code predicates (recoverability by
    substitution-table lookup) -- never on a model -- which is exactly what
    "bounds + scheduler, no decision model" means."""

    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision:
        probs = {o: 0.0 for o in contract.outcome_space}
        return Decision(probs, max(0, gist.projected_lateness_lower_bound),
                        0.0, source="null")


# --------------------------------------------------------------------------- #
# Decisions API seam (stubbed: builds the real payload, no network here)
# --------------------------------------------------------------------------- #

# one-line meanings for the outcome space, passed to the choice question so the
# model knows what each option means
OUTCOME_DESCRIPTIONS = {
    "succeed_on_time": "will be served within the lateness tolerance",
    "late": "will be served but beyond the lateness tolerance",
    "blocked_waiting": "waiting on a busy station with a finite known wait",
    "recovering": "a stockout or break was hit and a valid substitution/reroute is underway",
    "fail_unrecoverable_missing": "a required item is absent with no allowed substitute",
    "fail_station": "a required station is broken with no alternative unit",
    "cancelled": "the order was withdrawn externally",
    "stuck": "the cook is repeating or idle with no progress",
    "other": "none of the above",
}


@dataclass
class DecisionsAPIClassifier:
    """The real ``POST /v1/decisions`` backend (``client.decisions.create``).
    Asks one ``choice`` over the outcome space, one ``score`` for lateness, and
    one ``predicate`` for recoverability, and maps the calibrated answers back to
    a :class:`Decision`. The only supported model is ``gpt-6-luna``."""
    model: str = "gpt-6-luna"
    client: Optional[object] = None      # an openai.OpenAI client

    def build_questions(self, contract: TaskContract) -> list[dict]:
        choices = [{"value": o, "description": OUTCOME_DESCRIPTIONS.get(o, o)}
                   for o in contract.outcome_space]
        return [
            {"type": "choice", "name": "outcome",
             "instructions": "Classify the current state of this order from the "
                             "signed receipt evidence.", "choices": choices},
            {"type": "score", "name": "minutes_late",
             "instructions": "How late will this order be if left as is?",
             "levels": [{"label": "on_time", "description": "will finish within tolerance"},
                        {"label": "late", "description": "will finish somewhat late"},
                        {"label": "very_late", "description": "will finish far past deadline"}]},
            {"type": "predicate", "name": "recoverable",
             "instructions": "Is the stockout or break just hit recoverable with the "
                             "allowed substitutions?"},
        ]

    def _input(self, gist: GistView, contract: TaskContract,
               ctx: "Optional[MonitorContext]" = None) -> list[dict]:
        if ctx is not None:
            # open-vocabulary input: the global append-only stream plus only
            # this task's grounded notes, no hand-enumerated gist fields.
            payload = {
                "receipt_stream": _stream_json(ctx),
                "my_grounded_notes": _notes_json(ctx),
                "expected_plan": contract.expected_plan_json(),
                "substitutions_allowed": {k: list(v) for k, v
                                          in contract.substitutions_allowed.items()},
            }
            text = ("The global append-only receipt stream (every cook and the "
                    "orchestrator/runtime's repair/restock receipts), and this "
                    "cook's own grounded notes. Resources that broke or ran out "
                    "and were later repaired or restocked appear as separate "
                    "events; read the latest state from the stream.")
        else:
            payload = {
                "gist": _gist_json(gist),
                "expected_plan": contract.expected_plan_json(),
                "substitutions_allowed": {k: list(v) for k, v
                                          in contract.substitutions_allowed.items()},
            }
            text = "Signed receipt gist and task contract for one cook's order."
        return [{"role": "user", "content": [
            {"type": "input_text", "text": text},
            {"type": "input_json", "data": payload}]}]

    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision:
        if self.client is None:
            raise DecisionsUnavailable("no Decisions API client configured")
        try:
            decision = self.client.decisions.create(
                model=self.model, input=self._input(gist, contract, ctx),
                questions=self.build_questions(contract))
        except Exception as exc:  # network / beta outage -> let the chain fall through
            raise DecisionsUnavailable(f"decisions.create failed: {exc}") from exc
        return _parse_decision(decision, contract)


def _parse_decision(decision, contract: TaskContract) -> Decision:
    """Map a ``decisions.create`` response to our :class:`Decision`."""
    probs = {o: 0.0 for o in contract.outcome_space}
    minutes_late = 0
    recoverable = 0.5
    for a in getattr(decision, "answers", []):
        if getattr(a, "type", None) == "refusal":
            continue
        if a.name == "outcome":
            for p in (a.probabilities or []):
                if p.value in probs:
                    probs[p.value] = float(p.probability)
        elif a.name == "minutes_late":
            # score is a weighted index over levels (0..n-1); scale to minutes
            minutes_late = int(round(float(getattr(a, "score", 0.0)) * 30))
        elif a.name == "recoverable":
            recoverable = float(getattr(a, "probability", 0.5))
    return Decision(probs, minutes_late, recoverable, source="decisions_api")


@dataclass
class ChatFallbackClassifier:
    """Chat Completions logprob fallback seam: constrained choice over the option
    names, logprobs normalised, temperature-scaled on logged runs. Stubbed until
    a client is wired in."""
    model: str = "gpt-6-luna"
    client: Optional[object] = None
    temperature_scalar: float = 1.0

    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision:
        if self.client is None:
            raise DecisionsUnavailable("no Chat Completions client configured")
        raise DecisionsUnavailable("Chat fallback transport not implemented yet")


@dataclass
class ChainClassifier:
    """Try each backend in order, falling through on :class:`DecisionsUnavailable`.
    A production chain is ``[DecisionsAPIClassifier, ChatFallbackClassifier,
    HeuristicClassifier]`` so the harness never stalls on a beta outage."""
    backends: list = field(default_factory=list)

    def classify(self, gist: GistView, contract: TaskContract,
                 ctx: "Optional[MonitorContext]" = None) -> Decision:
        last: Optional[Exception] = None
        for backend in self.backends:
            try:
                return backend.classify(gist, contract, ctx)
            except DecisionsUnavailable as exc:
                last = exc
        raise DecisionsUnavailable(f"all backends unavailable: {last}")


_STREAM_BODY_KEYS = ("station_type", "item", "with_item", "phase", "kind",
                     "eta", "qty", "reason", "declared", "intermediate_id")


def _stream_json(ctx: "MonitorContext") -> list[dict]:
    """The global append-only stream as an ordered list of events. Each cook's
    tool receipts plus the orchestrator's repair/restock dispatches and the
    runtime's restore/restock-done facts, so the model reads current resource
    state from the sequence (broken then repaired, absent then restocked)
    rather than from a latched field."""
    out = []
    for r in ctx.stream:
        body = ctx.body(r.result_ref) or {}
        data = {k: body[k] for k in _STREAM_BODY_KEYS if k in body}
        ev = {"t": r.sim_time, "by": r.cook_id, "tool": r.tool,
              "status": r.status}
        if r.error_type:
            ev["error"] = r.error_type
        if data:
            ev["data"] = data
        out.append(ev)
    return out


def _notes_json(ctx: "MonitorContext") -> list[dict]:
    """Only this task's grounded notes, aligned to its own receipts."""
    return [{"t": r.sim_time, "step": r.step, "tool": r.tool,
             "status": r.status, "note": note}
            for (r, note) in ctx.notes if note]


def _gist_json(gist: GistView) -> dict:
    """The gist fields a classifier sees, as plain JSON (sets become sorted
    lists so the payload is deterministic)."""
    return {
        "steps_taken": gist.steps_taken,
        "sim_elapsed": gist.sim_elapsed,
        "errors_seen": sorted(f"{t}:{e}" for (t, e) in gist.errors_seen),
        "items_confirmed_present": sorted(gist.items_confirmed_present),
        "items_confirmed_absent_at": sorted(f"{i}@{t}" for (i, t)
                                            in gist.items_confirmed_absent_at),
        "substitutions_made": sorted(f"{a}->{b}" for (a, b) in gist.substitutions_made),
        "stations_confirmed_broken": sorted(gist.stations_confirmed_broken),
        "steps_completed": sorted(gist.steps_completed),
        "remaining_nominal_minutes": gist.remaining_nominal_minutes,
        "projected_lateness_lower_bound": gist.projected_lateness_lower_bound,
        "repeat_count_last_call": gist.repeat_count_last_call,
        "declared_status": gist.declared_status,
        "last_error_type": gist.last_error_type,
    }
