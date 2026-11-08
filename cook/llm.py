"""The LLM cook: the same step-at-a-time generator the runner drives, with a
model (or a cache, or a scripted stand-in) choosing each tool call.

``LLMCook.program`` is a generator identical in shape to the scripted cook's, so
the runner is unchanged. Each turn it rebuilds a transcript-free prompt from the
monotone gist and hands it to a :class:`Decider`. The decider is the seam:

* ``OpenAIDecider`` -- cache-first, then the async client; records new decisions.
* ``ScriptedDecider`` -- drives a scripted cook through the same seam, offline;
  used to warm a replay cache deterministically and to test the integration
  without a key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

from gist.projection import project
from jobshop.state import JobStatus, Result, State
from kitchen.tools import TOOLS
from orchestrator.contracts import make_contract
from receipts.ledger import Ledger

from .cache import CachedDecision, DecisionCache
from .client import AsyncLLMClient
from .prompt import build_messages, build_system, prompt_hash
from .scripted import ScriptedCook

ToolCall = tuple[str, dict]


@dataclass
class Turn:
    state: State
    cook_id: str
    order_id: str
    contract: object
    gist: object
    last_result: Optional[Result]
    messages: list[dict]
    tools: list[dict]
    budget_left: int


class Decider(Protocol):
    def act(self, turn: Turn) -> ToolCall: ...


class NoDecisionAvailable(RuntimeError):
    """Replay-only decider with a cache miss and no live client."""


# --------------------------------------------------------------------------- #
# the cook
# --------------------------------------------------------------------------- #

@dataclass
class LLMCook:
    decider: Decider
    tolerance: int = 10
    budget: Optional[int] = None          # max turns per order; default from recipe
    tools: list[dict] = field(default_factory=lambda: list(TOOLS))
    ledger: Optional[Ledger] = None       # bound by the runner

    def __post_init__(self) -> None:
        self._system = build_system([t["function"]["name"] for t in self.tools])

    def bind_ledger(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def program(self, state: State, agent_id: str, order_id: str):
        assert self.ledger is not None, "LLMCook needs a ledger (runner binds it)"
        job = state.jobs[order_id]
        contract = make_contract(job, agent_id, lateness_tolerance=self.tolerance)
        budget = self.budget or (2 * len(job.recipe.steps) + 10)
        last: Optional[Result] = None
        for step in range(budget):
            if state.jobs[order_id].status in (
                    JobStatus.SERVED, JobStatus.CANCELLED, JobStatus.ABORTED):
                return
            gist = project(self.ledger, agent_id, order_id, state.jobs[order_id].recipe,
                           deadline=contract.deadline, accepted_at=contract.accepted_at,
                           now_sim_time=state.clock)
            messages = build_messages(self._system, contract, gist, last, budget - step)
            turn = Turn(state=state, cook_id=agent_id, order_id=order_id,
                        contract=contract, gist=gist, last_result=last,
                        messages=messages, tools=self.tools, budget_left=budget - step)
            tool, args = self.decider.act(turn)
            last = yield (tool, args)
            if tool == "declare":
                return
        yield ("declare", {"status": "blocked", "note": "budget exhausted"})


# --------------------------------------------------------------------------- #
# deciders
# --------------------------------------------------------------------------- #

@dataclass
class OpenAIDecider:
    model: str
    cache: DecisionCache
    client: Optional[AsyncLLMClient] = None
    seed: int = 0
    temperature: Optional[float] = None    # omitted for gpt-5 (rejects it)
    record: bool = True
    replay: bool = True
    calls_log: list[tuple[str, str]] = field(default_factory=list)  # (hash, fingerprint)

    def act(self, turn: Turn) -> ToolCall:
        key = prompt_hash(turn.messages, turn.tools, self.model, self.seed)
        if self.replay:
            hit = self.cache.get(key)
            if hit is not None:
                self.calls_log.append((key, hit.system_fingerprint))
                return (hit.tool, dict(hit.arguments))
        if self.client is None:
            raise NoDecisionAvailable(f"cache miss and no client for {key[:12]}")
        resp = self.client.complete_sync(turn.messages, turn.tools,
                                         temperature=self.temperature, seed=self.seed)
        if self.record:
            self.cache.put(key, CachedDecision(
                tool=resp.tool, arguments=resp.arguments,
                model=self.model, system_fingerprint=resp.system_fingerprint))
        self.calls_log.append((key, resp.system_fingerprint))
        return (resp.tool, dict(resp.arguments))


@dataclass
class ScriptedDecider:
    """Deterministic, offline. Drives one scripted-cook generator per order
    through the decider seam, so ``LLMCook(ScriptedDecider(...))`` behaves like
    the scripted cook and can warm a replay cache without any model."""
    scripted: ScriptedCook = field(default_factory=ScriptedCook)
    _gens: dict = field(default_factory=dict)

    def act(self, turn: Turn) -> ToolCall:
        key = (turn.cook_id, turn.order_id)
        # last_result is None only on the first turn of a (possibly re-queued)
        # attempt -- start a fresh scripted generator so a replan/reroute resumes
        # correctly instead of reusing a stale one.
        gen = self._gens.get(key)
        if turn.last_result is None or gen is None:
            gen = self.scripted.program(turn.state, turn.cook_id, turn.order_id)
            self._gens[key] = gen
            try:
                return next(gen)
            except StopIteration:
                return ("declare", {"status": "done"})
        try:
            return gen.send(turn.last_result)
        except StopIteration:
            return ("declare", {"status": "done"})
