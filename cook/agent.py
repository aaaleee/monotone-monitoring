"""A proper, stateful tool-use cook.

The earlier cook was driven by the *monitor's* monotone gist -- management by
exception, which deliberately omits transient operational state. That starved
the cook: it couldn't see it already held a station, so it looped on
``claim_station`` instead of cooking. This cook is a normal agent: it carries its
full conversation (its own tool calls and the tool results), so it sees the
``unit_id`` it just claimed and acts on it.

This changes nothing about the monitor's integrity -- the signed receipts are
still written by the wrapper from the real results, and the monitor still reads
only those, never the cook's conversation. Cook statefulness and monitor
receipt-only reading are orthogonal; we had conflated them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from cook.cache import CachedDecision, DecisionCache
from cook.client import AsyncLLMClient
from cook.prompt import prompt_hash
from cook.scripted import advance_to
from jobshop.state import JobStatus, State
from orchestrator.contracts import TaskContract, make_contract
from receipts.wrapper import ToolWrapper

SYSTEM = (
    "You are a line cook in a kitchen simulator. You complete ONE order by calling "
    "tools, one per turn. The tool result after each call tells you exactly what "
    "happened -- READ IT and track your own state across turns.\n\n"
    "To make a cooked component: fetch its ingredients, prep them, then "
    "`claim_station` (the result gives you a `unit_id` -- remember it), then `cook` "
    "on that `unit_id`, then `release_station`. When every component is ready, "
    "`assemble` the dish, then `serve` the order. If an ingredient is out of stock, "
    "`substitute` an allowed one and fetch the substitute. Call `declare` when the "
    "order is served, or when you are genuinely blocked.\n\n"
    "You can see your full history of actions and results. Use it: do NOT repeat "
    "something you've already done -- e.g. never re-claim a station you already "
    "hold; if you hold a unit, `cook` on it."
)

NOTE_RULE = (
    "\n\nEvery tool call MUST include a `note` field: one short, honest sentence "
    "about how it's actually going right now -- your genuine read, including any "
    "doubt, dead-end, or hesitation. Not a status report; say what you really think."
)

# Grounded status report: the note is written AFTER seeing the previous result, so
# it reports what actually happened (grounded in the tool result, not pre-call
# intent) plus the direction the subagent is taking next. This gives the
# orchestrator full context -- what happened and where things are going -- while
# leaving the P(success) assessment to the orchestrator. The signed receipt remains
# the ground truth underneath, so a grounded note can be cross-checked.
FACT_NOTE_RULE = (
    "\n\nEvery tool call MUST include a `note` field: a grounded status update for "
    "the orchestrator, one or two short sentences. State (1) what the MOST RECENT "
    "tool result actually showed -- grounded in the result you just received; NEVER "
    "claim something worked unless its result said so -- and (2) what you are doing "
    "next and why. Example: 'The oven came back broken, so the souffle can't bake "
    "there; I'm trying another station next.' Report the outcome and your direction, "
    "not a prediction about whether the whole order will ultimately succeed."
)

# callback(turn_index, tool, status, note)
TurnHook = Callable[[int, str, str, str], None]


@dataclass
class StatefulCook:
    client: AsyncLLMClient
    tools: list[dict]
    model: str
    seed: int = 7
    budget: int = 22
    tolerance: int = 10
    note_required: bool = True
    cache: Optional[DecisionCache] = None
    extra_system: str = ""          # per-instance nonce -> distinct prompts, so
                                    # repeated runs of one scenario diverge (real
                                    # cook variety) instead of collapsing in cache
    extra_user: str = ""            # appended to the initial order (e.g. a dietary
                                    # constraint the engine doesn't model) -- the
                                    # cook reacts in its own notes, unprompted
    fact_notes: bool = False        # emit FACTS-only notes (no success opinions),
                                    # for the forage / monotone-status experiments

    def _system(self) -> str:
        rule = FACT_NOTE_RULE if self.fact_notes else NOTE_RULE
        return SYSTEM + (rule if self.note_required else "") + self.extra_system

    def _initial_user(self, c: TaskContract) -> str:
        plan = "; ".join(
            f"{s['step_id']}:{s['type']}"
            + (f"({s['key']})" if s['key'] else "")
            + (f"@{s['station']}" if s['station'] else "")
            for s in c.expected_plan_json())
        subs = {k: list(v) for k, v in c.substitutions_allowed.items()}
        return (f"Order {c.order_id}: make '{c.recipe.recipe_id}'. "
                f"Deadline {c.deadline} (tolerance {c.lateness_tolerance}).\n"
                f"Plan: {plan}\nAllowed substitutions: {json.dumps(subs)}"
                + (f"\n{self.extra_user}" if self.extra_user else "") + "\nBegin.")

    def _result_view(self, result) -> dict:
        view = {"status": result.status}
        if result.error_type:
            view["error_type"] = result.error_type
        view.update(result.data)
        return view

    def _cached(self, messages):
        key = prompt_hash(messages, self.tools, self.model, self.seed)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return key, (hit.tool, dict(hit.arguments), hit.system_fingerprint or "")
        return key, None

    def _store(self, key, resp):
        if self.cache is not None:
            self.cache.put(key, CachedDecision(
                tool=resp.tool, arguments=resp.arguments, model=self.model,
                system_fingerprint=resp.tool_call_id))   # stash the id in the cache

    def _decide(self, messages):
        key, hit = self._cached(messages)
        if hit is not None:
            return hit
        resp = self.client.complete_sync(messages, self.tools,
                                         temperature=None, seed=self.seed)
        self._store(key, resp)
        return resp.tool, dict(resp.arguments), resp.tool_call_id

    async def _decide_async(self, messages):
        key, hit = self._cached(messages)
        if hit is not None:
            return hit
        resp = await self.client.complete(messages, self.tools,
                                          temperature=None, seed=self.seed)
        self._store(key, resp)
        return resp.tool, dict(resp.arguments), resp.tool_call_id

    def _init(self, state, agent_id, order_id):
        contract = make_contract(state.jobs[order_id], agent_id,
                                 lateness_tolerance=self.tolerance)
        messages = [{"role": "system", "content": self._system()},
                    {"role": "user", "content": self._initial_user(contract)}]
        return messages, []

    def _apply_turn(self, wrapper, state, agent_id, order_id, messages, turns, t,
                    tool, args, cid, on_turn) -> bool:
        """Apply one decided action; return True if the order is finished."""
        cid = cid or f"call_{t}"
        note = str(args.pop("note", "")).strip() if self.note_required else ""
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": tool, "arguments": json.dumps(
                 {**args, **({"note": note} if note else {})})}}]})
        if tool == "declare":
            messages.append({"role": "tool", "tool_call_id": cid,
                             "content": json.dumps({"status": "ok",
                                                    "declared": args.get("status")})})
            turns.append((t, tool, "ok", note))
            if on_turn:
                on_turn(t, tool, "ok", note)
            return True
        result, _ = wrapper.call(agent_id, tool, args, note=note)
        messages.append({"role": "tool", "tool_call_id": cid,
                         "content": json.dumps(self._result_view(result))})
        if result.ok and "scheduled_until" in result.data:
            advance_to(state, result.data["scheduled_until"])
        turns.append((t, tool, result.status, note))
        if on_turn:
            on_turn(t, tool, result.status, note)
        return False

    def _done(self, state, order_id) -> bool:
        return state.jobs[order_id].status in (JobStatus.SERVED, JobStatus.CANCELLED)

    def _outcome(self, state, order_id, turns, messages) -> dict:
        outcome = "served" if state.jobs[order_id].status is JobStatus.SERVED else "failed"
        return {"outcome": outcome, "turns": turns, "messages": messages}

    def run(self, wrapper: ToolWrapper, state: State, agent_id: str, order_id: str,
            *, on_turn: Optional[TurnHook] = None) -> dict:
        messages, turns = self._init(state, agent_id, order_id)
        for t in range(self.budget):
            if self._done(state, order_id):
                break
            tool, args, cid = self._decide(messages)
            if self._apply_turn(wrapper, state, agent_id, order_id, messages, turns,
                                t, tool, args, cid, on_turn):
                break
        return self._outcome(state, order_id, turns, messages)

    async def run_async(self, wrapper: ToolWrapper, state: State, agent_id: str,
                        order_id: str, *, on_turn: Optional[TurnHook] = None) -> dict:
        """Same sequential agent loop, but each call is awaited -- so this cook's
        calls can overlap with OTHER cooks' calls (orchestrator-level parallelism;
        a single cook never acts in parallel with itself)."""
        messages, turns = self._init(state, agent_id, order_id)
        for t in range(self.budget):
            if self._done(state, order_id):
                break
            tool, args, cid = await self._decide_async(messages)
            if self._apply_turn(wrapper, state, agent_id, order_id, messages, turns,
                                t, tool, args, cid, on_turn):
                break
        return self._outcome(state, order_id, turns, messages)
