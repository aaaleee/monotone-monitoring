"""Cook client scaffolding, all offline: prompt building, the decision cache,
stream parsing, decider record/replay, and the LLMCook generator driving the
real runner through the scripted decider."""

import pytest

from cook.cache import CachedDecision, DecisionCache
from cook.client import ModelResponse, parse_stream
from cook.llm import (LLMCook, NoDecisionAvailable, OpenAIDecider, ScriptedDecider,
                      Turn)
from cook.prompt import build_messages, build_system, gist_summary, prompt_hash
from gist.projection import GistView
from jobshop.state import JobStatus, Result
from kitchen.build import build_kitchen
from kitchen.tools import TOOLS
from orchestrator.arms import make_arm
from orchestrator.contracts import make_contract
from orchestrator.runner import Runner


# --------------------------------------------------------------------------- #
# prompt
# --------------------------------------------------------------------------- #

def _contract_and_gist(seed=1):
    k = build_kitchen(run_seed=seed, n_cooks=1, n_orders=1, horizon=500)
    from jobshop.events import advance
    advance(k.state)
    job = next(iter(k.state.jobs.values()))
    job.accepted_at = k.state.clock
    contract = make_contract(job, "cook-0", lateness_tolerance=10)
    gist = GistView(cook_id="cook-0", order_id=job.job_id)
    return contract, gist


def test_messages_are_transcript_free():
    contract, gist = _contract_and_gist()
    msgs = build_messages(build_system(["fetch", "serve"]), contract, gist, None, 20)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user"]                 # no assistant/tool history
    assert "contract" in msgs[1]["content"]
    assert "progress" in msgs[1]["content"]


def test_prompt_hash_is_stable_and_state_sensitive():
    contract, gist = _contract_and_gist()
    sys = build_system(["fetch"])
    a = prompt_hash(build_messages(sys, contract, gist, None, 20), TOOLS, "m", 0)
    b = prompt_hash(build_messages(sys, contract, gist, None, 20), TOOLS, "m", 0)
    assert a == b                                        # deterministic
    gist2 = GistView(cook_id="cook-0", order_id=contract.order_id,
                     steps_completed={0, 1})
    c = prompt_hash(build_messages(sys, contract, gist2, None, 20), TOOLS, "m", 0)
    assert a != c                                        # progress changes the key


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #

def test_cache_round_trip_and_persistence(tmp_path):
    path = str(tmp_path / "cache.json")
    cache = DecisionCache(path)
    cache.put("k1", CachedDecision("fetch", {"item": "eggs", "qty": 2},
                                   model="m", system_fingerprint="fp_1"))
    reloaded = DecisionCache(path)
    hit = reloaded.get("k1")
    assert hit is not None and hit.tool == "fetch"
    assert hit.arguments == {"item": "eggs", "qty": 2}
    assert hit.system_fingerprint == "fp_1"


# --------------------------------------------------------------------------- #
# stream parsing
# --------------------------------------------------------------------------- #

def test_parse_stream_accumulates_tool_call():
    chunks = [
        {"system_fingerprint": "fp_x",
         "choices": [{"delta": {"tool_calls": [
             {"index": 0, "function": {"name": "fetch", "arguments": "{\"item\":\"e"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
             {"index": 0, "function": {"arguments": "ggs\",\"qty\":2}"}}]},
                     "finish_reason": "tool_calls"}]},
    ]
    resp = parse_stream(chunks)
    assert resp.tool == "fetch"
    assert resp.arguments == {"item": "eggs", "qty": 2}
    assert resp.system_fingerprint == "fp_x"
    assert resp.finish_reason == "tool_calls"


def test_parse_stream_malformed_json_is_typed():
    chunks = [{"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"name": "fetch", "arguments": "{not json"}}]}}]}]
    resp = parse_stream(chunks)
    assert resp.tool == "__parse_error__"


# --------------------------------------------------------------------------- #
# decider record / replay
# --------------------------------------------------------------------------- #

class _FakeClient:
    def __init__(self, resp):
        self.resp = resp
        self.calls = 0

    def complete_sync(self, messages, tools, **kw):
        self.calls += 1
        return self.resp


def _turn():
    return Turn(state=None, cook_id="cook-0", order_id="order-0", contract=None,
                gist=None, last_result=None,
                messages=[{"role": "user", "content": "x"}], tools=TOOLS,
                budget_left=10)


def test_decider_records_then_replays_without_client():
    cache = DecisionCache()
    resp = ModelResponse(tool="check_stock", arguments={"item": "eggs"},
                         system_fingerprint="fp_1")
    client = _FakeClient(resp)
    dec = OpenAIDecider("m", cache, client=client, seed=0)
    first = dec.act(_turn())
    assert first == ("check_stock", {"item": "eggs"})
    assert client.calls == 1 and len(cache) == 1
    # identical turn -> cache hit, client not called again
    second = dec.act(_turn())
    assert second == first
    assert client.calls == 1


def test_replay_only_cache_miss_raises():
    dec = OpenAIDecider("m", DecisionCache(), client=None, replay=True)
    with pytest.raises(NoDecisionAvailable):
        dec.act(_turn())


# --------------------------------------------------------------------------- #
# LLMCook drives the runner (offline, via the scripted decider)
# --------------------------------------------------------------------------- #

def test_llmcook_serves_orders_through_the_runner():
    k = build_kitchen(run_seed=11, n_cooks=2, n_orders=8, horizon=4000, lam=0.3)
    cook = LLMCook(decider=ScriptedDecider(), tolerance=10)
    r = Runner(k.state, make_arm("C-minus"), run_id="llm", cook=cook).run()
    assert r.chain_ok
    assert len(r.served()) > 0
    # the LLM cook path produces the same kind of result object the arms consume
    assert all(row.status in ("served", "failed", "cancelled", "unserved")
               for row in r.rows)


def test_llmcook_requires_bound_ledger():
    cook = LLMCook(decider=ScriptedDecider())
    k = build_kitchen(run_seed=1, n_cooks=1, n_orders=1, horizon=500)
    from jobshop.events import advance
    advance(k.state)
    job = next(iter(k.state.jobs.values()))
    job.accepted_at = 0
    k.state.agents["cook-0"].current_job = job.job_id
    gen = cook.program(k.state, "cook-0", job.job_id)
    with pytest.raises(AssertionError):
        next(gen)                                        # no ledger bound
