"""Async OpenAI (OpenAI-compatible) client for the cook.

Streaming chat completions with strict-JSON tool calls, temperature 0 and a
`seed` (best effort), one tool call per turn. The `openai` package and the API
key are imported/read lazily, so this module loads and the harness runs offline
on the replay cache with neither present. One semaphore per provider tier bounds
RPM/TPM; failures retry with exponential backoff. `system_fingerprint` is
captured so a deployment change is visible in later analysis.

The pure stream parser (:func:`parse_stream`) is separated from the network call
so response handling is testable without a key.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ModelResponse:
    tool: str
    arguments: dict
    system_fingerprint: str = ""
    finish_reason: str = ""
    raw_arguments: str = ""
    tool_call_id: str = ""


def _get(obj: Any, name: str, default=None):
    """Attribute-or-key access, so parsing works on both the SDK's pydantic
    objects and plain dicts (used in tests)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_stream(chunks: list) -> ModelResponse:
    """Accumulate streamed chat-completion chunks into one tool call.

    Tool-call fragments arrive as deltas carrying an index, a name (once) and
    argument-string pieces; we concatenate the arguments for index 0 (we force a
    single tool call) and parse the JSON at the end.
    """
    name = ""
    args_buf: list[str] = []
    fingerprint = ""
    finish = ""
    call_id = ""
    for ch in chunks:
        fp = _get(ch, "system_fingerprint")
        if fp:
            fingerprint = fp
        choices = _get(ch, "choices", []) or []
        if not choices:
            continue
        choice = choices[0]
        fr = _get(choice, "finish_reason")
        if fr:
            finish = fr
        delta = _get(choice, "delta", {}) or {}
        tool_calls = _get(delta, "tool_calls", []) or []
        for tc in tool_calls:
            if _get(tc, "index", 0) != 0:
                continue
            cid = _get(tc, "id")
            if cid:
                call_id = cid
            fn = _get(tc, "function", {}) or {}
            nm = _get(fn, "name")
            if nm:
                name = nm
            frag = _get(fn, "arguments")
            if frag:
                args_buf.append(frag)
    raw = "".join(args_buf)
    try:
        arguments = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return ModelResponse(tool="__parse_error__", arguments={},
                             system_fingerprint=fingerprint, finish_reason=finish,
                             raw_arguments=raw, tool_call_id=call_id)
    return ModelResponse(tool=name or "__parse_error__", arguments=arguments,
                         system_fingerprint=fingerprint, finish_reason=finish,
                         raw_arguments=raw, tool_call_id=call_id)


class AsyncLLMClient:
    def __init__(self, model: str, *, base_url: Optional[str] = None,
                 api_key_env: str = "OPENAI_API_KEY", max_concurrency: int = 4,
                 max_retries: int = 5, base_backoff: float = 0.5):
        self.model = model
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._sem = asyncio.Semaphore(max_concurrency)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._aclient = self._make_client(base_url, api_key_env)

    def _make_client(self, base_url, api_key_env):
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - env without openai
            raise RuntimeError(
                "openai package not installed; run offline on the replay cache "
                "or `uv add openai`") from exc
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"{api_key_env} not set; offline runs must use the replay cache")
        return AsyncOpenAI(api_key=key, base_url=base_url)

    async def complete(self, messages: list[dict], tools: list[dict], *,
                       temperature: Optional[float] = None,
                       seed: Optional[int] = None) -> ModelResponse:
        from openai import APIError, RateLimitError  # pragma: no cover
        # Build params conditionally: the gpt-5 reasoning family rejects
        # `temperature`, so it is omitted unless explicitly set (determinism then
        # rests on `seed` best-effort + the replay cache, per the spec).
        params: dict = dict(model=self.model, messages=messages, tools=tools,
                            tool_choice="required", stream=True)
        if temperature is not None:
            params["temperature"] = temperature
        if seed is not None:
            params["seed"] = seed
        async with self._sem:
            for attempt in range(self.max_retries):
                try:
                    stream = await self._aclient.chat.completions.create(**params)
                    try:
                        chunks = [ch async for ch in stream]
                    finally:
                        close = getattr(stream, "close", None)
                        if close is not None:
                            await close()
                    return parse_stream(chunks)
                except (RateLimitError, APIError):  # pragma: no cover - network
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(self.base_backoff * (2 ** attempt)
                                        + random.random() * 0.1)

    def complete_sync(self, messages: list[dict], tools: list[dict], **kw) -> ModelResponse:
        """Bridge for the synchronous runner: drive one async completion on a
        dedicated loop. Cheap because the common path is a cache hit that never
        reaches here."""
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(self.complete(messages, tools, **kw))
