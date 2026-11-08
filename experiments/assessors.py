"""Pluggable binary-predicate assessors: a text `state` -> P(doom) in [0, 1].

The open-regime results must not rest on one model's idiosyncratic reading of the
factual stream, so the monitor's assessor is an interface with two independent
backends behind the SAME monotone question:

  * ``OpenAIDecisions`` -- the OpenAI Decisions API (``gpt-6-luna``), asked a
    monotone ``predicate``.
  * ``Jev``             -- TypeSafe's ``jev`` via the ``Noul`` primitive. A
    different vendor and a different training regime; its docs do NOT advertise
    calibration (they hand back the raw P(yes) and suggest 0.7/0.3 thresholds),
    so it is a genuinely different assessor, not a second calibrated twin. If the
    dichotomy (rule-ties in the enumerable pole, assessor-needed in the fact-blind
    pole) holds for BOTH, the finding is "generic over domain AND assessor", which
    is the claim a single assessor could not support.

Each backend keeps a thread-local client, so the existing ThreadPoolExecutor eval
loops can call ``.prob(...)`` concurrently without sharing one SDK client across
threads (neither SDK documents cross-thread safety).
"""

from __future__ import annotations

import os
import threading

from config.env import load_env


class OpenAIDecisions:
    """OpenAI Decisions API, monotone predicate -> P(yes)."""

    name = "gpt-6-luna"

    def __init__(self, model: str = "gpt-6-luna"):
        load_env()
        self._model = model
        self._local = threading.local()

    def _client(self):
        c = getattr(self._local, "c", None)
        if c is None:
            from openai import OpenAI
            c = OpenAI()
            self._local.c = c
        return c

    def prob(self, text: str, instructions: str, qname: str = "q") -> float:
        d = self._client().decisions.create(
            model=self._model,
            input=[{"role": "user", "content": [{"type": "input_text", "text": text}]}],
            questions=[{"type": "predicate", "name": qname, "instructions": instructions}])
        a = d.answers[0]
        return 0.0 if getattr(a, "type", None) == "refusal" else float(a.probability)


class Jev:
    """TypeSafe jev via a Noul (yes/no) question -> P(yes). Reads JEV_API_KEY
    (falling back to the SDK's own TYPESAFE_API_KEY) and passes it explicitly, so
    no environment rename is required."""

    name = "jev"

    def __init__(self, model: str = "jev-latest"):
        load_env()
        self._model = model
        self._key = os.environ.get("JEV_API_KEY") or os.environ.get("TYPESAFE_API_KEY")
        self._local = threading.local()

    def _client(self):
        c = getattr(self._local, "c", None)
        if c is None:
            from typesafe_sdk import TypeSafeClient
            c = TypeSafeClient(api_key=self._key, model=self._model)
            self._local.c = c
        return c

    def prob(self, text: str, instructions: str, qname: str = "q") -> float:
        from typesafe_sdk import Noul
        r = self._client().system_one(
            state=text, questions={qname: Noul(instructions=instructions)})
        a = r.answers[qname]
        return 0.0 if getattr(a, "type", None) == "refusal" else float(a.noul)


def default_assessors():
    """The two assessors, OpenAI first (its cache/keys are the pre-existing ones)."""
    return [OpenAIDecisions(), Jev()]
