"""Environment and model configuration.

Loads a local ``.env`` (if present) so ``OPENAI_API_KEY`` reaches the client via
the environment, never via code or the repo. Model strings are pinned here: the
handoff spec names fictional models (``gpt-6-luna``); for live runs we use real
OpenAI model strings, discovered/overridden here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

_LOADED = False


def load_env() -> None:
    """Load ``.env`` from the project root once. Idempotent."""
    global _LOADED
    if _LOADED:
        return
    if load_dotenv is not None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        load_dotenv(os.path.join(root, ".env"))
    _LOADED = True


def have_api_key(env: str = "OPENAI_API_KEY") -> bool:
    load_env()
    return bool(os.environ.get(env))


@dataclass
class ModelLadder:
    """Cook models smallest-first (the model-selection gate walks this), plus the
    monitor model. Real OpenAI strings; override per run. Populated by discovery
    (`config.models.resolve_ladder`) or set explicitly."""
    cooks: tuple[str, ...] = ("gpt-5-nano", "gpt-5-mini")   # smallest-first
    monitor: str = "gpt-5-nano"
    seed: int = 7
    base_url: Optional[str] = None


@dataclass
class RateLimits:
    max_concurrency: int = 4
    max_retries: int = 5
    base_backoff: float = 0.5
