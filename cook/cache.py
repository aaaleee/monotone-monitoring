"""Record/replay decision cache, keyed on the prompt hash.

The real reproducibility mechanism (seed and system_fingerprint are only best
effort): a run records each (prompt_hash -> decision) pair; a later run replays
them with no network and no key, deterministically and for free. The cached
value also carries the model string and system_fingerprint so a fingerprint
change is visible in later analysis.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class CachedDecision:
    tool: str
    arguments: dict
    model: str = ""
    system_fingerprint: str = ""


class DecisionCache:
    def __init__(self, path: Optional[str] = None, autoflush: bool = True):
        self.path = path
        self.autoflush = autoflush        # False -> caller flushes once (concurrency)
        self._store: dict[str, CachedDecision] = {}
        if path and os.path.exists(path):
            self._load()

    def _load(self) -> None:
        with open(self.path) as fh:
            raw = json.load(fh)
        self._store = {k: CachedDecision(**v) for k, v in raw.items()}

    def flush(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as fh:
            json.dump({k: asdict(v) for k, v in self._store.items()}, fh, indent=2)

    def get(self, key: str) -> Optional[CachedDecision]:
        return self._store.get(key)

    def put(self, key: str, decision: CachedDecision) -> None:
        self._store[key] = decision
        if self.autoflush:
            self.flush()

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: str) -> bool:
        return key in self._store
