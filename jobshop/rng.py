"""Deterministic, independent random substreams derived from one run seed.

Every source of randomness in a run (arrivals, initial stock, restock times,
recipe assignment, injection schedule) draws from its own named substream, so
adding or reordering one source never shifts the numbers another source sees.
A substream seed is a stable hash of ``(run_seed, name)`` -- stable across
processes and Python invocations (unlike the salted builtin ``hash``).
"""

from __future__ import annotations

import hashlib
import random


def substream_seed(run_seed: int, name: str) -> int:
    """A reproducible 64-bit seed for the named substream of ``run_seed``."""
    digest = hashlib.sha256(f"{run_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def substream(run_seed: int, name: str) -> random.Random:
    """An independent ``random.Random`` for the named substream of ``run_seed``."""
    return random.Random(substream_seed(run_seed, name))
