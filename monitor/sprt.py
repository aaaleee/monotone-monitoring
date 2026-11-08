"""Per-class sequential test (Wald's SPRT) with hysteresis.

For each outcome class we accumulate a log-likelihood ratio over receipts. The
SPRT bounds come from the class's target error rates:

    A = log((1 - beta) / alpha)        (accept H1: the class holds -> fire)
    B = log(beta / (1 - alpha))        (accept H0: the class does not hold)

Receipts are correlated, so A/B are starting points; the operative firing rule
is hysteresis-guarded -- the model's probability for the class must clear ``tau``
for ``n_consecutive`` receipts -- which also tames the optional-stopping
inflation a fixed "0.9 checked every receipt" would suffer. The accumulated LLR
and its bound crossing are tracked for calibration and logged, not thrown away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def sprt_bounds(alpha: float, beta: float) -> tuple[float, float]:
    # guard the degenerate deterministic classes (alpha/beta == 0)
    alpha = min(max(alpha, 1e-9), 1 - 1e-9)
    beta = min(max(beta, 1e-9), 1 - 1e-9)
    A = math.log((1 - beta) / alpha)
    B = math.log(beta / (1 - alpha))
    return A, B


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class SequentialTest:
    """One class's accumulator for one order."""
    alpha: float
    beta: float
    tau: float
    n_consecutive: int
    llr: float = 0.0
    consecutive: int = 0
    fired: bool = False
    _A: float = field(init=False)
    _B: float = field(init=False)

    def __post_init__(self) -> None:
        self._A, self._B = sprt_bounds(self.alpha, self.beta)

    @property
    def bound_crossed(self) -> bool:
        """Whether the accumulated LLR has crossed the SPRT accept bound. A
        diagnostic for calibration -- the fire decision is the hysteresis rule."""
        return self.llr >= self._A

    def update(self, p: float) -> bool:
        """Feed the class probability from one receipt. Returns True on the
        receipt that fires (latched: once fired, stays fired)."""
        if self.fired:
            return False
        self.llr += _logit(p)
        if p >= self.tau:
            self.consecutive += 1
        else:
            self.consecutive = 0
        if self.consecutive >= self.n_consecutive:
            self.fired = True
            return True
        return False

    def reset(self) -> None:
        """Clear the accumulator (e.g. after a reroute starts a fresh attempt)."""
        self.llr = 0.0
        self.consecutive = 0
        self.fired = False


@dataclass
class SprtBank:
    """The per-class tests for one order, built from the policy entries that the
    decision model scores (the non-deterministic ones)."""
    tests: dict[str, SequentialTest] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: dict) -> "SprtBank":
        tests = {
            name: SequentialTest(e.alpha, e.beta, e.tau, e.n_consecutive)
            for name, e in policy.items()
            if not e.deterministic
        }
        return cls(tests=tests)

    def update(self, outcome: str, p: float) -> bool:
        test = self.tests.get(outcome)
        if test is None:
            return False
        return test.update(p)

    def snapshot(self) -> dict[str, dict]:
        return {name: {"llr": round(t.llr, 4), "consecutive": t.consecutive,
                       "fired": t.fired, "bound_crossed": t.bound_crossed}
                for name, t in self.tests.items()}
