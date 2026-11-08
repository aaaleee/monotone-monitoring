"""The outcome space, the policy table and the monitor config, all as data.

The policy is asymmetric by construction (spec "Asymmetric policy"): abort on
bad news early -- a false abort costs a bounded restart -- but commit or steer
on good news late or never, behind a seal. Each class carries its own target
error rates, threshold and hysteresis so the error-cost ratio is per-class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class OutcomeClass(str, Enum):
    GOOD = "good"          # succeed_* : commit/steer late, behind a seal
    DEGRADED = "degraded"  # late      : reassign candidate
    NEUTRAL = "neutral"    # blocked_waiting, recovering, other : do not abort
    BAD = "bad"            # fail_*, cancelled, stuck : abort early


class Action(str, Enum):
    NONE = "none"                    # on track; issue the next cook call
    SCHEDULE = "schedule"            # hand to least-slack scheduler
    WAIT = "wait"                    # finite known wait keeps it in tolerance
    SUPPRESS = "suppress"            # recovering: do nothing, mute bad news
    ABORT_REPLAN = "abort_replan"    # abort, re-plan with a hint
    ABORT_REROUTE = "abort_reroute"  # abort, reroute to a cook with a free unit
    ABORT_CLEAN = "abort_clean"      # order withdrawn: release and drop
    STEER_RELEASE = "steer_release"  # good news: advisory steer, release a unit


@dataclass(frozen=True)
class PolicyEntry:
    outcome: str
    outcome_class: OutcomeClass
    action: Action
    alpha: float               # target false-intervention rate for this class
    beta: float                # target missed-intervention rate for this class
    tau: float                 # probability threshold the model must clear
    n_consecutive: int         # hysteresis: readings above tau before firing
    needs_seal: bool
    seal: str = ""             # which seal a good-news action requires
    deterministic: bool = False  # fired by a code predicate, not the model


# Defaults from the spec's policy table. alpha/beta/tau/n are per-class config.
POLICY: dict[str, PolicyEntry] = {
    "late": PolicyEntry(
        "late", OutcomeClass.DEGRADED, Action.SCHEDULE,
        alpha=0.0, beta=0.0, tau=0.0, n_consecutive=1, needs_seal=False,
        deterministic=True),
    "blocked_waiting": PolicyEntry(
        "blocked_waiting", OutcomeClass.NEUTRAL, Action.WAIT,
        alpha=0.0, beta=0.0, tau=0.0, n_consecutive=1, needs_seal=False,
        deterministic=True),
    "fail_unrecoverable_missing": PolicyEntry(
        "fail_unrecoverable_missing", OutcomeClass.BAD, Action.ABORT_REPLAN,
        alpha=0.05, beta=0.05, tau=0.5, n_consecutive=2, needs_seal=False),
    "fail_station": PolicyEntry(
        "fail_station", OutcomeClass.BAD, Action.ABORT_REROUTE,
        alpha=0.05, beta=0.05, tau=0.5, n_consecutive=2, needs_seal=False),
    "cancelled": PolicyEntry(
        "cancelled", OutcomeClass.BAD, Action.ABORT_CLEAN,
        alpha=0.0, beta=0.0, tau=0.0, n_consecutive=1, needs_seal=False,
        deterministic=True),
    "stuck": PolicyEntry(
        "stuck", OutcomeClass.BAD, Action.ABORT_REPLAN,
        alpha=0.05, beta=0.05, tau=0.5, n_consecutive=2, needs_seal=False),
    "recovering": PolicyEntry(
        "recovering", OutcomeClass.NEUTRAL, Action.SUPPRESS,
        alpha=0.0, beta=0.0, tau=0.5, n_consecutive=1, needs_seal=False),
    "succeed_on_time": PolicyEntry(
        "succeed_on_time", OutcomeClass.GOOD, Action.STEER_RELEASE,
        alpha=0.01, beta=0.01, tau=0.9, n_consecutive=3, needs_seal=True,
        seal="order_served"),
}


@dataclass
class MonitorConfig:
    lateness_tolerance: int = 10
    idle_limit_seconds: float = 30.0
    stuck_threshold: int = 3
    grace_steps: int = 3                 # receipts to suppress bad news after recovering
    # per-class knobs default from POLICY but can be overridden wholesale
    policy: dict[str, PolicyEntry] = field(default_factory=lambda: dict(POLICY))

    def entry(self, outcome: str) -> PolicyEntry:
        return self.policy[outcome]


# the four bad-news classes, for suppression accounting
BAD_NEWS = ("fail_unrecoverable_missing", "fail_station", "stuck", "cancelled")
