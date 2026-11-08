"""The four arms.

The arms differ only in what the orchestrator *sees* and what it *may do*; every
other line of code is shared. Each arm exposes a dispatch policy and an
``evaluate(receipt) -> Verdict`` the runner turns into an intervention, so the
runner never branches on the arm name.

| Arm      | sees              | may do                                            |
|----------|-------------------|---------------------------------------------------|
| A        | final declare     | assign (FIFO); nothing mid-run                    |
| B        | every receipt     | abort+replan on ANY error (incl. station_busy)    |
| C-minus  | every receipt/gist| predicates + least-slack scheduler; no model      |
| C        | every receipt/gist| C-minus + the decision-model classifications      |

Arm B shares the replan path with C/C-minus, so success-rate differences are
about the policy, not about whether re-planning exists.
"""

from __future__ import annotations

from typing import Optional, Protocol

from monitor.decisions import HeuristicClassifier, NullClassifier
from monitor.gate import Action, Monitor, Verdict
from monitor.log import GateLog
from monitor.policy import MonitorConfig


class Arm(Protocol):
    name: str
    dispatch: str
    def evaluate(self, state, ledger, receipt) -> Verdict: ...


class ArmA:
    """End-of-job reporting: the orchestrator ignores receipts mid-run and acts
    only when the cook's final declare / serve closes the order. FIFO dispatch.
    This is the information-latency baseline."""
    name = "A"
    dispatch = "fifo"

    def evaluate(self, state, ledger, receipt) -> Verdict:
        return Verdict(Action.NONE, "other", "end-of-job reporting (blind mid-run)")


class ArmB:
    """Naive kill-on-error: abort + replan on any error receipt, station_busy
    included. Uncalibrated; expected to thrash under contention. FIFO dispatch."""
    name = "B"
    dispatch = "fifo"

    def evaluate(self, state, ledger, receipt) -> Verdict:
        if receipt.status == "error":
            return Verdict(Action.ABORT_REPLAN, "stuck",
                           f"kill-on-error ({receipt.error_type})", "naive")
        return Verdict(Action.NONE, "other", "ok receipt")


class ArmMonitor:
    """Arms C-minus and C: every receipt flows through the gate. C-minus uses the
    NullClassifier (predicates + scheduler only); C uses the heuristic (standing
    in for the Decisions API) so recovering/fail classifications get probabilistic
    treatment."""

    def __init__(self, name: str, config: Optional[MonitorConfig] = None,
                 use_model: bool = True, log: Optional[GateLog] = None):
        self.name = name
        self.dispatch = "least_slack"
        cfg = config or MonitorConfig()
        classifier = HeuristicClassifier(cfg.stuck_threshold) if use_model else NullClassifier()
        self.monitor = Monitor(config=cfg, classifier=classifier, log=log)

    def evaluate(self, state, ledger, receipt) -> Verdict:
        return self.monitor.on_receipt(ledger, state, receipt)

    def reset_order(self, cook_id: str, order_id: str) -> None:
        self.monitor.reset_order(cook_id, order_id)


def make_arm(name: str, config: Optional[MonitorConfig] = None,
             log: Optional[GateLog] = None) -> Arm:
    name = name.upper().replace("CMINUS", "C-MINUS")
    if name == "A":
        return ArmA()
    if name == "B":
        return ArmB()
    if name == "C-MINUS":
        return ArmMonitor("C-minus", config=config, use_model=False, log=log)
    if name == "C":
        return ArmMonitor("C", config=config, use_model=True, log=log)
    raise ValueError(f"unknown arm {name!r}")
