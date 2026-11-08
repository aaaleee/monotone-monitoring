"""The tool wrapper: the only path from a cook's tool call to the world.

It calls :func:`jobshop.state.apply`, writes a signed receipt from the *actual*
result before returning, and hands the typed result back. Because the receipt
is appended synchronously, the monitor always sees a receipt before the cook can
react to the result. ``status`` and ``error_type`` come from ``apply``'s return,
never from any model text.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from jobshop.state import State, apply

from .ledger import Ledger, Receipt

# an observer runs after each receipt is appended, before the result returns to
# the cook -- this is where the orchestrator hangs the monitor's gate
Observer = Callable[[State, Ledger, Receipt], None]


class ToolWrapper:
    def __init__(self, state: State, ledger: Ledger, run_id: str,
                 observer: Optional[Observer] = None):
        self.state = state
        self.ledger = ledger
        self.run_id = run_id
        self.observer = observer
        self._steps: dict[str, int] = {}   # cook_id -> cook-local step counter

    def _order_id(self, agent_id: str, tool: str, args: dict[str, Any]) -> str:
        # serve/check_order name the order explicitly; otherwise it's the
        # agent's current assignment (empty string before one is assigned).
        if "order_id" in args:
            return str(args["order_id"])
        agent = self.state.agents.get(agent_id)
        return agent.current_job or "" if agent else ""

    def call(self, agent_id: str, tool: str, args: dict[str, Any],
             note: str = "") -> tuple[Any, Receipt]:
        order_id = self._order_id(agent_id, tool, args)
        result = apply(self.state, agent_id, tool, args)
        step = self._steps.get(agent_id, 0)
        self._steps[agent_id] = step + 1
        receipt = self.ledger.append(
            run_id=self.run_id,
            cook_id=agent_id,
            order_id=order_id,
            step=step,
            sim_time=self.state.clock,
            wall_time=time.time(),
            tool=tool,
            args=args,
            status=result.status,
            error_type=result.error_type,
            result_data=result.data,
        )
        # Layer 2: hang the sub-agent's grounded prose off the receipt, in a
        # separate channel (not signed into the runtime receipt body).
        if note:
            self.ledger.attach_note(receipt.receipt_id, note)
        if self.observer is not None:
            # the monitor sees the receipt before the cook reacts to the result
            self.observer(self.state, self.ledger, receipt)
        return result, receipt

    def record_orchestrator_action(
        self, *, tool: str, phase: str, resource_kind: str, resource: str,
        author: str = "orchestrator", eta: Optional[int] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Receipt:
        """Append a non-cook receipt to the global stream so a recovery action
        and its completion are visible facts, not hidden engine state. The
        ``dispatch`` of a repair/restock is the orchestrator's decision
        (``author="orchestrator"``); its ``done`` is a world event the runtime
        observes (``author="runtime"``). Either way ``cook_id`` is that author,
        never a cook, so these never enter any cook's per-order gist; the
        monitor's model reads them from the global stream, which is how a
        latched ``broken`` gets cleared by a later ``restored`` without ever
        retracting the original fact."""
        data: dict[str, Any] = {"kind": resource_kind, "phase": phase,
                                 resource_kind: resource}
        if eta is not None:
            data["eta"] = eta
        if extra:
            data.update(extra)
        step = self._steps.get(author, 0)
        self._steps[author] = step + 1
        return self.ledger.append(
            run_id=self.run_id,
            cook_id=author,
            order_id="",
            step=step,
            sim_time=self.state.clock,
            wall_time=time.time(),
            tool=tool,
            args={"resource": resource, "phase": phase},
            status="ok",
            error_type="",
            result_data=data,
        )
