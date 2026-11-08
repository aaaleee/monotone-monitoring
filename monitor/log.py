"""Gate logging.

Every gate evaluation is logged with the gist snapshot, which predicates fired,
the decision-model probabilities when called, the accumulated LLR per class and
the action taken. Threshold tuning, the reliability diagram and the
false-intervention accounting are all built from this log.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class GateRecord:
    receipt_id: int
    cook_id: str
    order_id: str
    sim_time: int
    gist: dict[str, Any]
    predicates_fired: list[str]
    model_called: bool
    probabilities: Optional[dict[str, float]]
    minutes_late: Optional[int]
    sprt: dict[str, dict]
    action: str
    outcome: str
    reason: str


@dataclass
class GateLog:
    records: list[GateRecord] = field(default_factory=list)

    def record(self, rec: GateRecord) -> None:
        self.records.append(rec)

    def to_dicts(self) -> list[dict]:
        return [asdict(r) for r in self.records]

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(asdict(r), default=str) for r in self.records)

    def actions(self) -> list[str]:
        return [r.action for r in self.records]

    def model_calls(self) -> int:
        return sum(1 for r in self.records if r.model_called)
