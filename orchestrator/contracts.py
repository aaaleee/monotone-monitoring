"""Task contract: what the orchestrator writes when it assigns an order.

The outcome space lives here, not in the gist -- outcomes are predictions, and
the Decisions API requires the option set declared before inference. Everything
in a contract is a structural fact of the assignment (recipe, deadline, allowed
substitutions), never model text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from jobshop.state import Job, Recipe, Step


# The declared outcome space (spec section "Task contract and outcome space").
OUTCOME_SPACE: tuple[str, ...] = (
    "succeed_on_time",
    "late",
    "blocked_waiting",
    "recovering",
    "fail_unrecoverable_missing",
    "fail_station",
    "cancelled",
    "stuck",
    "other",
)

# Seals the runtime can verify (spec section "Seals").
SEAL_CONDITIONS: tuple[str, ...] = (
    "recipe_steps_enumerated",
    "stock_scan_complete",
    "order_served",
)


@dataclass
class TaskContract:
    order_id: str
    cook_id: str
    recipe: Recipe
    deadline: int
    nominal_minutes: int
    lateness_tolerance: int
    accepted_at: int
    expected_plan: tuple[Step, ...]
    substitutions_allowed: dict[str, tuple[str, ...]]
    outcome_space: tuple[str, ...] = OUTCOME_SPACE
    seal_conditions: tuple[str, ...] = SEAL_CONDITIONS

    def expected_plan_json(self) -> list[dict]:
        """The step list in the plain shape a classifier prompt receives."""
        return [
            {"step_id": s.step_id, "type": s.type.value, "station": s.station_type,
             "duration": s.duration, "produces": s.produces, "key": s.key}
            for s in self.expected_plan
        ]


def make_contract(job: Job, cook_id: str, *, lateness_tolerance: int) -> TaskContract:
    return TaskContract(
        order_id=job.job_id,
        cook_id=cook_id,
        recipe=job.recipe,
        deadline=job.deadline,
        nominal_minutes=job.recipe.nominal_minutes,
        lateness_tolerance=lateness_tolerance,
        accepted_at=job.accepted_at if job.accepted_at is not None else job.arrived_at,
        expected_plan=job.recipe.steps,
        substitutions_allowed=dict(job.recipe.substitutions),
    )
