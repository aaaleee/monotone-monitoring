"""The cook prompt -- built by code, never from the model's own transcript.

Each turn is rebuilt from scratch: a cached system prefix (instructions + the
tool list), the task contract, and a code-generated summary of the order's
receipts so far -- the monotone gist, the same thing the monitor reads. The cook
never sees its prior assistant/tool messages, so prompts depend only on the
(monotone) world state, which is what makes the replay cache keyed on the prompt
hash sound.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

from gist.projection import GistView
from jobshop.state import Result
from orchestrator.contracts import TaskContract

SYSTEM_PREFIX = (
    "You are a line cook in a deterministic kitchen simulator. You complete one "
    "order by calling tools, one tool call per turn. Fetch ingredients, prep "
    "them, claim a station and cook components, assemble the dish, then serve the "
    "order. If an ingredient is missing, substitute an allowed one. When the "
    "order is served, or if you are blocked, call `declare`. Always respond with "
    "exactly one tool call; never free text.\n\n"
    "Available tools: {tool_names}."
)


def build_system(tool_names: list[str]) -> str:
    return SYSTEM_PREFIX.format(tool_names=", ".join(tool_names))


def gist_summary(gist: GistView) -> dict:
    """The code-generated, monotone summary of the order's receipts so far. Only
    facts that stay true as the run continues -- management by exception."""
    return {
        "steps_completed": sorted(gist.steps_completed),
        "remaining_nominal_minutes": gist.remaining_nominal_minutes,
        "projected_lateness_lower_bound": gist.projected_lateness_lower_bound,
        "items_confirmed_present": sorted(gist.items_confirmed_present),
        "items_confirmed_absent": sorted(f"{i}@{t}" for (i, t)
                                         in gist.items_confirmed_absent_at),
        "substitutions_made": sorted(f"{a}->{b}" for (a, b) in gist.substitutions_made),
        "stations_confirmed_broken": sorted(gist.stations_confirmed_broken),
        "errors_seen": sorted(f"{t}:{e}" for (t, e) in gist.errors_seen),
        "last_error_type": gist.last_error_type,
    }


def _contract_view(contract: TaskContract) -> dict:
    return {
        "order_id": contract.order_id,
        "recipe": contract.recipe.recipe_id,
        "deadline": contract.deadline,
        "lateness_tolerance": contract.lateness_tolerance,
        "plan": contract.expected_plan_json(),
        "substitutions_allowed": {k: list(v) for k, v
                                  in contract.substitutions_allowed.items()},
    }


def build_messages(system: str, contract: TaskContract, gist: GistView,
                   last_result: Optional[Result], budget_left: int) -> list[dict]:
    user = {
        "contract": _contract_view(contract),
        "progress": gist_summary(gist),
        "last_result": (None if last_result is None
                        else {"status": last_result.status,
                              "error_type": last_result.error_type,
                              "data": last_result.data}),
        "turns_left": budget_left,
        "instruction": "Return your next single tool call.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, sort_keys=True, default=str)},
    ]


def prompt_hash(messages: list[dict], tools: list[dict], model: str, seed: int) -> str:
    """Stable key for the record/replay cache: identical (messages, tools, model,
    seed) -> identical decision. Depends only on monotone state, so a replayed
    trajectory reproduces exactly."""
    blob = json.dumps({"messages": messages, "tools": tools, "model": model,
                       "seed": seed}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()
