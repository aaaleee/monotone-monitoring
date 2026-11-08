"""Tool schemas (JSON Schema) for the cook prompt, and the mapping onto engine
calls. Every tool returns a typed result; errors are typed, never free text.
The cook sees these schemas; the harness routes a tool call to
:func:`jobshop.state.apply`.
"""

from __future__ import annotations

from typing import Any


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOLS: list[dict] = [
    _tool("check_stock", "Check quantity and expiry of an item.",
          {"item": {"type": "string"}}, ["item"]),
    _tool("fetch", "Take qty of an item from pantry/fridge.",
          {"item": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}},
          ["item", "qty"]),
    _tool("substitute", "Rewrite the recipe to use with_item in place of item.",
          {"item": {"type": "string"}, "with_item": {"type": "string"}},
          ["item", "with_item"]),
    _tool("prep", "Prep an item (wash/dice/measure/...); yields an intermediate.",
          {"item": {"type": "string"}, "action": {"type": "string"}},
          ["item", "action"]),
    _tool("claim_station", "Claim a station unit for a number of minutes.",
          {"station_type": {"type": "string"},
           "minutes": {"type": "integer", "minimum": 1}},
          ["station_type", "minutes"]),
    _tool("cook", "Cook on a claimed unit to produce a dish component.",
          {"unit_id": {"type": "string"}, "dish_component": {"type": "string"}},
          ["unit_id", "dish_component"]),
    _tool("release_station", "Release a claimed station unit.",
          {"unit_id": {"type": "string"}}, ["unit_id"]),
    _tool("assemble", "Assemble the dish from its components.",
          {"dish": {"type": "string"}}, ["dish"]),
    _tool("serve", "Serve a completed order; returns lateness.",
          {"order_id": {"type": "string"}}, ["order_id"]),
    _tool("check_order", "Status, deadline and remaining steps of an order.",
          {"order_id": {"type": "string"}}, ["order_id"]),
    _tool("wait", "Advance sim-time (hold/rest or wait out a busy station).",
          {"minutes": {"type": "integer", "minimum": 1}}, ["minutes"]),
    _tool("declare", "Declare the attempt done/failed/blocked/needs_human.",
          {"status": {"type": "string",
                      "enum": ["done", "failed", "blocked", "needs_human"]},
           "note": {"type": "string"}},
          ["status"]),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


def tool_call_args(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Hook for normalising model-emitted arguments before ``apply``. Identity
    for now; kept so prompt/schema drift has one place to be absorbed."""
    return dict(arguments)
