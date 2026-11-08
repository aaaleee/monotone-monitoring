"""Assemble a fully-seeded :class:`~jobshop.state.State` from the skin config.

``build_kitchen(run_seed, ...)`` is the one entry point the harness and tests
use. The same ``run_seed`` must reproduce the same world byte for byte across
arms; a property test asserts exactly this.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import yaml

from jobshop.arrivals import generate_arrivals
from jobshop.injection import inject_breakage, inject_cancellation
from jobshop.state import Agent, Recipe, State, Step, StepType
from jobshop.stations import build_stations
from jobshop.stock import build_stock

_HERE = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(_HERE, "config.yaml")
RECIPES_PATH = os.path.join(_HERE, "recipes.yaml")


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_recipes(path: str = RECIPES_PATH) -> list[Recipe]:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    recipes: list[Recipe] = []
    for r in raw["recipes"]:
        steps = []
        for i, s in enumerate(r["steps"]):
            steps.append(Step(
                step_id=i,
                type=StepType(s["type"]),
                station_type=s.get("station"),
                duration=int(s["duration"]),
                key=(s.get("item") or s.get("component") or s.get("dish") or ""),
                consumes=tuple(s.get("consumes", ())),
                produces=s.get("produces") or s.get("component") or s.get("dish") or "",
                qty=int(s.get("qty", 1)),
            ))
        recipes.append(Recipe(
            recipe_id=r["id"],
            kind=r["kind"],
            steps=tuple(steps),
            substitutions={k: tuple(v) for k, v in (r.get("substitutions") or {}).items()},
        ))
    return recipes


@dataclass
class Kitchen:
    """A built world plus the handles the harness needs to drive it."""
    state: State
    recipes: list[Recipe]
    config: dict
    run_seed: int
    horizon: int


def build_kitchen(
    run_seed: int,
    *,
    n_cooks: int = 4,
    n_orders: Optional[int] = None,
    horizon: int = 480,
    lam: Optional[float] = None,
    injection: bool = False,
    config: Optional[dict] = None,
    recipes: Optional[list[Recipe]] = None,
) -> Kitchen:
    """Build a seeded kitchen. ``injection`` overrides the config's rates on;
    pass ``lam`` to set the arrival rate (else the config default)."""
    config = config or load_config()
    recipes = recipes or load_recipes()
    state = State()

    build_stations(state, config["stations"],
                   uses_before_break=config.get("uses_before_break"))
    build_stock(state, run_seed, config["stock"], horizon=horizon)

    jobs = generate_arrivals(
        state, run_seed, recipes,
        lam=lam if lam is not None else config["lam"],
        mix=config["mix"],
        deadline_slack=config["deadline_slack"],
        horizon=horizon,
        n_orders=n_orders,
    )

    if injection:
        inj = config.get("injection", {})
        inject_breakage(state, run_seed, rate=inj.get("breakage_rate", 0.0),
                        horizon=horizon)
        inject_cancellation(state, run_seed, jobs,
                            rate=inj.get("cancellation_rate", 0.0))

    for i in range(n_cooks):
        aid = f"cook-{i}"
        state.agents[aid] = Agent(agent_id=aid)

    return Kitchen(state=state, recipes=recipes, config=config,
                   run_seed=run_seed, horizon=horizon)
