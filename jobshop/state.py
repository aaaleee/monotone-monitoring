"""The world model and the single mutation path, ``apply``.

Design rules enforced here (see the handoff spec, section "Environment"):

* ``clock`` is advanced only by the event loop (``events.advance``), never by a
  tool call. A tool that takes time (``cook``, ``wait``) schedules a completion
  event and returns immediately; the clock moves when that event fires.
* Every tool call returns a typed :class:`Result`. Errors carry an
  ``error_type`` from a closed vocabulary, never free text.
* All mutation of :class:`State` goes through :func:`apply`. Nothing else in the
  engine writes to the world except the event loop draining scheduled events
  (which is itself expressed as internal, non-tool transitions).
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# --------------------------------------------------------------------------- #
# Recipes and steps
# --------------------------------------------------------------------------- #

class StepType(str, Enum):
    FETCH = "fetch"
    PREP = "prep"
    COOK = "cook"
    HOLD = "hold"
    ASSEMBLE = "assemble"
    SERVE = "serve"


@dataclass(frozen=True)
class Step:
    """One recipe step. ``key`` is what the step concerns (an item, an action,
    a component or a dish); ``produces`` names the artifact a successful step
    yields, used to match a tool call to the step it completes.
    """
    step_id: int
    type: StepType
    station_type: Optional[str]
    duration: int
    key: str = ""                      # item / "action:item" / component / dish
    consumes: tuple[str, ...] = ()     # intermediate/component names required
    produces: str = ""                 # intermediate / component / dish name
    prereqs: tuple[int, ...] = ()       # step_ids that must complete first
    qty: int = 1


@dataclass(frozen=True)
class Recipe:
    recipe_id: str
    kind: str                          # snack | main | tasting
    steps: tuple[Step, ...]
    substitutions: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def nominal_minutes(self) -> int:
        return sum(s.duration for s in self.steps)


# --------------------------------------------------------------------------- #
# Mutable world entities
# --------------------------------------------------------------------------- #

@dataclass
class StationUnit:
    unit_id: str
    station_type: str
    busy_until: int = 0                 # sim-minute the unit frees; <= clock means free
    broken: bool = False
    remaining_uses: Optional[int] = None  # None = never breaks from use
    held_by: Optional[str] = None        # agent_id holding the claim


@dataclass
class StockItem:
    item: str
    quantity: int
    expiry_at: Optional[int] = None      # sim-minute after which the item is expired
    # restock schedule: list of (sim_time, quantity added, new expiry_at)
    restocks: list[tuple[int, int, Optional[int]]] = field(default_factory=list)


class JobStatus(str, Enum):
    PENDING = "pending"                  # arrived, not yet accepted by a cook
    IN_PROGRESS = "in_progress"
    SERVED = "served"
    CANCELLED = "cancelled"
    ABORTED = "aborted"                  # orchestrator gave up on this attempt


@dataclass
class Job:
    job_id: str
    recipe: Recipe
    arrived_at: int
    deadline: int
    accepted_at: Optional[int] = None
    status: JobStatus = JobStatus.PENDING
    assigned_to: Optional[str] = None
    # progress, all monotone within one attempt
    steps_completed: set[int] = field(default_factory=set)
    fetched: dict[str, int] = field(default_factory=dict)
    intermediates: set[str] = field(default_factory=set)
    components: set[str] = field(default_factory=set)
    dish_ready: bool = False
    served_at: Optional[int] = None
    lateness_min: Optional[int] = None
    cancelled: bool = False              # externally withdrawn (injection)
    # items that must have been fetched before the order can be served. Empty by
    # default (unused); the responsiveness scenario sets a scarce required item
    # so a stockout genuinely blocks completion until a restock arrives.
    required_items: set[str] = field(default_factory=set)


@dataclass
class Agent:
    agent_id: str
    current_job: Optional[str] = None
    current_step: int = 0                # cook-local step counter
    held_units: set[str] = field(default_factory=set)
    busy_until: int = 0                  # agent cannot act until this sim-minute


# --------------------------------------------------------------------------- #
# Events and results
# --------------------------------------------------------------------------- #

class EventKind(str, Enum):
    ARRIVAL = "arrival"                  # a new order enters the queue
    RESTOCK = "restock"                  # a stock item is replenished
    REPAIR = "repair"                    # a broken station type is restored
    COOK_DONE = "cook_done"              # a cook step finishes, component appears
    WAKE = "wake"                        # an agent's wait/hold elapses
    BREAKAGE = "breakage"                # injection: a station unit breaks
    CANCELLATION = "cancellation"        # injection: an order is withdrawn


@dataclass(order=True)
class Event:
    time: int
    seq: int                             # tie-breaker: insertion order, deterministic
    kind: EventKind = field(compare=False)
    payload: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class Result:
    status: str                          # "ok" | "error"
    error_type: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @classmethod
    def error(cls, error_type: str, **data: Any) -> "Result":
        return cls(status="error", error_type=error_type, data=data)

    @classmethod
    def success(cls, **data: Any) -> "Result":
        return cls(status="ok", data=data)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #

@dataclass
class State:
    clock: int = 0
    stations: dict[str, StationUnit] = field(default_factory=dict)   # unit_id -> unit
    station_types: dict[str, list[str]] = field(default_factory=dict)  # type -> unit_ids
    stock: dict[str, StockItem] = field(default_factory=dict)
    jobs: dict[str, Job] = field(default_factory=dict)
    agents: dict[str, Agent] = field(default_factory=dict)
    intermediates: dict[str, str] = field(default_factory=dict)      # intermediate_id -> job_id
    events: list[Event] = field(default_factory=list)                 # min-heap
    _seq: itertools.count = field(default_factory=itertools.count)
    _intermediate_counter: itertools.count = field(default_factory=itertools.count)

    # -- event queue ------------------------------------------------------- #
    def schedule(self, time: int, kind: EventKind, **payload: Any) -> None:
        """Push an event. ``time`` must be >= clock; the heap keeps time order,
        and ``seq`` breaks ties by insertion order for full determinism."""
        if time < self.clock:
            raise ValueError(f"cannot schedule {kind} in the past ({time} < {self.clock})")
        heapq.heappush(self.events, Event(time, next(self._seq), kind, dict(payload)))

    def new_intermediate_id(self, job_id: str) -> str:
        iid = f"int-{next(self._intermediate_counter)}"
        self.intermediates[iid] = job_id
        return iid

    # -- station helpers --------------------------------------------------- #
    def free_unit(self, station_type: str) -> Optional[StationUnit]:
        """First free, unbroken unit of a type (deterministic by unit order)."""
        for uid in self.station_types.get(station_type, ()):
            u = self.stations[uid]
            if not u.broken and u.held_by is None and u.busy_until <= self.clock:
                return u
        return None

    def has_free_unit(self, station_type: str) -> bool:
        return self.free_unit(station_type) is not None


# --------------------------------------------------------------------------- #
# apply: the single mutation path for tool calls
# --------------------------------------------------------------------------- #

_TIMED_TOOLS = {"cook", "wait"}


def apply(state: State, agent_id: str, tool: str, args: dict[str, Any]) -> Result:
    """Apply one tool call by ``agent_id`` and return a typed :class:`Result`.

    Pure function of ``(state, agent_id, tool, args)`` given identical prior
    history: no wall-clock, no randomness. Timed tools (``cook``, ``wait``)
    schedule completion events and mark the agent busy; everything else resolves
    at the current ``clock``.
    """
    agent = state.agents.get(agent_id)
    if agent is None:
        return Result.error("no_such_agent", agent_id=agent_id)

    handler = _HANDLERS.get(tool)
    if handler is None:
        return Result.error("parse_error", tool=tool)
    return handler(state, agent, args)


# -- individual tool handlers ---------------------------------------------- #

def _job_of(state: State, agent: Agent) -> Optional[Job]:
    if agent.current_job is None:
        return None
    return state.jobs.get(agent.current_job)


def _mark_step(job: Job, predicate) -> Optional[Step]:
    """Mark the first incomplete step satisfying ``predicate`` as complete and
    return it (or ``None`` if no step matched).

    Completion is monotone (ids only enter ``steps_completed``) and attributes a
    successful tool call to the earliest matching recipe step, which keeps
    ``remaining_nominal_minutes`` well-defined without forcing the cook to name
    step ids.
    """
    for step in job.recipe.steps:
        if step.step_id in job.steps_completed:
            continue
        if predicate(step):
            job.steps_completed.add(step.step_id)
            return step
    return None


def _begin_timed(state: State, agent: Agent, duration: int) -> int:
    """Make the agent busy for ``duration`` sim-minutes and schedule its wake.

    Every step that carries a nominal duration consumes sim-time, so completing
    a step advances the clock by exactly that duration. This is what keeps
    ``earliest_finish = now + remaining`` a genuinely monotone (non-falling)
    bound: remaining only drops as the clock rises past a step's finish.
    """
    finish = state.clock + max(0, duration)
    agent.busy_until = finish
    if duration > 0:
        state.schedule(finish, EventKind.WAKE, agent_id=agent.agent_id)
    return finish


def _h_check_stock(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    item = args.get("item")
    si = state.stock.get(item)
    if si is None:
        return Result.error("not_found", item=item)
    expired = si.expiry_at is not None and state.clock > si.expiry_at
    return Result.success(item=item, quantity=si.quantity,
                          expiry_at=si.expiry_at, expired=expired)


def _h_fetch(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    item = args.get("item")
    qty = int(args.get("qty", 1))
    job = _job_of(state, agent)
    si = state.stock.get(item)
    if si is None:
        return Result.error("not_found", item=item)
    if si.expiry_at is not None and state.clock > si.expiry_at:
        return Result.error("expired", item=item, expiry_at=si.expiry_at)
    if si.quantity < qty:
        return Result.error("insufficient", item=item,
                            available=si.quantity, requested=qty)
    si.quantity -= qty
    scheduled_until = state.clock
    if job is not None:
        job.fetched[item] = job.fetched.get(item, 0) + qty
        step = _mark_step(job, lambda s: s.type is StepType.FETCH and s.key == item)
        if step is not None:
            scheduled_until = _begin_timed(state, agent, step.duration)
    return Result.success(item=item, qty=qty, scheduled_until=scheduled_until)


def _h_substitute(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    item = args.get("item")
    with_item = args.get("with_item")
    job = _job_of(state, agent)
    if job is None:
        return Result.error("not_found", item=item)
    allowed = job.recipe.substitutions.get(item, ())
    if with_item not in allowed:
        return Result.error("no_substitute", item=item, with_item=with_item)
    if with_item not in state.stock:
        return Result.error("not_found", item=with_item)
    # Rewrite the recipe for this job: rename the item EVERYWHERE it appears --
    # the fetch key, any prep's produced id (``action:item``), and any cook's
    # consumed ids -- so the ingredient chain stays consistent after the swap and
    # an enforced prep/cook still finds its inputs. Recipes are frozen -> rebuild.
    def _rename(s: Step) -> Step:
        key = with_item if s.key == item else s.key
        produces = s.produces.replace(f":{item}", f":{with_item}") if s.produces else s.produces
        consumes = tuple(c.replace(f":{item}", f":{with_item}") for c in s.consumes)
        return Step(**{**s.__dict__, "key": key, "produces": produces, "consumes": consumes})

    new_steps = tuple(_rename(s) for s in job.recipe.steps)
    job.recipe = Recipe(job.recipe.recipe_id, job.recipe.kind, new_steps,
                        job.recipe.substitutions)
    return Result.success(item=item, with_item=with_item)


def _h_prep(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    item = args.get("item")
    action = args.get("action", "prep")
    job = _job_of(state, agent)
    # A prep step may hit a broken prep tool (station_type "prep", capacity N).
    if not state.has_free_unit("prep"):
        # No prep unit free/unbroken: surface the typed error the spec names.
        if all(state.stations[u].broken for u in state.station_types.get("prep", [])):
            return Result.error("tool_broken", item=item, action=action)
    if job is None:
        return Result.error("tool_broken", item=item, action=action)
    # you cannot prep an ingredient you never obtained -- a stockout upstream now
    # genuinely blocks the prep (and cascades), instead of fabricating the output
    if job.fetched.get(item, 0) <= 0:
        return Result.error("missing_ingredient", item=item, action=action)
    iid = state.new_intermediate_id(job.job_id)
    job.intermediates.add(iid)
    produced = f"{action}:{item}"
    job.components.add(produced)   # intermediates are addressable by produced key
    step = _mark_step(job, lambda s: s.type is StepType.PREP and s.produces == produced)
    scheduled_until = _begin_timed(state, agent, step.duration if step else 0)
    return Result.success(intermediate_id=iid, produced=produced,
                          scheduled_until=scheduled_until)


def _h_claim_station(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    station_type = args.get("station_type")
    minutes = int(args.get("minutes", 0))
    units = state.station_types.get(station_type)
    if not units:
        return Result.error("station_broken", station_type=station_type)
    unit = state.free_unit(station_type)
    if unit is None:
        # distinguish busy from wholly broken
        if all(state.stations[u].broken for u in units):
            return Result.error("station_broken", station_type=station_type)
        soonest = min(state.stations[u].busy_until for u in units
                      if not state.stations[u].broken)
        return Result.error("station_busy", station_type=station_type,
                            busy_until=soonest)
    unit.held_by = agent.agent_id
    unit.busy_until = state.clock + minutes
    agent.held_units.add(unit.unit_id)
    return Result.success(unit_id=unit.unit_id, busy_until=unit.busy_until)


def _h_cook(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    unit_id = args.get("unit_id")
    component = args.get("dish_component")
    unit = state.stations.get(unit_id)
    if unit is None or unit.held_by != agent.agent_id:
        return Result.error("no_claim", unit_id=unit_id)
    job = _job_of(state, agent)
    if job is None:
        return Result.error("no_claim", unit_id=unit_id)
    # find the cook step producing this component to learn its duration. A recipe
    # may offer ALTERNATIVE paths -- several cook steps producing the same
    # component via different inputs -- so prefer a step whose inputs are already
    # satisfied; fall back to the first (to report the missing input). For a
    # single-path recipe this is just that one step, so behaviour is unchanged.
    cands = [s for s in job.recipe.steps
             if s.type is StepType.COOK and s.produces == component]
    step = next((s for s in cands
                 if all(c in job.components for c in s.consumes)), cands[0] if cands else None)
    # the component must be cooked on its REQUIRED station type -- a souffle must
    # bake in an oven, and holding a stove does not substitute. Without this an
    # agent could route around a broken/absent required station, masking a genuine
    # dead end. (Single-path recipes always claim the matching type, so unchanged.)
    if step is not None and step.station_type and unit.station_type != step.station_type:
        return Result.error("wrong_station", component=component,
                            required=step.station_type, got=unit.station_type)
    # you cannot cook a component whose inputs are missing -- if an upstream
    # prep/cook failed (e.g. a dead-end stockout), its product never arrived, so
    # this cook fails too and the dish cannot be assembled (a real cascade)
    if step is not None:
        missing = [c for c in step.consumes if c not in job.components]
        if missing:
            return Result.error("missing_input", component=component,
                                missing=sorted(missing))
    duration = step.duration if step is not None else 10
    finish = state.clock + duration
    unit.busy_until = max(unit.busy_until, finish)
    if unit.remaining_uses is not None:
        unit.remaining_uses -= 1
    agent.busy_until = finish
    # Component is produced when the completion event fires, not now.
    state.schedule(finish, EventKind.COOK_DONE, agent_id=agent.agent_id,
                   job_id=job.job_id, component=component,
                   step_id=(step.step_id if step else None), unit_id=unit_id)
    return Result.success(scheduled_until=finish, component=component)


def _h_release_station(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    unit_id = args.get("unit_id")
    unit = state.stations.get(unit_id)
    if unit is None:
        return Result.error("no_claim", unit_id=unit_id)
    if unit.held_by == agent.agent_id:
        unit.held_by = None
        agent.held_units.discard(unit_id)
    return Result.success(unit_id=unit_id)


def _h_assemble(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    job = _job_of(state, agent)
    if job is None:
        return Result.error("missing_component")
    needed = {s.produces for s in job.recipe.steps
              if s.type is StepType.COOK and s.produces}
    missing = needed - job.components
    if missing:
        return Result.error("missing_component", missing=sorted(missing))
    job.dish_ready = True
    step = _mark_step(job, lambda s: s.type is StepType.ASSEMBLE)
    scheduled_until = _begin_timed(state, agent, step.duration if step else 0)
    return Result.success(dish=job.recipe.recipe_id, scheduled_until=scheduled_until)


def _h_serve(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    order_id = args.get("order_id")
    job = state.jobs.get(order_id)
    if job is None:
        return Result.error("not_ready", order_id=order_id)
    if job.cancelled or job.status is JobStatus.CANCELLED:
        return Result.error("cancelled", order_id=order_id)
    if not job.dish_ready:
        return Result.error("not_ready", order_id=order_id)
    # a required item that was never fetched (a stockout) blocks the order until
    # a restock lands -- the hook the responsiveness scenario depends on
    missing_required = [i for i in job.required_items if job.fetched.get(i, 0) <= 0]
    if missing_required:
        return Result.error("not_ready", order_id=order_id,
                            missing_required=sorted(missing_required))
    step = _mark_step(job, lambda s: s.type is StepType.SERVE)
    served_at = _begin_timed(state, agent, step.duration if step else 0)
    job.status = JobStatus.SERVED
    job.served_at = served_at
    job.lateness_min = served_at - job.deadline
    # free anything the agent still holds; the orchestrator clears the
    # assignment (so arm A's final `declare` is still attributed to this order)
    for uid in list(agent.held_units):
        u = state.stations.get(uid)
        if u is not None and u.held_by == agent.agent_id:
            u.held_by = None
    agent.held_units.clear()
    return Result.success(order_id=order_id, served_at=job.served_at,
                          lateness_min=job.lateness_min, scheduled_until=served_at)


def _h_check_order(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    order_id = args.get("order_id")
    job = state.jobs.get(order_id)
    if job is None:
        return Result.error("not_found", order_id=order_id)
    remaining = [s.step_id for s in job.recipe.steps
                 if s.step_id not in job.steps_completed]
    return Result.success(order_id=order_id, status=job.status.value,
                          deadline=job.deadline, remaining=remaining)


def _h_wait(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    minutes = int(args.get("minutes", 0))
    finish = state.clock + minutes
    agent.busy_until = finish
    state.schedule(finish, EventKind.WAKE, agent_id=agent.agent_id)
    job = _job_of(state, agent)
    if job is not None:
        # a wait of at least a hold step's duration advances that hold step
        _mark_step(job, lambda s: s.type is StepType.HOLD and s.duration <= minutes)
    # scheduled_until mirrors the other timed tools so one driver path advances
    # the clock for every timed call (the gist still reads `until` for holds)
    return Result.success(until=finish, scheduled_until=finish)


def _h_declare(state: State, agent: Agent, args: dict[str, Any]) -> Result:
    status = args.get("status")
    if status not in {"done", "failed", "blocked", "needs_human"}:
        return Result.error("parse_error", status=status)
    return Result.success(declared=status, note=args.get("note", ""))


_HANDLERS = {
    "check_stock": _h_check_stock,
    "fetch": _h_fetch,
    "substitute": _h_substitute,
    "prep": _h_prep,
    "claim_station": _h_claim_station,
    "cook": _h_cook,
    "release_station": _h_release_station,
    "assemble": _h_assemble,
    "serve": _h_serve,
    "check_order": _h_check_order,
    "wait": _h_wait,
    "declare": _h_declare,
}
