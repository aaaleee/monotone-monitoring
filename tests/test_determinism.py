"""Determinism by seed: the same run_seed reproduces the same world, including
the full event schedule; different seeds differ."""

from jobshop.state import Event
from kitchen.build import build_kitchen


def snapshot(kitchen):
    s = kitchen.state
    stock = {k: (v.quantity, v.expiry_at, tuple(v.restocks)) for k, v in sorted(s.stock.items())}
    stations = {k: (v.station_type, v.remaining_uses) for k, v in sorted(s.stations.items())}
    jobs = {k: (v.recipe.recipe_id, v.arrived_at, v.deadline)
            for k, v in sorted(s.jobs.items())}
    events = sorted((e.time, e.seq, e.kind.value, tuple(sorted(e.payload.items())))
                    for e in s.events)
    return (stock, stations, jobs, events)


def test_same_seed_same_world():
    a = build_kitchen(run_seed=42, n_cooks=4, horizon=480)
    b = build_kitchen(run_seed=42, n_cooks=4, horizon=480)
    assert snapshot(a) == snapshot(b)


def test_different_seed_differs():
    a = build_kitchen(run_seed=42, n_cooks=4, horizon=480)
    b = build_kitchen(run_seed=43, n_cooks=4, horizon=480)
    assert snapshot(a) != snapshot(b)


def test_injection_is_reproducible():
    a = build_kitchen(run_seed=7, horizon=480, injection=True,
                      config=_inject_config())
    b = build_kitchen(run_seed=7, horizon=480, injection=True,
                      config=_inject_config())
    assert snapshot(a) == snapshot(b)


def _inject_config():
    from kitchen.build import load_config
    cfg = load_config()
    cfg["injection"] = {"breakage_rate": 0.3, "cancellation_rate": 0.1}
    return cfg
