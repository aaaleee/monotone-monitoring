"""Build station units from a capacity map.

A station type with capacity N becomes N units named ``<type>-<i>``. Breakage
from use is engine-native (``remaining_uses``); scheduled breakage injection is
in :mod:`jobshop.injection`.
"""

from __future__ import annotations

from typing import Optional

from .state import State, StationUnit


def build_stations(
    state: State,
    capacities: dict[str, int],
    *,
    uses_before_break: Optional[dict[str, int]] = None,
) -> None:
    uses_before_break = uses_before_break or {}
    for station_type, capacity in capacities.items():
        unit_ids: list[str] = []
        for i in range(capacity):
            uid = f"{station_type}-{i}"
            state.stations[uid] = StationUnit(
                unit_id=uid,
                station_type=station_type,
                remaining_uses=uses_before_break.get(station_type),
            )
            unit_ids.append(uid)
        state.station_types[station_type] = unit_ids
