"""Aircraft assignment as graph coloring.

Each flight is a node; two flights are joined by an edge when a single aircraft
cannot operate both. Colors are aircraft, so a proper k-coloring is a valid
assignment of k aircraft to all flights.

An aircraft can fly ``f`` and later ``g`` if, after landing from ``f``, it can be
at ``g``'s origin in time: either ``f`` lands where ``g`` departs, or it can
reposition (fly empty) on a leg whose duration is known from the timetable.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..problem import ColoringProblem


@dataclass(frozen=True)
class Flight:
    name: str
    origin: str
    destination: str
    departure: float  # hours, e.g. 9.0 for 09:00
    duration: float   # hours

    @property
    def arrival(self) -> float:
        return self.departure + self.duration


def _leg_times(flights: Sequence[Flight]) -> dict[frozenset[str], float]:
    legs: dict[frozenset[str], float] = {}
    for f in flights:
        key = frozenset((f.origin, f.destination))
        legs[key] = min(legs.get(key, f.duration), f.duration)
    return legs


def can_chain(first: Flight, second: Flight, legs: dict[frozenset[str], float],
              turnaround: float = 0.0, allow_repositioning: bool = True) -> bool:
    """True if one aircraft can operate ``first`` and then ``second``."""
    ready = first.arrival + turnaround
    if first.destination == second.origin:
        return ready <= second.departure
    if not allow_repositioning:
        return False
    leg = legs.get(frozenset((first.destination, second.origin)))
    return leg is not None and ready + leg + turnaround <= second.departure


def conflict_edges(flights: Sequence[Flight], turnaround: float = 0.0,
                   allow_repositioning: bool = True) -> list[tuple[int, int]]:
    legs = _leg_times(flights)
    edges = []
    for i, f in enumerate(flights):
        for j in range(i + 1, len(flights)):
            g = flights[j]
            compatible = can_chain(f, g, legs, turnaround, allow_repositioning) or \
                can_chain(g, f, legs, turnaround, allow_repositioning)
            if not compatible:
                edges.append((i, j))
    return edges


def scheduling_problem(flights: Sequence[Flight], num_aircraft: int, turnaround: float = 0.0,
                       allow_repositioning: bool = True) -> ColoringProblem:
    edges = conflict_edges(flights, turnaround, allow_repositioning)
    return ColoringProblem(len(flights), tuple(edges), num_aircraft, tuple(f.name for f in flights))


def load_flights(path: str | Path) -> tuple[list[Flight], dict]:
    """Load ``{"aircraft": 4, "flights": [{...}, ...]}`` from JSON."""
    data = json.loads(Path(path).read_text())
    flights = [Flight(**f) for f in data["flights"]]
    return flights, {k: v for k, v in data.items() if k != "flights"}


def format_assignment(flights: Sequence[Flight], colors: Sequence[int]) -> str:
    def hhmm(t: float) -> str:
        return f"{int(t):02d}:{round((t % 1) * 60):02d}"

    rows = [f"{'flight':<8} {'route':<12} {'dep':>5} {'arr':>5}  aircraft"]
    for f, c in sorted(zip(flights, colors), key=lambda p: (p[0].departure, p[0].name)):
        rows.append(f"{f.name:<8} {f.origin + '->' + f.destination:<12} {hhmm(f.departure):>5} {hhmm(f.arrival):>5}  #{c}")
    return "\n".join(rows)
