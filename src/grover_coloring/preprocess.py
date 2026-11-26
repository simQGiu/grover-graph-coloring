"""Classical preprocessing: shrink the instance before spending qubits on it.

A node with fewer than k neighbours can always be colored *after* the rest of
the graph, whatever colors the neighbours received. Repeatedly removing such
nodes leaves the graph's k-core; only the core needs a quantum search, and the
removed nodes are colored greedily in reverse removal order.

If the k-core is empty the instance is solved classically in linear time - an
honest reminder that small textbook examples do not need Grover at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .problem import ColoringProblem


@dataclass(frozen=True)
class Reduction:
    original: ColoringProblem
    core: ColoringProblem | None  # None when the k-core is empty
    core_nodes: tuple[int, ...]   # original index of every core node
    removal_order: tuple[int, ...]

    @property
    def qubits_saved(self) -> int:
        kept = len(self.core_nodes) * self.original.bits_per_node
        return self.original.num_variable_qubits - kept

    def lift(self, core_colors: Sequence[int] | None) -> list[int]:
        """Extend a coloring of the core to a coloring of the original graph."""
        k = self.original.num_colors
        colors: list[int | None] = [None] * self.original.num_nodes
        if self.core is not None:
            if core_colors is None:
                raise ValueError("a coloring of the core is required")
            for local, original in enumerate(self.core_nodes):
                colors[original] = core_colors[local]
        adjacency = _adjacency(self.original)
        for node in reversed(self.removal_order):
            used = {colors[nb] for nb in adjacency[node] if colors[nb] is not None}
            colors[node] = next(c for c in range(k) if c not in used)  # exists: deg < k at removal
        return [int(c) for c in colors]  # type: ignore[arg-type]


def _adjacency(problem: ColoringProblem) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(problem.num_nodes)]
    for a, b in problem.edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def k_core_reduce(problem: ColoringProblem) -> Reduction:
    k = problem.num_colors
    adj = _adjacency(problem)
    alive = set(range(problem.num_nodes))
    order: list[int] = []
    changed = True
    while changed:
        changed = False
        for v in sorted(alive):
            if len(adj[v] & alive) < k:
                alive.remove(v)
                order.append(v)
                changed = True
    core_nodes = tuple(sorted(alive))
    if not core_nodes:
        return Reduction(problem, None, (), tuple(order))
    index = {v: i for i, v in enumerate(core_nodes)}
    core_edges = [(index[a], index[b]) for a, b in problem.edges if a in alive and b in alive]
    labels = tuple(problem.label(v) for v in core_nodes) if problem.labels else None
    core = ColoringProblem(len(core_nodes), tuple(core_edges), k, labels)
    return Reduction(problem, core, core_nodes, tuple(order))
