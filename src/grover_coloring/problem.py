"""Problem model: a graph k-coloring instance and its binary encoding on qubits."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColoringProblem:
    """A graph k-coloring instance.

    Every node is encoded on ``bits_per_node = ceil(log2(k))`` qubits, least
    significant bit first. Node ``v`` therefore owns qubits
    ``[v * b, v * b + 1, ..., v * b + b - 1]``. When ``k`` is not a power of two,
    some bit patterns do not correspond to a color; the oracle rejects them.

    Parameters
    ----------
    num_nodes:
        Number of vertices, labelled ``0 .. num_nodes - 1``.
    edges:
        Pairs of vertices that must receive different colors.
    num_colors:
        Number of available colors ``k >= 2``.
    labels:
        Optional human-readable names for the nodes (used only for display).
    """

    num_nodes: int
    edges: tuple[tuple[int, int], ...]
    num_colors: int
    labels: tuple[str, ...] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.num_nodes < 1:
            raise ValueError("num_nodes must be >= 1")
        if self.num_colors < 2:
            raise ValueError("num_colors must be >= 2")
        clean: set[tuple[int, int]] = set()
        for a, b in self.edges:
            a, b = int(a), int(b)
            if a == b:
                raise ValueError(f"self-loop on node {a}: such a graph has no proper coloring")
            if not (0 <= a < self.num_nodes and 0 <= b < self.num_nodes):
                raise ValueError(f"edge ({a}, {b}) references a node outside 0..{self.num_nodes - 1}")
            clean.add((min(a, b), max(a, b)))
        object.__setattr__(self, "edges", tuple(sorted(clean)))
        if self.labels is not None and len(self.labels) != self.num_nodes:
            raise ValueError("labels must have one entry per node")

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_edges(
        cls,
        edges: Iterable[Sequence[int]],
        num_colors: int,
        num_nodes: int | None = None,
        labels: Sequence[str] | None = None,
    ) -> ColoringProblem:
        edge_list = [tuple(e) for e in edges]
        if num_nodes is None:
            num_nodes = 1 + max((max(e) for e in edge_list), default=0)
        return cls(num_nodes, tuple(edge_list), num_colors, tuple(labels) if labels else None)

    @classmethod
    def from_string(cls, spec: str, num_colors: int, num_nodes: int | None = None) -> ColoringProblem:
        """Parse ``"0-1,1-2,2-0"`` into a problem."""
        edges = []
        for token in spec.replace(" ", "").split(","):
            if not token:
                continue
            a, b = token.split("-")
            edges.append((int(a), int(b)))
        return cls.from_edges(edges, num_colors, num_nodes)

    @classmethod
    def from_networkx(cls, graph, num_colors: int) -> ColoringProblem:
        nodes = list(graph.nodes)
        index = {node: i for i, node in enumerate(nodes)}
        edges = [(index[u], index[v]) for u, v in graph.edges]
        return cls(len(nodes), tuple(edges), num_colors, tuple(str(n) for n in nodes))

    # ------------------------------------------------------------------ encoding
    @property
    def bits_per_node(self) -> int:
        return max(1, math.ceil(math.log2(self.num_colors)))

    @property
    def num_variable_qubits(self) -> int:
        return self.num_nodes * self.bits_per_node

    @property
    def search_space_size(self) -> int:
        """N: number of basis states Grover searches over (including invalid codes)."""
        return 2 ** self.num_variable_qubits

    @property
    def has_invalid_codes(self) -> bool:
        return self.num_colors < 2 ** self.bits_per_node

    def node_qubits(self, node: int) -> list[int]:
        b = self.bits_per_node
        return list(range(node * b, node * b + b))

    def decode(self, bitstring: str) -> list[int]:
        """Convert a Qiskit measurement key (little-endian, qubit 0 rightmost) into colors."""
        bitstring = bitstring.replace(" ", "")
        if len(bitstring) != self.num_variable_qubits:
            raise ValueError(f"expected {self.num_variable_qubits} bits, got {len(bitstring)}")
        bits = bitstring[::-1]  # bits[q] is the value of qubit q
        b = self.bits_per_node
        return [
            sum(int(bits[v * b + j]) << j for j in range(b)) for v in range(self.num_nodes)
        ]

    def encode(self, colors: Sequence[int]) -> str:
        """Inverse of :meth:`decode`."""
        b = self.bits_per_node
        bits = ["0"] * self.num_variable_qubits
        for v, c in enumerate(colors):
            for j in range(b):
                bits[v * b + j] = str((c >> j) & 1)
        return "".join(bits)[::-1]

    # ------------------------------------------------------------------ classical checks
    def is_valid(self, colors: Sequence[int]) -> bool:
        if len(colors) != self.num_nodes:
            return False
        if any(not 0 <= c < self.num_colors for c in colors):
            return False
        return all(colors[a] != colors[b] for a, b in self.edges)

    def is_valid_bitstring(self, bitstring: str) -> bool:
        return self.is_valid(self.decode(bitstring))

    def solutions(self) -> list[tuple[int, ...]]:
        """Brute-force all proper colorings. Exponential: use for small instances only."""
        return [
            colors
            for colors in itertools.product(range(self.num_colors), repeat=self.num_nodes)
            if all(colors[a] != colors[b] for a, b in self.edges)
        ]

    def count_solutions(self) -> int:
        """M: number of marked states (equals the chromatic polynomial P(G, k))."""
        return len(self.solutions())

    def degrees(self) -> list[int]:
        deg = [0] * self.num_nodes
        for a, b in self.edges:
            deg[a] += 1
            deg[b] += 1
        return deg

    def label(self, node: int) -> str:
        return self.labels[node] if self.labels else str(node)

    def __str__(self) -> str:
        return (
            f"ColoringProblem(n={self.num_nodes}, |E|={len(self.edges)}, k={self.num_colors}, "
            f"qubits/node={self.bits_per_node})"
        )
