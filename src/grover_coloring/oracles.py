"""Phase oracles for graph coloring.

Every oracle built here is an *exact* phase oracle on the variable register:

    O |x>|0...0>_work = (-1)^{f(x)} |x>|0...0>_work

where ``f(x) = 1`` iff ``x`` encodes a proper coloring. All work qubits are
returned to ``|0>``, so the oracle can be applied any number of times.

Structure (shared by all strategies)::

    compute  : write one "edge OK" bit per edge (+ one "valid code" bit per node
               when k is not a power of two) into work qubits
    phase    : multi-controlled Z on all those bits  -> marks good states
    uncompute: compute^-1

Three ways to compute the "edge OK" bit for an edge (u, v) are provided:

``ancilla``  (course approach #1)
    One extra ancilla per bit compares ``u_j`` and ``v_j``; the edge bit is
    ``NOT AND_j (u_j == v_j)`` (De Morgan). Needs ``b`` ancillas per edge.

``pattern``  (course approach #2)
    For every color ``c`` tests the pattern ``u == c and v == c`` with a
    ``2b``-controlled X, then negates. No ancillas but ``k`` large MCX gates
    per edge.

``xor``      (this project)
    Computes ``v ^= u`` in place with ``b`` CNOTs, so ``v == 0`` iff the colors
    are equal, writes ``OR_j v_j`` into the edge bit with a single
    ``b``-controlled X, then restores ``v``. No ancillas and one small MCX per
    edge: for k = 4 a Toffoli replaces four 4-controlled X gates.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AncillaRegister

from .problem import ColoringProblem

Strategy = Literal["xor", "pattern", "ancilla"]
STRATEGIES: tuple[str, ...] = ("xor", "pattern", "ancilla")


@dataclass(frozen=True)
class OracleLayout:
    """Where each logical register lives inside the oracle circuit."""

    variables: list[int]
    edge_checks: list[int]
    validity_checks: list[int]
    ancillas: list[int]

    @property
    def num_qubits(self) -> int:
        return len(self.variables) + len(self.edge_checks) + len(self.validity_checks) + len(self.ancillas)

    @property
    def work(self) -> list[int]:
        return self.edge_checks + self.validity_checks + self.ancillas


# --------------------------------------------------------------------------- helpers
def mcz(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Multi-controlled Z (symmetric in its qubits): flips the phase of |1...1>."""
    if len(qubits) == 0:
        raise ValueError("mcz needs at least one qubit")
    if len(qubits) == 1:
        qc.z(qubits[0])
        return
    *controls, target = qubits
    qc.h(target)
    qc.mcx(controls, target)
    qc.h(target)


def _flip_zeros(qc: QuantumCircuit, qubits: list[int], value: int) -> None:
    """Apply X to qubits whose bit in ``value`` is 0 (turns ``|value>`` into ``|1..1>``)."""
    for j, q in enumerate(qubits):
        if not (value >> j) & 1:
            qc.x(q)


def _edge_check_xor(qc, u: list[int], v: list[int], check: int, _anc) -> None:
    for a, b in zip(u, v):
        qc.cx(a, b)  # v <- u XOR v ; v == 0 iff same color
    if len(v) == 1:
        qc.cx(v[0], check)  # check = u XOR v
    else:
        qc.x(v)
        qc.mcx(v, check)  # check = AND(NOT v_j) = (colors equal)
        qc.x(v)
        qc.x(check)  # check = colors differ
    for a, b in zip(u, v):
        qc.cx(a, b)  # restore v


def _edge_check_pattern(qc, u: list[int], v: list[int], check: int, _anc, num_colors: int) -> None:
    # Only the k valid codes need testing: two nodes sharing an *invalid* code are
    # already rejected by their validity bits.
    for color in range(num_colors):
        _flip_zeros(qc, u, color)
        _flip_zeros(qc, v, color)
        qc.mcx(u + v, check)
        _flip_zeros(qc, v, color)
        _flip_zeros(qc, u, color)
    qc.x(check)  # check = no equal pattern found


def _edge_check_ancilla(qc, u: list[int], v: list[int], check: int, anc: list[int]) -> None:
    for a, b, t in zip(u, v, anc):
        qc.cx(a, t)
        qc.cx(b, t)
        qc.x(t)  # t = (u_j == v_j)
    qc.mcx(anc, check)  # check = all bits equal
    qc.x(check)  # check = colors differ
    # ancillas are uncomputed together with everything else by compute.inverse()


def _validity_check(qc: QuantumCircuit, node: list[int], flag: int, num_colors: int) -> None:
    """flag = 1 iff the node's code is a real color (< k)."""
    for code in range(num_colors, 2 ** len(node)):
        _flip_zeros(qc, node, code)
        qc.mcx(node, flag)
        _flip_zeros(qc, node, code)
    qc.x(flag)


# --------------------------------------------------------------------------- builders
def oracle_layout(problem: ColoringProblem, strategy: Strategy = "xor") -> OracleLayout:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    nv = problem.num_variable_qubits
    m = len(problem.edges)
    nval = problem.num_nodes if problem.has_invalid_codes else 0
    nanc = m * problem.bits_per_node if strategy == "ancilla" else 0
    start = 0
    variables = list(range(start, start + nv)); start += nv
    edge_checks = list(range(start, start + m)); start += m
    validity = list(range(start, start + nval)); start += nval
    ancillas = list(range(start, start + nanc))
    return OracleLayout(variables, edge_checks, validity, ancillas)


def build_compute_circuit(problem: ColoringProblem, strategy: Strategy = "xor") -> QuantumCircuit:
    """The reversible 'compute' block: writes the constraint bits into work qubits."""
    layout = oracle_layout(problem, strategy)
    qc = _empty_circuit(problem, layout, name=f"compute[{strategy}]")
    b = problem.bits_per_node

    edge_fn: Callable
    if strategy == "xor":
        edge_fn = _edge_check_xor
    elif strategy == "pattern":
        edge_fn = lambda qc_, u, v, c, a: _edge_check_pattern(qc_, u, v, c, a, problem.num_colors)
    else:
        edge_fn = _edge_check_ancilla

    for i, (a, c) in enumerate(problem.edges):
        anc = layout.ancillas[i * b:(i + 1) * b] if layout.ancillas else []
        edge_fn(qc, problem.node_qubits(a), problem.node_qubits(c), layout.edge_checks[i], anc)

    for v, flag in enumerate(layout.validity_checks):
        _validity_check(qc, problem.node_qubits(v), flag, problem.num_colors)
    return qc


def build_oracle(problem: ColoringProblem, strategy: Strategy = "xor") -> QuantumCircuit:
    """Exact phase oracle marking every proper k-coloring of ``problem``."""
    layout = oracle_layout(problem, strategy)
    compute = build_compute_circuit(problem, strategy)
    qc = _empty_circuit(problem, layout, name=f"oracle[{strategy}]")
    marks = layout.edge_checks + layout.validity_checks
    if not marks:
        # Graph without edges and k a power of two: every state is a solution.
        # A global phase of -1 is physically irrelevant; keep the oracle as identity.
        return qc
    qc.compose(compute, inplace=True)
    mcz(qc, marks)
    qc.compose(compute.inverse(), inplace=True)
    return qc


def _empty_circuit(problem: ColoringProblem, layout: OracleLayout, name: str) -> QuantumCircuit:
    regs = [QuantumRegister(len(layout.variables), "x")]
    if layout.edge_checks:
        regs.append(QuantumRegister(len(layout.edge_checks), "edge"))
    if layout.validity_checks:
        regs.append(QuantumRegister(len(layout.validity_checks), "valid"))
    if layout.ancillas:
        regs.append(AncillaRegister(len(layout.ancillas), "anc"))
    return QuantumCircuit(*regs, name=name)
