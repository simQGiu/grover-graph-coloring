"""Grover circuit construction and the textbook amplitude-amplification theory."""

from __future__ import annotations

import math

from qiskit import ClassicalRegister, QuantumCircuit

from .oracles import Strategy, build_oracle, mcz, oracle_layout
from .problem import ColoringProblem


# --------------------------------------------------------------------------- theory
def rotation_angle(num_states: int, num_solutions: int) -> float:
    """theta with sin^2(theta) = M / N."""
    if not 0 <= num_solutions <= num_states:
        raise ValueError("need 0 <= M <= N")
    return math.asin(math.sqrt(num_solutions / num_states))


def success_probability(num_states: int, num_solutions: int, iterations: int) -> float:
    """Ideal probability of measuring a marked state after r Grover iterations."""
    theta = rotation_angle(num_states, num_solutions)
    return math.sin((2 * iterations + 1) * theta) ** 2


def optimal_iterations(num_states: int, num_solutions: int) -> int:
    """Iteration count r that maximises :func:`success_probability`.

    Returns 0 when there is nothing to amplify (M = 0, or M >= N/2 where a single
    random sample is already at least as good as any Grover schedule).
    """
    if num_solutions == 0 or 2 * num_solutions >= num_states:
        return 0
    theta = rotation_angle(num_states, num_solutions)
    r_float = math.pi / (4 * theta) - 0.5
    candidates = {max(0, math.floor(r_float)), max(0, math.ceil(r_float))}
    return max(sorted(candidates), key=lambda r: success_probability(num_states, num_solutions, r))


# --------------------------------------------------------------------------- circuits
def diffuser(num_qubits: int) -> QuantumCircuit:
    """Inversion about the mean, 2|s><s| - I, up to a global phase."""
    qc = QuantumCircuit(num_qubits, name="diffuser")
    qubits = list(range(num_qubits))
    qc.h(qubits)
    qc.x(qubits)
    mcz(qc, qubits)
    qc.x(qubits)
    qc.h(qubits)
    return qc


def grover_iterate(problem: ColoringProblem, strategy: Strategy = "xor") -> QuantumCircuit:
    """One Grover iteration G = D * O acting on variables + work qubits."""
    oracle = build_oracle(problem, strategy)
    qc = QuantumCircuit(*oracle.qregs, name="G")
    qc.compose(oracle, inplace=True)
    qc.compose(diffuser(problem.num_variable_qubits), qubits=range(problem.num_variable_qubits), inplace=True)
    return qc


def build_grover_circuit(
    problem: ColoringProblem,
    iterations: int,
    strategy: Strategy = "xor",
    measure: bool = True,
) -> QuantumCircuit:
    """Full Grover search circuit: H^n, then ``iterations`` x (oracle, diffuser), then measure."""
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    layout = oracle_layout(problem, strategy)
    step = grover_iterate(problem, strategy)
    qc = QuantumCircuit(*step.qregs, name=f"grover[{strategy}, r={iterations}]")
    qc.h(layout.variables)
    for _ in range(iterations):
        qc.compose(step, inplace=True)
    if measure:
        creg = ClassicalRegister(len(layout.variables), "c")
        qc.add_register(creg)
        qc.measure(layout.variables, creg)
    return qc
