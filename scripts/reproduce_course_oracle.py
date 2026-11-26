"""Quantify the effect of the original course oracle vs an exact phase oracle.

The course notebook prepared the output qubit in |-> *inside* the oracle and never
restored it, and Qiskit's Grover reflected about |0> on every non-ancilla qubit
(including the check and output qubits). Here both constructions are simulated
exactly and compared with sin^2((2r+1)theta).

Writes docs/results/course_vs_exact.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from qiskit import QuantumCircuit
from qiskit.circuit.library import grover_operator
from qiskit.quantum_info import Statevector

from grover_coloring import ColoringProblem, exact_success_probability, success_probability

ROOT = Path(__file__).resolve().parents[1]


def course_oracle(problem: ColoringProblem) -> QuantumCircuit:
    """Faithful port of the 2-color oracle from the course (Qiskit 0.4x semantics)."""
    n, m = problem.num_nodes, len(problem.edges)
    out = n + m
    qc = QuantumCircuit(n + m + 1)
    qc.x(out)
    qc.h(out)  # |-> prepared inside the oracle and never undone
    for i, (a, b) in enumerate(problem.edges):
        qc.cx(a, n + i)
        qc.cx(b, n + i)
    qc.mcx(list(range(n, n + m)), out)
    for i, (a, b) in enumerate(problem.edges):
        qc.cx(a, n + i)
        qc.cx(b, n + i)
    return qc


def course_success(problem: ColoringProblem, r: int) -> float:
    n = problem.num_nodes
    oracle = course_oracle(problem)
    prep = QuantumCircuit(n)
    prep.h(range(n))
    # as in qiskit.algorithms.Grover: reflection on all non-ancilla qubits of the oracle
    G = grover_operator(oracle, state_preparation=prep)
    qc = QuantumCircuit(oracle.num_qubits)
    qc.compose(prep, range(n), inplace=True)
    for _ in range(r):
        qc.compose(G, inplace=True)
    probs = Statevector(qc).probabilities_dict(qargs=list(range(n)))
    return sum(p for bits, p in probs.items() if problem.is_valid_bitstring(bits))


CASES = {
    "Two countries, k=2": "0-1",
    "Path of 3, k=2": "0-1,1-2",
    "Path of 4, k=2": "0-1,1-2,2-3",
    "2x3 grid, k=2": "0-1,0-3,1-2,1-4,2-5,3-4,4-5",
}


def main() -> None:
    rows = []
    for name, spec in CASES.items():
        p = ColoringProblem.from_string(spec, 2)
        N, M = p.search_space_size, p.count_solutions()
        for r in range(7):
            rows.append({
                "instance": name, "N": N, "M": M, "r": r,
                "theory": success_probability(N, M, r),
                "exact_oracle": exact_success_probability(p, r),
                "course_oracle": course_success(p, r),
            })
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "course_vs_exact.json").write_text(json.dumps(rows, indent=2))
    print(f"{'instance':<20} r  theory  exact  course")
    for row in rows:
        print(f"{row['instance']:<20} {row['r']}  {row['theory']:.3f}   {row['exact_oracle']:.3f}  {row['course_oracle']:.3f}")


if __name__ == "__main__":
    main()
