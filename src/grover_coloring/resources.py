"""Resource estimation: what each oracle strategy costs after compilation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from qiskit import transpile

from .oracles import STRATEGIES, Strategy, build_oracle
from .problem import ColoringProblem

BASIS = ["cx", "u"]


@dataclass(frozen=True)
class OracleCost:
    strategy: str
    qubits: int
    cx: int
    single_qubit: int
    depth: int

    def as_dict(self) -> dict:
        return asdict(self)


def oracle_cost(problem: ColoringProblem, strategy: Strategy = "xor", optimization_level: int = 1) -> OracleCost:
    """Compile one oracle call to {CX, U} and count gates.

    Compilation is all-to-all (no device coupling map), so the numbers isolate
    the cost of the logic itself rather than of qubit routing.
    """
    oracle = build_oracle(problem, strategy)
    compiled = transpile(oracle, basis_gates=BASIS, optimization_level=optimization_level, seed_transpiler=7)
    ops = compiled.count_ops()
    return OracleCost(
        strategy=strategy,
        qubits=compiled.num_qubits,
        cx=int(ops.get("cx", 0)),
        single_qubit=int(ops.get("u", 0)),
        depth=compiled.depth(),
    )


def compare_strategies(problem: ColoringProblem, strategies=STRATEGIES) -> list[OracleCost]:
    return [oracle_cost(problem, s) for s in strategies]


def format_table(costs: list[OracleCost]) -> str:
    header = f"{'strategy':<9} {'qubits':>6} {'CX':>8} {'1q':>8} {'depth':>8}"
    rows = [header, "-" * len(header)]
    for c in costs:
        rows.append(f"{c.strategy:<9} {c.qubits:>6} {c.cx:>8} {c.single_qubit:>8} {c.depth:>8}")
    return "\n".join(rows)
