"""High-level solvers: run Grover on a simulator and turn counts into colorings."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

from qiskit import transpile
from qiskit.quantum_info import Statevector

from .grover import build_grover_circuit, optimal_iterations
from .oracles import Strategy, oracle_layout
from .problem import ColoringProblem


def _default_backend(seed: int | None = None):
    from qiskit_aer import AerSimulator

    return AerSimulator(seed_simulator=seed)


@dataclass
class SolveResult:
    problem: ColoringProblem
    iterations: int
    strategy: str
    shots: int
    counts: dict[str, int]
    oracle_calls: int = 0
    notes: list[str] = field(default_factory=list)
    mode: str = "fixed"  # "fixed": many shots at one r ; "bbht": one shot per search round

    @property
    def valid_counts(self) -> dict[str, int]:
        return {k: v for k, v in self.counts.items() if self.problem.is_valid_bitstring(k)}

    @property
    def success_rate(self) -> float:
        return sum(self.valid_counts.values()) / max(1, sum(self.counts.values()))

    @property
    def best(self) -> list[int] | None:
        """Most frequent *valid* coloring (verified classically), or ``None``."""
        valid = self.valid_counts
        if not valid:
            return None
        return self.problem.decode(max(valid, key=valid.get))

    def summary(self) -> str:
        best = self.best
        if self.mode == "bbht":
            lines = [
                str(self.problem),
                (f"strategy={self.strategy}  mode=BBHT (M unknown)  rounds={self.shots}  "
                 f"total oracle calls={self.oracle_calls}"),
                f"solution: {best if best is not None else 'none found'}",
            ]
        else:
            lines = [
                str(self.problem),
                f"strategy={self.strategy}  iterations={self.iterations}  shots={self.shots}",
                f"valid samples: {self.success_rate:.1%}",
                f"best coloring: {best if best is not None else 'none found'}",
            ]
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def run_counts(circuit, shots: int, backend=None, seed: int | None = None) -> dict[str, int]:
    backend = backend or _default_backend(seed)
    compiled = transpile(circuit, backend, optimization_level=1, seed_transpiler=seed)
    run_options = {"shots": shots}
    if seed is not None:
        # Seed every run separately: reusing one simulator seed across runs would
        # replay the same random draws and correlate repeated 1-shot experiments.
        run_options["seed_simulator"] = seed
    return dict(backend.run(compiled, **run_options).result().get_counts())


# --------------------------------------------------------------------------- known M
def solve(
    problem: ColoringProblem,
    iterations: int | None = None,
    strategy: Strategy = "xor",
    shots: int = 1024,
    backend=None,
    seed: int | None = None,
) -> SolveResult:
    """Run Grover with a fixed number of iterations.

    If ``iterations`` is ``None`` the optimal count is derived from the number of
    solutions M, which is computed classically by brute force. That is fine for
    benchmarking small instances, but it presupposes the answer; use
    :func:`solve_unknown` for the honest setting where M is not known.
    """
    notes = []
    if iterations is None:
        m = problem.count_solutions()
        iterations = optimal_iterations(problem.search_space_size, m)
        notes.append(f"iterations chosen from classically counted M={m} (benchmark mode)")
        if m == 0:
            notes.append("instance is over-constrained: no proper coloring exists")
    qc = build_grover_circuit(problem, iterations, strategy)
    counts = run_counts(qc, shots, backend, seed)
    return SolveResult(problem, iterations, strategy, shots, counts, oracle_calls=iterations * shots, notes=notes)


# --------------------------------------------------------------------------- unknown M
def solve_unknown(
    problem: ColoringProblem,
    strategy: Strategy = "xor",
    backend=None,
    seed: int | None = None,
    max_rounds: int = 64,
    growth: float = 6 / 5,
) -> SolveResult:
    """Boyer–Brassard–Høyer–Tapp exponential search: no knowledge of M required.

    Each round picks a random iteration count ``j`` in ``[0, m)``, runs one shot
    and checks the outcome classically. ``m`` grows geometrically up to sqrt(N).
    Expected oracle calls: O(sqrt(N / M)) when a solution exists.
    """
    rng = random.Random(seed)
    backend = backend or _default_backend(seed)
    n_states = problem.search_space_size
    m = 1.0
    calls = 0
    history: Counter[str] = Counter()
    for round_ in range(1, max_rounds + 1):
        j = rng.randrange(max(1, int(m)))
        qc = build_grover_circuit(problem, j, strategy)
        counts = run_counts(qc, 1, backend, rng.randrange(2**31))
        outcome = next(iter(counts))
        history[outcome] += 1
        calls += j
        if problem.is_valid_bitstring(outcome):
            return SolveResult(
                problem, j, strategy, round_, dict(history), oracle_calls=calls, mode="bbht",
            )
        m = min(growth * m, math.sqrt(n_states))
    return SolveResult(
        problem, 0, strategy, max_rounds, dict(history), oracle_calls=calls, mode="bbht",
        notes=[f"no solution after {max_rounds} rounds: the instance is probably not {problem.num_colors}-colorable"],
    )


# --------------------------------------------------------------------------- exact analysis
def exact_success_probability(problem: ColoringProblem, iterations: int, strategy: Strategy = "xor") -> float:
    """Noise-free probability of sampling a valid coloring, from the full statevector.

    Simulates every qubit (variables + work), so it doubles as an end-to-end check
    of the oracle. Practical up to ~20 qubits.
    """
    qc = build_grover_circuit(problem, iterations, strategy, measure=False)
    layout = oracle_layout(problem, strategy)
    probs = Statevector(qc).probabilities_dict(qargs=layout.variables)
    return sum(p for bits, p in probs.items() if problem.is_valid_bitstring(bits))
