import pytest

from grover_coloring import (
    ColoringProblem,
    exact_success_probability,
    k_core_reduce,
    optimal_iterations,
    solve,
    solve_unknown,
    success_probability,
)


def test_theory_basics():
    assert success_probability(16, 1, 0) == pytest.approx(1 / 16)
    assert optimal_iterations(16, 1) == 3
    assert optimal_iterations(4, 1) == 1 and success_probability(4, 1, 1) == pytest.approx(1.0)
    # M >= N/2: nothing to gain, Grover cannot beat a random sample
    assert optimal_iterations(4, 2) == 0
    assert all(success_probability(4, 2, r) == pytest.approx(0.5) for r in range(5))
    assert optimal_iterations(16, 0) == 0


@pytest.mark.parametrize(
    "spec,k",
    [("0-1,1-2", 2), ("0-1,1-2,2-3", 2), ("0-1,1-2,2-0", 3), ("0-1,0-2,1-2,1-3,2-3", 3)],
)
@pytest.mark.parametrize("r", [0, 1, 2, 3])
def test_simulation_matches_theory(spec, k, r):
    """End-to-end: full circuit (all work qubits simulated) follows sin^2((2r+1)theta)."""
    p = ColoringProblem.from_string(spec, k)
    expected = success_probability(p.search_space_size, p.count_solutions(), r)
    assert exact_success_probability(p, r) == pytest.approx(expected, abs=1e-9)


def test_overconstrained_instance_never_amplifies():
    triangle = ColoringProblem.from_string("0-1,1-2,2-0", 2)
    assert triangle.count_solutions() == 0
    for r in range(4):
        assert exact_success_probability(triangle, r) == pytest.approx(0.0, abs=1e-12)


def test_solve_on_simulator_finds_valid_coloring():
    p = ColoringProblem.from_string("0-1,1-2,2-0", 3)
    result = solve(p, shots=512, seed=11)
    assert result.iterations == 2
    assert result.success_rate > 0.95
    assert p.is_valid(result.best)


def test_bbht_without_knowing_m():
    p = ColoringProblem.from_string("0-1,1-2,2-3,3-4", 2)  # path of 5: M = 2, N = 32
    result = solve_unknown(p, seed=5)
    assert result.best is not None and p.is_valid(result.best)


def test_k_core_reduction_and_lift():
    # K4 plus a pendant node: with k = 4 the pendant (and then everything) peels away
    p = ColoringProblem.from_string("0-1,0-2,0-3,1-2,1-3,2-3,3-4", 4)
    red = k_core_reduce(p)
    assert red.core is None
    assert p.is_valid(red.lift(None))

    # with k = 3 only the pendant node is removed; the K4 core remains (and is not 3-colorable)
    red3 = k_core_reduce(ColoringProblem.from_string("0-1,0-2,0-3,1-2,1-3,2-3,3-4", 3))
    assert red3.core_nodes == (0, 1, 2, 3) and red3.removal_order == (4,)


def test_lift_extends_a_core_solution():
    # 4-cycle plus a pendant node, k = 2: the pendant is removed, the cycle stays as the core
    p = ColoringProblem.from_string("0-1,1-2,2-3,3-0,0-4", 2)
    red = k_core_reduce(p)
    assert red.core is not None and set(red.core_nodes) == {0, 1, 2, 3}
    assert red.qubits_saved == 1
    for core_solution in red.core.solutions():
        assert p.is_valid(red.lift(core_solution))


def test_repeated_single_shots_are_independent():
    """Regression: one shared simulator seed made every 1-shot run return the same sample."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    from grover_coloring.solver import run_counts

    qc = QuantumCircuit(4, 4)
    qc.h(range(4))
    qc.measure(range(4), range(4))
    backend = AerSimulator(seed_simulator=123)
    outcomes = {next(iter(run_counts(qc, 1, backend, seed))) for seed in range(40)}
    assert len(outcomes) > 8
