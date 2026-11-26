"""The oracle must be an exact phase oracle: O|x>|0> = (-1)^f(x) |x>|0> for every x."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from grover_coloring import STRATEGIES, ColoringProblem, build_oracle
from grover_coloring.oracles import build_compute_circuit, oracle_layout

CASES = [
    ("0-1", 2),
    ("0-1,1-2", 2),
    ("0-1,1-2,2-0", 2),        # no solutions
    ("0-1,1-2,2-0", 3),        # k not a power of two
    ("0-1,2-3", 4),
    ("0-1,1-2,2-0", 4),
    ("0-1,0-2,0-3,1-2,1-3,2-3", 4),
    ("0-1", 5),                 # 3 bits per node, 3 invalid codes
]


def expected_state(problem: ColoringProblem, total_qubits: int) -> np.ndarray:
    nv = problem.num_variable_qubits
    amp = np.zeros(2**total_qubits, dtype=complex)
    for x in range(2**nv):
        bits = format(x, f"0{nv}b")
        amp[x] = (-1 if problem.is_valid_bitstring(bits) else 1) / np.sqrt(2**nv)
    return amp


def run_classically(circuit: QuantumCircuit, bits: list[int]) -> list[int]:
    """Evaluate a circuit made only of X / CX / MCX gates on a basis state."""
    bits = list(bits)
    for inst in circuit.data:
        qs = [circuit.find_bit(q).index for q in inst.qubits]
        name = inst.operation.name
        if name == "x":
            bits[qs[0]] ^= 1
        elif name in ("cx", "ccx", "mcx") or name.startswith("mcx"):
            *controls, target = qs
            if all(bits[c] for c in controls):
                bits[target] ^= 1
        else:
            raise AssertionError(f"unexpected gate {name} in a classical compute block")
    return bits


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("spec,k", CASES)
def test_compute_block_flags_every_input_correctly(spec, k, strategy):
    """Exhaustive classical check: the AND of the flag bits equals f(x) for every x."""
    problem = ColoringProblem.from_string(spec, k)
    compute = build_compute_circuit(problem, strategy)
    layout = oracle_layout(problem, strategy)
    nv = problem.num_variable_qubits
    flags = layout.edge_checks + layout.validity_checks
    for x in range(2**nv):
        state = [(x >> q) & 1 for q in range(nv)] + [0] * len(layout.work)
        out = run_classically(compute, state)
        assert out[:nv] == state[:nv], "variable register must not be modified"
        bitstring = format(x, f"0{nv}b")
        assert all(out[f] for f in flags) == problem.is_valid_bitstring(bitstring)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("spec,k", CASES)
def test_oracle_is_exact_phase_oracle(spec, k, strategy):
    problem = ColoringProblem.from_string(spec, k)
    oracle = build_oracle(problem, strategy)
    layout = oracle_layout(problem, strategy)
    assert oracle.num_qubits == layout.num_qubits
    if oracle.num_qubits > 20:
        pytest.skip("statevector too large; covered by the exhaustive classical test")

    qc = QuantumCircuit(oracle.num_qubits)
    qc.h(layout.variables)
    qc.compose(oracle, inplace=True)
    got = Statevector(qc).data
    want = expected_state(problem, oracle.num_qubits)
    # A uniform superposition fixes every diagonal phase, and equality of the full
    # state also proves every work qubit is back in |0> (no garbage left behind).
    assert np.allclose(got, want, atol=1e-9)


def test_ancilla_strategy_uses_more_qubits():
    p = ColoringProblem.from_string("0-1,1-2,2-0", 4)
    n_xor = build_oracle(p, "xor").num_qubits
    n_anc = build_oracle(p, "ancilla").num_qubits
    assert n_anc == n_xor + len(p.edges) * p.bits_per_node


def test_unknown_strategy():
    with pytest.raises(ValueError):
        build_oracle(ColoringProblem.from_string("0-1", 2), "magic")
