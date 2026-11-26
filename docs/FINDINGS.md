# What changed from the original coursework

This project began as the final assignment of a quantum-computing course
(Qubit by Qubit / The Coding School, 2023), written as a guided Jupyter notebook on
Qiskit 0.42. Rewriting it as a library meant testing every claim the notebook made.
Four problems came up; each one is fixed here and backed by a script or a test.

## 1. The oracle was not a phase oracle

The notebook put the output qubit into |−⟩ (`x` then `h`) **inside** the oracle and
never undid it. Grover applies the oracle once per iteration, so from the second
iteration onward the output qubit was no longer in |−⟩: the oracle stopped giving a
clean phase kickback and became entangled with the search register. On top of that,
`qiskit.algorithms.Grover` reflected about |0⟩ on *every* non-ancilla qubit of the
oracle, check and output qubits included, not only on the search register.

**Effect.** The success probability stopped following the
sin²((2r+1)θ) law. In the two-country example the notebook found "100% correct after
3 iterations". In fact, with M = N/2 no Grover schedule can beat the 50% of a random
guess. The 100% came from the broken oracle, not from amplification.

| Instance (k = 2) | r | theory | exact oracle (this repo) | course oracle |
|---|---:|---:|---:|---:|
| Two countries | 3 | 0.500 | 0.500 | **1.000** (artefact) |
| Path of 3 | 1 | 1.000 | 1.000 | 0.625 |
| Path of 4 | 1 | 0.781 | 0.781 | 0.453 |
| 2×3 grid | 4 | 0.999 | 0.999 | 0.865 |

**Fix.** Every oracle here is built as `compute → multi-controlled Z → compute⁻¹`.
It needs no output qubit, returns all work qubits to |0⟩, and is checked to be exact
on every basis state (`tests/test_oracles.py`). Reproduce with
`python scripts/reproduce_course_oracle.py`.

## 2. The classical verifier only checked the first edge

```python
for i in range(len(disagree_list)):
    if state[a] == state[b]:
        return False
    else:
        return True        # returns on the first iteration
```

Because `return` sat in both branches, only the first constraint was ever checked.
Some histograms therefore marked invalid colorings as "correct". Here
`ColoringProblem.is_valid` checks all edges, and unit tests compare its output with
the chromatic polynomial.

## 3. The bit order was reversed

Qiskit's measurement keys are little-endian (qubit 0 is the *rightmost* character),
but the notebook read `state[0]` as qubit 0. The symmetric examples hid the
problem. `ColoringProblem.decode/encode` handle the order explicitly, and a unit
test pins it down.

## 4. The complexity comparison was off

The notebook claimed Grover gives O(1.7272^(n/2)) against the classical
O(1.7272ⁿ) bound for 4-coloring. Grover over the direct encoding searches
N = 4ⁿ states, which takes O(√N) = O(2ⁿ) oracle queries. That is **slower** than the
classical algorithm. A speed-up over the best classical method needs amplitude
amplification on top of that method's search tree (e.g. quantum backtracking,
Montanaro 2018), not a search over all assignments. See the README's
"Honest assessment".

## Also corrected

* **The "faster" oracle was faster only in simulation.** The course's second oracle
  removed the ancillas, which cuts statevector memory. It replaced one Toffoli per
  edge with four 4-controlled X gates, though, so it compiles to **~6× more CNOTs**.
  The `xor` oracle introduced here keeps the low qubit count and the low gate count.
* **Non-power-of-two k.** The notebook only handled k ∈ {2, 4}. Here any k ≥ 2 works:
  bit patterns ≥ k are rejected by per-node validity flags.
* **API.** `Aer`, `QuantumInstance`, `qiskit.algorithms` and `QuantumCircuit.mct`
  have all been removed from current Qiskit. The code targets Qiskit ≥ 1.3 (tested on
  2.6).
