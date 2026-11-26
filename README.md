# Grover's Algorithm for Graph Coloring

[![CI](https://github.com/simQGiu/grover-graph-coloring/actions/workflows/ci.yml/badge.svg)](https://github.com/simQGiu/grover-graph-coloring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Qiskit](https://img.shields.io/badge/qiskit-1.3%2B%20%7C%202.x-6929C4)
![License](https://img.shields.io/badge/license-MIT-green)

A tested Qiskit library that solves **graph k-coloring** with Grover's algorithm,
for any graph and any k ≥ 2. It also turns **aircraft-to-flight scheduling** into a
coloring problem and solves it the same way.

The focus is on correctness and cost, not only on getting a histogram. Every oracle
is checked to be an exact phase oracle on every input. Three oracle constructions are
compared after compilation. Search works even when the number of solutions is
unknown (BBHT), and a classical preprocessing step decides whether a quantum search
is needed at all.

<p align="center"><img src="docs/images/schedule_solution.png" width="900" alt="Conflict graph of 6 flights colored with 4 aircraft, and the Grover output histogram"></p>

<p align="center"><sub>Six flights, four aircraft: a 23-qubit simulation, 7 Grover iterations, 99.7% of the 4,096 samples are valid assignments.</sub></p>

## Highlights

- **A new ancilla-free oracle with 3–7× fewer CNOTs.** It computes `v ⊕= u` in place
  and checks the result with a single small multi-controlled gate per edge. Against
  the two textbook constructions it keeps the minimum qubit count *and* the minimum
  CNOT count: 144 vs 928 CNOTs on K4 with k = 4, and 14 vs 26 qubits.
- **Exactness proven by tests, not by eyeballing histograms.** For each graph and each
  strategy, the oracle is verified on every basis state: the right phase, and every
  work qubit back in |0⟩. End-to-end simulations match sin²((2r+1)θ) to 10⁻⁹.
  94 tests, run by CI.
- **Bugs found and fixed in the original course solution.** These include an oracle
  that silently broke after the first iteration and a verifier that only checked one
  edge. Both are quantified in [`docs/FINDINGS.md`](docs/FINDINGS.md).
- **Search without knowing M.** The Boyer–Brassard–Høyer–Tapp exponential search
  needs no prior count of solutions; the measured query counts follow the
  √(N/M) law.
- **From timetables to graphs.** A flight list in JSON becomes a conflict graph
  automatically, with aircraft repositioning taken into account.
- **Any k, not only powers of two.** Unused bit patterns are rejected by per-node
  validity flags.

## Quickstart

```bash
git clone https://github.com/simQGiu/grover-graph-coloring
cd grover-graph-coloring
pip install -e ".[viz]"        # Python ≥ 3.10, Qiskit ≥ 1.3
```

**Command line**

```bash
# 3-color a 5-cycle
grover-coloring solve --edges "0-1,1-2,2-3,3-4,4-0" -k 3

# same, without telling the algorithm how many solutions exist
grover-coloring solve --edges "0-1,1-2,2-3,3-4,4-0" -k 3 --unknown

# compare the three oracle constructions after compilation
grover-coloring resources --edges "0-1,0-2,0-3,1-2,1-3,2-3" -k 4

# assign 4 aircraft to the flights in a timetable
grover-coloring schedule examples/flights.json
```

**Python**

```python
from grover_coloring import ColoringProblem, solve, solve_unknown

problem = ColoringProblem.from_string("0-1,1-2,2-0", num_colors=3)
result = solve(problem, shots=2048)   # iterations picked from the solution count
print(result.best, f"{result.success_rate:.1%}")   # e.g. [2, 0, 1] 100.0%

solve_unknown(problem).best           # BBHT: no knowledge of M required
```

More in [`examples/quickstart.py`](examples/quickstart.py).

## How it works

**Encoding.** Each node gets b = ⌈log₂ k⌉ qubits, which hold its color in binary,
least significant bit first. The search space has N = 2^(n·b) basis states, and the
marked states are the M proper colorings (M is the chromatic polynomial P(G, k)).

**Oracle.** Every strategy follows the same reversible pattern:

```
compute    one "edge OK" bit per edge (+ one "valid code" bit per node if k < 2^b)
phase      multi-controlled Z on all those bits      → (-1)^f(x)
uncompute  compute⁻¹                                 → all work qubits back to |0⟩
```

Using a multi-controlled Z instead of an output qubit in |−⟩ removes one qubit. More
importantly, the oracle has no state to carry over between iterations.

The strategies differ only in how they compute the "edge OK" bit for an edge (u, v):

| Strategy | Idea | Extra qubits per edge | Multi-controlled gates per edge |
|---|---|---:|---|
| `ancilla` (course #1) | ancilla_j = (u_j == v_j); edge = ¬AND (De Morgan) | 1 + b | one b-controlled X |
| `pattern` (course #2) | test u = v = c for every color c, then negate | 1 | **k** gates with 2b controls each |
| **`xor`** (this repo) | v ⊕= u with b CNOTs, edge = OR(v), then restore v | 1 | **one** b-controlled X |

**Diffuser and iteration count.** The diffuser is the standard inversion about the
mean, applied to the variable register only. With θ = arcsin √(M/N), the optimal
iteration count r maximizes sin²((2r+1)θ). When M ≥ N/2 no Grover schedule beats
random sampling, and the code returns r = 0.

**Unknown M: BBHT.** Each round runs a random number of iterations j ∈ [0, m) and
takes one shot, which is checked classically; m grows by a factor of 6/5 up to √N.
Expected cost: O(√(N/M)) queries.

**Classical preprocessing: k-core pruning.** A node with fewer than k neighbors can
always be colored last, so such nodes are peeled off repeatedly. Only what remains
(the k-core) needs a quantum search, and the peeled nodes are colored greedily
afterwards. Use `--prune` on the command line.

## Results

All numbers come from the scripts in [`scripts/`](scripts); the raw outputs are in
[`docs/results/`](docs/results).

### 1. The exact oracle follows the theory; the course oracle does not

<p align="center"><img src="docs/images/course_vs_exact.png" width="950" alt="Success probability vs iterations: theory, this repo's exact oracle, and the original course oracle"></p>

The blue points (this repo) sit exactly on the theoretical curve. The original
oracle (orange) drifts away from it after the first iteration. In the left panel,
its "100% after 3 iterations" is an artefact: with M = N/2 the theory caps every
schedule at 50%. Details in [`docs/FINDINGS.md`](docs/FINDINGS.md).

### 2. Oracle cost after compilation

Each oracle call is compiled to {CX, U} with no device topology, so the counts
measure the logic itself rather than qubit routing.

| Instance | Var. qubits | Total qubits (xor / pattern / ancilla) | CNOTs per oracle (xor / pattern / ancilla) |
|---|---:|---:|---:|
| Path P4, k=2 | 4 | **7** / 7 / 10 | **22** / 78 / 24 |
| Triangle K3, k=3 | 6 | **12** / 12 / 18 | **124** / 400 / 124 |
| Cycle C5, k=3 | 10 | **20** / 20 / 30 | **220** / 680 / 220 |
| Complete K4, k=4 | 8 | **14** / 14 / 26 | **144** / 928 / 148 |
| 4 flights, 4 aircraft | 8 | **13** / 13 / 23 | **116** / 772 / 120 |
| 6 flights, 4 aircraft | 12 | **23** / 23 / 45 | **284** / 1,708 / 288 |
| Petersen, k=3 | 20 | **45** / 45 / 75 | **600** / 1,980 / 600 |

<p align="center"><img src="docs/images/oracle_cost.png" width="900" alt="Bar charts of CNOT count and qubit count per oracle strategy"></p>

The course's "faster" oracle (`pattern`) was faster only in *simulation*: it dropped
the ancillas, and statevector memory is 2^qubits. On hardware it would be the most
expensive of the three, at 3–7× the CNOTs. `xor` gets the advantage of both. The
qubit count drives simulation time: on K4 one full Grover run takes **0.2 s** with
`xor` and **38 s** with `ancilla`, with the same 100% valid samples. One trade-off
remains: the ancilla oracle has a somewhat lower circuit *depth* (151 vs 236 on C5),
because its per-edge checks can run in parallel.

### 3. Query complexity

<p align="center"><img src="docs/images/query_scaling.png" width="620" alt="Log-log plot of expected queries vs N/M for classical sampling, BBHT and Grover with known M"></p>

Expected number of constraint checks before a valid coloring turns up. Random
sampling needs ~N/M checks; Grover needs ~√(N/M), with or without knowing M. The
hollow circles are BBHT runs on the actual circuits (150 seeds per point, simulated
with Aer). They match the ideal model.

### 4. Aircraft scheduling

[`examples/flights.json`](examples/flights.json) lists six flights, BOS→DCA (2 h) and
DCA→LAX (6 h), departing at 09:00, 12:00 and 15:00. Two flights conflict when no
single aircraft can fly both, even after an empty repositioning leg. The resulting
11-edge conflict graph is the one derived by hand in the course, and the solver
assigns 4 aircraft with 99.7% valid samples (figure at the top).

## Honest assessment

This is a study of how to build and cost Grover oracles, not a claim of quantum
advantage for graph coloring.

- **No asymptotic win on the direct encoding.** Grover over all 4ⁿ assignments
  needs O(√(4ⁿ)) = O(2ⁿ) queries. The best known classical exact algorithm for
  4-coloring runs in O(1.7272ⁿ), which is *faster*. Beating it would require
  amplitude amplification over the classical algorithm's search tree (quantum
  backtracking), not over raw assignments.
- **Small instances are classically trivial.** k-core pruning empties every
  benchmark instance except the Petersen graph, flight schedules included, in linear
  time. The quantum runs are there to study the method.
- **Noise-free simulation only.** Oracles of hundreds of CNOTs are well beyond what
  today's hardware can run without error correction. The cost table indicates what
  a fault-tolerant machine would need, not current feasibility.

## Project layout

```
src/grover_coloring/
  problem.py        ColoringProblem: encoding, decoding, classical validation, solution count
  oracles.py        the three exact phase-oracle strategies
  grover.py         diffuser, Grover iterate, circuit builder, iteration theory
  solver.py         solve (fixed r), solve_unknown (BBHT), exact statevector analysis
  preprocess.py     k-core pruning and lifting a core solution back to the full graph
  resources.py      compile-and-count resource estimates
  applications/     flight timetable -> conflict graph
  viz.py, cli.py
tests/              94 tests: exhaustive oracle checks, theory vs simulation, CLI
scripts/            benchmarks, course-oracle reproduction, figure generation
docs/               FINDINGS.md, figures, raw JSON results
```

## Reproducing the results

```bash
pip install -e ".[dev]"
pytest -q                                   # ~10 s
python scripts/reproduce_course_oracle.py   # course oracle vs exact oracle
python scripts/benchmark_oracles.py         # resource table + simulation timings
python scripts/make_figures.py              # all figures (~10 min, mostly BBHT sampling)
```

## Background and acknowledgements

**Author:** Giulia Andreasi Bassi

The project started as the final assignment of the *Qubit by Qubit* quantum
computing course by The Coding School (2023), as a guided notebook. This repository
is a complete rewrite: new architecture, a new oracle, testing, benchmarks and the
fixes documented in [`docs/FINDINGS.md`](docs/FINDINGS.md). The course material
itself is not included.

**References**

- L. K. Grover, *A fast quantum mechanical algorithm for database search*, STOC 1996.
- M. Boyer, G. Brassard, P. Høyer, A. Tapp, *Tight bounds on quantum searching*, Fortschritte der Physik 46, 1998.
- A. Montanaro, *Quantum-walk speedup of backtracking algorithms*, Theory of Computing 14, 2018.

## License

MIT © 2023–2026 Giulia Andreasi Bassi, see [LICENSE](LICENSE).
