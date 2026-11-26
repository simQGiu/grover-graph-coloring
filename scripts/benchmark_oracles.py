"""Compile every oracle strategy on a set of benchmark graphs and record its cost.

Writes docs/results/oracle_costs.json and prints a Markdown table.
Usage:  python scripts/benchmark_oracles.py
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from grover_coloring import STRATEGIES, ColoringProblem, oracle_cost
from grover_coloring.applications import load_flights, scheduling_problem

ROOT = Path(__file__).resolve().parents[1]


def benchmark_set() -> list[tuple[str, ColoringProblem]]:
    flights, _ = load_flights(ROOT / "examples" / "flights.json")
    return [
        ("Path P4, k=2", ColoringProblem.from_string("0-1,1-2,2-3", 2)),
        ("Triangle K3, k=3", ColoringProblem.from_string("0-1,1-2,2-0", 3)),
        ("Cycle C5, k=3", ColoringProblem.from_networkx(nx.cycle_graph(5), 3)),
        ("Complete K4, k=4", ColoringProblem.from_networkx(nx.complete_graph(4), 4)),
        ("4 flights, 4 aircraft", scheduling_problem(flights[:4], 4)),
        ("6 flights, 4 aircraft", scheduling_problem(flights, 4)),
        ("Petersen, k=3", ColoringProblem.from_networkx(nx.petersen_graph(), 3)),
    ]


def main() -> None:
    rows = []
    for name, problem in benchmark_set():
        costs = {s: oracle_cost(problem, s).as_dict() for s in STRATEGIES}
        rows.append({
            "instance": name,
            "nodes": problem.num_nodes,
            "edges": len(problem.edges),
            "k": problem.num_colors,
            "variable_qubits": problem.num_variable_qubits,
            "costs": costs,
        })
        print(f"done: {name}", flush=True)

    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_costs.json").write_text(json.dumps(rows, indent=2))

    print("\n| Instance | Var. qubits | Total qubits (xor / pattern / ancilla) | CX per oracle (xor / pattern / ancilla) |")
    print("|---|---:|---:|---:|")
    for r in rows:
        c = r["costs"]
        print(f"| {r['instance']} | {r['variable_qubits']} | "
              f"**{c['xor']['qubits']}** / {c['pattern']['qubits']} / {c['ancilla']['qubits']} | "
              f"**{c['xor']['cx']:,}** / {c['pattern']['cx']:,} / {c['ancilla']['cx']:,} |")

    print("\nSimulation wall time (AerSimulator, statevector, optimal r, 256 shots):")
    import time

    from grover_coloring import build_grover_circuit, optimal_iterations
    from grover_coloring.solver import run_counts
    timing = []
    for name, problem in benchmark_set():
        if name not in ("Complete K4, k=4", "4 flights, 4 aircraft"):
            continue
        r = optimal_iterations(problem.search_space_size, problem.count_solutions())
        entry = {"instance": name, "iterations": r, "seconds": {}}
        for s in STRATEGIES:
            qc = build_grover_circuit(problem, r, s)
            t0 = time.perf_counter()
            counts = run_counts(qc, 256, seed=1)
            entry["seconds"][s] = round(time.perf_counter() - t0, 2)
            valid = sum(v for k_, v in counts.items() if problem.is_valid_bitstring(k_)) / 256
            entry.setdefault("valid_fraction", {})[s] = valid
        timing.append(entry)
        print(" ", entry)
    (out / "simulation_times.json").write_text(json.dumps(timing, indent=2))

if __name__ == "__main__":
    main()
