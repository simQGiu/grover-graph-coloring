"""Command-line interface: ``grover-coloring {solve,resources,schedule}``."""

from __future__ import annotations

import argparse
import sys

from .oracles import STRATEGIES
from .preprocess import k_core_reduce
from .problem import ColoringProblem
from .resources import compare_strategies, format_table
from .solver import solve, solve_unknown


def _solve_and_report(problem: ColoringProblem, args) -> list[int] | None:
    reduction = k_core_reduce(problem) if args.prune else None
    target = problem
    if reduction is not None:
        if reduction.core is None:
            colors = reduction.lift(None)
            print(f"k-core is empty: solved classically, no qubits needed -> {colors}")
            return colors
        target = reduction.core
        print(f"k-core pruning removed {len(reduction.removal_order)} node(s), "
              f"saving {reduction.qubits_saved} variable qubits")

    if args.unknown:
        result = solve_unknown(target, strategy=args.strategy, seed=args.seed)
    else:
        result = solve(target, iterations=args.iterations, strategy=args.strategy, shots=args.shots, seed=args.seed)
    print(result.summary())
    colors = result.best
    if colors is not None and reduction is not None:
        colors = reduction.lift(colors)
        print(f"lifted to full graph: {colors}")
    if colors is not None:
        assert problem.is_valid(colors)
    return colors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grover-coloring", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_graph_args(p):
        p.add_argument("--edges", required=True, help='edge list, e.g. "0-1,1-2,2-0"')
        p.add_argument("--colors", "-k", type=int, required=True)
        p.add_argument("--nodes", type=int, default=None, help="number of nodes (default: inferred)")

    def add_run_args(p):
        p.add_argument("--strategy", choices=STRATEGIES, default="xor")
        p.add_argument("--shots", type=int, default=1024)
        p.add_argument("--iterations", "-r", type=int, default=None)
        p.add_argument("--unknown", action="store_true", help="BBHT search, no knowledge of M")
        p.add_argument("--prune", action="store_true", help="classical k-core reduction first")
        p.add_argument("--seed", type=int, default=None)

    p_solve = sub.add_parser("solve", help="find a k-coloring with Grover")
    add_graph_args(p_solve)
    add_run_args(p_solve)

    p_res = sub.add_parser("resources", help="compare oracle strategies after compilation")
    add_graph_args(p_res)

    p_sched = sub.add_parser("schedule", help="assign aircraft to flights from a JSON timetable")
    p_sched.add_argument("file")
    p_sched.add_argument("--aircraft", type=int, default=None)
    add_run_args(p_sched)

    args = parser.parse_args(argv)

    if args.cmd == "solve":
        problem = ColoringProblem.from_string(args.edges, args.colors, args.nodes)
        return 0 if _solve_and_report(problem, args) is not None else 1

    if args.cmd == "resources":
        problem = ColoringProblem.from_string(args.edges, args.colors, args.nodes)
        print(problem)
        print(format_table(compare_strategies(problem)))
        return 0

    if args.cmd == "schedule":
        from .applications.scheduling import format_assignment, load_flights, scheduling_problem

        flights, meta = load_flights(args.file)
        k = args.aircraft or meta.get("aircraft", 4)
        problem = scheduling_problem(flights, k, meta.get("turnaround", 0.0))
        print(f"{len(flights)} flights, {len(problem.edges)} conflicts, {k} aircraft")
        colors = _solve_and_report(problem, args)
        if colors is None:
            return 1
        print(format_assignment(flights, colors))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
