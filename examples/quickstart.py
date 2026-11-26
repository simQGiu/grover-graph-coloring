"""Minimal tour of the library. Run: python examples/quickstart.py"""

from grover_coloring import (
    ColoringProblem,
    compare_strategies,
    k_core_reduce,
    optimal_iterations,
    solve,
    solve_unknown,
)
from grover_coloring.resources import format_table

# 1. Define a problem: a 5-cycle with 3 colors (odd cycle -> needs 3 colors)
problem = ColoringProblem.from_string("0-1,1-2,2-3,3-4,4-0", num_colors=3)
print(problem)
print(f"search space N = {problem.search_space_size}, solutions M = {problem.count_solutions()}")
print(f"optimal iterations = {optimal_iterations(problem.search_space_size, problem.count_solutions())}\n")

# 2. Solve with a known iteration count (benchmark mode)
result = solve(problem, shots=2048, seed=1)
print(result.summary(), "\n")

# 3. Solve without knowing M (BBHT exponential search)
result = solve_unknown(problem, seed=1)
print(result.summary(), "\n")

# 4. Compare oracle constructions after compilation
print(format_table(compare_strategies(problem)), "\n")

# 5. Classical preprocessing: is a quantum search even needed?
wheel = ColoringProblem.from_string("0-1,0-2,0-3,0-4,1-2,2-3,3-4,4-1,4-5", num_colors=4)
reduction = k_core_reduce(wheel)
print("4-core empty -> solved classically:", reduction.lift(None) if reduction.core is None else reduction.core)
