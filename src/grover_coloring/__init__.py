"""Grover's algorithm for graph k-coloring, with exact phase oracles and resource analysis."""

from .grover import build_grover_circuit, diffuser, optimal_iterations, success_probability
from .oracles import STRATEGIES, build_oracle
from .preprocess import k_core_reduce
from .problem import ColoringProblem
from .resources import compare_strategies, oracle_cost
from .solver import SolveResult, exact_success_probability, solve, solve_unknown

__version__ = "1.0.0"

__all__ = [
    "STRATEGIES",
    "ColoringProblem",
    "SolveResult",
    "build_grover_circuit",
    "build_oracle",
    "compare_strategies",
    "diffuser",
    "exact_success_probability",
    "k_core_reduce",
    "optimal_iterations",
    "oracle_cost",
    "solve",
    "solve_unknown",
    "success_probability",
]
