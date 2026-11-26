"""Generate every figure in docs/images from the JSON results + fresh simulations.

Run after benchmark_oracles.py and reproduce_course_oracle.py:
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from grover_coloring import ColoringProblem, solve, solve_unknown
from grover_coloring.applications import load_flights, scheduling_problem
from grover_coloring.grover import optimal_iterations, success_probability
from grover_coloring.viz import plot_coloring, plot_counts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
IMAGES = ROOT / "docs" / "images"

# Validated categorical slots 1-3 (pass all-pairs CVD checks) + text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK_2, "axes.edgecolor": "#bdbdbd", "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def fig_course_vs_exact() -> None:
    rows = json.loads((RESULTS / "course_vs_exact.json").read_text())
    names = list(dict.fromkeys(r["instance"] for r in rows))
    fig, axes = plt.subplots(1, len(names), figsize=(12, 3.1), sharey=True)
    for ax, name in zip(axes, names):
        sub = [r for r in rows if r["instance"] == name]
        N, M = sub[0]["N"], sub[0]["M"]
        rr = np.linspace(0, max(r["r"] for r in sub), 200)
        theta = math.asin(math.sqrt(M / N))
        ax.plot(rr, np.sin((2 * rr + 1) * theta) ** 2, color=INK_2, lw=1, ls=":", label="theory sin²((2r+1)θ)")
        rs = [r["r"] for r in sub]
        ax.plot(rs, [r["course_oracle"] for r in sub], color=ORANGE, lw=2, marker="s", ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label="original course oracle")
        ax.plot(rs, [r["exact_oracle"] for r in sub], color=BLUE, lw=0, marker="o", ms=8,
                markeredgecolor="white", markeredgewidth=1.5, label="this repo (exact phase oracle)")
        ax.set_title(f"{name}\nN={N}, M={M}", fontsize=10)
        ax.set_xlabel("Grover iterations r")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(rs)
    axes[0].set_ylabel("P(valid coloring)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(IMAGES / "course_vs_exact.png")
    plt.close(fig)


def fig_oracle_cost() -> None:
    rows = json.loads((RESULTS / "oracle_costs.json").read_text())
    names = [r["instance"] for r in rows][::-1]
    rows = rows[::-1]
    y = np.arange(len(rows))
    h = 0.26
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, (strategy, color, label) in enumerate([
        ("xor", BLUE, "xor (this repo)"), ("pattern", ORANGE, "pattern (course #2)"), ("ancilla", AQUA, "ancilla (course #1)"),
    ]):
        off = (1 - i) * h
        ax1.barh(y + off, [r["costs"][strategy]["cx"] for r in rows], height=h - 0.03, color=color, label=label)
        ax2.barh(y + off, [r["costs"][strategy]["qubits"] for r in rows], height=h - 0.03, color=color)
    ax1.set_yticks(y, names)
    ax1.set_xlabel("CNOT gates per oracle call (compiled to {CX, U})")
    ax2.set_xlabel("qubits")
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    fig.legend(*ax1.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Oracle cost: xor has both the fewest CNOTs and the fewest qubits", x=0.5, y=1.08, fontsize=11)
    fig.savefig(IMAGES / "oracle_cost.png")
    plt.close(fig)


def bbht_ideal(N: int, M: int, rng: np.random.Generator, trials: int = 4000) -> float:
    """Mean queries (Grover oracle calls + 1 classical check per shot) of BBHT, ideal model."""
    theta = math.asin(math.sqrt(M / N))
    total = 0
    for _ in range(trials):
        m, cost = 1.0, 0
        while True:
            j = int(rng.integers(0, max(1, int(m))))
            cost += j + 1
            if rng.random() < math.sin((2 * j + 1) * theta) ** 2:
                break
            m = min(1.2 * m, math.sqrt(N))
        total += cost
    return total / trials


def fig_bbht_scaling() -> None:
    rng = np.random.default_rng(0)
    ratios, classical, bbht, known = [], [], [], []
    for n in range(2, 21):
        N, M = 2**n, 2
        ratios.append(N / M)
        classical.append(N / M)  # expected random guesses until a hit
        bbht.append(bbht_ideal(N, M, rng))
        r = optimal_iterations(N, M)
        known.append((r + 1) / success_probability(N, M, r))

    # BBHT on the actual circuits (path graphs, k=2: M=2, N=2^n), simulated with Aer
    circ_x, circ_y = [], []
    for n in range(3, 10):
        p = ColoringProblem.from_string(",".join(f"{i}-{i + 1}" for i in range(n - 1)), 2)
        costs = []
        for seed in range(150):
            res = solve_unknown(p, seed=seed)
            costs.append(res.oracle_calls + res.shots)  # shots == rounds == classical checks
        circ_x.append(p.search_space_size / 2)
        circ_y.append(float(np.mean(costs)))

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.loglog(ratios, classical, color=ORANGE, lw=2, label="classical random sampling  ~ N/M")
    ax.loglog(ratios, bbht, color=BLUE, lw=2, label="BBHT, M unknown (ideal model)")
    ax.loglog(circ_x, circ_y, color=BLUE, lw=0, marker="o", ms=8, markerfacecolor="white",
              markeredgewidth=2, label="BBHT on simulated circuits (path graphs)")
    ax.loglog(ratios, known, color=AQUA, lw=2, ls="--", label="Grover with M known")
    ax.set_xlabel("N / M  (search space / number of colorings)")
    ax.set_ylabel("expected queries to the constraint check")
    ax.set_title("Quadratic speed-up in query complexity", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(which="minor", visible=False)
    fig.savefig(IMAGES / "query_scaling.png")
    plt.close(fig)
    (RESULTS / "query_scaling.json").write_text(json.dumps(
        {"ratio": ratios, "classical": classical, "bbht_ideal": bbht, "known_m": known,
         "circuit_ratio": circ_x, "circuit_bbht": circ_y}, indent=2))


def fig_schedule() -> None:
    flights, meta = load_flights(ROOT / "examples" / "flights.json")
    problem = scheduling_problem(flights, meta["aircraft"])
    result = solve(problem, shots=4096, seed=2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 2.4]})
    plot_coloring(problem, result.best, ax=ax1, title="Conflict graph, colored = aircraft")
    plot_counts(problem, result.counts, ax=ax2, top=30,
                title=f"6 flights, 4 aircraft: {problem.num_variable_qubits} variable qubits, "
                      f"r={result.iterations}, {result.success_rate:.1%} valid samples")
    fig.savefig(IMAGES / "schedule_solution.png")
    plt.close(fig)
    (RESULTS / "schedule_run.json").write_text(json.dumps(
        {"iterations": result.iterations, "shots": result.shots, "success_rate": result.success_rate,
         "best": result.best}, indent=2))


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    import sys

    selected = set(sys.argv[1:])
    for fn in (fig_course_vs_exact, fig_oracle_cost, fig_bbht_scaling, fig_schedule):
        if selected and fn.__name__ not in selected:
            continue
        fn()
        print("wrote", fn.__name__, flush=True)
