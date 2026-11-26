"""Plotting helpers (require the ``viz`` extra: matplotlib + networkx)."""

from __future__ import annotations

from collections.abc import Sequence

from .problem import ColoringProblem

PALETTE = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"]
VALID = "#257de0"
INVALID = "#b8c2cc"


def plot_coloring(problem: ColoringProblem, colors: Sequence[int], ax=None, title: str | None = None, seed: int = 3):
    import matplotlib.pyplot as plt
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(range(problem.num_nodes))
    g.add_edges_from(problem.edges)
    ax = ax or plt.subplots(figsize=(4, 4))[1]
    pos = nx.spring_layout(g, seed=seed) if problem.edges else nx.circular_layout(g)
    nx.draw_networkx_edges(g, pos, ax=ax, width=1.6, edge_color="#7a8691")
    nx.draw_networkx_nodes(
        g, pos, ax=ax, node_size=620, edgecolors="white", linewidths=2,
        node_color=[PALETTE[c % len(PALETTE)] for c in colors],
    )
    nx.draw_networkx_labels(g, pos, ax=ax, labels={v: problem.label(v) for v in g.nodes},
                            font_color="white", font_size=9, font_weight="bold")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11)
    return ax


def plot_counts(problem: ColoringProblem, counts: dict[str, int], ax=None, top: int = 24, title: str | None = None):
    """Histogram of the most frequent outcomes, valid colorings highlighted."""
    import matplotlib.pyplot as plt

    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    total = sum(counts.values())
    ax = ax or plt.subplots(figsize=(max(5, 0.35 * len(items) + 2), 3.4))[1]
    labels = ["".join(map(str, problem.decode(k))) for k, _ in items]
    colors = [VALID if problem.is_valid_bitstring(k) else INVALID for k, _ in items]
    ax.bar(range(len(items)), [v / total for _, v in items], color=colors, width=0.75)
    ax.set_xticks(range(len(items)), labels, rotation=90, fontsize=8, family="monospace")
    ax.set_ylabel("probability")
    ax.set_xlabel("coloring (color of node 0, 1, 2, ...)")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11)
    return ax
