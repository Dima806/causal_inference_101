"""Shared plotting + output helpers.

Static matplotlib figures for the notebooks and the article, in one consistent,
colorblind-safe style (a validated categorical palette; color always backed by
position, a direct label, or a legend, never carried by hue alone). Also the
canonical places to persist outputs: ``save_fig`` writes a PNG to
``outputs/figures`` and ``save_json`` writes numbers/text to ``outputs/data``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .config import DATA_DIR, FIGURE_DIR, ensure_output_dirs

if TYPE_CHECKING:  # avoid import cycles at runtime
    from matplotlib.figure import Figure

    from .estimators.base import EstimateResult
    from .scm.graph import CausalGraph
    from .scm.simulate import Dataset

# --- palette (validated light-surface values from the data-viz reference) ----
BLUE = "#257de0"  # treatment / "the fix"
ORANGE = "#f47230"  # control / comparison
AQUA = "#00b894"
YELLOW = "#f2a600"  # confounder
MAGENTA = "#ee7fac"
GREEN = "#008a17"
VIOLET = "#6a4ce2"  # mediator
RED = "#ec4647"  # the biased / wrong answer
TRUTH_GREEN = "#0aac23"  # planted-truth reference line (status good)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

ROLE_COLORS = {
    "treatment": BLUE,
    "outcome": ORANGE,
    "confounder": YELLOW,
    "collider": RED,
    "mediator": VIOLET,
    "other": INK2,
}


def apply_style() -> None:
    """Set readable, consistent rcParams (large fonts, recessive chrome)."""
    mpl.rcParams.update(
        {
            "figure.figsize": (7.4, 4.7),
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "font.size": 12.5,
            "font.family": "sans-serif",
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.labelsize": 12.5,
            "axes.labelcolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "legend.fontsize": 11,
            "legend.frameon": False,
            "text.color": INK,
        }
    )


apply_style()


# --- output helpers ----------------------------------------------------------
def save_fig(fig: Figure, name: str) -> Path:
    """Save ``fig`` as ``outputs/figures/<name>.png`` and return the path."""
    ensure_output_dirs()
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer | np.floating):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(data: Any, name: str) -> Path:
    """Save ``data`` as ``outputs/data/<name>.json`` and return the path."""
    ensure_output_dirs()
    path = DATA_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(data), fh, indent=2)
    return path


def save_outputs(fig: Figure, name: str, data: Any = None) -> Figure:
    """Save a figure (PNG) and, if given, its backing numbers (JSON)."""
    save_fig(fig, name)
    if data is not None:
        save_json(data, name)
    return fig


# --- plots -------------------------------------------------------------------
def plot_dag(
    graph: CausalGraph,
    title: str | None = None,
    annotate: str | None = None,
    highlight_edges: set[tuple[str, str]] | None = None,
) -> Figure:
    """Draw the causal DAG, nodes colored by their role relative to (T, Y).

    ``highlight_edges`` are drawn in red (e.g. the edges of a backdoor path).
    """
    from .graphs.backdoor import classify

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    pos = graph.positions or nx.spring_layout(graph.g, seed=0)
    roles = {n: classify(graph, n) for n in graph.nodes}
    colors = [ROLE_COLORS.get(roles[n], INK2) for n in graph.nodes]

    node_size = 1900
    hl = {tuple(e) for e in (highlight_edges or set())}
    regular = [e for e in graph.g.edges if tuple(e) not in hl]
    flagged = [e for e in graph.g.edges if tuple(e) in hl]
    for edgelist, color, width in ((regular, INK2, 2.0), (flagged, RED, 3.0)):
        if not edgelist:
            continue
        nx.draw_networkx_edges(
            graph.g,
            pos,
            edgelist=edgelist,
            ax=ax,
            arrowstyle="-|>",
            arrowsize=22,
            width=width,
            edge_color=color,
            node_size=node_size,
            min_source_margin=16,
            min_target_margin=22,
        )
    nx.draw_networkx_nodes(
        graph.g,
        pos,
        ax=ax,
        node_color=colors,
        node_size=node_size,
        edgecolors="white",
        linewidths=2.0,
    )
    # Labels sit BELOW each node (with a white halo) so long names never overflow.
    for n in graph.nodes:
        x, y = pos[n]
        ax.text(
            x,
            y - 0.165,
            str(n),
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
            color=INK,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
        )

    seen: dict[str, str] = {}
    for n in graph.nodes:
        r = roles[n]
        seen.setdefault(r, ROLE_COLORS.get(r, INK2))
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=13,
            markerfacecolor=c,
            markeredgecolor="white",
            label=r.capitalize(),
        )
        for r, c in seen.items()
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(handles))
    if annotate:
        ax.text(
            0.5,
            0.98,
            annotate,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10.5,
            color=INK2,
        )
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.25, max(xs) + 0.25)
    ax.set_ylim(min(ys) - 0.45, max(ys) + 0.40)
    fig.tight_layout()
    return fig


def grouped_rate_bars(
    labels: Sequence[str],
    treated: Sequence[float],
    control: Sequence[float],
    treated_label: str = "Treated",
    control_label: str = "Untreated",
    ylabel: str = "Recovery rate",
    title: str | None = None,
    highlight_last: bool = True,
    annotate_direction: bool = True,
) -> Figure:
    """Grouped bars: treated vs control rate per group (the Simpson picture)."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2, treated, w, label=treated_label, color=BLUE, zorder=3)
    b2 = ax.bar(x + w / 2, control, w, label=control_label, color=ORANGE, zorder=3)
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=9.5, color=INK)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=9.5, color=INK)

    if annotate_direction:
        for i in range(len(labels)):
            up = treated[i] >= control[i]
            ax.annotate(
                "helps" if up else "hurts",
                xy=(x[i], max(treated[i], control[i]) + 0.09),
                ha="center",
                fontsize=10.5,
                fontweight="bold",
                color=TRUTH_GREEN if up else RED,
            )
    if highlight_last:
        ax.axvspan(x[-1] - 0.5, x[-1] + 0.5, color=GRID, alpha=0.6, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_simpsons(ds: Dataset, title: str | None = None) -> tuple[Figure, dict[str, Any]]:
    """The showpiece: treated vs untreated recovery, per severity and overall."""
    df = ds.observed()
    t, y, s = ds.treatment, ds.outcome, ds.confounders[0]
    labels, treated, control = ["Mild", "Severe", "Overall"], [], []
    for mask, _lab in [(df[s] == 0, "Mild"), (df[s] == 1, "Severe"), (df[s].notna(), "Overall")]:
        sub = df[mask]
        treated.append(float(sub.loc[sub[t] == 1, y].mean()))
        control.append(float(sub.loc[sub[t] == 0, y].mean()))
    fig = grouped_rate_bars(
        labels,
        treated,
        control,
        "Treated",
        "Untreated",
        "Recovery rate",
        title or "Simpson's paradox: helps in every subgroup, hurts overall",
    )
    data = {
        "labels": labels,
        "treated_rate": treated,
        "control_rate": control,
        "within_stratum_diff": [treated[i] - control[i] for i in range(len(labels))],
        "true_ate": ds.true_ate,
    }
    return fig, data


def plot_estimates_vs_truth(
    results: Sequence[EstimateResult],
    truth: float,
    title: str | None = None,
    xlabel: str = "Estimated ATE (risk difference)",
) -> Figure:
    """Forest plot: each estimate with its 95% CI against the planted truth."""
    pretty = {
        "naive": "Naive\n(difference in means)",
        "naive_regression": "Naive regression",
        "stratification": "Stratification\n(backdoor)",
        "ipw": "IPW\n(propensity)",
        "g_formula": "G-formula\n(outcome model)",
    }
    n = len(results)
    fig, ax = plt.subplots(figsize=(7.8, 0.9 * n + 1.8))
    ys = np.arange(n)[::-1]
    for yi, r in zip(ys, results, strict=True):
        has_ci = np.isfinite(r.ci_low) and np.isfinite(r.ci_high)
        # Blue = recovers the truth (CI covers it, or point is close); red = misses it.
        recovers = r.covers(truth) if has_ci else abs(r.ate - truth) <= 0.05
        color = BLUE if recovers else RED
        if has_ci:
            ax.plot(
                [r.ci_low, r.ci_high],
                [yi, yi],
                color=color,
                lw=2.4,
                zorder=3,
                solid_capstyle="round",
            )
        ax.scatter([r.ate], [yi], s=90, color=color, zorder=4, edgecolors="white", linewidths=1.4)
        ax.annotate(
            f"{r.ate:+.3f}",
            xy=(r.ate, yi),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=10.5,
            fontweight="bold",
            color=color,
        )

    ax.axvline(truth, color=TRUTH_GREEN, lw=2.2, zorder=2, label=f"planted truth = {truth:+.3f}")
    ax.axvline(0.0, color=AXIS, lw=1.3, ls="--", zorder=1, label="no effect (0)")
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty.get(r.estimator, r.estimator) for r in results])
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.6, n - 0.4)
    ax.margins(x=0.18)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_confounding_sweep(
    confounding: Sequence[float],
    naive: Sequence[float],
    adjusted: Sequence[float],
    truth: float,
    title: str | None = None,
) -> Figure:
    """Watch the naive estimate slide down and flip sign as confounding grows."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.asarray(confounding, dtype=float)
    ax.axhspan(-1, 0, color=RED, alpha=0.06, zorder=0)
    ax.axhline(0.0, color=AXIS, lw=1.3, ls="--", zorder=1)
    ax.axhline(truth, color=TRUTH_GREEN, lw=2.2, zorder=2, label=f"planted truth = {truth:+.2f}")
    ax.plot(
        x,
        naive,
        "-o",
        color=RED,
        lw=2.4,
        markersize=7,
        markeredgecolor="white",
        label="naive (unadjusted)",
        zorder=4,
    )
    ax.plot(
        x,
        adjusted,
        "-s",
        color=BLUE,
        lw=2.4,
        markersize=7,
        markeredgecolor="white",
        label="backdoor-adjusted",
        zorder=4,
    )
    lo = min(min(naive), min(adjusted), 0.0, truth) - 0.05
    hi = max(max(naive), max(adjusted), truth) + 0.05
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Confounding strength (severity → treatment)")
    ax.set_ylabel("Estimated ATE")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_overlap(
    ps: np.ndarray,
    treatment: np.ndarray,
    title: str | None = None,
) -> Figure:
    """Propensity-score overlap: treated vs control distributions (positivity)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bins = np.linspace(0, 1, 31).tolist()
    ax.hist(ps[treatment == 1], bins=bins, color=BLUE, alpha=0.65, label="Treated", zorder=3)
    ax.hist(ps[treatment == 0], bins=bins, color=ORANGE, alpha=0.65, label="Untreated", zorder=3)
    ax.set_xlabel("Estimated propensity score  P(T=1 | X)")
    ax.set_ylabel("Count")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_correlation_vs_causation(
    observed: float,
    truth: float,
    title: str | None = None,
    observed_label: str = "What the data shows\n(observational)",
    truth_label: str = "What treating does\n(causal truth)",
) -> Figure:
    """Two bars: the observed association vs the planted causal effect."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    vals = [observed, truth]
    colors = [RED if observed < 0 else BLUE, TRUTH_GREEN]
    bars = ax.bar([0, 1], vals, width=0.6, color=colors, zorder=3)
    ax.bar_label(bars, fmt="%+.3f", padding=6, fontsize=12, fontweight="bold", color=INK)
    ax.axhline(0.0, color=AXIS, lw=1.3, zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([observed_label, truth_label])
    ax.set_ylabel("Effect on recovery rate")
    pad = 0.06 + max(abs(observed), abs(truth)) * 0.25
    ax.set_ylim(min(0, observed) - pad, max(truth, 0) + pad)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig
