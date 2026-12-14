"""Statistics and figures for the algorithm comparison (task 7).

* Results table: final best value per algorithm (mean, sd, median, best, worst), mean rank.
* Friedman test: do the algorithms differ? (non-parametric, paired by seed).
* Post-hoc: Wilcoxon signed-rank, best algorithm vs each other, Holm-corrected.
* Convergence figure: median best-so-far profit vs evaluations, with the 25-75 % band.

Usage::

    python -m potato_opt.optimize.analyze --traces experiments/results/compare/full/traces
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Categorical slots 1-5 of the validated reference palette (dataviz skill), fixed order.
ALGORITHM_COLORS = {
    "GA": "#257de0",
    "DE": "#f47230",
    "PSO": "#00b894",
    "CMAES": "#f2a600",
    "BO": "#ee7fac",
}
TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"
ALPHA = 0.05
EARLY_SHARE = 0.02  # share of the budget hidden below the y axis in the convergence plot


def load_traces(folder: Path) -> pd.DataFrame:
    """Concatenate every ``<ALGO>_runNN.parquet`` trace in ``folder``."""
    files = sorted(folder.glob("*_run*.parquet"))
    if not files:
        msg = f"no traces in {folder}"
        raise FileNotFoundError(msg)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def final_values(traces: pd.DataFrame) -> pd.DataFrame:
    """Runs x algorithms table of the final best penalized value (lower is better)."""
    last = traces.sort_values("n_eval").groupby(["algorithm", "run"]).tail(1)
    table = last.pivot(index="run", columns="algorithm", values="best_f")
    return table.dropna()  # keep complete blocks only (paired design)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def summarize(traces: pd.DataFrame) -> dict[str, Any]:
    """Results table, Friedman test and Holm-corrected Wilcoxon post-hoc."""
    table = final_values(traces)
    profit = -table  # penalized value -> profit (equal when feasible)
    ranks = table.rank(axis=1, method="average").mean()
    summary = pd.DataFrame(
        {
            "mean": profit.mean(),
            "sd": profit.std(ddof=1),
            "median": profit.median(),
            "best": profit.max(),
            "worst": profit.min(),
            "mean_rank": ranks,
        }
    ).sort_values("mean_rank")
    # From the raw per-evaluation flags (robust to how best-so-far columns were stored).
    flagged = traces.assign(feasible_profit=traces["profit"].where(traces["feasible"] > 0))
    per_run = flagged.groupby(["algorithm", "run"])["feasible_profit"].max()
    feasible = per_run.notna().groupby("algorithm").mean()
    summary["best_feasible_profit_mean"] = (
        per_run.groupby("algorithm").mean().reindex(summary.index)
    )
    summary["runs_with_feasible"] = feasible.reindex(summary.index)
    result: dict[str, Any] = {
        "n_runs": len(table),
        "table": summary.round(2).to_dict(orient="index"),
    }
    if table.shape[1] >= 3 and len(table) >= 2:
        stat, p = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
        result["friedman"] = {
            "statistic": float(stat),
            "p_value": float(p),
            "significant": bool(p < ALPHA),
        }
    best = str(summary.index[0])
    raw: dict[str, float] = {}
    for other in table.columns:
        if other == best:
            continue
        diff = table[best] - table[other]
        raw[other] = (
            1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(table[best], table[other]).pvalue)
        )
    result["posthoc"] = {
        "best_algorithm": best,
        "wilcoxon_holm_p": holm(raw) if raw else {},
    }
    return result


def convergence_curves(traces: pd.DataFrame) -> pd.DataFrame:
    """Median and quartiles of the best-so-far score per algorithm and evaluation.

    Score = -(penalized objective) = profit minus constraint penalty. It is defined for
    every run at every evaluation (unlike "best feasible profit", which is missing until
    a run finds its first feasible plan), so each curve is non-decreasing.
    """
    scored = traces.assign(best_score=-traces["best_f"])
    grouped = scored.groupby(["algorithm", "n_eval"])["best_score"]
    return pd.DataFrame(
        {"median": grouped.median(), "q25": grouped.quantile(0.25), "q75": grouped.quantile(0.75)}
    ).reset_index()


def plot_convergence(curves: pd.DataFrame, path: Path, currency: str = "USD") -> None:
    """Static convergence figure (report/thesis): one line per algorithm, IQR band, end labels."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    order = [a for a in ALGORITHM_COLORS if a in set(curves["algorithm"])]
    ends: list[tuple[float, str, str]] = []
    for algo in order:
        c = curves[curves["algorithm"] == algo].dropna(subset=["median"])
        color = ALGORITHM_COLORS[algo]
        ax.fill_between(c["n_eval"], c["q25"], c["q75"], color=color, alpha=0.15, linewidth=0)
        ax.plot(c["n_eval"], c["median"], color=color, linewidth=2, label=algo)
        if not c.empty:
            ends.append((float(c["median"].iloc[-1]), algo, color))
    # Start the y axis after the first evaluations: the random first guesses sit far
    # below and would squash the part where the algorithms differ (stated in the title).
    first_shown = max(1, round(EARLY_SHARE * float(curves["n_eval"].max())))
    early = curves[curves["n_eval"] == first_shown]["median"]
    clipped = not early.empty
    if clipped:
        ax.set_ylim(bottom=float(early.min()))
    # Direct labels at line ends, spread around their mean so they never overlap.
    ends.sort()
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    min_gap = 0.045 * span
    placed: list[float] = []
    for y, _, _ in ends:
        placed.append(max(y, placed[-1] + min_gap) if placed else y)
    shift = float(np.mean([y for y, _, _ in ends]) - np.mean(placed)) if ends else 0.0
    placed = [p + shift for p in placed]
    for i in range(1, len(placed)):  # re-enforce the gap after centring
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    x_end = curves["n_eval"].max()
    for (y, algo, color), y_label in zip(ends, placed, strict=True):
        ax.annotate(
            algo,
            (x_end, y),
            xytext=(x_end * 1.01, y_label),
            color=TEXT_PRIMARY,
            fontsize=9,
            va="center",
            annotation_clip=False,
        )
        ax.plot([x_end], [y], marker="o", markersize=4, color=color)
    ax.set_xlabel("Plan evaluations", color=TEXT_SECONDARY)
    ax.set_ylabel(f"Best score: mean profit - penalty ({currency}/ha)", color=TEXT_SECONDARY)
    title = "Convergence: median of runs, band = 25-75 %"
    if clipped:
        title += f" (y axis starts at evaluation {first_shown})"
    ax.set_title(title, color=TEXT_PRIMARY, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.legend(frameon=False, ncol=len(order), loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def markdown_table(result: dict[str, Any]) -> str:
    """Results table in Markdown (for PROGRESS.md and the thesis).

    Score = best mean profit found minus the constraint penalty (equal to the profit
    when the run found a feasible plan).
    """
    lines = [
        "| Algorithm | Mean score | SD | Median | Best | Worst | Mean rank | Runs feasible "
        "| Mean best feasible profit |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for algo, r in result["table"].items():
        lines.append(
            f"| {algo} | {r['mean']:.0f} | {r['sd']:.0f} | {r['median']:.0f} | {r['best']:.0f} | "
            f"{r['worst']:.0f} | {r['mean_rank']:.2f} | {100 * r['runs_with_feasible']:.0f}% "
            f"| {r['best_feasible_profit_mean']:.0f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m potato_opt.optimize.analyze``."""
    parser = argparse.ArgumentParser(description="Analyze algorithm comparison traces.")
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args(argv)
    traces = load_traces(args.traces)
    out = args.traces.parent
    result = summarize(traces)
    curves = convergence_curves(traces)
    curves.to_csv(out / "convergence_curves.csv", index=False)
    plot_convergence(curves, out / "convergence.png")
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown_table(result) + "\n", encoding="utf-8")
    print(markdown_table(result))
    print(json.dumps({k: result[k] for k in ("friedman", "posthoc") if k in result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
