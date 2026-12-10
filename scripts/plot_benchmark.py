"""Render the frozen report's solve-rate versus inference-budget curves."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ARMS = {
    "baseline": ("Fixed policy", "#737780", ":"),
    "random": ("Random search", "#b54b26", "--"),
    "scores": ("Scores only", "#268062", "-."),
    "trace_global": ("Traces, global search", "#7657a5", "--"),
    "trace": ("Traces, adaptive search", "#145ac4", "-"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    report = json.loads(options.report.read_text())
    curve = report["budget_curve"]
    sample = report["test"]["trace"]["trials"]
    caption = {"symbolic": "Symbolic solver and proposer", "hybrid": "Symbolic solver and LLM proposer",
               "endpoint": "LLM solver and proposer", "fixture": "Synthetic fixture"}[report["manifest"]["backend"]]
    show_proposer_cost = report["manifest"]["backend"] == "hybrid"
    if show_proposer_cost:
        figure, axes = plt.subplots(ncols=2, figsize=(11.8, 4.9), dpi=150,
                                   width_ratios=(2.1, 1), layout="constrained")
        axis, costs = axes
    else:
        figure, axis = plt.subplots(figsize=(8.2, 4.9), dpi=150, layout="constrained")
    figure.suptitle("Held-out solve rate at the same inference budget", fontsize=15, fontweight="bold")
    axis.set_title(f"{caption} · {sample} paired trials per arm", fontsize=10, loc="left")
    series = {}
    for method, (label, color, style) in ARMS.items():
        if method not in curve["solve_rates"]:
            continue
        rates = tuple(curve["solve_rates"][method])
        if rates in series:
            names, _, _ = series[rates]
            names.append(label)
        else:
            series[rates] = ([label], color, style)
    for rates, (labels, color, style) in series.items():
        axis.step(curve["thresholds"], rates, where="post",
                  color=color, linestyle=style, linewidth=2.1, label=" / ".join(labels))
        axis.scatter(curve["thresholds"][-1], rates[-1], color=color, s=22, zorder=4)
    axis.set_xlabel("Solver and planner calls allowed per rollout" if curve["unit"] == "calls"
                    else "Solver and planner tokens allowed per rollout")
    axis.set_ylabel("Trials solved")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    top = max(max(values) for values in curve["solve_rates"].values())
    axis.set_ylim(0, min(1.02, max(.2, top + .08)))
    end = curve["thresholds"][-1]
    axis.set_xlim(curve["thresholds"][0], end * 1.025)
    if curve["unit"] == "calls":
        axis.set_xticks(curve["thresholds"])
    axis.grid(axis="y", alpha=.22)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", frameon=False, ncols=2, fontsize=8.5)
    if show_proposer_cost:
        arms = [arm for arm in ("trace", "trace_global", "scores", "random")
                if arm in report["optimization_cost"]]
        totals = [report["optimization_cost"][arm]["proposer_tokens"] for arm in arms]
        if all(total is not None for total in totals):
            bars = costs.barh([ARMS[arm][0] for arm in arms], totals,
                             color=[ARMS[arm][1] for arm in arms])
            costs.bar_label(bars, labels=[f"{total:,}" for total in totals], padding=4, fontsize=8)
            costs.set_xlim(0, max(1, max(totals)) * 1.31)
            costs.invert_yaxis()
        else:
            costs.text(.5, .5, "Token usage incomplete", ha="center", va="center",
                       transform=costs.transAxes)
        costs.set_title("Search cost", loc="left", fontsize=10)
        costs.set_xlabel("Proposer tokens across all search seeds")
        costs.spines[["top", "right"]].set_visible(False)
        costs.grid(axis="x", alpha=.22)
    figure.savefig(options.output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
