"""Plot the matched warning, timing mismatch, and false-warning results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

INK = "#183044"
PAPER = "#f7faf8"
ARMS = ("traveling", "synchronous", "shuffled", "reverse")
LABELS = ("Traveling", "Synchronous", "Phase shuffled", "Reverse")
PALETTE = ("#14796c", "#476e9d", "#a17652", "#7a608e")


def panel(ax, title, metric, groups, percent):
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11)
    ax.set_facecolor(PAPER)
    positions = np.arange(len(groups))
    for i, (arm, label, color) in enumerate(zip(ARMS, LABELS, PALETTE, strict=True)):
        values = [row[arm].get(metric, np.nan) for _, row in groups]
        xs = positions + (i - 1.5) * 0.19
        ax.bar(xs, values, width=0.17, label=label, color=color, zorder=3)
        for x, value in zip(xs, values, strict=True):
            if not np.isnan(value):
                text = f"{value:.0%}" if percent else f"{value:.1f}"
                ax.annotate(text, (x, value), xytext=(0, 4), textcoords="offset points",
                            ha="center", color=INK, fontsize=8)
    ax.set_xticks(positions, [f"{label}\nn={row['traveling']['trials']}" for label, row in groups])
    ax.grid(axis="y", color="#dbe5de", linewidth=0.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    if percent:
        ax.set_ylim(0, 1.1)
        ax.set_yticks((0, .25, .5, .75, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    else:
        ax.set_ylim(0, 14)
        ax.set_yticks((0, 4, 8, 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    full, capped = (report[key]["conditions"] for key in ("timing", "matched_preparation_budget"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), facecolor=PAPER, layout="constrained")
    fig.suptitle("Timing a response to a spreading shortage", color=INK, fontsize=18, weight="bold")
    panel(axes[0], "Exposed cells that dipped below reserve", "fraction_exposed_distressed",
          [("Predicted speed", full["matched_front_opened"]), ("Twice the speed", full["faster_front_opened"])], True)
    panel(axes[1], "Same measure with 30 paid preparations", "fraction_exposed_distressed",
          [("Predicted speed", capped["matched_front_opened_full_cap"]),
           ("Twice the speed", capped["faster_front_opened_full_cap"])], True)
    panel(axes[2], "Ticks to clear false-warning preparation", "mean_ticks_to_clear",
          [("Opened sham warnings", full["false_warning_opened"])], False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", fontsize=9, ncol=4)
    fig.savefig(args.output, dpi=165, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    main()
