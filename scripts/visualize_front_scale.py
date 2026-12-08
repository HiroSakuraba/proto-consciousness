"""Draw like-for-like ring and spreading-shortage results for 512 and 1024 nodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from proto_consciousness.front_study import Front, WIDTH, affected_sites

SIZES = (512, 1024)
SIZE_COLORS = ("#44789f", "#178278")
PAPER = "#f7faf8"
INK = "#183044"


def comparison(ax, labels, values, title):
    positions = np.arange(len(labels))
    for i, (size, color) in enumerate(zip(SIZES, SIZE_COLORS, strict=True)):
        ax.bar(positions + (-0.19 + i * 0.38), values[i], width=0.34, label=f"{size} nodes", color=color, zorder=3)
        for x, value in zip(positions + (-0.19 + i * 0.38), values[i], strict=True):
            ax.text(x, value + 0.024, f"{value:.0%}", ha="center", color=INK, fontsize=8)
    ax.set_title(title, loc="left", color=INK, weight="bold")
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1.12)
    ax.set_yticks((0, 0.25, 0.5, 0.75, 1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", color="#dbe5de", linewidth=0.7)
    ax.tick_params(length=0, labelsize=9, colors=INK)
    ax.spines[:].set_visible(False)
    ax.set_facecolor(PAPER)


def footprint(ax, size):
    half = size // 2
    center = half + WIDTH + 15
    case = Front(center, half - 17, 9, 4, 6, 0, True)
    exposed = affected_sites(size, case)
    arrival = np.full((16, 21), np.nan)
    for node, tick in exposed.items():
        y, x = divmod(node - half, WIDTH)
        arrival[y, x - 5] = tick - case.lead
    ax.set_facecolor("#e7eeea")
    ax.axhspan(size // (2 * WIDTH) - 0.5, 15.5, color=PAPER)
    heat = ax.imshow(arrival, cmap="YlOrRd", vmin=0, vmax=9, interpolation="nearest")
    ax.set_title(f"{size:,} nodes · {len(exposed)} exposed cells", loc="left", color=INK, weight="bold")
    ax.set_xlabel("Across the sheet", color=INK)
    ax.set_ylabel("Rows into receiving region", color=INK)
    ax.set_xticks((0, 5, 10, 15, 20), ("−10", "−5", "0", "5", "10"))
    ax.set_yticks((0, 4, 8, 12))
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.spines[:].set_visible(False)
    return heat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_text(encoding="utf-8"))
    ring = report["ring"]
    sheet = report["sheet"]["studies"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained", facecolor=PAPER)
    fig.suptitle("Proto-consciousness at 1,024 nodes", color=INK, weight="bold", fontsize=19)
    ring_arms = ("local_only_no_production", "local_only", "packet_option")
    repair = [[ring[str(size)]["diagnosis"]["wide"][arm]["recovered_by_deadline"] for arm in ring_arms]
              for size in SIZES]
    comparison(axes[0, 0], ("Local probes\nwithout production", "Local probes\nwith production", "Packet option"),
               repair, "Wide ring trials · motion restored")
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    sheet_arms = ("local_no_production", "local_production", "parcel_forecast")
    stress = [[sheet[str(size)]["by_radius"]["9"][arm]["fraction_exposed_distressed"] for arm in sheet_arms]
              for size in SIZES]
    comparison(axes[0, 1], ("No production", "Local production", "Production +\nforecast warnings"),
               stress, "Broad sheet outage · exposed cells below reserve floor")
    for ax, size in zip(axes[1], SIZES, strict=True):
        heat = footprint(ax, size)
    fig.colorbar(heat, ax=axes[1, :], label="Ticks after the front reaches its first cell", shrink=0.78)
    fig.savefig(args.output, dpi=160, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    main()
