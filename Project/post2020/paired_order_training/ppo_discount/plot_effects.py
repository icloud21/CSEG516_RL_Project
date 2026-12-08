"""Plot the seed-matched change in return when PPO2 gamma goes from .99 to .95."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


RESULTS = Path(__file__).resolve().parent / "results"
PERIODS = (("early", "2016–2020"), ("late", "2020–2025"))
POLICIES = (("ppo", "PPO2 only"), ("sharpe", "Sharpe selection"))


def main():
    with (RESULTS / "by_seed.csv").open(encoding="utf-8-sig", newline="") as stream:
        returns = {(r["period"], r["strategy"], int(r["seed"])): float(r["return_pct"])
                   for r in csv.DictReader(stream)}
    with (RESULTS / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summaries = {(r["period"], r["strategy"]): r for r in csv.DictReader(stream)}
    seeds = sorted({key[2] for key in returns})
    if len(seeds) != 5:
        raise ValueError("Expected five paired seeds.")

    figure, axis = plt.subplots(figsize=(10.8, 4.8))
    figure.subplots_adjust(left=.27, right=.97, top=.86, bottom=.25)
    labels = []
    offsets = (-0.15, -0.075, 0, 0.075, 0.15)
    for period, period_label in PERIODS:
        for policy, policy_label in POLICIES:
            y = 3 - len(labels)
            labels.append(f"{period_label}   ·   {policy_label}")
            summary = summaries[period, policy + "095"]
            gains = [returns[period, policy + "095", s] - returns[period, policy + "099", s] for s in seeds]
            average = float(summary["mean_diff_vs_099_pp"])
            if abs(sum(gains) / len(gains) - average) > 1e-6:
                raise ValueError(f"Paired differences disagree with the summary for {period} {policy}")
            limits = [float(summary[k]) for k in ("paired_seed_95_low_pp", "paired_seed_95_high_pp")]
            axis.hlines(y, *limits, color="#265455", lw=2.1, zorder=2)
            axis.scatter(gains, [y + offset for offset in offsets], s=35, color="#458e9c", alpha=.82,
                         edgecolors="white", linewidths=.7, zorder=3)
            axis.scatter(average, y, s=78, marker="D", facecolor="#153e40", edgecolor="white", zorder=4)
    axis.axvline(0, color="#8a6151", lw=1.1, linestyle="--")
    axis.axhline(1.5, color="#c8d3d2", lw=.8)
    axis.set_yticks(range(3, -1, -1))
    axis.set_yticklabels(labels)
    axis.set_ylim(-.45, 3.55)
    axis.set_xlabel("Change in net cumulative return (percentage points, γ = 0.95 minus γ = 0.99)")
    axis.set_title("How does a shorter reward horizon change returns?", loc="left", fontsize=17, pad=16)
    axis.grid(axis="x", color="#e6eae9", lw=.7)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.tick_params(axis="y", length=0)
    legend = [
        Line2D([], [], marker="o", linestyle="", color="#458e9c", label="One seed pair"),
        Line2D([], [], marker="D", color="#153e40", label="Mean and paired-seed 95% interval"),
    ]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(.6, .025), frameon=False, ncol=2)
    figure.savefig(RESULTS / "discount-effects.png", dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
