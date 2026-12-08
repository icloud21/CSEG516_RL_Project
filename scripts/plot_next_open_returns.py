"""Plot cumulative returns from the daily accounts for both next-open evaluation periods."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evidence"))
from verify_report import PAIR_COLS, SEEDS, START, trajectories


def read_returns(period):
    days, nav = trajectories("open_" + period + "_10bp", period, PAIR_COLS + ["hold"])
    dates = [datetime.strptime(str(day), "%Y%m%d") for day in days]
    n = len(SEEDS)
    levels = np.column_stack((nav[:, :n].mean(axis=1), nav[:, n:2*n].mean(axis=1), nav[:, -1]))
    # The first recorded close can already include gains, losses and trading costs.
    return dates, 100 * (levels / START - 1)


def plot_korean_report():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "AppleGothic")
                   if name in installed), None)
    if family is None:
        raise SystemExit("Install a Korean font such as Noto Sans CJK KR, then run again.")

    styles = [(0, "주수 주문", "#738589", "--"), (1, "원화 주문", "#12615B", "-"),
              (2, "동일 비중 단순 보유", "#AC7947", "-.")]
    panels = [read_returns(period) for period in ("early", "late")]
    low = min(0, *(np.min(values) for _, values in panels))
    high = max(np.max(values) for _, values in panels)
    limits = (25 * np.floor(low / 25), 25 * np.ceil(high / 25))
    with plt.rc_context({"font.family": family, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12.75, 6.6), sharey=True)
        fig.subplots_adjust(left=.076, right=.978, top=.77, bottom=.19, wspace=.14)
        fig.set_facecolor("#EEEEEE")
        for ax, (dates, returns) in zip(axes, panels):
            ax.set_facecolor("#EEEEEE")
            for column, label, color, style in styles:
                ax.plot(dates, returns[:, column], label=label, color=color,
                        linestyle=style, linewidth=2.05, zorder=4 if column == 1 else 3)
            ax.axhline(0, color="#82908E", linewidth=.9)
            ax.grid(axis="y", color="#CED7D4", linewidth=.8)
            ax.set_axisbelow(True)
            ax.set_xlim(dates[0], dates[-1])
            ax.set_ylim(*limits)
            ax.set_yticks(np.arange(limits[0], limits[1] + 1, 25))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.tick_params(axis="both", labelsize=13, colors="#364A4A", length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"{dates[0]:%Y.%m} – {dates[-1]:%Y.%m}", loc="left", pad=13,
                         fontsize=20, fontweight="bold", color="#243E40")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.5, .995), frameon=False, ncol=3, fontsize=17,
                   columnspacing=2.1, handlelength=2.5)
        fig.text(.078, .045, "일별 누적수익률 (%)   ·   비용 차감 후   ·   매매 전략은 5개 시드 평균, 단순 보유는 1계좌",
                 fontsize=14.5, color="#364A4A")
        destination = ROOT / "reports" / "figures" / "next-open-returns-ko.png"
        fig.savefig(destination, dpi=170, facecolor=fig.get_facecolor())
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "ko"), default="en")
    if parser.parse_args().language == "ko":
        plot_korean_report()
        return
    styles = [("#AD462F", "-", "KRW-sized orders"),
              ("#2B5782", "-", "Share-sized orders"),
              ("#417362", "--", "Equal-weight buy and hold")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), sharey=True)
    fig.subplots_adjust(left=.078, right=.98, top=.72, bottom=.25, wspace=.12)
    fig.text(.026, .935, "Portfolio returns with next-open execution", size=20, weight="bold", color="#1C2834")
    fig.text(.027, .875, "KRW 1 billion starting capital in each period   |   0.10% trading cost per side", size=12, color="#364858")
    for ax, period, title in zip(axes, ("early", "late"), ("Original study period", "Follow-up period")):
        dates, returns = read_returns(period)
        for column, (color, line, name) in zip((1, 0, 2), styles):
            ax.plot(dates, returns[:, column], color=color, linestyle=line, label=name,
                    linewidth=1.65 if line == "-" else 1.25, zorder=4 if line == "-" else 3)
        ax.axhline(0, color="#798693", linewidth=.9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE4E8", linewidth=.75)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylim(-22, 114)
        ax.set_yticks(np.arange(-20, 111, 20))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "%.0f%%" % value))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="both", labelsize=10, colors="#4C5B67", length=0, pad=5)
        ax.set_title(title, loc="left", size=14, weight="bold", color="#253746", pad=9)
        date_range = dates[0].strftime("%Y-%m") + " to " + dates[-1].strftime("%Y-%m")
        ax.text(1, 1.037, date_range, transform=ax.transAxes, ha="right", size=9, color="#526575")
        ax.text(0, -.21, "Ending return", transform=ax.transAxes, color="#364858", size=10, weight="bold")
        for x, column, style, short in zip((0, .34, .70), (1, 0, 2), styles, ("KRW", "Shares", "Hold")):
            ax.text(x, -.34, "%s  %+.2f%%" % (short, returns[-1, column]), transform=ax.transAxes,
                    size=10.5, color=style[0], weight="bold")
        print("%s to %s | shares %+.2f%% | KRW %+.2f%% | hold %+.2f%%" % (
            dates[0].date(), dates[-1].date(), *returns[-1]))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.02, .86),
               frameon=False, ncol=3, fontsize=11, handlelength=2.2, columnspacing=2.4)
    fig.text(.027, .036, "Daily net asset values. RL curves average five seeds. Buy and hold tracks one portfolio.",
             size=10, color="#465B6A")
    destination = ROOT / "reports" / "figures" / "next-open-returns.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(destination), dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
