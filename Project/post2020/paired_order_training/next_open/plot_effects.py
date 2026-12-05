"""Plot the five paired changes in return under the two execution assumptions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    summary = read(OUT / "summary.json")
    same_close = read(HERE.parent / "results" / "order_pipeline_comparison.json")
    for family in ("Noto Sans CJK KR", "Malgun Gothic", "NanumGothic"):
        if any(item.name == family for item in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = family
            break
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(2, 1, figsize=(8.5, 5.9), sharex=True)
    figure.subplots_adjust(left=.20, right=.91, top=.79, bottom=.20, hspace=.65)
    figure.suptitle("주식 수에서 원화 금액으로 주문 단위를 바꾼 효과", x=.055,
                    y=.98, ha="left", fontsize=17, fontweight="bold")
    figure.text(.055, .895, "같은 시드에서 측정한 누적수익률 차이 (원화 전략 - 주수 전략)", fontsize=11)
    limits = [0.]
    for axis, period, case, label in zip(
            axes, ("early", "late"), ("early_sensitivity", "late_strict"),
            ("원 논문 기간   2016.01–2020.08", "후속 기간   2020.09–2025.12")):
        new = summary["cases"][case]
        old = same_close[period]
        previous = old["effects"]["entire_protocol_pp"]
        dots = [row["entire_protocol_pp"] for row in old["pairs"]]
        rows = [(1, dots, previous["mean_pp"], previous["ci95_pp"], "#677787"),
                (0, [row["change_pp"] for row in new["pairs"]], new["delta"]["mean_return_pct"],
                 new["paired_return_difference_ci95_pp"], "#006c73")]
        axis.set_title(label, loc="left", fontsize=11.5, pad=8)
        axis.axvline(0, color="#a1acb5", linewidth=1)
        for y, values, mean, ci, color in rows:
            limits.extend(list(ci) + list(values))
            axis.scatter(values, [y+.19]*len(values), color=color, alpha=.55, s=24, zorder=3)
            axis.hlines(y-.06, ci[0], ci[1], color=color, linewidth=2)
            axis.plot(mean,y-.06, marker="D", ms=6, color=color)
        axis.set(yticks=[1,0], yticklabels=["당일 종가 체결","다음 시가 체결"], ylim=(-.5,1.5))
        axis.xaxis.grid(True, color="#e8eaec", linewidth=.7)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=10)
        for spine in axis.spines.values():
            spine.set_visible(False)
    pad = (max(limits) - min(limits)) * .06
    axes[-1].set_xlim(min(limits)-pad, max(limits)+pad)
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=8))
    axes[-1].set_xlabel("원화 주문 전략의 수익률 차이 (%p)", fontsize=10.5, labelpad=8)
    figure.text(.055,.045,"점은 시드 5개의 개별 결과, 마름모는 평균, 가로선은 대응표본 95% 신뢰구간.", fontsize=9.3)
    figure.savefig(str(OUT / "order_effects.png"), dpi=185, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
