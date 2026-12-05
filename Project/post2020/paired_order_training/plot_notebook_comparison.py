"""Plot the published returns, independent replications, and matched order-unit experiment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RECHECK = HERE.parents[1] / "paper_reproduction" / "recheck"
families = {item.name for item in font_manager.fontManager.ttflist}
korean_family = next((name for name in ("Noto Sans CJK KR", "Malgun Gothic", "NanumGothic")
                      if name in families), "sans-serif")
KOREAN = font_manager.FontProperties(family=[korean_family])


def main():
    paired = json.loads((RESULTS / "notebook_calendar.json").read_text(encoding="utf-8"))
    repeat_file = RECHECK / "author_results_tf154_cpu_repeat" / "repeat_summary.json"
    repeats = json.loads(repeat_file.read_text(encoding="utf-8"))
    assert (paired["start"], paired["end"], paired["rows"]) == (20160105, 20200814, 1134)
    author = [run["return_pct"] for run in paired["archived_author_runs"]]
    cohorts = [author, repeats["previous_original_driver_cpu"]["returns_pct"],
               repeats["new_original_driver_cpu"]["returns_pct"]]
    pairs = np.array([[run["share"]["return_pct"], run["won"]["return_pct"]]
                      for run in paired["pairs"]])
    assert pairs.shape == (5, 2) and all(len(values) == 5 for values in cohorts)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 4.1), sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.19, top=.80, wspace=.23)
    for ax in (left, right):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#A4ACB3")
        ax.tick_params(length=0, pad=6, colors="#344451")
        ax.grid(axis="y", color="#DFE4E7", lw=.7)
        ax.set_axisbelow(True)
    upper = 20 * np.ceil((max(max(map(max, cohorts)), pairs.max()) + 7) / 20)
    left.set_ylim(0, upper)
    left.set_yticks(np.arange(0, upper + 1, 20))
    left.set_ylabel("누적수익률 (%)", fontproperties=KOREAN)
    for x, values in enumerate(cohorts):
        dots = "#426886" if x == 0 else "#6C8292"
        left.scatter(x + np.linspace(-.105, .105, len(values)), values,
                     s=34, c=dots, edgecolors="white", linewidths=.6, zorder=3)
        mu = np.mean(values)
        left.plot([x-.21, x+.21], [mu, mu], color="#182D40", lw=2.4)
        left.text(x+.235, mu, "{:.1f}%".format(mu), ha="left", va="center",
                  color="#182D40", weight="bold", fontsize=9)
    left.set_xlim(-.32, 2.86)
    left.set_xticks([0, 1, 2])
    left.set_xticklabels(["저자 공개 계좌", "재학습 1차", "재학습 2차"], fontproperties=KOREAN)
    left.set_title("원 논문 방식 · 각 5회", fontproperties=KOREAN, loc="left", pad=13)
    for values in pairs:
        right.plot([0, 1], values, color="#91AFAB", lw=1.15, zorder=2)
    for x, values in enumerate(pairs.T):
        right.scatter([x]*len(values), values, s=34, color="#426886" if x == 0 else "#187468",
                      edgecolors="white", linewidths=.6, zorder=3)
        mu = np.mean(values)
        right.plot([x-.085, x+.085], [mu, mu], color="#182D40", lw=2.4)
        right.text(x+(.11 if x else -.11), mu, "{:.1f}%".format(mu),
                   ha="left" if x else "right", va="center", color="#182D40",
                   weight="bold", fontsize=9)
    right.set_xlim(-.50, 1.55)
    right.set_xticks([0, 1])
    right.set_xticklabels(["주수 주문", "원화 주문"], fontproperties=KOREAN)
    right.set_title("학습·검증·거래 주문 단위 변경 · 같은 시드 5쌍",
                    fontproperties=KOREAN, loc="left", pad=13)
    fig.text(.095, .035, "점은 개별 실행, 짙은 가로선과 숫자는 평균.   평가 기간  2016.01.05 – 2020.08.14",
             fontproperties=KOREAN, fontsize=9, color="#495D69")
    fig.savefig(RESULTS / "notebook_calendar.png", dpi=195, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
