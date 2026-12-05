"""Compare the two completed KOSPI ensemble runs on the same trading calendar."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np


START, END = 20160104, 20200813
N_DAYS, BLOCK = 1134, 63
MODELS = ("A2C", "PPO", "DDPG")
FEATURE_LABELS = {
    "rank": ("수익률 순위 추가", "Prior-return rank"),
    "gap": ("당일 시가 갭 추가", "Opening gap"),
}


def comparison_directory(source, second, output_dir):
    if second not in FEATURE_LABELS:
        raise ValueError(f"Unknown feature comparison: {second}")
    if output_dir is not None:
        return Path(output_dir)
    return source if second == "rank" else source / f"{second}_comparison"


def as_date(value):
    return int(str(value).strip().replace("-", ""))


def course_calendar(path=None):
    if path is None:
        rel = Path("data/eaastudrl/kospi30_done_data.csv")
        here = Path(__file__).resolve().parent
        path = next((p for p in (here.parent / rel, here / rel) if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Supply --calendar with the original dated KOSPI panel.")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        days = sorted({as_date(row["datadate"]) for row in csv.DictReader(stream)})
    days = [day for day in days if START <= day <= END]
    if len(days) != N_DAYS or days[0] != START or days[-1] != END:
        raise ValueError("KOSPI source does not cover the expected 1,134-session evaluation period.")
    return days


def read_arm(directory, expected_dates):
    with (directory / "daily.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [as_date(row["date"]) for row in rows]
    if dates != expected_dates:
        raise ValueError(f"{directory}: daily dates are missing, duplicated, or out of order.")
    columns = ("equity", "cash", "stock_value", "fees", "traded_value", "orders", "benchmark")
    data = {name: np.array([float(row[name]) for row in rows]) for name in columns}
    if any(np.any(~np.isfinite(values)) for values in data.values()):
        raise ValueError(f"{directory}: nonfinite portfolio data.")
    if np.any(data["equity"] <= 0) or np.any(data["benchmark"] <= 0):
        raise ValueError(f"{directory}: nonpositive account or benchmark value.")
    if not np.allclose(data["equity"], data["cash"] + data["stock_value"], atol=0.05, rtol=1e-9):
        raise ValueError(f"{directory}: account equity differs from cash plus marked shares.")
    if any(np.any(data[name] < 0) for name in ("fees", "orders", "traded_value")):
        raise ValueError(f"{directory}: fees, orders, and gross trade notionals must be nonnegative.")
    if not np.all(data["orders"] == np.floor(data["orders"])):
        raise ValueError(f"{directory}: filled order counts must be whole numbers.")
    with (directory / "folds.csv").open(encoding="utf-8-sig", newline="") as stream:
        folds = list(csv.DictReader(stream))
    if len(folds) != N_DAYS // BLOCK or len({row["fold"] for row in folds}) != len(folds):
        raise ValueError(f"{directory}: expected exactly 18 distinct selection windows.")
    for start, fold in zip(range(0, N_DAYS, BLOCK), folds):
        if fold["model"] not in MODELS:
            raise ValueError(f"{directory}: unknown selected model {fold['model']}.")
        if (as_date(fold["test_start"]), as_date(fold["test_end"])) != (dates[start], dates[start + BLOCK - 1]):
            raise ValueError(f"{directory}: unexpected test bounds in fold {fold['fold']}.")
        if any(row["fold"] != fold["fold"] or row["model"] != fold["model"] for row in rows[start:start + BLOCK]):
            raise ValueError(f"{directory}: daily model or fold disagrees with the selection log.")
    return data, Counter(fold["model"] for fold in folds)


def portfolio_metrics(curve, initial):
    prior = np.r_[initial, curve[:-1]]
    returns = curve / prior - 1
    # At the opening valuation there is no preceding market interval. Retain a
    # nonzero day-one fee if the account recorded one at the first close.
    sample = returns[1:] if np.isclose(curve[0], initial, rtol=0, atol=1e-6) else returns
    deviation = np.std(sample, ddof=1)
    drawdowns = curve / np.maximum.accumulate(np.r_[initial, curve])[1:] - 1
    return {
        "final_equity_krw": float(curve[-1]),
        "cumulative_return_pct": 100 * (curve[-1] / initial - 1),
        "annualized_sharpe_rf0": math.sqrt(252) * sample.mean() / deviation if deviation else None,
        "max_drawdown_pct": 100 * drawdowns.min(),
    }


def make_chart(path, dates, curves, initial, *, seed_count=None, second="rank"):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False
    try:
        ImageFont.truetype("malgun.ttf", 18)
        ko = True
    except OSError:
        ko = False

    def font(size, bold=False):
        names = (["malgunbd.ttf" if bold else "malgun.ttf"] if ko else []) + [
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "arial.ttf"]
        for name in names:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    image = Image.new("RGB", (1320, 690), "white")
    draw = ImageDraw.Draw(image)
    ink, muted = "#152739", "#566975"
    arms = ("baseline", second)
    colors = {"baseline": "#164A7B", second: "#B24D21", "benchmark": "#737F82"}
    names = {"baseline": "기존 입력" if ko else "Baseline",
             second: FEATURE_LABELS[second][0 if ko else 1],
             "benchmark": "논문 비교지수" if ko else "Paper benchmark"}
    if seed_count is None:
        title = "한국 30종목 포트폴리오 누적수익률" if ko else "Cumulative portfolio return on 30 Korean stocks"
        subtitle = "2016.01.04 – 2020.08.13"
        series = {k: 100 * (a / initial - 1) for k, a in curves.items()}
        reference, unit = 0.0, "%"
    else:
        title = "한국 30종목 포트폴리오 평균 평가액" if ko else "Mean portfolio equity on 30 Korean stocks"
        subtitle = (f"학습 시드 {seed_count}개의 일별 산술평균  ·  단위 억 원" if ko else
                    f"Daily arithmetic mean across {seed_count} training seeds  ·  KRW 100 million")
        subtitle += "  ·  2016.01.04 – 2020.08.13"
        series = {k: a / 1e8 for k, a in curves.items()}
        reference, unit = initial / 1e8, ""
        names["benchmark"] = "공통 비교지수" if ko else "Shared benchmark"
    draw.text((77, 24), title, fill=ink, font=font(34, True))
    draw.text((78, 78), subtitle, fill=muted, font=font(20))
    left, top, right, bottom = 94, 176, 1270, 607
    for i, name in enumerate((*arms, "benchmark")):
        x = left + 400 * i
        draw.line((x, 137, x + 28, 137), fill=colors[name], width=4)
        value = series[name][-1]
        label = f"{value:+.2f}%" if seed_count is None else f"{value:.2f}"
        draw.text((x + 38, 120), f"{names[name]}  {label}", fill=ink, font=font(21))
    lo = min(reference, *(np.min(a) for a in series.values()))
    hi = max(reference, *(np.max(a) for a in series.values()))
    if hi == lo:
        hi += 1
    magnitude = 10 ** math.floor(math.log10((hi - lo) / 6))
    step = next(v * magnitude for v in (1, 2, 5, 10) if v * magnitude >= (hi - lo) / 6)
    lo = step * math.floor(lo / step)
    hi = step * math.ceil(hi / step)
    xvals = np.linspace(left, right, len(dates))
    def y(value):
        return bottom - (value - lo) / (hi - lo) * (bottom - top)
    for tick in np.arange(lo, hi + step * 0.5, step):
        pos = y(tick)
        draw.line((left, pos, right, pos), fill="#B8C2C9" if np.isclose(tick, reference) else "#E2E8EB", width=1)
        draw.text((left - 12, pos), f"{tick:g}{unit}", anchor="rm", fill=muted, font=font(17))
    marks = [0] + [i for i in range(1, len(dates)) if dates[i] // 10000 != dates[i-1] // 10000] + [len(dates)-1]
    for i in marks:
        label = str(dates[i])
        draw.text((xvals[i], bottom + 14), f"{label[:4]}.{label[4:6]}", anchor="mt", fill=muted, font=font(16))
    for name in ("benchmark", *arms):
        draw.line(list(zip(xvals, y(series[name]))), fill=colors[name], width=2 if name == "benchmark" else 3)
    image.save(path, format="PNG")
    return True


def read_seed(seed_dir, dates, second="rank"):
    arms = {name: read_arm(seed_dir / name, dates) for name in ("baseline", second)}
    benchmark = arms["baseline"][0]["benchmark"]
    if not np.array_equal(benchmark, arms[second][0]["benchmark"]):
        raise ValueError("The two arms have different benchmark valuations.")
    initial = float(benchmark[0])
    curves = {name: data["equity"] for name, (data, _) in arms.items()}
    curves["benchmark"] = benchmark
    results = {}
    for name, curve in curves.items():
        row = {"strategy": name, **portfolio_metrics(curve, initial)}
        if name in arms:
            data, counts = arms[name]
            prior_equity = np.r_[initial, curve[:-1]]
            turnover = np.sum(data["traded_value"] / prior_equity)
            row.update({
                "total_fees_krw": data["fees"].sum(),
                "gross_traded_krw": data["traded_value"].sum(),
                "gross_turnover_total_x": turnover,
                "gross_turnover_annualized_x": turnover * 252 / len(curve),
                "filled_orders": int(data["orders"].sum()),
                "mean_stock_exposure_pct": 100 * np.mean(data["stock_value"] / curve),
            })
            row.update({f"{model}_selected_folds": counts[model] for model in MODELS})
        results[name] = row
    return results, curves


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(seed_dir, *, calendar_path=None, chart=True, second="rank", output_dir=None):
    """Validate aligned arms; save comparison.csv (and optionally comparison.png)."""
    seed_dir = Path(seed_dir)
    destination = comparison_directory(seed_dir, second, output_dir)
    dates = course_calendar(calendar_path)
    results, curves = read_seed(seed_dir, dates, second)
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "comparison.csv", list(results.values()))
    if chart:
        make_chart(destination / "comparison.png", dates, curves, curves["benchmark"][0], second=second)
    return results


def summarize_study(root, seeds=(42, 43, 44, 45, 46), *, calendar_path=None, chart=True):
    return summarize_study_comparison(root, "rank", seeds=seeds, calendar_path=calendar_path, chart=chart)


def summarize_study_comparison(root, second="gap", output_dir=None, *, seeds=(42, 43, 44, 45, 46),
                               calendar_path=None, chart=True):
    """Compare paired runs and average seed-level metrics and daily equity separately."""
    root = Path(root)
    destination = comparison_directory(root, second, output_dir)
    arms = ("baseline", second)
    delta_key = f"{second}_minus_baseline_pp"
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide one or more distinct training seeds.")
    dates = course_calendar(calendar_path)
    paired = []
    seed_rows = {name: [] for name in arms}
    trajectories = {name: [] for name in arms}
    benchmark = None
    for seed in seeds:
        results, curves = read_seed(root / f"seed_{seed}", dates, second)
        if benchmark is None:
            benchmark = curves["benchmark"]
        elif not np.array_equal(benchmark, curves["benchmark"]):
            raise ValueError(f"Seed {seed} has a different benchmark trajectory.")
        pair = {"seed": seed}
        for name in arms:
            row = results[name]
            seed_rows[name].append(row)
            trajectories[name].append(curves[name])
            pair[f"{name}_net_return_pct"] = row["cumulative_return_pct"]
        pair[delta_key] = pair[f"{second}_net_return_pct"] - pair["baseline_net_return_pct"]
        for measure in ("max_drawdown_pct", "annualized_sharpe_rf0", "total_fees_krw",
                        "mean_stock_exposure_pct", *(f"{m}_selected_folds" for m in MODELS)):
            for name in arms:
                pair[f"{name}_{measure}"] = results[name][measure]
        paired.append(pair)
    common_metrics = portfolio_metrics(benchmark, benchmark[0])
    summary = {}
    for name, rows in (*seed_rows.items(), ("benchmark", [common_metrics])):
        returns = [r["cumulative_return_pct"] for r in rows]
        mdds = [r["max_drawdown_pct"] for r in rows]
        sharpes = [r["annualized_sharpe_rf0"] for r in rows if r["annualized_sharpe_rf0"] is not None]
        row = {
            "strategy": name,
            "n_trajectories": len(rows),
            "mean_net_return_pct": np.mean(returns),
            "sample_sd_net_return_pp": np.std(returns, ddof=1) if len(returns) > 1 else None,
            "arithmetic_mean_max_drawdown_pct": np.mean(mdds),
            "sample_sd_max_drawdown_pp": np.std(mdds, ddof=1) if len(mdds) > 1 else None,
            "arithmetic_mean_annualized_sharpe_rf0": np.mean(sharpes) if sharpes else None,
            "sample_sd_annualized_sharpe_rf0": np.std(sharpes, ddof=1) if len(sharpes) > 1 else None,
            "n_defined_sharpe": len(sharpes),
            "mean_total_fees_krw": None,
            "mean_stock_exposure_pct": None,
            "n_beats_benchmark": None,
            "n_beats_other_arm_paired": None,
        }
        if name in arms:
            row["mean_total_fees_krw"] = np.mean([r["total_fees_krw"] for r in rows])
            row["mean_stock_exposure_pct"] = np.mean([r["mean_stock_exposure_pct"] for r in rows])
            row["n_beats_benchmark"] = sum(r > common_metrics["cumulative_return_pct"] for r in returns)
            differences = np.array([p[delta_key] for p in paired])
            row["n_beats_other_arm_paired"] = int(np.sum(differences > 0 if name == second else differences < 0))
        summary[name] = row
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "paired_returns.csv", paired)
    write_rows(destination / "summary.csv", list(summary.values()))
    if chart:
        curves = {name: np.mean(trajectories[name], axis=0) for name in arms}
        curves["benchmark"] = benchmark
        make_chart(destination / "mean_equity.png", dates, curves, benchmark[0], seed_count=len(seeds), second=second)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_dir", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--no-chart", action="store_true")
    parser.add_argument("--study", action="store_true", help="Aggregate paired seed_42 through seed_46 directories")
    parser.add_argument("--second", choices=tuple(FEATURE_LABELS), default="rank")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    options = {"calendar_path": args.calendar, "chart": not args.no_chart,
               "second": args.second, "output_dir": args.output_dir}
    if args.study:
        for name, row in summarize_study_comparison(args.seed_dir, **options).items():
            print(f"{name}: mean return {row['mean_net_return_pct']:+.3f}%, "
                  f"mean MDD {row['arithmetic_mean_max_drawdown_pct']:.3f}%")
    else:
        for name, row in summarize(args.seed_dir, **options).items():
            print(f"{name}: {row['cumulative_return_pct']:+.3f}%, MDD {row['max_drawdown_pct']:.3f}%")
