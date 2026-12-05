"""Compare all five author accounts with every independent reproduction."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
from datetime import datetime
from fractions import Fraction
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
INITIAL = 1_000_000_000
PAPER_BENCHMARK = 52.946


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def returns(curve):
    return [(v / INITIAL - 1) * 100 for v in curve]


def lineage(path, dates):
    curves = []
    for r in range(1, 6):
        folder = path / ("run_%02d" % r)
        daily = rows(folder / "daily.csv")
        assert [x["trade_date"] for x in daily] == dates
        assert len(list(folder.glob("fold_*/fold.json"))) == 18
        curves.append(returns([float(x["equity"]) for x in daily]))
    return curves


def quarterly_return_gaps(dates, published, retrained):
    """Attribute the final gap in percentage points of the same initial capital."""
    assert len(dates) == len(published) == len(retrained) == 18 * 63
    assert dates == sorted(set(dates)) and published[0] == retrained[0] == 0
    previous_published = previous_retrained = total_gap = Fraction(0)
    quarters = []
    for start in range(0, len(dates), 63):
        end = start + 62
        # Exact differences of the stored means let the contributions telescope
        # even when two quarters nearly cancel. Round only when exporting JSON.
        published_end = Fraction(published[end])
        retrained_end = Fraction(retrained[end])
        published_change = published_end - previous_published
        retrained_change = retrained_end - previous_retrained
        contribution = retrained_change - published_change
        total_gap += contribution
        assert total_gap == retrained_end - published_end
        quarters.append(dict(fold=len(quarters) + 1, start_date=dates[start], end_date=dates[end],
                             published_change_pp=float(published_change), retrained_change_pp=float(retrained_change),
                             gap_contribution_pp=float(contribution), running_gap_pp=float(total_gap)))
        previous_published, previous_retrained = published_end, retrained_end
    assert len(quarters) == 18 and float(total_gap) == retrained[-1] - published[-1]
    largest = max(quarters, key=lambda q: abs(q["gap_contribution_pp"]))
    return {"quarters": quarters, "largest_absolute_contribution": largest}


def candidate_files(run, record):
    stems = {"A2C": "A2C_30k", "PPO": "PPO_100k", "DDPG": "DDPG_10k"}
    for attempt in [run] + sorted(run.glob("resume_*")):
        candidates = {name: attempt / "trained_models" / ("kospi_%s_dow_%d.zip" %
                      (stem, record["iteration"])) for name, stem in stems.items()}
        if all(f.is_file() for f in candidates.values()):
            winner = candidates[record["winner"]]
            if hashlib.sha256(winner.read_bytes()).hexdigest() == record["selected_sha256"]:
                return candidates
    raise ValueError("Missing candidate weights for {} at {}".format(run, record["iteration"]))


def check_model_files(path):
    counts = dict.fromkeys(("A2C", "PPO", "DDPG"), 0)
    checked = 0
    for run in sorted(path.glob("run_*")):
        for fold in sorted(run.glob("fold_*")):
            record = json.loads((fold / "fold.json").read_text())
            candidates = candidate_files(run, record)
            for f in candidates.values():
                with ZipFile(str(f)) as archive:
                    assert {"data", "parameters", "parameter_list"} <= set(archive.namelist())
                    assert archive.testzip() is None
            counts[record["winner"]] += 1
            checked += len(candidates)
    assert checked == 270 and sum(counts.values()) == 90
    return {"verified_candidate_archives": checked, "selection_counts": counts}


def plot_comparison(dates, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    days = [datetime.strptime(d, "%Y%m%d") for d in dates]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2.35, 1]},
                             constrained_layout=True)
    colors = ("#303742", "#296d9d", "#bd5930")
    for i, ((label, curves), color) in enumerate(zip(groups, colors)):
        means = [statistics.mean(v) for v in zip(*curves)]
        axes[0].plot(days, means, color=color, label=label, lw=1.6)
        endpoints = sorted(c[-1] for c in curves)
        axes[1].scatter([i + d for d in (-.10, -.05, 0, .05, .10)], endpoints,
                        color=color, s=26, alpha=.85)
        axes[1].hlines(means[-1], i-.27, i+.27, colors=color, linewidth=2.7)
    axes[0].set_xlim(days[0], days[-1])
    axes[0].set_title("Mean cumulative return, five runs")
    axes[0].legend(loc="upper left", frameon=False)
    axes[1].set_title("Final returns and mean")
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["Published", "TF 1.15.4", "TF 1.15.0"])
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=.2)
    fig.savefig(str(HERE / "baseline_comparison.png"), dpi=160)
    plt.close(fig)


def main():
    original = rows(PAPER.parent / "diagnostics" / "author_kospi_ensemble_nav.csv")
    dates = [r["notebook_trade_date"] for r in original]
    assert len(dates) == 1134
    archive = [returns([float(r["run_{}_krw".format(i)]) for r in original]) for i in range(1, 6)]
    author_curve = [statistics.mean(v) for v in zip(*archive)]
    new = lineage(HERE / "author_results", dates)
    alternate = lineage(HERE / "author_results_tf150", dates)
    previous = lineage(PAPER / "results", dates)
    output = {}
    for name, curves in (("published", archive), ("previous", previous), ("original_driver_tf154", new),
                         ("original_driver_tf150", alternate),
                         ("all_ten_tf154_cpu_repeats_descriptive", previous + new)):
        final = [x[-1] for x in curves]
        mean_curve = [statistics.mean(v) for v in zip(*curves)]
        output[name] = dict(n=len(curves), returns_pct=final, mean_pct=statistics.mean(final),
                            sample_sd_pp=statistics.stdev(final),
                            final_mean_diff_from_published_pp=mean_curve[-1] - author_curve[-1],
                            mean_abs_daily_diff_from_published_pp=statistics.mean(
                                abs(x - y) for x, y in zip(mean_curve, author_curve)),
                            above_paper_benchmark=sum(x > PAPER_BENCHMARK for x in final))
        if name in ("original_driver_tf154", "original_driver_tf150"):
            output[name]["quarterly_return_gap"] = quarterly_return_gaps(dates, author_curve, mean_curve)
    assert abs(output["published"]["mean_pct"] - 84.7251346952) < 1e-8
    errors = []
    for folder, curves in (("author_results", new), ("author_results_tf150", alternate)):
        verified = rows(HERE / folder / "verified_returns.csv")
        own = [r for r in verified if r["source"] == "retrained"]
        assert len(own) == 5 and all(abs(float(r["cumulative_return_pct"]) - nav[-1]) < 1e-8
                                     for r, nav in zip(own, curves))
        errors.extend(float(r["max_daily_nav_error_krw"]) for r in own)
        group = "original_driver_tf154" if folder == "author_results" else "original_driver_tf150"
        output[group].update(check_model_files(HERE / folder))
    output["max_replay_error_won"] = max(errors)
    (HERE / "baseline_comparison.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    plot_comparison(dates, [("Published accounts", archive), ("TF 1.15.4", new), ("TF 1.15.0", alternate)])
    for key in ("published", "previous", "original_driver_tf154", "original_driver_tf150",
                "all_ten_tf154_cpu_repeats_descriptive"):
        x = output[key]
        print(key, "n", x["n"], "mean", x["mean_pct"], "SD", x["sample_sd_pp"],
              "curve MAE", x["mean_abs_daily_diff_from_published_pp"])


if __name__ == "__main__":
    main()
