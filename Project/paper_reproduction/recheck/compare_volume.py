"""Compare a single added input with the audited TF 1.15.4 CPU baselines."""
import argparse
import csv
from datetime import datetime
import json
import statistics

from compare_features import COMMON_KEYS, HERE, LATEST, PAPER, POOLED, STUDY, group_data, metrics, read_json, rows


FEATURE_LABELS = {"volume": "Volume signal", "high52": "52-week high proximity"}


def plot_returns(dates, experiment, reference, destination, label="Volume signal"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    days = [datetime.strptime(day, "%Y%m%d") for day in dates]
    fig, ax = plt.subplots(figsize=(8.7, 4.2), constrained_layout=True)
    for index, curve in enumerate(experiment):
        ax.plot(days, curve, color="#b7d9d4", lw=0.9,
                label=label + ", individual runs" if index == 0 else None)
    for curves, line_label, color in ((reference, "Baseline, five-run mean", "#384658"),
                                      (experiment, label + ", five-run mean", "#12645a")):
        ax.plot(days, [statistics.mean(values) for values in zip(*curves)], label=line_label, color=color, lw=1.8)
    ax.set_title("KOSPI 30 cumulative return", loc="left")
    ax.set_xlim(days[0], days[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(str(destination), dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", choices=sorted(FEATURE_LABELS), default="volume")
    feature = parser.parse_args().feature
    destination = STUDY / feature
    recent = HERE / "author_results_tf154_cpu_repeat"
    previous = read_json(STUDY / "comparison.json")
    config = read_json(recent / "run_01" / "config.json")
    assert config["runtime"][3] == "1.15.4" and not config["cuda_build"] and config["seeds"] is None
    assert previous["shared_config"] == {key: config[key] for key in COMMON_KEYS}
    dates = [row["notebook_trade_date"] for row in rows(PAPER.parent / "diagnostics" / "author_kospi_ensemble_nav.csv")]
    assert len(set(dates)) == len(dates) == 1134 and sorted(dates) == dates
    assert previous["calendar"] == {"start": dates[0], "end": dates[-1], "days": len(dates)}
    baseline, _ = group_data(recent, dates, "baseline", config)
    earlier, _ = group_data(HERE / "author_results", dates, "baseline", config)
    experiment, evidence = group_data(destination, dates, feature, config)
    historical = previous["statistics"]
    assert metrics(baseline) == historical[LATEST] and metrics(earlier + baseline) == historical[POOLED]
    experiment_stats = metrics(experiment)
    groups = {feature: experiment_stats, LATEST: historical[LATEST], POOLED: historical[POOLED]}
    if feature == "volume":
        groups.update(gap=historical["gap"], rank=historical["rank"])
    differences = {name: {
        "mean_diff_pp": experiment_stats["mean_pct"] - stats["mean_pct"],
        "sd_diff_pp": experiment_stats["sample_sd_pp"] - stats["sample_sd_pp"],
    } for name, stats in groups.items() if name != feature}
    # Check the training budget and chronological splits for every completed run.
    for index in range(1, 19):
        fold = "fold_%02d" % index
        reference = read_json(recent / "run_01" / fold / "fold.json")
        for run in sorted(destination.glob("run_*")):
            measured = read_json(run / fold / "fold.json")
            for key in ("training_steps", "train_dates", "validation_dates", "trade_dates", "turbulence_threshold"):
                assert measured[key] == reference[key], (run, fold, key)
    difference_key = feature + "_minus_reference_pp"
    report = {"primary_reference": LATEST, "secondary_reference": POOLED, "paired_runs": False,
              "calendar": previous["calendar"], "statistics": groups, difference_key: differences,
              "shared_config": previous["shared_config"], feature + "_verification": evidence}
    plot_returns(dates, experiment, baseline, destination / "comparison.png", FEATURE_LABELS[feature])
    with (destination / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "n", "mean_cumulative_return_pct", "sample_sd_pp",
                         feature + "_minus_group_mean_pp", feature + "_minus_group_sd_pp"])
        for name, stats in groups.items():
            delta = differences.get(name, {})
            writer.writerow([name, stats["n"], stats["mean_pct"], stats["sample_sd_pp"],
                             delta.get("mean_diff_pp", ""), delta.get("sd_diff_pp", "")])
    (destination / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({feature: experiment_stats, difference_key: differences}, indent=2))


if __name__ == "__main__":
    main()
