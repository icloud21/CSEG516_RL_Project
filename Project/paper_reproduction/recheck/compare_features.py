"""Compare the two 211-input CPU experiments with the existing 181-input runs."""
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

from compare_baselines import HERE, PAPER, check_model_files, lineage, rows


STUDY = HERE / "features_tf154"
COMMON_KEYS = ("source_revision", "source_blobs", "data_sha256", "env_sha256", "runtime",
               "seeds", "replicas", "rcall_num_cpu", "cuda_build")
LATEST = "baseline_recent"
POOLED = "baseline_all_ten"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_data(folder, dates, feature, baseline_config):
    """Read five audited paths on a common calendar and check the experiment identity."""
    expected_runs = [folder / ("run_%02d" % n) for n in range(1, 6)]
    assert sorted(folder.glob("run_*")) == expected_runs
    configs = [read_json(r / "config.json") for r in expected_runs]
    dimensions = 181 if feature == "baseline" else 211
    for config in configs:
        assert all(config[k] == baseline_config[k] for k in COMMON_KEYS), folder
        assert config.get("feature", "baseline") == feature
        assert config.get("state_dim", 181) == dimensions
        if feature != "baseline":
            inputs = config["feature_inputs"]
            assert inputs["name"] == feature and inputs["columns"] == [181, 211]
            assert inputs["data_sha256"] == baseline_config["data_sha256"]
            assert inputs["shape"][1] == len(inputs["tickers"]) == 30
            assert len(inputs["block_float32_le_sha256"]) == 64 and config["feature_code_sha256"]
            for key in ("feature_inputs", "feature_code_sha256", "adapter_sha256"):
                assert config[key] == configs[0][key], (folder, key)
    curves = lineage(folder, dates)
    verified = [r for r in rows(folder / "verified_returns.csv") if r["source"] == "retrained"]
    assert [int(r["repeat"]) for r in verified] == list(range(1, 6))
    for row, curve in zip(verified, curves):
        assert curve[0] == 0 and all(math.isfinite(v) for v in curve)
        assert abs(float(row["cumulative_return_pct"]) - curve[-1]) < 1e-8
    max_error = max(float(r["max_daily_nav_error_krw"]) for r in verified)
    assert 0 <= max_error <= 0.02
    evidence = {"folder": str(folder.relative_to(HERE)), "features": feature, "input_dimension": dimensions,
                "audited_daily_marks": len(dates) * len(curves), "max_replay_error_krw": max_error}
    if feature != "baseline":
        evidence["input_provenance"] = configs[0]["feature_inputs"]
        evidence["feature_code_sha256"] = configs[0]["feature_code_sha256"]
        evidence["adapter_sha256"] = configs[0]["adapter_sha256"]
        evidence.update(check_model_files(folder))
    return curves, evidence


def metrics(curves):
    values = [curve[-1] for curve in curves]
    return {"n": len(values), "mean_pct": statistics.mean(values),
            "sample_sd_pp": statistics.stdev(values), "returns_pct": values}


def plot_groups(dates, groups, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter

    days = [datetime.strptime(d, "%Y%m%d") for d in dates]
    fig, (daily, final) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [2.25, 1]})
    series = ((LATEST, "Baseline", "#364152"), ("gap", "Opening gap", "#a94c25"),
              ("rank", "Prior-return rank", "#19766c"))
    for index, (key, label, color) in enumerate(series):
        curves = groups[key]
        daily.plot(days, [statistics.mean(v) for v in zip(*curves)], label=label,
                   color=color, linewidth=1.8)
        endpoints = sorted(curve[-1] for curve in curves)
        offsets = (-.10, -.05, 0, .05, .10)
        final.scatter([index + off for off in offsets], endpoints, s=31, color=color, alpha=.78)
        final.hlines(statistics.mean(endpoints), index-.30, index+.30, color=color, lw=2.5)
    daily.set_title("Mean cumulative return", loc="left")
    daily.xaxis.set_major_locator(mdates.YearLocator())
    daily.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    daily.set_xlim(days[0], days[-1])
    daily.legend(frameon=False)
    final.set_title("Five final returns and their mean", loc="left")
    final.set_xticks([0, 1, 2])
    final.set_xticklabels(["Baseline", "Gap", "Rank"])
    final.set_xlim(-.55, 2.55)
    for ax in (daily, final):
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(str(path), dpi=155)
    plt.close(fig)


def main():
    recent = HERE / "author_results_tf154_cpu_repeat"
    reference = read_json(recent / "run_01" / "config.json")
    assert reference["runtime"][3] == "1.15.4" and reference["cuda_build"] is False
    assert reference["seeds"] is None and reference["rcall_num_cpu"] == "1"
    calendar = rows(PAPER.parent / "diagnostics" / "author_kospi_ensemble_nav.csv")
    dates = [r["notebook_trade_date"] for r in calendar]
    assert len(dates) == 1134 and dates == sorted(set(dates))
    assert (dates[0], dates[-1]) == ("20160105", "20200814")

    cohorts = ((LATEST, recent, "baseline"), ("gap", STUDY / "gap", "gap"),
               ("rank", STUDY / "rank", "rank"), ("baseline_earlier", HERE / "author_results", "baseline"))
    groups, audits = {}, {}
    for key, folder, feature in cohorts:
        groups[key], audits[key] = group_data(folder, dates, feature, reference)
    for key in ("feature_code_sha256", "adapter_sha256"):
        assert audits["gap"][key] == audits["rank"][key]
    gap_inputs, rank_inputs = audits["gap"]["input_provenance"], audits["rank"]["input_provenance"]
    for key in ("tickers", "shape", "calculation_sha256"):
        assert gap_inputs[key] == rank_inputs[key]
    assert gap_inputs["block_float32_le_sha256"] != rank_inputs["block_float32_le_sha256"]
    groups[POOLED] = groups["baseline_earlier"] + groups[LATEST]
    results = {key: metrics(curves) for key, curves in groups.items()}
    comparisons = {}
    for feature in ("gap", "rank"):
        comparisons[feature] = {}
        for target in (LATEST, POOLED):
            comparisons[feature][target] = {
                "mean_diff_pp": results[feature]["mean_pct"] - results[target]["mean_pct"],
                "sd_diff_pp": results[feature]["sample_sd_pp"] - results[target]["sample_sd_pp"]}
    report = {"calendar": {"start": dates[0], "end": dates[-1], "days": len(dates)},
              "primary_reference": LATEST, "secondary_reference": POOLED,
              "pooled_order": ["baseline_earlier", LATEST], "paired_runs": False,
              "statistics": results, "differences": comparisons, "verified_groups": audits,
              "shared_config": {k: reference[k] for k in COMMON_KEYS}}
    plot_groups(dates, groups, STUDY / "comparison.png")
    with (STUDY / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "n", "mean_cumulative_return_pct", "sample_sd_pp",
                         "delta_mean_vs_recent_baseline_pp", "delta_sd_vs_recent_baseline_pp",
                         "delta_mean_vs_pooled_baseline_pp", "delta_sd_vs_pooled_baseline_pp"])
        for key in (LATEST, "gap", "rank", POOLED, "baseline_earlier"):
            stats = results[key]
            differences = []
            for target in (LATEST, POOLED):
                comp = comparisons.get(key, {}).get(target, {})
                differences.extend([comp.get("mean_diff_pp", ""), comp.get("sd_diff_pp", "")])
            writer.writerow([key, stats["n"], stats["mean_pct"], stats["sample_sd_pp"]] + differences)
    (STUDY / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"statistics": results, "differences": comparisons}, indent=2))


if __name__ == "__main__":
    main()
