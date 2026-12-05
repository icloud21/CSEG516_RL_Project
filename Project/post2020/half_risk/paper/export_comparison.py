"""Export the two independently trained paper-period cohorts to one compact table."""
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PRIMARY = "author_results_tf154_cpu_repeat"
SECONDARY = "author_results"


def main():
    source = (("results","results_cap","results_trend","results_full_trend","results_notional","results_full_notional"),
              ("results_trend","results_full_notional"))
    rows = []
    for bank,dirs in zip((PRIMARY,SECONDARY),source):
        root = HERE if bank==PRIMARY else HERE/bank
        control = None
        for folder in dirs:
            experiment = json.loads((root/folder/"paper.json").read_text())
            assert experiment["bank"] == bank
            arms = experiment["arms"]
            stats = experiment["summary"]
            if not rows:
                published = stats["author_archives"]
                rows.append(("authors","published","",5,published["mean_return_pct"],published["sample_sd_pp"],
                             published["mean_mdd_pct"],"",""))
            if control is None:
                control = stats["full"]
                rows.append((bank,"full","reselected",5,control["mean_return_pct"],control["sample_sd_pp"],
                             control["mean_mdd_pct"],0,""))
            assert stats["full"] == control
            for index,choice in ((1,"baseline_winner_fixed"),(2,"reselected")):
                arm_stat = stats[arms[index]]
                improvements = sum(run["metrics"][arms[index]]["return_pct"]>run["metrics"]["full"]["return_pct"]
                                   for run in experiment["runs"])
                rows.append((bank,arms[2],choice,5,arm_stat["mean_return_pct"],arm_stat["sample_sd_pp"],
                             arm_stat["mean_mdd_pct"],arm_stat["mean_return_pct"]-control["mean_return_pct"],improvements))
    with (HERE/"paper_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(("training_bank","rule","selection","runs","mean_return_pct","sample_sd_pp",
                      "mean_mdd_pct","paired_gain_vs_full_pp","improved_runs"))
        out.writerows(rows)
    print("Exported",len(rows),"rows.")


if __name__=="__main__":
    main()
