"""Attribute each same-capital paper-period active return to stock P&L and charges."""
import argparse
import json
from pathlib import Path
import numpy as np

# The original account starts with KRW 1,000,000,000. One percentage point
# of that initial balance is KRW 10,000,000 regardless of subsequent growth.
KRW_PER_RETURN_POINT = 10_000_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    directory = parser.parse_args().result_dir
    experiment = json.loads((directory / "paper.json").read_text())
    gross, fees, on_gross, on_fees, episode_deltas, annual_deltas = [], [], [], [], [], []
    daily_reference = directory.parent/("results" if experiment["bank"]=="author_results_tf154_cpu_repeat"
                                      else "results_trend")
    for run in range(1, 6):
        with np.load(directory / ("paper_run_%02d.npz"%run)) as z:
            # A close trade on row t produces a fee and a mark-to-next-close
            # on row t+1 of the historical account file.
            after_risk_decision = np.r_[False, z["risk"][:-1]]
            by_stock = z["gross_pnl"][2]-z["gross_pnl"][0]
            fee_savings = z["fees"][0]-z["fees"][2]
            with np.load(daily_reference/("paper_run_%02d.npz"%run)) as control:
                np.testing.assert_array_equal(z["nav"][0], control["nav"][0])
                np.testing.assert_array_equal(z["dates"], control["dates"])
                np.testing.assert_array_equal(z["risk"], control["risk"])
            daily_difference = by_stock.sum(axis=1) + fee_savings
            years = z["dates"]//10000
            annual_labels = np.unique(years)
            annual_deltas.append([daily_difference[years==year].sum()/KRW_PER_RETURN_POINT
                                 for year in annual_labels])
            flags = z["risk"]
            starts = np.flatnonzero(flags & ~np.r_[False,flags[:-1]])
            stops = np.flatnonzero(flags & ~np.r_[flags[1:],False])
            episode_labels = [str(int(z["dates"][a])) for a in starts]
            episode_deltas.append([daily_difference[a+1:b+2].sum()/KRW_PER_RETURN_POINT
                                   for a,b in zip(starts,stops)])
            spread = (z["nav"][2,-1]-z["nav"][0,-1]) / KRW_PER_RETURN_POINT
            assert abs((by_stock.sum()+fee_savings.sum())/KRW_PER_RETURN_POINT-spread)<1.e-7
            gross.append(by_stock.sum(axis=0) / KRW_PER_RETURN_POINT)
            fees.append(fee_savings.sum() / KRW_PER_RETURN_POINT)
            on_gross.append(by_stock[after_risk_decision].sum() / KRW_PER_RETURN_POINT)
            on_fees.append(fee_savings[after_risk_decision].sum() / KRW_PER_RETURN_POINT)
            codes = z["tickers"]
    contribution = np.mean(gross, axis=0)
    total = contribution.sum()+np.mean(fees)
    arms = experiment["arms"]
    records = experiment["runs"]
    deltas = [record["metrics"][arms[2]]["return_pct"] - record["metrics"][arms[0]]["return_pct"]
              for record in records]
    fixed_cohort_delta = np.mean([r["metrics"][arms[1]]["return_pct"] - r["metrics"][arms[0]]["return_pct"]
                                 for r in records])
    summary = dict(arms=[experiment["arms"][0],experiment["arms"][2]],
                   difference_pp=total,gross_pp=contribution.sum(),fee_saving_pp=np.mean(fees),
                   paired_difference_pp=deltas, improved_runs=sum(d>0 for d in deltas),
                   different_selected_models=sum(fold["full"]!=fold["half"] for r in records for fold in r["folds"]),
                   total_model_selections=sum(len(r["folds"]) for r in records),
                   change_keeping_control_winner_pp=fixed_cohort_delta,
                   further_change_from_alternative_sharpe_winners_pp=np.mean(deltas)-fixed_cohort_delta,
                   risk_episode_pnl_pp=dict(zip(episode_labels,np.mean(episode_deltas,axis=0))),
                   calendar_year_pnl_contribution_pp={str(y):v for y,v in zip(annual_labels,np.mean(annual_deltas,axis=0))},
                   difference_on_risk_decisions_pp=np.mean(on_gross)+np.mean(on_fees),
                   difference_on_other_decisions_or_overnight_rollover_pp=total-np.mean(on_gross)-np.mean(on_fees),
                   by_stock_gross_pp={str(codes[i]).zfill(6):contribution[i] for i in np.argsort(-contribution)})
    (directory/"attribution.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
