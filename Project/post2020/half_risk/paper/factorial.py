"""Decompose a normal-day trading rule and half sales on the same five banks."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy",choices=("notional","trend"),default="notional")
    policy = parser.parse_args().policy
    sources = {"raw_full": ("results",0), "raw_half": ("results",2),
               "new_full": ("results_full_"+policy,2), "new_half": ("results_"+policy,2)}
    contrasts = {"half_vs_full_original": ("raw_half","raw_full"),
                 "half_vs_full_with_"+policy: ("new_half","new_full"),
                 policy+"_vs_original_with_full": ("new_full","raw_full"),
                 policy+"_vs_original_with_half": ("new_half","raw_half"),
                 "both_changes_vs_original": ("new_half","raw_full")}
    result = {}
    for model_choice, variant_column in (("same_full_winners",1),("reselected",2)):
        metrics = {c:[] for c in contrasts}
        gross = {c:[] for c in contrasts}
        fees = {c:[] for c in contrasts}
        for run in range(1,6):
            nav, stock_pnl, costs = {}, {}, {}
            for cell,(folder,col) in sources.items():
                with np.load(HERE/folder/("paper_run_%02d.npz"%run)) as data:
                    account = variant_column if col else 0
                    nav[cell] = data["nav"][account]
                    stock_pnl[cell] = data["gross_pnl"][account].sum(axis=0)
                    costs[cell] = data["fees"][account].sum()
                    tickers = data["tickers"]
                    np.testing.assert_array_equal(nav["raw_full"],data["nav"][0])
            for key,(left,right) in contrasts.items():
                diff = (nav[left][-1]-nav[right][-1])/10_000_000
                by_stock = (stock_pnl[left]-stock_pnl[right])/10_000_000
                fee_saving = (costs[right]-costs[left])/10_000_000
                np.testing.assert_allclose(by_stock.sum()+fee_saving,diff,atol=1.e-7)
                metrics[key].append(diff)
                gross[key].append(by_stock)
                fees[key].append(fee_saving)
        view = {}
        for key in contrasts:
            attribution = np.mean(gross[key],axis=0)
            view[key] = dict(paired_differences_pp=metrics[key],mean_difference_pp=np.mean(metrics[key]),
                             improved_runs=int(np.count_nonzero(np.array(metrics[key])>0)),
                             mean_fee_saving_pp=np.mean(fees[key]),
                             by_stock_gross_pp={str(tickers[k]).zfill(6):attribution[k] for k in np.argsort(-attribution)})
        view["additive_interaction_pp"] = np.mean(metrics["half_vs_full_with_"+policy]) - np.mean(metrics["half_vs_full_original"])
        result[model_choice] = view
    target = "order_size_and_liquidation.json" if policy=="notional" else "trend_and_liquidation.json"
    (HERE/target).write_text(json.dumps(result,indent=2))
    print({k:v["mean_difference_pp"] for k,v in result["reselected"].items() if k in contrasts})


if __name__=="__main__":
    main()
