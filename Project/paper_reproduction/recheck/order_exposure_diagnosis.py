"""Audit the original 10 TF1.15.4 KOSPI accounts' cash, exposures and fills."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_results import DATA, INITIAL, read_panel, trade_action


def audit_account(run, prices, risk, volumes):
    shares = np.zeros(30)
    cash = INITIAL
    weights = []
    purchase_by_price_rank = np.zeros(30)
    inactive_buys, inactive_sells = Counter(), Counter()
    inactive_notional = turnover = nav_error = 0.0
    number_of_fills = 0
    codes = volumes.columns.to_numpy()
    for fold in sorted(run.glob("fold_*")):
        record = json.loads((fold / "fold.json").read_text(encoding="utf-8"))
        days = record["trade_dates"]
        with np.load(str(fold / "path.npz"), allow_pickle=False) as tape:
            for day_index, action in enumerate(tape["trade_actions"][:-1]):
                day = days[day_index]
                close = prices[day]
                starting_shares = shares.copy()
                liquidate = day_index > 0 and risk[day] >= record["turbulence_threshold"]
                cash = trade_action(cash, shares, close, action, liquidate)
                filled = shares - starting_shares
                notional = np.abs(filled) * close
                inactive = volumes.loc[day].to_numpy() <= 0
                inactive_buys.update(codes[inactive & (filled > 0)].tolist())
                inactive_sells.update(codes[inactive & (filled < 0)].tolist())
                number_of_fills += int(np.count_nonzero(filled))
                inactive_notional += float(notional[inactive].sum())
                turnover += float(notional.sum())
                rank = np.argsort(close)
                purchase_by_price_rank += np.maximum(filled[rank], 0) * close[rank]
                equity = cash + shares.dot(close)
                stock_weights = shares * close / equity
                weights.append((cash / equity, max(stock_weights), sum(sorted(stock_weights)[-3:])))
                next_equity = cash + shares.dot(prices[days[day_index + 1]])
                nav_error = max(nav_error, abs(record["nav"][day_index + 1] - next_equity))
        assert cash == record["last_state"][0]
        np.testing.assert_array_equal(shares, record["last_state"][31:61])
    assert len(weights) == 18 * 62 and nav_error < 0.01
    average_weights = np.asarray(weights).mean(axis=0) * 100
    return dict(run=str(run.relative_to(HERE)), order_days=len(weights),
                return_pct=100 * (record["nav"][-1] / INITIAL - 1), max_nav_error_krw=nav_error,
                mean_cash_pct=average_weights[0], mean_largest_position_pct=average_weights[1],
                mean_top_three_positions_pct=average_weights[2],
                highest_price_five_purchase_notional_pct=100 * purchase_by_price_rank[-5:].sum() / purchase_by_price_rank.sum(),
                lowest_price_five_purchase_notional_pct=100 * purchase_by_price_rank[:5].sum() / purchase_by_price_rank.sum(),
                nonzero_fills=number_of_fills, inactive_buys=inactive_buys, inactive_sells=inactive_sells,
                inactive_notional_krw=inactive_notional, turnover_krw=turnover)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prices, risk = read_panel()
    volumes = pd.read_csv(DATA, usecols=["datadate", "tic", "volume"]).pivot(index="datadate", columns="tic", values="volume")
    assert len(volumes.columns) == 30 and not volumes.isna().any().any()
    accounts = [audit_account(run, prices, risk, volumes)
                for batch in ("author_results", "author_results_tf154_cpu_repeat")
                for run in sorted((HERE / batch).glob("run_*"))]
    assert len(accounts) == 10
    keys = ("highest_price_five_purchase_notional_pct", "lowest_price_five_purchase_notional_pct",
            "mean_cash_pct", "mean_largest_position_pct", "mean_top_three_positions_pct")
    summary = {key: np.mean([a[key] for a in accounts]) for key in keys}
    summary.update(nonzero_fills=sum(a["nonzero_fills"] for a in accounts),
                   fills_with_zero_volume=sum(sum(a[k].values()) for a in accounts for k in ("inactive_buys", "inactive_sells")),
                   pooled_zero_volume_pct_of_turnover=100 * sum(a["inactive_notional_krw"] for a in accounts) / sum(a["turnover_krw"] for a in accounts))
    if args.output:
        args.output.write_text(json.dumps(dict(accounts=accounts, summary=summary), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
