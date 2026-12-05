"""Independently reconcile historical market exposure and the trend buy filter."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    directory = parser.parse_args().result_dir
    info = json.loads((directory / "paper.json").read_text())
    source = Path(__file__).resolve().parents[4] / "data" / "eaastudrl" / "kospi30_done_data.csv"
    raw = pd.read_csv(source, usecols=["datadate", "tic", "adjcp"])
    prices = raw.pivot(index="datadate", columns="tic", values="adjcp").sort_index()
    prior = prices.shift()
    gate = prior >= prior.rolling(200, min_periods=200).mean()
    cash_by_run, invested_by_run, disallowed_buys = [], [], []
    end_year_positions, end_year_weights, last_year_gains = [], [], []
    for n in range(1,6):
        with np.load(directory/("paper_run_%02d.npz"%n)) as z:
            positions = z["posttrade_positions"]
            dates = z["dates"]
            np.testing.assert_array_equal(prices.columns.values, z["tickers"])
            marks = prices.loc[dates].to_numpy().copy()
            assert len(marks) == 18*63 and len(positions.shape) == 3
            # At the first row of each new window the archive repeats the
            # preceding close mark. There is no overnight transfer cash flow.
            marks[63::63] = marks[62:-1:63]
            invested = positions * marks[None,:,:] / z["nav"][:,:,None]
            invested_by_run.append(100*invested.mean(axis=1))
            cash_by_run.append(100*(1-invested.sum(axis=2)).mean(axis=1))
            years = dates//10000
            year_ends = np.r_[np.flatnonzero(years[1:]!=years[:-1]),len(years)-1]
            end_year_positions.append(positions[:,year_ends])
            end_year_weights.append(100*invested[:,year_ends])
            gross = z["gross_pnl"]
            last_year_gains.append((gross[2]-gross[0])[years==years[-1]].sum(axis=0)/10_000_000)
            deltas = np.diff(positions, axis=1)
            ordinary = ~z["risk"][:-1] & (np.arange(len(dates)-1)%63 != 62)
            trading_days = dates[:-1][ordinary]
            blocked = ~gate.loc[trading_days].values
            disallowed_buys.append(((deltas[:,ordinary] > 0) & blocked).sum(axis=(1,2)).tolist())
    cash = np.mean(cash_by_run,axis=0)
    weights = np.mean(invested_by_run,axis=0)
    mean_weight_delta = weights[2] - weights[0]
    counts = np.sum(disallowed_buys,axis=0)
    ends = dates[year_ends]
    end_year_positions = np.mean(end_year_positions,axis=0)
    end_year_weights = np.mean(end_year_weights,axis=0)
    last_year_gains = np.mean(last_year_gains,axis=0)
    top = np.argmax(last_year_gains)
    top_rows = [dict(date=int(day),close=float(prices.loc[day].iloc[top]),
                     shares_full=end_year_positions[0,i,top],shares_alternative=end_year_positions[2,i,top],
                     weight_full_pct=end_year_weights[0,i,top],weight_alternative_pct=end_year_weights[2,i,top])
                for i,day in enumerate(ends)]
    if info["arms"][-1] in ("half_trend","full_trend"):
        assert counts[1]==counts[2]==0
    result = dict(
        cash_pct_by_arm=dict(zip(info["arms"],cash)),
        buy_fills_below_prior_200day_average=dict(zip(info["arms"],counts.tolist())),
        top_stock_last_year_by_gross_pnl=dict(ticker=str(prices.columns[top]).zfill(6),
                                              contribution_in_last_year_pp=last_year_gains[top],year_ends=top_rows),
        mean_position_weight_change_pp={str(prices.columns[k]).zfill(6):float(mean_weight_delta[k])
                                         for k in np.argsort(-mean_weight_delta)})
    (directory / "holdings.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
