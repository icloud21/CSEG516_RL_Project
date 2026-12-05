"""Compare archived and reproduced orders at the first trade and the 16th block."""
import argparse
import csv
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "archive_checks"))
from check_orders import REV, archive_values, directory, file_text
from verify_results import AUTHOR, FEES, INITIAL, read_panel, trade_action


def archive_block(run, fold, checkout, rows):
    prefix = directory("table4", run)
    suffix = "_trade_ensemble_{}.csv".format((fold + 1) * 63)
    orders = list(csv.DictReader(io.StringIO(file_text(checkout, prefix + "kospi_account_tradescnt" + suffix))))
    pnl = archive_values(file_text(checkout, prefix + "kospi_account_rewards" + suffix))
    dates = [int(r["notebook_trade_date"]) for r in rows]
    nav = [float(r["run_{}_krw".format(run)]) for r in rows]
    assert len(orders) == len(pnl) == 62
    assert [int(r["date"]) for r in orders] == dates[1:]
    assert all(int(r["buy"]) + int(r["sell"]) == int(r["trade"]) for r in orders)
    np.testing.assert_allclose(np.diff(nav)[int(fold > 1):], pnl[int(fold > 1):], rtol=0, atol=.00001)
    return (dict(buys=int(orders[0]["buy"]), sells=int(orders[0]["sell"]), step_net_won=pnl[0]),
            dict(buys=sum(int(r["buy"]) for r in orders), sells=sum(int(r["sell"]) for r in orders),
                 sum_step_net_won=sum(pnl), handoff_mark_change_won=nav[-1]-nav[0]-sum(pnl),
                 start_won=nav[0], end_won=nav[-1]))


def reproduced_block(folder, fold, prices, risk):
    name = "fold_{:02d}"
    block = folder / name.format(fold)
    rec = json.loads((block / "fold.json").read_text())
    if fold == 1:
        cash, shares = INITIAL, np.zeros(30)
    else:
        last = json.loads((folder / name.format(fold - 1) / "fold.json").read_text())["last_state"]
        cash, shares = last[0], np.array(last[31:61])
    dates, nav, threshold = rec["trade_dates"], rec["nav"], rec["turbulence_threshold"]
    daily = []
    with np.load(str(block / "path.npz")) as f:
        for i, action in enumerate(f["trade_actions"][:-1]):
            price, nxt = prices[dates[i]], prices[dates[i + 1]]
            prior = shares.copy()
            before = cash + np.dot(shares, price)
            risk_stop = i > 0 and risk[dates[i]] >= threshold
            buy_side = ((action * 10).astype(int) > 3) & (not risk_stop)
            eligible = np.count_nonzero(buy_side)
            cash = trade_action(cash, shares, price, action, risk_stop)
            after = cash + np.dot(shares, nxt)
            assert abs(after - nav[i + 1]) < .00001
            changes = shares - prior
            # The public successor increments its buy counter on a buy-side call,
            # including a zero-quantity buy when cash is exhausted. Track these
            # separately because the original 2022 counter source is missing.
            # The literal historical cash // price rule may give -1 following
            # a full-cash buy whose commission takes cash below zero.
            assert not np.any(changes[~buy_side] > 0)
            fee = FEES * (np.dot(changes[buy_side], price[buy_side])
                          - np.dot(changes[~buy_side], price[~buy_side]))
            gain = np.dot(shares, nxt - price)
            assert abs(after - before - (gain - fee)) < .00001
            daily.append(dict(buys_filled=int(np.count_nonzero(changes > 0)),
                              buys_eligible=int(eligible), sells=int(np.count_nonzero(changes[~buy_side] < 0)),
                              zero_quantity_buys=int(np.count_nonzero(changes[buy_side] == 0)),
                              negative_quantity_buys=int(np.count_nonzero(changes[buy_side] < 0)),
                              fee_won=fee, gross_holdings_gain_won=gain, step_net_won=after-before))
    assert len(daily) == 62
    np.testing.assert_array_equal(shares, rec["last_state"][31:61])
    np.testing.assert_allclose(cash, rec["last_state"][0], atol=.00001, rtol=0)
    total = {key: sum(d[key] for d in daily) for key in daily[0]}
    step_total = total.pop("step_net_won")
    total.update(sum_step_net_won=step_total, handoff_mark_change_won=nav[-1]-nav[0]-step_total,
                 start_won=nav[0], end_won=nav[-1])
    return daily[0], total


def summarize(runs):
    daily = [day for day, _ in runs]
    blocks = [block for _, block in runs]
    sums = {k: mean(r[k] for r in blocks) for k in blocks[0]}
    sums["net_change_won"] = sums["end_won"] - sums["start_won"]
    sums["pooled_block_return_pct"] = 100 * sums["net_change_won"] / sums["start_won"]
    return dict(first_day_per_run=daily, block16_mean_per_account=sums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    prices, risk = read_panel()
    with AUTHOR.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    results = {"author_revision": REV, "initial_order_date": "20160105", "initial_next_mark": "20160106",
               "block16": ["20191113", "20200214"], "block16_order_days": 62}
    with ThreadPoolExecutor(5) as pool:
        def source_run(i):
            first, _ = archive_block(i, 1, args.checkout, rows[:63])
            _, block = archive_block(i, 16, args.checkout, rows[15*63:16*63])
            return first, block
        results["published"] = summarize(list(pool.map(source_run, range(1, 6))))
    for name, source in (("tf154", "author_results"), ("tf150", "author_results_tf150")):
        runs = []
        for run in sorted((HERE / source).glob("run_*")):
            first, _ = reproduced_block(run, 1, prices, risk)
            _, block = reproduced_block(run, 16, prices, risk)
            runs.append((first, block))
        assert len(runs) == 5
        results[name] = summarize(runs)
        published = results["published"]["block16_mean_per_account"]
        retrained = results[name]["block16_mean_per_account"]
        benchmark_rate = published["pooled_block_return_pct"] / 100
        common_rate = (published["start_won"] - retrained["start_won"]) * benchmark_rate
        residual = retrained["start_won"] * (benchmark_rate - retrained["pooled_block_return_pct"] / 100)
        gap = published["net_change_won"] - retrained["net_change_won"]
        assert abs(gap - common_rate - residual) < .00001
        results[name]["block16_gain_gap_with_author_rate_reference_won"] = {
            "total": gap, "starting_assets_at_author_pooled_rate": common_rate,
            "within_block_rate_at_retrained_starting_assets": residual}
    (HERE / "order_gap_diagnosis.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
