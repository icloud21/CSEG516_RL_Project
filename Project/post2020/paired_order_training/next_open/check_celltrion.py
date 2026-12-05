"""Verify Celltrion tradability using independent Naver observations on affected dates."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parent
RAW = BASE / "celltrion_naver_20150901_20180209.txt"
PANEL = BASE.parents[3] / "data" / "post2020" / "panel.csv"
URL = ("https://api.finance.naver.com/siseJson.naver?symbol=068270&requestType=1"
       "&startTime=20150901&endTime=20180209&timeframe=day")


def main():
    raw = RAW.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "cd0e55891f6943bb21edc3dce2bd10a6614191059cba5ab8da6e4eaa6dd79ea7"
    observations = ast.literal_eval(raw.decode("utf-8-sig").strip())
    market_data = {int(date): (op, hi, lo, close, vol)
                   for date, op, hi, lo, close, vol, _ in observations[1:]}
    assert len(observations) - 1 == len(market_data)
    dates, price_ratios, volumes = [], [], []
    with PANEL.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = int(row["datadate"])
            if int(row["tic"]) != 68270 or not 20151002 <= day <= 20180208:
                continue
            if float(row["volume"]) != 0 or float(row["open"]) <= 0:
                continue
            external_open, high, low, close, volume = market_data[day]
            assert external_open > 0 and volume > 0
            assert float(row["high"]) > float(row["low"]) and high > low
            dates.append(day)
            price_ratios.append(float(row["open"]) / external_open)
            volumes.append(volume)
    assert len(dates) == len(set(dates)) == 579 and dates == sorted(dates)
    assert sum(day >= 20160104 for day in dates) == 517
    assert max(price_ratios) / min(price_ratios) - 1 < 0.0002
    evidence = {
        "ticker": "068270", "source_url": URL, "source_file": RAW.name, "source_sha256": digest,
        "purpose": "Confirm a nonzero observed opening and traded volume. Only the fill eligibility flag changes. "
                   "All policy observations, opening execution prices and closing valuation prices use the original panel.",
        "validation_or_trade_count": len(dates), "evaluation_session_count": 517,
        "evaluation_fill_session_count_after_20160104": 516, "volume_min": min(volumes),
        "volume_max": max(volumes), "panel_to_vendor_open_ratio_min": min(price_ratios),
        "panel_to_vendor_open_ratio_median": statistics.median(price_ratios),
        "panel_to_vendor_open_ratio_max": max(price_ratios), "confirmed_dates": dates
    }
    out = BASE / "celltrion_tradability.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(len(dates), "verified dates across validation and trading.")


if __name__ == "__main__":
    main()
