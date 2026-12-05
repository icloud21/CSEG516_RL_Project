"""Export one row per matched seed and execution scenario from the archived accounts."""
import csv
from datetime import datetime
from pathlib import Path

from verify_report import PAIR_COLS, SEEDS, account_metrics, check_integrity, trajectories


def main():
    check_integrity()
    scenarios = (
        ("original", "same_close", "notebook_close", "notebook", PAIR_COLS),
        ("original", "next_open", "open_early_10bp", "early", PAIR_COLS + ["hold"]),
        ("follow_up", "next_open", "open_late_10bp", "late", PAIR_COLS + ["hold"]),
    )
    rows = []
    for period, execution, source, calendar, columns in scenarios:
        days, nav = trajectories(source, calendar, columns)
        start, end = [datetime.strptime(str(day), "%Y%m%d").date() for day in (days[0], days[-1])]
        returns, drawdowns = account_metrics(nav[:, :len(PAIR_COLS)])
        for share_index, seed in enumerate(SEEDS):
            won_index = share_index + len(SEEDS)
            metrics = (returns[share_index], returns[won_index], returns[won_index] - returns[share_index],
                       drawdowns[share_index], drawdowns[won_index])
            rows.append([period, execution, start, end, seed, *[f"{value:.6f}" for value in metrics]])

    path = Path(__file__).resolve().parents[1] / "reports" / "paired-seed-results.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["period", "execution", "start_date", "end_date", "seed",
                         "share_return_pct", "won_return_pct", "won_minus_share_pp",
                         "share_max_drawdown_pct", "won_max_drawdown_pct"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matched seed pairs to {path.name}.")


if __name__ == "__main__":
    main()
