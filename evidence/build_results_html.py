"""Build the offline HTML supplement from the archived daily account values."""
from html import escape
from pathlib import Path

import numpy as np

from verify_report import (
    DATA, PAIR_COLS, SEEDS, START, T_DF4, account_metrics, check_integrity,
    market_time_interval, rows, trajectories,
)


STYLE = """
:root { color-scheme: light; --ink: #172f35; --muted: #435c63; --line: #c7d5d4; }
* { box-sizing: border-box; }
body { margin: 0; background: #f5f7f4; color: var(--ink); font: 16px/1.65 "Malgun Gothic", sans-serif; word-break: keep-all; }
main { width: min(100%, 940px); margin: auto; padding: 44px 28px 60px; }
header { padding-bottom: 12px; border-bottom: 3px solid #176256; }
h1, h2 { margin: 0; line-height: 1.35; letter-spacing: -.035em; }
h1 { font-size: clamp(26px, 5vw, 38px); }
h2 { font-size: 23px; }
section { padding: 28px 0 8px; }
p { margin: 10px 0; }
.meta, .note { color: var(--muted); font-size: 14px; }
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 15px; font-variant-numeric: tabular-nums; }
caption { text-align: left; padding: 0 0 7px; font-weight: 700; }
th, td { text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child { text-align: left; }
thead th { background: #e2ece7; font-weight: 600; }
tbody th { font-weight: 500; }
details { padding: 9px 12px; border: 1px solid var(--line); border-radius: 5px; background: #fff; }
summary { color: #14574f; font-weight: 700; cursor: pointer; }
footer { margin-top: 28px; border-top: 1px solid var(--line); padding-top: 10px; }
@media (max-width: 600px) { main { padding: 24px 14px 36px; } th, td { padding: 7px; } }
@media print { body { background: white; } main { width: 100%; padding: 0; } section { break-inside: avoid; } }
"""


def table(caption, headers, records):
    headings = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = []
    for label, *values in records:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
        body.append(f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>')
    return (f'<div class="table-wrap"><table><caption>{escape(caption)}</caption>'
            f'<thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def signed(value, places=2):
    return f"{value:+.{places}f}".replace("-", "−")


def replication():
    authors = rows(DATA / "author_endpoints.csv")
    original = np.array([100 * (float(r["last_20200814"]) / float(r["first_20160105"]) - 1)
                         for r in authors])
    cols = [f"batch{batch}_run{run}" for batch in (1, 2) for run in range(1, 6)]
    _, independent = trajectories("independent_close", "notebook", cols)
    independent_returns, _ = account_metrics(independent)
    _, paired = trajectories("notebook_close", "notebook", PAIR_COLS)
    paired_shares, _ = account_metrics(paired[:, :len(SEEDS)])
    records = []
    for label, returns, precision in (("저자가 공개한 계좌", original, 3),
            ("독립 재학습", independent_returns, 2), ("주문 단위 비교용 주수 주문", paired_shares, 2)):
        records.append((label, len(returns), signed(returns.mean(), precision), f"{returns.std(ddof=1):.2f}"))
    return table("종가 체결 계좌의 누적수익률", ["계좌", "실행 수", "평균 (%)", "표본 표준편차 (%p)"], records)


def scenario(title, archive, calendar, has_hold):
    cols = PAIR_COLS + (["hold"] if has_hold else [])
    days, nav = trajectories(archive, calendar, cols)
    gains, mdd = account_metrics(nav)
    n = len(SEEDS)
    differences = gains[n:2*n] - gains[:n]
    records = []
    for label, group in (("주수 주문", slice(0, n)), ("원화 주문", slice(n, 2*n))):
        returns = gains[group]
        records.append((label, signed(returns.mean()), f"{returns.std(ddof=1):.2f}", signed(mdd[group].mean())))
    if has_hold:
        records.append(("동일금액 매수 후 보유", signed(gains[-1]), "단일 계좌", signed(mdd[-1])))
        log_returns = np.diff(np.log(np.vstack([np.full(2*n, START), nav[:, :2*n]])), axis=0)
        limits = market_time_interval(log_returns)
        interval_label = "동일한 시드를 고정하고 거래일을 20일 단위로 묶어 재표집한"
    else:
        radius = T_DF4 * differences.std(ddof=1) / np.sqrt(n)
        limits = (differences.mean() - radius, differences.mean() + radius)
        interval_label = "다섯 시드의 대응표본 t 분포를 사용한"
    paired_rows = []
    for i, seed in enumerate(SEEDS):
        paired_rows.append((seed, signed(gains[i]), signed(gains[n+i]), signed(differences[i]),
                            signed(mdd[i]), signed(mdd[n+i])))
    summary = table("전략별 성과", ["전략", "평균 누적수익률 (%)", "표본 표준편차 (%p)", "평균 최대낙폭 (%)"], records)
    pairs = table("같은 시드에서 학습한 두 전략의 계좌", ["시드", "주수 수익률 (%)", "원화 수익률 (%)",
                  "차이 (%p)", "주수 최대낙폭 (%)", "원화 최대낙폭 (%)"], paired_rows)
    date_range = " – ".join(f"{str(day)[:4]}.{str(day)[4:6]}.{str(day)[6:]}" for day in (days[0], days[-1]))
    return f'''<section><h2>{escape(title)}</h2><p class="meta">{date_range} · {len(days):,}거래일</p>
{summary}<p>같은 시드 {n}쌍 중 <strong>{np.count_nonzero(differences > 0)}쌍</strong>에서 원화 주문의 수익률이 높았다.
평균 수익률 차이는 <strong>{signed(differences.mean())}%p</strong>였다.</p>
<p class="note">{interval_label} 수익률 차이의 95% 신뢰구간은 [{signed(limits[0])}, {signed(limits[1])}]%p였다.</p>
<details open><summary>시드별 수익률과 최대낙폭</summary>{pairs}</details></section>'''


def main():
    check_integrity()
    comparisons = [
        scenario("원 논문 기간 · 당일 종가 체결", "notebook_close", "notebook", False),
        scenario("원 논문 기간 · 다음 거래일 시가 체결", "open_early_10bp", "early", True),
        scenario("후속 기간 · 다음 거래일 시가 체결", "open_late_10bp", "late", True),
    ]
    document = f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KOSPI 30종목 주문 단위별 실험 결과</title><style>{STYLE}</style></head>
<body><main><header><h1>KOSPI 30종목 주문 단위별 실험 결과</h1>
<p>같은 강도의 신호로 같은 주식 수를 주문하는 전략과 비슷한 원화 금액을 주문하는 전략을 비교했다.
각 전략은 초기 자산 10억 원에서 시작했고, 매수와 매도 때 각각 거래대금의 0.10%를 차감했다.</p></header>
<section><h2>논문 표 4의 재현</h2><p>저자가 공개한 계좌는 종가를 기준으로 2016.01.05부터 2020.08.14까지 집계했다.
공개 자료로 당시 모델 가중치와 초기 난수 상태, 한국 거래 환경 구현 전체를 확인할 수 없었다.
독립 재학습에서는 공개 학습 함수와 복원한 거래 환경을 사용했다.
주문 방식 비교에는 별도로 같은 시드 다섯 개를 사용했다.</p>{replication()}</section>
{"".join(comparisons)}
<footer><p>각 전략의 누적수익률(%)은 (최종 자산 ÷ 초기 자산 − 1) × 100으로 계산했다.
표준편차는 시드별 누적수익률의 표본 표준편차다. 최대낙폭은 계좌별 고점 대비 최저 하락률을 구해 평균했다.
동일금액 매수 후 보유 값은 같은 30종목을 보유한 단일 계좌에서 계산했다.</p>
<p class="note">다음 시가 모의실험에서는 전일 종가까지의 정보로 주문을 정했다. 시가와 당일 총거래량으로 거래 가능일을 사후 판별했다.
원 논문 기간의 셀트리온은 원자료의 거래량이 0으로 기록된 날을 별도 일봉과 대조했다. 이 기준은 개장 시점의 실제 체결 여부와 다를 수 있다.
후속 기간에는 원화 주문보다 단순 보유의 수익률이 높았으며, 시가 체결 두 기간의 블록 신뢰구간은 모두 0을 포함했다.</p>
</footer></main></body></html>
'''
    output = Path(__file__).resolve().parents[1] / "experiment_results.html"
    with output.open("w", encoding="utf-8", newline="\n") as file:
        file.write(document)
    print(f"Wrote {output.name}.")


if __name__ == "__main__":
    main()
