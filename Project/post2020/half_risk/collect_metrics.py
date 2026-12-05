"""Collect the completed five-account comparisons with the selection protocol identified."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECENT = ROOT / 'results'
PAPER = ROOT / 'paper'


def load(path):
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def main():
    rows = []
    paper_period = '2016-01-05 ~ 2020-08-14 (공개 코드)'
    recent_period = '2020-09-01 ~ 2025-12-30'

    def append(period, arm, protocol, metrics, reference=None):
        mean = metrics['mean_return_pct']
        rows.append([period, arm, protocol, mean, metrics['sample_sd_pp'],
                     metrics['mean_mdd_pct'], (mean-reference) if reference is not None else ''])

    historical = load(PAPER/'results'/'paper.json')['summary']
    hist_base = historical['full']['mean_return_pct']
    append(paper_period, '논문 표 4 앙상블', '저자 계좌 5개', historical['author_archives'])
    append(paper_period, '전량 청산', '재현 기준', historical['full'], hist_base)
    for folder, title in [('results','절반 매도'), ('results_cap','절반 매도 + 20% 매수 한도'),
                          ('results_trend','절반 매도 + 200일선 매수 조건'),
                          ('results_full_trend','전량 청산 + 200일선 매수 조건'),
                          ('results_notional','절반 매도 + 원화 주문'),
                          ('results_full_notional','전량 청산 + 원화 주문')]:
        run = load(PAPER/folder/'paper.json')
        assert run['summary']['full'] == historical['full']
        for key, protocol in zip(run['arms'][1:], ['기존 샤프 승자 고정', '해당 규칙으로 샤프 재선발']):
            append(paper_period, title, protocol, run['summary'][key], hist_base)
    second = PAPER / 'author_results'
    second_ref = load(second/'results_trend'/'paper.json')['summary']['full']
    second_base = second_ref['mean_return_pct']
    append(paper_period, '전량 청산', '독립 재학습 기준', second_ref, second_base)
    for folder, title in [('results_trend','절반 매도 + 200일선 매수 조건'),
                          ('results_full_notional','전량 청산 + 원화 주문')]:
        run = load(second/folder/'paper.json')
        for key, protocol in zip(run['arms'][1:], ['독립 재학습 · 기존 승자 고정', '독립 재학습 · 샤프 재선발']):
            append(paper_period, title, protocol, run['summary'][key], second_base)

    recent = load(RECENT/'summary.json')
    recent_base = recent['full']['mean_return_pct']
    append(recent_period, '전량 청산', '재현 기준', recent['full'], recent_base)
    append(recent_period, '절반 매도', '기존 샤프 승자 고정', recent['fixed_half'], recent_base)
    append(recent_period, '절반 매도', '해당 규칙으로 샤프 재선발', recent['reselected_half'], recent_base)
    for variant, title in [('half_cap20','절반 매도 + 20% 매수 한도'),
                           ('half_sma200','절반 매도 + 200일선 매수 조건'),
                           ('full_sma200','전량 청산 + 200일선 매수 조건'),
                           ('half_won_orders','절반 매도 + 원화 주문'),
                           ('full_won_orders','전량 청산 + 원화 주문')]:
        fixed = load(RECENT/('fixed_'+variant)/'summary.json')['summary']
        assert fixed['full']['mean_return_pct'] == recent_base
        append(recent_period, title, '기존 샤프 승자 고정', fixed[variant], recent_base)
        if variant != 'half_cap20':
            rescored = load(RECENT/('reselected_'+variant)/'summary.json')['summary']
            assert rescored['fixed_overlay']['mean_return_pct'] == fixed[variant]['mean_return_pct']
            append(recent_period, title, '해당 규칙으로 샤프 재선발', rescored['reselected_overlay'], recent_base)
    passive = load(RECENT/'attribution.json')['equal_weight_buy_hold']
    rows.append([recent_period, '30종목 최초 동일 금액 매수 후 보유', '시장 비교용 단일 계좌',
                 passive['return_pct'], '', passive['mdd_pct'], ''])
    with (RECENT/'전체비교.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['평가 기간','거래 방식','모델 선발','평균 누적수익률(%)',
                         '실행 간 표본 표준편차(%p)','평균 최대낙폭(%)','동일 기간 전량 청산 기준 대비(%p)'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
