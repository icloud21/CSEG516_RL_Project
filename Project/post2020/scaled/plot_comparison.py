"""Check both reported arms against the daily accounts, then plot their average returns."""
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
CASH = 1_000_000_000


def main():
    with (OUT/'paired_daily.csv').open() as f:
        daily = list(csv.DictReader(f))
    summary = json.loads((OUT/'summary.json').read_text())
    curves = {'raw': [], 'scaled': []}
    mdds = {'raw': [], 'scaled': []}
    dates = None
    for pair, stream in enumerate((1, 4, 7, 10, 13), 1):
        rows = [r for r in daily if int(r['pair']) == pair]
        assert len(rows) == 1307 and all(int(r['stream']) == stream for r in rows)
        day = [int(r['date']) for r in rows]
        if dates is None:
            dates = day
        assert day == dates and day[0] == 20200901 and day[-1] == 20251230
        with np.load(str(HERE.parent/'results'/('pair_%02d' % pair)/'single.npz')) as saved:
            np.testing.assert_array_equal(dates, saved['date'])
            np.testing.assert_allclose([float(r['raw_nav']) for r in rows], saved['equity'], rtol=0, atol=.01)
        for arm in curves:
            nav = np.array([float(r[arm+'_nav']) for r in rows])
            peak, lowest = CASH, 0.0
            for value in nav:
                peak = max(peak, value)
                lowest = min(lowest, (value/peak-1)*100)
            mdds[arm].append(lowest)
            curves[arm].append((nav/CASH-1)*100)

    for family in ('Noto Sans CJK KR', 'Malgun Gothic', 'NanumGothic'):
        if any(item.name == family for item in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = family
            break
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    x = [datetime.strptime(str(d), '%Y%m%d') for d in dates]
    for arm, name, color in [('raw', '기준 입력', '#355990'), ('scaled', '단위 조정 입력', '#a74623')]:
        paths = np.array(curves[arm])
        results = paths[:, -1]
        measured = np.array([results.mean(), results.std(ddof=1), np.mean(mdds[arm])])
        keys = ('mean_return_pct', 'sample_sd_pp', 'mean_max_drawdown_pct')
        np.testing.assert_allclose(measured, [summary[arm][key] for key in keys], rtol=0, atol=1e-6)
        print(arm, dict(zip(keys, measured)))
        ax.plot(x, paths.mean(axis=0), label='{} ({:+.2f}%)'.format(name, results.mean()), color=color, lw=1.7)
    ax.set_title('같은 시드로 학습한 5개 계좌의 평균 누적수익률', loc='left')
    ax.set_ylabel('누적수익률')
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.axhline(0, color='#777777', lw=.6)
    ax.grid(axis='y', alpha=.2)
    ax.legend(frameon=False)
    for side in ('top','right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/'average_return.png', dpi=145, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
