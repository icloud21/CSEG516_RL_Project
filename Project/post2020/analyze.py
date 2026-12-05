"""Verify paired account books independently and attribute their terminal return difference."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STARTING_CAPITAL = 1_000_000_000
PCT = STARTING_CAPITAL / 100


def executable_order(order):
    return np.where((order < 0) | (order > 3), order, 0)


def account(path, fold_dates):
    with np.load(str(path), allow_pickle=False) as f:
        ledger = {key: f[key] for key in f.files}
    a = ledger
    prior = a['prior_shares']
    fills = a['fills']
    np.testing.assert_array_equal(prior + fills, a['shares'])
    np.testing.assert_array_equal(prior[1:], a['shares'][:-1])
    np.testing.assert_array_equal(a['date'], fold_dates)
    assert not np.any(prior[0]) and a['prior_cash'][0] == STARTING_CAPITAL
    assert np.all(a['cash'] >= -1e-5) and np.all(a['shares'] >= 0) and not np.any(fills[~a['tradable']])
    opening_notional = fills * a['open']
    fees = .001 * abs(opening_notional)
    pnl = prior * (a['close'] - a['prev_close']) + fills * (a['close'] - a['open'])
    net = pnl.sum(axis=1) - fees.sum(axis=1)
    np.testing.assert_allclose(a['cash'] + (a['shares'] * a['close']).sum(axis=1), a['equity'], rtol=0, atol=1e-4)
    np.testing.assert_allclose(STARTING_CAPITAL + np.cumsum(net), a['equity'], rtol=0, atol=.02)
    np.testing.assert_allclose(a['cash'], a['prior_cash'] - opening_notional.sum(axis=1) - fees.sum(axis=1), rtol=0, atol=.0001)
    np.testing.assert_allclose(a['order'], (10 * np.median(a['votes'], axis=1)).astype(int))
    return dict(return_pct=(a['equity'][-1] - STARTING_CAPITAL) / PCT,
                fees_pp=fees.sum() / PCT, fills=int(np.count_nonzero(fills)),
                gross_pp_by_stock=(pnl.sum(axis=0)/PCT),
                cash_pct=100*(a['cash']/a['equity']).mean(),
                stock_weights_pct=(100*a['shares']*a['close']/a['equity'][:, None]).mean(axis=0),
                daily_net=net), a


def main():
    out = ROOT/'results'
    config = json.loads((ROOT/'runs'/'config.json').read_text())
    metadata = [json.loads(f.read_text()) for f in sorted((ROOT/'runs').glob('stream_*/fold_*/fold.json'))]
    assert len(metadata) == config['folds'] * 15 and len({r['training'][alg]['seed'] for r in metadata for alg in ('A2C','PPO','DDPG')}) == 3*len(metadata)
    one = sorted((r for r in metadata if r['stream']==1), key=lambda r:r['fold'])
    dates = np.array([d for r in one for d in r['trade_dates']])
    assert np.all(np.diff(dates)>0)
    for r in metadata:
        assert r['trade_dates'] == one[r['fold']-1]['trade_dates']
        assert r['train_dates'][-1] < min(r['validation_dates']) and max(r['validation_dates']) < r['trade_dates'][0]
        assert len(r['validation_dates']) == 63
    arms = {'single':[], 'median':[]}
    example = None
    changes = zeros = added = slots = 0
    for pair in range(1, 6):
        p = out / ('pair_%02d' % pair)
        single, direct = account(p/'single.npz', dates)
        median, consensus = account(p/'median.npz', dates)
        for key in ('date','ticker','tradable','forced_exit','close','prev_close','open'):
            np.testing.assert_array_equal(direct[key], consensus[key])
        arms['single'].append(single)
        arms['median'].append(median)
        first_vote = executable_order((10*consensus['votes'][:,0,:]).astype(int))
        final_vote = executable_order(consensus['order'])
        usable = consensus['tradable'] & ~consensus['forced_exit'][:,None]
        changes += int(np.sum((first_vote != final_vote) & usable))
        zeros += int(np.sum((first_vote != 0) & (final_vote == 0) & usable))
        added += int(np.sum((first_vote == 0) & (final_vote != 0) & usable))
        slots += int(np.sum(usable))
        if example is None and usable[0].any():
            possible = np.flatnonzero((direct['fills'][0] != consensus['fills'][0]) & usable[0] & ((direct['fills'][0]>0) | (consensus['fills'][0]>0)))
            if len(possible):
                j = possible[0]
                example = dict(pair=pair, date=int(dates[0]), ticker='%06d'%consensus['ticker'][j],
                               proposals=(10*consensus['votes'][0,:,j]).astype(int).tolist(),
                               median_order=int(consensus['order'][0,j]), median_fill=int(consensus['fills'][0,j]),
                               single_fill=int(direct['fills'][0,j]))
    summary = dict(dates=[int(dates[0]),int(dates[-1])], sessions=len(dates), folds=len(one),
                   order_change_counts=dict(eligible=slots, changed=changes, to_hold=zeros, from_hold=added), example=example)
    def field_mean(key, name):
        return np.mean([record[key] for record in arms[name]],axis=0)
    for name, records in arms.items():
        returns = [r['return_pct'] for r in records]
        summary[name] = dict(returns=returns, mean_pct=np.mean(returns), sd_pp=np.std(returns,ddof=1),
                             average_fee_pp=field_mean('fees_pp',name), mean_stock_fills=field_mean('fills',name),
                             average_cash_pct=field_mean('cash_pct',name))
    def diff(key):
        return field_mean(key,'median') - field_mean(key,'single')
    gross = diff('gross_pp_by_stock')
    weight = diff('stock_weights_pct')
    paired = np.asarray(summary['median']['returns']) - summary['single']['returns']
    summary.update(paired_improvements_pp=paired.tolist(), mean_difference_pp=paired.mean(),
                   gross_difference_pp=gross.sum(), fee_saving_pp=-diff('fees_pp'),
                   gross_contributions=[dict(ticker='%06d'%consensus['ticker'][j], gross_pp=gross[j], average_asset_weight_difference_pp=weight[j]) for j in np.argsort(gross)[::-1]],
                   calendar_year_contributions_pp={str(y):float(diff('daily_net')[dates//10000==y].sum()/PCT) for y in np.unique(dates//10000)})
    np.testing.assert_allclose(gross.sum()-diff('fees_pp'), paired.mean(), atol=1e-7)
    (out/'comparison.json').write_text(json.dumps(summary, indent=2))
    for field in ('single','median','mean_difference_pp','gross_difference_pp','fee_saving_pp','example','order_change_counts'):
        print(field, summary[field])
    print('positive/negative contributors',summary['gross_contributions'][:5],summary['gross_contributions'][-5:])


def chart():
    from datetime import datetime
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    out = ROOT / 'results'
    summary = json.loads((out/'comparison.json').read_text())
    font = Path('C:/Windows/Fonts/malgun.ttf')
    if not font.exists():
        font = Path('/mnt/c/Windows/Fonts/malgun.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name,label,color in [('single','정책 하나의 주문','#285090'),('median','세 정책의 주문 중앙값','#ac481e')]:
        series = []
        for pair in range(1,6):
            with np.load(str(out/('pair_%02d' % pair)/(name+'.npz'))) as f:
                days = [datetime.strptime(str(int(d)), '%Y%m%d') for d in f['date']]
                series.append((f['equity']-STARTING_CAPITAL)/PCT)
        vals = np.mean(series,axis=0)
        assert abs(vals[-1]-summary[name]['mean_pct']) < 1e-8
        ax.plot(days, vals, label='{} ({:+.1f}%)'.format(label,vals[-1]), color=color, lw=1.7)
    ax.axhline(0, color='#646464', lw=.6)
    ax.grid(axis='y', alpha=.2)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel('누적수익률')
    ax.set_title('같은 30개 종목을 거래한 계좌 5개의 평균 누적수익률', loc='left')
    ax.legend(frameon=False)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out/'average_return.png', dpi=145, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
    chart()
