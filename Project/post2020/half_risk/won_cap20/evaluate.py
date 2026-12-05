"""Replay matched original, won-denominated and 20%-capped five-seed accounts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
HALF = HERE.parent
POST = HALF.parent
sys.path.insert(0, str(HALF))
from evaluate_half import (DEFAULT_PANEL, FEE, STREAMS, OpenMarket, account,
                           metrics, np, replay_fold, save_npz, sha)
from cap_overlay import FullGateControl, WonFullEnv, WonHalfEnv

OUT = HERE / 'results'
ARMS = ('baseline','won_full','won_half','cap_fixed','cap_selected')
COMMON = ('date','ticker','tradable','open','close','prev_close','forced_exit','episode_start',
          'threshold','turbulence')


def init_worker():
    global MARKET, PANEL_HASH, DATES
    MARKET = OpenMarket(DEFAULT_PANEL)
    PANEL_HASH = sha(DEFAULT_PANEL)
    DATES = MARKET.dates[MARKET.index(20200901):MARKET.index(20251230)+1]
    assert len(DATES) == 1307


def affordable_buys(request, signals, prices, cash):
    if np.dot(request, prices)*(1+FEE) <= cash:
        return request.copy()
    fills = np.zeros_like(request)
    for j in np.argsort(signals)[::-1]:
        if signals[j] <= 3:
            break
        if request[j]:
            price = prices[j]*(1+FEE)
            fills[j] = min(request[j],int(cash//price))
            cash -= fills[j]*price
    return fills


def verify_cap(ledger):
    """Rebuild every capped order and the same-opening-state uncapped alternative."""
    marks = np.where(ledger['tradable'],ledger['open'],ledger['prev_close'])
    opening_nav = ledger['prior_cash'] + np.einsum('ij,ij->i',ledger['prior_shares'],marks)
    blocked = np.zeros_like(ledger['fills'])
    extra = np.zeros_like(blocked)
    for t in np.flatnonzero(~ledger['forced_exit']):
        signals = ledger['order'][t]
        prev = ledger['prev_close'][t]
        prices = ledger['open'][t]
        can_trade = ledger['tradable'][t]
        before = ledger['prior_shares'][t]
        size = np.floor(np.abs(signals.astype(np.int64))*prev.mean()/prev).astype(np.int64)
        sales = np.minimum(before,np.where((signals<0)&can_trade,size,0))
        cash = ledger['prior_cash'][t] + np.dot(sales,prices)*(1-FEE)
        request = np.where((signals>3)&can_trade,size,0)
        slots = np.maximum(0,np.floor(.2*opening_nav[t]/marks[t]).astype(np.int64)-before)
        allowed = affordable_buys(np.minimum(request,slots),signals,prices,cash)
        full = affordable_buys(request,signals,prices,cash)
        np.testing.assert_array_equal(ledger['fills'][t],allowed-sales)
        filled = allowed>0
        assert np.all(ledger['shares'][t,filled]*prices[filled] <= .2*opening_nav[t] + .001)
        blocked[t] = np.maximum(0,full-allowed)
        extra[t] = np.maximum(0,allowed-full)
    ledger.update(opening_nav=opening_nav,cap_blocked_shares=blocked,cap_extra_shares=extra)


def archival_comparison(ledger, arm, pair):
    if arm == 'baseline':
        archive = POST/'results'/pair/'single.npz'
    else:
        rule = 'full' if arm=='won_full' else 'half'
        archive = HALF/'results'/('reselected_'+rule+'_won_orders')/(pair+'.npz')
    with np.load(str(archive),allow_pickle=False) as ref:
        checked = sorted(set(ref.files).intersection(ledger))
        for field in checked:
            if field == 'fees':
                # The original ledger multiplied quantity by price before multiplying by the fee.
                np.testing.assert_allclose(ledger[field],ref[field],rtol=0,atol=1e-7)
            else:
                np.testing.assert_array_equal(ledger[field],ref[field],err_msg=field)
        assert all(k in checked for k in ('equity','cash','shares','fills','votes','order'))
    return dict(ledger=str(archive.relative_to(POST)),sha256=sha(archive),checked_fields=checked,
                nav_values_equal=len(ledger['date']),stock_fills_equal=int(ledger['fills'].size))


def run(task):
    arm, pair, follow = task
    stream = STREAMS[pair-1]
    bank = {'baseline':POST/'runs','won_full':HALF/'full_won_runs','won_half':HALF/'won_runs',
            'cap_fixed':HALF/'won_runs','cap_selected':HERE/'runs'}[arm]
    if arm.startswith('cap_'):
        from environment import CappedWonHalfEnv
        env_cls = CappedWonHalfEnv
    else:
        env_cls = {'baseline':FullGateControl,'won_full':WonFullEnv,'won_half':WonHalfEnv}[arm]
    portfolio = episode = None
    blocks = []
    for fold in range(1,22):
        meta = bank/('stream_%02d'%stream)/('fold_%02d'%fold)/'fold.json'
        if follow and arm == 'cap_selected':
            while not meta.is_file():
                time.sleep(1)
        ledger,portfolio,episode = replay_fold(
            MARKET,bank,stream,fold,portfolio,episode,PANEL_HASH,env_cls,
            won_orders=(arm!='baseline'),full_gate=arm in ('baseline','won_full'))
        settings = json.loads(meta.read_text())
        start = MARKET.index(ledger['date'][0])
        stop = start+len(ledger['date'])
        ledger['threshold'] = np.full(stop-start,settings['turbulence_threshold'])
        ledger['turbulence'] = MARKET.turbulence[start-1:stop-1].copy()
        blocks.append(ledger)
    ledger = {field:np.concatenate([b[field] for b in blocks]) for field in blocks[0]}
    ledger['ticker'] = MARKET.tickers
    np.testing.assert_array_equal(ledger['date'],DATES)
    flags = ledger['forced_exit']
    np.testing.assert_array_equal(flags,ledger['turbulence']>=ledger['threshold'])
    np.testing.assert_array_equal(ledger['episode_start'],flags & ~np.r_[False,flags[:-1]])
    assert flags.sum()==234 and ledger['episode_start'].sum()==18
    np.testing.assert_allclose(ledger['equity'][:-1],ledger['prior_equity'][1:],rtol=0,atol=.001)
    pair_name = 'pair_%02d'%pair
    receipt = {}
    if arm.startswith('cap_'):
        verify_cap(ledger)
    else:
        receipt = archival_comparison(ledger,arm,pair_name)
    destination = OUT/pair_name
    destination.mkdir(parents=True,exist_ok=True)
    path = destination/(arm+'.npz')
    save_npz(path,ledger)
    account(path,DATES)
    print(arm,pair,metrics(ledger),flush=True)
    return dict(arm=arm,pair=pair,archive_parity=receipt)


def summarize(receipts):
    details = []
    for pair,stream in enumerate(STREAMS,1):
        common = {}
        for arm in ARMS:
            _,a = account(OUT/('pair_%02d'%pair)/(arm+'.npz'),DATES)
            for field in COMMON:
                if arm == 'baseline':
                    common[field] = a[field]
                else:
                    np.testing.assert_array_equal(a[field],common[field])
            if arm == 'won_half':
                winners = a['winner'].copy()
            if arm == 'cap_fixed':
                np.testing.assert_array_equal(a['winner'],winners)
            changes = None
            if arm == 'cap_selected':
                first_days = np.r_[True,a['fold'][1:]!=a['fold'][:-1]]
                changes = int(np.count_nonzero(a['winner'][first_days]!=winners[first_days]))
            row = dict(pair=pair,stream=stream,arm=arm,**metrics(a),winner_changes_vs_won_half=changes)
            if 'cap_blocked_shares' in a:
                blocked = a['cap_blocked_shares']
                row.update(cap_blocked_orders=int((blocked>0).sum()),
                           cap_blocked_days=int((blocked>0).any(axis=1).sum()),
                           cap_blocked_krw=float(np.sum(blocked*a['open'])),
                           cap_extra_krw=float(np.sum(a['cap_extra_shares']*a['open'])))
            details.append(row)
    by_arm = {}
    for arm in ARMS:
        rows = [r for r in details if r['arm']==arm]
        returns = np.array([r['return_pct'] for r in rows])
        by_arm[arm]=dict(mean_return_pct=float(returns.mean()),sample_sd_pp=float(returns.std(ddof=1)),
                         mean_mdd_pct=float(np.mean([r['mdd_pct'] for r in rows])),
                         mean_cash_pct=float(np.mean([r['mean_cash_pct'] for r in rows])),
                         mean_fees_pp=float(np.mean([r['fees_pp'] for r in rows])))
    output=dict(first=int(DATES[0]),last=int(DATES[-1]),sessions=len(DATES),streams=list(STREAMS),
                panel_sha256=PANEL_HASH,summary=by_arm,paired=details,
                archive_checks=[r for r in receipts if r['archive_parity']])
    tmp=OUT/'summary.tmp'
    tmp.write_text(json.dumps(output,indent=2,allow_nan=False))
    tmp.replace(OUT/'summary.json')
    fields=list(dict.fromkeys(k for r in details for k in r))
    with (OUT/'paired.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(details)
    (OUT/'paired.tmp').replace(OUT/'paired.csv')
    print(json.dumps(by_arm,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    tasks=[(arm,pair,args.follow) for arm in ARMS for pair in range(1,6)]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker) as pool:
        receipts=list(pool.map(run,tasks))
    init_worker()
    summarize(receipts)


if __name__=='__main__':
    main()
