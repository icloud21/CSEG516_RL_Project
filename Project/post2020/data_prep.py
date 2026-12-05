"""Extend the frozen EAASTUDRL KOSPI panel with Naver Finance daily OHLCV."""

import argparse
import ast
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / 'data' / 'eaastudrl' / 'kospi30_done_data.csv'
OUT = ROOT / 'data' / 'post2020'
RAW = OUT / 'raw'
START = '20190701'
END = '20251231'
SOURCE = ('https://api.finance.naver.com/siseJson.naver?symbol={ticker}'
          '&requestType=1&startTime=' + START + '&endTime=' + END + '&timeframe=day')
NAMES = {
    '000270': '기아', '000660': 'SK하이닉스', '000810': '삼성화재', '003490': '대한항공',
    '003550': 'LG', '005380': '현대차', '005490': 'POSCO홀딩스', '005930': '삼성전자',
    '005935': '삼성전자우', '006400': '삼성SDI', '009150': '삼성전기', '010130': '고려아연',
    '010950': 'S-Oil', '011200': 'HMM', '012330': '현대모비스', '015760': '한국전력',
    '017670': 'SK텔레콤', '033780': 'KT&G', '035420': 'NAVER', '035720': '카카오',
    '036570': '엔씨소프트', '051900': 'LG생활건강', '051910': 'LG화학', '055550': '신한지주',
    '066570': 'LG전자', '068270': '셀트리온', '086790': '하나금융지주', '090430': '아모레퍼시픽',
    '096770': 'SK이노베이션', '105560': 'KB금융',
}
PRICES = ['adjcp', 'open', 'high', 'low']
SIGNALS = ['macd', 'rsi', 'cci', 'adx']
AUTHOR_PREPROCESS = ('https://github.com/kongminseok/EAASTUDRL/blob/'
                     '7f34003a422470140d7ba94b474bde7ecaae6879/preprocessing/preprocessors_kospi.py')


def parse_raw(content):
    # Naver serializes a Python-style array with quoted headers and [] separators.
    parsed = ast.literal_eval(content.decode('euc-kr', errors='replace').strip())
    return [row[:6] for row in parsed[1:] if row]


def download_one(ticker):
    dest = RAW / (ticker + '.txt')
    if dest.exists():
        return len(parse_raw(dest.read_bytes()))
    for attempt in range(3):
        try:
            url = SOURCE.format(ticker=ticker)
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=45) as resp:
                content = resp.read()
            rows = parse_raw(content)
            if len(rows) < 1250 or rows[-1][0] < '20251226' or rows[0][0] > '20200701':
                raise ValueError((ticker, len(rows), rows[:1], rows[-1:]))
            dest.write_bytes(content)
            return len(rows)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + 2 * attempt)


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    with HISTORY.open() as stream:
        tickers = sorted({row['tic'].zfill(6) for row in csv.DictReader(stream)})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for ticker, count in zip(tickers, pool.map(download_one, tickers)):
            print(ticker, count, flush=True)


def indicators(group):
    """Match stockstats 0.4.1 macd, rsi_30, cci_30 and dx_30."""
    import numpy as np
    import pandas as pd

    close = group.adjcp
    high = group.high
    low = group.low
    change = close.diff().fillna(0)
    gains = change.clip(lower=0).ewm(alpha=1/30, adjust=True).mean()
    losses = (-change).clip(lower=0).ewm(alpha=1/30, adjust=True).mean()
    typical = (close + high + low) / 3
    window = typical.rolling(30, min_periods=1)
    abs_deviation = window.apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    up = high.diff().clip(lower=0).fillna(0)
    down = (-low.diff()).clip(lower=0).fillna(0)
    pos = up.where(up > down, 0).ewm(span=30, adjust=True).mean()
    neg = down.where(down > up, 0).ewm(span=30, adjust=True).mean()
    # The common ATR denominator cancels when forming DX from +DI and -DI.
    return pd.DataFrame({
        'macd': close.ewm(span=12, adjust=True).mean() - close.ewm(span=26, adjust=True).mean(),
        'rsi': 100 - 100 / (1 + gains / losses),
        'cci': (typical - window.mean()) / (0.015 * abs_deviation),
        'adx': (pos - neg).abs() / (pos + neg) * 100,
    }, index=group.index)


def volatility_stat(history, combined, anchor):
    """Original expanding price-vector Mahalanobis distance using only earlier rows."""
    import numpy as np
    import pandas as pd

    prices = combined.pivot(index='datadate', columns='tic', values='adjcp').sort_index()
    past = prices.loc[:anchor].values
    delta = past[-1] - past[:-1].mean(axis=0)
    anchor_value = delta.dot(np.linalg.solve(np.cov(past[:-1], rowvar=False), delta))
    if abs(anchor_value - history.turbulence.iloc[-1]) > 1e-6:
        raise ValueError(('turbulence on final published date', anchor_value, history.turbulence.iloc[-1]))
    count = len(past)
    mean = past.mean(axis=0)
    cov_sum = (past - mean).T @ (past - mean)
    extension = prices.loc[prices.index > anchor]
    calculated = []
    for current in extension.to_numpy():
        delta = current - mean
        calculated.append(float((count - 1) * delta.dot(np.linalg.solve(cov_sum, delta))))
        count += 1
        mean += delta / count
        cov_sum += np.outer(delta, current - mean)
    return pd.Series(calculated, index=extension.index), float(anchor_value)


def make_panel():
    import numpy as np
    import pandas as pd

    history = pd.read_csv(HISTORY, index_col=0, float_precision='round_trip')
    anchor = int(history.datadate.max())
    inputs = ['datadate', 'tic'] + PRICES + ['volume']
    if anchor != 20200818 or set(history.tic.unique()) != {int(t) for t in NAMES}:
        raise ValueError('Unexpected original dataset')
    parts, records = [], []
    common_dates = None
    for ticker, group in history.groupby('tic'):
        ticker_id = f'{ticker:06d}'
        path = RAW / (ticker_id + '.txt')
        content = path.read_bytes()
        q = pd.DataFrame(parse_raw(content), columns=['datadate','open','high','low','adjcp','volume'])
        q.datadate = pd.to_numeric(q.datadate)
        if not q.datadate.is_unique or not q.datadate.is_monotonic_increasing:
            raise ValueError(('raw dates', ticker))
        dual = group.merge(q, on='datadate', suffixes=('_paper','_naver'))
        if dual.datadate.iloc[-1] != anchor:
            raise ValueError(('missing boundary price', ticker))
        scale = dual.adjcp_paper.iloc[-1] / dual.adjcp_naver.iloc[-1]
        q[PRICES] = q[PRICES].astype(float) * scale
        # Quotes in one author-panel price unit; volume in matching turnover units.
        q['volume'] = np.rint(q.volume / scale).astype(int)
        q['tic'] = ticker
        new = q[q.datadate > anchor].copy()
        dates = new.datadate.tolist()
        if common_dates is not None and dates != common_dates:
            raise ValueError(('calendar mismatch', ticker))
        common_dates = dates
        halt = (new.open <= 0) | (new.volume <= 0)
        live = new.loc[~halt]
        # Independently rounded adjusted prices can put the close one won above the high.
        under_low = live.low - live[['open','adjcp']].min(axis=1)
        above_high = live[['open','adjcp']].max(axis=1) - live.high
        if (new.adjcp <= 0).any() or (live.low <= 0).any() or max(under_low.max(), above_high.max()) > scale + 1e-8:
            raise ValueError(('invalid OHLC', ticker))
        block = pd.concat([group[inputs], new[inputs]], ignore_index=True)
        features = indicators(block)
        audit_days = 63
        old = group.iloc[-audit_days:][SIGNALS].to_numpy()
        back = features.iloc[len(group)-audit_days:len(group)].to_numpy()
        errors = np.max(np.abs(old - back), axis=0)
        if not np.all(errors < 1e-6):
            raise ValueError(('indicator parity', ticker, dict(zip(SIGNALS, errors))))
        new[SIGNALS] = features.iloc[len(group):].to_numpy()
        parts.append(new)
        close_pct = abs(dual.adjcp_naver * scale / dual.adjcp_paper - 1) * 100
        records.append({
            'ticker':ticker_id, 'name':NAMES[ticker_id], 'raw_sha256':hashlib.sha256(content).hexdigest(),
            'url':SOURCE.format(ticker=ticker_id), 'price_naver_to_author':float(scale),
            'overlap_dates':len(dual), 'overlap_max_abs_close_difference_pct':float(close_pct.max()),
            'overlap_p99_abs_close_difference_pct':float(close_pct.quantile(.99)),
            'indicator_max_abs_error_last_63_author_dates':dict(zip(SIGNALS, errors.tolist())),
            'one_won_adjusted_ohlc_rounding_days':int(((under_low > 1e-8) | (above_high > 1e-8)).sum()),
            'extension_nontradable_dates':new.loc[halt,'datadate'].tolist(),
        })
    new_panel = pd.concat(parts, ignore_index=True).sort_values(['datadate','tic'])
    combined = pd.concat([history[inputs], new_panel[inputs]], ignore_index=True)
    turbulence, checked = volatility_stat(history, combined, anchor)
    new_panel['turbulence'] = new_panel.datadate.map(turbulence)
    new_panel = new_panel[history.columns]
    new_panel.index = np.arange(len(history),len(history)+len(new_panel))
    if not np.isfinite(new_panel.to_numpy()).all() or new_panel.duplicated(['datadate','tic']).any():
        raise ValueError('Incomplete panel')
    destination = OUT / 'panel.csv'
    staging = destination.with_suffix('.tmp')
    shutil.copyfile(HISTORY, staging)
    with staging.open('rb') as stream:
        stream.seek(-1, 2)
        ends_in_newline = stream.read() in (b'\n', b'\r')
    with staging.open('a', newline='', encoding='utf-8') as stream:
        if not ends_in_newline:
            stream.write('\n')
        new_panel.to_csv(stream, header=False, lineterminator='\n')
    staging.replace(destination)
    metadata = {
        'original_file':'data/eaastudrl/kospi30_done_data.csv', 'original_sha256':hashlib.sha256(HISTORY.read_bytes()).hexdigest(),
        'panel_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(), 'paper_preprocessing':AUTHOR_PREPROCESS,
        'technical_indicator_reference':'https://pypi.org/project/stockstats/0.4.1/',
        'price_definition':'Naver corporate-action-adjusted OHLC on a constant unit per ticker. Multiply OHLC by last author close / same-day Naver adjusted close; divide Naver volume by same factor and round. All historical author bytes preserved. No cash dividend, spin-off shares or other entitlements separately booked. Not whole physical shares at historical exchange prices.',
        'signal_definition':'MACD(12,26), RSI_30, CCI_30, dx_30 stored as adx. Uses t closing OHLC; eligible for trading from next open.',
        'turbulence_definition':'Mahalanobis distance squared of current 30 closing prices using expanding sample covariance and mean of strictly earlier prices.',
        'original_final_turbulence_recomputed':checked, 'original_final_date':anchor,
        'extension_first_date':common_dates[0], 'extension_last_date':common_dates[-1],
        'extension_trading_days':len(common_dates), 'oos_first_date':20200901,
        'oos_trading_days':sum(x>=20200901 for x in common_dates), 'raw_requested_start':START, 'raw_requested_end':END,
        'halt_treatment':'Raw zero opens and volume retained. At an untradeable open, no fill. Positive close is the vendor mark for valuation.',
        'tickers':records,
    }
    (OUT/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(destination, len(history), len(new_panel), metadata['panel_sha256'])


def spot_check():
    """Compare published large moves and corporate-action reopening days to Yahoo Finance."""
    import pandas as pd

    tests = {
        '035720': ['2021-04-09', '2021-04-15'],
        '003550': ['2021-05-27'], '017670': ['2021-11-29'],
        '010130': ['2024-10-24', '2024-10-30'], '036570': ['2021-11-11'],
    }
    sampled = []
    for ticker, dates in tests.items():
        start = dt.datetime.strptime(min(dates), '%Y-%m-%d').replace(tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
        end = dt.datetime.strptime(max(dates), '%Y-%m-%d').replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=2)
        url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}.KS?period1={int(start.timestamp())}'
               f'&period2={int(end.timestamp())}&interval=1d')
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.load(resp)['chart']['result'][0]
        quote = result['indicators']['quote'][0]
        naver = {x[0]:x for x in parse_raw((RAW / (ticker + '.txt')).read_bytes())}
        observed = set()
        for i, stamp in enumerate(result['timestamp']):
            date = dt.datetime.fromtimestamp(stamp, dt.timezone.utc).date().isoformat()
            if date not in dates:
                continue
            observed.add(date)
            row = naver[date.replace('-', '')]
            sampled.append({
                'ticker':ticker, 'date':date, 'naver_open':row[1], 'yahoo_open':quote['open'][i],
                'naver_close':row[4], 'yahoo_close':quote['close'][i], 'yahoo_url':url,
            })
        if observed != set(dates):
            raise ValueError(('Missing spot-check observation', ticker, observed))
    content = {
        'price_basis':'Raw Naver adjusted open/close (before anchoring) versus Yahoo open/close (not adjclose).',
        'events': {
            '035720':'https://www.kakaocorp.com/ir/noticeView?boardIdx=10326&currentGroup=1&currentPage=1',
            '003550':'https://www.lg.co.kr/ir/public/notice/34',
            '017670':'https://news.sktelecom.com/en/1120',
        },
        'observations':sampled,
    }
    path = OUT/'spot_checks.json'
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(pd.DataFrame(sampled).drop(columns='yahoo_url').to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download','build','spot-check'])
    args = parser.parse_args()
    if args.command == 'download':
        download()
    elif args.command == 'build':
        make_panel()
    else:
        spot_check()
