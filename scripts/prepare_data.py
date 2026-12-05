"""Restore the exact experiment panels directly from their providers (Python 3.7+)."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / 'data/eaastudrl/kospi30_done_data.csv'
EXT = ROOT / 'data/post2020'
NEXT = ROOT / 'Project/post2020/paired_order_training/next_open'
REV = '7f34003a422470140d7ba94b474bde7ecaae6879'
AUTHOR = 'https://raw.githubusercontent.com/kongminseok/EAASTUDRL/' + REV + '/data/kospi30_done_data.csv'

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def obtain(target, url, expected=None, local=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (not expected or checksum(target) == expected):
        return
    with tempfile.NamedTemporaryFile(dir=str(target.parent), delete=False) as handle:
        scratch = Path(handle.name)
    try:
        if local:
            shutil.copyfile(str(local), str(scratch))
        else:
            for attempt in range(3):
                try:
                    request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urlopen(request, timeout=90) as response, scratch.open('wb') as out:
                        shutil.copyfileobj(response, out)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        if expected and checksum(scratch) != expected:
            raise ValueError('The provider snapshot changed: ' + url + ' (expected SHA-256 ' + expected + ')')
        scratch.replace(target)
    finally:
        if scratch.exists():
            scratch.unlink()

def extension(meta, raw_dir):
    panel = EXT / 'panel.csv'
    if panel.exists() and checksum(panel) == meta['panel_sha256']:
        return
    raw = {}
    for stock in meta['tickers']:
        name = stock['ticker'] + '.txt'
        path = (raw_dir or EXT / 'raw') / name
        if not raw_dir:
            # The vendor can change harmless header whitespace. The generated panel is
            # always verified byte-for-byte before it is accepted.
            obtain(path, stock['url'])
        body = ast.literal_eval(path.read_bytes().decode('euc-kr', errors='replace').strip())
        raw[int(stock['ticker'])] = (stock['price_naver_to_author'], {int(r[0]): r[1:6] for r in body[1:] if r})
    scratch = panel.with_suffix('.preparing')
    try:
        shutil.copyfile(str(HIST), str(scratch))
        with HIST.open('rb') as old:
            first = sum(1 for _ in old) - 1
            old.seek(-1, 2)
            newline = old.read() in (b'\n', b'\r')
        with scratch.open('a', newline='', encoding='ascii') as out, gzip.open(
                EXT / 'report_features.csv.gz', 'rt', newline='', encoding='ascii') as features:
            if not newline:
                out.write('\n')
            writer = csv.writer(out, lineterminator='\n')
            for idx, row in enumerate(csv.DictReader(features), first):
                d, ticker = int(row['datadate']), int(row['tic'])
                factor, tape = raw[ticker]
                op, hi, lo, close, volume = tape[d]
                writer.writerow([idx, d, ticker, float(close)*factor, float(op)*factor, float(hi)*factor,
                                 float(lo)*factor, round(volume/factor)] +
                                [row[k] for k in ('macd','rsi','cci','adx','turbulence')])
        if checksum(scratch) != meta['panel_sha256']:
            raise ValueError('The assembled price panel differs from the report snapshot. '
                             'Use --raw-dir with the original vendor files or --extended-file with the matching panel.')
        scratch.replace(panel)
    finally:
        if scratch.exists():
            scratch.unlink()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--period', choices=('early','all'), default='all')
    ap.add_argument('--historical-file', type=Path, help='An existing copy of the pinned author CSV')
    ap.add_argument('--raw-dir', type=Path, help='Optional local directory containing 30 Naver ticker.txt responses')
    ap.add_argument('--extended-file', type=Path, help='An existing exact combined panel')
    ap.add_argument('--celltrion-file', type=Path, help='An existing exact independent Celltrion response')
    args = ap.parse_args()
    meta = json.loads((EXT/'metadata.json').read_text(encoding='utf-8'))
    obtain(HIST, AUTHOR, meta['original_sha256'], args.historical_file)
    print('Verified original panel:', checksum(HIST), flush=True)
    if args.period == 'all':
        if args.extended_file:
            obtain(EXT/'panel.csv','local panel',meta['panel_sha256'],args.extended_file)
        else:
            extension(meta,args.raw_dir)
        print('Verified extended panel:',checksum(EXT/'panel.csv'),flush=True)
        proof = json.loads((NEXT/'celltrion_tradability.json').read_text(encoding='utf-8'))
        obtain(NEXT/proof['source_file'], proof['source_url'],proof['source_sha256'], args.celltrion_file)
        print('Verified Celltrion tradability source:',proof['source_sha256'],flush=True)

if __name__ == '__main__':
    main()
