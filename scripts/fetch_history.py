# -*- coding: utf-8 -*-
"""从 Yahoo Finance 批量拉日线历史（含复权），落到 <市场>/data/bars/<代码>.csv.gz

用法:
  python scripts/fetch_history.py --market A股 --workers 16
  python scripts/fetch_history.py --market 美股 --workers 16
  python scripts/fetch_history.py --market 全部 --since 2005-01-01
  python scripts/fetch_history.py --market A股 --limit 100 --min-bars 1500
"""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

PERIOD2 = int(datetime(2026, 11, 26, 16, 0, tzinfo=timezone.utc).timestamp())
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

_lock = threading.Lock()
_done = [0]
_t0 = time.time()
_CFG = {"p1": 1104508800, "bars": ""}


def epoch(date_str):
    d = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def _done_file(path, min_bars):
    if not os.path.exists(path):
        return False
    if not min_bars:
        return True
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return sum(1 for _ in f) - 1 >= min_bars
    except Exception:  # noqa: BLE001
        return False


def fetch_one(sym):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(sym)
           + f"?period1={_CFG['p1']}&period2={PERIOD2}&interval=1d"
             "&events=div%2Csplit&includeAdjustedClose=true")
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=45) as r:
                raw = r.read()
            doc = json.loads(raw.decode("utf-8", "ignore"))
            res = (doc.get("chart") or {}).get("result")
            if not res:
                return sym, None, "empty"
            d = res[0]
            ts = d.get("timestamp") or []
            q = ((d.get("indicators") or {}).get("quote") or [{}])[0]
            adj = ((d.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
            o, h, l, c, v = (q.get("open"), q.get("high"), q.get("low"), q.get("close"), q.get("volume"))
            if not ts or c is None:
                return sym, None, "nodata"
            rows = []
            for i, t in enumerate(ts):
                cc = c[i] if i < len(c) else None
                if cc is None:
                    continue
                ac = adj[i] if adj and i < len(adj) and adj[i] is not None else cc
                rows.append([time.strftime("%Y-%m-%d", time.gmtime(t + 8 * 3600)),
                             o[i] if i < len(o) else None, h[i] if i < len(h) else None,
                             l[i] if i < len(l) else None, cc,
                             v[i] if i < len(v) and v[i] is not None else 0, ac])
            if len(rows) < 5:
                return sym, None, "short"
            buf = io.StringIO()
            buf.write("date,open,high,low,close,volume,adjclose\n")
            for r in rows:
                buf.write("%s,%s,%s,%s,%s,%s,%s\n" % tuple(r))
            path = os.path.join(_CFG["bars"], sym.replace("/", "_") + ".csv.gz")
            tmp = path + ".tmp"
            with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
                f.write(buf.getvalue())
            os.replace(tmp, path)
            return sym, len(rows), "ok"
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return sym, None, f"http{e.code}"
            last = f"http{e.code}"
            time.sleep(min(30, 1.5 * (2 ** attempt)) + random.random())
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}"
            time.sleep(min(20, 1.2 * (2 ** attempt)) + random.random())
    return sym, None, last or "fail"


def run_market(market, args):
    d = mdirs(market, create=True)
    _CFG["bars"] = d.bars
    syms = []
    with open(d.universe, encoding="utf-8-sig") as f:
        head = f.readline()
        for line in f:
            p = line.rstrip("\n").split(",")
            if p and p[0].strip():
                syms.append(p[0].strip())
    if args.min_bars:
        syms = [s for s in syms if not _done_file(os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"), args.min_bars)]
    if args.limit:
        syms = syms[: args.limit]
    print(f"[{market}] 待拉取 {len(syms)} 只, since={args.since}, workers={args.workers}", flush=True)
    if not syms:
        return

    fails, bars_total = [], 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_one, s): s for s in syms}
        for fut in cf.as_completed(futs):
            sym, n, status = fut.result()
            with _lock:
                _done[0] += 1
                if status == "ok":
                    bars_total += n
                else:
                    fails.append((sym, status))
                k = _done[0]
                if k % 200 == 0 or k == len(syms):
                    el = time.time() - _t0
                    rate = k / el if el else 0
                    print(f"  [{k}/{len(syms)}] {rate*60:.0f}/min fails={len(fails)} bars={bars_total:,}", flush=True)
    with open(d.failed, "w", encoding="utf-8") as f:
        for s, st in fails:
            f.write(f"{s}\t{st}\n")
    print(f"[{market}] 完成: 成功 {len(syms)-len(fails)}, 失败 {len(fails)}, K线 {bars_total:,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="A股", choices=["A股"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-bars", type=int, default=0)
    ap.add_argument("--since", default="2005-01-01")
    args = ap.parse_args()
    _CFG["p1"] = epoch(args.since)
    markets = ["A股"]
    for m in markets:
        run_market(m, args)


if __name__ == "__main__":
    main()
