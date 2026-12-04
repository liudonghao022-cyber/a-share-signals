# -*- coding: utf-8 -*-
"""增量抓取 A股 日线（数据源：Yahoo Finance，东财兜底）。

要点：
- Yahoo 必须先访问 https://fc.yahoo.com 拿到 A3 cookie，否则图表接口返回 403
- 每个线程一个 Session；遇到 403/429 重新握手 + 退避
- 每次取「本地最后一根往前 45 天」的窗口，**覆盖式更新**（不是纯追加）：
  这样之前用东财补的 bar 会被 Yahoo 的复权口径替换掉，保证全表同一个来源
- Yahoo 失败时退回东财（不复权，close=adjclose），并在统计里单独计数

用法:
  python scripts/fetch_incremental.py                # 全市场
  python scripts/fetch_incremental.py --limit 30     # 自测
  python scripts/fetch_incremental.py --no-fallback  # 只信 Yahoo
输出: 原地更新 data/bars/<代码>.csv.gz + output/update_fetch.json
"""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import threading
import time
import urllib.parse
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys_path = BASE
import sys  # noqa: E402
sys.path.insert(0, sys_path)
from lib.paths import mdirs  # noqa: E402

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
COOKIE_URL = "https://fc.yahoo.com"
EM = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={secid}"
      "&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57"
      "&klt=101&fqt=0&end=20500101&lmt={lmt}")
INDEX_SYM = "000001.SS"
OVERLAP_DAYS = 45

_tl = threading.local()
_lock = threading.Lock()
_done = [0]
_t0 = time.time()
STATS = {}


def sess():
    s = getattr(_tl, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update(HEADERS)
        try:
            s.get(COOKIE_URL, timeout=12)
        except Exception:  # noqa: BLE001
            pass
        _tl.s = s
    return s


def reset_sess():
    _tl.s = None


def yahoo_rows(sym, p1):
    url = CHART.format(sym=urllib.parse.quote(sym))
    params = {"period1": int(p1), "period2": int(time.time()) + 86400, "interval": "1d",
              "events": "div,split", "includeAdjustedClose": "true"}
    for k in range(4):
        try:
            r = sess().get(url, params=params, timeout=25)
            if r.status_code == 200:
                j = r.json()
                res = (j.get("chart") or {}).get("result")
                if not res:
                    return []
                d = res[0]
                ts = d.get("timestamp") or []
                q = ((d.get("indicators") or {}).get("quote") or [{}])[0]
                adj = ((d.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
                o, h, l, c, v = (q.get("open"), q.get("high"), q.get("low"),
                                 q.get("close"), q.get("volume"))
                rows = []
                for i, t in enumerate(ts):
                    if i >= len(c) or c[i] is None:
                        continue
                    dt = datetime.fromtimestamp(t + 8 * 3600, tz=timezone.utc).strftime("%Y-%m-%d")
                    rows.append([dt, o[i], h[i], l[i], c[i],
                                 v[i] if v and i < len(v) and v[i] is not None else 0,
                                 (adj[i] if adj and i < len(adj) and adj[i] is not None else c[i])])
                return rows
            if r.status_code in (401, 403, 429):
                reset_sess()
                time.sleep(1.2 * (k + 1))
                continue
            time.sleep(0.6 * (k + 1))
        except Exception:  # noqa: BLE001
            reset_sess()
            time.sleep(0.8 * (k + 1))
    return None


def em_rows(sym, lmt=30):
    code, _, mkt = str(sym).partition(".")
    sid = f"1.{code}" if mkt.upper() == "SS" else f"0.{code}"
    for k in range(3):
        try:
            r = requests.get(EM.format(secid=sid, lmt=lmt),
                             headers={**HEADERS, "Referer": "https://quote.eastmoney.com/"}, timeout=15)
            if r.status_code == 200:
                d = (r.json() or {}).get("data") or {}
                rows = []
                for line in d.get("klines") or []:
                    p = line.split(",")
                    rows.append([p[0], float(p[1]), float(p[3]), float(p[4]), float(p[2]),
                                 int(float(p[5])) * 100, float(p[2])])
                return rows
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.4 * (k + 1))
    return None


def _drop_partial_today(d):
    """丢掉今天未收盘的半根 K（15:05 之前）。"""
    if d is None or d.empty:
        return d
    now = time.localtime()
    if now.tm_hour * 60 + now.tm_min >= 15 * 60 + 5:
        return d
    today = time.strftime("%Y-%m-%d")
    return d[d["date"].astype(str) != today]


def upsert(path, rows, keep_from):
    df = pd.read_csv(gzip.open(path, "rt", encoding="utf-8"))
    df["date"] = df["date"].astype(str)
    add = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "adjclose"])
    add = add[add["date"] >= keep_from]
    if add.empty:
        return df["date"].iloc[-1], 0
    out = pd.concat([df[df["date"] < keep_from], add], ignore_index=True)
    out = out.drop_duplicates("date", keep="last").sort_values("date")
    # 保留当天盘中 K（收益/持仓收益要用），信号侧由 --end 控制只用已收盘交易日
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        out.to_csv(f, index=False)
    os.replace(tmp, path)
    return out["date"].iloc[-1], len(add)


def update_one(sym, bars_dir, target, fallback=True, repair_days=0):
    path = os.path.join(bars_dir, str(sym).replace("/", "_") + ".csv.gz")
    if not os.path.exists(path):
        return sym, None, "nofile", 0
    try:
        df = pd.read_csv(gzip.open(path, "rt", encoding="utf-8"), usecols=["date"])
        last = str(df["date"].astype(str).iloc[-1])
    except Exception:  # noqa: BLE001
        return sym, None, "readerr", 0
    if target and last >= target and repair_days <= 0:
        return sym, last, "uptodate", 0
    back = repair_days if repair_days > 0 else OVERLAP_DAYS
    keep_from = (datetime.strptime(last, "%Y-%m-%d") - timedelta(days=back)).strftime("%Y-%m-%d")
    p1 = datetime.strptime(keep_from, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    rows = yahoo_rows(sym, p1)
    src = "yahoo"
    if not rows and fallback:
        rows, src = em_rows(sym), "eastmoney"
    if not rows:
        return sym, last, "neterr", 0
    try:
        last2, n = upsert(path, rows, keep_from)
    except Exception:  # noqa: BLE001
        return sym, last, "writeerr", 0
    return sym, last2, src, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--repair-days", type=int, default=0,
                    help=">0 时强制回补最近 N 天并用 Yahoo 覆盖（修数据源切换用）")
    ap.add_argument("--symbols", default="", help="只处理这些代码（逗号分隔，调试用）")
    args = ap.parse_args()

    d = mdirs("A股", create=True)
    univ = pd.read_csv(d.universe, dtype=str)
    syms = [s for s in univ["symbol"].dropna().unique()
            if os.path.exists(os.path.join(d.bars, s + ".csv.gz"))]
    syms.sort()
    if args.symbols:
        want = {x.strip() for x in args.symbols.split(",") if x.strip()}
        syms = [s for s in syms if s in want or s.split(".")[0] in want]
    if args.limit:
        syms = syms[: args.limit]

    idx = yahoo_rows(INDEX_SYM, time.time() - 10 * 86400)
    target = idx[-1][0] if idx else None
    print(f"目标交易日（上证指数，Yahoo）：{target}；待检查 {len(syms)} 只，线程 {args.workers}", flush=True)

    fails, latest, added = [], "", 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(update_one, s, d.bars, target, not args.no_fallback,
                          args.repair_days): s for s in syms}
        for fut in cf.as_completed(futs):
            sym, ld, status, n = fut.result()
            with _lock:
                STATS[status] = STATS.get(status, 0) + 1
                added += n
                if ld and ld > latest:
                    latest = ld
                if status in ("neterr", "readerr", "writeerr", "nofile"):
                    fails.append(f"{sym}\t{status}")
                _done[0] += 1
                if _done[0] % 250 == 0 or _done[0] == len(syms):
                    el = time.time() - _t0
                    print(f"  {_done[0]}/{len(syms)} 更新{added}行 {_done[0]/max(el,1e-9):.1f}只/秒 "
                          f"fails={len(fails)}", flush=True)

    res = {"source": "yahoo", "target": target, "latest": latest, "symbols": len(syms),
           "rows_written": added, "stats": STATS, "fails": fails[:80],
           "elapsed_sec": round(time.time() - _t0, 1), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(d.output, "update_fetch.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    if fails:
        with open(os.path.join(d.output, "update_fetch_failed.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(fails))
    print(f"完成：写入 {added} 行，最新 {latest}，{STATS}", flush=True)
    print(f"  用时 {res['elapsed_sec']}s；失败 {len(fails)} 只", flush=True)


if __name__ == "__main__":
    main()
