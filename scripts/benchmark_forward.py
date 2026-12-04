# -*- coding: utf-8 -*-
"""单市场：全市场等权「基准前瞻收益」（中位数口径），用于算超额收益。

用法: python scripts/benchmark_forward.py --market A股|美股
输出: <市场>/output/benchmark_forward.csv 与 universe_by_year.csv
"""
import argparse
import gzip
import io
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

HORIZONS = [1, 3, 5, 7, 15, 30]
START, END = "2005-01-03", "2099-12-31"   # 上界给远期，否则最新交易日会被截掉


def build_matrix(bars_dir, syms):
    valid, all_dates = [], []
    for sym in syms:
        p = os.path.join(bars_dir, sym + ".csv.gz")
        if not os.path.exists(p):
            continue
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                df = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close", "adjclose"])
        except Exception:  # noqa: BLE001
            continue
        df = df.dropna(subset=["close"])
        if len(df) < 30:
            continue
        c = df["adjclose"].fillna(df["close"]).astype(float)
        if (c <= 0).any() or c.pct_change().abs().max() > 5:
            continue
        d = df["date"].values.astype("U10")
        valid.append((d, c.values.astype(np.float32)))
        all_dates.append(d)
    if not valid:
        return None, None
    common = np.unique(np.concatenate(all_dates))
    M = np.full((len(common), len(valid)), np.nan, dtype=np.float32)
    for j, (d, v) in enumerate(valid):
        M[np.searchsorted(common, d), j] = v
    return common, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="A股", choices=["A股"])
    args = ap.parse_args()
    d = mdirs(args.market, create=True)

    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    univ = univ[univ["symbol"].str.strip() != ""]
    syms = univ["symbol"].tolist()
    print(f"[{args.market}] {len(syms)} 只 ...", flush=True)
    t0 = time.time()
    common, M = build_matrix(d.bars, syms)
    if M is None:
        raise SystemExit("没有可用数据")
    print(f"  矩阵 {M.shape} 用时 {time.time()-t0:.0f}s 内存 {M.nbytes/2**20:.0f}MB", flush=True)

    keep = (common >= START) & (common <= END)
    common, M = common[keep], M[keep, :]
    nvalid = (~np.isnan(M)).sum(axis=1)
    rev = ~np.isnan(M[::-1, :])
    last_idx = M.shape[0] - 1 - np.argmax(rev, axis=0)
    last = M[last_idx, np.arange(M.shape[1])]

    rows = []
    for hz in HORIZONS + [0]:
        t1 = time.time()
        fr = last[None, :] / M - 1 if hz == 0 else M[hz:, :] / M[:-hz, :] - 1
        mean, med = np.nanmean(fr, axis=1), np.nanmedian(fr, axis=1)
        dd = common if hz == 0 else common[:-hz]
        nn = nvalid if hz == 0 else (~np.isnan(M[:-hz, :])).sum(axis=1)
        for i, dt in enumerate(dd):
            if nn[i] < 50 or not np.isfinite(med[i]):
                continue
            rows.append({"date": dt, "market": args.market, "horizon": hz,
                         "mean": round(float(mean[i]) * 100, 4),
                         "median": round(float(med[i]) * 100, 4), "n": int(nn[i])})
        print(f"  h={hz}: {time.time()-t1:.0f}s", flush=True)
        del fr

    out = pd.DataFrame(rows)
    out.to_csv(d.benchmark, index=False, encoding="utf-8-sig")
    print(f"-> {d.benchmark} {len(out)} 行")

    yr = out[out.horizon == 1].copy()
    yr["年"] = yr["date"].str[:4]
    tab = yr.groupby("年")["n"].max().to_frame("股票数")
    tab.to_csv(os.path.join(d.output, "universe_by_year.csv"), encoding="utf-8-sig")
    print(tab.tail(8).to_string())


if __name__ == "__main__":
    main()
