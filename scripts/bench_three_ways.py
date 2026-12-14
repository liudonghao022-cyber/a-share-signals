# -*- coding: utf-8 -*-
"""对比等权基准的三种口径，判断 +44% 是不是失真。

口径 A：日度等权再平衡（现有 benchmark_forward 的 mean 累乘）
        = 每天都把全市场调回等权，等价于每天「卖出涨的、买入跌的」。
口径 B：买入持有等权（年初买入全部，年末不动）= 个股年度收益的算术平均。
口径 C：个股年度收益的中位数 = 「随便买一只，中位体验」。

三者差距 = 日度再平衡带来的波动率收割 + 涨停板全额计入（真实买不到）。

用法: python scripts/bench_three_ways.py
"""
import glob
import gzip
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402


def load_one(p):
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            df = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close", "adjclose", "volume"])
    except Exception:  # noqa: BLE001
        return None
    df["date"] = df["date"].astype(str)
    df["adjclose"] = df["adjclose"].fillna(df["close"]).astype(float)
    if (df["adjclose"] <= 0).any() or df["adjclose"].pct_change().abs().max() > 5:
        return None
    return df


def main():
    d = mdirs("A股")
    b = pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"), dtype={"date": str})
    h = b[b["horizon"] == 1].sort_values("date").copy()
    h["yr"] = h["date"].str[:4]

    # 上证指数年度
    idxf = os.path.join(os.path.dirname(d.bars), "index", "000001.SS.csv.gz")
    idxy = {}
    if os.path.exists(idxf):
        with gzip.open(idxf, "rt", encoding="utf-8") as f:
            ix = pd.read_csv(f)
        ix["date"] = ix["date"].astype(str)
        ix["yr"] = ix["date"].str[:4]
        for y, g in ix.groupby("yr"):
            idxy[y] = (g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100

    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    syms = [s for s in univ["symbol"].tolist() if s.strip()]
    files = [(s, os.path.join(d.bars, s + ".csv.gz")) for s in syms]
    files = [(s, p) for s, p in files if os.path.exists(p)]

    # 每年：个股年度收益（首末 adjclose）
    rows = []
    for s, p in files:
        df = load_one(p)
        if df is None or len(df) < 30:
            continue
        df["yr"] = df["date"].str[:4]
        for y, g in df.groupby("yr"):
            if len(g) < 20:
                continue
            r = (g["adjclose"].iloc[-1] / g["adjclose"].iloc[0] - 1) * 100
            if np.isfinite(r):
                rows.append((y, s, r))
    bh = pd.DataFrame(rows, columns=["yr", "code", "ret"])

    print("%-6s %6s %13s %13s %13s %10s %9s" %
          ("年", "只数", "A 日再平衡", "B 买入持有", "C 中位数", "上证", "A-B"))
    print("-" * 78)
    out = []
    for y in sorted(h["yr"].unique()):
        if y < "2018":
            continue
        g = h[h["yr"] == y]
        a = ((1 + g["mean"] / 100).prod() - 1) * 100
        sub = bh[bh["yr"] == y]
        bb = sub["ret"].mean() if len(sub) else np.nan
        cc = sub["ret"].median() if len(sub) else np.nan
        xx = idxy.get(y, np.nan)
        print("%-6s %6d %12.1f%% %12.1f%% %12.1f%% %9.1f%% %+8.1f" %
              (y, len(sub), a, bb, cc, xx, a - bb))
        out.append(dict(年=y, 只数=len(sub), A日再平衡=round(a, 1), B买入持有=round(bb, 1),
                        C中位数=round(cc, 1), 上证=round(xx, 1) if np.isfinite(xx) else None,
                        A减B=round(a - bb, 1)))

    pd.DataFrame(out).to_csv(os.path.join(d.output, "诊断_等权三口径.csv"), index=False, encoding="utf-8-sig")
    print()
    print("已写出 output/诊断_等权三口径.csv")

    # 2025 个股年度收益分布
    s25 = bh[bh["yr"] == "2025"]["ret"]
    print()
    print("=== 2025 个股年度收益分布（%）===")
    print(s25.describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_string())
    print("上涨占比 %.1f%%   >50%% 占比 %.1f%%   >100%% 占比 %.1f%%   <-30%% 占比 %.1f%%" %
          ((s25 > 0).mean() * 100, (s25 > 50).mean() * 100,
           (s25 > 100).mean() * 100, (s25 < -30).mean() * 100))


if __name__ == "__main__":
    main()
