# -*- coding: utf-8 -*-
"""诊断等权基准：为什么 2025 年 mean 累乘 +44%，median 累乘 -19%？

基准 benchmark_forward.csv 的 mean 是全市场「单日个股收益」的算术平均，
再被 lib/market_state.py 复利成等权指数。算术平均对极端值极度敏感，
所以先定位：到底是哪些股票、哪些日期在贡献这些极端收益。

输出：
  output/诊断_极端收益.csv    单日 |收益| 异常的个股-日期明细（按收益降序）
  output/诊断_每日贡献.csv    每天 mean 与 median 的差、拉高最多的前 5 只
用法: python scripts/diagnose_bench.py [年份，默认 2025]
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

YEAR = sys.argv[1] if len(sys.argv) > 1 else "2025"
BARS = None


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
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    syms = [s for s in univ["symbol"].tolist() if s.strip()]
    files = {}
    for s in syms:
        p = os.path.join(d.bars, s + ".csv.gz")
        if os.path.exists(p):
            files[s] = p
    print(f"universe {len(syms)} / 命中 bars {len(files)}", flush=True)

    recs = []
    for s, p in files.items():
        df = load_one(p)
        if df is None or len(df) < 30:
            continue
        df = df[df["date"].str[:4] == YEAR].reset_index(drop=True)
        if len(df) < 2:
            continue
        r = df["adjclose"].pct_change() * 100
        for i in range(1, len(df)):
            v = float(r.iloc[i])
            if not np.isfinite(v):
                continue
            recs.append((s, df["date"].iloc[i], round(v, 2),
                         round(float(df["close"].iloc[i]), 2),
                         round(float(df["adjclose"].iloc[i]), 2),
                         float(df["volume"].iloc[i]) if np.isfinite(df["volume"].iloc[i]) else np.nan))
    t = pd.DataFrame(recs, columns=["code", "date", "ret", "close", "adjclose", "volume"])
    print(f"{YEAR} 年个股-日 {len(t):,} 条，覆盖 {t.code.nunique()} 只")

    # 每天 mean 与 median
    g = t.groupby("date").agg(n=("ret", "size"), mean=("ret", "mean"), med=("ret", "median"),
                              up5=("ret", lambda s: (s > 5).sum()),
                              up9=("ret", lambda s: (s > 9.8).sum()),
                              up15=("ret", lambda s: (s > 15).sum()),
                              up30=("ret", lambda s: (s > 30).sum()),
                              dn9=("ret", lambda s: (s < -9.8).sum()))
    g["gap"] = g["mean"] - g["med"]
    g = g.reset_index()
    g.round(3).to_csv(os.path.join(d.output, "诊断_每日贡献.csv"), index=False, encoding="utf-8-sig")

    print()
    print("=== 每日 mean - median 差最大的 12 天 ===")
    top = g.sort_values("gap", ascending=False).head(12)
    print(top[["date", "n", "mean", "med", "gap", "up9", "up15", "up30"]].round(3).to_string(index=False))

    print()
    print("=== 全年第 1 位拉高最大：单日涨幅前 25 ===")
    out = t.sort_values("ret", ascending=False).head(25)
    out.to_csv(os.path.join(d.output, "诊断_极端收益.csv"), index=False, encoding="utf-8-sig")
    print(out.round(2).to_string(index=False))

    print()
    print("=== 单日涨幅 >15% 的笔数分布（按板块前缀）===")
    big = t[t["ret"] > 15].copy()
    big["板"] = np.where(big.code.str.startswith(("300", "301")), "创业板",
                np.where(big.code.str.startswith(("688", "689")), "科创板",
                np.where(big.code.str.startswith(("8", "4", "9")), "北交所", "主板")))
    print(big["板"].value_counts().to_string())
    print(f"共 {len(big):,} 笔 >15%，占全部 {len(big)/len(t)*100:.2f}%")
    print("对全年均值的年化贡献 ≈ %+.2f%%" % (big["ret"].sum() / len(g) / max(g.n.mean(), 1) * 243 / 100 * 100))


if __name__ == "__main__":
    main()
