# -*- coding: utf-8 -*-
"""验证 2025 年等权 +44% 是真行情还是数据失真。

三道检验：
1) 复权检验：同一批股票，用不复权 close 与 adjclose 各算一遍年度收益。
   若两者接近 → adjclose 没问题，涨幅不是复权造出来的。
2) 极端值检验：年度收益 top20 的个股，逐只打印首末日价格、K 线根数、
   是否有除权跳变，判断是妖股还是数据错。
3) 结构检验：按年初价格分档（低价股 / 高价股）与板块看收益中位数，
   判断是不是「小盘低价股普涨」这一种真实风格。

用法: python scripts/verify_bench_2025.py
"""
import gzip
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

YEAR = "2025"


def load_one(p):
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            df = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close", "adjclose", "volume"])
    except Exception:  # noqa: BLE001
        return None
    df["date"] = df["date"].astype(str)
    df["adjclose"] = df["adjclose"].fillna(df["close"]).astype(float)
    if (df["adjclose"] <= 0).any():
        return None
    return df


def main():
    d = mdirs("A股")
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol", "board"])
    board = dict(zip(univ["symbol"], univ["board"]))
    syms = [s for s in univ["symbol"].tolist() if s.strip()]
    files = [(s, os.path.join(d.bars, s + ".csv.gz")) for s in syms]
    files = [(s, p) for s, p in files if os.path.exists(p)]

    rows = []
    extreme = []
    for s, p in files:
        df = load_one(p)
        if df is None or len(df) < 30:
            continue
        if df["adjclose"].pct_change().abs().max() > 5:   # 与 benchmark 同规则
            continue
        g = df[df["date"].str[:4] == YEAR]
        if len(g) < 20:
            continue
        a0, a1 = float(g["adjclose"].iloc[0]), float(g["adjclose"].iloc[-1])
        c0, c1 = float(g["close"].iloc[0]), float(g["close"].iloc[-1])
        ra = (a1 / a0 - 1) * 100
        rc = (c1 / c0 - 1) * 100
        if not (np.isfinite(ra) and np.isfinite(rc)):
            continue
        rows.append(dict(code=s, board=board.get(s, "?"), n=len(g),
                         first=g["date"].iloc[0], last=g["date"].iloc[-1],
                         c0=c0, c1=c1, a0=a0, a1=a1, ret_adj=round(ra, 2), ret_close=round(rc, 2)))
        if ra > 300:
            extreme.append(s)

    t = pd.DataFrame(rows)
    print(f"样本 {len(t):,} 只（{YEAR} 年至少 20 根 K 线）")

    print()
    print("=== 检验 1：复权 vs 不复权 ===")
    print("adjclose 年度收益：均值 %+.2f%%  中位 %+.2f%%" % (t.ret_adj.mean(), t.ret_adj.median()))
    print("close    年度收益：均值 %+.2f%%  中位 %+.2f%%" % (t.ret_close.mean(), t.ret_close.median()))
    print("两者差（均值）%+.2fpp → %s" % (t.ret_adj.mean() - t.ret_close.mean(),
          "复权没在造涨幅（差额就是分红送转）" if abs(t.ret_adj.mean() - t.ret_close.mean()) < 8 else "⚠️ 复权可疑"))
    print("单只差异 >30pp 的股票数：%d（应接近 0，除非大比例送转）" % (abs(t.ret_adj - t.ret_close) > 30).sum())

    print()
    print("=== 检验 2：年度收益 top 15（妖股 or 数据错？）===")
    top = t.sort_values("ret_adj", ascending=False).head(15)
    print(top[["code", "board", "n", "c0", "c1", "a0", "a1", "ret_adj", "ret_close"]].to_string(index=False))

    print()
    print("=== 检验 3：按板块的收益中位数 ===")
    bd = t.groupby("board").agg(n=("code", "size"), 中位=("ret_adj", "median"),
                                均值=("ret_adj", "mean"), 上涨占比=("ret_adj", lambda s: (s > 0).mean() * 100))
    print(bd.round(1).to_string())

    print()
    print("=== 检验 3b：按年初股价分档（低价股是否普涨）===")
    t["档"] = pd.cut(t["c0"], [0, 5, 10, 20, 50, 100, 10000],
                     labels=["<5元", "5-10", "10-20", "20-50", "50-100", ">100元"])
    pr = t.groupby("档", observed=False).agg(n=("code", "size"), 中位=("ret_adj", "median"),
                                             均值=("ret_adj", "mean"))
    print(pr.round(1).to_string())

    print()
    print("=== 检验 3c：等权 vs 市值加权（用成交额近似流动性，仅看方向）===")
    big = t[t["c0"] * t["n"] > 0]
    print("大市值代理（年初价 >50 元）中位 %+.1f%%" % t[t["c0"] > 50].ret_adj.median())
    print("小市值代理（年初价 <10 元）中位 %+.1f%%" % t[t["c0"] < 10].ret_adj.median())

    t.to_csv(os.path.join(d.output, "诊断_2025个股年度收益.csv"), index=False, encoding="utf-8-sig")
    print()
    print("已写出 output/诊断_2025个股年度收益.csv")


if __name__ == "__main__":
    main()
