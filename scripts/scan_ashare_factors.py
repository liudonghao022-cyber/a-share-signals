"""A股 因子扫描：在现有信号集上找「A股 真正有边际」的过滤条件。

不看策略名，只看同一个问题：给定一批 A股 信号，哪些可观测特征能提升净期望？
所有统计都用净口径（扣 0.3% 双边成本）。

用法: python scripts/scan_ashare_factors.py
输出: output/因子扫描_明细.csv
"""
import io
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")
WIN = ("2021-12-08", "2026-12-03")
COST = 0.3

STRATS = {
    "V3": ("signals_v3.csv", "信号退出明细.csv"),
    "D1": ("MA60策略/signals_d1.csv", None),
    "D2": ("MA60缠绕/signals_d2.csv", None),
    "K6": ("早晨之星/signals_k6.csv", None),
}
FACTORS = ["score", "dist_ma60", "vr", "gain60", "atr20", "crowd"]


def load_ms():
    ms = pd.read_csv(os.path.join(OUT, "市场状态_上证.csv"), dtype={"date": str})
    return dict(zip(ms["date"], ms["ok"].astype(bool))), ms


def prep(path, expath, ms):
    d = pd.read_csv(os.path.join(OUT, path), dtype={"code": str})
    d["date"] = d["date"].astype(str)
    d["entry_date"] = d["entry_date"].astype(str)
    if expath:
        e = pd.read_csv(os.path.join(OUT, expath), dtype={"code": str})
        e["date"] = e["date"].astype(str)
        d = d.merge(e[["code", "date", "exit_ret", "exit_day", "exit_way"]],
                    on=["code", "date"], how="left", suffixes=("", "_e"))
    if "exit_ret" not in d.columns:
        return None
    d = d[(d["entry_date"] >= WIN[0]) & (d["entry_date"] <= WIN[1])]
    d = d[d["exit_ret"].notna()]
    d = d[~d["exit_way"].astype(str).str.contains("持有")]
    if not len(d):
        return None
    d["strong"] = d["date"].map(ms).fillna(False).astype(bool)
    d["net"] = d["exit_ret"] - COST
    d["crowd"] = d.groupby("date")["code"].transform("size")
    return d


def stat(g):
    n = len(g)
    if n < 50:
        return None
    return dict(n=n, wr=round((g["net"] > 0).mean() * 100, 2),
                mean=round(g["net"].mean(), 3),
                hold=round(g["exit_day"].mean(), 1) if "exit_day" in g else np.nan)


def bucketize(s, q=5):
    try:
        b = pd.qcut(s, q, duplicates="drop")
    except Exception:
        return None
    if b.nunique() < 3:
        return None
    return b


def fmt(b):
    lo, hi = b.left, b.right
    return "%.2f~%.2f" % (lo, hi)


def scan(df, name, tag):
    rows = []
    base = stat(df)
    for f in FACTORS:
        if f not in df.columns:
            continue
        s = df[f]
        if f == "crowd":
            b = pd.cut(s, [0, 3, 10, 30, 80, 1e9],
                       labels=["1-3只", "4-10只", "11-30只", "31-80只", "80只+"])
        else:
            b = bucketize(s)
        if b is None:
            continue
        for k, g in df.groupby(b, observed=True):
            st = stat(g)
            if not st:
                continue
            lab = str(k) if f == "crowd" else fmt(k)
            rows.append(dict(策略=name, 口径=tag, 因子=f, 分档=lab, **st,
                             d胜率=round(st["wr"] - base["wr"], 2),
                             d均值=round(st["mean"] - base["mean"], 3)))
    return base, rows


def main():
    ms, msdf = load_ms()
    up = msdf["ok"].astype(bool).mean() * 100
    print("上证在 MA200 上方占比 %.1f%%（强势日）" % up)
    print("样本窗口 %s ~ %s，净口径扣 %.1f%%\n" % (WIN[0], WIN[1], COST))

    allrows = []
    bases = {}
    for name, (p, ep) in STRATS.items():
        d = prep(p, ep, ms)
        if d is None:
            print("跳过", name)
            continue
        b, rows = scan(d, name, "全样本")
        bases[name] = b
        allrows += rows
        _, rows_s = scan(d[d["strong"]], name, "强市")
        _, rows_w = scan(d[~d["strong"]], name, "弱市")
        allrows += rows_s + rows_w
        print("%-3s 全样本 %6d 条  净胜率 %5.2f%%  净均值 %+6.3f%%  平均持有 %4.1f 日  （强市 %d / 弱市 %d）"
              % (name, b["n"], b["wr"], b["mean"], b["hold"],
                 int(d["strong"].sum()), int((~d["strong"]).sum())))

    res = pd.DataFrame(allrows)
    # 只保留样本量足够的档
    res = res[res["n"] >= 100]
    res.to_csv(os.path.join(OUT, "因子扫描_明细.csv"), index=False, encoding="utf-8-sig")
    print("\n已写出 output/因子扫描_明细.csv（%d 行）\n" % len(res))

    # 打印每个因子的极差（最优档 - 最差档），用来判断哪个因子最有区分度
    print("=== 因子区分度：同一因子内 最优档 与 最差档 的净均值差（pp）===")
    print("%-12s %-6s %8s %8s %8s" % ("因子", "策略", "全样本", "强市", "弱市"))
    print("-" * 46)
    piv = []
    for f in FACTORS:
        for name in STRATS:
            r = {"因子": f, "策略": name}
            for tag in ("全样本", "强市", "弱市"):
                g = res[(res["因子"] == f) & (res["策略"] == name) & (res["口径"] == tag)]
                r[tag] = round(g["mean"].max() - g["mean"].min(), 3) if len(g) >= 2 else np.nan
            piv.append(r)
    pv = pd.DataFrame(piv)
    for _, r in pv.sort_values("全样本", ascending=False).iterrows():
        print("%-12s %-6s %8.3f %8.3f %8.3f" % (r["因子"], r["策略"], r["全样本"], r["强市"], r["弱市"]))
    pv.to_csv(os.path.join(OUT, "因子区分度.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
