"""A股 出场规则扫描：固定止盈止损挡位 + 移动止盈，在真实 high/low 路径上重算。

口径说明
  entry      = 信号次日开盘价（与 signals 里的 entry 一致）
  出场判断   从 entry_date 的下一交易日起（买入当天不可卖，符合 T+1）
  成本       统一在统计时扣 0.3%

用法: python scripts/exit_sweep.py [d1|d2|v3|all]
输出: output/出场优化_对照.csv
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")
BARS = os.path.join(BASE, "data", "bars")
COST = 0.3
MAXD = 60

# 规则：(名称, 止盈%, 止损%, 最长持有, 移动止盈参数)
RULES = [
    ("现行 8/-15/30", 8.0, -15.0, 30, None),
    ("放宽 10/-15/40", 10.0, -15.0, 40, None),
    ("拉长 10/-15/60", 10.0, -15.0, 60, None),
    ("收紧止损 10/-12/45", 10.0, -12.0, 45, None),
    ("高目标 15/-12/60", 15.0, -12.0, 60, None),
    ("小目标 5/-12/30", 5.0, -12.0, 30, None),
    ("移动止盈 5%/4%回撤", None, -12.0, 60, (5.0, 4.0)),
    ("移动止盈 8%/5%回撤", None, -15.0, 60, (8.0, 5.0)),
]

STRATS = {
    "v3": ("signals_v3.csv", "信号退出明细.csv"),
    "d1": ("MA60策略/signals_d1.csv", None),
    "d2": ("MA60缠绕/signals_d2.csv", None),
}


sys.path.insert(0, BASE)
from lib.engine import resolve_bar_file  # noqa: E402


def load_bars(code):
    p = resolve_bar_file(BARS, code)
    if not p:
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            df = pd.read_csv(f, usecols=["date", "open", "high", "low", "close"])
    except Exception:
        return None
    if not len(df):
        return None
    df["date"] = df["date"].astype(str)
    return df


def simulate(hi, lo, cl, tp, sl, maxd, trail):
    """hi/lo/cl 是相对 entry 的百分比数组（已按时间顺序）。"""
    n = min(maxd, len(cl))
    if n == 0:
        return np.nan, 0, "无数据"
    for k in range(n):
        if lo[k] <= sl:
            return sl, k + 1, "止损"
        if tp is not None and hi[k] >= tp:
            return tp, k + 1, "止盈"
        if trail is not None and k >= 1:
            start, back = trail
            peak = np.max(hi[:k + 1])
            if peak >= start and cl[k] <= peak - back:
                return float(cl[k]), k + 1, "移动止盈"
    return float(cl[n - 1]), n, "到期"


def prep(path, expath):
    d = pd.read_csv(os.path.join(OUT, path), dtype={"code": str})
    d["date"] = d["date"].astype(str)
    d["entry_date"] = d["entry_date"].astype(str)
    if expath:
        e = pd.read_csv(os.path.join(OUT, expath), dtype={"code": str})
        e["date"] = e["date"].astype(str)
        d = d.merge(e[["code", "date", "exit_ret"]], on=["code", "date"], how="left")
    d = d[(d["entry_date"] >= "2021-12-08") & (d["entry_date"] <= "2026-12-03")]
    if "pattern" in d.columns:
        d = d[~d["pattern"].astype(str).str.contains("突破回踩")]
    return d[["code", "date", "entry_date"]].drop_duplicates()


def run(name, path, expath):
    sig = prep(path, expath)
    print("%s 信号 %d 条，开始扫描..." % (name, len(sig)), flush=True)
    recs = []
    for code, grp in sig.groupby("code"):
        b = load_bars(code)
        if b is None:
            continue
        dates = b["date"].values
        O = b["open"].values.astype(float)
        H = b["high"].values.astype(float)
        L = b["low"].values.astype(float)
        C = b["close"].values.astype(float)
        idx = {d: i for i, d in enumerate(dates)}
        for _, r in grp.iterrows():
            ie = idx.get(r["entry_date"])
            if ie is None or ie + 1 >= len(C):
                continue
            entry = O[ie]
            if not np.isfinite(entry) or entry <= 0:
                continue
            hi = (H[ie + 1:ie + MAXD + 1] / entry - 1) * 100
            lo = (L[ie + 1:ie + MAXD + 1] / entry - 1) * 100
            cl = (C[ie + 1:ie + MAXD + 1] / entry - 1) * 100
            if not len(cl):
                continue
            row = {"策略": name, "code": code, "date": r["date"], "entry_date": r["entry_date"]}
            for lab, tp, sl, md, tr in RULES:
                ret, day, way = simulate(hi, lo, cl, tp, sl, md, tr)
                row[lab + "|ret"] = ret
                row[lab + "|day"] = day
                row[lab + "|way"] = way
            recs.append(row)
    df = pd.DataFrame(recs)
    print("%s 完成 %d 条" % (name, len(df)), flush=True)
    return df


def summarize(df, name):
    rows = []
    for lab, *_ in RULES:
        ret = pd.to_numeric(df[lab + "|ret"], errors="coerce")
        day = pd.to_numeric(df[lab + "|day"], errors="coerce")
        way = df[lab + "|way"]
        ok = ret.notna()
        net = ret[ok] - COST
        hold = day[ok].mean()
        turn = 250.0 / hold if hold and hold > 0 else np.nan
        rows.append(dict(策略=name, 规则=lab, 条数=int(ok.sum()),
                         净胜率=round((net > 0).mean() * 100, 2),
                         净均值=round(net.mean(), 3),
                         毛均值=round(ret[ok].mean(), 3),
                         持有=round(hold, 1),
                         年换手=round(turn, 1),
                         摩擦全年=round(turn * COST, 2),
                         止盈=round((way[ok] == "止盈").mean() * 100, 1),
                         移动止盈=round((way[ok] == "移动止盈").mean() * 100, 1),
                         止损=round((way[ok] == "止损").mean() * 100, 1),
                         到期=round((way[ok] == "到期").mean() * 100, 1),
                         周转收益=round(net.mean() * turn, 1)))
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    keys = list(STRATS) if which == "all" else [which]
    allrows, cache = [], {}
    for k in keys:
        p, ep = STRATS[k]
        df = run(k.upper(), p, ep)
        cache[k] = df
        allrows += summarize(df, k.upper())
    res = pd.DataFrame(allrows)
    res.to_csv(os.path.join(OUT, "出场优化_对照.csv"), index=False, encoding="utf-8-sig")
    print()
    for name in res["策略"].unique():
        sub = res[res["策略"] == name]
        print("=" * 96)
        print("%s  出场档位对比（净口径，扣 %.1f%%）" % (name, COST))
        print("-" * 96)
        print("%-20s %7s %8s %9s %7s %7s %8s %6s %6s %6s %8s" % (
            "规则", "条数", "净胜率", "净均值", "持有", "年换手", "摩擦全年", "止盈", "止损", "到期", "周转收益"))
        for _, r in sub.iterrows():
            print("%-20s %7d %7.2f%% %8.3f%% %7.1f %7.1f %7.2f%% %6.1f %6.1f %6.1f %+8.1f"
                  % (r["规则"], r["条数"], r["净胜率"], r["净均值"], r["持有"], r["年换手"],
                     r["摩擦全年"], r["止盈"] + r["移动止盈"], r["止损"], r["到期"], r["周转收益"]))
        print()
        best = sub.loc[sub["周转收益"].idxmax()]
        print("→ 周转收益最高：%s（净均值 %.3f%% × 年换手 %.1f = %.1f%%/年）"
              % (best["规则"], best["净均值"], best["年换手"], best["周转收益"]))
    print("\n已写出 output/出场优化_对照.csv")


if __name__ == "__main__":
    main()
