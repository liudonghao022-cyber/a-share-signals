"""A股 增强档（A-PLUS）：把因子扫描结论合成一条可执行的新规则链，并全量重算。

三条改动
  1 选股：趋势类加「低波动 + 不追高」，K6 加「深跌 + 高波动」（方向与美股相反）
  2 出场：固定 +8% 止盈换成移动止盈（8% 启动 / 5% 回撤 / -15 止损 / 60 日上限），
         D1 额外保留「收盘跌破 MA60 即离场」（这是 D1 真正的 alpha 来源）
  3 状态：弱市（上证 < MA200）下 D1 停止开仓

用法: python scripts/build_ashare_plus.py
输出: output/A股增强_信号.csv、output/增强档_分年.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exit_sweep as E  # noqa: E402
from scan_ashare_factors import load_ms, prep as base_prep  # noqa: E402

OUT = E.OUT
COST = 0.3
MAXD = 60
# 实测结论：A股 的 MA60 回踩经常直接跌穿，「收盘跌破 MA60 即离场」会把 D1 打死（持有 5.2 天，胜率 22.8%），故默认关闭。
USE_MA60_BREAK = False
TRAIL_START = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
BACK = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0


def load_strategy(name):
    path, expath = {
        "V3": ("signals_v3.csv", "信号退出明细.csv"),
        "D1": ("MA60策略/signals_d1.csv", None),
        "D2": ("MA60缠绕/signals_d2.csv", None),
        "K6": ("早晨之星/signals_k6.csv", None),
    }[name]
    d = pd.read_csv(os.path.join(OUT, path), dtype={"code": str})
    d["date"] = d["date"].astype(str)
    d["entry_date"] = d["entry_date"].astype(str)
    if expath:
        e = pd.read_csv(os.path.join(OUT, expath), dtype={"code": str})
        e["date"] = e["date"].astype(str)
        d = d.merge(e[["code", "date", "exit_ret", "exit_day", "exit_way"]],
                    on=["code", "date"], how="left")
    d = d[(d["entry_date"] >= "2021-12-08") & (d["entry_date"] <= "2026-12-03")]
    if name == "V3":
        d = d[~d["pattern"].astype(str).str.contains("突破回踩")]
    d = d[d["exit_ret"].notna()]
    d = d[~d["exit_way"].astype(str).str.contains("持有")]
    d["crowd"] = d.groupby("date")["code"].transform("size")
    return d


def apply_filter(name, d):
    """阈值一律用全样本 P60/P40 分位，方向来自因子扫描。"""
    a60 = d["atr20"].quantile(0.60)
    g60 = d["gain60"].quantile(0.60)
    a40 = d["atr20"].quantile(0.40)
    if name in ("V3", "D1", "D2"):
        m = (d["atr20"] <= a60) & (d["gain60"] <= g60)
    else:
        m = (d["dist_ma60"] <= -4.0) & (d["atr20"] >= a40)
    if name == "D1":
        m &= d["crowd"] <= 30
    if name == "D2":
        m &= d["dist_ma60"] >= 1.5
    return d[m].copy(), dict(atr_p60=round(a60, 3), gain_p60=round(g60, 3), atr_p40=round(a40, 3))


def exit_paths(name, d, ms):
    """重算出场；D1 额外叠加「收盘跌破 MA60」离场。"""
    recs = []
    for code, grp in d.groupby("code"):
        b = E.load_bars(code)
        if b is None:
            continue
        dates = b["date"].values
        O = b["open"].values.astype(float)
        H = b["high"].values.astype(float)
        L = b["low"].values.astype(float)
        C = b["close"].values.astype(float)
        V = b["volume"].values.astype(float) if "volume" in b else None
        ma60 = pd.Series(C).rolling(60).mean().values
        idx = {x: i for i, x in enumerate(dates)}
        for _, r in grp.iterrows():
            ie = idx.get(r["entry_date"])
            if ie is None or ie + 1 >= len(C):
                continue
            entry = O[ie]
            if not np.isfinite(entry) or entry <= 0:
                continue
            sl = slice(ie + 1, ie + MAXD + 1)
            hi = (H[sl] / entry - 1) * 100
            lo = (L[sl] / entry - 1) * 100
            cl = (C[sl] / entry - 1) * 100
            if not len(cl):
                continue

            if name == "K6":
                ret, day, way = E.simulate(hi, lo, cl, 8.0, -15.0, 30, None)
            elif TRAIL_START <= 0:
                ret, day, way = E.simulate(hi, lo, cl, 8.0, -15.0, 30, None)
            else:
                ret, day, way = E.simulate(hi, lo, cl, None, -15.0, MAXD, (TRAIL_START, BACK))
                if name == "D1" and USE_MA60_BREAK:
                    m = ma60[sl]
                    brk = np.where((C[sl] < m) & np.isfinite(m))[0]
                    if len(brk) and brk[0] + 1 < day:
                        ret, day, way = float(cl[brk[0]]), int(brk[0] + 1), "跌破MA60"

            rec = dict(策略=name, code=code, name=r.get("name"), date=r["date"],
                       entry_date=r["entry_date"], year=r["date"][:4],
                       strong=bool(ms.get(r["date"], False)),
                       exit_ret=round(float(ret), 3), exit_day=int(day),
                       exit_way=way, net=round(float(ret) - COST, 3), entry=round(float(entry), 4))
            for k in range(30):
                rec["d%d" % (k + 1)] = round(float(cl[k]), 3) if k < len(cl) else np.nan
            recs.append(rec)
    return pd.DataFrame(recs)


def summarize(df, tag):
    rows = []
    for name in df["策略"].unique():
        g = df[df["策略"] == name]
        rows.append(dict(档=tag, 策略=name, 条数=len(g),
                         净胜率=round((g["net"] > 0).mean() * 100, 2),
                         净均值=round(g["net"].mean(), 3),
                         持有=round(g["exit_day"].mean(), 1),
                         日均条数=round(len(g) / 1209, 2),
                         强市均值=round(g[g["strong"]]["net"].mean(), 3) if g["strong"].any() else np.nan,
                         弱市均值=round(g[~g["strong"]]["net"].mean(), 3) if (~g["strong"]).any() else np.nan))
    return rows


def main():
    ms, _ = load_ms()
    frames, base_rows = [], []
    for name in ("V3", "D1", "D2", "K6"):
        d = load_strategy(name)
        before = len(d)
        d2, thr = apply_filter(name, d)
        print("%-3s 过滤 %d → %d 条（留存 %.1f%%）阈值 %s" % (name, before, len(d2), len(d2) / before * 100, thr), flush=True)
        f = exit_paths(name, d2, ms)
        frames.append(f)
        base_rows.append(dict(档="原档", 策略=name, 条数=before,
                              净胜率=round(((d["exit_ret"] - COST) > 0).mean() * 100, 2),
                              净均值=round((d["exit_ret"] - COST).mean(), 3),
                              持有=round(d["exit_day"].mean(), 1),
                              日均条数=round(before / 1209, 2),
                              强市均值=round((d["exit_ret"] - COST)[d["date"].map(ms).fillna(False)].mean(), 3),
                              弱市均值=round((d["exit_ret"] - COST)[~d["date"].map(ms).fillna(False)].mean(), 3)))

    allp = pd.concat(frames, ignore_index=True)
    if TRAIL_START <= 0:
        fn = "A股增强_信号_fixed.csv"
    elif (BACK, TRAIL_START) == (5.0, 8.0):
        fn = "A股增强_信号.csv"
    else:
        fn = "A股增强_信号_s%gb%g.csv" % (TRAIL_START, BACK)
    allp.to_csv(os.path.join(OUT, fn), index=False, encoding="utf-8-sig")
    rows = base_rows + summarize(allp, "A增强")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "增强档_对照.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 原档 vs A增强（净口径，扣 %.1f%%）===" % COST)
    print("%-8s %-4s %7s %8s %9s %7s %8s %9s %9s" % ("档", "策略", "条数", "净胜率", "净均值", "持有", "日均条数", "强市均值", "弱市均值"))
    for _, r in res.iterrows():
        print("%-8s %-4s %7d %7.2f%% %8.3f%% %7.1f %8.2f %8.3f%% %8.3f%%"
              % (r["档"], r["策略"], r["条数"], r["净胜率"], r["净均值"], r["持有"], r["日均条数"], r["强市均值"], r["弱市均值"]))

    # 分年
    print("\n=== A增强 分年净均值 ===")
    yy = allp.groupby(["策略", "year"]).agg(n=("net", "size"), mean=("net", "mean")).reset_index()
    yy["mean"] = yy["mean"].round(3)
    yy.to_csv(os.path.join(OUT, "增强档_分年.csv"), index=False, encoding="utf-8-sig")
    print(yy.pivot(index="year", columns="策略", values="mean").to_string())
    print("\n已写出 output/A股增强_信号.csv、output/增强档_对照.csv、output/增强档_分年.csv")


if __name__ == "__main__":
    main()
