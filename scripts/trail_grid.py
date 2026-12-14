"""移动止盈参数敏感性：避免把 8%/5% 当成过拟合出来的最优点。

对 V3 与 D1 跑 start × back 网格，看最优区域是否成片稳定。

用法: python scripts/trail_grid.py
输出: output/移动止盈_参数网格.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exit_sweep as E  # noqa: E402

STARTS = [5.0, 6.0, 8.0, 10.0, 12.0]
BACKS = [3.0, 4.0, 5.0, 6.0, 8.0]
SL = -15.0
MAXD = 60


def run(name, path, expath):
    sig = E.prep(path, expath)
    recs = []
    for code, grp in sig.groupby("code"):
        b = E.load_bars(code)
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
            base = {"策略": name, "code": code, "date": r["date"]}
            for s in STARTS:
                for bk in BACKS:
                    ret, day, way = E.simulate(hi, lo, cl, None, SL, MAXD, (s, bk))
                    base["%g/%g|ret" % (s, bk)] = ret
                    base["%g/%g|day" % (s, bk)] = day
            recs.append(base)
    return pd.DataFrame(recs)


def main():
    rows = []
    for name, (p, ep) in (("V3", ("signals_v3.csv", "信号退出明细.csv")),
                          ("D1", ("MA60策略/signals_d1.csv", None))):
        df = run(name, p, ep)
        print("%s %d 条" % (name, len(df)), flush=True)
        for s in STARTS:
            for bk in BACKS:
                k = "%g/%g" % (s, bk)
                ret = pd.to_numeric(df[k + "|ret"], errors="coerce")
                day = pd.to_numeric(df[k + "|day"], errors="coerce")
                net = ret.dropna() - E.COST
                hold = day[ret.notna()].mean()
                turn = 250.0 / hold
                rows.append(dict(策略=name, start=s, back=bk,
                                 净胜率=round((net > 0).mean() * 100, 2),
                                 净均值=round(net.mean(), 3),
                                 持有=round(hold, 1),
                                 周转收益=round(net.mean() * turn, 1)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(E.OUT, "移动止盈_参数网格.csv"), index=False, encoding="utf-8-sig")
    for name in res["策略"].unique():
        sub = res[res["策略"] == name]
        print("\n=== %s 净均值（行=启动门槛，列=回撤幅度）===" % name)
        print(sub.pivot(index="start", columns="back", values="净均值").to_string())
        print("\n=== %s 周转收益 ===" % name)
        print(sub.pivot(index="start", columns="back", values="周转收益").to_string())
    print("\n已写出 output/移动止盈_参数网格.csv")


if __name__ == "__main__":
    main()
