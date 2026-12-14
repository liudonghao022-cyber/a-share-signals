"""出场改造的分年稳健性检验。

对比三档：
  A 现行   固定 8 / -15 / 30
  B 改造   移动止盈 8% 启动 / 5% 回撤 / -15 止损 / 60 日上限
  C 对照   纯持有 60 日（无任何止盈止损）—— 用来检验 B 的收益是不是只是吃了 beta

如果 B 在 2022 熊市里同样优于 A，说明改造有效；如果在熊市里和 C 一起崩，
说明只是一个延长持有期的 beta 暴露。

用法: python scripts/exit_by_year.py
输出: output/出场分年对比.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exit_sweep as E  # noqa: E402

COLS = [("A 现行 8/-15/30", 8.0, -15.0, 30, None),
        ("B 移动止盈 8/5", None, -15.0, 60, (8.0, 5.0)),
        ("C 纯持有 60 日", None, -99.0, 60, None)]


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
            hi = (H[ie + 1:ie + 61] / entry - 1) * 100
            lo = (L[ie + 1:ie + 61] / entry - 1) * 100
            cl = (C[ie + 1:ie + 61] / entry - 1) * 100
            if not len(cl):
                continue
            row = {"策略": name, "date": r["date"], "year": r["date"][:4]}
            for lab, tp, sl, md, tr in COLS:
                ret, day, way = E.simulate(hi, lo, cl, tp, sl, md, tr)
                row[lab] = ret - E.COST
            recs.append(row)
    return pd.DataFrame(recs)


def main():
    frames = []
    for name, (p, ep) in (("V3", ("signals_v3.csv", "信号退出明细.csv")),
                          ("D1", ("MA60策略/signals_d1.csv", None)),
                          ("D2", ("MA60缠绕/signals_d2.csv", None))):
        df = run(name, p, ep)
        print("%s %d 条" % (name, len(df)), flush=True)
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    labs = [c[0] for c in COLS]
    rows = []
    for name in allp["策略"].unique():
        for y, g in allp[allp["策略"] == name].groupby("year"):
            r = {"策略": name, "年": y, "条数": len(g)}
            for lab in labs:
                r[lab] = round(g[lab].mean(), 3)
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(E.OUT, "出场分年对比.csv"), index=False, encoding="utf-8-sig")

    for name in res["策略"].unique():
        sub = res[res["策略"] == name]
        print("\n=== %s 分年净均值（扣 0.3%%）===" % name)
        print("%-6s %7s %10s %10s %10s %10s" % ("年", "条数", "A 现行", "B 移动止盈", "C 纯持有", "B-A"))
        for _, r in sub.iterrows():
            print("%-6s %7d %9.3f%% %9.3f%% %9.3f%% %+9.3f"
                  % (r["年"], r["条数"], r[labs[0]], r[labs[1]], r[labs[2]], r[labs[1]] - r[labs[0]]))
        full = sub[["条数"] + labs].copy()
        w = full[labs[0]].mul(full["条数"]).sum() / full["条数"].sum()
        b = full[labs[1]].mul(full["条数"]).sum() / full["条数"].sum()
        c = full[labs[2]].mul(full["条数"]).sum() / full["条数"].sum()
        win = (sub[labs[1]] > sub[labs[0]]).sum()
        print("加权均值  A %.3f%%  B %.3f%%  C %.3f%%    B 优于 A 的年份 %d/%d"
              % (w, b, c, win, len(sub)))
    print("\n已写出 output/出场分年对比.csv")


if __name__ == "__main__":
    main()
