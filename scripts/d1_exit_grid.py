# -*- coding: utf-8 -*-
"""D1 离场规则网格：同一批信号，只换离场，看胜率/均值/持有。

用法: python scripts/d1_exit_grid.py
输出: output/MA60策略/离场网格.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402

H = 30
CONFIGS = [
    ("+8% / -15% / 无MA60止损", 0.08, 0.15, None),
    ("+8% / -15% / 跌破MA60×0.98", 0.08, 0.15, 0.02),
    ("+8% / -15% / 跌破MA60×0.95", 0.08, 0.15, 0.05),
    ("+8% / -15% / 跌破MA60×0.92", 0.08, 0.15, 0.08),
    ("+10% / -15% / 无MA60止损", 0.10, 0.15, None),
    ("+10% / -20% / 无MA60止损", 0.10, 0.20, None),
    ("+6% / -15% / 无MA60止损", 0.06, 0.15, None),
]


def main():
    d = mdirs("A股", create=True)
    sig = pd.read_csv(os.path.join(d.output, "MA60策略", "signals_d1.csv"), dtype={"code": str})
    print(f"信号 {len(sig)} 条，{sig.code.nunique()} 只", flush=True)
    acc = {c[0]: {"n": 0, "win": 0, "sum": 0.0, "days": 0,
                  "tp": 0, "sl": 0, "ma": 0, "exp": 0} for c in CONFIGS}

    for code, g in sig.groupby("code"):
        bars = engine.load_bars(d.bars, code)
        if bars is None:
            continue
        f = (bars["adjclose"] / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        C = bars["adjclose"].to_numpy(float)
        O = (bars["open"].astype(float) * f).to_numpy()
        Hh = (bars["high"].astype(float) * f).to_numpy()
        Ll = (bars["low"].astype(float) * f).to_numpy()
        MA60 = pd.Series(C).rolling(60).mean().to_numpy()
        pos = {x: i for i, x in enumerate(bars["date"].astype(str))}
        n = len(C)
        for r in g.itertuples():
            j = pos.get(str(r.entry_date))
            if j is None:
                continue
            entry = O[j]
            if not (entry > 0):
                continue
            end = min(j + H - 1, n - 1)
            for name, tp, sl, ma_stop in CONFIGS:
                ret, day, way = C[end] / entry - 1, end - j + 1, "exp"
                for k in range(j, end + 1):
                    if C[k] / entry - 1 <= -sl:
                        ret, day, way = -sl, k - j + 1, "sl"
                        break
                    if ma_stop and C[k] <= MA60[k] * (1 - ma_stop):
                        ret, day, way = C[k] / entry - 1, k - j + 1, "ma"
                        break
                    if Hh[k] / entry - 1 >= tp:
                        ret, day, way = tp, k - j + 1, "tp"
                        break
                a = acc[name]
                a["n"] += 1
                a["win"] += int(ret > 0)
                a["sum"] += ret
                a["days"] += day
                a[way] += 1

    rows = []
    for name, a in acc.items():
        n = a["n"]
        rows.append({"离场": name, "样本": n,
                     "胜率%": round(a["win"] / n * 100, 2) if n else 0,
                     "均值%": round(a["sum"] / n * 100, 3) if n else 0,
                     "平均持有": round(a["days"] / n, 1) if n else 0,
                     "止盈%": round(a["tp"] / n * 100, 1) if n else 0,
                     "止损%": round(a["sl"] / n * 100, 1) if n else 0,
                     "跌破MA60%": round(a["ma"] / n * 100, 1) if n else 0,
                     "到期%": round(a["exp"] / n * 100, 1) if n else 0})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(d.output, "MA60策略", "离场网格.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
