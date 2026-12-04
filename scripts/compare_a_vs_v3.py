# -*- coding: utf-8 -*-
"""对比：A 单跑 vs A+K7（V3）。同一套槽位/净值算法，只改信号集。"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))
import capital_sim as cs  # noqa: E402
from lib.paths import mdirs  # noqa: E402

d = mdirs("A股", create=True)
cal = cs.load_calendar(d)
INIT = 100000.0
months = len(cal) / 21.0


def stats(df, name):
    n = len(df)
    n_month = n / months
    hold = float(df["exit_day"].mean())
    conc = max(1.0, n_month * hold / 21.0)
    slots = round(max(3.0, min(conc, 40.0)), 2)
    pct = 1.0 / slots
    m, eq, used = cs.simulate2(df, cal, INIT, 0.0, pct)
    r = eq[1:] / eq[:-1] - 1
    vol = r.std() * np.sqrt(252)
    years = len(eq) / 252.0
    cagr = (eq[-1] / eq[0]) ** (1 / years) - 1
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min()
    print(f"{name:10} 信号 {n:>6,} 月均 {n_month:5.1f} 笔 持有 {hold:4.1f} 天 并发 {conc:5.1f} 槽位 {slots:5.1f}")
    print(f"{'':10} 年化 {cagr*100:5.2f}%  波动 {vol*100:5.2f}%  夏普(rf2%) {(cagr-0.02)/vol:5.2f}  回撤 {dd*100:6.1f}%  卡玛 {cagr/abs(dd):4.2f}")
    print(f"{'':10} 胜率 {(df.exit_ret>0).mean()*100:5.1f}%  单笔均值 {df.exit_ret.mean():+5.2f}%  占用 {used.mean()/eq.mean()*100:5.1f}%")
    return cagr, dd, (cagr - 0.02) / vol


base = cs.load_strategy(d, "V3")
k7 = base[base["pattern"].astype(str).str.contains("突破回踩")].copy()
a = base[~base["pattern"].astype(str).str.contains("突破回踩")].copy()

print("=" * 78)
stats(a, "A 单跑")
print("-" * 78)
stats(k7, "K7 单跑")
print("-" * 78)
stats(base, "A+K7 (V3)")
print("=" * 78)
