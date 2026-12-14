# -*- coding: utf-8 -*-
"""流动性扫荡 · 出场档位对比（A股 专用）。

为什么要做：美股原档 +8%/−15%/30 日 在 A股 是「高胜率但负期望」——
止盈 50.5%、止损 26.3%、到期 23.2%，净胜率 56.5% 但净均值 −0.88%。
原因是 A股 波动更大、T+1 让出场至少滞后一天，−15% 的宽止损把单笔亏损放大到
−15.5%（美股同档单笔亏损更浅）。所以这里把「一次扫描、多档出场」跑一遍找合适档。

做法：信号判定只扫一次（与 build_liquidity_sweep.py 完全相同的入场条件），
每条信号缓存建仓后 60 根 K 线的 O/H/L/C，再对每个档位重放出场。

用法: python scripts/liquidity_variants.py
输出: output/流动性扫荡_参数对比.csv（每档一行）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine, profiles  # noqa: E402
from lib.indicators import build  # noqa: E402
from lib.paths import mdirs  # noqa: E402

LOOKBACK = 20
MIN_LOWER_SHADOW = 0.4
MIN_VR = 1.2
MAX_GAP = 0.01
COST = 0.3
MAX_TURNOVER = 0.05
PATH_LEN = 60

# (标签, 止盈%, 止损%, 持有上限)
VARIANTS = [
    ("美股原档 8/15/30", 8.0, 15.0, 30),
    ("收紧止损 8/10/30", 8.0, 10.0, 30),
    ("收紧止损 8/8/30", 8.0, 8.0, 30),
    ("短打 5/10/30", 5.0, 10.0, 30),
    ("短打 5/8/20", 5.0, 8.0, 20),
    ("高止盈 10/12/30", 10.0, 12.0, 30),
    ("跟弱反同档 8/结构/10", 8.0, 0.0, 10),   # 0=用结构止损（信号日低点−0.3ATR）
]


def main():
    p = profiles.get("A股-V3")
    d = mdirs("A股", create=True)

    nmc = {}
    if os.path.exists(d.float_cap):
        cdf = pd.read_csv(d.float_cap, dtype={"ticker": str})
        nmc = {r["ticker"]: float(r["nmc_wan"]) for _, r in cdf.iterrows()}
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    meta = {r["symbol"]: {"name": r.get("name", ""), "ticker": r.get("ticker", ""),
                          "nmc_wan": nmc.get(r.get("ticker", ""))}
            for _, r in univ.iterrows()}
    syms = sorted({s for s in meta if os.path.exists(
        os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))})
    print(f"扫描 {len(syms)} 只…", flush=True)

    recs = []
    t0 = time.time()
    for k, sym in enumerate(syms, 1):
        df = engine.load_bars(d.bars, sym)
        if df is None:
            continue
        try:
            dd = build(df, p)
        except Exception:  # noqa: BLE001
            continue
        if len(dd) < 140:
            continue
        name = str(meta[sym].get("name", "") or "")
        if p.exclude_st and ("ST" in name.upper() or "退" in name):
            continue
        C, O, H, L, V = dd["C"], dd["O"], dd["H"], dd["L"], dd["V"]
        rng = (H - L).replace(0, np.nan)
        lower_sh = (np.minimum(O, C) - L) / rng
        vr = V / dd["VMA5"].replace(0, np.nan)
        prior_low = L.rolling(LOOKBACK).min().shift(1)
        _nmc = meta[sym].get("nmc_wan")
        turnover = ((dd["raw"] * V) / (float(_nmc) * 1e4)
                    if (_nmc and _nmc == _nmc and _nmc > 0)
                    else pd.Series(np.nan, index=dd.index))
        ok = ((dd["raw"] >= p.min_price) & (dd["adv20"] >= p.min_adv) & (dd["bar_no"] >= 120)
              & (~dd["excluded"].fillna(False)) & (~dd["yizi"].fillna(False))
              & (dd["pct"] > -0.08) & (C > O) & (L < prior_low) & (C > prior_low)
              & (lower_sh >= MIN_LOWER_SHADOW) & (vr >= MIN_VR)
              & ((turnover.isna()) | (turnover <= MAX_TURNOVER)))
        idx = np.flatnonzero(np.asarray(ok.fillna(False), dtype=bool))
        if len(idx) == 0:
            continue
        Ca, Oa, Ha, La = (C.to_numpy(float), O.to_numpy(float),
                          H.to_numpy(float), L.to_numpy(float))
        dta = dd["date"].astype(str).to_numpy()
        n = len(Ca)
        for i in idx:
            j = i + 1
            if j >= n:
                continue
            entry = Oa[j]
            if entry <= 0 or Oa[j] / Ca[i] - 1 >= MAX_GAP:
                continue
            if (Ha[j] - La[j]) / max(Oa[j], 1e-9) < 0.005 and Ca[j] > Oa[j]:
                continue
            e = min(j + PATH_LEN, n)
            recs.append({
                "dm": dta[i], "de": dta[j], "entry": entry,
                "sig_low": La[i], "sig_close": Ca[i],
                "O": Oa[j + 1:e], "H": Ha[j + 1:e], "L": La[j + 1:e], "C": Ca[j + 1:e],
            })
        if k % 1500 == 0:
            print(f"  {k}/{len(syms)} 候选 {len(recs)} {time.time()-t0:.0f}s", flush=True)

    print(f"候选 {len(recs)} 条，开始跑档位…", flush=True)

    rows = []
    for label, tp_pct, sl_pct, hold in VARIANTS:
        rets = []
        for r in recs:
            entry = r["entry"]
            # 结构止损档：信号日低点 − 0.3×ATR（用当日振幅近似 ATR）
            if sl_pct == 0.0:
                atr = (r["sig_close"] - r["sig_low"]) / max(r["sig_close"], 1e-9)
                sl = min(r["sig_low"] - 0.3 * atr * r["sig_close"], entry * 0.97)
            else:
                sl = entry * (1 - sl_pct / 100)
            tp = entry * (1 + tp_pct / 100)
            O, H, L, C = r["O"], r["H"], r["L"], r["C"]
            m_max = min(hold, len(C))
            got = None
            for m in range(m_max):
                if L[m] <= sl:
                    px = O[m] if O[m] <= sl else sl
                    got = (px / entry - 1) * 100
                    break
                if H[m] >= tp:
                    px = O[m] if O[m] >= tp else tp
                    got = (px / entry - 1) * 100
                    break
            if got is None:
                if m_max == 0:
                    continue
                got = (C[m_max - 1] / entry - 1) * 100
            rets.append(got)
        a = np.array(rets)
        net = a - COST
        rows.append({
            "档位": label, "样本": len(a),
            "毛胜率%": round((a > 0).mean() * 100, 2),
            "净胜率%": round((net > 0).mean() * 100, 2),
            "毛均值%": round(a.mean(), 3),
            "净均值%": round(net.mean(), 3),
            "净中位%": round(float(np.median(net)), 2),
            "稳健净均值%": round(net[np.abs(net) <= 25].mean(), 3),
        })
        print(rows[-1], flush=True)

    out = pd.DataFrame(rows).sort_values("净均值%", ascending=False)
    path = os.path.join(d.output, "流动性扫荡_参数对比.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("\n" + out.to_string(index=False))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
