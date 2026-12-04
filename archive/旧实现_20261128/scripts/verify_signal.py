# -*- coding: utf-8 -*-
"""独立复算某只票某一天的选股条件，用来交叉验证 backtest.py 的结果。

用法: python scripts/verify_signal.py 600713 2025-12-10
"""
import gzip
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys_path_root = BASE
import sys as _sys
_sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402


def main():
    ticker, day = sys.argv[1], sys.argv[2]
    BARS = mdirs().bars
    if "A股" == "A股":
        sym = ticker + (".SS" if ticker.startswith("6") else ".SZ") if ticker.isdigit() else ticker
    else:
        sym = ticker
    path = os.path.join(BARS, sym + ".csv.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        df = pd.read_csv(io.StringIO(f.read()))
    df = df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    if "adjclose" not in df or df["adjclose"].isna().all():
        df["adjclose"] = df["close"]
    df["adjclose"] = df["adjclose"].fillna(df["close"])
    f = (df["adjclose"] / df["close"]).values
    C = df["adjclose"].values
    O = df["open"].values * f
    H = df["high"].values * f
    L = df["low"].values * f
    V = df["volume"].fillna(0).values.astype(float)

    def ma(a, n):
        return pd.Series(a).rolling(n).mean().values

    def ema(a, n):
        return pd.Series(a).ewm(span=n, adjust=False).mean().values

    MA5, MA10, MA20, MA60 = ma(C, 5), ma(C, 10), ma(C, 20), ma(C, 60)
    VMA5 = ma(V, 5)
    DIF = ema(C, 12) - ema(C, 26)
    DEA = ema(DIF, 9)
    MCD = 2 * (DIF - DEA)

    hit = np.flatnonzero(df["date"].values == day)
    if len(hit) == 0:
        print(f"{day} 不是 {sym} 的交易日，最近日期: {df['date'].iloc[-5:].tolist()}")
        return
    i = hit[0]
    p = i - 1

    chk = lambda name, ok, extra="": print(f"{'PASS' if ok else 'FAIL'}  {name:14s} {extra}")

    print(f"\n=== {sym} @ {day} (K线序号 {i}) ===")
    print(f"复权收盘 {C[i]:.4f}  原始收盘 {df['close'].iloc[i]:.3f}")
    print(f"MA5={MA5[i]:.3f} MA10={MA10[i]:.3f} MA20={MA20[i]:.3f} MA60={MA60[i]:.3f}")
    print(f"DIF={DIF[i]:.4f} DEA={DEA[i]:.4f} MCD={MCD[i]:.4f}  前一日MCD={MCD[p]:.4f}")
    print(f"量={V[i]:.0f} 量比V/MA5={V[i]/VMA5[i]:.2f}  5日均量={VMA5[i]:.0f}\n")

    chk("T1 收盘>MA20>MA60", C[i] > MA20[i] and MA20[i] > MA60[i])
    chk("T2 均线上行", MA20[i] > MA20[i - 5] and MA60[i] >= MA60[i - 5],
        f"MA20:{MA20[i]-MA20[i-5]:+.3f} MA60:{MA60[i]-MA60[i-5]:+.3f}")
    chk("T3 多头排列", MA5[i] > MA10[i] > MA20[i] > MA60[i])
    chk("T4 距MA60<15%", C[i] / MA60[i] - 1 < 0.15, f"{100*(C[i]/MA60[i]-1):.2f}%")
    chk("M1 DIF>DEA&DIF>-0.05", DIF[i] > DEA[i] and DIF[i] > -0.05)
    chk("M2 红柱放大", MCD[i] > 0 and MCD[i] > MCD[p])
    chk("M3 DIF上行", DIF[i] > DIF[p])
    chk("V1 量比1.5~4", V[i] > VMA5[i] * 1.5 and V[i] < VMA5[i] * 4)
    pct = C[i] / C[p] - 1
    rng = H[i] - L[i]
    K1 = pct >= 0.05 and C[i] > O[i] and rng > 0 and (C[i] - O[i]) / rng > 0.6
    K2 = C[i] > O[i] and C[p] < O[p] and C[i] > O[p] and O[i] < C[p]
    K3 = all(C[i - k] > O[i - k] and C[i - k] > C[i - k - 1] for k in range(3))
    K4 = O[i] < MA5[i] and C[i] > MA5[i] and C[i] > MA10[i] and C[i] > MA20[i] and (C[i] - O[i]) / O[i] > 0.03
    chk("K1 大阳线", K1, f"涨幅{100*pct:.2f}%")
    chk("K2 看涨吞没", K2)
    chk("K3 红三兵", K3)
    chk("K4 一阳穿多线", K4)
    print(f"\n触发(K1|K2|K3|K4) = {K1 or K2 or K3 or K4}")
    gain60 = C[i] / C[i - 60] - 1
    print(f"近60日涨幅 {100*gain60:.2f}%")
    print(f"一字板 {(H[i]-L[i])/C[p] < 0.005 and pct > 0.09}")
    print(df.iloc[max(0, i - 6):i + 1][["date", "open", "high", "low", "close", "volume"]].to_string(index=False))


if __name__ == "__main__":
    main()
