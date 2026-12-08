# -*- coding: utf-8 -*-
"""为「路径质量」建模准备数据集：每个候选日算特征 + 标签（30 日内摸 +8% 且不破 -15%）。

输出 output/daily_ml.npz: X(特征), y(标签), day(交易日序号), r2(2%/-10%/20日收益), r8(8%/-15%/30日收益)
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


def main():
    p = profiles.get("A股-V3")
    d = mdirs("A股", create=True)
    cal = sorted(pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"),
                             dtype={"date": str}).query("horizon == 1")["date"].unique())
    day_idx = {x: i for i, x in enumerate(cal)}
    idx_ok = pd.read_csv(os.path.join(d.output, "市场状态.csv"), dtype={"date": str})
    ok_map = dict(zip(idx_ok["date"], idx_ok["ok"].astype(bool)))
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    syms = sorted({s for s in univ["symbol"].astype(str) if os.path.exists(
        os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))})
    print(f"{len(syms)} 只…", flush=True)

    X, Y, D, R2, R8 = [], [], [], [], []
    CIDX, MG, MD = [], [], []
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
        C = dd["C"]; O = dd["O"]; H = dd["H"]; L = dd["L"]
        ma10, ma20, ma60 = dd["MA10"], dd["MA20"], dd["MA60"]
        dif, dea, mcd = dd["DIF"], dd["DEA"], dd["MCD"]
        # RSI / KDJ
        diff = C.diff()
        up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        llv = L.rolling(9).min(); hhv = H.rolling(9).max()
        rsv = (C - llv) / (hhv - llv).replace(0, np.nan) * 100
        kk = rsv.ewm(alpha=1 / 3, adjust=False).mean()
        kd = kk.ewm(alpha=1 / 3, adjust=False).mean()
        jj = 3 * kk - 2 * kd
        hi20 = H.rolling(20).max(); lo20 = L.rolling(20).min()
        hi60 = H.rolling(60).max()
        r20 = C / C.shift(20) - 1
        r60 = C / C.shift(60) - 1
        pos20 = (C - lo20) / (hi20 - lo20).replace(0, np.nan)
        low20 = C <= C.rolling(20).min() * 1.001
        div = low20 & (dif > dif.shift(20)) & (dif < 0)
        idx_r20 = pd.Series([ok_map.get(x, False) for x in dd["date"].astype(str)], index=dd.index).astype(float)

        # 2026-12-08 移植：门槛改读 A股-V3 参数档（原美股写死 5 元 / 2000 万 / ATR 5%）
        ok = ((dd["raw"] >= p.min_price) & (dd["adv20"] >= p.min_adv)
              & (dd["atr20"] <= (p.atr_max or 0.05))
              & (dd["bar_no"] >= 120) & (~dd["excluded"].fillna(False))
              & (~dd["yizi"].fillna(False))
              & (C > ma60) & (dd["gain60"] <= p.gain60_max))
        idx = np.flatnonzero(np.asarray(ok.fillna(False), dtype=bool))
        if len(idx) == 0:
            continue
        Oa, Ha, La, Ca = O.to_numpy(float), H.to_numpy(float), L.to_numpy(float), C.to_numpy(float)
        dates = dd["date"].astype(str).to_numpy()
        for i in idx:
            j = i + 1
            if j + 30 >= len(Ca):
                continue
            entry = Oa[j]
            if entry <= 0 or Oa[j] / Ca[i] - 1 >= 0.01:   # 次日高开 ≥1% 不采样
                continue
            hi = Ha[j:j + 31].max(); lo = La[j:j + 31].min()
            mg = hi / entry - 1; md = lo / entry - 1
            yv = 1 if (mg >= 0.08 and md >= -0.15) else 0
            # 2%/-10%/20d
            ret2 = None
            for m in range(j, min(j + 20, len(Ca))):
                if La[m] <= entry * 0.90:
                    ret2 = -0.10 if Oa[m] >= entry * 0.90 else Oa[m] / entry - 1
                    break
                if Ha[m] >= entry * 1.02:
                    ret2 = 0.02 if Oa[m] <= entry * 1.02 else Oa[m] / entry - 1
                    break
            if ret2 is None:
                ret2 = Ca[min(j + 19, len(Ca) - 1)] / entry - 1
            # 8%/-15%/30d
            ret8 = None
            for m in range(j, min(j + 30, len(Ca))):
                if La[m] <= entry * 0.85:
                    ret8 = -0.15 if Oa[m] >= entry * 0.85 else Oa[m] / entry - 1
                    break
                if Ha[m] >= entry * 1.08:
                    ret8 = 0.08 if Oa[m] <= entry * 1.08 else Oa[m] / entry - 1
                    break
            if ret8 is None:
                ret8 = Ca[min(j + 29, len(Ca) - 1)] / entry - 1
            X.append([
                float(rsi.iloc[i]), float(kk.iloc[i]), float(kd.iloc[i]), float(jj.iloc[i]),
                float(dif.iloc[i] / Ca[i] * 100), float(mcd.iloc[i] / Ca[i] * 100),
                float(Ca[i] / ma20.iloc[i] - 1), float(Ca[i] / ma60.iloc[i] - 1),
                float(ma20.iloc[i] / ma60.iloc[i] - 1),
                float(dd["atr20"].iloc[i]), float(dd["vr"].iloc[i]) if np.isfinite(dd["vr"].iloc[i]) else 0.0,
                float(np.log10(max(dd["adv20"].iloc[i], 1))),
                float(r20.iloc[i]), float(r60.iloc[i]), float(pos20.iloc[i]),
                float(Ca[i] / hi60.iloc[i] - 1), float(np.log10(max(Ca[i], 0.01))),
                float(idx_r20.iloc[i]), float(div.iloc[i]), float(Ca[i] / ma10.iloc[i] - 1),
                float((mcd.iloc[i] > 0) and (mcd.iloc[i] >= mcd.iloc[i - 1])),   # 只保留红柱且放大
            ])
            Y.append(yv)
            CIDX.append(k - 1)
            MG.append(float(mg * 100)); MD.append(float(md * 100))
            D.append(day_idx.get(dates[i], -1))
            R2.append(ret2 * 100)
            R8.append(ret8 * 100)
        if k % 1000 == 0:
            print(f"  {k}/{len(syms)} 样本 {len(Y)} {time.time()-t0:.0f}s", flush=True)

    X = np.asarray(X, dtype=np.float32); Y = np.asarray(Y, dtype=np.int8)
    D = np.asarray(D, dtype=np.int32)
    np.savez_compressed(os.path.join(d.output, "daily_ml.npz"),
                        X=X, y=Y, day=D, r2=np.asarray(R2, np.float32),
                        r8=np.asarray(R8, np.float32),
                        cidx=np.asarray(CIDX, np.int32), codes=np.asarray(syms),
                        mg=np.asarray(MG, np.float32), md=np.asarray(MD, np.float32))
    print(f"样本 {len(Y)}，达标率 {Y.mean()*100:.1f}%，用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
