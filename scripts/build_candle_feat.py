# -*- coding: utf-8 -*-
"""给 daily_ml.npz 的每个样本补「信号日 K 线形态」：实体占比、跳空幅度。

不重算指标（不调 indicators.build），只按 (cidx, day) 回到原始日线取 O/H/L/C，
所以比重建数据集快很多，也不会改动 X / 模型。

输出 output/daily_ml_candle.npz：
  body_r  实体占振幅 |C-O|/(H-L)
  body_p  实体幅度 |C-O|/C
  gap     (O - 前收) / 前收  （正=高开、负=低开）
  up_sh   O > 前日 H 的幅度（向上跳空，负值表示没跳空）
  dn_sh   前日 L > O 的幅度（向下跳空，负值表示没跳空）
  r3/r5/r10  信号日之前 3/5/10 个交易日的涨幅（含当日，C[i]/C[i-n]-1）
  dm60    收盘距 MA60 的偏离（与 X[:,7] 同口径，冗余存一份方便单独用）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402


def main():
    d = mdirs("A股", create=True)
    z = np.load(os.path.join(d.output, "daily_ml.npz"))
    cidx = z["cidx"].astype(np.int64)
    day = z["day"].astype(np.int64)
    codes = z["codes"].astype(str)
    cal = sorted(pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"),
                             dtype={"date": str}).query("horizon == 1")["date"].unique())
    n = len(cidx)
    body_r = np.full(n, np.nan, np.float32)
    body_p = np.full(n, np.nan, np.float32)
    gap = np.full(n, np.nan, np.float32)
    up_sh = np.full(n, np.nan, np.float32)
    dn_sh = np.full(n, np.nan, np.float32)
    r3 = np.full(n, np.nan, np.float32)
    r5 = np.full(n, np.nan, np.float32)
    r10 = np.full(n, np.nan, np.float32)
    dm60 = np.full(n, np.nan, np.float32)

    order = np.argsort(cidx, kind="stable")
    bounds = np.searchsorted(cidx[order], np.arange(len(codes) + 1))
    t0 = time.time()
    miss = 0
    for k, sym in enumerate(codes):
        sel = order[bounds[k]:bounds[k + 1]]
        if len(sel) == 0:
            continue
        b = engine.load_bars(d.bars, sym)
        if b is None:
            miss += len(sel)
            continue
        ratio = (b["adjclose"] / b["close"]).to_numpy(float)
        O = b["open"].to_numpy(float) * ratio
        H = b["high"].to_numpy(float) * ratio
        L = b["low"].to_numpy(float) * ratio
        C = b["adjclose"].to_numpy(float)
        ma60 = pd.Series(C).rolling(60).mean().to_numpy()
        idx = {dt: i for i, dt in enumerate(b["date"].astype(str))}
        for s in sel:
            dd_ = day[s]
            if dd_ < 0 or dd_ >= len(cal):
                continue
            i = idx.get(cal[dd_])
            if i is None or i < 1:
                continue
            o, h, l, c = O[i], H[i], L[i], C[i]
            rng = h - l
            body_r[s] = abs(c - o) / rng if rng > 1e-9 else 0.0
            body_p[s] = abs(c - o) / c if c > 0 else 0.0
            pc = C[i - 1]
            if pc > 0:
                gap[s] = o / pc - 1
            if H[i - 1] > 0:
                up_sh[s] = o / H[i - 1] - 1
            if L[i - 1] > 0:
                dn_sh[s] = L[i - 1] / o - 1 if o > 0 else np.nan
            for nn_, arr in ((3, r3), (5, r5), (10, r10)):
                if i - nn_ >= 0 and C[i - nn_] > 0:
                    arr[s] = c / C[i - nn_] - 1
            if i >= 59 and ma60[i] > 0:
                dm60[s] = c / ma60[i] - 1
        if (k + 1) % 1000 == 0:
            print(f"  {k+1}/{len(codes)}  {time.time()-t0:.0f}s", flush=True)

    ok = np.isfinite(body_r)
    print(f"样本 {n}，取到形态 {int(ok.sum())}，缺失 {int((~ok).sum())}（load 失败 {miss}）")
    np.savez_compressed(os.path.join(d.output, "daily_ml_candle.npz"),
                        body_r=body_r, body_p=body_p, gap=gap, up_sh=up_sh, dn_sh=dn_sh,
                        r3=r3, r5=r5, r10=r10, dm60=dm60)
    print("已写 output/daily_ml_candle.npz")


if __name__ == "__main__":
    main()
