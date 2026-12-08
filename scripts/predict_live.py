# -*- coding: utf-8 -*-
"""用最新模型对「最近的交易日」直接出信号（不需要 30 天后标签）。

- 训练：用 daily_ml.npz 里所有有标签的样本（2005 ~ 最近可标注日）
- 预测：对最近 N 个交易日逐日打分，硬过滤同训练集，强市前 8 / 弱市前 3
输出: output/每日精选_最新.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import candle_filter, engine, hot_filter, profiles  # noqa: E402
from lib.indicators import build  # noqa: E402
from lib.paths import mdirs  # noqa: E402
# 放量确认口径与回测共用同一常量，避免两处漂移（2026-12-06）
from run_daily_model import VOL_VR_MIN, TOP_N, WEAK_N  # noqa: E402

RECENT = 40   # 最近多少个交易日
# 强弱市配额与回测共用 run_daily_model 的 TOP_N / WEAK_N（2026-12-06 统一为 强8/弱3）。
# 之前这里自己写 WEAK_N=3、回测却一律 8 只，两套口径对不上，已修正。


def fit(X, y, lr=0.15, l2=1e-4, iters=400):
    w = np.zeros(X.shape[1], dtype=np.float32); b = 0.0
    pos = y.mean(); sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def main():
    d = mdirs("A股", create=True)
    cal = sorted(pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"),
                             dtype={"date": str}).query("horizon == 1")["date"].unique())
    z = np.load(os.path.join(d.output, "daily_ml.npz"))
    X, y = z["X"], z["y"].astype(np.float32)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    w, b = fit(np.clip((X - mu) / sd, -6, 6), y)
    print(f"模型训练完成：{len(y)} 条有标签样本", flush=True)

    p = profiles.get("A股-V3")
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    okdf = pd.read_csv(os.path.join(d.output, "市场状态.csv"), dtype={"date": str})
    okmap = dict(zip(okdf["date"], okdf["ok"].astype(bool)))
    syms = sorted({s for s in univ["symbol"].astype(str) if os.path.exists(
        os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))})
    names = dict(zip(univ["symbol"], univ["name"].fillna("")))
    rows = []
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
        C, O, H, L = dd["C"], dd["O"], dd["H"], dd["L"]
        ma10, ma20, ma60 = dd["MA10"], dd["MA20"], dd["MA60"]
        dif, dea, mcd = dd["DIF"], dd["DEA"], dd["MCD"]
        diff = C.diff()
        up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        llv = L.rolling(9).min(); hhv = H.rolling(9).max()
        rsv = (C - llv) / (hhv - llv).replace(0, np.nan) * 100
        kk = rsv.ewm(alpha=1 / 3, adjust=False).mean()
        kd = kk.ewm(alpha=1 / 3, adjust=False).mean()
        jj = 3 * kk - 2 * kd
        hi60 = H.rolling(60).max()
        r20 = C / C.shift(20) - 1
        r60 = C / C.shift(60) - 1
        lo20 = L.rolling(20).min(); hi20 = H.rolling(20).max()
        pos20 = (C - lo20) / (hi20 - lo20).replace(0, np.nan)
        low20 = C <= C.rolling(20).min() * 1.001
        div = low20 & (dif > dif.shift(20)) & (dif < 0)
        dates = dd["date"].astype(str).to_numpy()
        n = len(dd)
        for i in range(max(120, n - RECENT), n):
            if not (dd["raw"].iloc[i] >= 5 and dd["adv20"].iloc[i] >= 2e7
                    and dd["atr20"].iloc[i] <= 0.05 and dd["bar_no"].iloc[i] >= 120
                    and not bool(dd["excluded"].iloc[i]) and C.iloc[i] > ma60.iloc[i]
                    and dd["gain60"].iloc[i] <= 0.40
                    and mcd.iloc[i] > 0 and mcd.iloc[i] >= mcd.iloc[i - 1]):
                continue
            # 放量确认（与 run_daily_model 同源）：MACD柱变好但量比不足 → 排除
            if float(dd["vr"].iloc[i]) < VOL_VR_MIN:
                continue
            # 信号日 K 线形态：跳空 / 小实体 / 十字星 → 不算信号
            _rng = float(H.iloc[i] - L.iloc[i])
            _body = abs(float(C.iloc[i] - O.iloc[i])) / _rng if _rng > 1e-9 else 0.0
            _ph, _pl = float(H.iloc[i - 1]), float(L.iloc[i - 1])
            _up = float(O.iloc[i]) / _ph - 1 if _ph > 0 else 0.0
            _dn = _pl / float(O.iloc[i]) - 1 if float(O.iloc[i]) > 0 else 0.0
            if candle_filter.bad(_body, _up, _dn)[0]:
                continue
            # 位置过热：近 5 日涨幅过大 / 离 MA60 太远 → 不追
            _r5 = float(C.iloc[i]) / float(C.iloc[i - 5]) - 1 if float(C.iloc[i - 5]) > 0 else 0.0
            _dm = float(C.iloc[i]) / float(ma60.iloc[i]) - 1 if float(ma60.iloc[i]) > 0 else 0.0
            if hot_filter.bad(_r5, _dm)[0]:
                continue
            x = np.array([rsi.iloc[i], kk.iloc[i], kd.iloc[i], jj.iloc[i],
                          dif.iloc[i] / C.iloc[i] * 100, mcd.iloc[i] / C.iloc[i] * 100,
                          C.iloc[i] / ma20.iloc[i] - 1, C.iloc[i] / ma60.iloc[i] - 1,
                          ma20.iloc[i] / ma60.iloc[i] - 1, dd["atr20"].iloc[i], dd["vr"].iloc[i],
                          np.log10(max(dd["adv20"].iloc[i], 1)), r20.iloc[i], r60.iloc[i],
                          pos20.iloc[i], C.iloc[i] / hi60.iloc[i] - 1,
                          np.log10(max(C.iloc[i], 0.01)), float(okmap.get(dates[i], False)),
                          float(div.iloc[i]), C.iloc[i] / ma10.iloc[i] - 1,
                          float((mcd.iloc[i] > 0) and (mcd.iloc[i] >= mcd.iloc[i - 1]))], dtype=np.float32)
            x = np.clip((x - mu) / sd, -6, 6)
            pr = float(1 / (1 + np.exp(-(x @ w + b))))
            rows.append({"code": sym, "name": names.get(sym, sym), "date": dates[i],
                         "p": round(pr, 4), "weak": not okmap.get(dates[i], False)})
        if k % 1500 == 0:
            print(f"  {k}/{len(syms)} 候选 {len(rows)}", flush=True)

    cand = pd.DataFrame(rows)
    cand.to_csv(os.path.join(d.output, "每日精选_候选_最新.csv"), index=False, encoding="utf-8-sig")
    picks = []
    last = {}
    di_map = {d: i for i, d in enumerate(cal)}
    for dt in sorted(cand["date"].unique()):
        g = cand[cand["date"] == dt].sort_values("p", ascending=False)
        di = di_map.get(dt, 0)
        g = g[[di - last.get(c, -10 ** 9) > 5 for c in g["code"]]]   # 同票间隔 >5 个交易日
        n = WEAK_N if bool(g["weak"].iloc[0]) else TOP_N
        if n <= 0:
            continue
        take = g.head(n)
        for c in take["code"]:
            last[c] = di
        picks.append(take)
    picks = pd.concat(picks).sort_values(["date", "p"], ascending=[False, False])
    picks.to_csv(os.path.join(d.output, "每日精选_最新.csv"), index=False, encoding="utf-8-sig")
    last = picks["date"].max()
    print(f"\n最新交易日 {last} 的信号：")
    print(picks[picks["date"] == last][["code", "name", "p"]].to_string(index=False))
    print(f"\n最近 {picks['date'].nunique()} 个交易日，共 {len(picks)} 条")


if __name__ == "__main__":
    main()
