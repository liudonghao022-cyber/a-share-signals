# -*- coding: utf-8 -*-
"""共用指标与形态引擎：两个市场用同一套算法，阈值由 Profile 注入。

约定：
- 价格全部用复权价（Yahoo adjclose 比例还原 O/H/L/C），量用原始成交量
- 所有阈值来自 Profile，函数内不出现硬编码的市场假设
- V3 新增：ATR20 上限、K3 平台上沿剔除、K4 严格穿三线、K7 箱体突破-回踩
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def _box_signal(d, p):
    """K7 长方形平台突破-回踩（向量化）。

    ① 长方形：突破前 40 根（≥30）MA5 箱体，高度 ≤12%，上沿触碰 ≥3、下沿触碰 ≥2，
               净涨跌 ≤ 高度×0.5
    ② 突破：C(b) > 上沿 × 1.02
    ③ 追踪：突破后 1~5 根内
    ④ 回踩：L(t) ≤ 上沿 × 1.015 且 C(t) ≥ 上沿 且 阳线
    ⑤ 冷却：信号后 5 个交易日不重复
    ⓪ 前提：bar_no ≥ 252
    """
    n = len(d)
    out = np.zeros(n, dtype=bool)
    w = int(p.box_lookback)
    if n < w + 2:
        return pd.Series(out, index=d.index)

    ma5 = d["MA5"].to_numpy(dtype=float)
    C = d["C"].to_numpy(dtype=float)
    O = d["O"].to_numpy(dtype=float)
    L = d["L"].to_numpy(dtype=float)

    # sw[j] 覆盖 ma5[j .. j+w-1]；箱体在突破日 b 之前 → 覆盖 [b-w, b-1] → j = b-w
    sw = sliding_window_view(ma5, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = sw.max(axis=1)
        mn = sw.min(axis=1)
        height = (mx - mn) / mn
        tol = float(p.box_touch_tol)
        touch_up = (sw >= (mx * (1 - tol))[:, None]).sum(axis=1)
        touch_lo = (sw <= (mn * (1 + tol))[:, None]).sum(axis=1)
        net = np.abs(sw[:, -1] / sw[:, 0] - 1)
        box_ok = (np.isfinite(height) & (height <= p.box_height_max)
                  & (touch_up >= p.box_touch_upper) & (touch_lo >= p.box_touch_lower)
                  & (net <= height * p.box_net_ratio))

    # 每个突破日 b 的箱体参数（b 从 w 开始才够 40 根）
    up_at = np.full(n, np.nan)
    ok_at = np.zeros(n, dtype=bool)
    valid = np.isfinite(mx) & box_ok
    for b in range(w, n):
        j = b - w
        if j < len(mx) and valid[j]:
            up_at[b] = mx[j]
            ok_at[b] = True

    min_bars = int(p.box_min_bars)
    for k in range(1, int(p.box_track_max) + 1):
        b = np.arange(n) - k
        b_ok = (b >= w) & (b < n)
        bb = np.where(b_ok, b, 0)
        cand = (b_ok & ok_at[bb] & (C[bb] > up_at[bb] * p.box_breakout_mult)
                & (L <= up_at[bb] * p.box_pullback_mult)
                & (C >= up_at[bb]) & (C > O)
                & (np.arange(n) >= min_bars))
        out |= cand

    # ⑤ 冷却：信号后 box_cooldown 个交易日内不再出信号
    if p.box_cooldown:
        last = -10 ** 9
        for i in np.flatnonzero(out):
            if i - last <= p.box_cooldown:
                out[i] = False
            else:
                last = i
    return pd.Series(out, index=d.index)


def build(df, p):
    """给单只股票的日线表加上指标、形态、准入标记列。"""
    raw_close = df["close"].astype(float)
    adj = df["adjclose"].astype(float)
    f = (adj / raw_close).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    d = df.copy()
    d["C"] = adj
    d["O"] = d["open"].astype(float) * f
    d["H"] = d["high"].astype(float) * f
    d["L"] = df["low"].astype(float) * f
    d["V"] = df["volume"].astype(float).fillna(0)
    d["raw"] = raw_close

    C, O, H, L, V = d["C"], d["O"], d["H"], d["L"], d["V"]
    for n in (5, 10, 20, 60):
        d[f"MA{n}"] = C.rolling(n).mean()
    d["VMA5"] = V.rolling(5).mean()

    dif = ema(C, 12) - ema(C, 26)
    dea = ema(dif, 9)
    d["DIF"], d["DEA"] = dif, dea
    d["MCD"] = 2 * (dif - dea)

    prevC = C.shift(1)
    d["pct"] = C / prevC - 1
    d["range"] = H - L
    d["body"] = C - O
    d["body_pct"] = d["body"] / O.replace(0, np.nan)
    d["vr"] = V / d["VMA5"].replace(0, np.nan)

    # ATR20（振幅口径）与 20 日日均成交额
    d["atr20"] = ((H - L) / prevC.replace(0, np.nan)).rolling(20).mean()
    d["adv20"] = (raw_close * V).rolling(20).mean()   # 用未复权价×量，才是真实成交额
    # 跳空幅度
    d["gap"] = (O / prevC - 1).abs()

    # ---------------- 趋势 ----------------
    d["T1"] = (C > d["MA20"]) & (d["MA20"] > d["MA60"])
    d["T2"] = (d["MA20"] > d["MA20"].shift(5)) & (d["MA60"] >= d["MA60"].shift(5))
    d["T3"] = (d["MA5"] > d["MA10"]) & (d["MA10"] > d["MA20"]) & (d["MA20"] > d["MA60"])
    d["T4"] = (C / d["MA60"]) < (1 + p.dist_ma60_max)

    # ---------------- 动能 ----------------
    d["M1"] = (dif > dea) & (dif > -0.05)
    d["M2"] = (d["MCD"] > 0) & (d["MCD"] > d["MCD"].shift(1))
    d["M3"] = dif > dif.shift(1)

    # ---------------- 量能 ----------------
    d["V1"] = (V > d["VMA5"] * p.vol_ratio_lo) & (V < d["VMA5"] * p.vol_ratio_hi)

    # ---------------- 形态 ----------------
    yang = C > O
    yy = yang & (C > prevC)
    # 大阳线：涨幅 ≥ max(基础阈值, mult×ATR20)，且实体占振幅 > 设定值
    th = np.maximum(p.big_yang_pct, p.big_yang_atr_mult * d["atr20"].fillna(0))
    d["K1"] = (d["pct"] >= th) & yang & (d["body"] / d["range"].replace(0, np.nan) > p.big_yang_body)
    # 看涨吞没
    d["K2"] = yang & (prevC < d["O"].shift(1)) & (C > d["O"].shift(1)) & (O < prevC)
    # 红三兵
    d["K3"] = yy & yy.shift(1).fillna(False) & yy.shift(2).fillna(False)
    if p.k3_platform_guard:
        hh, ll = H.rolling(40).max(), L.rolling(40).min()
        height = (hh - ll) / ll.replace(0, np.nan)
        net = (C / C.shift(39) - 1).abs()
        pos = (C - ll) / (hh - ll).replace(0, np.nan)
        plat_top = (height <= 0.10) & (net <= height * 0.5) & (pos >= 0.90)
        d["K3"] = d["K3"] & (~plat_top.fillna(False))
    # 一阳穿多线
    if p.k4_strict:
        ma_min = pd.concat([d["MA5"], d["MA10"], d["MA20"]], axis=1).min(axis=1)
        ma_max = pd.concat([d["MA5"], d["MA10"], d["MA20"]], axis=1).max(axis=1)
        d["K4"] = (O < ma_min) & (C > ma_max) & (d["body_pct"] > p.pierce_body_pct)
    else:
        d["K4"] = (O < d["MA5"]) & (C > d["MA5"]) & (C > d["MA10"]) & (C > d["MA20"]) & (d["body_pct"] > p.pierce_body_pct)
    # 多方炮
    d["K5"] = (yang.shift(2).fillna(False) & (~yang).shift(1).fillna(False) & yang
               & (C > C.shift(2)) & (V.shift(1) < d["VMA5"].shift(1) * 0.9) & (V > V.shift(1)))
    # 早晨之星
    d["K6"] = (yang & (~yang.shift(1).fillna(False)) & (C.shift(1) < C.shift(2))
               & (C > (d["O"].shift(2) + C.shift(2)) / 2))

    # 箱体突破-回踩（K7），独立触发路径
    if p.box_enabled:
        d["K7"] = _box_signal(d, p)
    else:
        d["K7"] = False

    d["trigger"] = d["K1"] | d["K2"] | d["K3"] | d["K4"]

    # ---------------- 排除项（看跌形态） ----------------
    yin = C < O
    down = C < prevC
    big_yin = yin & (d["pct"] < -0.03)
    d["E1"] = big_yin & (C < d["MA5"]) & (C < d["MA10"]) & (C < d["MA20"]) & (
        (prevC > d["MA5"].shift(1)) | (prevC > d["MA10"].shift(1)))
    d["E2"] = (yin & down & yin.shift(1).fillna(False) & down.shift(1).fillna(False)
               & yin.shift(2).fillna(False) & down.shift(2).fillna(False))
    d["E3"] = yin & (prevC > d["O"].shift(1)) & (C < d["O"].shift(1)) & (O > prevC)
    d["E4"] = yin & (prevC > d["O"].shift(1)) & (O > prevC) & (C < (d["O"].shift(1) + prevC) / 2)
    up_shadow = H - np.maximum(O, C)
    d["E5"] = (up_shadow >= 2 * d["body"].abs()) & (up_shadow / prevC > 0.03) & (
        d["body"].abs() / d["range"].replace(0, np.nan) < 0.3)
    d["excluded"] = d[["E1", "E2", "E3", "E4", "E5"]].any(axis=1)

    # ---------------- 基础池标记 ----------------
    d["bar_no"] = np.arange(len(d))
    tight = (H - L) / prevC.replace(0, np.nan) < 0.005
    d["yizi"] = tight & (d["pct"] > 0.09)          # 一字涨停，买不到
    d["gain60"] = C / C.shift(60) - 1
    d["overheat"] = d["gain60"] > p.gain60_max
    d["halt"] = V <= 0
    # 事件冷却：过去 cooldown 个交易日内出现过大波动/跳空
    if p.cooldown_days and (p.shock_pct or p.shock_gap):
        shock = pd.Series(False, index=d.index)
        if p.shock_pct:
            shock |= d["pct"].abs() >= p.shock_pct
        if p.shock_gap:
            shock |= d["gap"] >= p.shock_gap
        d["shock"] = shock
        d["recent_shock"] = shock.rolling(p.cooldown_days).max().shift(1).fillna(False).astype(bool)
    else:
        d["shock"] = False
        d["recent_shock"] = False

    # ---------------- 打分（100 分制，两市场同框架） ----------------
    d["s_trend"] = (np.where(d["T3"], 15, 0) + np.where(d["MA60"] > d["MA60"].shift(5), 10, 0)
                    + np.where((C / d["MA60"] - 1) < 0.10, 10, 0))
    top_div = (C >= C.rolling(60).max()) & (dif < dif.rolling(60).max() * 0.98)
    d["top_div"] = top_div
    d["s_mom"] = (np.where((dif > dea) & (dif > 0), 15, 0) + np.where(d["M2"], 10, 0)
                  + np.where(~top_div, 5, 0))
    d["s_shape"] = np.where(d["K5"] | d["K2"] | d["K3"], 15, 0) + np.where(d["K4"], 10, 0)
    vr = d["vr"]
    d["s_vol"] = np.where((vr >= p.vol_ratio_lo) & (vr <= 3), 10,
                          np.where((vr > 3) & (vr <= p.vol_ratio_hi), 5, 0))
    d["score"] = (d["s_trend"] + d["s_mom"] + d["s_shape"] + d["s_vol"]).astype(int)
    # 大阳线的分数要跟着动态阈值走：K1 触发即给形态分
    d.loc[d["K1"], "s_shape"] = d.loc[d["K1"], "s_shape"].clip(lower=10)
    d["score"] = (d["s_trend"] + d["s_mom"] + d["s_shape"] + d["s_vol"]).astype(int)
    return d


def pattern_names(r):
    names = []
    for key, label in (("K1", "大阳线"), ("K5", "多方炮"), ("K2", "看涨吞没"),
                       ("K3", "红三兵"), ("K4", "一阳穿多线"), ("K7", "突破回踩"),
                       ("K6", "早晨之星")):
        if key in r.index and bool(r[key]):
            names.append(label)
    return "/".join(names) if names else "-"
