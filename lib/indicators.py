# -*- coding: utf-8 -*-
"""共用指标与形态引擎：两个市场用同一套算法，阈值由 Profile 注入。

约定：
- 价格全部用复权价（Yahoo adjclose 比例还原 O/H/L/C），量用原始成交量
- 所有阈值来自 Profile，函数内不出现硬编码的市场假设
"""
import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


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
    for n in (5, 10, 20, 30, 60, 120):
        d[f"MA{n}"] = C.rolling(n).mean()
    # 2+3 区间：C > MA60 > MA120（书里的「生命线上方、长均线多头」）
    d["in_23"] = (C > d["MA60"]) & (d["MA60"] > d["MA120"])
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
    # 红三兵：连续三阳且逐日收高；若处于震荡平台(40日振幅小)且收在平台顶部，则不算有效
    hi40, lo40 = C.rolling(40).max(), C.rolling(40).min()
    d["pos40"] = ((C - lo40) / (hi40 - lo40)).clip(0, 1).fillna(1.0)
    rng40 = ((hi40 - lo40) / lo40)
    # 平台 = 区间高度小 且 区间内净涨跌远小于区间高度（横盘，不是慢涨/慢跌）
    drift40 = (C / C.shift(40) - 1).abs()
    in_plat = ((rng40 <= p.plat_max_height) & (drift40 <= p.plat_max_drift * rng40)).fillna(False)
    near_top = (d["pos40"] >= p.k3_pos_min)
    # 红三兵：连续三阳且逐日收高；若处于震荡平台(40日振幅小)且收在平台顶部，则不算有效
    k3_base = yy & yy.shift(1).fillna(False) & yy.shift(2).fillna(False)
    # 红三兵专用：能量柱必须「一天压一天」（连续递增），不允许绿→红→绿
    _n_up = int(getattr(p, "k3_mcd_up_days", 0) or 0)
    if _n_up >= 2:
        _m = d["MCD"]
        _mcd_up = _m > _m.shift(1)
        for _k in range(2, _n_up):
            _mcd_up &= _m.shift(_k - 1) > _m.shift(_k)
        k3_base = k3_base & _mcd_up.fillna(False)
    d["K3"] = (k3_base & ~(in_plat & near_top)).fillna(False)
    # 一阳穿多线：开盘在所有均线下、收盘在所有均线上（K 线实体真的穿过 MA5/MA10/MA20）
    ma_min = np.minimum(np.minimum(d["MA5"], d["MA10"]), d["MA20"])
    ma_max = np.maximum(np.maximum(d["MA5"], d["MA10"]), d["MA20"])
    d["K4"] = ((O < ma_min) & (C > ma_max) & (d["body_pct"] > p.pierce_body_pct)).fillna(False)
    # 多方炮
    d["K5"] = (yang.shift(2).fillna(False) & (~yang).shift(1).fillna(False) & yang
               & (C > C.shift(2)) & (V.shift(1) < d["VMA5"].shift(1) * 0.9) & (V > V.shift(1)))
    # 早晨之星（标准三根组合 + 位置）
    #   ① T-2：中/大阴线（实体 ≥ k6_body1）
    #   ② T-1：开盘价落在 T-2 收盘 ±1% 内
    #   ③ T-1：开盘价比最低价高 ≥ k6_open_low
    #   ④ T-1：最低价 ≤ 最近 20 日最低 × (1+k6_low_band)
    #   ⑤ T-2 与 T 的最低价都 ≥ T-1最低 + 0.75×(T-1开盘 − T-1最低)
    #   ⑥ T  ：阳线，收盘 ≥ T-2收盘 + k6_pierce×(T-2开盘 − T-2收盘)
    #   （可选）T-1 缩量：量 < VMA5 × k6_vol_shrink
    o2, c2, l2 = d["O"].shift(2), C.shift(2), L.shift(2)
    o1, c1, l1 = d["O"].shift(1), C.shift(1), L.shift(1)
    c3 = C.shift(3)
    _k1 = (c2 < o2) & ((o2 - c2) / c3 >= p.k6_body1)
    _k2 = ((o1 / c2 - 1).abs() <= p.k6_open_gap)
    _k3 = ((o1 / l1 - 1) >= p.k6_open_low)
    _k4 = l1 <= L.rolling(20).min() * (1 + p.k6_low_band)
    _thr = l1 + 0.75 * (o1 - l1)
    _k5 = (l2 >= _thr) & (L >= _thr)
    _k6 = yang & (C >= c2 + p.k6_pierce * (o2 - c2))
    # ⑦ T-1 下影线 ≥ k6_shadow_mult × 实体（默认 2 倍，星线必须是长下影）
    _body1 = (o1 - c1).abs()
    _lower1 = np.minimum(o1, c1) - l1
    _k7 = _lower1 >= p.k6_shadow_mult * _body1
    # ⑧ MACD 能量柱：T-1 必须是绿柱，且 T 的绿柱缩小 / 翻红或归零
    #    等价于：MCD(t-1) < 0 且 MCD(t) > MCD(t-1)
    _k8 = (d["MCD"].shift(1) < 0) & (d["MCD"] > d["MCD"].shift(1))
    # ⑨ T 的实体不能与 T-2 的实体差太多：0.70 ≤ 实体(T) / 实体(T-2) ≤ 1.10
    _body2 = (o2 - c2).abs()                     # T-2 阴线实体（正数）
    _bodyT = (C - d["O"]).abs()                  # T 实体
    _ratio = (_bodyT / _body2.replace(0, np.nan))
    _k9 = (_ratio >= p.k6_body_ratio_min) & (_ratio <= p.k6_body_ratio_max)
    # ⑩ 不能跳开：T 的开盘、收盘 都要与 T-2 相近（默认 ±5%）
    if getattr(p, "k6_use_price_band", False):
        _k10 = (((C / c2 - 1).abs() <= p.k6_price_band)
                & ((d["O"] / o2 - 1).abs() <= p.k6_price_band))
    else:
        _k10 = pd.Series(True, index=d.index)   # 方案 B：不做跳空限制
    # ⑪ 星线下影线 vs 两边实体（模式可选）
    _bT = (C - d["O"]).abs()
    _b2 = (o2 - c2).abs()
    _mode11 = str(getattr(p, "k6_shadow_mode", "both")).lower()
    if _mode11 == "min":
        _k11 = _lower1 > np.minimum(_bT, _b2)
    elif _mode11 == "ratio":
        _k11 = _lower1 >= float(getattr(p, "k6_shadow_ratio", 0.7)) * np.maximum(_bT, _b2)
    else:
        _k11 = (_lower1 > _bT) & (_lower1 > _b2)
    # ⑫ 成交量确认（可选）：T 日量比 ≥ k6_min_vr
    _vr_min = float(getattr(p, "k6_min_vr", 0) or 0)
    _k12 = (d["vr"] >= _vr_min) if _vr_min > 0 else pd.Series(True, index=d.index)
    # ⑬ T 日涨幅下限（可选）
    _gain_min = float(getattr(p, "k6_min_gain", 0) or 0)
    _k13 = ((C / d["O"] - 1) >= _gain_min) if _gain_min > 0 else pd.Series(True, index=d.index)
    # ---- 以下为 2026-12-08 从美股仓库移植的最新口径（K6 双通道）----
    #   标准通道   = 原 ⑤⑦⑪ 三条硬比例（前后不破低 / 星线下影≥2×实体 / 下影≥0.7×两边实体）
    #   低点替代通道 = 只要中间星线最低价「严格低于」左右两根最低价，就承认这个早晨之星，
    #                 不再拿「下影线要够长、两边低点要抬高 75%」去卡它。
    #                 其余 ①②③④⑥⑧⑨⑩⑫⑬ 一律照旧全中，不额外放宽。
    _core6 = (_k1 & _k2 & _k3 & _k4 & _k6 & _k8
              & _k9.fillna(False) & _k10.fillna(False) & _k12 & _k13)
    _k5f, _k7f, _k11f = _k5.fillna(False), _k7.fillna(False), _k11.fillna(False)
    _std6 = _k5f & _k7f & _k11f
    # 落盘各条判定值，供「放开前后 / 多档对比」离线筛子集，不用重跑全市场
    d["K6_K5OK"] = _k5f
    d["K6_K7OK"] = _k7f
    d["K6_K10OK"] = _k11f
    d["K6_STD"] = _std6
    _eps = float(getattr(p, "k6_low_alt_eps", 0) or 0)
    if _eps > 0:
        _low_alt = ((l1 <= l2 * (1 - _eps)) & (l1 <= L * (1 - _eps))).fillna(False)
    else:
        _low_alt = ((l1 < l2) & (l1 < L)).fillna(False)
    _alt_mode = str(getattr(p, "k6_low_alt_mode", "full")).lower()
    # keep5：⑤「前后不破低」仍要满足，只豁免 ⑦⑪ 两条影线/实体比例
    # full ：⑤⑦⑪ 全部豁免，只留「星线最低价低于左右两根」
    _alt_ok = (_k5f & _low_alt) if _alt_mode == "keep5" else _low_alt
    if getattr(p, "k6_low_alt", False):
        _k6m = (_core6 & (_std6 | _alt_ok)).fillna(False)
        d["K6_ALT"] = (_core6 & _alt_ok & ~_std6).fillna(False)
    else:
        _k6m = (_core6 & _std6).fillna(False)
        d["K6_ALT"] = pd.Series(False, index=d.index)
    if p.k6_vol_shrink:
        _k6m = _k6m & (V.shift(1) < d["VMA5"].shift(1) * p.k6_vol_shrink)

    # ---------- K6D：4 根形态「阴 + 星 + 十字 + 阳」 ----------
    # 阴线 T-3、星线 T-2、十字线 T-1、阳线 T
    if getattr(p, "k6_allow_doji4", False):
        o3, c3_ = d["O"].shift(3), C.shift(3)
        c4 = C.shift(4)
        # ① T-3 阴线实体 ≥ 2%
        _d1 = (c3_ < o3) & ((o3 - c3_) / c4 >= p.k6_body1)
        # ② 星线开在 T-3 收盘 ±1%
        _d2 = (o2 / c3_ - 1).abs() <= p.k6_open_gap
        # ③ 星线开盘离低点 ≥ 2%
        _d3 = (o2 / l2 - 1) >= p.k6_open_low
        # ④ 星线处于 20 日低点附近
        _d4 = l2 <= L.rolling(20).min().shift(1) * (1 + p.k6_low_band)
        # ⑤ 十字线：实体 ≤ 1%，且开盘贴着星线收盘
        _d5 = ((c1 - o1).abs() / c1 <= p.k6_doji_body) & \
              ((o1 / c2 - 1).abs() <= p.k6_doji_gap)
        # ⑥ 十字线不破星线低点
        _d6 = l1 >= l2 * 0.995
        # ⑦ 星线长下影 ≥ 2 × 实体
        _d7 = (np.minimum(o2, c2) - l2) >= p.k6_shadow_mult * (o2 - c2).abs()
        # ⑧ 前后不破低：T-3 与 T 的最低价 ≥ 星线低点 + 0.75×(星线开盘−星线最低)
        _thr2 = l2 + 0.75 * (o2 - l2)
        _d8 = (l1 >= _thr2) & (L >= _thr2)
        # ⑨ T 阳线，收复 T-3 实体 2/3
        _d9 = yang & (C >= c3_ + p.k6_pierce * (o3 - c3_))
        # ⑩ MACD 绿柱转强
        _d10 = _k8
        # ⑪ 实体比例（T vs T-3）
        _b3 = (o3 - c3_).abs()
        _ratio2 = (C - d["O"]).abs() / _b3.replace(0, np.nan)
        _d11 = (_ratio2 >= p.k6_body_ratio_min) & (_ratio2 <= p.k6_body_ratio_max)
        d["K6D"] = (_d1 & _d2 & _d3 & _d4 & _d5 & _d6 & _d7 & _d8
                    & _d9 & _d10 & _d11.fillna(False)).fillna(False)
        _k6m = _k6m | d["K6D"]
    if p.k6_vol_shrink:
        _k6m = _k6m & (V.shift(1) < d["VMA5"].shift(1) * p.k6_vol_shrink)
    d["K6"] = _k6m.fillna(False)

    # ---------------- K7 平台突破-回踩确认 ----------------
    # ① 平台：前 break_win 日高低收盘区间 ≤ plat_max_height（横盘，不是上升趋势）
    # ② 突破：C 收在平台高点之上，且突破幅度 ≥ break_min_pct
    # ③ 只追踪突破后 1~retest_days 根 K 线
    # ④ 回踩：最低价触及突破位附近（L ≤ level×(1+band)）
    # ⑤ 确认：收盘仍站在突破位之上（C ≥ level），且为阳线
    if getattr(p, "use_retest", False):
        W = p.retest_days
        # 箱体：用 MA5 平滑后的价格定上下沿；波峰看 MA5，波谷看最低价
        base = C.rolling(5).mean()
        Wb = int(p.break_win)
        b = base.to_numpy(float)
        n = len(b)
        top = pd.Series(np.nan, index=d.index)
        bot = pd.Series(np.nan, index=d.index)      # 箱体下沿（波谷最低价口径）
        hgt = pd.Series(np.nan, index=d.index)
        tts = pd.Series(0.0, index=d.index)
        tbs_b = pd.Series(0.0, index=d.index)    # B 口径波谷数（MA5 局部低点，贴箱底 1%）
        tbs_l = pd.Series(0.0, index=d.index)    # 最低价踩到箱底的次数
        rbs_l = pd.Series(0.0, index=d.index)    # 最低价跌到中线以下的次数
        dft = pd.Series(9.0, index=d.index)
        if n > Wb:
            win = np.lib.stride_tricks.sliding_window_view(b, Wb)
            mx = np.nanmax(win, axis=1)
            mn = np.nanmin(win, axis=1)
            peak = np.zeros(n, bool)
            peak[1:-1] = (b[1:-1] > b[:-2]) & (b[1:-1] > b[2:])
            pw = np.lib.stride_tricks.sliding_window_view(peak, Wb)
            tr_m = np.zeros(n, bool)                      # MA5 波谷（B 口径）
            tr_m[1:-1] = (b[1:-1] < b[:-2]) & (b[1:-1] < b[2:])
            tw_m = np.lib.stride_tricks.sliding_window_view(tr_m, Wb)
            lo_arr = L.to_numpy(float)
            tr_l = np.zeros(n, bool)                      # 最低价波谷
            tr_l[1:-1] = (lo_arr[1:-1] < lo_arr[:-2]) & (lo_arr[1:-1] <= lo_arr[2:])
            tw_l = np.lib.stride_tricks.sliding_window_view(tr_l, Wb)
            lw = np.lib.stride_tricks.sliding_window_view(lo_arr, Wb)
            top.iloc[Wb:] = mx[:-1]
            bot.iloc[Wb:] = mn[:-1]
            hgt.iloc[Wb:] = ((mx - mn) / mn)[:-1]
            tts.iloc[Wb:] = (pw & (win >= mx[:, None] * 0.99)).sum(axis=1)[:-1]
            tbs_b.iloc[Wb:] = (tw_m & (win <= mn[:, None] * 1.01)).sum(axis=1)[:-1]
            tbs_l.iloc[Wb:] = (tw_l & (lw <= mn[:, None] * 1.01)).sum(axis=1)[:-1]
            # 小波谷门槛：最低价 ≤ 上沿 − k7_relax_pos × 箱体高度（即跌进箱体下部）
            thr = mx - p.k7_relax_pos * (mx - mn)
            rbs_l.iloc[Wb:] = (tw_l & (lw <= thr[:, None])).sum(axis=1)[:-1]
            cn = C.to_numpy(float)
            drift_w = np.abs(cn[Wb - 1:] / cn[:n - Wb + 1] - 1)
            dft.iloc[Wb:] = np.nan_to_num(drift_w, nan=9.0)[:-1]

        common = ((hgt <= p.break_box_height)
                  & (tts >= p.plat_touch_top)
                  & (dft <= p.break_box_drift)).fillna(False)
        # 严格（B 方案）：MA5 波谷 ≥ N 个且贴着箱底
        plat_s = (common & (tbs_b >= p.plat_touch_bot)).fillna(False)
        # 放宽：最低价跌到中线以下来回 ≥ N 次（这类要配合高分才放行）
        plat_r = (common & (tbs_l >= 1) & (rbs_l >= p.plat_touch_bot)).fillna(False)
        # 已经满足严格口径的，不再走放宽分支
        plat_r = (plat_r & ~plat_s).fillna(False)

        d["plat_ready"] = plat_s
        d["brk_top"] = top

        def chain(plat_mask):
            # 2026-12-08 从美股移植：突破幅度设上限（冲太猛的突破多是情绪单，回踩不成立）
            _maxbrk = float(getattr(p, "k7_max_brk", 9) or 9)
            brk = ((C > top * (1 + p.break_min_pct))
                   & (C <= top * (1 + _maxbrk)) & plat_mask).fillna(False)
            lvl = top.where(brk)
            level = lvl.ffill(limit=max(0, W - 1)).shift(1)
            lo_lvl = bot.where(brk).ffill(limit=max(0, W - 1)).shift(1)   # 箱体下沿（结构止损位）
            _ma60 = C.rolling(60).mean()
            _vr = V / d["VMA5"].replace(0, np.nan)
            raw = (level.notna() & (L <= level * (1 + p.retest_band))
                   & (C >= level) & yang & (d["pct"] >= p.k7_confirm_pct)
                   # 防假突破①：要站在 MA60 上方一定距离（贴地的突破多是假的）
                   & (C >= _ma60 * (1 + float(getattr(p, "k7_min_ma60", 0) or 0)))
                   # 防假突破②：确认日缩量（放量回踩多是出货）
                   & (_vr <= float(getattr(p, "k7_max_vr", 9) or 9))).fillna(False)
            return brk, level, raw, lo_lvl

        brk_s, level_s, raw_s, low_s = chain(plat_s)
        brk_r, level_r, raw_r, low_r = chain(plat_r)
        d["newhigh"] = brk_s | brk_r
        d["brk_level"] = level_s.where(level_s.notna(), level_r)
        d["box_low"] = low_s.where(low_s.notna(), low_r)
        d["had_break"] = d["brk_level"].notna()
        d["retest"] = (L <= d["brk_level"] * (1 + p.retest_band)).fillna(False)
        aged = (np.arange(len(d)) >= p.retest_min_bars)
        d["_k7s"] = (raw_s & aged).fillna(False)
        d["_k7r"] = (raw_r & aged).fillna(False)
        d["K7"] = d["_k7s"]          # 最终口径在打分之后再合并
    else:
        d["newhigh"] = False
        d["plat_ready"] = False
        d["had_break"] = False
        d["retest"] = False
        d["brk_level"] = np.nan
        d["brk_top"] = np.nan
        d["K7"] = False

    d["trigger"] = d["K1"] | d["K2"] | d["K3"] | d["K4"]   # K5/K6 不参与 V3 触发（K6 独立成策略）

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
    # K7 突破回踩不给形态分：实测质量低于原有四形态，只进信号表、不参与每日前 5 排名
    vr = d["vr"]
    d["s_vol"] = np.where((vr >= p.vol_ratio_lo) & (vr <= 3), 10,
                          np.where((vr > 3) & (vr <= p.vol_ratio_hi), 5, 0))
    d["score"] = (d["s_trend"] + d["s_mom"] + d["s_shape"] + d["s_vol"]).astype(int)
    # 大阳线的分数要跟着动态阈值走：K1 触发即给形态分
    d.loc[d["K1"], "s_shape"] = d.loc[d["K1"], "s_shape"].clip(lower=10)
    d["score"] = (d["s_trend"] + d["s_mom"] + d["s_shape"] + d["s_vol"]).astype(int)

    # K7 最终口径：严格波谷全收；「波谷不足、只在中线以下来回」的一律要求总分达标
    if getattr(p, "use_retest", False) and "_k7s" in d:
        gate = getattr(p, "k7_relaxed_score", 0)     # 0 = 不启用分数门槛
        if gate and gate > 0:
            merged = (d["_k7s"] | (d["_k7r"] & (d["score"] >= gate))).fillna(False)
        else:
            merged = (d["_k7s"] | d["_k7r"]).fillna(False)
        cool = merged.rolling(p.k7_cool).max().shift(1).fillna(False).astype(bool)
        d["K7"] = (merged & ~cool).fillna(False)
    return d


TRIGGER_KEYS = (("K1", "大阳线"), ("K2", "看涨吞没"), ("K3", "红三兵"),
                ("K4", "一阳穿多线"), ("K7", "突破回踩"))
# 全量顺序（含不参与触发的 K5/K6），保持历史字符串顺序
ALL_PATTERN_KEYS = (("K1", "大阳线"), ("K5", "多方炮"), ("K2", "看涨吞没"),
                    ("K3", "红三兵"), ("K4", "一阳穿多线"), ("K6", "早晨之星"),
                    ("K7", "突破回踩"))


def pattern_names(r):
    """只返回真正触发信号的形态（K1~K4），K5/K6 不参与触发，不展示。"""
    names = [lab for key, lab in TRIGGER_KEYS if r[key]]
    return "/".join(names) if names else "-"


def pattern_full(r):
    """全部命中的形态（含 K5 多方炮、K6 早晨之星），仅用于回溯排查。"""
    names = [lab for key, lab in ALL_PATTERN_KEYS if r[key]]
    return "/".join(names) if names else "-"


# ---------------- 归因用的条件全集 ----------------
# 前 21 个是指标引擎自带的布尔列，后 12 个是这里派生出来的常见“坏形态”/属性
BASE_FLAGS = ["T1", "T2", "T3", "T4", "M1", "M2", "M3", "V1",
              "K1", "K2", "K3", "K4", "K5", "K6",
              "E1", "E2", "E3", "E4", "E5", "overheat", "recent_shock"]
DERIVED_FLAGS = ["below20", "below60", "bear_align", "big_down", "vol_spike", "vol_low",
                 "gap_big", "atr_high", "macd_neg", "dist_over15", "price_low10", "adv_low20m"]
ATTR_FLAGS = BASE_FLAGS + DERIVED_FLAGS

FLAG_LABELS = {
    "T1": "站上MA20且MA20>MA60", "T2": "MA20/MA60向上", "T3": "均线多头排列",
    "T4": "距MA60未过热", "M1": "MACD零轴上金叉", "M2": "MACD红柱放大", "M3": "DIF上翘",
    "V1": "量比在区间内",
    "K1": "大阳线", "K2": "看涨吞没", "K3": "红三兵", "K4": "一阳穿多线",
    "K5": "多方炮", "K6": "早晨之星",
    "E1": "高位大阴线", "E2": "三只乌鸦", "E3": "看跌吞没", "E4": "乌云盖顶", "E5": "长上影",
    "overheat": "60日涨超80%", "recent_shock": "近3日异动",
    "below20": "收盘<MA20", "below60": "收盘<MA60", "bear_align": "MA20<MA60（空头排列）",
    "big_down": "单日跌≥3%", "vol_spike": "量比≥3（放量）", "vol_low": "量比<0.8（缩量）",
    "gap_big": "跳空≥5%", "atr_high": "ATR20>6%（高波动）", "macd_neg": "DIF<0",
    "dist_over15": "距MA60>15%", "price_low10": "股价<10美元", "adv_low20m": "日均额<2000万",
}


def attr_flags(d):
    """返回 {条件名: bool ndarray}，供条件归因与排除式回测使用。"""
    f = {c: np.asarray(d[c].fillna(False), dtype=bool) for c in BASE_FLAGS}
    C, MA20, MA60 = d["C"], d["MA20"], d["MA60"]
    f["below20"] = np.asarray((C < MA20).fillna(False), dtype=bool)
    f["below60"] = np.asarray((C < MA60).fillna(False), dtype=bool)
    f["bear_align"] = np.asarray((MA20 < MA60).fillna(False), dtype=bool)
    f["big_down"] = np.asarray((d["pct"] <= -0.03).fillna(False), dtype=bool)
    f["vol_spike"] = np.asarray((d["vr"] >= 3).fillna(False), dtype=bool)
    f["vol_low"] = np.asarray((d["vr"] < 0.8).fillna(False), dtype=bool)
    f["gap_big"] = np.asarray((d["gap"] >= 0.05).fillna(False), dtype=bool)
    f["atr_high"] = np.asarray((d["atr20"] > 0.06).fillna(False), dtype=bool)
    f["macd_neg"] = np.asarray((d["DIF"] < 0).fillna(False), dtype=bool)
    f["dist_over15"] = np.asarray(((C / MA60 - 1) > 0.15).fillna(False), dtype=bool)
    f["price_low10"] = np.asarray((d["raw"] < 10).fillna(False), dtype=bool)
    f["adv_low20m"] = np.asarray((d["adv20"] < 2e7).fillna(False), dtype=bool)
    return f
