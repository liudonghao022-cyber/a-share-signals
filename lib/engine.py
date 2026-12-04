# -*- coding: utf-8 -*-
"""共用回测引擎：准入过滤 + 信号判定 + 入场口径 + 前瞻收益。

两个市场只差 Profile，不差代码路径。
"""
import gzip
import io
import os

import numpy as np
import pandas as pd

from .indicators import ATTR_FLAGS, attr_flags, build, pattern_full, pattern_names

HORIZONS = [1, 3, 5, 7, 15, 30]
STATS = {}


A_SHARE_SUFFIX = (".SS", ".SZ", ".BJ")


def resolve_bar_file(bars_dir, code):
    """A股 的 K 线文件名带交易所后缀（600519.SS），信号里的 code 是 6 位 ticker —— 这里做兼容。"""
    code = str(code)
    if code.upper().endswith(A_SHARE_SUFFIX):
        cands = [code, code.rsplit(".", 1)[0]]
    else:
        cands = [code] + [code + s for s in A_SHARE_SUFFIX]
    for c in cands:
        p = os.path.join(bars_dir, c.replace("/", "_") + ".csv.gz")
        if os.path.exists(p):
            return p
    return None


def load_bars(bars_dir, sym):
    path = resolve_bar_file(bars_dir, sym)
    if path is None:
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            df = pd.read_csv(io.StringIO(f.read()))
    except Exception:  # noqa: BLE001
        return None
    if df.empty or "date" not in df:
        return None
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    if "adjclose" not in df or df["adjclose"].isna().all():
        df["adjclose"] = df["close"]
    df["adjclose"] = df["adjclose"].fillna(df["close"])
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if len(df) < 80:
        return None
    if (df["adjclose"] <= 0).any() or (df["close"] <= 0).any():
        return None
    ratio = df["adjclose"] / df["close"]
    if ratio.min() < 0.005 or ratio.max() > 50:
        STATS["ratio_fallback"] = STATS.get("ratio_fallback", 0) + 1
        df["adjclose"] = df["close"]
    return df


def signal_rows(bars_dir, sym, meta, p, start, end, with_flags=False):
    """返回该股票在 [start,end] 内的所有信号（含入场价与前瞻收益）。"""
    name = str(meta.get("name", ""))
    if p.exclude_st and ("ST" in name.upper() or "退" in name):
        return None
    df = load_bars(bars_dir, sym)
    if df is None:
        return None
    try:
        d = build(df, p)
    except Exception:  # noqa: BLE001
        STATS["build_error"] = STATS.get("build_error", 0) + 1
        return None
    return rows_from_d(d, meta, p, start, end, sym=sym, with_flags=with_flags)


def rows_from_d(d, meta, p, start, end, sym=None, with_flags=False):
    """已 build 好的指标表 -> 信号行。抽出来是为了回测与归因复用同一次 build。"""
    sym = sym if sym is not None else str(meta.get("ticker", ""))
    name = str(meta.get("name", ""))

    # ---------- 基础池 ----------
    pool = ((d["bar_no"] >= p.min_bars) & (~d["yizi"]) & (~d["halt"])
            & (~d["overheat"]) & (~d["excluded"]))
    # ---------- 指标 + 形态 ----------
    ind = d["T1"] & d["T2"] & d["T3"] & d["T4"] & d["M1"] & d["M2"] & d["M3"] & d["V1"]
    path_a = ind & d["trigger"]
    # K7 路径：突破-回踩再启动，回踩期间多头排列/MACD 必然被破坏，所以只要求中期向上（T1&T4）
    if getattr(p, "use_retest", False):
        path_b = d["T1"] & d["T4"] & d["K7"]
        if getattr(p, "use_k3_path", False):
            path_c = d["T1"] & d["T4"] & d["K3"]
            _vr = float(getattr(p, "k3_min_vr", 0) or 0)
            if _vr > 0:
                path_c = path_c & (d["vr"] >= _vr)      # 三武士要配合成交量，不要缩量
        else:
            path_c = pd.Series(False, index=d.index)
    else:
        path_b = pd.Series(False, index=d.index)
        path_c = pd.Series(False, index=d.index)
    # ---------- 能量柱必须一天比一天强 ----------
    # MCD(t) > MCD(t-1) 同时覆盖四种情形：
    #   红柱放大 / 绿柱缩短 / 绿柱翻红 / 绿柱归零
    if getattr(p, "require_mcd_up", False):
        _n = int(getattr(p, "mcd_up_days", 3) or 3)
        _m = d["MCD"]
        _mcd_up = _m > _m.shift(1)
        for _k in range(2, _n):                      # 连续递增：不允许 绿→红→绿 这种反复
            _mcd_up &= _m.shift(_k - 1) > _m.shift(_k)
        base = pool & (path_a | path_b | path_c) & _mcd_up.fillna(False)
    else:
        base = pool & (path_a | path_b | path_c)
    # ---------- 市场准入 ----------
    if p.min_price:
        base &= d["C"] >= p.min_price * (d["C"] / d["raw"])   # 用未复权价比较更直观
    if p.max_price:
        base &= d["raw"] <= p.max_price
    if p.min_adv:
        base &= d["adv20"] >= p.min_adv
    if p.cooldown_days and (p.shock_pct or p.shock_gap):
        base &= (~d["recent_shock"])
    # ---------- 归因得出的排除项 ----------
    if p.atr_max:
        base &= d["atr20"] <= p.atr_max
    # 换手率上限（成交额 / 流通市值；nmc_wan 单位万元）
    _mt = float(getattr(p, "max_turnover", 0) or 0)
    if _mt > 0:
        _nmc = meta.get("nmc_wan")
        if _nmc and _nmc == _nmc and _nmc > 0:
            _turn = (d["raw"] * d["V"]) / (float(_nmc) * 1e4)
            base &= _turn <= _mt
    if getattr(p, "require_2_3", False) and "in_23" in d.columns:
        base &= d["in_23"].fillna(False)
    if p.exclude_flags:
        fl = attr_flags(d)
        bad = np.zeros(len(d), dtype=bool)
        for c in p.exclude_flags:
            if c in fl:
                bad |= fl[c]
        base &= pd.Series(~bad, index=d.index)
    # 流通市值（A股，用当前快照）
    if p.min_float_cap or p.max_float_cap:
        nmc = meta.get("nmc_wan")
        if nmc is None or nmc != nmc or nmc <= 0:
            return None
        cap_yi = nmc / 1e4
        if p.min_float_cap and cap_yi < p.min_float_cap:
            return None
        if p.max_float_cap and cap_yi > p.max_float_cap:
            return None

    mask = base & (d["date"] >= start) & (d["date"] <= end)
    idx = np.flatnonzero(mask.values)
    if len(idx) == 0:
        return None

    O, C, H, L = d["O"].values, d["C"].values, d["H"].values, d["L"].values
    raw_open = d["open"].values.astype(float)
    n = len(d)
    rows, skipped = [], {"no_next": 0, "gap_skip": 0, "limit_skip": 0, "halt_next": 0,
                         "pending": 0}
    flags = attr_flags(d) if with_flags else None

    for i in idx:
        j = i + 1
        if j >= n:
            # 信号日就是最新一根：开盘价/收益都还未知，先落一条「待开盘」记录
            skipped["pending"] += 1
            rows.append({
                "date": d["date"].iloc[i],
                "entry_date": "",
                "market": p.market,
                "board": meta.get("board", ""),
                "code": meta.get("ticker", sym),
                "symbol": sym,
                "name": name,
                "score": int(d["score"].iloc[i]),
                "pattern": pattern_names(d.iloc[i]),
                "pattern_all": pattern_full(d.iloc[i]),
                "close": round(float(d["raw"].iloc[i]), 3),
                "entry": np.nan,
                "pct": round(float(d["pct"].iloc[i]) * 100, 2),
                "vr": round(float(d["vr"].iloc[i]), 2),
                "atr20": round(float(d["atr20"].iloc[i]) * 100, 2),
                "adv20": round(float(d["adv20"].iloc[i]) / 1e4, 0),
                "dist_ma60": round(float(C[i] / d["MA60"].iloc[i] - 1) * 100, 2),
                "gain60": round(float(d["gain60"].iloc[i]) * 100, 2),
                "gap_next": np.nan,
                "r0": np.nan,
                "stop_adj": (round(float(d["box_low"].iloc[i]), 4)
                             if ("box_low" in d.columns and bool(d["K7"].iloc[i])
                                 and np.isfinite(d["box_low"].iloc[i])) else np.nan),
                "stop": (round(float(d["box_low"].iloc[i]) * float(d["raw"].iloc[i]) / float(C[i]), 4)
                         if ("box_low" in d.columns and bool(d["K7"].iloc[i])
                             and np.isfinite(d["box_low"].iloc[i]) and C[i] > 0) else np.nan),
                "pending": 1,
                **{f"r{h}": np.nan for h in HORIZONS},
                **{f"rc{h}": np.nan for h in HORIZONS},
                "r_now": np.nan, "rc_now": np.nan, "max30": np.nan, "min30": np.nan,
                "hold_days": 0,
            })
            continue
        if p.entry == "next_open":
            if d["V"].values[j] <= 0:
                skipped["halt_next"] += 1
                continue
            gap = O[j] / C[i] - 1
            if p.gap_skip and gap >= p.gap_skip:
                skipped["gap_skip"] += 1
                continue
            if p.limit_skip and (H[j] - L[j]) / max(O[j], 1e-9) < 0.005 and C[j] > O[j]:
                skipped["limit_skip"] += 1
                continue
            entry = O[j]          # 复权口径入场价
            entry_raw = raw_open[j]
            entry_date = d["date"].iloc[j]
            base_i = j
        else:
            entry = C[i]
            entry_raw = d["raw"].iloc[i]
            entry_date = d["date"].iloc[i]
            base_i = i

        rec = {
            "date": d["date"].iloc[i],
            "entry_date": entry_date,
            "market": p.market,
            "board": meta.get("board", ""),
            "code": meta.get("ticker", sym),
            "symbol": sym,
            "name": name,
            "score": int(d["score"].iloc[i]),
            "pattern": pattern_names(d.iloc[i]),
            "pattern_all": pattern_full(d.iloc[i]),
            "close": round(float(d["raw"].iloc[i]), 3),        # 信号日收盘（参考）
            "entry": round(float(entry_raw), 3),               # 实际建仓价
            "pct": round(float(d["pct"].iloc[i]) * 100, 2),
            "vr": round(float(d["vr"].iloc[i]), 2),
            "atr20": round(float(d["atr20"].iloc[i]) * 100, 2),
            "adv20": round(float(d["adv20"].iloc[i]) / 1e4, 0),   # 万元 / 万美元
            "dist_ma60": round(float(C[i] / d["MA60"].iloc[i] - 1) * 100, 2),
            "pending": 0,
            "gain60": round(float(d["gain60"].iloc[i]) * 100, 2),
            "gap_next": round(float(O[j] / C[i] - 1) * 100, 2) if p.entry == "next_open" else np.nan,
            # 0 日%：建仓当天（开盘买入 → 当日收盘）的涨跌幅
            "r0": (round(float(C[j] / entry - 1) * 100, 2) if p.entry == "next_open" else 0.0),
            # 结构化止损位：K7 = 箱体下沿（波谷最低价）；其它形态留空 → 用固定 -15%
            # 结构化止损位（复权口径，与 path_stats 的建仓价同口径）
            "stop_adj": (round(float(d["box_low"].iloc[i]), 4)
                         if ("box_low" in d.columns and bool(d["K7"].iloc[i])
                             and np.isfinite(d["box_low"].iloc[i])) else np.nan),
            # 同一位置的原始价（与 entry 可比，方便看）
            "stop": (round(float(d["box_low"].iloc[i]) * float(d["raw"].iloc[i]) / float(C[i]), 4)
                     if ("box_low" in d.columns and bool(d["K7"].iloc[i])
                         and np.isfinite(d["box_low"].iloc[i]) and C[i] > 0) else np.nan),
        }
        for h in HORIZONS:
            k = base_i + h
            rec[f"r{h}"] = round(float(C[k] / entry - 1) * 100, 2) if k < n else np.nan
            # 参考口径：信号日收盘建仓
            rec[f"rc{h}"] = round(float(C[i + h] / C[i] - 1) * 100, 2) if i + h < n else np.nan
        rec["r_now"] = round(float(C[-1] / entry - 1) * 100, 2)
        rec["rc_now"] = round(float(C[-1] / C[i] - 1) * 100, 2)
        k30 = min(base_i + 30, n - 1)
        rec["max30"] = round(float(C[base_i:k30 + 1].max() / entry - 1) * 100, 2)
        rec["min30"] = round(float(C[base_i:k30 + 1].min() / entry - 1) * 100, 2)
        rec["hold_days"] = int(n - 1 - base_i)
        if flags is not None:
            for c in ATTR_FLAGS:
                rec["f_" + c] = int(bool(flags[c][i]))
        rows.append(rec)
    STATS["skipped"] = {k: STATS.get("skipped", {}).get(k, 0) + v for k, v in skipped.items()}
    return rows
