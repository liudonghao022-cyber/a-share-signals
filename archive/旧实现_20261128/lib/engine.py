# -*- coding: utf-8 -*-
"""共用回测引擎：准入过滤 + 信号判定 + 入场口径 + 前瞻收益。

两个市场只差 Profile，不差代码路径。
V3 增加：出场模拟（止盈/止损/到期，阈值取自 Profile）+ 持仓路径 d1~d30。
"""
import gzip
import io
import os

import numpy as np
import pandas as pd

from .indicators import build, pattern_names

HORIZONS = [1, 3, 5, 7, 15, 30]
STATS = {}


def load_bars(bars_dir, sym):
    path = os.path.join(bars_dir, sym.replace("/", "_") + ".csv.gz")
    if not os.path.exists(path):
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


def signal_rows(bars_dir, sym, meta, p, start, end):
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

    # ---------- 基础池 ----------
    pool = ((d["bar_no"] >= p.min_bars) & (~d["yizi"]) & (~d["halt"])
            & (~d["overheat"]) & (~d["excluded"]))
    # ---------- 指标 + 形态 ----------
    ind = d["T1"] & d["T2"] & d["T3"] & d["T4"] & d["M1"] & d["M2"] & d["M3"] & d["V1"]
    base = pool & ind & d["trigger"]
    # ---------- 市场准入 ----------
    if p.min_price:
        base &= d["C"] >= p.min_price * (d["C"] / d["raw"])   # 用未复权价比较更直观
    if p.min_adv:
        base &= d["adv20"] >= p.min_adv
    if p.cooldown_days and (p.shock_pct or p.shock_gap):
        base &= (~d["recent_shock"])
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
    rows, skipped = [], {"no_next": 0, "gap_skip": 0, "limit_skip": 0, "halt_next": 0}

    for i in idx:
        j = i + 1
        if j >= n:
            skipped["no_next"] += 1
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
            "close": round(float(d["raw"].iloc[i]), 3),        # 信号日收盘（参考）
            "entry": round(float(entry_raw), 3),               # 实际建仓价
            "pct": round(float(d["pct"].iloc[i]) * 100, 2),
            "vr": round(float(d["vr"].iloc[i]), 2),
            "atr20": round(float(d["atr20"].iloc[i]) * 100, 2),
            "adv20": round(float(d["adv20"].iloc[i]) / 1e4, 0),   # 万元 / 万美元
            "dist_ma60": round(float(C[i] / d["MA60"].iloc[i] - 1) * 100, 2),
            "gain60": round(float(d["gain60"].iloc[i]) * 100, 2),
            "gap_next": round(float(O[j] / C[i] - 1) * 100, 2) if p.entry == "next_open" else np.nan,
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
        rows.append(rec)
    STATS["skipped"] = {k: STATS.get("skipped", {}).get(k, 0) + v for k, v in skipped.items()}
    return rows


def _exit_sim(O, C, H, L, j, n, p):
    """从建仓日 j 起逐日检查：止损 → 止盈 → 到期。

    返回 (exit_i, 收益%, 类型)。同日同时触及时按最坏情况（止损）处理。
    p.t_plus_1=True 时建仓当天不能卖（A股 T+1），最早次日检查。
    数据不足一个完整持有期时，按最后一根收盘价计入「未到期」。
    """
    entry = O[j]
    last = n - 1
    horizon = int(p.max_hold) if p.max_hold else 0
    end = min(j + horizon - 1, last) if horizon else last
    start = j + 1 if getattr(p, "t_plus_1", False) else j
    if start > last:
        return last, (C[last] / entry - 1) * 100, "未到期"
    start = min(start, end)
    for t in range(start, end + 1):
        if p.stop_loss and L[t] <= entry * (1 - p.stop_loss):
            return t, -p.stop_loss * 100, "止损"
        if p.take_profit and H[t] >= entry * (1 + p.take_profit):
            return t, p.take_profit * 100, "止盈"
    if horizon and j + horizon - 1 <= last:
        return end, (C[end] / entry - 1) * 100, "到期"
    return last, (C[last] / entry - 1) * 100, "未到期"


def signal_rows_v3(bars_dir, sym, meta, p, start, end, grid_pairs=None):
    """V3 信号：七层筛选 + 两条触发路径 + 次日开盘入场 + 清仓模拟。

    路径 A：T1~T4 ∧ M1~M3 ∧ V1 ∧ (K1∨K2∨K3∨K4)
    路径 B：T1 ∧ T4 ∧ K7

    grid_pairs: [(止盈%, 止损%), ...]，给出则额外模拟这些规则的清仓收益（盘中触价）。
    """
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

    # ---------- 第 1 层 · 基础池 ----------
    pool = ((d["bar_no"] >= p.min_bars) & (~d["yizi"]) & (~d["halt"])
            & (~d["overheat"]) & (~d["excluded"]))
    # ---------- 第 3~7 层 ----------
    path_a = (d["T1"] & d["T2"] & d["T3"] & d["T4"]
              & d["M1"] & d["M2"] & d["M3"] & d["V1"] & d["trigger"])
    path_b = d["T1"] & d["T4"] & d["K7"] if p.box_enabled else pd.Series(False, index=d.index)
    base = pool & (path_a | path_b)

    # ---------- 第 2 层 · 准入 ----------
    if p.min_price:
        base &= d["raw"] >= p.min_price
    if p.max_price:
        base &= d["raw"] <= p.max_price
    if p.min_adv:
        base &= d["adv20"] >= p.min_adv
    if p.atr20_max:
        base &= d["atr20"] <= p.atr20_max
    if p.cooldown_days and (p.shock_pct or p.shock_gap):
        base &= (~d["recent_shock"])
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
    V, raw_open = d["V"].values, d["open"].values.astype(float)
    dates = d["date"].values
    score_a = d["score"].values
    pct_a, vr_a, atr_a = d["pct"].values, d["vr"].values, d["atr20"].values
    adv_a, gain_a, ma60_a = d["adv20"].values, d["gain60"].values, d["MA60"].values
    k7_a, pa_a = d["K7"].values, path_a.values
    n = len(d)
    rows = []
    skipped = {"no_next": 0, "gap_skip": 0, "limit_skip": 0, "halt_next": 0}

    for i in idx:
        j = i + 1
        if j >= n:
            skipped["no_next"] += 1
            continue
        if V[j] <= 0:
            skipped["halt_next"] += 1
            continue
        gap = O[j] / C[i] - 1
        if p.gap_skip and gap >= p.gap_skip:
            skipped["gap_skip"] += 1
            continue
        if p.limit_skip and (H[j] - L[j]) / max(O[j], 1e-9) < 0.005 and C[j] > O[j]:
            skipped["limit_skip"] += 1
            continue

        entry = O[j]
        exit_i, exit_ret, exit_type = _exit_sim(O, C, H, L, j, n, p)
        hold = exit_i - j + 1

        rec = {
            "date": dates[i], "entry_date": dates[j], "exit_date": dates[exit_i],
            "code": meta.get("ticker", sym), "symbol": sym, "name": name,
            "board": meta.get("board", ""),
            "score": int(score_a[i]),
            "pattern": pattern_names(d.iloc[i]),
            "path": "B" if k7_a[i] and not pa_a[i] else "A",
            "close": round(float(d["raw"].iloc[i]), 3),
            "entry": round(float(raw_open[j]), 3),
            "pct": round(float(pct_a[i]) * 100, 2),
            "vr": round(float(vr_a[i]), 2),
            "atr20": round(float(atr_a[i]) * 100, 2),
            "adv20": round(float(adv_a[i]) / 1e4, 1),      # 万元
            "dist_ma60": round(float(C[i] / ma60_a[i] - 1) * 100, 2),
            "gain60": round(float(gain_a[i]) * 100, 2),
            "gap_next": round(float(gap) * 100, 2),
            "hold_days": int(hold),
            "exit_type": exit_type,
            "exit_ret": round(float(exit_ret), 2),
            "open": exit_type == "未到期",
        }
        for h in HORIZONS:
            k = j + h
            rec[f"r{h}"] = round(float(C[k] / entry - 1) * 100, 2) if k < n else np.nan
        rec["r_now"] = round(float(C[-1] / entry - 1) * 100, 2)
        k30 = min(j + 29, n - 1)
        rec["max30"] = round(float(H[j:k30 + 1].max() / entry - 1) * 100, 2)
        rec["min30"] = round(float(L[j:k30 + 1].min() / entry - 1) * 100, 2)
        # 持仓路径 d1~d30（收盘口径）
        for h in range(1, 31):
            k = j + h
            rec[f"d{h}"] = round(float(C[k] / entry - 1) * 100, 2) if k < n else np.nan
        # 35 组止盈止损网格（盘中触价；T+1 时从次日开始）
        if grid_pairs:
            off = 1 if p.t_plus_1 else 0
            m = min(30 - off, n - j - off)
            if m >= 1:
                low = (L[j + off:j + off + m] / entry - 1)[None, :]
                high = (H[j + off:j + off + m] / entry - 1)[None, :]
                tp = np.asarray([g[0] for g in grid_pairs], dtype=float)[:, None] / 100
                sl = np.asarray([g[1] for g in grid_pairs], dtype=float)[:, None] / 100
                hit_sl = low <= -sl
                hit_tp = high >= tp
                i_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), 10 ** 6)
                i_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), 10 ** 6)
                rets = np.empty(len(grid_pairs))
                full = (j + 30) <= (n - 1)
                tail = (C[min(j + 29, n - 1)] / entry - 1) * 100 if full else np.nan
                take_sl = (i_sl <= i_tp) & (i_sl < 10 ** 6)   # 同日双触发按最坏（止损）
                take_tp = i_tp < i_sl
                rets[take_tp] = np.asarray([g[0] for g in grid_pairs], dtype=float)[take_tp]
                rets[take_sl] = -np.asarray([g[1] for g in grid_pairs], dtype=float)[take_sl]
                neither = ~(take_tp | take_sl)
                rets[neither] = tail
                rec["grid_ret"] = tuple(np.round(rets, 2))
                hold = np.full(len(grid_pairs), float(m + off))
                hold[take_sl] = i_sl[take_sl] + off + 1
                hold[take_tp] = i_tp[take_tp] + off + 1
                if not full:
                    hold[neither] = np.nan
                rec["grid_hold"] = tuple(np.round(hold, 1))
        rows.append(rec)
    STATS["skipped"] = {k: STATS.get("skipped", {}).get(k, 0) + v for k, v in skipped.items()}
    return rows
