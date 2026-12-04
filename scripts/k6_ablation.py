# -*- coding: utf-8 -*-
"""K6 规则归因（A股版）：12 条条件逐条「去掉看变化」，用来留强去弱。

指标口径：以信号日收盘价为基准的 30 日前瞻收益（与美股脚本一致，便于横向对比）。
输出：output/K6规则归因.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine, profiles  # noqa: E402
from lib.indicators import build  # noqa: E402

H = 30
NAMES = {
    "r1": "① T-2 阴线实体",
    "r2": "② T-1 开在±1%",
    "r3": "③ T-1 开盘离低点",
    "r4": "④ T-1 近 20 日低",
    "r5": "⑤ 前后不破低",
    "r6": "⑥ T 反包 2/3",
    "r7": "⑦ 下影≥2×自身实体",
    "r8": "⑧ MACD 绿柱转强",
    "r9": "⑨ 实体比例 0.6~1.2",
    "r10": "⑩ 不跳开（当前关闭）",
    "r11": "⑪ 下影≥0.7×较大实体",
    "r12": "⑫ 量比≥0.9",
}


def rules_of(d, p):
    C, O, L = d["C"], d["O"], d["L"]
    o2, c2, l2 = O.shift(2), C.shift(2), L.shift(2)
    o1, c1, l1 = O.shift(1), C.shift(1), L.shift(1)
    c3 = C.shift(3)
    yang = C > O
    r = {}
    r["r1"] = (c2 < o2) & ((o2 - c2) / c3 >= p.k6_body1)
    r["r2"] = (o1 / c2 - 1).abs() <= p.k6_open_gap
    r["r3"] = ((o1 / l1 - 1) >= p.k6_open_low)
    r["r4"] = l1 <= L.rolling(20).min() * (1 + p.k6_low_band)
    thr = l1 + 0.75 * (o1 - l1)
    r["r5"] = (l2 >= thr) & (L >= thr)
    r["r6"] = yang & (C >= c2 + p.k6_pierce * (o2 - c2))
    b1 = (o1 - c1).abs()
    lower1 = np.minimum(o1, c1) - l1
    r["r7"] = lower1 >= p.k6_shadow_mult * b1
    r["r8"] = (d["MCD"].shift(1) < 0) & (d["MCD"] > d["MCD"].shift(1))
    bT = (C - O).abs()
    b2 = (o2 - c2).abs()
    ratio = bT / b2.replace(0, np.nan)
    r["r9"] = (ratio >= p.k6_body_ratio_min) & (ratio <= p.k6_body_ratio_max)
    if getattr(p, "k6_use_price_band", False):
        r["r10"] = ((C / c2 - 1).abs() <= p.k6_price_band) & ((O / o2 - 1).abs() <= p.k6_price_band)
    else:
        r["r10"] = pd.Series(True, index=d.index)
    mode = str(getattr(p, "k6_shadow_mode", "ratio")).lower()
    if mode == "min":
        r["r11"] = lower1 > np.minimum(bT, b2)
    elif mode == "ratio":
        r["r11"] = lower1 >= float(getattr(p, "k6_shadow_ratio", 0.7)) * np.maximum(bT, b2)
    else:
        r["r11"] = (lower1 > bT) & (lower1 > b2)
    vr_min = float(getattr(p, "k6_min_vr", 0) or 0)
    r["r12"] = (d["vr"] >= vr_min) if vr_min > 0 else pd.Series(True, index=d.index)
    return {k: v.fillna(False) for k, v in r.items()}


def main():
    from lib.paths import mdirs
    d0 = mdirs("A股", create=True)
    p = profiles.get("A股-V3")
    syms = sorted(f[:-7] for f in os.listdir(d0.bars) if f.endswith(".csv.gz"))
    keys = [k for k in NAMES if k not in ("r3", "r10")]   # ③⑩ 当前恒为真，不参与归因
    print(f"扫描 {len(syms)} 只；参数：VR≥{p.k6_min_vr}、实体比 {p.k6_body_ratio_min}~{p.k6_body_ratio_max}、"
          f"下影 {p.k6_shadow_mode}={p.k6_shadow_ratio}", flush=True)

    COMBOS = [
        ("全规则（当前）", []),
        ("去⑪", ["r11"]),
        ("去②⑪", ["r2", "r11"]),
        ("去②⑧⑪", ["r2", "r8", "r11"]),
        ("去②⑧⑪⑫", ["r2", "r8", "r11", "r12"]),
        ("只保留①④⑤⑥⑦⑨", ["r2", "r8", "r11", "r12"]),
    ]
    combo_acc = {c[0]: {"n": 0, "sum": 0.0, "win": 0, "drop": set(c[1])} for c in COMBOS}

    full = {"n": 0, "sum": 0.0, "win": 0}
    wo = {k: {"n": 0, "sum": 0.0, "win": 0} for k in keys}
    only = {k: {"n": 0, "sum": 0.0, "win": 0} for k in keys}
    done = 0

    def add(acc, mask, fwd, good):
        m = mask & good
        v = fwd[m]
        acc["n"] += int(m.sum())
        acc["sum"] += float(v.sum())
        acc["win"] += int((v > 0).sum())

    for sym in syms:
        bars = engine.load_bars(d0.bars, sym)
        if bars is None or len(bars) < 80:
            continue
        try:
            d = build(bars, p)
        except Exception:  # noqa: BLE001
            continue
        C = d["C"].to_numpy(float)
        n = len(C)
        fwd = np.full(n, np.nan)
        fwd[: n - H] = C[H:] / C[: n - H] - 1
        R = rules_of(d, p)
        M = np.column_stack([R[k].to_numpy(bool) for k in keys])
        add(full, M.all(axis=1), fwd, np.isfinite(fwd))
        for name, acc in combo_acc.items():
            keep = [j for j, k in enumerate(keys) if k not in acc["drop"]]
            add(acc, M[:, keep].all(axis=1), fwd, np.isfinite(fwd))
        for j, k in enumerate(keys):
            t = M.copy()
            t[:, j] = True
            add(wo[k], t.all(axis=1), fwd, np.isfinite(fwd))
            add(only[k], t.all(axis=1) & ~M[:, j], fwd, np.isfinite(fwd))
        done += 1
        if done % 500 == 0:
            print(f"  {done}/{len(syms)}  基线 {full['n']}", flush=True)

    def st(a):
        n = a["n"]
        return n, (a["win"] / n * 100 if n else 0), (a["sum"] / n * 100 if n else 0)

    n0, w0, m0 = st(full)
    rows = [{"规则": "当前全规则", "样本": n0, "胜率%": round(w0, 1), "均值%": round(m0, 2),
             "去掉后样本": n0, "去掉后胜率%": round(w0, 1), "去掉后均值%": round(m0, 2),
             "新增样本": 0, "新增胜率%": None, "新增均值%": None}]
    for k in keys:
        na, wa, ma = st(wo[k])
        no, wo2, mo2 = st(only[k])
        rows.append({"规则": NAMES[k], "样本": n0, "胜率%": round(w0, 1), "均值%": round(m0, 2),
                     "去掉后样本": na, "去掉后胜率%": round(wa, 1), "去掉后均值%": round(ma, 2),
                     "新增样本": na - n0,
                     "新增胜率%": round(wo2, 1) if no else None,
                     "新增均值%": round(mo2, 2) if no else None})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(d0.output, "K6规则归因.csv"), index=False, encoding="utf-8-sig")

    crows = []
    for name, acc in combo_acc.items():
        cn, cw, cm = st(acc)
        crows.append({"组合": name, "去掉规则": ",".join(sorted(acc["drop"])) or "-",
                      "样本": cn, "胜率%": round(cw, 1), "均值%": round(cm, 2),
                      "相对全规则样本": cn - n0})
    comb = pd.DataFrame(crows)
    comb.to_csv(os.path.join(d0.output, "K6组合对比.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 组合对比（30 日，收盘口径） ===")
    print(comb.to_string(index=False))
    print("\n=== 逐条去掉的影响（30 日，收盘口径） ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
