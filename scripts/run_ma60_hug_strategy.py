# -*- coding: utf-8 -*-
"""策略 D2 · MA60 缠绕突破（近 10 日贴着 MA60 反复纠缠后站上）。

规则（全部 AND）：
  ① 缠绕   近 10 个交易日里，|C/MA60 − 1| ≤ 3% 的天数 ≥ 6
  ② 站上   最近 2 个交易日收盘价都在 MA60 上方
  ③ 不追高 最近 2 日 C/MA60 − 1 ≤ 5%（离生命线太远就不算「刚站上」）
  ④ 干净   E1~E5 不命中、60 日涨幅 ≤ 40%、非一字、非停牌、上市 ≥ 252 根
  ⑤ 换手   换手率 ≤ 5%

入场：次日开盘，高开 ≥ 3% 放弃，一字板/停牌放弃（T+1）
离场：+8% 止盈 / −15% 硬止损 / 30 日到期
打分：100 分（缠绕次数 30 + 贴线 25 + 缩量 15 + 位置 15 + 趋势 15）

用法: python scripts/run_ma60_hug_strategy.py [--end YYYY-MM-DD]
输出: output/MA60缠绕/{signals_d2.csv, 汇总.csv, 分年表现.csv, 回测报告_D2.md}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine, profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

OUT = "MA60缠绕"


def rule_masks(d, a):
    C, L = d["C"], d["L"]
    MA60 = d["MA60"]
    band = (C / MA60 - 1).abs() <= a.band
    near_n = band.rolling(a.window).sum()
    r1 = near_n >= a.min_near
    above = C > MA60
    r2 = above & above.shift(1).fillna(False)
    off = C / MA60 - 1
    r3 = (off <= a.max_dev) & (off.shift(1) <= a.max_dev)
    r4 = (~d["excluded"]) & (~d["overheat"]) & (~d["yizi"]) & (~d["halt"])
    return {"r1": r1.fillna(False), "r2": r2, "r3": r3.fillna(False), "r4": r4.fillna(False)}, near_n


def score_of(d, i, near_n):
    C = d["C"].values
    MA60 = d["MA60"].values
    s_near = 30 if near_n >= 8 else (25 if near_n >= 7 else 20)
    dist = abs(float(C[i] / MA60[i] - 1))
    s_pos = 25 if dist <= 0.01 else (18 if dist <= 0.02 else (10 if dist <= 0.03 else 5))
    vr = float(d["vr"].values[i])
    s_vol = 15 if vr < 0.8 else (12 if vr < 1.0 else (8 if vr < 1.5 else 4))
    hi120 = float(np.nanmax(C[max(0, i - 119):i + 1]))
    ratio = C[i] / hi120 if hi120 > 0 else 1.0
    s_hi = 15 if ratio >= 0.95 else (11 if ratio >= 0.90 else (7 if ratio >= 0.80 else 0))
    s_tr = 15 if float(d["MA20"].values[i]) > MA60[i] else 0
    return int(s_near + s_pos + s_vol + s_hi + s_tr)


def entry_exit(d, i, a, near_n):
    O, C, H, L = d["O"].values, d["C"].values, d["H"].values, d["L"].values
    V = d["V"].values
    MA60 = d["MA60"].values
    raw = d["raw"].values
    dates = d["date"].astype(str).values
    n = len(d)
    base = {"code": None, "name": None, "date": dates[i],
            "close": round(float(raw[i]), 3),
            "pct": round(float(d["pct"].values[i]) * 100, 2),
            "vr": round(float(d["vr"].values[i]), 2),
            "atr20": round(float(d["atr20"].values[i]) * 100, 2),
            "dist_ma60": round(float(C[i] / MA60[i] - 1) * 100, 2),
            "gain60": round(float(d["gain60"].values[i]) * 100, 2),
            "near_n": int(near_n)}
    j = i + 1
    if j >= n:
        return {**base, "entry_date": "", "entry": np.nan, "exit_ret": np.nan,
                "exit_day": 0, "exit_way": "待开盘", "r_now": np.nan, "hold_days": 0,
                "score": score_of(d, i, near_n),
                **{f"r{k}": np.nan for k in (0, 1, 5, 15, 30)},
                **{f"d{k}": np.nan for k in range(1, a.horizon + 1)}}
    if V[j] <= 0 or O[j] / C[i] - 1 >= a.gap_skip:
        return None
    if (H[j] - L[j]) / max(O[j], 1e-9) < 0.005 and C[j] > O[j]:
        return None
    entry = O[j]
    if entry <= 0:
        return None
    f = raw[j] / C[j] if C[j] else 1.0
    end = min(j + a.horizon - 1, n - 1)
    finished = (j + a.horizon - 1) <= (n - 1)
    ret, ei, way = (C[end] / entry - 1), end, "到期"
    for k in range(j, end + 1):
        if C[k] / entry - 1 <= -a.sl:
            ret, ei, way = -a.sl, k, "止损"
            break
        if H[k] / entry - 1 >= a.tp:
            ret, ei, way = a.tp, k, "止盈"
            break
    if not finished:
        way = "未到期"
    r_now = round(float(C[n - 1] / entry - 1) * 100, 2) if n - 1 >= j else None
    row = {**base, "entry_date": dates[j], "entry": round(float(entry) * f, 3),
           "exit_ret": (np.nan if not finished else round(float(ret) * 100, 2)),
           "exit_day": int(ei - j + 1), "exit_way": way,
           "r_now": r_now, "hold_days": int(n - 1 - j),   # 持有天数：建仓当天=0
           "score": score_of(d, i, near_n)}
    row["r0"] = round(float(C[j] / entry - 1) * 100, 2)
    for key, h in (("r1", 1), ("r5", 5), ("r15", 15), ("r30", 30)):
        k = j + h
        row[key] = round(float(C[k] / entry - 1) * 100, 2) if k < n else np.nan
    for k in range(1, a.horizon + 1):
        kk = j + k
        row[f"d{k}"] = round(float(C[kk] / entry - 1) * 100, 2) if kk < n else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=10, help="缠绕观察窗口")
    ap.add_argument("--band", type=float, default=0.03, help="MA60 附近带宽")
    ap.add_argument("--min-near", type=int, default=7, help="窗口内至少几天贴线（「超过 6 次」= ≥7）")
    ap.add_argument("--max-dev", type=float, default=0.05, help="最近 2 日离 MA60 上限")
    ap.add_argument("--min-bars", type=int, default=252)
    ap.add_argument("--tp", type=float, default=0.08)
    ap.add_argument("--sl", type=float, default=0.15)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--gap-skip", type=float, default=0.03)
    ap.add_argument("--cooldown", type=int, default=10)
    ap.add_argument("--end", default="")
    a = ap.parse_args()

    d0 = mdirs("A股", create=True)
    out = os.path.join(d0.output, OUT)
    os.makedirs(out, exist_ok=True)
    p = profiles.get("A股-V3")
    caps = {}
    fp = os.path.join(d0.data, "float_cap.csv")
    if os.path.exists(fp):
        caps = {r["ticker"]: float(r["nmc_wan"])
                for _, r in pd.read_csv(fp, dtype={"ticker": str}).iterrows()}
    syms = sorted(f[:-7] for f in os.listdir(d0.bars) if f.endswith(".csv.gz"))
    print(f"D2 扫描 {len(syms)} 只：窗口 {a.window} 日、带宽 ±{a.band*100:g}%、"
          f"贴线 ≥{a.min_near} 天、离线上限 {a.max_dev*100:g}%", flush=True)

    rows = []
    for sym in syms:
        bars = engine.load_bars(d0.bars, sym)
        if bars is None or len(bars) < a.min_bars + 5:
            continue
        try:
            d = engine.build(bars, p)
        except Exception:  # noqa: BLE001
            continue
        rules, near_n = rule_masks(d, a)
        m = pd.Series(True, index=d.index)
        for v in rules.values():
            m &= v
        if a.end:
            m &= pd.to_datetime(d["date"]) <= pd.Timestamp(a.end)
        _mt = float(getattr(p, "max_turnover", 0) or 0)
        cap = caps.get(str(sym).split(".")[0])
        if _mt > 0 and cap and cap > 0:
            m &= (d["raw"] * d["V"]) / (cap * 1e4) <= _mt
        last = -10 ** 9
        for i in np.flatnonzero(m.to_numpy(bool)):
            if i - last <= a.cooldown:
                continue
            r = entry_exit(d, int(i), a, int(near_n.iloc[i]))
            if r is None:
                continue
            last = int(i)
            r["code"] = sym
            rows.append(r)

    df = pd.DataFrame(rows)
    if df.empty:
        print("没有信号")
        return
    univ = pd.read_csv(d0.universe, dtype=str).set_index("symbol")
    df["name"] = df["code"].map(lambda s: univ["name"].get(s, "") if s in univ.index else "")
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    df.to_csv(os.path.join(out, "signals_d2.csv"), index=False, encoding="utf-8-sig")

    done = df[df.exit_ret.notna()]
    s = {"策略": "D2 MA60缠绕突破", "信号": len(df), "已了结": len(done),
         "股票": df["code"].nunique(),
         "清仓胜率%": round((done.exit_ret > 0).mean() * 100, 2),
         "清仓均值%": round(done.exit_ret.mean(), 2),
         "中位%": round(done.exit_ret.median(), 2),
         "30日均值%": round(pd.to_numeric(df.r30, errors="coerce").mean(), 2),
         "30日胜率%": round((pd.to_numeric(df.r30, errors="coerce") > 0).mean() * 100, 2),
         "平均持有日": round(pd.to_numeric(done.exit_day, errors="coerce").mean(), 1)}
    pd.DataFrame([s]).to_csv(os.path.join(out, "汇总.csv"), index=False, encoding="utf-8-sig")
    print("\n=== D2 汇总 ===")
    print(pd.DataFrame([s]).to_string(index=False))
    print("区间", df.date.min(), "~", df.date.max())


if __name__ == "__main__":
    main()
