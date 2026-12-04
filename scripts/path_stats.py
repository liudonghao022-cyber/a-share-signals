# -*- coding: utf-8 -*-
"""持仓路径统计 + 分位数 + 止盈/止损规则扫描。

① 每条信号：建仓后第 1..30 个交易日收盘收益率
② 每条信号：30 日内最大涨幅（最高价）、最大跌幅（最低价）
③ 最大涨幅 / 最大跌幅 的 10~90 分位数
④ 用分位数当止盈线 / 止损线扫描：触发即清仓，否则持满 30 日

用法: python scripts/path_stats.py
输出: output/持仓路径.csv、output/路径分位数.csv、output/止盈止损回测.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402

MAXD = 30
QS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
from lib import profiles as _profiles  # noqa: E402

_PROFILE = _profiles.get("A股-V3")
TP_PCT = round(_PROFILE.take_profit * 100, 2)      # 清仓标准：止盈（取参数档）
SL_PCT = -round(_PROFILE.stop_loss * 100, 2)       # 清仓标准：固定止损（取参数档）


def build_paths(d, sig):
    """返回 (明细 DataFrame, 路径数组列表)。路径 = (highs%, lows%, closes%)。"""
    rows, paths = [], []
    for code, g in sig.groupby("code"):
        bars = engine.load_bars(d.bars, code)
        if bars is None:
            continue
        bars = bars.copy()
        bars["date"] = bars["date"].astype(str)
        f = (bars["adjclose"] / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        O = (bars["open"].astype(float) * f).to_numpy()
        H = (bars["high"].astype(float) * f).to_numpy()
        L = (bars["low"].astype(float) * f).to_numpy()
        C = bars["adjclose"].astype(float).to_numpy()
        _c = pd.Series(C)
        _dif = _c.ewm(span=12, adjust=False).mean() - _c.ewm(span=26, adjust=False).mean()
        _dea = _dif.ewm(span=9, adjust=False).mean()
        MCD = (2 * (_dif - _dea)).to_numpy()
        pos = {x: i for i, x in enumerate(bars["date"].astype(str))}

        for r in g.itertuples():
            i = pos.get(r.entry_date)
            if i is None:
                continue
            entry = O[i]
            if not (entry > 0):
                continue
            last = min(i + MAXD, len(C) - 1)
            if last <= i:
                continue
            hi = H[i + 1:last + 1] / entry - 1
            lo = L[i + 1:last + 1] / entry - 1
            cl = C[i + 1:last + 1] / entry - 1
            stop_px = float(getattr(r, "stop_adj", float("nan")))
            stop_ret = (stop_px / entry - 1) * 100 if (stop_px == stop_px and stop_px > 0) else None
            if stop_ret is not None:
                _fixed = -15.0                      # 路径 A 的固定止损
                if COMBO == "none":
                    stop_ret = None                 # 完全不用结构位，只留 -15%
                elif COMBO == "min":
                    stop_ret = min(stop_ret, _fixed)
                else:
                    stop_ret = max(stop_ret, _fixed)
            si = pos.get(r.date)                      # 信号日（不是建仓日）
            mcd_sig = float(MCD[si]) if si is not None else float(MCD[i])
            mcd_cl = MCD[i + 1:last + 1]
            paths.append((hi * 100, lo * 100, cl * 100, mcd_cl, mcd_sig, stop_ret))
            rec = {"code": code, "date": r.date, "entry_date": r.entry_date,
                   "entry": float(entry), "max_gain": float(hi.max() * 100),
                   "max_dd": float(lo.min() * 100), "hold_days": int(len(cl))}
            for k, v in enumerate(cl, 1):
                rec[f"d{k}"] = float(v * 100)
            rows.append(rec)
    return pd.DataFrame(rows), paths


def simulate(paths, tp, sl, mcd_ratio=None, mcd_green=False):
    """tp/sl 为百分数或 None；mcd_ratio 给定时，|MCD(t)| < ratio×|MCD(信号日)| 也离场。"""
    rets, ways, days = [], [], []
    for hi, lo, cl, mcd_cl, mcd_sig, stop_ret in paths:
        n = len(cl)
        done = False
        thr = abs(mcd_sig) * mcd_ratio if (mcd_ratio and mcd_sig == mcd_sig) else None
        for k in range(n):
            hit_tp = tp is not None and hi[k] >= tp
            _sl = stop_ret if stop_ret is not None else sl      # 有结构位就用结构位
            hit_sl = _sl is not None and lo[k] <= _sl
            if hit_tp and hit_sl:
                rets.append(_sl); ways.append("结构止损" if stop_ret is not None else "止损")
                days.append(k + 1); done = True; break
            if hit_sl:
                rets.append(_sl); ways.append("结构止损" if stop_ret is not None else "止损")
                days.append(k + 1); done = True; break
            if hit_tp:
                rets.append(tp); ways.append("止盈"); days.append(k + 1); done = True; break
            if mcd_green and mcd_sig > 0 and mcd_cl[k] < 0:
                rets.append(float(cl[k])); ways.append("翻绿"); days.append(k + 1)
                done = True; break
            if thr is not None and abs(mcd_cl[k]) < thr:
                rets.append(float(cl[k])); ways.append("动能衰竭"); days.append(k + 1)
                done = True; break
        if not done:
            rets.append(cl[-1]); ways.append("到期"); days.append(n)
    return np.array(rets), np.array(ways), np.array(days)


def summarize(name, rets, ways, days):
    w = pd.Series(ways)
    return {
        "规则": name, "样本": len(rets), "平均收益%": round(rets.mean(), 2),
        "中位%": round(np.median(rets), 2), "胜率%": round((rets > 0).mean() * 100, 1),
        "最大%": round(rets.max(), 2), "最小%": round(rets.min(), 2),
        "平均持有日": round(days.mean(), 1),
        "止盈占比%": round((w == "止盈").mean() * 100, 1),
        "止损占比%": round(((w == "止损") | (w == "结构止损")).mean() * 100, 1),
        "动能占比%": round(((w == "动能衰竭") | (w == "翻绿")).mean() * 100, 1),
        "到期占比%": round((w == "到期").mean() * 100, 1),
    }


COMBO = "min"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=float, default=TP_PCT, help="take profit pct; negative=none")
    ap.add_argument("--sl", type=float, default=SL_PCT, help="stop loss pct; 0=none")
    ap.add_argument("--suffix", default="", help="output file suffix")
    ap.add_argument("--only-exit", action="store_true", help="exit detail only")
    ap.add_argument("--signals", default=None, help="signals csv path")
    ap.add_argument("--mcd", default="off", help="off（默认）/ 0.02 / 0.10 / green")
    ap.add_argument("--no-mcd", action="store_true", help="关闭 MCD 提前离场")
    ap.add_argument("--combo", default=None, choices=["min", "max", "none"], help="structural stop vs fixed -15 percent")
    _a = ap.parse_args()
    global COMBO
    if _a.combo:
        COMBO = _a.combo
    else:
        from lib import profiles as _pf
        COMBO = getattr(_pf.get("A股-V3"), "stop_combo", "min")
    d = mdirs("A股", create=True)
    sig = pd.read_csv(_a.signals or os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    sig["date"] = sig["date"].astype(str)
    sig["entry_date"] = sig["entry_date"].astype(str)

    p, paths = build_paths(d, sig)
    print(f"路径样本 {len(p)} 条（信号 {len(sig)}）")
    p.to_csv(os.path.join(d.output, "持仓路径.csv"), index=False, encoding="utf-8-sig")

    q = pd.DataFrame({
        "分位": [f"{x}%" for x in QS],
        "最大涨幅%": [round(np.percentile(p["max_gain"], x), 2) for x in QS],
        "最大跌幅%": [round(np.percentile(p["max_dd"], x), 2) for x in QS],
    })
    extra = pd.DataFrame({
        "分位": ["平均", "中位", "最大", "最小"],
        "最大涨幅%": [round(p["max_gain"].mean(), 2), round(p["max_gain"].median(), 2),
                  round(p["max_gain"].max(), 2), round(p["max_gain"].min(), 2)],
        "最大跌幅%": [round(p["max_dd"].mean(), 2), round(p["max_dd"].median(), 2),
                  round(p["max_dd"].max(), 2), round(p["max_dd"].min(), 2)],
    })
    q = pd.concat([q, extra], ignore_index=True)
    q.to_csv(os.path.join(d.output, "路径分位数.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 30 日内最大涨/跌幅分位数 ===")
    print(q.to_string(index=False))

    tpv = {x: round(float(np.percentile(p["max_gain"], x)), 2) for x in QS}
    slv = {x: round(float(np.percentile(p["max_dd"], x)), 2) for x in QS}

    out = []
    r, w, dy = simulate(paths, None, None)
    out.append(summarize("基线：持满 30 日", r, w, dy))

    # ---------- 产品清仓标准：+5% 止盈 / -15% 止损 / 30 日到期 ----------
    tp_use = None if _a.tp < 0 else _a.tp
    sl_use = None if _a.sl == 0 else _a.sl
    _mv = str(_a.mcd).lower()
    _mcd_green = _mv in ("green", "翻绿")
    mcd_use = None
    if (not _a.no_mcd) and _mv not in ("off", "none", "0", "0.0"):
        mcd_use = None if _mcd_green else float(_a.mcd)
    r, w, dy = simulate(paths, tp_use, sl_use, mcd_use, _mcd_green)
    out.append(summarize(f"清仓标准：{_a.tp:g}% 止盈 / {_a.sl:g}% 止损 / 30 日到期", r, w, dy))
    exit_df = p[["code", "date", "entry_date", "entry"]].copy()
    exit_df["exit_ret"] = np.round(r, 2)
    exit_df["exit_day"] = dy
    exit_df["exit_way"] = w
    exit_df.to_csv(os.path.join(d.output, "信号退出明细" + _a.suffix + ".csv"), index=False, encoding="utf-8-sig")
    print(f"\n清仓标准 {_a.tp:g}% / {_a.sl:g}%：止盈 {(w=='止盈').sum()} 条 "
          f"({(w=='止盈').mean()*100:.1f}%)，止损 {(w=='止损').sum()} 条 "
          f"({(w=='止损').mean()*100:.1f}%)，到期 {(w=='到期').sum()} 条 "
          f"({(w=='到期').mean()*100:.1f}%)")

    # 固定阈值止损（参考）
    for sl in [-8, -10, -12, -15, -18, -20]:
        r, w, dy = simulate(paths, None, sl)
        out.append(summarize(f"固定止损 {sl}%", r, w, dy))

    for x in QS:
        r, w, dy = simulate(paths, tpv[x], None)
        out.append(summarize(f"止盈 = p{x} ({tpv[x]:+.2f}%)", r, w, dy))
    for x in QS:
        r, w, dy = simulate(paths, None, slv[x])
        out.append(summarize(f"止损 = p{x} ({slv[x]:+.2f}%)", r, w, dy))
    for tx in [50, 70, 90]:
        for sx in [10, 20, 30]:
            r, w, dy = simulate(paths, tpv[tx], slv[sx])
            out.append(summarize(f"止盈 p{tx} ({tpv[tx]:+.2f}%) + 止损 p{sx} ({slv[sx]:+.2f}%)", r, w, dy))
    cmp = pd.DataFrame(out)
    cmp.to_csv(os.path.join(d.output, "止盈止损回测.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 止盈 / 止损规则扫描 ===")
    print(cmp.to_string(index=False))


if __name__ == "__main__":
    main()
