# -*- coding: utf-8 -*-
"""四条策略各自的「资金占用 / 收益分布 / 路径分位数」，供看板三个模块切换。

数据来源（都是现成的，不重跑回测）：
  A   = signals_v3.csv 中不含「突破回踩」的行 + 持仓路径.csv
  K7  = signals_v3.csv 中含「突破回踩」的行 + 持仓路径.csv
  K6  = output/早晨之星/signals_k6.csv（自带 d1..d30）
  D1  = output/MA60策略/signals_d1.csv（自带 d1..d30）

输出: dashboard/data/strategy_stats.js、output/策略对比_资金占用.csv 等
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

BINS, XMIN, XMAX = 160, -20.0, 20.0


def load_trades(d):
    v3 = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    path = pd.read_csv(os.path.join(d.output, "持仓路径.csv"), dtype={"code": str})
    for x in (v3, path):
        x["date"] = x["date"].astype(str)
    v3 = v3[["code", "date", "symbol", "name", "pattern", "entry"]]
    ex = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
    ex["date"] = ex["date"].astype(str)
    m = v3.merge(path, on=["code", "date"], suffixes=("", "_p"))
    m = m.merge(ex[["code", "date", "exit_ret", "exit_day"]], on=["code", "date"], how="left")
    m["k7"] = m["pattern"].fillna("").str.contains("突破回踩")
    paths = [f"d{i}" for i in range(1, 31)]
    A = m[~m.k7].copy(); A["策略"] = "A"
    K7 = m[m.k7].copy(); K7["策略"] = "K7"
    out = {"A": A, "K7": K7}
    for key, fp in (("K6", os.path.join(d.output, "早晨之星", "signals_k6.csv")),
                    ("D1", os.path.join(d.output, "MA60策略", "signals_d1.csv")),
                    ("D2", os.path.join(d.output, "MA60缠绕", "signals_d2.csv"))):
        if os.path.exists(fp):
            t = pd.read_csv(fp, dtype={"code": str})
            t["date"] = t["date"].astype(str)
            t["策略"] = key
            out[key] = t
    for k in out:
        df = out[k]
        df["entry"] = pd.to_numeric(df["entry"], errors="coerce")
        for c in paths:
            if c not in df.columns:
                df[c] = np.nan
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[df["entry"].notna()].copy()
        df["max_gain"] = df[paths].max(axis=1, skipna=True)
        df["max_dd"] = df[paths].min(axis=1, skipna=True)
        h = pd.to_numeric(df.get("exit_day", np.nan), errors="coerce")
        if "hold_days" in df.columns:
            h = h.fillna(pd.to_numeric(df["hold_days"], errors="coerce"))
        df["hold"] = h.fillna(0).astype(int)
        out[k] = df
    return out


def dist_block(vals):
    vals = pd.Series(vals).dropna().to_numpy(float)
    vals = vals[(vals >= XMIN) & (vals <= XMAX)]   # 超出范围直接丢弃（裁切会在边缘堆出假尖峰）
    if len(vals) == 0:
        return None
    centers, hist = [], []
    step = (XMAX - XMIN) / BINS
    cnt = np.zeros(BINS)
    for v in vals:
        cnt[min(BINS - 1, int((v - XMIN) / step))] += 1
    dens = cnt / (len(vals) * step)
    for i in range(BINS):
        centers.append(round(XMIN + (i + 0.5) * step, 3))
        hist.append(round(float(dens[i]), 5))
    from math import exp, sqrt, pi
    mu, sd = float(vals.mean()), float(vals.std() or 1)
    norm = [round(float(1 / (sd * sqrt(2 * pi)) * exp(-((c - mu) ** 2) / (2 * sd * sd))), 5) for c in centers]
    return {"n": int(len(vals)), "xmin": XMIN, "xmax": XMAX, "centers": centers,
            "hist": hist, "norm": norm, "mu": round(mu, 2), "sd": round(sd, 2),
            "median": round(float(np.median(vals)), 2),
            "pos_share": round(float((vals > 0).mean() * 100), 1)}


def capital_block(df, cal):
    pos = {x: i for i, x in enumerate(cal)}
    day_cnt = np.zeros(len(cal)); day_cap = np.zeros(len(cal))
    open_rows, closed = [], []
    for r in df.itertuples():
        i = pos.get(str(r.entry_date))
        if i is None or not np.isfinite(r.entry):
            continue
        hold = int(getattr(r, "hold", 0) or 0)
        hold = max(1, min(hold if hold else 1, 30))
        for k in range(hold + 1):
            j = min(i + k, len(cal) - 1)
            day_cnt[j] += 1
            day_cap[j] += float(r.entry)
        closed.append({"date": cal[min(i + hold, len(cal) - 1)],
                       "pnl": float(r.entry) * float(getattr(r, "exit_ret", np.nan) if np.isfinite(getattr(r, "exit_ret", np.nan)) else 0.0) / 100.0})
    daily = pd.DataFrame({"date": cal, "cnt": day_cnt, "cap": day_cap})
    daily["month"] = daily["date"].str[:7]
    cl = pd.DataFrame(closed)
    cl["month"] = cl["date"].str[:7] if len(cl) else []
    g = daily.groupby("month").agg(交易日数=("date", "size"), 平均在持仓位数=("cnt", "mean"),
                                   月均在持本金_1股=("cap", "mean"), 月内峰值占用_1股=("cap", "max")).reset_index()
    if len(cl):
        h = cl.groupby("month").agg(当月平仓笔数=("pnl", "size"), 当月盈亏_1股=("pnl", "sum")).reset_index()
        g = g.merge(h, on="month", how="left")
    else:
        g["当月平仓笔数"] = 0; g["当月盈亏_1股"] = 0.0
    g = g.fillna({"当月平仓笔数": 0, "当月盈亏_1股": 0.0})
    g["月均在持本金_1股"] = g["月均在持本金_1股"].round(2)
    g["月内峰值占用_1股"] = g["月内峰值占用_1股"].round(2)
    g["当月盈亏_1股"] = g["当月盈亏_1股"].round(2)
    g["月度收益率%"] = np.where(g["月均在持本金_1股"] > 0,
                             g["当月盈亏_1股"] / g["月均在持本金_1股"] * 100, np.nan).round(3)
    g = g.rename(columns={"month": "月份"})
    g["平均在持仓位数"] = g["平均在持仓位数"].round(2)
    valid = g[g["月度收益率%"].notna()]
    mret = float(valid["月度收益率%"].mean()) if len(valid) else 0.0
    return {
        "months": g.to_dict(orient="records"),
        "overall": {
            "n": int(len(df)),
            "months": int(len(g)),
            "avg_month_capital_1": round(float(g["月均在持本金_1股"].mean()), 2),
            "avg_month_pnl_1": round(float(g["当月盈亏_1股"].sum() / max(1, len(g))), 2),
            "avg_month_ret": round(mret, 3),
            "annual_ret": round(((1 + mret / 100) ** 12 - 1) * 100, 2),
            "simple_annual": round(mret * 12, 2),
            "annual_irr": round(((1 + mret / 100) ** 12 - 1) * 100, 2),
            "peak_capital_1": round(float(g["月内峰值占用_1股"].max()), 2),
            "peak_date": str(g.loc[g["月内峰值占用_1股"].idxmax(), "月份"]) if len(g) else "",
            "avg_positions": round(float(g["平均在持仓位数"].mean()), 2),
            "win_months": int((valid["当月盈亏_1股"] > 0).sum()),
            "valid_months": int(len(valid)),
        },
    }


def simulate_rules(df):
    paths = [f"d{i}" for i in range(1, 31)]
    P = df[paths].to_numpy(float) / 100.0      # 百分比 → 小数

    def run(tp=None, sl=None):
        rets, holds, tps, sls, exps = [], [], 0, 0, 0
        for row in P:
            r, h, kind = None, None, "exp"
            for k, v in enumerate(row, 1):
                if not np.isfinite(v):
                    break
                if sl is not None and v <= -sl:
                    r, h, kind = -sl, k, "sl"
                    break
                if tp is not None and v >= tp:
                    r, h, kind = tp, k, "tp"
                    break
            if r is None:
                valid = row[np.isfinite(row)]
                if len(valid) == 0:
                    continue
                r, h, kind = float(valid[-1]), int(len(valid)), "exp"
            rets.append(r); holds.append(h)
            if kind == "tp":
                tps += 1
            elif kind == "sl":
                sls += 1
            else:
                exps += 1
        n = len(rets)
        if n == 0:
            return None
        rets = np.array(rets) * 100.0          # 回报还原成百分比
        return {"平均收益%": round(float(rets.mean()), 2),
                "中位%": round(float(np.median(rets)), 2),
                "胜率%": round(float((rets > 0).mean() * 100), 1),
                "平均持有日": round(float(np.mean(holds)), 1),
                "止盈占比%": round(tps / n * 100, 1),
                "止损占比%": round(sls / n * 100, 1),
                "到期%": round(exps / n * 100, 1)}

    out = []
    base = run()
    if not base:
        return []
    out.append({"规则": "基线: 持满 30 日", **base})
    if run(0.08, 0.15):
        out.append({"规则": "清仓标准: +8% 止盈 / -15% 止损 / 30日到期", **run(0.08, 0.15)})
    for sl in (0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
        r = run(None, sl)
        if r:
            out.append({"规则": f"固定止损 -{int(sl*100)}%", **r})
    mg = df["max_gain"].dropna()
    for pct in (10, 20):
        if len(mg):
            qv = float(np.nanpercentile(mg, pct))
            if qv <= 0:
                continue
            r = run(qv / 100.0, None)
            if r:
                out.append({"规则": f"止盈 = p{pct} (+{qv:.2f}%)", **r})
    return out


def risk_block(cur, col):
    """从净值曲线算年化 / 波动 / 夏普(rf=0) / 最大回撤 / 卡玛。"""
    if cur is None or col not in cur.columns:
        return None
    eq = pd.to_numeric(cur[col], errors="coerce").dropna()
    if len(eq) < 60:
        return None
    r = eq.pct_change().dropna()
    vol_d = float(r.std())
    ann_vol = vol_d * np.sqrt(252)
    years = len(eq) / 252.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else 0.0
    sharpe = (r.mean() * 252 - 0.02) / ann_vol if ann_vol else float("nan")   # 无风险利率 2%
    peak = eq.cummax()
    dd = (eq / peak - 1).min()
    calmar = cagr / abs(dd) if dd else float("nan")
    return {"cagr": round(cagr * 100, 2), "vol": round(ann_vol * 100, 2),
            "sharpe": round(float(sharpe), 2), "maxdd": round(float(dd) * 100, 2),
            "calmar": round(float(calmar), 2), "days": int(len(eq))}


def path_block(df):
    q = []
    for p in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        q.append({"分位": f"{p}%",
                  "最大涨幅%": round(float(np.nanpercentile(df["max_gain"], p)), 2),
                  "最大跌幅%": round(float(np.nanpercentile(df["max_dd"], p)), 2)})
    return {"q": q, "rules": simulate_rules(df)}


def main():
    d = mdirs("A股", create=True)
    cal = sorted(pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"), dtype={"date": str})
                 .query("horizon == 1")["date"].unique())
    trades = load_trades(d)
    cur = None
    fp_cur = os.path.join(d.output, "资金曲线.csv")
    if os.path.exists(fp_cur):
        cur = pd.read_csv(fp_cur, index_col=0)
    payload = {}
    for k, df in trades.items():
        payload[k] = {
            "risk": risk_block(cur, k),
            "capital": capital_block(df, cal),
            "dist": {"gain": dist_block(df["max_gain"]), "dd": dist_block(df["max_dd"])},
            "path": path_block(df),
            "n": int(len(df)),
        }
        _rr = pd.to_numeric(df.get("exit_ret"), errors="coerce").dropna()
        if len(_rr) > 50:
            _tpy = len(_rr) / 21.7
            payload[k]["trade_sharpe"] = round(float(_rr.mean() / _rr.std() * np.sqrt(_tpy)), 2)
            payload[k]["trades_per_year"] = int(_tpy)
        _r = payload[k]["risk"] or {}
        print(k, "笔数", len(df), "月均占用", payload[k]["capital"]["overall"]["avg_month_capital_1"],
              "夏普", _r.get("sharpe"), "年化", _r.get("cagr"))
    # V3 组合（A+B）的净值风险，单独放一条，给风险表用
    payload["V3"] = {"risk": risk_block(cur, "V3"), "n": 0}
    p = os.path.join(d.base, "dashboard", "data", "strategy_stats.js")
    with io.open(p, "w", encoding="utf-8") as f:
        f.write("window.__STRATSTATS=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print("->", p)


if __name__ == "__main__":
    main()
