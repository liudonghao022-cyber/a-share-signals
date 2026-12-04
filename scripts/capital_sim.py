# -*- coding: utf-8 -*-
"""按金额买入的资金模拟：初始本金、每笔固定金额或按净值比例，逐日盯市算净值。

规则
----
- 初始本金 100,000 元
- 每笔预算 = 固定金额（--per）或 上一日净值 × 比例（--pct，优先）
- 股数 = floor(预算 / 建仓价)，现金不足预算就跳过该信号（记录跳过数）
- 平仓时按 股数 × 建仓价 × (1+退出收益率) 回款
- 净值为逐日盯市：现金 + Σ 在持仓位市值（用每日收盘路径 d1..d30）

用法:
  python scripts/capital_sim.py                 # 默认 净值 2.5%
  python scripts/capital_sim.py --per 4000      # 固定金额
  python scripts/capital_sim.py --pct 0.03      # 净值 3%
输出: output/资金模拟.csv、output/资金曲线.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402


def load_calendar(d):
    cal = pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"), dtype={"date": str})
    return sorted(cal[cal["horizon"] == 1]["date"].unique())


def load_strategy(d, name):
    """返回 DataFrame: code, date, entry_date, entry, exit_ret, exit_day, d1..d30"""
    if name == "D2":
        fp = os.path.join(d.output, "MA60缠绕", "signals_d2.csv")
        s = pd.read_csv(fp, dtype={"code": str})
        s["date"] = s["date"].astype(str)
        s["entry_date"] = s["entry_date"].astype(str)
    elif name == "D1":
        fp = os.path.join(d.output, "MA60策略", "signals_d1.csv")
        s = pd.read_csv(fp, dtype={"code": str})
        s["date"] = s["date"].astype(str)
        s["entry_date"] = s["entry_date"].astype(str)
    elif name == "K6":
        p = os.path.join(d.output, "早晨之星", "signals_k6.csv")
        k = pd.read_csv(p, dtype={"code": str})
        k["date"] = k["date"].astype(str)
        k["entry_date"] = k["entry_date"].astype(str)
        k["pattern"] = "早晨之星"
        s = k
    else:
        s = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
        s["date"] = s["date"].astype(str)
        s["entry_date"] = s["entry_date"].astype(str)
        ex = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
        ex["date"] = ex["date"].astype(str)
        s = s.merge(ex[["code", "date", "exit_ret", "exit_day", "exit_way"]],
                    on=["code", "date"], how="left")
        path = pd.read_csv(os.path.join(d.output, "持仓路径.csv"), dtype={"code": str})
        path["date"] = path["date"].astype(str)
        s = s.merge(path[["code", "date"] + [f"d{i}" for i in range(1, 31)]],
                    on=["code", "date"], how="left")
        if name == "K7":
            s = s[s["pattern"].astype(str).str.contains("突破回踩")].copy()
        elif name == "K3":
            s = s[s["pattern"].astype(str).str.contains("红三兵")].copy()
    s = s.dropna(subset=["entry", "exit_ret", "exit_day"]).copy()
    s["entry"] = pd.to_numeric(s["entry"], errors="coerce")
    s["exit_day"] = s["exit_day"].astype(int)
    return s.sort_values(["entry_date", "code"]).reset_index(drop=True)


def simulate2(df, cal, init=100000.0, per=2500.0, pct=0.0):
    pos = {x: i for i, x in enumerate(cal)}
    n = len(cal)
    by_day = {}
    for r in df.itertuples():
        i = pos.get(r.entry_date)
        if i is None:
            continue
        by_day.setdefault(i, []).append(r)

    cash = init
    opens = []
    last_eq = init
    eq = np.zeros(n, dtype=float)
    used = np.zeros(n, dtype=float)
    skipped = 0
    n_taken = 0

    for t in range(n):
        keep = []
        for o in opens:
            if o["xi"] <= t:
                cash += o["shares"] * o["entry"] * (1 + o["xret"] / 100.0)
            else:
                keep.append(o)
        opens = keep
        for r in by_day.get(t, []):
            budget = max(1.0, last_eq * pct) if pct > 0 else per
            if cash < budget:
                skipped += 1
                continue
            shares = int(budget // r.entry)
            if shares <= 0:
                skipped += 1
                continue
            cost = shares * r.entry
            cash -= cost
            xi = min(t + int(r.exit_day), n - 1)
            path = np.array([getattr(r, f"d{k}", np.nan) for k in range(1, 31)], dtype=float)
            opens.append({"t0": t, "xi": xi, "shares": shares, "entry": r.entry,
                          "xret": float(r.exit_ret), "path": path, "cost": cost})
            n_taken += 1
        val = 0.0
        cst = 0.0
        for o in opens:
            k = min(t - o["t0"], 29)
            d = o["path"][k] if k >= 0 else 0.0
            if not np.isfinite(d):
                d = 0.0
            val += o["shares"] * o["entry"] * (1 + d / 100.0)
            cst += o["cost"]
        eq[t] = cash + val
        used[t] = cst
        last_eq = eq[t]

    dd_peak = np.maximum.accumulate(eq)
    dd = (eq / dd_peak - 1) * 100
    years = n / 252.0
    total = eq[-1] / init - 1
    cagr = (eq[-1] / init) ** (1 / years) - 1 if eq[-1] > 0 else -1
    return {
        "笔数": n_taken, "跳过": skipped,
        "期末权益": eq[-1], "总收益率%": total * 100, "年化%": cagr * 100,
        "最大回撤%": dd.min(), "平均占用": used.mean(), "峰值占用": used.max(),
        # 口径：持仓成本 / 当期净值（不是 / 初始本金，否则净值翻几倍后会出现 >100% 的假象）
        "平均占用率%": float((used / np.maximum(eq, 1.0)).mean() * 100),
        "峰值占用率%": float((used / np.maximum(eq, 1.0)).max() * 100),
    }, eq, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=float, default=100000.0)
    ap.add_argument("--per", type=float, default=4000.0)
    ap.add_argument("--pct", type=float, default=0.025, help="按净值比例下单，如 0.025")
    a = ap.parse_args()
    d = mdirs("A股", create=True)
    cal = load_calendar(d)
    mode = f"净值的 {a.pct*100:g}%" if a.pct > 0 else f"固定 ${a.per:,.0f}"
    print(f"本金 {a.init:,.0f}　{mode}　交易日 {len(cal)}", flush=True)

    dfs = {n: load_strategy(d, n) for n in ("V3", "K3", "K7", "K6")}
    dfs["ALL"] = pd.concat([dfs["V3"], dfs["K7"], dfs["K6"]], ignore_index=True) \
        .drop_duplicates(["code", "date"]).sort_values(["entry_date", "code"]).reset_index(drop=True)

    rows, curves = [], {}
    for name in ("V3", "K3", "K7", "K6", "ALL"):
        m, eq, used = simulate2(dfs[name], cal, a.init, a.per, a.pct)
        m["策略"] = name
        m["模式"] = mode
        rows.append(m)
        curves[name] = eq

    out = pd.DataFrame(rows)[["策略", "模式", "笔数", "跳过", "期末权益", "总收益率%", "年化%",
                              "最大回撤%", "平均占用", "峰值占用", "平均占用率%"]]
    out.to_csv(os.path.join(d.output, "资金模拟.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(curves, index=cal).to_csv(os.path.join(d.output, "资金曲线.csv"),
                                           encoding="utf-8-sig")
    print(f"\n=== 资金模拟（本金 {a.init:,.0f}，{mode}）===")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
