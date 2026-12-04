# -*- coding: utf-8 -*-
"""止盈档位对比：+5% / +8% / +10%（止损与到期规则不变，看收益与资金效率）。

用法: python scripts/tp_compare.py
输出: output/止盈档位对比.csv、output/止盈档位对比_分策略.csv
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

TP_LIST = [5.0, 8.0, 10.0]
SL = -15.0          # 路径A 固定止损
MAXD = 30


def load_ps():
    spec = importlib.util.spec_from_file_location(
        "ps", os.path.join(BASE, "scripts", "path_stats.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def money_stats(sig, rets, days, cal, pos):
    """1 股口径：月均在持本金、月均盈亏、年化（复利）。"""
    df = pd.DataFrame({"entry_date": sig["entry_date"].astype(str).values,
                       "entry": sig["entry"].astype(float).values,
                       "ret": rets, "days": days})
    n = len(cal)
    diff = np.zeros(n + 1)
    pnl = np.zeros(n)
    for r in df.itertuples():
        i = pos.get(r.entry_date)
        if i is None:
            continue
        j = min(i + max(1, int(r.days)), n - 1)
        diff[i] += r.entry
        diff[min(i + max(1, int(r.days)), n)] -= r.entry
        pnl[j] += r.entry * r.ret / 100
    cap = np.cumsum(diff)[:n]
    m = pd.DataFrame({"date": cal, "cap": cap, "pnl": pnl})
    m["月份"] = m["date"].str[:7]
    g = m.groupby("月份").agg(avg_cap=("cap", "mean"), pnl=("pnl", "sum"))
    g = g[g["avg_cap"] >= 100]          # 本金过小的月份不计收益率
    total = float(pnl.sum())
    avg_cap = float(g["avg_cap"].mean())
    months = len(g)
    ret = total / months / avg_cap * 100 if avg_cap else np.nan
    return {"月均在持本金": round(avg_cap, 0), "月均盈亏": round(total / months, 2),
            "月均收益率%": round(ret, 3), "年化%": round(((1 + ret / 100) ** 12 - 1) * 100, 2)}


def main():
    ps = load_ps()
    ps.COMBO = "max"
    d = mdirs("A股", create=True)
    sig = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    sig["date"] = sig["date"].astype(str)
    sig["entry_date"] = sig["entry_date"].astype(str)
    sig["is_k7"] = sig["pattern"].fillna("").str.contains("突破回踩")

    print(f"信号 {len(sig)} 条，重算持仓路径 ……", flush=True)
    p, paths = ps.build_paths(d, sig)
    print(f"路径 {len(paths)} 条")

    cal = sorted(pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"),
                             dtype={"date": str}).query("horizon == 1")["date"].unique())
    pos = {x: i for i, x in enumerate(cal)}
    # 路径顺序与 p 一致，p 与 sig 的 (code,date) 一一对应
    key = p[["code", "date"]].copy()
    key["date"] = key["date"].astype(str)
    merged = key.merge(sig[["code", "date", "is_k7"]], on=["code", "date"], how="left")
    is_k7 = merged["is_k7"].fillna(False).to_numpy(bool)
    # 对齐到 sig 的顺序（build_paths 按 code 分组生成，p 的行序即 paths 序）
    sig_by_key = sig.set_index(["code", "date"])
    order = [sig_by_key.index.get_loc((c, dd)) for c, dd in zip(key["code"], key["date"])]
    sig_ordered = sig.iloc[order].reset_index(drop=True)

    # 净值模拟器（本金 10 万、每笔 = 净值 × 2.5%）
    spec = importlib.util.spec_from_file_location(
        "cs", os.path.join(BASE, "scripts", "capital_sim.py"))
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    dcols = [c for c in p.columns if c.startswith("d") and c[1:].isdigit()]

    rows, rows_split = [], []
    for tp in TP_LIST:
        r, w, dy = ps.simulate(paths, tp, SL)
        s = ps.summarize(f"+{tp:g}% 止盈 / -15% 或结构止损 / 30日", r, w, dy)
        s.update(money_stats(sig_ordered, r, dy, cal, pos))
        sim = p[["entry_date", "entry"] + dcols].copy()
        sim["entry_date"] = sim["entry_date"].astype(str)
        sim["exit_ret"] = r
        sim["exit_day"] = dy
        m, _eq, _used = cs.simulate2(sim, cal, 100000.0, 0.0, 0.025)
        s["净值年化%"] = round(m.get("年化%", np.nan), 2)
        s["净值最大回撤%"] = round(m.get("最大回撤%", np.nan), 2)
        s["净值期末"] = round(m.get("期末权益", np.nan), 0)
        rows.append(s)
        for tag, mask in (("路径A", ~is_k7), ("K7", is_k7)):
            rr, ww, dd = r[mask], w[mask], dy[mask]
            q = ps.summarize(f"{tag} +{tp:g}%", rr, ww, dd)
            q["策略"] = tag
            q["止盈%"] = tp
            rows_split.append(q)

    cmp = pd.DataFrame(rows)[["规则", "样本", "胜率%", "平均收益%", "中位%", "平均持有日",
                              "止盈占比%", "止损占比%", "到期占比%",
                              "月均在持本金", "月均盈亏", "月均收益率%", "年化%",
                              "净值期末", "净值年化%", "净值最大回撤%"]]
    print("\n=== 止盈档位对比（同一批信号）===")
    print(cmp.to_string(index=False))
    cmp.to_csv(os.path.join(d.output, "止盈档位对比.csv"), index=False, encoding="utf-8-sig")

    sp = pd.DataFrame(rows_split)[["策略", "止盈%", "样本", "胜率%", "平均收益%", "中位%",
                                   "平均持有日", "止盈占比%", "止损占比%", "到期占比%"]]
    sp = sp.rename(columns={"止盈%": "止盈档"})
    print("\n=== 分策略 ===")
    print(sp.to_string(index=False))
    sp.to_csv(os.path.join(d.output, "止盈档位对比_分策略.csv"), index=False, encoding="utf-8-sig")

    # 出场方式明细（按止盈档）
    print("\n=== 出场分布 ===")
    for tp in TP_LIST:
        r, w, dy = ps.simulate(paths, tp, SL)
        vc = pd.Series(w).value_counts()
        parts = [f"{k} {v}" for k, v in vc.items()]
        print(f"+{tp:g}%: " + " · ".join(parts))


if __name__ == "__main__":
    main()
