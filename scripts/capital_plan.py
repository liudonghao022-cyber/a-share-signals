# -*- coding: utf-8 -*-
"""按策略分别做资金模拟：每条策略独立 10 万本金，单笔金额由其信号频率决定。

单笔金额推导：
    月均信号数 N = 信号数 / 月数
    平均持有天数 D（清仓标准下的实际持有）
    平均并发持仓 C = N × D / 21          （21 = 每月交易日）
    单笔金额 = 本金 / C                  （让资金大致铺满），取整到 100

用法: python scripts/capital_plan.py
输出: output/资金模拟.csv、output/资金曲线.csv、dashboard/data/capsim.js
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("cs", os.path.join(BASE, "scripts", "capital_sim.py"))
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

from lib.paths import mdirs  # noqa: E402

INIT = 100000.0
MIN_SLOTS = 3      # 最少同时持仓数（防止单票满仓）
MAX_SLOTS = 40     # 最多同时持仓数（防止过度分散）


def main():
    d = mdirs("A股", create=True)
    cal = cs.load_calendar(d)
    months = len(cal) / 21.0

    rows, curves, meta = [], {}, {}
    for name in ("V3", "K7", "K6", "D1", "D2"):
        df = cs.load_strategy(d, name)
        n = len(df)
        n_month = n / months
        hold = float(df["exit_day"].mean())
        conc = max(1.0, n_month * hold / 21.0)
        slots = round(max(MIN_SLOTS, min(conc, MAX_SLOTS)), 2)  # 至少留 3 个仓位，避免单票满仓
        per0 = round(INIT / slots / 100.0) * 100.0
        pct = 1.0 / slots                      # 每笔 = 当前净值 × (1/槽位) → 复利
        m, eq, used = cs.simulate2(df, cal, INIT, 0.0, pct)
        m["策略"] = name
        m["模式"] = f"净值 {pct*100:.1f}%/笔（起始 ${per0:,.0f}）"
        m["信号数"] = n
        m["月均信号"] = round(n_month, 1)
        m["平均持有日"] = round(hold, 1)
        m["平均并发"] = round(conc, 1)
        m["仓位槽位"] = round(slots, 1)
        m["单笔金额"] = per0
        m["每笔占净值%"] = round(pct * 100, 2)
        rows.append(m)
        curves[name] = eq
        meta[name] = {"per": per0, "pct": round(pct * 100, 2), "n_month": round(n_month, 1), "hold": round(hold, 1),
                      "conc": round(conc, 1), "n": n}
        print(f"{name}: 信号 {n} → 月均 {n_month:.1f} 次, 持有 {hold:.1f} 天, "
              f"并发 {conc:.1f} → 槽位 {slots:.1f}, 每笔 = 净值的 {pct*100:.1f}%（起始 ${per0:,.0f}）", flush=True)

    out = pd.DataFrame(rows)[["策略", "模式", "信号数", "月均信号", "平均持有日", "平均并发", "仓位槽位", "每笔占净值%",
                              "单笔金额", "笔数", "跳过", "期末权益", "总收益率%", "年化%",
                              "最大回撤%", "平均占用率%"]].round(2)
    out.to_csv(os.path.join(d.output, "资金模拟.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(curves, index=cal).to_csv(os.path.join(d.output, "资金曲线.csv"),
                                           encoding="utf-8-sig")
    print("\n=== 按策略分开做资金模拟（各自 10 万本金）===")
    print(out.to_string(index=False))

    # 给看板
    import io, json
    step = 3
    idx = list(range(0, len(cal), step))
    if idx[-1] != len(cal) - 1:          # 关键：最后一天必须保留，否则终点 ≠ 期末权益
        idx.append(len(cal) - 1)
    payload = {
        "init": INIT,
        "dates": [cal[i] for i in idx],
        "series": {k: [round(float(v[i]), 1) for i in idx] for k, v in curves.items()},
        "table": out.to_dict(orient="records"),
        "meta": meta,
    }
    p = os.path.join(d.base, "dashboard", "data", "capsim.js")
    with io.open(p, "w", encoding="utf-8") as f:
        f.write("window.__CAPSIM=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
