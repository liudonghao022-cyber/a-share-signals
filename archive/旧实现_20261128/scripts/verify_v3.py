# -*- coding: utf-8 -*-
"""单票单日复核：把 V3 七层判定逐条打出来，核对回测里的那条信号。

用法: python scripts/verify_v3.py 600519 2024-09-24
      python scripts/verify_v3.py 600519 2024-09-24 --all
"""
import argparse
import gzip
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine, profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

P = profiles.get("A股", "v3")


def mark(b):
    return "✔" if bool(b) else "✘"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("date")
    ap.add_argument("--all", action="store_true", help="同时打印未通过的检查")
    args = ap.parse_args()

    d = mdirs("A股", create=True)
    u = pd.read_csv(d.universe, dtype=str)
    row = u[u["ticker"] == args.ticker]
    if row.empty:
        raise SystemExit(f"universe 里找不到 {args.ticker}")
    sym = row.iloc[0]["symbol"]
    name = row.iloc[0]["name"]

    path = os.path.join(d.bars, sym + ".csv.gz")
    df = pd.read_csv(gzip.open(path, "rt", encoding="utf-8"))
    dd = engine.build(df, P)
    hit = dd.index[dd["date"] == args.date]
    if len(hit) == 0:
        raise SystemExit(f"{sym} 没有 {args.date} 这根K线")
    i = int(hit[0])
    r = dd.iloc[i]
    j = i + 1
    print(f"== {name} {sym} {args.date} ==")
    print(f"收盘 {r['raw']:.3f} | 复权C {r['C']:.3f} | 涨幅 {r['pct']*100:+.2f}% | 量比 {r['vr']:.2f}")

    checks = [
        ("第1层 上市≥60根", r["bar_no"] >= P.min_bars, f"bar_no={r['bar_no']}"),
        ("第1层 有成交", r["V"] > 0, f"V={r['V']:.0f}"),
        ("第1层 非一字涨停", not bool(r["yizi"]), ""),
        ("第1层 非过热(60日涨幅≤40%)", not bool(r["overheat"]), f"gain60={r['gain60']*100:.1f}%"),
        ("第1层 排除项 E1~E5", not bool(r["excluded"]),
         " ".join(f"E{k}={'Y' if r[f'E{k}'] else 'n'}" for k in range(1, 6))),
        ("第1层 事件冷却(None)", not bool(r["recent_shock"]), ""),
        ("第2层 股价 3~1000", P.min_price <= r["raw"] <= P.max_price, f"{r['raw']:.2f} 元"),
        ("第2层 ADV20≥2000万", r["adv20"] >= P.min_adv, f"{r['adv20']/1e4:,.0f} 万元"),
        ("第2层 ATR20≤4%", r["atr20"] <= P.atr20_max, f"{r['atr20']*100:.2f}%"),
        ("第2层 距MA60≤10%", r["T4"], f"{r['C']/r['MA60']*100-100:+.2f}%"),
        ("T1 站上均线", r["T1"], f"MA20={r['MA20']:.2f} MA60={r['MA60']:.2f}"),
        ("T2 均线不向下", r["T2"], ""),
        ("T3 多头排列", r["T3"], f"MA5={r['MA5']:.2f} MA10={r['MA10']:.2f} MA20={r['MA20']:.2f} MA60={r['MA60']:.2f}"),
        ("T4 不追高", r["T4"], ""),
        ("M1 DIF>DEA 且 >-0.05", r["M1"], f"DIF={r['DIF']:.3f} DEA={r['DEA']:.3f}"),
        ("M2 红柱放大", r["M2"], f"MCD={r['MCD']:.3f}"),
        ("M3 DIF 上翘", r["M3"], ""),
        (f"V1 量比 {P.vol_ratio_lo}~{P.vol_ratio_hi}", r["V1"], f"VR={r['vr']:.2f}"),
        ("K1 大阳线", r["K1"], f"th=max({P.big_yang_pct:.0%},1.5×{r['atr20']*100:.2f}%)"),
        ("K2 看涨吞没", r["K2"], ""),
        ("K3 红三兵", r["K3"], ""),
        ("K4 一阳穿多线", r["K4"], ""),
        ("K7 箱体突破回踩", r["K7"], ""),
    ]
    for label, ok, extra in checks:
        if ok or args.all:
            print(f"  {mark(ok)} {label}  {extra}")

    pathA = (r["T1"] and r["T2"] and r["T3"] and r["T4"] and r["M1"] and r["M2"] and r["M3"]
             and r["V1"] and (r["K1"] or r["K2"] or r["K3"] or r["K4"]))
    pathB = bool(r["T1"]) and bool(r["T4"]) and bool(r["K7"])
    print(f"\n路径A(多头突破)={mark(pathA)}  路径B(箱体回踩)={mark(pathB)}  "
          f"总分={int(r['score'])}（趋势{r['s_trend']}/动能{r['s_mom']}/形态{r['s_shape']}/量能{r['s_vol']}）")

    if j < len(dd):
        e = dd.iloc[j]
        gap = e["O"] / r["C"] - 1
        print(f"次日 {e['date']}：开盘 {e['open']:.3f}（复权 {e['O']:.3f}） 高开 {gap*100:+.2f}%"
              f" → {'放弃(高开>3%)' if gap >= P.gap_skip else '可入场' if e['V'] > 0 else '停牌'}")
        if gap < P.gap_skip and e["V"] > 0:
            O, C, H, L = dd["O"].values, dd["C"].values, dd["H"].values, dd["L"].values
            exit_i, ret, kind = engine._exit_sim(O, C, H, L, j, len(dd), P)
            print(f"清仓：{kind} 于 {dd['date'].iloc[exit_i]}（持有 {exit_i-j+1} 日），收益 {ret:+.2f}%")


if __name__ == "__main__":
    main()
