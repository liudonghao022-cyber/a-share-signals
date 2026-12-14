# -*- coding: utf-8 -*-
"""资金占用集中度：钱到底压在哪、那里赚不赚。

和 concentration.py 的区别
--------------------------
concentration.py 看的是「信号条数」和「等权基准贡献」——回答"市场涨幅集中在哪"。
本脚本看的是「资金占用」——回答"我的钱压在哪"：

    资金占用额 = 单笔预算 × 持有天数   （元·天）
    资金加权收益 = Σ(占用 × 单笔收益) / Σ占用

这是时间加权收益率（TWR）的逐笔近似：持有 30 天的重仓股，权重就是持有 5 天的 6 倍。
账户年化 ≈ 这个数（差异来自槽位复用与净值增长），可用来交叉验证。

输出: output/资金集中度_按股票.csv / _按分组.csv / 资金集中度_摘要.txt
用法: python scripts/capital_concentration.py [组合信号文件 默认 高胜率组合_信号_atr.csv]
"""
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "高胜率组合_信号_atr.csv"
START = "2021-12-08"
BUDGET = 5000.0   # 单笔 5% × ¥100,000


def hhi(share):
    s = np.asarray([x for x in share if np.isfinite(x)], dtype=float)
    if not len(s) or s.sum() <= 0:
        return np.nan
    s = s / s.sum()
    return float((s ** 2).sum() * 10000)


def main():
    d = mdirs("A股")
    p = os.path.join(d.output, SRC)
    if not os.path.exists(p):
        print(f"找不到 {p}")
        return
    t = pd.read_csv(p, dtype={"code": str})
    t["entry_date"] = t["entry_date"].astype(str)
    t = t[t["entry_date"] >= START].copy()
    ret_col = "net_ret" if "net_ret" in t.columns else "exit_ret"
    t["ret"] = t[ret_col].astype(float)
    t["hold"] = t["exit_day"].astype(float).clip(lower=1)
    t["occ"] = BUDGET * t["hold"]                 # 元·天
    t["pnl"] = BUDGET * t["ret"] / 100.0          # 元（近似，忽略复利）
    if "src" not in t.columns:
        t["src"] = t["策略"] if "策略" in t.columns else "组合"

    occ_tot = t["occ"].sum()
    pnl_tot = t["pnl"].sum()
    twr = pnl_tot / occ_tot * 244 * 100            # 年化（占用按元·天，244 交易日/年）
    years = len(sorted({x[:4] for x in t["entry_date"]})) or 1
    print(f"{SRC}  笔数 {len(t):,}  区间 {t['entry_date'].min()} ~ {t['entry_date'].max()}", flush=True)
    print(f"资金占用合计 {occ_tot/1e8:.2f} 亿元·天  盈亏合计 {pnl_tot/1e4:+.1f} 万元", flush=True)

    # ---------- 按股票 ----------
    g = t.groupby("code").agg(笔数=("ret", "size"), 占用=("occ", "sum"), 盈亏=("pnl", "sum"),
                              持有=("hold", "sum"), 均收益=("ret", "mean"))
    g["占用占比%"] = (g["占用"] / occ_tot * 100).round(2)
    g["占用收益率%"] = (g["盈亏"] / g["占用"] * 100 * 244).round(2)   # 年化
    g["单笔均收益%"] = g["均收益"].round(3)
    g = g.drop(columns=["均收益"]).sort_values("占用", ascending=False)
    g.reset_index().to_csv(os.path.join(d.output, "资金集中度_按股票.csv"), index=False, encoding="utf-8-sig")

    uni = pd.read_csv(d.universe, dtype=str)
    fc = pd.read_csv(os.path.join(d.data, "float_cap.csv"), dtype={"ticker": str})
    fc["ticker"] = fc["ticker"].str.zfill(6)
    cap = dict(zip(fc["ticker"], fc["nmc_wan"] * 1e4))   # 流通市值（元）
    code6 = t["code"].str.split(".").str[0]
    t["cap"] = code6.map(cap)
    t["capbin"] = pd.cut(t["cap"], [0, 3e9, 1e10, 3e10, 1e11, 1e13],
                         labels=["<30亿", "30-100亿", "100-300亿", "300-1000亿", ">1000亿"])

    lines = []
    lines.append("=" * 78)
    lines.append(f"资金占用集中度：{SRC}")
    lines.append("=" * 78)
    lines.append(f"区间 {t['entry_date'].min()} ~ {t['entry_date'].max()}  笔数 {len(t):,}  "
                 f"单笔预算 ¥{BUDGET:,.0f}")
    lines.append(f"资金占用合计 {occ_tot/1e8:,.2f} 亿元·天   盈亏 {pnl_tot/1e4:+,.1f} 万元")
    lines.append(f"资金加权年化收益（占用口径）= {twr:+.2f}%   ← 可与账户年化对照")
    lines.append("")
    lines.append(f"按股票 HHI = {hhi(g['占用']):.0f}（完全均匀 = {10000/len(g):.1f}，"
                 f"全市场 {len(uni)} 只 → {10000/len(uni):.1f}）")
    for pct, lab in ((0.01, "top1%"), (0.05, "top5%"), (0.10, "top10%"), (0.20, "top20%")):
        k = max(1, int(len(g) * pct))
        lines.append(f"  {lab:<7}股票 {k:>4} 只 → 占用 {g['占用'].head(k).sum()/occ_tot*100:>5.1f}%  "
                     f"盈亏 {g['盈亏'].head(k).sum()/pnl_tot*100 if pnl_tot else 0:>6.1f}%")
    lines.append("")
    lines.append("资金占用 top20（钱压得最久的 20 只）：")
    show = g.head(20).copy()
    show["占用"] = (show["占用"] / 1e8).round(3)
    show["盈亏"] = (show["盈亏"] / 1e4).round(1)
    show.rename(columns={"占用": "占用(亿元·天)", "盈亏": "盈亏(万元)"}, inplace=True)
    lines.append(show.to_string())

    # ---------- 按分组 ----------
    def group_stat(key, title):
        gg = t.groupby(key, observed=False).agg(笔数=("ret", "size"), 占用=("occ", "sum"),
                                                盈亏=("pnl", "sum"), 均收益=("ret", "mean"))
        gg["占用%"] = (gg["占用"] / occ_tot * 100).round(1)
        gg["年化收益%"] = (gg["盈亏"] / gg["占用"] * 100 * 244).round(2)
        gg["单笔均%"] = gg["均收益"].round(3)
        gg = gg.drop(columns=["均收益"]).sort_values("占用", ascending=False)
        out = gg.copy()
        out["占用"] = (out["占用"] / 1e8).round(2)
        out["盈亏"] = (out["盈亏"] / 1e4).round(1)
        lines.append("")
        lines.append(f"—— {title} ——")
        lines.append(out.rename(columns={"占用": "占用(亿元·天)", "盈亏": "盈亏(万元)"}).to_string())
        return gg

    lines.append("")
    lines.append("=" * 78)
    lines.append("二、钱压在哪个区域最多（资金占用口径）")
    lines.append("=" * 78)
    by_src = group_stat("src", "按信号来源")
    by_cap = group_stat("capbin", "按流通市值档")
    t["价位"] = pd.cut(t["entry"].astype(float), [0, 5, 10, 20, 50, 100, 1e9],
                       labels=["<5元", "5-10", "10-20", "20-50", "50-100", ">100元"])
    by_px = group_stat("价位", "按买入价位")
    by_yr = group_stat(t["entry_date"].str[:4], "按年度")

    # ---------- 结论：高占用低收益 ----------
    lines.append("")
    lines.append("=" * 78)
    lines.append("三、占用与收益是否匹配（找「占着钱不赚钱」的区域）")
    lines.append("=" * 78)
    for name, gg in (("信号来源", by_src), ("市值档", by_cap), ("价位", by_px), ("年度", by_yr)):
        if not len(gg):
            continue
        med_occ = gg["占用%"].median()
        med_ret = gg["年化收益%"].median()
        bad = gg[(gg["占用%"] >= med_occ) & (gg["年化收益%"] < med_ret)]
        good = gg[(gg["占用%"] >= med_occ) & (gg["年化收益%"] >= med_ret)]
        lines.append(f"{name}：占用高于中位但收益低于中位 → "
                     f"{('、'.join(str(i) for i in bad.index) if len(bad) else '无')}")
        lines.append(f"{'':{len(name)}}  占用高且收益高 → "
                     f"{('、'.join(str(i) for i in good.index) if len(good) else '无')}")

    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    with io.open(os.path.join(d.output, "资金集中度_摘要.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    pd.concat([by_src.assign(维度="信号来源"), by_cap.assign(维度="市值档"),
               by_px.assign(维度="价位"), by_yr.assign(维度="年度")]).to_csv(
        os.path.join(d.output, "资金集中度_按分组.csv"), encoding="utf-8-sig")
    print("\n已写出 output/资金集中度_摘要.txt / _按股票.csv / _按分组.csv", flush=True)


if __name__ == "__main__":
    main()
