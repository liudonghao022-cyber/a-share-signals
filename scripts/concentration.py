# -*- coding: utf-8 -*-
"""集中度分析：收益/信号到底集中在哪个区域。

回答两个问题：
1) 等权基准的涨幅是「少数妖股拉的」还是「全面普涨」——按股票/日期/板块/价位拆 HHI 与 topN 占比。
2) D2 的 14 万条信号覆盖了多少只股票——如果接近全市场，它就不是选股策略，而是 β 复制器。

用法: python scripts/concentration.py [起始日 默认 2021-12-08]
输出: output/集中度_基准.csv / 集中度_策略信号.csv / 集中度_摘要.txt
"""
import glob
import gzip
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

START = sys.argv[1] if len(sys.argv) > 1 else "2021-12-08"


def hhi(share):
    """HHI：份额平方和 × 10000。10000=完全垄断，越小越分散。"""
    s = np.asarray(share, dtype=float)
    s = s[np.isfinite(s)]
    if not len(s) or s.sum() <= 0:
        return np.nan
    s = s / s.sum()
    return float((s ** 2).sum() * 10000)


def topn(share, pct):
    s = np.sort(np.asarray([x for x in share if np.isfinite(x)]))[::-1]
    if not len(s) or s.sum() <= 0:
        return np.nan
    k = max(1, int(len(s) * pct))
    return float(s[:k].sum() / s.sum() * 100)


def main():
    d = mdirs("A股")
    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    meta = univ.set_index("symbol")[["name", "board"]].to_dict("index")
    syms = [s for s in univ["symbol"].tolist() if s.strip()]
    files = [(s, os.path.join(d.bars, s + ".csv.gz")) for s in syms]
    files = [(s, p) for s, p in files if os.path.exists(p)]
    print(f"universe {len(syms)} / bars 命中 {len(files)}", flush=True)

    out = []
    for s, p in files:
        try:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                df = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close", "adjclose"])
        except Exception:  # noqa: BLE001
            continue
        df["date"] = df["date"].astype(str)
        df["adjclose"] = df["adjclose"].fillna(df["close"]).astype(float)
        if (df["adjclose"] <= 0).any():
            continue
        r = df["adjclose"].pct_change()
        if r.abs().max() > 5:
            continue
        g = pd.DataFrame({"date": df["date"], "code": s, "ret": r.values * 100,
                          "close": df["close"].values})
        g = g[g["date"] >= START]
        if len(g) < 30:
            continue
        out.append(g)

    t = pd.concat(out, ignore_index=True)
    t = t[t["ret"].notna()]
    print(f"个股-日 {len(t):,} 条 / {t.code.nunique()} 只 / {t.date.nunique()} 天", flush=True)

    # ---------- 1) 基准：按股票 ----------
    # 等权指数日收益 = 当日全市场 ret 的均值；单股贡献 = ret_i / n_t，累加 ≈ 累计涨幅
    cnt = t.groupby("date")["ret"].transform("size")
    t["contrib"] = t["ret"] / cnt
    per_stock = t.groupby("code")["contrib"].sum().sort_values(ascending=False)
    per_stock.name = "累计贡献%"
    per_stock = per_stock.reset_index()
    per_stock["名称"] = per_stock["code"].map(lambda x: meta.get(x, {}).get("name", ""))
    per_stock["板块"] = per_stock["code"].map(lambda x: meta.get(x, {}).get("board", ""))

    lines = []
    lines.append("=" * 70)
    lines.append("一、等权基准的收益集中度（按股票）")
    lines.append("=" * 70)
    total = per_stock["累计贡献%"].sum()
    lines.append(f"区间 {START} ~ {t.date.max()}  股票 {len(per_stock)} 只  累计等权涨幅 {total:+.1f}%")
    pos = per_stock[per_stock["累计贡献%"] > 0]
    lines.append(f"正贡献股票 {len(pos)} 只（{len(pos)/len(per_stock)*100:.1f}%），负贡献 {len(per_stock)-len(pos)} 只")
    lines.append("")
    lines.append(f"{'集中度':<14}{'股票数':>8}{'占总涨幅':>10}{'占正贡献':>10}")
    for pct, lab in ((0.01, "top 1%"), (0.05, "top 5%"), (0.10, "top 10%"),
                     (0.20, "top 20%"), (0.50, "top 50%")):
        k = max(1, int(len(per_stock) * pct))
        lines.append(f"{lab:<14}{k:>8}{per_stock['累计贡献%'].head(k).sum()/total*100:>9.1f}%"
                     f"{per_stock['累计贡献%'].head(k).sum()/pos['累计贡献%'].sum()*100:>9.1f}%")
    lines.append("")
    lines.append(f"HHI = {hhi(per_stock['累计贡献%']):.0f}   （10000=全靠一只，"
                 f"{10000/len(per_stock):.1f}=完全均匀）")
    lines.append(f"贡献 top20 股票合计占涨幅 {per_stock['累计贡献%'].head(20).sum()/total*100:.1f}%")
    lines.append("")
    lines.append("top 20 贡献股：")
    lines.append(per_stock.head(20).to_string(index=False))

    per_stock.to_csv(os.path.join(d.output, "集中度_基准_按股票.csv"), index=False, encoding="utf-8-sig")

    # ---------- 2) 基准：按日期 ----------
    per_day = t.groupby("date")["ret"].mean().rename("等权日收益").reset_index()
    per_day["累计"] = (1 + per_day["等权日收益"] / 100).cumprod() * 100 - 100
    per_day = per_day.sort_values("等权日收益", ascending=False)
    lines.append("")
    lines.append("=" * 70)
    lines.append("二、等权基准的收益集中度（按时间）")
    lines.append("=" * 70)
    lines.append(f"最好的 20 天（单日等权涨幅）：")
    lines.append(per_day.head(20)[["date", "等权日收益"]].round(2).to_string(index=False))
    pd_ = t.groupby("date")["ret"].mean()
    lines.append("")
    lines.append(f"单日涨幅 top10 合计 {pd_.nlargest(10).sum():+.1f}pp，"
                 f"占累计 {total:+.1f}% 的 {pd_.nlargest(10).sum()/total*100:.0f}%")
    lines.append(f"单日跌幅 bottom10 合计 {pd_.nsmallest(10).sum():+.1f}pp")
    # 月份
    t["ym"] = t["date"].str[:7]
    per_m = t.groupby("ym")["ret"].mean()
    per_m = ((1 + per_m / 100).groupby(per_m.index).prod() - 1) * 100
    lines.append("")
    lines.append("最好的 8 个月：")
    lines.append(per_m.nlargest(8).round(2).to_string())
    per_m.rename("月收益").reset_index().to_csv(os.path.join(d.output, "集中度_基准_按月.csv"),
                                            index=False, encoding="utf-8-sig")

    # ---------- 3) 基准：板块 / 价位 ----------
    lines.append("")
    lines.append("=" * 70)
    lines.append("三、等权基准的收益集中度（板块 / 价位）")
    lines.append("=" * 70)
    t["板"] = t["code"].map(lambda x: meta.get(x, {}).get("board", "?"))
    bd = t.groupby("板").agg(股票=("code", "nunique"), 贡献=("contrib", "sum"))
    bd["占总涨幅%"] = (bd["贡献"] / total * 100).round(1)
    lines.append(bd.sort_values("贡献", ascending=False).round(1).to_string())
    lines.append("")
    first = t.groupby("code")["close"].first()
    t["价位"] = t["code"].map(pd.cut(first, [0, 5, 10, 20, 50, 100, 1e9],
                                     labels=["<5元", "5-10", "10-20", "20-50", "50-100", ">100元"]))
    pr = t.groupby("价位", observed=False).agg(股票=("code", "nunique"), 贡献=("contrib", "sum"))
    pr["占总涨幅%"] = (pr["贡献"] / total * 100).round(1)
    lines.append(pr.round(1).to_string())

    # ---------- 4) D2 与各策略的信号集中度 ----------
    lines.append("")
    lines.append("=" * 70)
    lines.append("四、策略信号集中度：覆盖多少只股票")
    lines.append("=" * 70)
    specs = [("D2 缠绕", "MA60缠绕/signals_d2.csv"),
             ("D1 回踩", "MA60策略/signals_d1.csv"),
             ("K6 星线", "早晨之星/signals_k6.csv"),
             ("V3 路径A", "signals_v3.csv"),
             ("每日精选", "每日精选_模型_信号.csv"),
             ("弱市反弹", "弱市反弹_信号.csv"),
             ("流动性扫荡", "流动性扫荡_信号.csv"),
             ("组合 R8", "高胜率组合_信号.csv")]
    uni = t.code.nunique()
    rows = []
    lines.append(f"{'策略':<12}{'条数':>9}{'覆盖股票':>9}{'覆盖率':>8}{'只/年':>7}"
                 f"{'信号HHI':>9}{'top1%股票占比':>13}")
    for name, fp in specs:
        p = os.path.join(d.output, fp)
        if not os.path.exists(p):
            continue
        s = pd.read_csv(p, dtype={"code": str}, usecols=["code", "date"])
        s = s[s["date"] >= START]
        if not len(s):
            continue
        vc = s.groupby("code").size()
        yrs = len(t.date.unique()) / 244.0
        k1 = max(1, int(len(vc) * 0.01))
        lines.append(f"{name:<12}{len(s):>9,}{len(vc):>9}{len(vc)/uni*100:>7.1f}%"
                     f"{len(s)/len(vc)/yrs:>7.1f}{hhi(vc):>9.0f}{vc.nlargest(k1).sum()/len(s)*100:>12.1f}%")
        rows.append(dict(策略=name, 条数=len(s), 覆盖股票=len(vc), 全市场=uni,
                         覆盖率=round(len(vc) / uni * 100, 1), 信号HHI=round(hhi(vc)),
                         top1pct占比=round(float(vc.nlargest(k1).sum() / len(s) * 100), 1)))
    pd.DataFrame(rows).to_csv(os.path.join(d.output, "集中度_策略信号.csv"),
                              index=False, encoding="utf-8-sig")

    lines.append("")
    lines.append(f"（全市场参照：{uni} 只；HHI 完全均匀 = {10000/uni:.1f}）")

    txt = "\n".join(lines)
    print(txt)
    with io.open(os.path.join(d.output, "集中度_摘要.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n已写出 output/集中度_摘要.txt / 集中度_基准_按股票.csv / 集中度_基准_按月.csv / 集中度_策略信号.csv")


if __name__ == "__main__":
    main()
