# -*- coding: utf-8 -*-
"""全量报告：股单 / Excel / Markdown / 图表索引。

用法: python scripts/build_all_reports.py
输出:
  output/每日股单_V3.csv、每日股单_全部策略.csv
  output/回测结果.xlsx（总览/分年/出场/资金/基准/参数/规则实验）
  output/回测报告.md
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

TOP_N, MIN_SCORE = 5, 60


def load_v3(d):
    s = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    e = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
    for x in (s, e):
        x["date"] = x["date"].astype(str)
    s = s.merge(e[["code", "date", "exit_ret", "exit_day", "exit_way"]], on=["code", "date"], how="left")
    s["k7"] = s["pattern"].fillna("").str.contains("突破回踩")
    return s


def load_d1(d):
    p = os.path.join(d.output, "MA60策略", "signals_d1.csv")
    if not os.path.exists(p):
        return None
    x = pd.read_csv(p, dtype={"code": str})
    x["date"] = x["date"].astype(str)
    return x


def load_k6(d):
    p = os.path.join(d.output, "早晨之星", "signals_k6.csv")
    if not os.path.exists(p):
        return None
    x = pd.read_csv(p, dtype={"code": str})
    x["date"] = x["date"].astype(str)
    return x


def stat_row(name, df, ret_col="exit_ret"):
    r = pd.to_numeric(df[ret_col], errors="coerce")
    r30 = pd.to_numeric(df.get("r30"), errors="coerce")
    return {"策略": name, "信号": len(df), "股票": df["code"].nunique(),
            "清仓胜率%": round((r > 0).mean() * 100, 1), "清仓均值%": round(r.mean(), 2),
            "清仓中位%": round(r.median(), 2),
            "30日均值%": round(r30.mean(), 2) if r30 is not None else np.nan,
            "30日胜率%": round((r30 > 0).mean() * 100, 1) if r30 is not None else np.nan,
            "平均持有日": round(pd.to_numeric(df["exit_day"], errors="coerce").mean(), 1)}


def main():
    d = mdirs("A股", create=True)
    p = profiles.get("A股-V3")
    v3 = load_v3(d)
    a = v3[~v3["k7"]]
    b = v3[v3["k7"]]
    d1 = load_d1(d)
    k6 = load_k6(d)

    # ---------- 股单 ----------
    v3["_r"] = pd.to_numeric(v3["score"], errors="coerce")
    top = v3[v3["_r"] >= MIN_SCORE].sort_values(["date", "_r", "vr"], ascending=[True, False, True])
    top["排名"] = top.groupby("date").cumcount() + 1
    top5 = top[top["排名"] <= TOP_N].copy()
    cols = ["date", "排名", "code", "name", "score", "pattern", "close", "entry", "vr", "atr20",
            "dist_ma60", "gain60", "exit_way", "exit_ret"]
    v3ord = top5[[c for c in cols if c in top5.columns]].rename(columns={
        "date": "信号日", "code": "代码", "name": "名称", "score": "总分", "pattern": "形态",
        "close": "收盘", "entry": "建仓价", "vr": "量比", "atr20": "ATR20%",
        "dist_ma60": "距MA60%", "gain60": "60日涨幅%", "exit_way": "退出", "exit_ret": "收益%"})
    # 分策略股单由 build_picks.py 产出到 output/股单/，这里不再重复写

    # 当日清单（全策略）
    latest = v3["date"].max()
    today = []
    for nm, df in (("A 多头突破", a), ("B K7 回踩", b), ("D1 MA60 回踩", d1), ("C 早晨之星", k6)):
        if df is None or df.empty:
            continue
        cur = df[df["date"] == latest]
        if cur.empty:
            continue
        cur = cur.sort_values("score" if "score" in cur.columns else "code", ascending=False).head(TOP_N)
        for _, r in cur.iterrows():
            today.append({"信号日": latest, "策略": nm,
                          "代码": str(r.get("code", "")).split(".")[0],
                          "名称": r.get("name", ""), "总分": r.get("score", np.nan),
                          "收盘": r.get("close", np.nan)})
    # 最新一日合并清单同样由 build_picks.py 产出

    # ---------- 总览 ----------
    rows = [stat_row("A 多头突破", a), stat_row("B K7 箱体回踩", b),
            stat_row("V3 合计（A+B）", v3)]
    if d1 is not None:
        rows.append(stat_row("D1 MA60 突破回踩", d1))
    if k6 is not None:
        rows.append(stat_row("C 早晨之星", k6))
    overview = pd.DataFrame(rows)

    # ---------- 分年 ----------
    def by_year(df, label):
        x = df.copy()
        x["年"] = x["date"].str[:4]
        g = x.groupby("年").agg(信号=("code", "size"),
                                清仓胜率=("exit_ret", lambda s: round((s > 0).mean() * 100, 1)),
                                清仓均值=("exit_ret", lambda s: round(s.mean(), 2)),
                                三十日均值=("r30", lambda s: round(pd.to_numeric(s, errors="coerce").mean(), 2))).reset_index()
        g.insert(0, "策略", label)
        return g

    years = pd.concat([by_year(v3, "V3"), by_year(d1, "D1")] if d1 is not None else [by_year(v3, "V3")])

    # ---------- 出场分布 ----------
    dist = v3.groupby("exit_way").agg(笔数=("exit_ret", "size"),
                                      平均收益=("exit_ret", "mean")).reset_index()
    dist["占比%"] = (dist["笔数"] / len(v3) * 100).round(1)
    dist["平均收益"] = dist["平均收益"].round(2)
    dist.columns = ["退出方式", "笔数", "平均收益%", "占比%"]

    # ---------- 资金 / 基准 / 参数 ----------
    daily = pd.read_csv(os.path.join(d.output, "资金占用_日度.csv"), dtype={"date": str})
    monthly = pd.read_csv(os.path.join(d.output, "资金占用_月度.csv"), dtype={"月份": str})
    total = monthly["当月盈亏_1股"].sum()
    cap_avg = daily["占用本金_1股"].mean()
    mret = total / len(monthly) / cap_avg
    cap = pd.DataFrame([
        ("月均在持本金", f"{cap_avg:,.0f} 元"),
        ("月均盈亏", f"{total/len(monthly):+,.2f} 元"),
        ("月均收益率", f"{mret*100:+.3f}%"),
        ("年化（复利）", f"{((1+mret)**12-1)*100:+.2f}%"),
        ("峰值占用", f"{daily['占用本金_1股'].max():,.0f} 元"),
        ("平均同时在持", f"{daily['在持仓位数'].mean():.2f} 只"),
    ], columns=["指标", "值"])

    bench = pd.read_csv(os.path.join(d.output, "基准对比.csv")) if os.path.exists(
        os.path.join(d.output, "基准对比.csv")) else None
    sim = pd.read_csv(os.path.join(d.output, "资金模拟.csv")) if os.path.exists(
        os.path.join(d.output, "资金模拟.csv")) else None

    param = pd.DataFrame([
        ("参数档", p.name), ("股价区间", f"{p.min_price:g}~{p.max_price:g}"),
        ("ADV20", f"≥{p.min_adv:,.0f}"), ("ATR20 上限", f"{p.atr_max:.0%}"),
        ("换手率上限", f"{p.max_turnover:.0%}"), ("距MA60", f"≤{p.dist_ma60_max:.0%}"),
        ("60日涨幅", f"≤{p.gain60_max:.0%}"), ("量比", f"{p.vol_ratio_lo}~{p.vol_ratio_hi}"),
        ("清仓", f"+{p.take_profit:.0%} / -{p.stop_loss:.0%} / {p.max_hold}日"),
        ("MA200 过滤", "开" if p.use_market_ma else "关"),
        ("K6 关闭条款", ",".join(p.k6_drop) or "-"),
    ], columns=["参数", "取值"])

    lab_v3 = os.path.join(d.output, "规则实验", "v3.csv")
    lab_d1 = os.path.join(d.output, "规则实验", "d1.csv")

    excel = os.path.join(d.output, "回测结果.xlsx")
    with pd.ExcelWriter(excel, engine="openpyxl") as w:
        overview.to_excel(w, sheet_name="总览", index=False)
        years.to_excel(w, sheet_name="分年", index=False)
        dist.to_excel(w, sheet_name="出场分布", index=False)
        v3ord.to_excel(w, sheet_name="每日股单V3", index=False)
        cap.to_excel(w, sheet_name="资金", index=False)
        monthly.to_excel(w, sheet_name="资金_月度", index=False)
        if bench is not None:
            bench.to_excel(w, sheet_name="基准对比", index=False)
        if sim is not None:
            sim.to_excel(w, sheet_name="净值模拟", index=False)
        param.to_excel(w, sheet_name="参数", index=False)
        for f, name in ((lab_v3, "规则实验V3"), (lab_d1, "规则实验D1")):
            if os.path.exists(f):
                pd.read_csv(f).to_excel(w, sheet_name=name, index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                cells = list(col)[:300]
                width = max((len(str(c.value)) for c in cells if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width * 1.4), 34)
            ws.freeze_panes = "A2"

    # ---------- Markdown ----------
    def md(df):
        cols = list(df.columns)
        out = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df.iterrows():
            out.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    lines = ["# A股 四策略 回测报告\n",
             f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}",
             f"- 信号区间：{v3['date'].min()} ~ {v3['date'].max()}",
             f"- 参数档：{p.name}（换手率 ≤{p.max_turnover:.0%}；MA200 过滤{'开' if p.use_market_ma else '关'}）\n",
             "## 一、四策略总览\n", md(overview), "",
             "## 二、分年表现\n", md(years.tail(24)), "",
             "## 三、出场分布（V3）\n", md(dist), "",
             "## 四、资金（1 股口径）\n", md(cap), ""]
    if bench is not None:
        lines += ["## 五、基准对比\n", md(bench), ""]
    lines += ["## 六、参数\n", md(param), "",
              "## 七、图表\n", "- `output/图表/资金曲线.svg`", "- `output/图表/基准对比.svg`",
              "- `output/图表/收益分布.svg`", "- `output/图表/图表.html`", "",
              "## 八、股单\n",
              "- `output/股单/股单_A多头突破.csv`（总分≥60，每日前 5）",
              "- `output/股单/股单_K7箱体回踩.csv`", "- `output/股单/股单_K6早晨之星.csv`",
              "- `output/股单/股单_D1_MA60回踩.csv`", "- `output/股单/股单_最新一日_全策略.csv`"]
    with open(os.path.join(d.output, "回测报告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"总览：{len(overview)} 行 · 股单 {len(v3ord)} 条 · Excel {excel}")
    print(overview.to_string(index=False))


if __name__ == "__main__":
    main()
