# -*- coding: utf-8 -*-
"""单市场报告：<市场>/output/ 下的 Excel + CSV + Markdown

用法: python scripts/report_market.py --market A股|美股
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

HORIZONS = [1, 3, 5, 7, 15, 30]
HNAME = {1: "1日", 3: "3日", 5: "5日", 7: "7日", 15: "15日", 30: "30日", "now": "至今"}
TOP_N, MIN_SCORE = 5, 60


def attach_bench(df, path):
    if not os.path.exists(path):
        return df
    b = pd.read_csv(path, dtype={"date": str})
    bm = {(r["date"], int(r["horizon"])): r["median"] for _, r in b.iterrows()}
    df = df.copy()
    for h in HORIZONS:
        df[f"b{h}"] = [bm.get((d, h), np.nan) for d in df["date"]]
        df[f"e{h}"] = (pd.to_numeric(df[f"r{h}"], errors="coerce") - df[f"b{h}"]).round(2)
    df["b_now"] = [bm.get((d, 0), np.nan) for d in df["date"]]
    df["e_now"] = (pd.to_numeric(df["r_now"], errors="coerce") - df["b_now"]).round(2)
    return df


def rank_top(df):
    d = df[df["score"] >= MIN_SCORE].copy()
    d = d.sort_values(["date", "score", "vr"], ascending=[True, False, True])
    d["rank"] = d.groupby("date").cumcount() + 1
    return d[d["rank"] <= TOP_N]


def stats(df, label):
    rows, total = [], len(df)
    for h in HORIZONS + ["now"]:
        col = "r_now" if h == "now" else f"r{h}"
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        row = {"分组": label, "持有期": HNAME[h], "样本数": len(s), "缺失": total - len(s),
               "平均收益%": round(s.mean(), 2), "中位数%": round(s.median(), 2),
               "胜率%": round((s > 0).mean() * 100, 1),
               "最大%": round(s.max(), 2), "最小%": round(s.min(), 2),
               "标准差%": round(s.std(), 2)}
        ec = "e_now" if h == "now" else f"e{h}"
        if ec in df.columns:
            e = pd.to_numeric(df[ec], errors="coerce").dropna()
            row["超额中位数%"] = round(e.median(), 2)
            row["超额胜率%"] = round((e > 0).mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_entry(df):
    rows = []
    for h in [5, 30]:
        a = pd.to_numeric(df[f"r{h}"], errors="coerce").dropna()
        b = pd.to_numeric(df[f"rc{h}"], errors="coerce").dropna()
        rows.append({"持有期": f"{h}日", "样本数": len(b),
                     "信号日收盘建仓 平均%": round(b.mean(), 2),
                     "收盘建仓 胜率%": round((b > 0).mean() * 100, 1),
                     "次日开盘建仓 平均%": round(a.mean(), 2),
                     "次日开盘 胜率%": round((a > 0).mean() * 100, 1),
                     "T+1 差异pp": round(a.mean() - b.mean(), 2)})
    return pd.DataFrame(rows)


def profile_table():
    from lib.profiles import PROFILE

    def fmt(attr, v):
        if attr == "min_price":
            return "不限" if not v else f"{v:g}"
        if attr == "min_adv":
            return "不单独卡" if not v else f"{v/1e4:.0f} 万"
        if attr in ("min_float_cap", "max_float_cap"):
            return "不限" if not v else f"{v:g} 亿"
        if attr in ("big_yang_pct", "pierce_body_pct", "dist_ma60_max", "gain60_max", "gap_skip"):
            return f"{v*100:g}%"
        if attr == "cooldown_days":
            return "不设冷却" if not v else f"事件后 {v} 日"
        if attr == "entry":
            return "次日开盘（T+1）" if v == "next_open" else "信号日收盘"
        if attr == "exclude_st":
            return "是" if v else "否"
        if attr == "limit_skip":
            return "放弃" if v else "不适用"
        if attr == "min_bars":
            return f"{v} 根"
        return f"{v:g}" if isinstance(v, float) else str(v)

    fields = [("股价下限", "min_price"), ("20日日均成交额", "min_adv"),
              ("流通市值下限", "min_float_cap"), ("流通市值上限", "max_float_cap"),
              ("剔除 ST/退市整理", "exclude_st"), ("上市最少 K 线", "min_bars"),
              ("大阳线基础阈值", "big_yang_pct"), ("大阳线 ATR 倍率（取大）", "big_yang_atr_mult"),
              ("一阳穿多线实体要求", "pierce_body_pct"),
              ("量比下限", "vol_ratio_lo"), ("量比上限", "vol_ratio_hi"),
              ("距 MA60 上限", "dist_ma60_max"), ("60 日涨幅过热线", "gain60_max"),
              ("财报/事件冷却", "cooldown_days"), ("入场口径", "entry"),
              ("次日高开放弃线", "gap_skip"), ("次日一字板", "limit_skip")]
    rows = [{"参数": label, "A股": fmt(a, getattr(PROFILE, a))} for label, a in fields]
    return pd.DataFrame(rows)


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        cells = ["" if isinstance(r[c], float) and np.isnan(r[c]) else str(r[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="A股", choices=["A股"])
    args = ap.parse_args()
    mk = args.market
    d = mdirs(mk, create=True)

    df = pd.read_csv(d.signals, dtype={"code": str, "symbol": str})
    df["date"] = df["date"].astype(str)
    df = attach_bench(df, d.benchmark)
    top = rank_top(df)
    print(f"[{mk}] 信号 {len(df)}，前5股单 {len(top)}")

    rename = {"date": "信号日", "entry_date": "建仓日", "market": "市场", "rank": "当日排名",
              "code": "代码", "name": "名称", "board": "板块", "score": "总分", "pattern": "形态",
              "close": "信号日收盘", "entry": "建仓价(次日开盘)", "pct": "当日涨幅%", "vr": "量比",
              "atr20": "ATR20%", "adv20": "20日均额(万,本币)", "dist_ma60": "距MA60%",
              "gain60": "60日涨幅%", "gap_next": "次日跳空%",
              "r1": "1日%", "r3": "3日%", "r5": "5日%", "r7": "7日%", "r15": "15日%",
              "r30": "30日%", "r_now": "至今%", "max30": "30日内最大涨%", "min30": "30日内最大跌%",
              "hold_days": "至今持有交易日", "e5": "超额5日%", "e30": "超额30日%", "e_now": "超额至今%"}
    keep = ["date", "entry_date", "market", "rank", "code", "name", "board", "score", "pattern",
            "close", "entry", "pct", "vr", "atr20", "adv20", "dist_ma60", "gain60", "gap_next",
            "r1", "r3", "r5", "r7", "r15", "r30", "r_now", "max30", "min30", "hold_days",
            "e5", "e30", "e_now"]
    top_out = top[keep].rename(columns=rename)
    all_out = df[[c for c in keep if c != "rank"]].rename(columns=rename)

    st_all = stats(df, "全部信号")
    st_top = stats(top, "每日前5")
    cmp_entry = compare_entry(df)
    prof = profile_table()

    daily = (top.groupby("date").agg(入选数=("code", "size"),
                                     代码=("code", lambda s: " ".join(s)),
                                     平均分=("score", "mean")).reset_index())
    daily["平均分"] = daily["平均分"].round(1)
    daily.columns = ["日期", "入选数", "代码", "平均分"]

    y = df.copy()
    y["年份"] = y["date"].str[:4]
    year = (y.groupby("年份").agg(**{
        "信号数": ("code", "size"), "平均5日": ("r5", "mean"), "平均30日": ("r30", "mean"),
        "30日胜率": ("r30", lambda s: (pd.to_numeric(s, errors="coerce") > 0).mean() * 100),
        "超额30日中位": ("e30", "median")}).reset_index())
    year.columns = ["年份", "信号数", "平均5日%", "平均30日%", "30日胜率%", "超额30日中位%"]
    for c in ["平均5日%", "平均30日%", "30日胜率%", "超额30日中位%"]:
        year[c] = year[c].round(2)

    idx_path = os.path.join(d.output, "市场基准.csv")
    bench = pd.read_csv(idx_path) if os.path.exists(idx_path) else None
    uni_year = None
    uyp = os.path.join(d.output, "universe_by_year.csv")
    if os.path.exists(uyp):
        uni_year = pd.read_csv(uyp, dtype=str)

    recent_dates = sorted(top_out["信号日"].unique())[-20:]
    recent = top_out[top_out["信号日"].isin(recent_dates)]

    excel = os.path.join(d.output, "回测结果.xlsx")
    with pd.ExcelWriter(excel, engine="openpyxl") as w:
        top_out.to_excel(w, sheet_name="每日股单(前5)", index=False)
        recent.to_excel(w, sheet_name="最近20日股单", index=False)
        all_out.to_excel(w, sheet_name="全部信号", index=False)
        daily.to_excel(w, sheet_name="每日汇总", index=False)
        st_all.to_excel(w, sheet_name="收益统计-全部信号", index=False)
        st_top.to_excel(w, sheet_name="收益统计-每日前5", index=False)
        cmp_entry.to_excel(w, sheet_name="口径对比(T+1)", index=False)
        year.to_excel(w, sheet_name="按年统计", index=False)
        if uni_year is not None:
            uni_year.to_excel(w, sheet_name="年度股票数", index=False)
        if bench is not None:
            bench.to_excel(w, sheet_name="市场基准", index=False)
        prof.to_excel(w, sheet_name="市场参数档", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                cells = list(col)[:400]
                width = max((len(str(c.value)) for c in cells if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, width * 1.5), 26)
            ws.freeze_panes = "A2"
    top_out.to_csv(os.path.join(d.output, "每日股单_前5.csv"), index=False, encoding="utf-8-sig")
    all_out.to_csv(os.path.join(d.output, "全部信号.csv"), index=False, encoding="utf-8-sig")
    print(f"Excel -> {excel}")

    lines = [f"# {mk} 选股条件回测报告\n",
             f"- 信号区间：{df['date'].min()} ~ {df['date'].max()}",
             f"- 全部信号 {len(df)} 条；每日前5股单 {len(top)} 条",
             "- 建仓价 = **信号日次日开盘价**（T+1 口径），次日高开>3% 放弃、次日一字板放弃\n"]
    if bench is not None:
        lines += ["## 〇、同期市场基准\n", md_table(bench), ""]
    if uni_year is not None:
        lines += ["## 〇之二、年度有效股票数（幸存者偏差诊断）\n", md_table(uni_year), ""]
    lines += ["## 一、收益统计（全部信号）\n", md_table(st_all), "",
              "## 二、收益统计（每日前5）\n", md_table(st_top), "",
              "## 三、口径对比：信号日收盘 vs 次日开盘\n", md_table(cmp_entry), "",
              "## 四、按年统计\n", md_table(year), "",
              "## 五、A股 参数档\n", md_table(prof)]
    with open(os.path.join(d.output, "回测报告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Markdown -> {os.path.join(d.output, '回测报告.md')}")


if __name__ == "__main__":
    main()
