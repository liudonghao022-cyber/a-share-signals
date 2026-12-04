# -*- coding: utf-8 -*-
"""每日维度统计：信号数分布、每日胜率/收益分布、按当日信号数分档。

全部函数只吃 signals.csv 的原始列（r1..r_now），不改口径，
保证与 report_market.py 的总体统计同一份数据。
"""
import numpy as np
import pandas as pd

HORIZONS = [1, 3, 5, 7, 15, 30]
HNAME = {1: "1日", 3: "3日", 5: "5日", 7: "7日", 15: "15日", 30: "30日"}

# 每日信号数分桶（左开右闭，1 单独一档）
COUNT_BINS = [0, 1, 2, 3, 5, 10, 20, 50, 10 ** 9]
COUNT_LABELS = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50", ">50"]


def _num(df, cols):
    d = df.copy()
    for c in cols:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def daily_detail(df, horizons=HORIZONS):
    """每个交易日一行：信号数 + 各持有期平均收益 / 胜率 / 最好最差。"""
    d = _num(df, [f"r{h}" for h in horizons] + [f"rc{h}" for h in horizons])
    d["date"] = d["date"].astype(str)
    g = d.groupby("date", sort=True)
    out = pd.DataFrame(index=g.size().index)
    out.index.name = "信号日"
    out["信号数"] = g.size()
    for h in horizons:
        gg = d.groupby("date")[f"r{h}"]
        name = HNAME[h]
        out[f"{name}平均收益%"] = gg.mean().round(2)
        # 胜率只统计有前瞻数据的样本（样本尾部不满 N 日的不算负）
        out[f"{name}胜率%"] = gg.apply(
            lambda s: float((s.dropna() > 0).mean() * 100) if s.notna().any() else np.nan
        ).round(1)
        out[f"{name}最好%"] = gg.max().round(2)
        out[f"{name}最差%"] = gg.min().round(2)
    # 当日信号数多，才看得出“拥挤日”
    tops = d.sort_values(["date", "score"], ascending=[True, False])
    out["最高分"] = tops.groupby("date")["score"].first()
    out["等权1日超额%"] = _excess(d, 1)
    return out.reset_index()


def _excess(d, h):
    """当日信号 r{h} 均值 - 同日全市场个股前瞻中位数（benchmark_forward 若已并入则直接用）。"""
    if f"e{h}" not in d.columns:
        return np.nan
    return d.groupby("date")[f"e{h}"].mean().round(2)


def count_distribution(detail):
    """每日信号数的整体分布（数值统计 + 分桶）。"""
    n = detail["信号数"].astype(int)
    q = n.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    summary = pd.DataFrame([{
        "交易日数": int(len(n)), "信号总数": int(n.sum()),
        "平均每日信号数": round(n.mean(), 2), "中位数": int(q[0.5]),
        "最少": int(n.min()), "最多": int(n.max()),
        "P5": int(q[0.05]), "P25": int(q[0.25]), "P75": int(q[0.75]), "P95": int(q[0.95]),
        "标准差": round(n.std(), 2),
        "≤3个的天数": int((n <= 3).sum()),
        "≤3个的占比%": round((n <= 3).mean() * 100, 1),
    }])
    buckets = pd.cut(n, bins=COUNT_BINS, labels=COUNT_LABELS)
    b = buckets.value_counts().reindex(COUNT_LABELS).fillna(0).astype(int)
    dist = pd.DataFrame({"每日信号数": COUNT_LABELS, "天数": b.values})
    dist["天数占比%"] = (dist["天数"] / len(n) * 100).round(1)
    dist["信号数合计"] = [
        int(n[buckets == lab].sum()) for lab in COUNT_LABELS
    ]
    dist["信号数占比%"] = (dist["信号数合计"] / n.sum() * 100).round(1)
    return summary, dist


def per_day_distribution(detail, horizons=HORIZONS):
    """把“每天的胜率”“每天的平均收益”当成一个样本，看它们的分布。"""
    rows = []
    for h in horizons:
        name = HNAME[h]
        m = pd.to_numeric(detail[f"{name}平均收益%"], errors="coerce").dropna()
        w = pd.to_numeric(detail[f"{name}胜率%"], errors="coerce").dropna()
        if m.empty:
            continue
        rows.append({
            "持有期": name, "有效天数": int(len(m)),
            "日均收益_均值%": round(m.mean(), 3),
            "日均收益_中位%": round(m.median(), 3),
            "日均收益_P5%": round(m.quantile(0.05), 2),
            "日均收益_P95%": round(m.quantile(0.95), 2),
            "收益为正的天数占比%": round((m > 0).mean() * 100, 1),
            "每日胜率_均值%": round(w.mean(), 1),
            "每日胜率_中位%": round(w.median(), 1),
            "胜率≥50%的天数占比%": round((w >= 50).mean() * 100, 1),
            "胜率≥60%的天数占比%": round((w >= 60).mean() * 100, 1),
        })
    return pd.DataFrame(rows)


def bucket_table(df, horizons=(1, 5, 30)):
    """按“当日信号数”分档，看个股层面的收益/胜率是否随拥挤度变化。"""
    d = _num(df, [f"r{h}" for h in horizons])
    d["date"] = d["date"].astype(str)
    d["当日信号数档"] = pd.cut(
        d.groupby("date")["code"].transform("size"),
        bins=COUNT_BINS, labels=COUNT_LABELS)
    rows = []
    for lab in COUNT_LABELS:
        sub = d[d["当日信号数档"] == lab]
        if sub.empty:
            continue
        row = {"当日信号数": lab, "个股数": int(len(sub))}
        for h in horizons:
            s = sub[f"r{h}"]
            row[f"{HNAME[h]}平均%"] = round(s.mean(), 2)
            row[f"{HNAME[h]}胜率%"] = round((s > 0).mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def crowding(df, top=10):
    """信号最拥挤的若干个交易日。"""
    d = _num(df, ["r5", "r30", "score"])
    d["date"] = d["date"].astype(str)
    g = d.groupby("date")
    t = pd.DataFrame({
        "信号数": g.size(),
        "5日平均%": g["r5"].mean().round(2),
        "30日平均%": g["r30"].mean().round(2),
        "30日胜率%": (g["r30"].apply(lambda s: float((s.dropna() > 0).mean() * 100))).round(1),
    }).sort_values("信号数", ascending=False).head(top)
    return t.reset_index().rename(columns={"date": "信号日"})


SCORE_BINS = [0, 70, 75, 80, 85, 90, 100]
SCORE_LABELS = ["≤70", "71-75", "76-80", "81-85", "86-90", "91-100"]


def score_table(df):
    """总分是否真的有区分度（产品按分数排序取前5，这里检验分数->收益是否单调）。"""
    d = _num(df, ["score", "r5", "r30", "e30"])
    d["总分档"] = pd.cut(d["score"], bins=SCORE_BINS, labels=SCORE_LABELS)
    rows = []
    for lab in SCORE_LABELS:
        sub = d[d["总分档"] == lab]
        if sub.empty:
            continue
        rows.append({
            "总分档": lab, "信号数": int(len(sub)),
            "5日平均%": round(sub["r5"].mean(), 2),
            "30日平均%": round(sub["r30"].mean(), 2),
            "30日胜率%": round((sub["r30"].dropna() > 0).mean() * 100, 1),
            "超额30日均值%": round(sub["e30"].mean(), 2) if "e30" in sub else np.nan,
        })
    return pd.DataFrame(rows)


def pattern_table(df):
    """哪种触发形态更有效（取组合里的第一个形态标签）。"""
    d = _num(df, ["r5", "r30", "e30"])
    d["形态"] = d["pattern"].fillna("-").astype(str).str.split("/").str[0]
    rows = []
    for lab, sub in d.groupby("形态"):
        rows.append({
            "形态": lab, "信号数": int(len(sub)),
            "5日平均%": round(sub["r5"].mean(), 2),
            "30日平均%": round(sub["r30"].mean(), 2),
            "30日胜率%": round((sub["r30"].dropna() > 0).mean() * 100, 1),
            "超额30日均值%": round(sub["e30"].mean(), 2) if "e30" in sub else np.nan,
        })
    return pd.DataFrame(rows).sort_values("信号数", ascending=False)
