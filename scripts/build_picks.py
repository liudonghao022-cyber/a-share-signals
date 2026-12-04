# -*- coding: utf-8 -*-
"""按策略出「选股清单」：A / K7 / K6 / D1 各自一份，外加最新一日的合并清单。

排名口径：
  A / K7 / D1 —— 总分 ≥ 60，按总分降序、量比升序，每日取前 5
  K6        —— 无总分，全部输出（它本身每天只有 1 条左右）

输出: output/股单/*.csv
"""
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

TOP_N, MIN_SCORE = 5, 60
COLS = ["信号日", "排名", "代码", "名称", "总分", "形态", "收盘", "建仓价",
        "量比", "ATR20%", "距MA60%", "60日涨幅%", "退出", "收益%"]


def prep(df, score_col="score"):
    d = df.copy()
    d["信号日"] = d["date"].astype(str)
    d["代码"] = d["code"].astype(str).str.split(".").str[0]
    d["名称"] = d.get("name", "")
    d["总分"] = pd.to_numeric(d.get(score_col), errors="coerce")
    d["形态"] = d.get("pattern", "")
    d["收盘"] = pd.to_numeric(d.get("close"), errors="coerce")
    d["建仓价"] = pd.to_numeric(d.get("entry"), errors="coerce")
    d["量比"] = pd.to_numeric(d.get("vr"), errors="coerce")
    d["ATR20%"] = pd.to_numeric(d.get("atr20"), errors="coerce")
    d["距MA60%"] = pd.to_numeric(d.get("dist_ma60"), errors="coerce")
    d["60日涨幅%"] = pd.to_numeric(d.get("gain60"), errors="coerce")
    d["退出"] = d.get("exit_way", "")
    d["收益%"] = pd.to_numeric(d.get("exit_ret"), errors="coerce")
    return d


def ranked(d, use_score=True):
    if use_score:
        d = d[d["总分"] >= MIN_SCORE].copy()
        d = d.sort_values(["信号日", "总分", "量比"], ascending=[True, False, True])
        d["排名"] = d.groupby("信号日").cumcount() + 1
        d = d[d["排名"] <= TOP_N]
    else:
        d = d.sort_values(["信号日", "代码"])
        d["排名"] = 1
    return d[COLS]


def main():
    d = mdirs("A股", create=True)
    out = os.path.join(d.output, "股单")
    os.makedirs(out, exist_ok=True)

    v3 = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    ex = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
    for x in (v3, ex):
        x["date"] = x["date"].astype(str)
    v3 = v3.merge(ex[["code", "date", "exit_ret", "exit_way"]], on=["code", "date"],
                  how="left", suffixes=("", "_ex"))
    v3["k7"] = v3["pattern"].fillna("").str.contains("突破回踩")

    picks = {}
    picks["A多头突破"] = ranked(prep(v3[~v3.k7]))
    picks["K7箱体回踩"] = ranked(prep(v3[v3.k7]))

    k6p = os.path.join(d.output, "早晨之星", "signals_k6.csv")
    if os.path.exists(k6p):
        k6 = pd.read_csv(k6p, dtype={"code": str})
        picks["K6早晨之星"] = ranked(prep(k6), use_score=False)

    d1p = os.path.join(d.output, "MA60策略", "signals_d1.csv")
    if os.path.exists(d1p):
        d1 = pd.read_csv(d1p, dtype={"code": str})
        picks["D1_MA60回踩"] = ranked(prep(d1))

    d2p = os.path.join(d.output, "MA60缠绕", "signals_d2.csv")
    if os.path.exists(d2p):
        d2 = pd.read_csv(d2p, dtype={"code": str})
        picks["D2_MA60缠绕"] = ranked(prep(d2))

    latest_rows = []
    for name, df in picks.items():
        fp = os.path.join(out, f"股单_{name}.csv")
        df.to_csv(fp, index=False, encoding="utf-8-sig")
        if len(df):
            last = df["信号日"].max()
            cur = df[df["信号日"] == last].copy()
            cur.insert(0, "策略", name)
            latest_rows.append(cur)
        print(f"{name:14} {len(df):>7,} 条 -> {os.path.basename(fp)}")

    if latest_rows:
        allp = pd.concat(latest_rows)
        allp.to_csv(os.path.join(out, "股单_最新一日_全策略.csv"), index=False, encoding="utf-8-sig")
        print(f"最新一日合并 {len(allp)} 条 -> 股单_最新一日_全策略.csv")


if __name__ == "__main__":
    main()
