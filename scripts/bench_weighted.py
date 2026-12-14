# -*- coding: utf-8 -*-
"""年度口径对照：等权平均 vs 集中度加权。

为什么需要这个脚本
------------------
报告里的「分年度涨跌」原来用的是**全市场每只股票等权平均**。等权有个致命缺陷：
一只 30 亿的小票和一只 2 万亿的工行权重一样，涨 10% 和跌 10% 对冲，指数看着不动，
但真实资金（按市值分布）早就偏了。更要紧的是——等权平均**不能代表你实际赚了多少**：

  你只有 20 个槽位、单笔 5% 净值，钱是「按持仓市值」压在你实际买到的那几只上的，
  不是平均压在全市场 5,200 只上。

所以本脚本给三个口径并排：

  A 上证指数（市值加权，官方集中度口径）      —— 真实市场基准，SPY 的替代
  B 等权全市场（每只股票相同权重）            —— 原报告口径，用于说明失真幅度
  C 策略账户（实际持仓资金权重，逐日盯市）    —— 我实际赚多少

C 是真"集中度加权"：每一元本金在任一天都压在某一只股票上，持有天数越长、占用金额越大，
该股对年度收益的贡献就越大。账户净值首尾相除即为年度收益，天然是资金加权结果。

用法: python scripts/bench_weighted.py [起始日 默认 2021-12-08]
输出: output/年度口径_三基准.csv / output/年度口径_摘要.txt
"""
import glob
import gzip
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

START = sys.argv[1] if len(sys.argv) > 1 else "2021-12-08"


def read_idx(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close"])
    d["date"] = d["date"].astype(str)
    return d.dropna().sort_values("date").reset_index(drop=True)


def year_curve(dates, eq):
    """按年度首尾算年度涨幅（不能用累计值直接当年度）。"""
    eq = np.asarray(eq, dtype=float)
    yrs = np.array([d[:4] for d in dates])
    out = {}
    for y in sorted(set(yrs.tolist())):
        idxs = np.where(yrs == y)[0]
        if not len(idxs):
            continue
        # 该年第一个交易日的"前一日"净值作基（首年用自身首日）
        i0 = idxs[0] - 1 if idxs[0] > 0 else idxs[0]
        out[y] = round(float((eq[idxs[-1]] / eq[i0] - 1) * 100), 2)
    return out


def main():
    d = mdirs("A股")
    print(f"区间起点 {START}", flush=True)

    # ---------- A 上证指数（市值加权）----------
    ss = read_idx(os.path.join(d.data, "index", "000001.SS.csv.gz"))
    ss = ss[ss["date"] >= START].reset_index(drop=True)
    ss_eq = (ss["close"] / ss["close"].iloc[0]).to_numpy()
    a_y = year_curve(ss["date"].tolist(), ss_eq)
    a_tot = round(float((ss_eq[-1] - 1) * 100), 2)

    # ---------- B 等权全市场 ----------
    # 日收益 = 当日全市场个股收益均值；t 日指数用 t-1 日的均值收益（避免错位一天）
    bf = pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"))
    cal_full = sorted(bf[bf["horizon"] == 1]["date"].astype(str).unique())
    fwd = bf[bf["horizon"] == 1].set_index("date")["mean"].reindex(cal_full).fillna(0).to_numpy() / 100
    rets = np.concatenate([[0.0], fwd[:-1]])
    idx = np.cumprod(1 + rets)
    pos = {x: i for i, x in enumerate(cal_full)}
    cal_win = [x for x in cal_full if x >= START]
    sub = np.array([idx[pos[x]] for x in cal_win])
    sub = sub / sub[0]
    b_y = year_curve(cal_win, sub)
    b_tot = round(float((sub[-1] - 1) * 100), 2)
    b_eq = sub

    # ---------- C 各策略账户（资金加权）----------
    # 直接从报告缓存/信号重算太重，这里读 port_sim 已产出的账户曲线若存在；
    # 否则只做基准对照，策略侧由 build_report_html 的 yearly_eq 字段提供。
    c_rows = []
    curve_fp = os.path.join(d.output, "账户曲线_年度.json")
    if os.path.exists(curve_fp):
        with io.open(curve_fp, encoding="utf-8") as f:
            cur = json.load(f)
        for name, obj in cur.items():
            c_rows.append(dict(口径=name, **year_curve(obj["dates"], obj["eq"])))

    years = sorted(set(a_y) | set(b_y))
    rows = []
    for y in years:
        av, bv = a_y.get(y), b_y.get(y)
        rows.append(dict(年度=y, 上证指数=av, 等权全市场=bv,
                         等权减上证=round(bv - av, 2) if av is not None and bv is not None else None))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(d.output, "年度口径_三基准.csv"), index=False, encoding="utf-8-sig")

    lines = []
    lines.append("=" * 76)
    lines.append("年度涨跌口径对照：等权平均 vs 集中度加权（市值）")
    lines.append("=" * 76)
    lines.append(f"区间 {START} ~ {cal_win[-1]}   本金口径：满仓等权 100%")
    lines.append("")
    lines.append(f"上证指数（市值加权）累计 {a_tot:+.1f}%")
    lines.append(f"等权全市场          累计 {b_tot:+.1f}%   差 {b_tot - a_tot:+.1f}pp")
    lines.append("")
    lines.append(f"{'年度':<8}{'上证指数':>10}{'等权全市场':>12}{'等权-上证':>11}   说明")
    for r in rows:
        av, bv = r['上证指数'], r['等权全市场']
        gap = r['等权减上证']
        note = ""
        if gap is not None:
            if gap > 6:
                note = "等权显著虚高：小盘普涨、权重股没跟上"
            elif gap < -6:
                note = "等权显著偏低：权重股拉指数、个股普跌"
        lines.append(f"{r['年度']:<8}{av:>9.1f}%{bv:>11.1f}%{gap:>10.1f}pp   {note}")
    lines.append("")
    lines.append("读法：等权与市值加权差得越多，说明当年行情越「结构分化」，")
    lines.append("      等权数字越不能当成「市场涨了多少」，更不能当成「我赚了多少」。")

    if c_rows:
        lines.append("")
        lines.append("=" * 76)
        lines.append("策略账户年度收益（实际持仓资金加权，20 槽位逐日盯市）")
        lines.append("=" * 76)
        ct = pd.DataFrame(c_rows).set_index("口径")
        lines.append(ct.to_string())

    txt = "\n".join(lines)
    print(txt, flush=True)
    with io.open(os.path.join(d.output, "年度口径_摘要.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n已写出 output/年度口径_三基准.csv / 年度口径_摘要.txt", flush=True)


if __name__ == "__main__":
    main()
