# -*- coding: utf-8 -*-
"""高胜率组合（combo）—— 每天从全部策略里按优先级选最多 N 只。

移植自 美股/scripts/build_combo_dashboard.py（us-stock-signals 69999e9），
差异只有取数方式：美股版读 dashboard/data/*.js，本版直接读 output/ 下的 CSV，
因为 A股 还没移植 build_daily_model_dashboard / build_rebound_dashboard，
没有 signals_daily.js / signals_rebound.js。

优先级（用户 2026-12-05 指定，--prio new，默认）：
    D2 = D1 → K6 → V3 → K7 → 每日精选 → 弱市反弹
旧口径（--prio old）：D2 → K6 → V3 → K7 → D1 → 每日精选 → 弱市反弹

出场规则一律沿用各来源策略自己的档位，组合不改任何止盈止损：
    V3 / D1 / D2 / K6  : 用各自 CSV 里已经算好的 exit_ret
    每日精选           : 本脚本按 8% / -15% / 30 日 模拟（与 run_daily_model 的「8%档」同口径）
    弱市反弹            : 用 build_weak_rebound.py 算好的 2R 止盈 / 结构止损 / 10 日

净收益 = 毛收益 − 双边成本 0.3%。

用法:
  python scripts/build_combo.py              # 每天 3 只（生产档）
  python scripts/build_combo.py --top 5      # 对照
  python scripts/build_combo.py --prio old   # 旧优先级对照
输出:
  output/高胜率组合_信号.csv
  output/高胜率组合_分年.csv
  output/高胜率组合_汇总.txt
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))

from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402
import path_stats  # noqa: E402

FEE = 0.30          # 双边成本，百分点
MAXD = 30

TIERS = {
    "new": {"D2": 0, "D1": 0, "K6": 1, "V3": 2, "K7": 3, "DAILY": 4, "REBOUND": 5},
    "old": {"D2": 0, "K6": 1, "V3": 2, "K7": 3, "D1": 4, "DAILY": 5, "REBOUND": 6},
    # 对照档：A股 实测 D1 质量高于 D2，试把 D1 提到最前
    "d1": {"D1": 0, "D2": 1, "K6": 2, "V3": 3, "K7": 4, "DAILY": 5, "REBOUND": 6},
}
_prio_arg = sys.argv[sys.argv.index("--prio") + 1] if "--prio" in sys.argv else "new"
PRIO_MODE = _prio_arg if _prio_arg in TIERS else "new"
TIER = TIERS[PRIO_MODE]
PRIO_ORDER = {
    "new": ["D2", "D1", "K6", "V3", "K7", "DAILY", "REBOUND"],
    "old": ["D2", "K6", "V3", "K7", "D1", "DAILY", "REBOUND"],
    "d1": ["D1", "D2", "K6", "V3", "K7", "DAILY", "REBOUND"],
}
PRIO = PRIO_ORDER[PRIO_MODE]
TOP_N = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 3
# 生产档固定文件名，其他档加后缀，避免互相覆盖
PROD = (PRIO_MODE == "new" and TOP_N == 3)
SUF = "" if PROD else f"_{PRIO_MODE}_top{TOP_N}"

SRC_LABEL = {"D2": "D2缠绕", "D1": "D1回踩", "K6": "K6星线", "V3": "V3路径A",
             "K7": "K7回踩", "DAILY": "每日精选", "REBOUND": "弱市反弹"}


def rd(path, **kw):
    p = os.path.join(mdirs("A股").output, path) if not os.path.isabs(path) else path
    if not os.path.exists(p):
        print(f"  ! 缺文件 {path}，跳过")
        return pd.DataFrame()
    return pd.read_csv(p, dtype={"code": str}, low_memory=False, **kw)


def build_daily_exits(d, sig):
    """每日精选没有 exit_ret：按 8%/-15%/30 日 在行情上模拟，返回带出场的表。

    信号日 date 的次日开盘建仓（T+1，A股 不能当日买），路径从建仓次日算起。
    """
    out = []
    for code, g in sig.groupby("code"):
        bars = engine.load_bars(d.bars, code)
        if bars is None:
            continue
        bars = bars.copy()
        bars["date"] = bars["date"].astype(str)
        f = (bars["adjclose"] / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        O = (bars["open"].astype(float) * f).to_numpy()
        H = (bars["high"].astype(float) * f).to_numpy()
        L = (bars["low"].astype(float) * f).to_numpy()
        C = bars["adjclose"].astype(float).to_numpy()
        _c = pd.Series(C)
        _dif = _c.ewm(span=12, adjust=False).mean() - _c.ewm(span=26, adjust=False).mean()
        _dea = _dif.ewm(span=9, adjust=False).mean()
        MCD = (2 * (_dif - _dea)).to_numpy()
        dates = bars["date"].astype(str).to_numpy()
        pos = {x: i for i, x in enumerate(dates)}

        for r in g.itertuples():
            i = pos.get(r.date)
            if i is None or i + 1 >= len(C):
                continue
            entry = float(O[i + 1])
            if not (entry > 0):
                continue
            last = min(i + 1 + MAXD, len(C) - 1)
            if last <= i + 1:
                continue
            hi = (H[i + 2:last + 1] / entry - 1) * 100
            lo = (L[i + 2:last + 1] / entry - 1) * 100
            cl = (C[i + 2:last + 1] / entry - 1) * 100
            if len(cl) == 0:
                continue
            paths = [(hi, lo, cl, MCD[i + 2:last + 1], float(MCD[i]), None)]
            ret, way, day = path_stats.simulate(paths, 8.0, -15.0)
            out.append({"code": code, "date": r.date, "entry_date": dates[i + 1],
                        "entry": round(entry, 3), "exit_ret": round(float(ret[0]), 2),
                        "exit_day": int(day[0]), "exit_way": way[0],
                        "score": 0.0})
    return pd.DataFrame(out)


def load_pools(d):
    pools = defaultdict(list)

    # V3：出场在独立的 信号退出明细.csv 里，按 (code,date) 合并
    v3 = rd("signals_v3.csv")
    ex = rd("信号退出明细.csv")
    if len(v3) and len(ex):
        ex = ex[["code", "date", "exit_ret", "exit_day", "exit_way"]].drop_duplicates(["code", "date"])
        v3 = v3.merge(ex, on=["code", "date"], how="left")
    if len(v3):
        v3["src"] = np.where(v3["pattern"].astype(str).str.contains("突破回踩"), "K7", "V3")
        for st in ("V3", "K7"):
            sub = v3[v3["src"] == st]
            if len(sub):
                pools[st].append(sub[["code", "name", "date", "entry_date", "entry",
                                      "score", "exit_ret", "exit_day", "exit_way", "pattern"]])

    # K6 / D1 / D2：CSV 自带出场
    for st, path in (("K6", "早晨之星/signals_k6.csv"),
                     ("D1", "MA60策略/signals_d1.csv"),
                     ("D2", "MA60缠绕/signals_d2.csv")):
        t = rd(path)
        if not len(t):
            continue
        keep = ["code", "name", "date", "entry_date", "entry", "score",
                "exit_ret", "exit_day", "exit_way"]
        if "score" not in t.columns:          # K6 的 CSV 没有打分列
            t["score"] = 0.0
        for c in ("name", "entry", "exit_ret", "exit_day", "exit_way"):
            if c not in t.columns:
                t[c] = np.nan
        t["pattern"] = SRC_LABEL[st]
        pools[st].append(t[keep + ["pattern"]])

    # 每日精选：现算出场
    daily = rd("每日精选_模型_信号.csv")
    if len(daily):
        print(f"  每日精选 {len(daily):,} 条，模拟出场中…")
        dx = build_daily_exits(d, daily)
        if len(dx):
            nm = rd("signals_v3.csv")[["code", "name"]].drop_duplicates("code")
            dx = dx.merge(nm, on="code", how="left")
            dx["pattern"] = "每日精选"
            dx["score"] = -daily.set_index(["code", "date"])["rank"].reindex(
                pd.MultiIndex.from_arrays([dx["code"], dx["date"]])).to_numpy()
            pools["DAILY"].append(dx[["code", "name", "date", "entry_date", "entry",
                                      "score", "exit_ret", "exit_day", "exit_way", "pattern"]])

    # 弱市反弹：自带出场
    rb = rd("弱市反弹_信号.csv")
    if len(rb):
        rb["pattern"] = "弱市反弹"
        pools["REBOUND"].append(rb[["code", "name", "date", "entry_date", "entry", "score",
                                    "exit_ret", "exit_day", "exit_way", "pattern"]])

    return {k: pd.concat(v, ignore_index=True) for k, v in pools.items() if v}


def main():
    d = mdirs("A股")
    print(f"优先级={PRIO_MODE}  每天≤{TOP_N} 只  双边成本 {FEE:.1f}%")
    pools = load_pools(d)

    cal = set(rd("benchmark_forward.csv")["date"].astype(str))
    print(f"  交易日历 {len(cal)} 天")
    for st in PRIO:
        t = pools.get(st)
        n = len(t[t["exit_ret"].notna()]) if t is not None and len(t) else 0
        print(f"  {SRC_LABEL[st]:<8} 候选 {n:>7,} 条")

    byday = defaultdict(list)
    for st in PRIO:
        t = pools.get(st)
        if t is None or not len(t):
            continue
        t = t[t["exit_ret"].notna() & t["date"].astype(str).isin(cal)]
        for row in t.to_dict("records"):
            byday[row["date"]].append(
                (TIER[st], -float(row.get("score") or 0), -float(row.get("entry") or 0), st, row))

    rows = []
    for day in sorted(byday):
        picked = sorted(byday[day], key=lambda x: (x[0], x[1], x[2]))[:TOP_N]
        for k, (_, _, _, st, r) in enumerate(picked, 1):
            r = dict(r)
            r["src"] = st
            r["src_label"] = SRC_LABEL[st]
            r["rank_in_day"] = k
            rows.append(r)

    out = pd.DataFrame(rows)
    cols = ["date", "entry_date", "code", "name", "src", "src_label", "score",
            "entry", "exit_ret", "exit_day", "exit_way", "pattern", "rank_in_day"]
    out = out[cols]
    out["net_ret"] = (out["exit_ret"] - FEE).round(2)
    out = out.sort_values(["date", "rank_in_day"])

    op = os.path.join(d.output, f"高胜率组合_信号{SUF}.csv")
    out.to_csv(op, index=False, encoding="utf-8-sig")

    gross_w = (out["exit_ret"] > 0).mean() * 100
    net_w = (out["net_ret"] > 0).mean() * 100
    gross_m = out["exit_ret"].mean()
    net_m = out["net_ret"].mean()
    days = out["date"].nunique()

    lines = [
        f"高胜率组合  优先级={PRIO_MODE}  每天≤{TOP_N} 只  双边成本 {FEE:.1f}%",
        f"信号 {len(out):,} 条 / {days:,} 天 / 日历覆盖 {days / len(cal) * 100:.1f}% / 日均 {len(out) / max(days, 1):.2f} 只",
        f"毛口径  胜率 {gross_w:.2f}%  均值 {gross_m:+.3f}%  中位 {out['exit_ret'].median():+.3f}%  持有 {out['exit_day'].mean():.1f} 天",
        f"净口径  胜率 {net_w:.2f}%  均值 {net_m:+.4f}%",
        "",
        "来源构成:",
    ]
    mix = out.groupby("src_label").agg(条数=("code", "size"), 占比=("code", lambda s: len(s) / len(out) * 100),
                                       毛胜率=("exit_ret", lambda s: (s > 0).mean() * 100),
                                       毛均值=("exit_ret", "mean")).round(2)
    mix = mix.sort_values("条数", ascending=False)
    lines.append(mix.to_string())
    lines += ["", "分年:"]
    yr = out.copy()
    yr["年"] = yr["date"].str[:4]
    ys = yr.groupby("年").agg(条数=("code", "size"), 毛胜率=("exit_ret", lambda s: (s > 0).mean() * 100),
                              毛均值=("exit_ret", "mean"), 净胜率=("net_ret", lambda s: (s > 0).mean() * 100),
                              净均值=("net_ret", "mean")).round(2)
    lines.append(ys.to_string())

    txt = "\n".join(lines)
    with open(os.path.join(d.output, f"高胜率组合_汇总{SUF}.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    ys.to_csv(os.path.join(d.output, f"高胜率组合_分年{SUF}.csv"), encoding="utf-8-sig")
    print("\n" + txt)
    print(f"\n已写入 {op}")


if __name__ == "__main__":
    main()
