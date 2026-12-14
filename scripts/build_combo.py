# -*- coding: utf-8 -*-
"""高胜率组合（combo）—— 每天从全部策略里按优先级选最多 N 只。

对齐 美股/scripts/build_combo_dashboard.py 的 **R8 状态路由** 定稿口径
（us-stock-signals @ bd6f90a，2026-12-13 用户定稿）。唯一差别是取数方式：
美股版读 dashboard/data/*.js，本版直接读 output/ 下的 CSV（A股 不产 signals_*.js）。

优先级（默认 --prio r8）：
    强市（上证 > MA200）: D2 → 扫荡SWEEP → K6 → V3 → K7 → 每日精选 → D1(垫底)
    弱市（上证 < MA200）: 弱市反弹 → D2 → K6 → V3 → 每日精选 → D1(垫底)
市场状态读 output/市场状态_上证.csv 的 ok 列（美股原版读 市场状态_spy.csv）。
弱市不停手，只换源。同级内 score 降序，同分按建仓价降序。
**SPY/上证 > MA200 只用于换排序，不是开仓闸门**；D1 强弱市一律垫底补位。

对照档（不展示，只留档）：
  --prio old  旧固定优先级 D2 → K6 → V3 → K7 → D1 → DAILY → REBOUND
  --prio new  2026-12-05 A股 自定档 D2 = D1 → K6 → V3 → K7 → DAILY → REBOUND
  --prio d1   D1 优先试验档

出场规则一律沿用各来源策略自己的档位，组合不改任何止盈止损：
    V3 / D1 / D2 / K6 / 扫荡 / 反弹 : 用各自 CSV 里已经算好的 exit_ret
    每日精选                        : 本脚本按 8% / -15% / 30 日 模拟（A股 T+1）

净收益 = 毛收益 − 双边成本 0.3%。

用法:
  python scripts/build_combo.py              # R8 状态路由，每天 3 只（生产档）
  python scripts/build_combo.py --top 5      # 对照
  python scripts/build_combo.py --prio old   # 旧优先级对照
输出:
  output/高胜率组合_信号.csv / _分年.csv / _汇总.txt（非生产档带后缀）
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

# R8 状态路由（2026-12-14 同步美股定稿，D1 垫底）
PRIO_R8 = {
    "strong": {"D2": 0, "SWEEP": 1, "K6": 2, "V3": 3, "K7": 4, "DAILY": 5, "D1": 6},
    "weak": {"REBOUND": 0, "D2": 1, "K6": 2, "V3": 3, "DAILY": 4, "D1": 5},
}
# R8-A股改良档：弱市反弹在 A股 只有 41.8%（美股 51.5%），排第一会抢走 D2 的槽位，
# 因此把反弹降到「每日精选之后、D1 之前」；强市表不动。
PRIO_R8A = {
    "strong": PRIO_R8["strong"],
    "weak": {"D2": 0, "K6": 1, "V3": 2, "DAILY": 3, "REBOUND": 4, "D1": 5},
}
# R8-A股剔除档：弱市反弹近 5 年 37.9% / −0.41%（扣成本），实测是最大拖累，直接踢出弱市表。
PRIO_R8C = {
    "strong": PRIO_R8["strong"],
    "weak": {"D2": 0, "K6": 1, "V3": 2, "DAILY": 3, "D1": 4},
}
# R8-A股彻底档：扫荡（全样本净 −0.88%）与反弹（近5年 −0.41%）都不进组合。
PRIO_R8D = {
    "strong": {"D2": 0, "K6": 1, "V3": 2, "K7": 3, "DAILY": 4, "D1": 5},
    "weak": {"D2": 0, "K6": 1, "V3": 2, "DAILY": 3, "D1": 4},
}
STATEFUL = ("r8", "r8a", "r8c", "r8d")
TIERS = {
    "new": {"D2": 0, "D1": 0, "K6": 1, "V3": 2, "K7": 3, "DAILY": 4, "REBOUND": 5},
    "old": {"D2": 0, "K6": 1, "V3": 2, "K7": 3, "D1": 4, "DAILY": 5, "REBOUND": 6},
    "d1": {"D1": 0, "D2": 1, "K6": 2, "V3": 3, "K7": 4, "DAILY": 5, "REBOUND": 6},
}
PRIO_ORDER = {
    "r8": ["D2", "SWEEP", "REBOUND", "K6", "V3", "K7", "DAILY", "D1"],
    "r8a": ["D2", "SWEEP", "REBOUND", "K6", "V3", "K7", "DAILY", "D1"],
    "r8c": ["D2", "SWEEP", "REBOUND", "K6", "V3", "K7", "DAILY", "D1"],
    "r8d": ["D2", "SWEEP", "REBOUND", "K6", "V3", "K7", "DAILY", "D1"],
    "new": ["D2", "D1", "K6", "V3", "K7", "DAILY", "REBOUND"],
    "old": ["D2", "K6", "V3", "K7", "D1", "DAILY", "REBOUND"],
    "d1": ["D1", "D2", "K6", "V3", "K7", "DAILY", "REBOUND"],
}
PRIO_TABLES = {"r8": PRIO_R8, "r8a": PRIO_R8A, "r8c": PRIO_R8C, "r8d": PRIO_R8D}
_prio_arg = sys.argv[sys.argv.index("--prio") + 1] if "--prio" in sys.argv else "r8"
PRIO_MODE = _prio_arg if _prio_arg in PRIO_ORDER else "r8"
PRIO = PRIO_ORDER[PRIO_MODE]
TOP_N = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 3
# 生产档固定文件名，其他档加后缀，避免互相覆盖
PROD = (PRIO_MODE == "r8" and TOP_N == 3)
SUF = "" if PROD else f"_{PRIO_MODE}_top{TOP_N}"

SRC_LABEL = {"D2": "D2缠绕", "D1": "D1回踩", "K6": "K6星线", "V3": "V3路径A",
             "K7": "K7回踩", "DAILY": "每日精选", "REBOUND": "弱市反弹",
             "SWEEP": "SMC扫荡"}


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

    # 流动性扫荡（R8 强市第 2 位替补）：自带出场
    sw = rd("流动性扫荡_信号.csv")
    if len(sw):
        sw["pattern"] = "SMC扫荡"
        pools["SWEEP"].append(sw[["code", "name", "date", "entry_date", "entry", "score",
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

    # 市场状态：上证 > MA200 → 强市；否则弱市
    mkt_ok = {}
    if PRIO_MODE in STATEFUL:
        mp = os.path.join(d.output, "市场状态_上证.csv")
        if not os.path.exists(mp):
            raise SystemExit("缺少 市场状态_上证.csv：先跑 python -m lib.market_state --src idx")
        ms = pd.read_csv(mp, dtype={"date": str})
        mkt_ok = dict(zip(ms["date"], ms["ok"].astype(bool)))

    byday = defaultdict(list)
    for st in PRIO:
        t = pools.get(st)
        if t is None or not len(t):
            continue
        t = t[t["exit_ret"].notna() & t["date"].astype(str).isin(cal)]
        for row in t.to_dict("records"):
            byday[row["date"]].append((st, row))

    rows = []
    strong_days = 0
    for day in sorted(byday):
        if PRIO_MODE in STATEFUL:
            is_strong = bool(mkt_ok.get(day, False))
            strong_days += 1 if is_strong else 0
            tier = PRIO_TABLES[PRIO_MODE]["strong" if is_strong else "weak"]
        else:
            tier = TIERS[PRIO_MODE]
        cand = []
        for st, row in byday[day]:
            if st not in tier:
                continue
            cand.append((tier[st], -float(row.get("score") or 0),
                         -float(row.get("entry") or 0), st, row))
        cand.sort(key=lambda x: (x[0], x[1], x[2]))
        for k, (_, _, _, st, r) in enumerate(cand[:TOP_N], 1):
            r = dict(r)
            r["src"] = st
            r["src_label"] = SRC_LABEL[st]
            r["rank_in_day"] = k
            r["mkt"] = ("强市" if mkt_ok.get(day, False) else "弱市") if PRIO_MODE in STATEFUL else ""
            rows.append(r)

    out = pd.DataFrame(rows)
    cols = ["date", "entry_date", "code", "name", "src", "src_label", "score",
            "entry", "exit_ret", "exit_day", "exit_way", "pattern", "rank_in_day", "mkt"]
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
    ]
    if PRIO_MODE in STATEFUL:
        lines.append(f"市场状态  强市 {strong_days} 天 / 弱市 {len(cal) - strong_days} 天")
        lines.append("强弱市构成:")
        lines.append(out.groupby("mkt").agg(条数=("code", "size"),
                                            净胜率=("net_ret", lambda s: (s > 0).mean() * 100),
                                            净均值=("net_ret", "mean")).round(2).to_string())
    lines += ["", "来源构成:"]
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
