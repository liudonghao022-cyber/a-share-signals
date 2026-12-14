"""通用账户模拟：同一个 20 槽位引擎，跑「原 R8 组合」与「A股增强组合」，同口径对比。

账户设定：¥100,000、20 槽位、单笔 5% 净值、逐日盯市、双边成本 0.3%、
         A股 100 股一手、满槽或不出现金则跳过。

用法: python scripts/port_sim.py
输出: output/账户对比.json、output/账户对比_曲线.csv
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exit_sweep as E  # noqa: E402
from scan_ashare_factors import load_ms  # noqa: E402

OUT = E.OUT
INIT = 100000.0
PCT = 0.05
SLOT = 20
COST = 0.3
MAXD = 30
WIN = ("2021-12-08", "2026-12-03")


def cal_dates():
    ms = pd.read_csv(os.path.join(OUT, "市场状态_上证.csv"), dtype={"date": str})
    return [x for x in ms["date"].tolist() if WIN[0] <= x <= WIN[1]]


def enrich(df, with_entry_price=True):
    """补 entry 价与 d1..d30 收盘路径。"""
    recs = []
    for code, grp in df.groupby("code"):
        b = E.load_bars(code)
        if b is None:
            continue
        dates = b["date"].values
        O = b["open"].values.astype(float)
        C = b["close"].values.astype(float)
        idx = {x: i for i, x in enumerate(dates)}
        for _, r in grp.iterrows():
            ie = idx.get(str(r["entry_date"]))
            if ie is None or ie + 1 >= len(C):
                continue
            entry = O[ie]
            if not np.isfinite(entry) or entry <= 0:
                continue
            rec = {"code": code, "entry_date": str(r["entry_date"]), "entry": float(entry),
                   "exit_day": int(r["exit_day"]) if pd.notna(r.get("exit_day")) else 30,
                   "exit_ret": float(r["exit_ret"]), "src": r.get("src", ""), "rk": r.get("rk", 0)}
            for k in range(MAXD):
                j = ie + 1 + k
                rec["d%d" % (k + 1)] = (C[j] / entry - 1) * 100 if j < len(C) else np.nan
            recs.append(rec)
    return pd.DataFrame(recs)


def sim(df, cal, tag, seed=20261214):
    n = len(cal)
    pos = {d: i for i, d in enumerate(cal)}
    by_day = {}
    for r in df.sort_values("rk").itertuples():
        i = pos.get(r.entry_date)
        if i is not None:
            by_day.setdefault(i, []).append(r)
    # 满仓时「先到先得」会按 code 排序，系统性偏向 000xxx 小盘股。
    # 组内随机，才能测出信号本身的质量，而不是代码号的运气。
    rng = np.random.default_rng(seed)
    for k in by_day:
        rng.shuffle(by_day[k])
    path_cols = ["d%d" % k for k in range(1, MAXD + 1)]

    cash, last, opens = INIT, INIT, []
    taken = skip = 0
    fills = []
    eq = np.zeros(n)
    for t in range(n):
        keep = []
        for o in opens:
            if o["xi"] <= t:
                cash += o["sh"] * o["en"] * (1 + (o["ret"] - COST) / 100.0)
            else:
                keep.append(o)
        opens = keep
        for r in by_day.get(t, []):
            if len(opens) >= SLOT:
                skip += 1
                continue
            budget = last * PCT
            if cash < budget * 0.999:
                skip += 1
                continue
            sh = int(budget / (r.entry * 100)) * 100
            if sh <= 0:
                skip += 1
                continue
            cash -= sh * r.entry
            taken += 1
            fills.append(float(r.exit_ret) - COST)
            opens.append({"t0": t, "xi": min(t + int(r.exit_day), n - 1), "sh": sh, "en": r.entry,
                          "ret": float(r.exit_ret),
                          "path": np.array([getattr(r, c, np.nan) for c in path_cols], dtype=float)})
        val = 0.0
        for o in opens:
            k = min(t - o["t0"], MAXD - 1)
            d = o["path"][k] if k >= 0 else 0.0
            val += o["sh"] * o["en"] * (1 + (d if np.isfinite(d) else 0.0) / 100.0)
        eq[t] = cash + val
        last = eq[t]

    mid = int(n * 0.6)
    seg1 = (eq[mid - 1] / INIT - 1) * 100
    seg2 = (eq[-1] / eq[mid - 1] - 1) * 100
    yrs = np.array([d[:4] for d in cal])
    yearly = {}
    for y in sorted(set(yrs)):
        ii = np.where(yrs == y)[0]
        start_v = eq[ii[0] - 1] if ii[0] > 0 else INIT
        yearly[y] = round(float((eq[ii[-1]] / start_v - 1) * 100), 1)
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min() * 100
    tot = (eq[-1] / INIT - 1) * 100
    cagr = ((eq[-1] / INIT) ** (250.0 / n) - 1) * 100
    fm = float(np.mean(fills)) if fills else float("nan")
    return dict(tag=tag, tot=round(tot, 2), cagr=round(cagr, 2), dd=round(dd, 2),
                taken=taken, skipped=skip, fill_mean=round(fm, 3),
                seg1=round(float(seg1), 2), seg2=round(float(seg2), 2), yearly=yearly,
                fill_wr=round(float(np.mean([x > 0 for x in fills]) * 100), 2) if fills else float("nan"),
                curve=[round(float(x / INIT * 100 - 100), 2) for x in eq])


def main():
    cal = cal_dates()
    ms, _ = load_ms()
    print("交易日 %d 天（%s ~ %s）" % (len(cal), cal[0], cal[-1]))

    # ---------- 原档：R8 生产组合 ----------
    old = pd.read_csv(os.path.join(OUT, "高胜率组合_信号.csv"), dtype={"code": str})
    old["entry_date"] = old["entry_date"].astype(str)
    old = old[(old["entry_date"] >= WIN[0]) & (old["entry_date"] <= WIN[1])]
    old["rk"] = old["rank_in_day"].fillna(0)
    old = enrich(old)
    r_old = sim(old, cal, "原 R8 组合")

    # ---------- 新档：A股增强组合 ----------
    SRC = sys.argv[1] if len(sys.argv) > 1 else "A股增强_信号.csv"
    plus = pd.read_csv(os.path.join(OUT, SRC), dtype={"code": str})
    plus = plus[(plus["entry_date"] >= WIN[0]) & (plus["entry_date"] <= WIN[1])]
    plus["strong"] = plus["date"].map(ms).fillna(False).astype(bool)
    # 弱市不做 D1
    plus = plus[(plus["strong"]) | (plus["策略"] != "D1")]

    PRIO = {"D2": 0, "K6": 1, "V3": 2, "D1": 3}
    plus["prio"] = plus["策略"].map(PRIO).fillna(9)
    rng = np.random.default_rng(20261214)
    plus["_r"] = rng.random(len(plus))
    plus = plus.sort_values(["date", "prio", "_r"]).copy()
    plus["rank_in_day"] = plus.groupby("date").cumcount() + 1
    plus["rk"] = plus["prio"] * 100 + plus["rank_in_day"]
    plus = plus[plus["rank_in_day"] <= 3]
    plus["src"] = plus["策略"]
    p_enriched = enrich(plus)
    r_new = sim(p_enriched, cal, "A股增强·" + SRC.replace("A股增强_信号", "").replace(".csv", "").replace("_b", "回撤") or "A股增强")

    # ---------- 对照：增强档但每天取 5 只 ----------
    plus5 = pd.read_csv(os.path.join(OUT, SRC), dtype={"code": str})
    plus5 = plus5[(plus5["entry_date"] >= WIN[0]) & (plus5["entry_date"] <= WIN[1])]
    plus5["strong"] = plus5["date"].map(ms).fillna(False).astype(bool)
    plus5 = plus5[(plus5["strong"]) | (plus5["策略"] != "D1")]
    plus5["prio"] = plus5["策略"].map(PRIO).fillna(9)
    rng5 = np.random.default_rng(20261214)
    plus5["_r"] = rng5.random(len(plus5))
    plus5 = plus5.sort_values(["date", "prio", "_r"]).copy()
    plus5["rank_in_day"] = plus5.groupby("date").cumcount() + 1
    plus5["rk"] = plus5["prio"] * 100 + plus5["rank_in_day"]
    plus5 = plus5[plus5["rank_in_day"] <= 5]
    plus5["src"] = plus5["策略"]
    r_new5 = sim(enrich(plus5), cal, "A股增强组合·每天5只")

    rows = [r_old, r_new, r_new5]
    print()
    print("%-24s %9s %8s %9s %8s %8s %10s %9s" % ("组合", "总收益", "年化", "最大回撤", "成交", "跳过", "成交均净", "成交胜率"))
    print("-" * 92)
    for r in rows:
        print("%-24s %8.2f%% %7.2f%% %8.2f%% %8d %8d %9.3f%% %8.2f%%  前段 %+6.2f%% 后段 %+6.2f%%"
              % (r["tag"], r["tot"], r["cagr"], r["dd"], r["taken"], r["skipped"], r["fill_mean"], r["fill_wr"],
                 r["seg1"], r["seg2"]))
        print("      分年：" + "  ".join("%s %+.1f%%" % (k, v) for k, v in r["yearly"].items()))

    json.dump(dict(dates=cal, runs=rows), io.open(os.path.join(OUT, "账户对比.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    pd.DataFrame({r["tag"]: r["curve"] for r in rows}).to_csv(
        os.path.join(OUT, "账户对比_曲线.csv"), index=False, encoding="utf-8-sig")
    print("\n已写出 output/账户对比.json、output/账户对比_曲线.csv")


if __name__ == "__main__":
    main()
