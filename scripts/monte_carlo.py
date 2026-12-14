"""账户层蒙特卡洛：固定 20 槽位下，单次模拟的差异有多少是真信号、多少是噪音。

每档跑 N 次不同随机种子（只打乱同日内的成交顺序），输出均值与标准差。

用法: python scripts/monte_carlo.py [N]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_sim as P  # noqa: E402

OUT = P.OUT
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
PRIO = {"D2": 0, "K6": 1, "V3": 2, "D1": 3}


def prep_plus(fn, topn):
    ms, _ = P.load_ms()
    d = pd.read_csv(os.path.join(OUT, fn), dtype={"code": str})
    d = d[(d["entry_date"] >= P.WIN[0]) & (d["entry_date"] <= P.WIN[1])]
    d["strong"] = d["date"].map(ms).fillna(False).astype(bool)
    d = d[(d["strong"]) | (d["策略"] != "D1")]
    d["prio"] = d["策略"].map(PRIO).fillna(9)
    d["_r"] = np.random.default_rng(7).random(len(d))
    d = d.sort_values(["date", "prio", "_r"]).copy()
    d["rank_in_day"] = d.groupby("date").cumcount() + 1
    d = d[d["rank_in_day"] <= topn].copy()
    d["rk"] = 0
    d["src"] = d["策略"]
    return P.enrich(d)


def prep_old():
    d = pd.read_csv(os.path.join(OUT, "高胜率组合_信号.csv"), dtype={"code": str})
    d["entry_date"] = d["entry_date"].astype(str)
    d = d[(d["entry_date"] >= P.WIN[0]) & (d["entry_date"] <= P.WIN[1])]
    d["rk"] = d["rank_in_day"].fillna(0)
    return P.enrich(d)


def main():
    cal = P.cal_dates()
    cases = [("原 R8 组合", prep_old()),
             ("增强 5/4 · top3", prep_plus("A股增强_信号_s5b4.csv", 3)),
             ("增强 5/4 · top5", prep_plus("A股增强_信号_s5b4.csv", 5)),
             ("增强 8/5 · top3", prep_plus("A股增强_信号.csv", 3))]
    print("%-20s %9s %9s %8s %9s %9s" % ("组合", "均值总收益", "标准差", "最小", "最大", "均值年化"))
    print("-" * 70)
    rows = []
    for tag, df in cases:
        tots, cagrs, dds = [], [], []
        for s in range(N):
            r = P.sim(df, cal, tag, seed=1000 + s)
            tots.append(r["tot"])
            cagrs.append(r["cagr"])
            dds.append(r["dd"])
        print("%-20s %8.2f%% %8.2f%% %7.2f%% %8.2f%% %8.2f%%"
              % (tag, np.mean(tots), np.std(tots), np.min(tots), np.max(tots), np.mean(cagrs)))
        rows.append(dict(组合=tag, 均值=round(float(np.mean(tots)), 2), 标准差=round(float(np.std(tots)), 2),
                         最小=round(float(np.min(tots)), 2), 最大=round(float(np.max(tots)), 2),
                         年化=round(float(np.mean(cagrs)), 2), 回撤=round(float(np.mean(dds)), 2), 次数=N))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "蒙特卡洛_账户.csv"), index=False, encoding="utf-8-sig")
    print("\n已写出 output/蒙特卡洛_账户.csv")


if __name__ == "__main__":
    main()
