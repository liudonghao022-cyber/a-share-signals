"""A股 排序改造：不缩小信号池，只改「每天先买哪一只」。

前面的实验证明，过滤器会让信号变少、槽位填不满，账户反而更差。
真正可行的路径是：保持原档全部信号（槽位始终满），把 A股 有效的因子
（低波动、不追高）从「过滤条件」改成「排序键」。

用法: python scripts/optimize_sort.py [N]
输出: output/排序优化_对照.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_sim as P  # noqa: E402

OUT = P.OUT
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
WIN = P.WIN


def load_all():
    frames = []
    v3 = pd.read_csv(os.path.join(OUT, "signals_v3.csv"), dtype={"code": str})
    v3["date"] = v3["date"].astype(str)
    v3["entry_date"] = v3["entry_date"].astype(str)
    e = pd.read_csv(os.path.join(OUT, "信号退出明细.csv"), dtype={"code": str})
    e["date"] = e["date"].astype(str)
    v3 = v3.merge(e[["code", "date", "exit_ret", "exit_day", "exit_way"]], on=["code", "date"], how="left")
    v3 = v3[~v3["pattern"].astype(str).str.contains("突破回踩")]
    frames.append(v3.assign(策略="V3"))
    for name, path in (("D1", "MA60策略/signals_d1.csv"), ("D2", "MA60缠绕/signals_d2.csv"),
                       ("K6", "早晨之星/signals_k6.csv")):
        t = pd.read_csv(os.path.join(OUT, path), dtype={"code": str})
        t["date"] = t["date"].astype(str)
        t["entry_date"] = t["entry_date"].astype(str)
        frames.append(t.assign(策略=name))
    d = pd.concat(frames, ignore_index=True, sort=False)
    d = d[(d["entry_date"] >= WIN[0]) & (d["entry_date"] <= WIN[1])]
    d = d[d["exit_ret"].notna()]
    d = d[~d["exit_way"].astype(str).str.contains("持有")]
    return d


def make_rank(d, key):
    """按当日横截面排名生成排序键（越小越先买）。"""
    g = d.groupby("date")
    if key == "atr":
        d["k"] = g["atr20"].rank(pct=True)
    elif key == "gain":
        d["k"] = g["gain60"].rank(pct=True)
    elif key == "both":
        d["k"] = 0.5 * g["atr20"].rank(pct=True) + 0.5 * g["gain60"].rank(pct=True)
    elif key == "both_dist":
        d["k"] = 0.4 * g["atr20"].rank(pct=True) + 0.4 * g["gain60"].rank(pct=True) \
                 + 0.2 * g["dist_ma60"].rank(pct=True)
    elif key == "score":
        d["k"] = -d["score"].fillna(0)          # 原口径：score 降序
    else:
        d["k"] = 0
    return d


def pick(d, topn):
    d = d.sort_values(["date", "k"])
    d["rank_in_day"] = d.groupby("date").cumcount() + 1
    d = d[d["rank_in_day"] <= topn].copy()
    d["rk"] = 0
    d["src"] = d["策略"]
    return P.enrich(d)


def main():
    cal = P.cal_dates()
    base = load_all()
    print("信号池 %d 条（近 5 年，四条策略合计）" % len(base))
    cases = [("原 R8（对照组）", None)]
    for key in ("score", "atr", "gain", "both", "both_dist"):
        for topn in (3, 5):
            cases.append(("%s · top%d" % (key, topn), (key, topn)))

    old = pd.read_csv(os.path.join(OUT, "高胜率组合_信号.csv"), dtype={"code": str})
    old["entry_date"] = old["entry_date"].astype(str)
    old = old[(old["entry_date"] >= WIN[0]) & (old["entry_date"] <= WIN[1])]
    old["rk"] = old["rank_in_day"].fillna(0)

    print("%-22s %9s %8s %8s %8s %8s" % ("方案", "均值", "标准差", "最小", "最大", "成交"))
    print("-" * 70)
    rows = []
    for tag, spec in cases:
        if spec is None:
            df = P.enrich(old)
        else:
            key, topn = spec
            df = pick(make_rank(base.copy(), key), topn)
        tots, taken = [], []
        for s in range(N):
            r = P.sim(df, cal, tag, seed=1000 + s)
            tots.append(r["tot"])
            taken.append(r["taken"])
        print("%-22s %8.2f%% %7.2f%% %7.2f%% %7.2f%% %8.0f"
              % (tag, np.mean(tots), np.std(tots), np.min(tots), np.max(tots), np.mean(taken)))
        rows.append(dict(方案=tag, 均值=round(float(np.mean(tots)), 2), 标准差=round(float(np.std(tots)), 2),
                         最小=round(float(np.min(tots)), 2), 最大=round(float(np.max(tots)), 2),
                         成交=round(float(np.mean(taken)), 0)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "排序优化_对照.csv"), index=False, encoding="utf-8-sig")
    print("\n已写出 output/排序优化_对照.csv")

    # 落地生产档：atr20 升序 · 每天 5 只
    src = base.copy()
    src = make_rank(src, "atr")
    src = src.sort_values(["date", "k"])
    src["rank_in_day"] = src.groupby("date").cumcount() + 1
    src = src[src["rank_in_day"] <= 5].copy()
    keep = ["date", "entry_date", "code", "name", "策略", "atr20", "gain60", "dist_ma60",
            "score", "entry", "exit_ret", "exit_day", "exit_way", "rank_in_day"]
    out = src[[c for c in keep if c in src.columns]].copy()
    out["net_ret"] = (out["exit_ret"] - 0.3).round(3)
    out = out.sort_values(["date", "rank_in_day"])
    out.to_csv(os.path.join(OUT, "高胜率组合_信号_atr.csv"), index=False, encoding="utf-8-sig")
    print("已写出生产档 output/高胜率组合_信号_atr.csv（%d 条）" % len(out))


if __name__ == "__main__":
    main()
