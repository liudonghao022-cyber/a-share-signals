"""池收缩实验：D2 覆盖 97.5% 股票＝伪选股，看「只交易长期低波动股」能否同时提升胜率与收益。

思路：不是筛掉信号（那样槽位会空转，前面已证账户更差），而是**只交易低波动股票池**
——股票数从 5,071 降到 1,500 左右，但这些股票仍按原频率反复触发，信号总量仍够填 20 槽位。

对照组：
  A 原 R8 组合（生产档，score 降序、弱市反弹排第一）
  B A-PLUS（全池、atr 当日升序、top5）
  C 池收缩 q + atr 升序 top5
  D 池收缩 q + D1 优先 top5

评估：信号数、日均条数、逐笔净胜率、净均值、账户蒙特卡洛（均值/标准差/最小）。

用法: python scripts/pool_shrink.py [N] [qlist 逗号分隔]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import port_sim as P  # noqa: E402
import optimize_sort as O  # noqa: E402

OUT = P.OUT
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
QLIST = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0.3", "0.4", "0.5"])]
COST = 0.3


def per_stock_atr(d):
    """每只股票的「长期波动水平」：atr20 的全样本中位数。"""
    return d.groupby("code")["atr20"].median()


def shrink(d, q):
    """只保留长期 atr 中位数处于全市场最低 q 分位的股票。"""
    med = per_stock_atr(d)
    thr = med.quantile(q)
    keep = set(med[med <= thr].index)
    return d[d["code"].isin(keep)].copy(), thr, len(keep)


def net_stats(d):
    net = d["exit_ret"].to_numpy() - COST
    return len(d), float((net > 0).mean() * 100), float(net.mean()), float(np.median(net))


def run(df, tag, cal):
    tots, mins, taken = [], [], []
    for s in range(N):
        r = P.sim(df, cal, tag, seed=1000 + s)
        tots.append(r["tot"])
        taken.append(r["taken"])
    return dict(方案=tag, 均值=round(float(np.mean(tots)), 2), 标准差=round(float(np.std(tots)), 2),
                最小=round(float(np.min(tots)), 2), 最大=round(float(np.max(tots)), 2),
                成交=round(float(np.mean(taken)), 0))


def main():
    cal = P.cal_dates()
    base = O.load_all()
    n_stock = base["code"].nunique()
    days = base["date"].nunique()
    print(f"信号池 {len(base):,} 条 / {n_stock:,} 只 / {days} 天 / 日均 {len(base)/days:.1f} 条", flush=True)

    rows, sig_rows = [], []

    # A 原 R8
    old = pd.read_csv(os.path.join(OUT, "高胜率组合_信号.csv"), dtype={"code": str})
    old["entry_date"] = old["entry_date"].astype(str)
    old = old[(old["entry_date"] >= P.WIN[0]) & (old["entry_date"] <= P.WIN[1])]
    old["rk"] = old["rank_in_day"].fillna(0)
    n, wr, mn, md = net_stats(old)
    sig_rows.append(dict(方案="A 原 R8 组合", 条数=n, 日均=round(n / days, 1), 覆盖股票=old.code.nunique(),
                         净胜率=round(wr, 2), 净均值=round(mn, 3), 净中位=round(md, 3)))
    rows.append(run(P.enrich(old), "A 原 R8", cal))

    # B A-PLUS 全池 atr 升序 top5
    b = O.pick(O.make_rank(base.copy(), "atr"), 5)
    n, wr, mn, md = net_stats(b)
    sig_rows.append(dict(方案="B A-PLUS 全池 atr top5", 条数=n, 日均=round(n / days, 1),
                         覆盖股票=b.code.nunique(), 净胜率=round(wr, 2), 净均值=round(mn, 3),
                         净中位=round(md, 3)))
    rows.append(run(b, "B A-PLUS", cal))

    # C / D 池收缩
    for q in QLIST:
        sub, thr, nk = shrink(base, q)
        # C：atr 当日升序
        c = O.pick(O.make_rank(sub.copy(), "atr"), 5)
        n, wr, mn, md = net_stats(c)
        sig_rows.append(dict(方案=f"C 收缩{q:.0%} atr top5", 条数=n, 日均=round(n / days, 1),
                             覆盖股票=c.code.nunique(), 净胜率=round(wr, 2), 净均值=round(mn, 3),
                             净中位=round(md, 3)))
        rows.append(run(c, f"C 收缩{q:.0%}·atr5", cal))

        # D：D1 优先（组内再按 atr 升序）
        d = sub.copy()
        d["k"] = d["策略"].map({"D1": 0, "D2": 1, "K6": 2, "V3": 3}).fillna(9)
        d["k2"] = d.groupby("date")["atr20"].rank(pct=True)
        d = d.sort_values(["date", "k", "k2"])
        d["rank_in_day"] = d.groupby("date").cumcount() + 1
        d = d[d["rank_in_day"] <= 5].copy()
        d["rk"] = 0
        d["src"] = d["策略"]
        d = P.enrich(d)
        n, wr, mn, md = net_stats(d)
        sig_rows.append(dict(方案=f"D 收缩{q:.0%} D1优先", 条数=n, 日均=round(n / days, 1),
                             覆盖股票=d.code.nunique(), 净胜率=round(wr, 2), 净均值=round(mn, 3),
                             净中位=round(md, 3)))
        rows.append(run(d, f"D 收缩{q:.0%}·D1优", cal))

    print()
    print("=" * 100)
    print("逐笔（净口径，扣 0.3%）")
    print("=" * 100)
    print(pd.DataFrame(sig_rows).to_string(index=False))

    print()
    print("=" * 100)
    print(f"账户层（20 槽位、单笔 5%、¥10 万、蒙特卡洛 {N} 次）")
    print("=" * 100)
    acc = pd.DataFrame(rows)
    print(acc.to_string(index=False))

    pd.DataFrame(sig_rows).to_csv(os.path.join(OUT, "池收缩_逐笔.csv"), index=False, encoding="utf-8-sig")
    acc.to_csv(os.path.join(OUT, "池收缩_账户.csv"), index=False, encoding="utf-8-sig")
    print(f"\n已写出 output/池收缩_逐笔.csv、池收缩_账户.csv（蒙特卡洛 {N} 次）")


if __name__ == "__main__":
    main()
