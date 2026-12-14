"""A股 过滤规则联合验证：把单因子结论交叉叠加，检查是否仍成立（防过拟合）。

用法: python scripts/verify_ashare_filters.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scan_ashare_factors import STRATS, load_ms, prep, stat  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")


def q(d, col, p):
    return d[col].quantile(p)


def rules_for(name, d):
    """返回 {规则名: 布尔掩码}。阈值一律用全样本分位，避免用未来信息挑最优。"""
    r = {}
    a60 = q(d, "atr20", 0.6) if "atr20" in d else np.nan
    g60 = q(d, "gain60", 0.6) if "gain60" in d else np.nan

    if "atr20" in d:
        r["低波动 atr≤P60"] = d["atr20"] <= a60
    if "gain60" in d:
        r["不追高 g60≤P60"] = d["gain60"] <= g60
    if "atr20" in d and "gain60" in d:
        r["双因子叠加"] = (d["atr20"] <= a60) & (d["gain60"] <= g60)

    if name == "V3" and "dist_ma60" in d:
        r["位置 3~8.5%"] = d["dist_ma60"].between(3.0, 8.5)
        r["三条件全中"] = (d["atr20"] <= a60) & (d["gain60"] <= g60) & d["dist_ma60"].between(3.0, 8.5)
    if name == "D1" and "dist_ma60" in d:
        r["贴身 0.2~0.6%"] = d["dist_ma60"].between(0.2, 0.6)
        r["三条件全中"] = (d["atr20"] <= a60) & (d["gain60"] <= g60) & d["dist_ma60"].between(0.2, 0.6)
        r["拥挤度≤30"] = d["crowd"] <= 30
        r["拥挤+双因子"] = (d["atr20"] <= a60) & (d["gain60"] <= g60) & (d["crowd"] <= 30)
    if name == "D2" and "dist_ma60" in d:
        r["离MA60≥1.5%"] = d["dist_ma60"] >= 1.5
        r["三条件全中"] = (d["atr20"] <= a60) & (d["gain60"] <= g60) & (d["dist_ma60"] >= 1.5)
    if name == "K6" and "dist_ma60" in d:
        r["深跌≤-4%"] = d["dist_ma60"] <= -4.0
        r["高波动atr≥P60"] = d["atr20"] >= a60
        r["深跌+高波动"] = (d["dist_ma60"] <= -4.0) & (d["atr20"] >= a60)
    return r


def line(label, sub, base):
    st = stat(sub)
    if not st:
        return None
    keep = st["n"] / base["n"] * 100
    return dict(规则=label, n=st["n"], 留存=round(keep, 1), 净胜率=st["wr"],
                d胜率=round(st["wr"] - base["wr"], 2), 净均值=st["mean"],
                d均值=round(st["mean"] - base["mean"], 3))


def main():
    ms, _ = load_ms()
    allrows = []
    for name, (p, ep) in STRATS.items():
        d = prep(p, ep, ms)
        if d is None:
            continue
        base = stat(d)
        print("=" * 78)
        print("%s  基线 %d 条 / 净胜率 %.2f%% / 净均值 %+.3f%%" % (name, base["n"], base["wr"], base["mean"]))
        print("-" * 78)
        print("%-22s %7s %7s %8s %8s %9s %8s" % ("规则", "条数", "留存%", "净胜率", "Δ胜率", "净均值", "Δ均值"))
        rr = rules_for(name, d)
        for lab, mask in rr.items():
            for tag, sub in (("全样本", d[mask]), ("强市", d[mask & d["strong"]]), ("弱市", d[mask & ~d["strong"]])):
                r = line(lab, sub, base if tag == "全样本" else stat(d[d["strong"]] if tag == "强市" else d[~d["strong"]]))
                if not r:
                    continue
                r.update(策略=name, 口径=tag)
                allrows.append(r)
                if tag == "全样本":
                    print("%-22s %7d %6.1f%% %7.2f%% %+7.2f %+8.3f%% %+8.3f"
                          % (r["规则"], r["n"], r["留存"], r["净胜率"], r["d胜率"], r["净均值"], r["d均值"]))
                elif r["d均值"] > 0.15:
                    print("    └ %-4s %6d %6.1f%% %7.2f%% %+7.2f %+8.3f%% %+8.3f"
                          % (tag, r["n"], r["留存"], r["净胜率"], r["d胜率"], r["净均值"], r["d均值"]))
        print()
    pd.DataFrame(allrows).to_csv(os.path.join(OUT, "过滤规则验证.csv"), index=False, encoding="utf-8-sig")
    print("已写出 output/过滤规则验证.csv")


if __name__ == "__main__":
    main()
