# -*- coding: utf-8 -*-
"""规则实验台：在已有信号上逐条评估「加这条过滤后」的表现。

思路：不重跑回测，直接给每条历史信号算候选特征（断头铡刀/2+3区间/换手率/巨量…），
      再看「剔除命中该特征的信号」后，剩余样本的胜率/均值怎么变。

用法:
  python scripts/rule_lab.py --strategy v3
  python scripts/rule_lab.py --strategy d1
输出: output/规则实验/{strategy}.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402


def load_universe(d):
    u = pd.read_csv(d.universe, dtype=str).set_index("symbol")
    cap = pd.read_csv(d.float_cap, dtype={"ticker": str}).set_index("ticker")["nmc_wan"]
    return u, cap


def features_for(d, code, dates, cap_wan):
    """给该股票的这些日期算候选特征。"""
    bars = engine.load_bars(d.bars, code)
    if bars is None:
        return None
    f = (bars["adjclose"] / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    C = bars["adjclose"].to_numpy(float)
    O = (bars["open"].astype(float) * f).to_numpy()
    H = (bars["high"].astype(float) * f).to_numpy()
    L = (bars["low"].astype(float) * f).to_numpy()
    V = bars["volume"].fillna(0).to_numpy(float)
    raw = bars["close"].to_numpy(float)
    n = len(C)
    ma10 = pd.Series(C).rolling(10).mean().to_numpy()
    ma20 = pd.Series(C).rolling(20).mean().to_numpy()
    ma30 = pd.Series(C).rolling(30).mean().to_numpy()
    ma60 = pd.Series(C).rolling(60).mean().to_numpy()
    ma120 = pd.Series(C).rolling(120).mean().to_numpy()
    vma5 = pd.Series(V).rolling(5).mean().to_numpy()
    pct = pd.Series(C).pct_change().to_numpy()
    hi60 = pd.Series(C).rolling(60).max().to_numpy()
    pos = {x: i for i, x in enumerate(bars["date"].astype(str))}
    out = {}
    # 逐日先算「事件」，再取过去 N 日内是否出现
    yin_all = C < O
    vr_all = V / pd.Series(vma5)
    pct_all = pd.Series(pct)
    e6_day = (yin_all & (pct_all < -0.03) & (vr_all >= 1.5)
              & (C < ma30) & (C < ma60) & (np.roll(C, 1) > np.roll(ma30, 1)))
    e6_day = pd.Series(e6_day).fillna(False).rolling(5).max().fillna(False).to_numpy(bool)
    turn_all = np.where(np.isfinite(cap_wan) and cap_wan > 0,
                        raw * V / (cap_wan * 1e4), np.nan)
    hot_day = pd.Series((pct_all >= 0.095) & (pd.Series(turn_all) >= 0.15)
                        & ((C / pd.Series(C).shift(60) - 1) >= 0.30))
    hot_day = hot_day.fillna(False).rolling(10).max().fillna(False).to_numpy(bool)

    for dt in dates:
        i = pos.get(str(dt))
        if i is None or i < 60:
            continue
        yang, yin = C[i] > O[i], C[i] < O[i]
        vr = V[i] / vma5[i] if vma5[i] else np.nan
        f6 = {
            # P0-1 断头铡刀（30/60 版）—— 过去 5 日内出现过
            "e6_近5日断头铡刀": bool(e6_day[i]),
            # P0-2 2+3 区间：C > MA60 > MA120
            "r23_在2加3区间": bool(np.isfinite(ma120[i]) and C[i] > ma60[i] > ma120[i]),
            # P0-3 高位涨停 + 高换手
            "hot_近10日高位涨停高换手": bool(hot_day[i]),
            # P1-4 巨量突破
            "big_巨量突破": bool(vr >= 4 and pct[i] >= 0.05 and C[i] >= hi60[i] * 0.995
                            and np.isfinite(ma120[i]) and C[i] > ma60[i] > ma120[i]),
            # 参考：换手率本身
            "turnover_5p": bool(np.isfinite(turn_all[i]) and turn_all[i] >= 0.05),
            "turnover_10p": bool(np.isfinite(turn_all[i]) and turn_all[i] >= 0.10),
        }
        out[str(dt)] = f6
    return out


def summarize(df, mask, label):
    sub = df[mask]
    rest = df[~mask]
    return {"过滤规则": label, "命中": int(mask.sum()), "命中占比%": round(mask.mean() * 100, 1),
            "命中_胜率%": round((sub["exit_ret"] > 0).mean() * 100, 1) if len(sub) else np.nan,
            "命中_均值%": round(sub["exit_ret"].mean(), 2) if len(sub) else np.nan,
            "剩余_胜率%": round((rest["exit_ret"] > 0).mean() * 100, 1),
            "剩余_均值%": round(rest["exit_ret"].mean(), 2),
            "剩余_30日均值%": round(rest["r30"].mean(), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="v3", choices=["v3", "d1"])
    a = ap.parse_args()
    d = mdirs("A股", create=True)
    u, cap = load_universe(d)
    outdir = os.path.join(d.output, "规则实验")
    os.makedirs(outdir, exist_ok=True)

    if a.strategy == "v3":
        sig = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
        ex = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
        sig["date"] = sig["date"].astype(str)
        ex["date"] = ex["date"].astype(str)
        sig = sig.merge(ex[["code", "date", "exit_ret"]], on=["code", "date"], how="left")
        sig["code"] = sig["symbol"]
    else:
        sig = pd.read_csv(os.path.join(d.output, "MA60策略", "signals_d1.csv"), dtype={"code": str})
        sig["date"] = sig["date"].astype(str)
    sig = sig.dropna(subset=["exit_ret"]).reset_index(drop=True)
    print(f"[{a.strategy}] 信号 {len(sig)} 条 / 股票 {sig['code'].nunique()}")

    # 逐票算特征
    keys = ["e6_近5日断头铡刀", "r23_在2加3区间", "hot_近10日高位涨停高换手",
            "big_巨量突破", "turnover_5p", "turnover_10p"]
    feat = {k: np.zeros(len(sig), dtype=bool) for k in keys}
    for code, g in sig.groupby("code"):
        ticker = str(code).split(".")[0]
        cap_wan = float(cap.get(ticker, np.nan)) if ticker in cap.index else np.nan
        fmap = features_for(d, code, g["date"].tolist(), cap_wan)
        if not fmap:
            continue
        for idx in g.index:
            f6 = fmap.get(str(sig.at[idx, "date"]))
            if not f6:
                continue
            for k in keys:
                feat[k][idx] = f6[k]

    base = {"过滤规则": "基线（不过滤）", "命中": 0, "命中占比%": 0,
            "命中_胜率%": np.nan, "命中_均值%": np.nan,
            "剩余_胜率%": round((sig.exit_ret > 0).mean() * 100, 1),
            "剩余_均值%": round(sig.exit_ret.mean(), 2),
            "剩余_30日均值%": round(sig.r30.mean(), 2)}
    rows = [base]
    for k in keys:
        rows.append(summarize(sig, pd.Series(feat[k]), k))
    # 组合：E6 + 2+3 同时作为过滤
    combo = (pd.Series(feat["e6_近5日断头铡刀"])
             | ~pd.Series(feat["r23_在2加3区间"])
             | pd.Series(feat["turnover_5p"]))
    rows.append(summarize(sig, combo, "剔除 断头铡刀∨不在2+3∨换手≥5%"))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(outdir, f"{a.strategy}.csv"), index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
