# -*- coding: utf-8 -*-
"""流动性扫荡（Liquidity Sweep）反转做多 —— 从美股仓库移植到 A股。

方法论：做市商 + 订单流体系里的「流动性」——止损单堆积、行情愿意去「取」的那一池子单子。
本地无 DOM/分钟数据，按其体系通行的 SMC 口径做**日线代理**：

  [流动性池]  前 N=20 日最低价 Lmin.shift(1)  ← 下方卖方流动性（多头止损聚集）
  [扫荡]      当日最低 L < 流动性池           ← 价格刺破、触发止损、取走流动性
  [收复]      当日收盘 C > 流动性池           ← 扫完快速收回＝假破，非有效跌破
  [影线]      下影 / 振幅 ≥ 0.4               ← 长下影＝被扫后强力接回
  [收阳]      C > O
  [量能]      量比 vr ≥ 1.2                   ← 放量＝止损单被触发、有主动成交
  [不接飞刀]  当日跌幅 > -8%

A股 适配（相对美股原版）：
  · 换手率 ≤ 5%（成交额/流通市值），剔除 ST / 一字板
  · 次日一字涨停（开盘=最高=最低且收阳）买不到，放弃
  · T+1：建仓当天不卖，出场判定从 j+1 开始

入场：次日开盘，高开 ≥1% 放弃（短线反转口径，与弱市反弹一致）。
出场：+8% 止盈 / −15% 止损 / 30 日到期（趋势单统一口径）；同日双触按止损。
净口径：毛收益 − 0.3%（双边成本）。

用法: python scripts/build_liquidity_sweep.py
输出: output/流动性扫荡_信号.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine, profiles  # noqa: E402
from lib.indicators import build  # noqa: E402
from lib.paths import mdirs  # noqa: E402

# ── 定稿参数（与美股 A 档一致）──
LOOKBACK = 20       # 流动性池回看窗口（前 N 日最低）
MIN_LOWER_SHADOW = 0.4   # 下影 / 振幅门槛
MIN_VR = 1.2        # 量比门槛
MAX_GAP = 0.01      # 次日高开 ≥1% 放弃
TP_PCT = 8.0        # 止盈 %
SL_PCT = 15.0       # 止损 %
HOLD = 30           # 持有上限（交易日）
COST = 0.3          # 双边成本 %
MAX_TURNOVER = 0.05  # A股：换手率上限


def main():
    p = profiles.get("A股-V3")
    d = mdirs("A股", create=True)

    nmc = {}
    if os.path.exists(d.float_cap):
        cdf = pd.read_csv(d.float_cap, dtype={"ticker": str})
        nmc = {r["ticker"]: float(r["nmc_wan"]) for _, r in cdf.iterrows()}

    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    meta = {r["symbol"]: {"name": r.get("name", ""), "ticker": r.get("ticker", ""),
                          "nmc_wan": nmc.get(r.get("ticker", ""))}
            for _, r in univ.iterrows()}
    syms = sorted({s for s in meta if os.path.exists(
        os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))})
    print(f"流动性扫荡 · {len(syms)} 只…", flush=True)

    rows = []
    t0 = time.time()
    for k, sym in enumerate(syms, 1):
        df = engine.load_bars(d.bars, sym)
        if df is None:
            continue
        try:
            dd = build(df, p)
        except Exception:  # noqa: BLE001
            continue
        if len(dd) < 140:
            continue
        name = str(meta[sym].get("name", "") or "")
        if p.exclude_st and ("ST" in name.upper() or "退" in name):
            continue
        C, O, H, L, V = dd["C"], dd["O"], dd["H"], dd["L"], dd["V"]
        rng = (H - L).replace(0, np.nan)
        lower_sh = (np.minimum(O, C) - L) / rng
        vr = V / dd["VMA5"].replace(0, np.nan)
        prior_low = L.rolling(LOOKBACK).min().shift(1)   # 下方卖方流动性池
        _nmc = meta[sym].get("nmc_wan")
        if _nmc and _nmc == _nmc and _nmc > 0:
            turnover = (dd["raw"] * V) / (float(_nmc) * 1e4)
        else:
            turnover = pd.Series(np.nan, index=dd.index)
        ok = ((dd["raw"] >= p.min_price) & (dd["adv20"] >= p.min_adv) & (dd["bar_no"] >= 120)
              & (~dd["excluded"].fillna(False))
              & (~dd["yizi"].fillna(False))
              & (dd["pct"] > -0.08)            # 不在单边暴跌当天接飞刀
              & (C > O)                        # 收阳＝反转确认
              & (L < prior_low)                # 刺破流动性池（扫荡）
              & (C > prior_low)                # 收盘收复（假破）
              & (lower_sh >= MIN_LOWER_SHADOW) # 长下影
              & (vr >= MIN_VR)                 # 放量确认
              & ((turnover.isna()) | (turnover <= MAX_TURNOVER)))
        idx = np.flatnonzero(np.asarray(ok.fillna(False), dtype=bool))
        if len(idx) == 0:
            continue
        Ca, Oa, Ha, La = (C.to_numpy(float), O.to_numpy(float),
                          H.to_numpy(float), L.to_numpy(float))
        dta = dd["date"].astype(str).to_numpy()
        pla = prior_low.to_numpy(float)
        lsa = lower_sh.to_numpy(float)
        vra = vr.to_numpy(float)
        n = len(Ca)

        for i in idx:
            j = i + 1
            if j >= n:
                continue
            entry = Oa[j]
            if entry <= 0 or Oa[j] / Ca[i] - 1 >= MAX_GAP:
                continue
            # A股：次日一字涨停（开盘=最高=最低且收阳）买不到
            if (Ha[j] - La[j]) / max(Oa[j], 1e-9) < 0.005 and Ca[j] > Oa[j]:
                continue
            tp = entry * (1 + TP_PCT / 100)
            sl = entry * (1 - SL_PCT / 100)
            exit_ret = exit_day = exit_way = None
            exit_date = ""
            # A股 T+1：建仓当天不卖，从 j+1 开始判定
            for m in range(j + 1, min(j + 1 + HOLD, n)):
                if La[m] <= sl:                       # 止损优先
                    px = Oa[m] if Oa[m] <= sl else sl
                    exit_ret = (px / entry - 1) * 100
                    exit_day, exit_way, exit_date = m - j, "止损", dta[m]
                    break
                if Ha[m] >= tp:
                    px = Oa[m] if Oa[m] >= tp else tp
                    exit_ret = (px / entry - 1) * 100
                    exit_day, exit_way, exit_date = m - j, "止盈", dta[m]
                    break
            if exit_ret is None:
                if j + HOLD >= n:
                    exit_ret = (Ca[-1] / entry - 1) * 100
                    exit_day, exit_way, exit_date = n - j - 1, "持有中", dta[-1]
                else:
                    m = j + HOLD
                    exit_ret = (Ca[m] / entry - 1) * 100
                    exit_day, exit_way, exit_date = HOLD, "到期", dta[m]
            # 分数：下影越长、放量越足、收复越强 → 排名越前
            reclaim_pct = (Ca[i] / pla[i] - 1) * 100
            score = (float(lsa[i]) * 0.5 + min(float(vra[i]), 3) / 3 * 0.3
                     + min(reclaim_pct / 3, 1) * 0.2)
            rows.append(dict(
                code=meta[sym].get("ticker", sym), symbol=sym, name=name,
                date=dta[i], entry_date=dta[j],
                close=round(float(Ca[i]), 4), entry=round(float(entry), 4),
                prior_low=round(float(pla[i]), 4),
                lower_sh=round(float(lsa[i]), 3),
                vr=round(float(vra[i]), 3) if np.isfinite(vra[i]) else None,
                reclaim_pct=round(reclaim_pct, 2),
                turnover=(round(float(turnover.iloc[i]) * 100, 2)
                          if np.isfinite(turnover.iloc[i]) else None),
                tp=round(tp, 4), sl=round(sl, 4),
                tp_pct=TP_PCT, sl_pct=-SL_PCT,
                exit_date=exit_date, exit_day=exit_day, exit_way=exit_way,
                exit_ret=round(exit_ret, 3), net_ret=round(exit_ret - COST, 3),
                score=round(score * 100, 1),
                px=float(dd["raw"].iloc[i]), adv20=float(dd["adv20"].iloc[i]),
                bno=int(dd["bar_no"].iloc[i]), pct=float(dd["pct"].iloc[i]) * 100,
            ))
        if k % 1000 == 0:
            print(f"  {k}/{len(syms)} 信号 {len(rows)} {time.time()-t0:.0f}s", flush=True)

    r = pd.DataFrame(rows)
    if r.empty:
        print("无信号")
        return
    r = r.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)
    out = os.path.join(d.output, "流动性扫荡_信号.csv")
    r.to_csv(out, index=False, encoding="utf-8-sig")

    done = r[(r["exit_way"] != "持有中") & r["exit_ret"].notna()]
    print(f"\n流动性扫荡 {len(r)} 条，覆盖 {r['date'].nunique()} 天  "
          f"{r['date'].min()}~{r['date'].max()}")
    print(f"  净胜率 {(done['net_ret']>0).mean()*100:.2f}%  净均值 {done['net_ret'].mean():+.3f}%  "
          f"净中位 {done['net_ret'].median():+.2f}%")
    print(f"  止盈 {(done['exit_way']=='止盈').mean()*100:.1f}%  "
          f"止损 {(done['exit_way']=='止损').mean()*100:.1f}%  "
          f"到期 {(done['exit_way']=='到期').mean()*100:.1f}%")
    print(done.groupby("exit_way").agg(n=("net_ret", "size"), 净均值=("net_ret", "mean"),
                                       净胜率=("net_ret", lambda x: (x > 0).mean() * 100)).round(2).to_string())
    rob = done[done["net_ret"].abs() <= 25]
    print(f"  稳健净均值(剔|net|>25%, 剔{len(done)-len(rob)}条): {rob['net_ret'].mean():+.3f}%  "
          f"胜率 {(rob['net_ret']>0).mean()*100:.2f}%")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
