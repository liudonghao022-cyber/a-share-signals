# -*- coding: utf-8 -*-
"""弱市反弹策略：指数跌破 MA200 时，在超跌止跌的个股上做逆势短打。

与「趋势类」（V3/D1/D2，要求 C > MA60）完全独立的一套规则：

  市场条件   弱势市场：等权全市场指数 < MA200 **或** 上证指数 < MA200（任一为弱即算）
             —— 美股原版是「等权 or SPY」，A股 把 SPY 换成上证指数（2026-12-14）
             且 等权指数当日跌幅 > -1%（不在暴跌当天接飞刀）
  个股条件   距 MA200 ≤ -20%（深跌）、20 日跌幅 ≤ -12% 或 RSI14 ≤ 30（短期急跌/超卖）
             —— 2026-12-13 美股收紧档同步：原 -15% / -8% 或 RSI35 净值差，
                必须「深跌且短期急跌」同时收紧才有效。
             当日收阳，且 长下影 ≥ 0.4 / 看涨吞没 / 收盘站回布林下轨
             量能确认：量比 ≥ 1.2，或 前一日缩量到 0.6 以下
             当日跌幅 > -8%（还在崩的不接）、ATR ≤ 6%（太野的不碰）
             A股 专有：换手率 ≤ 5%（成交额/流通市值），剔除 ST / 一字板
  成交条件   次日开盘价，高开 ≥ 1% 不采样；次日一字涨停买不到则放弃

  出场       止损 = 信号日最低价 − 0.3×ATR（跌破止跌 K 线低点即认错）
             止盈 = 入场价 + 2 × 止损距离（盈亏比 2:1），单笔硬顶 +8%
             到期 = 持有 10 个交易日；A股 T+1，建仓当天不卖

输出 output/弱市反弹_信号.csv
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

HOLD = 10
SL_PAD = 0.3        # 止损 = 信号日低点 − 0.3×ATR
TP_MULT = 2.0       # 止盈 = 2 × 止损距离
TP_CAP = 8.0        # 单笔止盈上限（%）：与趋势单统一，最多赚 8%
TOP_N = 8           # 每天最多几只
MIN_DMA200 = -20.0  # 个股距 MA200 上限（%），必须深跌（2026-12-14 由 -15 收紧，对齐美股定稿）
MAX_R20 = -0.12     # 20 日跌幅上限（原 -0.08）：深跌还不够，要「短期急跌」
MAX_RSI = 30.0      # RSI14 上限，超卖才接（原 35）
IDX_D1_MIN = -1.0   # 指数当日跌幅下限（%），低于此值不买
MAX_GAP = 0.01      # 次日高开 ≥1% 不采样
MAX_TURNOVER = 0.05  # 换手率上限


def main():
    p = profiles.get("A股-V3")
    d = mdirs("A股", create=True)

    # 流通市值（万元）：换手率 = 成交额 / 流通市值
    nmc = {}
    if os.path.exists(d.float_cap):
        cdf = pd.read_csv(d.float_cap, dtype={"ticker": str})
        nmc = {r["ticker"]: float(r["nmc_wan"]) for _, r in cdf.iterrows()}

    univ = pd.read_csv(d.universe, dtype=str).dropna(subset=["symbol"])
    meta = {r["symbol"]: {"name": r.get("name", ""), "ticker": r.get("ticker", ""),
                          "board": r.get("board", ""), "nmc_wan": nmc.get(r.get("ticker", ""))}
            for _, r in univ.iterrows()}

    ms = pd.read_csv(os.path.join(d.output, "市场状态.csv"), dtype={"date": str})
    ms["d1"] = (ms["index"] / ms["index"].shift(1) - 1) * 100
    weak_ew = dict(zip(ms["date"], ~ms["ok"].astype(bool)))
    d1map = dict(zip(ms["date"], ms["d1"]))
    # 市场层：等权 或 上证 任一跌破 MA200 就算弱势市场（美股原版是 ew or SPY）
    _ip = os.path.join(d.output, "市场状态_上证.csv")
    if os.path.exists(_ip):
        sp = pd.read_csv(_ip, dtype={"date": str})
        weak_idx = dict(zip(sp["date"], ~sp["ok"].astype(bool)))
    else:
        print("！缺少 市场状态_上证.csv，弱市判定只用等权口径")
        weak_idx = {}
    weak = {dt: bool(weak_ew.get(dt, False) or weak_idx.get(dt, False))
            for dt in set(weak_ew) | set(weak_idx)}

    syms = sorted({s for s in meta if os.path.exists(
        os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))})
    print(f"{len(syms)} 只…", flush=True)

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
        C = dd["C"]; O = dd["O"]; H = dd["H"]; L = dd["L"]
        ma20 = dd["MA20"]
        ma200 = C.rolling(200).mean()
        sd20 = C.rolling(20).std()
        bbl = ma20 - 2 * sd20
        r20 = C / C.shift(20) - 1
        diff = C.diff()
        up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        prevC = C.shift(1)
        tr = pd.concat([H - L, (H - prevC).abs(), (L - prevC).abs()], axis=1).max(axis=1)
        atr_pct = tr.rolling(20).mean() / prevC
        vma5 = dd["V"].rolling(5).mean()
        vr = dd["V"] / vma5.replace(0, np.nan)
        rng = (H - L).replace(0, np.nan)
        lower_sh = (np.minimum(O, C) - L) / rng
        is_yang = C > O
        engulf = is_yang & (C > O.shift(1)) & (O < C.shift(1)) & (C.shift(1) < O.shift(1))
        back_in = (C > bbl) & (C.shift(1) <= bbl.shift(1))
        # A股 换手率（成交额 / 流通市值）
        _nmc = meta[sym].get("nmc_wan")
        if _nmc and _nmc == _nmc and _nmc > 0:
            turnover = (dd["raw"] * dd["V"]) / (float(_nmc) * 1e4)
        else:
            turnover = pd.Series(np.nan, index=dd.index)

        dates = dd["date"].astype(str)
        okw = pd.Series([weak.get(x, False) for x in dates], index=dd.index)
        okidx = pd.Series([bool(weak_idx.get(x, False)) for x in dates], index=dd.index)
        d1s = pd.Series([d1map.get(x, np.nan) for x in dates], index=dd.index)
        dma200 = C / ma200 - 1
        ok = ((dd["raw"] >= p.min_price) & (dd["adv20"] >= p.min_adv) & (dd["bar_no"] >= 120)
              & (~dd["excluded"].fillna(False))
              & (~dd["yizi"].fillna(False))
              & okw.fillna(False)
              & (d1s > IDX_D1_MIN)
              & (dma200 <= MIN_DMA200 / 100)
              & ((r20 <= MAX_R20) | (rsi <= MAX_RSI))
              & is_yang
              & ((lower_sh >= 0.4) | engulf | back_in)
              & ((vr >= 1.2) | (vr.shift(1) <= 0.6))
              & (dd["pct"] > -0.08)
              & (atr_pct <= 0.06)
              & ((turnover.isna()) | (turnover <= MAX_TURNOVER)))
        idx = np.flatnonzero(np.asarray(ok.fillna(False), dtype=bool))
        if len(idx) == 0:
            continue
        Oa, Ha, La, Ca = O.to_numpy(float), H.to_numpy(float), L.to_numpy(float), C.to_numpy(float)
        Aa = atr_pct.to_numpy(float)
        dna = dma200.to_numpy(float)
        r20a = r20.to_numpy(float)
        dta = dates.to_numpy()
        for i in idx:
            j = i + 1
            if j >= len(Ca):
                continue
            entry = Oa[j]
            if entry <= 0 or Oa[j] / Ca[i] - 1 >= MAX_GAP:
                continue
            # 次日一字涨停（买不到）
            if (Ha[j] - La[j]) / max(Oa[j], 1e-9) < 0.005 and Ca[j] > Oa[j]:
                continue
            sl = La[i] - SL_PAD * Aa[i] * Ca[i]
            sl = min(sl, entry * 0.97)                  # 至少留 3% 空间
            if sl >= entry:
                continue
            risk = (entry - sl) / entry
            tp = entry * min(1 + TP_MULT * risk, 1 + TP_CAP / 100)
            exit_ret = exit_day = exit_way = None
            exit_date = ""
            # A股 T+1：建仓当天不卖，从 j+1 开始判定
            for m in range(j + 1, min(j + HOLD, len(Ca))):
                if La[m] <= sl:                          # 先看止损
                    px = Oa[m] if Oa[m] <= sl else sl
                    exit_ret = (px / entry - 1) * 100
                    exit_day = m - j
                    exit_way = "止损"
                    exit_date = dta[m]
                    break
                if Ha[m] >= tp:
                    px = Oa[m] if Oa[m] >= tp else tp
                    exit_ret = (px / entry - 1) * 100
                    exit_day = m - j
                    exit_way = "止盈"
                    exit_date = dta[m]
                    break
            if exit_ret is None:
                if j + HOLD - 1 >= len(Ca):
                    exit_ret = (Ca[-1] / entry - 1) * 100
                    exit_day = len(Ca) - j - 1
                    exit_way = "持有中"
                    exit_date = dta[-1]
                else:
                    m = j + HOLD - 1
                    exit_ret = (Ca[m] / entry - 1) * 100
                    exit_day = m - j
                    exit_way = "到期"
                    exit_date = dta[m]
            rows.append(dict(
                code=meta[sym].get("ticker", sym), symbol=sym, name=name,
                date=dta[i], entry_date=dta[j] if j < len(dta) else "",
                close=Ca[i], entry=entry,
                sl=sl, tp=tp, sl_pct=(sl / entry - 1) * 100, tp_pct=(tp / entry - 1) * 100,
                risk=risk * 100, atr=Aa[i] * 100,
                r20=r20a[i] * 100, dma200=dna[i] * 100,
                lower_sh=lower_sh.iloc[i], vr=vr.iloc[i], rsi=rsi.iloc[i],
                turnover=(turnover.iloc[i] * 100 if np.isfinite(turnover.iloc[i]) else None),
                exit_date=exit_date, exit_day=exit_day, exit_way=exit_way, exit_ret=exit_ret,
                score=float(lower_sh.iloc[i] * 0.5 + min(vr.iloc[i], 3) / 3 * 0.3
                            + min(-r20a[i] / 0.3, 1) * 0.2),
                mkt_weak=int(bool(okw.iloc[i])),
                mkt_ew=int(bool(weak_ew.get(dta[i], False))),
                mkt_idx=int(bool(okidx.iloc[i])),
                idx_d1=float(d1s.iloc[i]) if np.isfinite(d1s.iloc[i]) else None,
                px=float(dd["raw"].iloc[i]), adv20=float(dd["adv20"].iloc[i]),
                bno=int(dd["bar_no"].iloc[i]), yang=int(bool(is_yang.iloc[i])),
                lsh=float(lower_sh.iloc[i]), eng=int(bool(engulf.iloc[i])),
                bkn=int(bool(back_in.iloc[i])), vr0=float(vr.iloc[i]),
                vr1=float(vr.shift(1).iloc[i]) if np.isfinite(vr.shift(1).iloc[i]) else None,
                pct=float(dd["pct"].iloc[i]) * 100,
            ))
        if k % 1000 == 0:
            print(f"  {k}/{len(syms)} 信号 {len(rows)} {time.time()-t0:.0f}s", flush=True)

    r = pd.DataFrame(rows)
    if len(r) == 0:
        print("无信号")
        return
    r = (r.sort_values(["date", "score"], ascending=[True, False])
          .groupby("date", sort=False).head(TOP_N).reset_index(drop=True))
    r.to_csv(os.path.join(d.output, "弱市反弹_信号.csv"), index=False, encoding="utf-8-sig")

    done = r[r["exit_ret"].notna() & (r["exit_way"] != "持有中")]
    print(f"\n弱市反弹信号 {len(r)} 条，覆盖 {r['date'].nunique()} 天")
    print(f"  胜率 {(done['exit_ret']>0).mean()*100:.1f}%  均值 {done['exit_ret'].mean():+.3f}%  "
          f"中位 {done['exit_ret'].median():+.2f}%")
    print(f"  止损 {done['sl_pct'].median():.2f}%  止盈 {done['tp_pct'].median():.2f}%  "
          f"风险 {done['risk'].median():.2f}%  持有 {done['exit_day'].mean():.1f}日")
    print(done.groupby("exit_way").agg(n=("exit_ret", "size"), 均值=("exit_ret", "mean"),
                                       胜率=("exit_ret", lambda x: (x > 0).mean() * 100)).round(2).to_string())


if __name__ == "__main__":
    main()
