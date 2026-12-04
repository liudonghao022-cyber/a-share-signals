# -*- coding: utf-8 -*-
"""按 `A股/系统说明.md`（V3 规则）在 A股 全市场跑回测。

用法:
  python scripts/run_v3.py                 # 全市场
  python scripts/run_v3.py --limit 200     # 抽 200 只冒烟
  python scripts/run_v3.py --start 2015-01-01

输出（全部在 A股/output/v3/ 下，不动老口径的 output/*.csv）:
  signals_v3.csv       信号主表（含清仓结果）
  持仓路径.csv         每条信号的 d1~d30 收益路径
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine, profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

OUT = "v3"
# 止盈/止损网格：7 × 6（含 -20% 止损，覆盖当前 +8/-20 基线）
GRID_TP = [3, 4, 5, 6, 8, 10, 15]
GRID_SL = [5, 8, 10, 12, 15, 20]
GRID = [(tp, sl) for tp in GRID_TP for sl in GRID_SL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-04-01")
    ap.add_argument("--end", default="2026-11-26")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--profile", default="v3")
    ap.add_argument("--tp", type=float, default=None, help="覆盖止盈线，如 0.08")
    ap.add_argument("--sl", type=float, default=None, help="覆盖止损线，如 0.20")
    args = ap.parse_args()

    p = profiles.get("A股", args.profile)
    if args.tp is not None:
        p.take_profit = args.tp
    if args.sl is not None:
        p.stop_loss = args.sl
    d = mdirs("A股", create=True)
    outdir = os.path.join(d.output, OUT)
    os.makedirs(outdir, exist_ok=True)

    univ = pd.read_csv(d.universe, dtype=str)
    univ = univ[univ["symbol"].notna() & (univ["symbol"].str.strip() != "")]

    caps = {}
    if os.path.exists(d.float_cap):
        cdf = pd.read_csv(d.float_cap, dtype={"ticker": str})
        caps = {r["ticker"]: float(r["nmc_wan"]) for _, r in cdf.iterrows()}

    info = {r["symbol"]: {"market": r["market"], "board": r["board"], "name": r["name"],
                          "ticker": r["ticker"], "nmc_wan": caps.get(r["ticker"])}
            for _, r in univ.iterrows()}
    have = sorted(s for s in info
                  if os.path.exists(os.path.join(d.bars, s.replace("/", "_") + ".csv.gz")))
    if args.limit:
        have = have[: args.limit]

    print(f"[{p.name}] 股票 {len(info)}，有数据 {len(have)}", flush=True)
    print(f"  准入: 价格 {p.min_price:g}~{p.max_price:g} | ADV20≥{p.min_adv:,.0f} | "
          f"ATR20≤{p.atr20_max:.0%} | 距MA60≤{p.dist_ma60_max:.0%} | 60日涨幅≤{p.gain60_max:.0%} | "
          f"冷却 {p.cooldown_days}日", flush=True)
    print(f"  清仓: +{p.take_profit:.0%} / -{p.stop_loss:.0%} / {p.max_hold}日 | "
          f"K7 箱体 {p.box_lookback}根 高≤{p.box_height_max:.0%}", flush=True)

    t0, out = time.time(), []
    for k, sym in enumerate(have, 1):
        r = engine.signal_rows_v3(d.bars, sym, info[sym], p, args.start, args.end,
                                  grid_pairs=GRID)
        if r:
            out.extend(r)
        if k % 500 == 0:
            print(f"  {k}/{len(have)} 信号 {len(out)} {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(out)
    if df.empty:
        print("无信号")
        return
    df = df.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)

    # 35 组网格结果单独存 npz（避免 CSV 过宽）
    if "grid_ret" in df.columns:
        grets = np.vstack(df.pop("grid_ret").map(np.asarray).values).astype("float32")
        ghold = np.vstack(df.pop("grid_hold").map(np.asarray).values).astype("float32")
        np.savez_compressed(os.path.join(outdir, "grid_ret.npz"),
                            ret=grets, hold=ghold, tp=np.array([g[0] for g in GRID]),
                            sl=np.array([g[1] for g in GRID]))

    path_cols = [c for c in df.columns if c.startswith("d") and c[1:].isdigit()]
    main = df.drop(columns=path_cols)
    main.to_csv(os.path.join(outdir, "signals_v3.csv"), index=False, encoding="utf-8-sig")
    df[["date", "entry_date", "code", "name", "exit_type", "hold_days", "exit_ret"] + path_cols] \
        .to_csv(os.path.join(outdir, "持仓路径.csv"), index=False, encoding="utf-8-sig")

    print(f"信号 {len(main)} 条 -> {os.path.join(outdir, 'signals_v3.csv')}")
    print(f"入场跳过统计: {engine.STATS}")
    print(f"区间 {main['date'].min()} ~ {main['date'].max()}，"
          f"个股 {main['symbol'].nunique()} 只")
    print(f"路径 A/B: {(main['path'] == 'A').sum()} / {(main['path'] == 'B').sum()}")


if __name__ == "__main__":
    main()
