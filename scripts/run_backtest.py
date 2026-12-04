# -*- coding: utf-8 -*-
"""按市场 Profile 跑回测（指标共用 + 参数分市场 + T+1 入场）

用法:
  python scripts/run_backtest.py --market A股
  python scripts/run_backtest.py --market A股 --start 2015-01-01
输出: <市场>/output/signals.csv, 日志写 <市场>/logs/
"""
import argparse
import os
import sys
import time

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine, market_state, profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402


def non_common_filter(univ):
    """A股剔除非普通股（优先股/权证/SPAC/票据）。"""
    import re
    name_re = re.compile(
        r"acquisition|\bspac\b|\bunits?\b|warrants?|\betn\b|exchange traded note|notes? due|depositary|preferred|%",
        re.I)
    base_set = set(univ["symbol"].astype(str))
    names = dict(zip(univ["symbol"].astype(str), univ["name"].fillna("")))

    def bad(sym, nm):
        s = str(sym).upper()
        if s == "GOOGL":
            return False
        if re.match(r"^[A-Z]{1,5}-P[A-Z]?$", s):
            return True
        if name_re.search(str(nm)):
            return True
        if len(s) == 5 and s[-1] in "LZWUP":
            if s[-1] == "P":
                return True
            q = s[:4]
            if q in base_set and str(names.get(q, "")).strip().lower() == str(nm).strip().lower():
                return True
        return False

    keep = [s for s in univ["symbol"] if not bad(s, names.get(s, ""))]
    return univ[univ["symbol"].isin(keep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="A股", choices=["A股"])
    ap.add_argument("--profile", default="A股-V3",
                    help="参数档：A股-V3(默认) / A股-V2 / A股-V0")
    ap.add_argument("--start", default="2005-04-01")
    ap.add_argument("--end", default="2099-12-31", help="截止日（默认远期，跟数据走到最新一天）")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 只（排查用）")
    ap.add_argument("--no-ma", action="store_true", help="关闭市场 MA200 过滤")
    args = ap.parse_args()

    p = profiles.get(args.profile)
    d = mdirs(args.market, create=True)

    univ = pd.read_csv(d.universe, dtype=str)
    univ = univ[univ["symbol"].notna() & (univ["symbol"].str.strip() != "")]
    # A股：全是普通股，只靠 exclude_st 剔除 ST/退市（非普通股过滤只对美股有意义）

    caps = {}
    if os.path.exists(d.float_cap):
        cdf = pd.read_csv(d.float_cap, dtype={"ticker": str})
        caps = {r["ticker"]: float(r["nmc_wan"]) for _, r in cdf.iterrows()}

    info = {r["symbol"]: {"market": r["market"], "board": r["board"], "name": r["name"],
                          "ticker": r["ticker"], "nmc_wan": caps.get(r["ticker"])}
            for _, r in univ.iterrows()}
    have = [s for s in info if os.path.exists(os.path.join(d.bars, s.replace("/", "_") + ".csv.gz"))]
    have = sorted(have)
    if args.limit:
        have = have[:args.limit]
    print(f"[{args.market}] 股票 {len(info)}，有数据 {len(have)}，参数档 {p.name}", flush=True)
    print(f"  准入: 价格>={p.min_price} 成交额>={p.min_adv:.0f} 流通市值 {p.min_float_cap}-{p.max_float_cap}亿 "
          f"冷却 {p.cooldown_days}日 | 入场 {p.entry}", flush=True)

    mok = market_state.load_ok(d) if (getattr(p, "use_market_ma", False) and not args.no_ma) else None
    if mok:
        print(f"市场 MA200 过滤：开启（{sum(mok.values())}/{len(mok)} 天可开仓）", flush=True)

    t0, out, done = time.time(), [], 0
    for sym in sorted(have):
        r = engine.signal_rows(d.bars, sym, info[sym], p, args.start, args.end)
        done += 1
        if r:
            if mok:
                r = [x for x in r if mok.get(x["date"], True)]
            out.extend(r)
        if done % 1000 == 0:
            print(f"  {done}/{len(have)} 信号 {len(out)} {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(out)
    if df.empty:
        print("无信号")
        return
    df = df.sort_values(["date", "market", "score"], ascending=[True, True, False])
    path = args.out or d.signals
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"信号 {len(df)} 条 -> {path}")
    print(f"入场跳过统计: {engine.STATS}")
    print(f"区间 {df['date'].min()} ~ {df['date'].max()}")


if __name__ == "__main__":
    main()
