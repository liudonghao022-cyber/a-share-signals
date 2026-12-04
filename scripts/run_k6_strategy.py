# -*- coding: utf-8 -*-
"""早晨之星 独立策略（与 V3 多头策略完全分开）。

规则
----
① T-2：阴线，实体 ≥ 2%（相对 T-3 收盘）
② T-1：开盘价落在 T-2 收盘 ±1% 内
③ T-1：开盘价比最低价高 ≥ 2%
④ T-1：最低价 ≤ 最近 20 日最低 × 1.01            （处在近期低点）
⑤ T-2 与 T 的最低价都 ≥ T-1最低 + 0.75×(T-1开盘 − T-1最低)
⑥ T  ：阳线，收盘 ≥ T-2收盘 + 2/3×(T-2开盘 − T-2收盘)
入场：次日开盘（高开 > 3% 放弃）
清仓：+5% 止盈 / -15% 止损 / 30 日到期（同日双触按止损处理）

输出全部在 output/早晨之星/ 下，不碰 V3 的任何文件。
用法: python scripts/run_k6_strategy.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from lib import engine, market_state, profiles  # noqa: E402
from lib.indicators import build  # noqa: E402
from lib.paths import mdirs  # noqa: E402

OUT_SUB = "早晨之星"


def k6_mask(d, p):
    O, C, L = d["O"], d["C"], d["L"]
    o2, c2, l2 = O.shift(2), C.shift(2), L.shift(2)
    o1, l1 = O.shift(1), L.shift(1)
    c3 = C.shift(3)
    d1 = (c2 < o2) & ((o2 - c2) / c3 >= p.k6_body1)
    d2 = ((o1 / c2 - 1).abs() <= 0.01)
    d4 = ((o1 / l1 - 1) >= p.k6_open_low)
    d3 = (C > O) & (C >= c2 + p.k6_pierce * (o2 - c2))
    pos = l1 <= L.rolling(20).min() * (1 + p.k6_low_band)
    thr = l1 + 0.75 * (o1 - l1)
    clr = (l2 >= thr) & (L >= thr)
    return (d1 & d2 & d4 & d3 & pos & clr).fillna(False)


def one(d, mask, name, code, tp=0.10, sl=-0.15, horizon=30, combo="min"):
    O = d["O"].to_numpy(float); C = d["C"].to_numpy(float)
    H = d["H"].to_numpy(float); L = d["L"].to_numpy(float)
    raw = d["raw"].to_numpy(float) if "raw" in d else C
    dates = d["date"].astype(str).to_numpy()
    n = len(d)
    rows = []
    for i in np.flatnonzero(mask.to_numpy()):
        csig = C[i]
        # 结构止损位 = 星线（T-1）的最低价；跌穿就走
        stop_px = float(L[i - 1]) if i >= 1 else float(L[i])
        # ---------- 入场 ----------
        # ① 次日开盘：只要不高开 3% 以上，就按开盘价买
        if i + 1 >= n:                    # 最后一根：先记「待开盘」
            row = {"code": code, "name": name, "date": dates[i], "entry_date": "",
                   "close": round(float(raw[i]), 4), "entry": None, "entry_way": "待开盘",
                   "pct": round(float(d["pct"].iloc[i]) * 100, 2),
                   "vr": round(float(d["vr"].iloc[i]), 2),
                   "atr20": round(float(d["atr20"].iloc[i]) * 100, 2),
                   "dist_ma60": round(float(d["C"].iloc[i] / d["MA60"].iloc[i] - 1) * 100, 2),
                   "gain60": np.nan, "r0": np.nan, "r1": np.nan, "r5": np.nan,
                   "r15": np.nan, "r30": np.nan, "stop": np.nan,
                   "exit_ret": np.nan, "exit_day": 0, "exit_way": "待开盘"}
            for k in range(1, 31):
                row[f"d{k}"] = np.nan
            rows.append(row)
            continue
        entry, ei, how = None, None, ""
        if i + 1 < n and O[i + 1] > 0 and O[i + 1] / csig - 1 < 0.03:
            entry, ei, how = O[i + 1], i + 1, "次日开盘"
        # ② 否则（次日高开过多）：3 天内回到信号日收盘价附近，就按当日收盘价买
        if entry is None:
            for k in range(i + 1, min(i + 4, n)):
                if C[k] <= csig * 1.01:
                    entry, ei, how = C[k], k, f"+{k - i}日回调"
                    break
        if entry is None or entry <= 0:
            continue
        stop_ret = (stop_px / entry - 1) if stop_px > 0 else sl
        stop_ret = min(stop_ret, sl) if combo == "min" else max(stop_ret, sl)
        # 建仓价已经在星线最低价之下 → 结构已破，这笔不做
        if stop_px > 0 and entry <= stop_px:
            continue

        _f = float(raw[ei]) / float(C[ei]) if C[ei] else 1.0     # 建仓日 原始价/复权价
        row = {"code": code, "name": name, "date": dates[i],
               "entry_date": dates[ei], "close": round(float(raw[i]), 4),
               "entry": round(float(entry) * _f, 4), "entry_way": how,
               "pct": round(float(d["pct"].iloc[i]) * 100, 2),
               "vr": round(float(d["vr"].iloc[i]), 2),
               "atr20": round(float(d["atr20"].iloc[i]) * 100, 2),
               "dist_ma60": round(float(d["C"].iloc[i] / d["MA60"].iloc[i] - 1) * 100, 2),
               "gain60": round(float(d["C"].iloc[i] / d["C"].iloc[i - 60] - 1) * 100, 2)
               if i >= 60 else np.nan}
        row["r0"] = round(float(C[ei] / entry - 1) * 100, 2)   # 建仓日收盘 vs 建仓价
        for key, h in (("r1", 1), ("r5", 5), ("r15", 15), ("r30", 30)):
            j = ei + h
            row[key] = round(float(C[j] / entry - 1) * 100, 2) if j < n else np.nan
        end = min(ei + horizon, n - 1)
        ret, day, way = C[end] / entry - 1, end - ei, "到期"
        _sl = stop_ret if stop_ret < 0 else sl
        for k in range(ei, end + 1):
            if L[k] / entry - 1 <= _sl:         # 结构止损：跌穿星线最低价
                ret, day, way = _sl, k - ei, "结构止损"
                break
            if H[k] / entry - 1 >= tp:
                ret, day, way = tp, k - ei, "止盈"
                break
        # 持仓路径 d1..d30（用于资金模拟的逐日盯市）
        for k in range(1, 31):
            j = ei + k
            row[f"d{k}"] = round(float(C[j] / entry - 1) * 100, 2) if (j < n and k <= day) else np.nan
        row["stop"] = round(stop_px * _f, 4)   # 同口径（原始价）
        row["exit_ret"] = round(float(ret) * 100, 2)
        row["exit_day"] = int(day)
        row["exit_way"] = way
        rows.append(row)
    return rows


def main():
    d = mdirs("A股", create=True)
    p = profiles.get("A股-V3")
    out = os.path.join(d.output, OUT_SUB)
    os.makedirs(out, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="", help="信号截止日（只用已收盘交易日）")
    args = ap.parse_args()
    global END
    END = args.end

    univ = pd.read_csv(d.universe, dtype=str)
    univ = univ[univ["symbol"].notna() & (univ["symbol"].str.strip() != "")]
    try:
        import run_backtest as rb
        univ = rb.non_common_filter(univ)
    except Exception:  # noqa: BLE001
        pass
    info = {r["symbol"]: r["name"] for _, r in univ.iterrows()}
    have = sorted(s for s in info
                  if os.path.exists(os.path.join(d.bars, s.replace("/", "_") + ".csv.gz")))
    print(f"股票 {len(have)} 只", flush=True)

    mok = market_state.load_ok(d) if getattr(p, "use_market_ma", False) else None
    if mok:
        print(f"市场 MA200 过滤：开启（{sum(mok.values())}/{len(mok)} 天可开仓）", flush=True)
    rows, done = [], 0
    for sym in have:
        df = engine.load_bars(d.bars, sym)
        if df is None:
            continue
        try:
            dd = build(df, p)
        except Exception:  # noqa: BLE001
            continue
        base = ((dd["bar_no"] >= p.min_bars) & (~dd["yizi"]) & (~dd["halt"])
                & (~dd["overheat"])
                & (dd["C"] >= p.min_price * (dd["C"] / dd["raw"]))
                & (dd["raw"] <= p.max_price)
                & (dd["adv20"] >= p.min_adv)

                & (~dd["recent_shock"]))
        m = base & dd["K6"]        # 统一用 lib/indicators.py 里的 K6 定义（含 T-1 缩量）
        if END:
            m &= pd.to_datetime(dd["date"]) <= pd.Timestamp(END)
        if m.any():
            rr = one(dd, m, info.get(sym, ""), sym,
                     tp=float(getattr(p, "take_profit", 0.10)),
                     sl=-float(getattr(p, "stop_loss", 0.15)),
                     combo=str(getattr(p, "stop_combo", "min")))
            if mok:
                rr = [x for x in rr if mok.get(x["date"], True)]
            rows.extend(rr)
        done += 1
        if done % 500 == 0:
            print(f"  {done}/{len(have)}  信号 {len(rows)}", flush=True)

    sig = pd.DataFrame(rows)
    if sig.empty:
        print("没有 K6 信号")
        return
    sig = sig.sort_values(["date", "code"]).reset_index(drop=True)
    sig.to_csv(os.path.join(out, "signals_k6.csv"), index=False, encoding="utf-8-sig")
    print(f"\n信号 {len(sig)} 条 -> {out}\\signals_k6.csv")

    # ---- 汇总 ----
    def blk(s, col):
        x = pd.to_numeric(s[col], errors="coerce").dropna()
        return {"样本": len(x), "胜率%": round((x > 0).mean() * 100, 2),
                "均值%": round(x.mean(), 3), "中位%": round(x.median(), 3),
                "最好%": round(x.max(), 2), "最差%": round(x.min(), 2)}

    st = []
    for col, name in (("r1", "1日"), ("r5", "5日"), ("r15", "15日"), ("r30", "30日")):
        st.append({"项目": name, **blk(sig, col)})
    st.append({"项目": "清仓标准", **blk(sig, "exit_ret")})
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(out, "汇总.csv"), index=False, encoding="utf-8-sig")

    sig["年"] = sig["date"].str[:4]
    yr = sig.groupby("年")["exit_ret"].agg(
        信号数="count", 胜率=lambda s: round((s > 0).mean() * 100, 1),
        均值=lambda s: round(s.mean(), 2)).reset_index()
    yr.to_csv(os.path.join(out, "分年表现.csv"), index=False, encoding="utf-8-sig")

    def md(df):
        cols = list(df.columns)
        out = ["| " + " | ".join(str(c) for c in cols) + " |",
               "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    ex = pd.to_numeric(sig["exit_ret"], errors="coerce").dropna()
    lines = [
        "# 早晨之星 独立策略 · 回测报告\n",
        f"- 信号区间：{sig['date'].min()} ~ {sig['date'].max()}",
        f"- 信号数：**{len(sig)}** 条，覆盖 {sig['code'].nunique()} 只股票",
        f"- 平均每天 {len(sig)/5509:.2f} 条（全市场），平均持有 {sig['exit_day'].mean():.1f} 天",
        f"- 入场：次日开盘（高开 > 3% 放弃）；清仓：+{p.take_profit*100:g}% 止盈 / "
        f"-{p.stop_loss*100:g}% 止损 / {p.max_hold} 日到期\n",
        "## 一、收益统计\n",
        md(st),
        "\n## 二、离场方式\n",
        md(sig["exit_way"].value_counts().to_frame("条数").reset_index()),
        "\n## 三、分年表现\n",
        md(yr),
        f"\n## 四、结论\n",
        f"- 清仓标准下胜率 {(ex>0).mean()*100:.1f}%，均值 {ex.mean():+.2f}%，平均持有 {sig['exit_day'].mean():.1f} 天",
        "- 这是一个**低频抄底策略**，和 V3 多头策略（日均 2.5 条）是两条独立赛道，不混用",
        "- 未扣交易成本；含幸存者偏差；同日双触按止损处理（保守）",
    ]
    with open(os.path.join(out, "回测报告_K6.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(st.to_string(index=False))
    print(f"\n汇总/分年/报告 -> {out}")


if __name__ == "__main__":
    main()
