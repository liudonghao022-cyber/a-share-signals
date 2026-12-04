# -*- coding: utf-8 -*-
"""D1 策略：MA60 突破后的「首次回踩不破」再启动（独立策略，不碰 V3）。

规则（8 条，全部 AND）：
  r1 事件   过去 30 个交易日内出现过「收盘从 MA60 下方上穿到上方」
  r2 不破  上穿之后收盘从未跌破 MA60 × 0.97
  r3 趋势  MA60(t) ≥ MA60(t-10)（走平或向上）
  r4 回踩  L(t) ≤ MA60 × 1.02  且  C(t) ≥ MA60 × 0.99
  r5 缩量  当日量比 ∈ [0.5, 1.5]，且上穿以来至少有一天量比 < 0.8
  r6 形态  阳线 或 下影 ≥ 1.5×实体 或 K1 大阳线 或 K2 看涨吞没（任一）
  r7 位置  C ≥ 120 日最高 × 0.80（距高点回撤 ≤ 20%）
  r8 干净  E1~E5 全不命中、60 日涨幅 ≤ 40%、非一字、非停牌、上市 ≥ 252 根

入场：次日开盘，高开 ≥3% 放弃，一字板/停牌放弃（T+1）
离场：+8% 止盈 / −15% 或 MA60×0.97 结构止损（取更紧）/ 30 日到期

用法:
  python scripts/run_ma60_strategy.py
  python scripts/run_ma60_strategy.py --ablation         # 另做逐条 leave-one-out
输出: output/MA60策略/{signals_d1.csv, 汇总.csv, 分年表现.csv, 回测报告_D1.md}
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import engine, profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

OUT = "MA60策略"
NAMES = {
    "r3": "③ MA60 走平/向上",
    "r4": "④ 回踩到 MA60±2%",
    "r5": "⑤ 缩量回踩",
    "r6": "⑥ 阳线/长下影/大阳/吞没",
    "r7": "⑦ 距120日高点≤20%",
    "r8": "⑧ 干净（排除项/过热/一字）",
}


def event_ok(C, MA60, L, i, a):
    """i 是否为「上穿 MA60 后的首次回踩且未破位」。
    返回 (是否命中, 上穿日索引)。
    """
    cross = None
    for k in range(i, max(-1, i - a.window - 1), -1):
        if k < 1:
            break
        if C[k] > MA60[k] and C[k - 1] <= MA60[k - 1]:
            cross = k
            break
    if cross is None or cross > i:
        return False, None
    seg = C[cross:i + 1] / MA60[cross:i + 1]
    if not np.isfinite(seg).all() or seg.min() < a.break_tol:
        return False, cross
    touch = L[cross:i + 1] <= MA60[cross:i + 1] * (1 + a.band)
    if int(touch.sum()) != 1:          # 今天必须是这次上穿后的第一次触及
        return False, cross
    return True, cross


def build_rules(d, p, a):
    """向量化部分（③~⑧）；①事件 + ②不破位 + 首次触回由 event_ok 逐票判断。"""
    C, O, L = d["C"], d["O"], d["L"]
    MA60 = d["MA60"]
    r = {}
    r["r3"] = MA60 >= MA60.shift(a.ma_rise)                       # ③ MA60 走平/向上
    r["r4"] = (L <= MA60 * (1 + a.band)) & (C >= MA60 * (1 - a.band / 2))   # ④ 触带未跌穿
    shrink = (d["vr"] < a.shrink_vr).rolling(a.window).max().fillna(False).astype(bool)
    r["r5"] = (d["vr"] >= a.vr_lo) & (d["vr"] <= a.vr_hi) & shrink          # ⑤ 缩量
    body = (C - O).abs()
    lower = np.minimum(O, C) - L
    r["r6"] = (C > O) | (lower >= 1.5 * body) | d["K1"].fillna(False) | d["K2"].fillna(False)
    hi120 = C.rolling(120).max()
    r["r7"] = C >= hi120 * (1 - a.retrace)                                  # ⑦ 位置
    r["r8"] = (~d["excluded"]) & (~d["overheat"]) & (~d["yizi"]) & (~d["halt"])
    return {k: v.fillna(False) for k, v in r.items()}



def score_of(d, i):
    """100 分制：贴线 30 + 缩量 20 + 形态 20 + 趋势 15 + 位置 15。"""
    C = d["C"].values
    MA60 = d["MA60"].values
    dist = abs(float(C[i] / MA60[i] - 1))
    s_pos = 30 if dist <= 0.01 else (20 if dist <= 0.02 else (10 if dist <= 0.03 else 0))
    vr = float(d["vr"].values[i])
    s_vol = 20 if vr < 0.8 else (15 if vr < 1.0 else (10 if vr < 1.2 else 5))
    o_, c_, l_ = float(d["O"].values[i]), float(C[i]), float(d["L"].values[i])
    body = abs(c_ - o_)
    lower = min(o_, c_) - l_
    s_shape = (10 if lower >= 1.5 * body else 0) + (5 if c_ > o_ else 0) + \
              (5 if (bool(d["K1"].values[i]) or bool(d["K2"].values[i])) else 0)
    s_trend = 15 if float(d["MA20"].values[i]) > MA60[i] else 0
    hi120 = float(np.nanmax(C[max(0, i - 119):i + 1]))
    ratio = c_ / hi120 if hi120 > 0 else 1.0
    s_hi = 15 if ratio >= 0.95 else (10 if ratio >= 0.90 else (5 if ratio >= 0.80 else 0))
    return int(s_pos + s_vol + s_shape + s_trend + s_hi)


def entry_exit(d, i, a, tp, sl):
    """入场次日开盘（高开≥3% 放弃 / 一字板放弃）；离场：+8% 止盈 / 收盘跌破 MA60×0.98 / -15% / 30 日到期。"""
    O, C, H, L = d["O"].values, d["C"].values, d["H"].values, d["L"].values
    V = d["V"].values
    MA60 = d["MA60"].values
    raw = d["raw"].values
    dates = d["date"].astype(str).values
    n = len(d)
    j = i + 1
    if j >= n:
        # 信号日就是最新一根：还没开盘，先落一条「待开盘」
        return {"code": None, "name": None, "date": dates[i], "entry_date": "",
                "close": round(float(raw[i]), 3), "entry": np.nan,
                "pct": round(float(d["pct"].values[i]) * 100, 2),
                "vr": round(float(d["vr"].values[i]), 2),
                "atr20": round(float(d["atr20"].values[i]) * 100, 2),
                "dist_ma60": round(float(C[i] / MA60[i] - 1) * 100, 2),
                "gain60": round(float(d["gain60"].values[i]) * 100, 2),
                "stop": np.nan, "exit_ret": np.nan, "exit_day": 0,
                "exit_way": "待开盘", "r_now": np.nan, "hold_days": 0,
                **{f"r{k}": np.nan for k in (0, 1, 5, 15, 30)},
                **{f"d{k}": np.nan for k in range(1, a.horizon + 1)},
                "score": score_of(d, i)}
    if V[j] <= 0:
        return None
    if O[j] / C[i] - 1 >= a.gap_skip:
        return None
    if (H[j] - L[j]) / max(O[j], 1e-9) < 0.005 and C[j] > O[j]:   # 一字板
        return None
    entry = O[j]
    if entry <= 0:
        return None
    f = raw[j] / C[j] if C[j] else 1.0
    end = min(j + a.horizon - 1, n - 1)
    ret, ei, way = (C[end] / entry - 1), end, "到期"
    for k in range(j, end + 1):
        if C[k] / entry - 1 <= -sl:                      # 硬止损
            ret, ei, way = -sl, k, "止损"
            break
        if a.stop_ma60 > 0 and C[k] <= MA60[k] * (1 - a.stop_ma60):
            ret, ei, way = C[k] / entry - 1, k, "跌破MA60"     # 仅当显式开启
            break
        if H[k] / entry - 1 >= tp:                       # 止盈（盘中）
            ret, ei, way = tp, k, "止盈"
            break
    # 数据是否走完整个持有期
    finished = (j + a.horizon - 1) <= (n - 1)
    r_now = round(float(C[n - 1] / entry - 1) * 100, 2) if n - 1 >= j else None
    if not finished:
        ret, ei, way = float(C[n - 1] / entry - 1), n - 1, "未到期"

    row = {"code": None, "name": None, "date": dates[i], "entry_date": dates[j],
           "close": round(float(raw[i]), 3), "entry": round(float(entry) * f, 3),
           "pct": round(float(d["pct"].values[i]) * 100, 2),
           "vr": round(float(d["vr"].values[i]), 2),
           "atr20": round(float(d["atr20"].values[i]) * 100, 2),
           "dist_ma60": round(float(C[i] / MA60[i] - 1) * 100, 2),
           "gain60": round(float(d["gain60"].values[i]) * 100, 2),
           "stop": round(float(MA60[i] * (1 - a.stop_ma60)) * f, 3),
           "exit_ret": (np.nan if not finished else round(float(ret) * 100, 2)),
           "exit_day": int(ei - j + 1), "exit_way": way,
           "r_now": r_now, "hold_days": int(n - 1 - j)}   # 持有天数：建仓当天=0，与 1日% 对齐
    row["r0"] = round(float(C[j] / entry - 1) * 100, 2)   # 建仓日收盘 vs 建仓价
    for key, h in (("r1", 1), ("r5", 5), ("r15", 15), ("r30", 30)):
        k = j + h
        row[key] = round(float(C[k] / entry - 1) * 100, 2) if k < n else np.nan
    for k in range(1, a.horizon + 1):
        kk = j + k
        row[f"d{k}"] = round(float(C[kk] / entry - 1) * 100, 2) if kk < n else np.nan

    row["score"] = score_of(d, i)
    return row


def summarize(df, label):
    out = {"策略": label, "信号": len(df), "股票": df["code"].nunique(),
           "清仓胜率%": round((df.exit_ret > 0).mean() * 100, 2),
           "清仓均值%": round(df.exit_ret.mean(), 3),
           "中位%": round(df.exit_ret.median(), 3),
           "30日均值%": round(df.r30.mean(), 2),
           "30日胜率%": round((df.r30 > 0).mean() * 100, 2),
           "平均持有日": round(df.exit_day.mean(), 1)}
    for w in ("止盈", "止损", "跌破MA60", "结构止损", "到期"):
        out[f"{w}占比%"] = round((df.exit_way == w).mean() * 100, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--band", type=float, default=0.02)
    ap.add_argument("--break-tol", type=float, default=0.97)
    ap.add_argument("--stop-ma60", type=float, default=0.0,
                    help="收盘跌破 MA60×(1-x) 止损；0=关闭（网格显示这条是负贡献）")
    ap.add_argument("--vr-lo", type=float, default=0.5)
    ap.add_argument("--vr-hi", type=float, default=1.5)
    ap.add_argument("--shrink-vr", type=float, default=0.8)
    ap.add_argument("--retrace", type=float, default=0.20)
    ap.add_argument("--ma-rise", type=int, default=10)
    ap.add_argument("--cooldown", type=int, default=10)
    ap.add_argument("--no-23", dest="require_23", action="store_false",
                    help="关闭 2+3 区间（C>MA60>MA120）过滤")
    ap.add_argument("--min-bars", type=int, default=252)
    ap.add_argument("--tp", type=float, default=0.08)
    ap.add_argument("--sl", type=float, default=0.15)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--gap-skip", type=float, default=0.03)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-only", action="store_true", help="只跑归因（复用已有 signals_d1.csv）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--end", default="", help="信号截止日（只用已收盘交易日）")
    ap.add_argument("--drop", default="", help="按归因关掉的条款，如 r3,r4")
    ap.set_defaults(require_23=True)
    a = ap.parse_args()

    d0 = mdirs("A股", create=True)
    out = os.path.join(d0.output, OUT)
    os.makedirs(out, exist_ok=True)
    p = profiles.get("A股-V3")
    caps = {}
    _fp = os.path.join(d0.data, "float_cap.csv")
    if os.path.exists(_fp):
        _cdf = pd.read_csv(_fp, dtype={"ticker": str})
        caps = {r["ticker"]: float(r["nmc_wan"]) for _, r in _cdf.iterrows()}
    syms = sorted(f[:-7] for f in os.listdir(d0.bars) if f.endswith(".csv.gz"))
    if a.limit:
        syms = syms[: a.limit]
    print(f"D1 扫描 {len(syms)} 只；窗口 {a.window} 天，回踩带 ±{a.band*100:g}%，"
          f"量比 {a.vr_lo}~{a.vr_hi}", flush=True)

    # 基线（--ablation-only 时直接复用已有信号）
    base_rows = []
    df_existing = None
    if a.ablation_only:
        fp = os.path.join(out, "signals_d1.csv")
        df_existing = pd.read_csv(fp, dtype={"code": str})
        print(f"复用已有信号 {len(df_existing)} 条", flush=True)
    for sym in ([] if a.ablation_only else syms):
        bars = engine.load_bars(d0.bars, sym)
        if bars is None or len(bars) < a.min_bars + 5:
            continue
        try:
            d = engine.build(bars, p)
        except Exception:  # noqa: BLE001
            continue
        rules = build_rules(d, p, a)
        for k in [x.strip() for x in a.drop.split(",") if x.strip()]:
            rules.pop(k, None)
        m = pd.Series(True, index=d.index)
        for v in rules.values():
            m &= v
        if a.end:
            m &= pd.to_datetime(d["date"]) <= pd.Timestamp(a.end)
        m &= (d["bar_no"] >= a.min_bars) & (d["raw"] >= p.min_price) & (d["raw"] <= p.max_price) \
            & (d["adv20"] >= p.min_adv) & (d["atr20"] <= p.atr_max)
        if a.require_23 and "in_23" in d.columns:
            m &= d["in_23"].fillna(False)
        _mt = float(getattr(p, "max_turnover", 0) or 0)
        if _mt > 0:
            _cap = caps.get(str(sym).split(".")[0])
            if _cap and _cap == _cap and _cap > 0:
                _turn = (d["raw"] * d["V"]) / (float(_cap) * 1e4)
                m &= _turn <= _mt
        Cv = d["C"].to_numpy(float)
        Mv = d["MA60"].to_numpy(float)
        Lv = d["L"].to_numpy(float)
        last = -10 ** 9
        for i in np.flatnonzero(m.to_numpy(bool)):
            if i - last <= a.cooldown:          # 同票冷却，避免同一波反复出信号
                continue
            ok, _ = event_ok(Cv, Mv, Lv, int(i), a)
            if not ok:
                continue
            r = entry_exit(d, int(i), a, a.tp, a.sl)
            if r is None:
                continue
            last = int(i)
            r["code"] = sym
            base_rows.append(r)
        if len(base_rows) and len(base_rows) % 200 == 0:
            print(f"  … 已出 {len(base_rows)} 条", flush=True)

    df = df_existing if a.ablation_only else pd.DataFrame(base_rows)
    if df.empty:
        print("没有信号")
        return
    univ = pd.read_csv(d0.universe, dtype=str).set_index("symbol")
    df["name"] = df["code"].map(lambda s: univ["name"].get(s, "") if s in univ.index else "")
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    df.to_csv(os.path.join(out, "signals_d1.csv"), index=False, encoding="utf-8-sig")

    # 分年
    df["年"] = df["date"].str[:4]
    yr = df.groupby("年").agg(信号=("code", "size"),
                              清仓胜率=("exit_ret", lambda s: round((s > 0).mean() * 100, 2)),
                              清仓均值=("exit_ret", lambda s: round(s.mean(), 2)),
                              三十日均值=("r30", lambda s: round(s.mean(), 2))).reset_index()
    yr.columns = ["年份", "信号", "清仓胜率%", "清仓均值%", "30日均值%"]
    yr.to_csv(os.path.join(out, "分年表现.csv"), index=False, encoding="utf-8-sig")

    s = summarize(df, "D1 MA60突破回踩")
    pd.DataFrame([s]).to_csv(os.path.join(out, "汇总.csv"), index=False, encoding="utf-8-sig")
    print("\n=== D1 汇总 ===")
    print(pd.DataFrame([s]).to_string(index=False))
    print("\n按年：")
    print(yr.tail(8).to_string(index=False))

    # 与路径A 重叠
    try:
        v3 = pd.read_csv(os.path.join(d0.output, "signals_v3.csv"), dtype={"code": str})
        pa = v3[~v3["pattern"].fillna("").str.contains("突破回踩")]
        sa = set(zip(df.code, df.date))
        sb = set(zip(pa.symbol, pa.date))
        inter = len(sa & sb)
        print(f"\n与路径A 重叠：{inter} 条 / D1 {len(sa)} · 路径A {len(sb)}；"
              f"Jaccard {inter / max(1, len(sa | sb)) * 100:.1f}%")
    except Exception as e:  # noqa: BLE001
        print("重叠计算失败：", e)

    # 逐条归因
    if a.ablation:
        print("\n逐条 leave-one-out（30 日收盘口径）…", flush=True)
        acc = {"full": [0, 0, 0.0]}
        acc.update({k: [0, 0, 0.0] for k in NAMES})
        for sym in syms:
            bars = engine.load_bars(d0.bars, sym)
            if bars is None or len(bars) < a.min_bars + 5:
                continue
            try:
                d = engine.build(bars, p)
            except Exception:  # noqa: BLE001
                continue
            C = d["C"].to_numpy(float)
            n = len(C)
            fwd = np.full(n, np.nan)
            fwd[: n - 30] = C[30:] / C[: n - 30] - 1
            rules = build_rules(d, p, a)
            Cv = d["C"].to_numpy(float)
            Mv = d["MA60"].to_numpy(float)
            Lv = d["L"].to_numpy(float)
            pool = ((d["bar_no"] >= a.min_bars) & (d["raw"] >= p.min_price)
                    & (d["raw"] <= p.max_price) & (d["adv20"] >= p.min_adv)
                    & (d["atr20"] <= p.atr_max)).to_numpy(bool)
            keep = np.isfinite(fwd) & pool
            keys = list(rules)
            M = np.column_stack([rules[k].to_numpy(bool) for k in keys])
            ev = np.array([event_ok(Cv, Mv, Lv, int(i), a)[0] for i in range(n)], dtype=bool)
            combos = [("full", M.all(axis=1) & ev)]
            for j, k in enumerate(keys):
                t = M.copy()
                t[:, j] = True                     # 去掉第 j 条
                combos.append((k, t.all(axis=1) & ev))
            for name, mask in combos:
                m = mask & keep
                acc[name][0] += int(m.sum())
                acc[name][1] += int((fwd[m] > 0).sum())
                acc[name][2] += float(fwd[m].sum())
        rows = []
        for k, v in acc.items():
            n_, w_, s_ = v
            rows.append({"规则": "全规则" if k == "full" else NAMES[k], "样本": n_,
                         "胜率%": round(w_ / n_ * 100, 1) if n_ else 0,
                         "均值%": round(s_ / n_ * 100, 2) if n_ else 0})
        ab = pd.DataFrame(rows)
        ab.to_csv(os.path.join(out, "D1规则归因.csv"), index=False, encoding="utf-8-sig")
        print(ab.to_string(index=False))

    # 报告
    lines = ["# D1 · MA60 突破后首次回踩（独立策略）\n",
             f"- 信号 {len(df)} 条 · {df['code'].nunique()} 只 · {df['date'].min()} ~ {df['date'].max()}",
             f"- 窗口 {a.window} 日 · 回踩带 ±{a.band*100:g}% · 破位容差 {a.break_tol:.0%} · "
             f"量比 {a.vr_lo}~{a.vr_hi}（含 <{a.shrink_vr} 缩量）",
             f"- 入场：次日开盘（高开 ≥{a.gap_skip*100:g}% 放弃）；离场：+{a.tp*100:g}% / "
             f"-{a.sl*100:g}% 或 MA60×{1-a.stop_ma60:g} 结构止损 / {a.horizon} 日到期\n",
             "## 汇总\n", pd.DataFrame([s]).to_string(index=False),
             "\n## 按年\n", yr.tail(10).to_string(index=False)]
    with open(os.path.join(out, "回测报告_D1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
