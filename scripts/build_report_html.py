# -*- coding: utf-8 -*-
"""生成 A股 版「8 策略 + 高胜率组合」HTML 回测评估报告。

版式对齐 C:/Users/Mr.Liu/Desktop/美股7策略5年回测报告_20261208.html：
hero / 成本切换 / KPI / 主表 / 净值曲线 / 分年热力表 / 结论 / 规则速查。

口径 = 美股 us-stock-signals 定稿版（R8 状态路由），SPY 换成上证指数。
主区间 = 近 5 年（2021-12-08 ~ 最新），另附全历史 2005–2026 汇总表。

用法: python scripts/build_report_html.py
输出: 回测报告_A股_20261214.html（项目根目录）
"""
import gzip
import io
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "scripts"))

from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402

START = "2021-12-08"
INIT = 100000.0
PCT = 0.05          # 单笔 5% 净值 → 约 20 槽位
COSTS = ["0", "0.3", "0.5"]
MAXD = 30
MC_RUNS = 8         # 账户模拟的随机取用次数（取均值，消除「谁先进槽位」的抽样噪声）

COLORS = {"v3": "#2563eb", "k7": "#7c3aed", "k6": "#059669", "d1": "#d97706",
          "d2": "#0891b2", "daily": "#dc2626", "rebound": "#ea580c",
          "sweep": "#0d9488", "combo": "#db2777"}

META = {
    "v3": ("V3 多头突破（路径 A）", "V3 路径A",
           "T1~T4 多头趋势 ∧ M1~M3 均线多头 ∧ V1 量能 ∧ (红三兵/大阳/吞没/穿线) 之一",
           "+8% 止盈 / −15% 止损 / 30 日到期；破 MA60 或动能衰竭提前离场"),
    "k7": ("K7 箱体突破回踩（路径 B）", "K7 回踩",
           "箱体突破后回踩确认，叠加三道防假突破：突破幅度 ≤3%、收盘 ≥ MA60×1.045、确认日量比 ≤2",
           "+8% 止盈 / −15% 止损 / 箱体下沿结构止损 / 30 日到期"),
    "k6": ("K6 早晨之星（双通道）", "K6 星线",
           "标准通道（⑤⑦⑪全中）∨ 低点替代（星线最低价低 2% 以上），叠加 ⑨⑩⑫⑬ 实体/跳空/下影/量比",
           "+8% 止盈 / −15% 止损 / 30 日到期"),
    "d1": ("D1 MA60 突破回踩", "D1 回踩",
           "上穿 MA60 后首次缩量回踩不破 + K 线形态 + 2+3 区间 + MA60 走平或向上",
           "+8% 止盈 / −15% 止损 / 30 日到期"),
    "d2": ("D2 MA60 缠绕突破", "D2 缠绕",
           "股价在 MA60 ±3% 带宽内贴线 ≥7 天，随后放量突破，按 5 项评分排序",
           "+8% 止盈 / −15% 止损 / 30 日到期"),
    "daily": ("每日精选（ML 模型）", "每日精选",
              "21 特征滚动逻辑回归（walk-forward，纯 numpy），强市取前 8 / 弱市前 3，形态+过热+量能三重过滤",
              "+8% 止盈 / −15% 止损 / 30 日到期"),
    "rebound": ("弱市反弹（独立）", "弱市反弹",
                "等权或上证任一 < MA200 时，深跌（距MA200≤−20%）+ 短期急跌（20日≤−12% 或 RSI≤30）"
                "+ 止跌 K 线 + 量能确认，2R 止盈配结构止损",
                "2R 止盈 / 信号日最低价 −0.3×ATR 结构止损 / 10 日到期，单笔硬顶 +8%"),
    "sweep": ("流动性扫荡（SMC 日线代理）", "流动性扫荡",
              "前 20 日低点被刺破后收复 + 长下影 ≥0.4 + 收阳 + 量比 ≥1.2（扫止损取流动性后反转）",
              "+8% 止盈 / −15% 止损 / 30 日到期"),
    "combo": ("★ A-PLUS 低波轮动组合（生产档 · 2021-12 起）", "A-PLUS 组合",
              "V3 / D1 / D2 / K6 全部信号进当日队列，按 atr20（20 日波动率）升序取前 5 只——"
              "波动越低越优先。排序键自带过滤：高波动的 K6、弱市反弹、流动性扫荡必然排到队尾",
              "完全沿用来源策略原档出场，组合不改任何止盈止损"),
}


def rd(name):
    p = os.path.join(mdirs("A股").output, name)
    return pd.read_csv(p, dtype={"code": str}, low_memory=False) if os.path.exists(p) else pd.DataFrame()


def build_extra_paths(d, sig, cache=None):
    """给没有 d1..d30 的信号（每日精选 / 弱市反弹）从行情补路径；每日精选顺便模拟出场。

    cache：data/precomputed/ 下的缓存文件名。命中则直接返回，**不再需要个股日线**，
           这样干净 clone 也能重算报告；未命中才现算（要求 data/bars/ 存在）。
    """
    if cache:
        cp = os.path.join(d.data, "precomputed", cache)
        if os.path.exists(cp):
            c = pd.read_csv(cp, dtype={"code": str})
            c["date"] = c["date"].astype(str)
            print(f"  路径命中缓存 {cache}（{len(c):,} 条）")
            return c
    if not os.path.isdir(d.bars) or not os.listdir(d.bars):
        raise SystemExit(
            f"缺少个股日线 {d.bars}，也没有缓存 {cache}。\n"
            "  离线复现：python scripts/bootstrap_output.py\n"
            "  重新抓数：python scripts/fetch_incremental.py（约 40 分钟）")

    rows = []
    for code, g in sig.groupby("code"):
        bars = engine.load_bars(d.bars, code)
        if bars is None:
            continue
        bars = bars.copy()
        bars["date"] = bars["date"].astype(str)
        f = (bars["adjclose"] / bars["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        O = (bars["open"].astype(float) * f).to_numpy()
        H = (bars["high"].astype(float) * f).to_numpy()
        L = (bars["low"].astype(float) * f).to_numpy()
        C = bars["adjclose"].astype(float).to_numpy()
        dates = bars["date"].astype(str).to_numpy()
        pos = {x: i for i, x in enumerate(dates)}
        for r in g.itertuples():
            i = pos.get(str(r.date))
            if i is None or i + 2 >= len(C):
                continue
            ie = i + 1
            entry = float(O[ie])
            if not (entry > 0):
                continue
            rec = {"code": code, "date": str(r.date), "entry_date": dates[ie],
                   "entry": round(entry, 4)}
            for k in range(1, MAXD + 1):
                rec[f"d{k}"] = ((C[ie + k] / entry - 1) * 100) if ie + k < len(C) else np.nan
            if "need_exit" in g.columns and bool(r.need_exit):
                hi = (H[ie + 1:ie + MAXD + 1] / entry - 1) * 100
                lo = (L[ie + 1:ie + MAXD + 1] / entry - 1) * 100
                cl = (C[ie + 1:ie + MAXD + 1] / entry - 1) * 100
                ret, way, day = float(cl[-1]), "到期", len(cl)
                for k in range(len(cl)):
                    if lo[k] <= -15.0:
                        ret, way, day = -15.0, "止损", k + 1
                        break
                    if hi[k] >= 8.0:
                        ret, way, day = 8.0, "止盈", k + 1
                        break
                rec.update({"exit_ret": ret, "exit_day": day, "exit_way": way})
            rows.append(rec)
    return pd.DataFrame(rows)


DPATH = [f"d{i}" for i in range(1, MAXD + 1)]


def load_all(d):
    """返回 {策略键: DataFrame[code,date,entry_date,entry,exit_ret,exit_day,exit_way,d1..d30,src]}"""
    out = {}

    # --- V3 / K7：信号 + 退出明细 + 持仓路径 ---
    v3 = rd("signals_v3.csv")
    ex = rd("信号退出明细.csv")
    pa = rd("持仓路径.csv")
    if len(v3):
        v3["date"] = v3["date"].astype(str)
        ex["date"] = ex["date"].astype(str)
        pa["date"] = pa["date"].astype(str)
        v3 = v3.merge(ex[["code", "date", "exit_ret", "exit_day", "exit_way"]],
                      on=["code", "date"], how="left")
        v3 = v3.merge(pa[["code", "date"] + DPATH], on=["code", "date"], how="left")
        v3["entry_date"] = v3["entry_date"].astype(str)
        v3["is_k7"] = v3["pattern"].astype(str).str.contains("突破回踩")
        out["v3"] = v3[~v3["is_k7"]].copy()
        out["k7"] = v3[v3["is_k7"]].copy()

    for key, fp in (("k6", "早晨之星/signals_k6.csv"),
                    ("d1", "MA60策略/signals_d1.csv"),
                    ("d2", "MA60缠绕/signals_d2.csv")):
        t = rd(fp)
        if len(t):
            t["date"] = t["date"].astype(str)
            t["entry_date"] = t["entry_date"].astype(str)
            out[key] = t

    # --- 每日精选：无出场，现算 ---
    dl = rd("每日精选_模型_信号.csv")
    if len(dl):
        dl["date"] = dl["date"].astype(str)
        dl["need_exit"] = True
        p = build_extra_paths(d, dl, cache="每日精选_路径.csv.gz")
        dl = dl.merge(p, on=["code", "date"], how="left")
        out["daily"] = dl

    # --- 弱市反弹：有出场，补路径 ---
    rb = rd("弱市反弹_信号.csv")
    if len(rb):
        rb["date"] = rb["date"].astype(str)
        rb["need_exit"] = False
        p = build_extra_paths(d, rb, cache="弱市反弹_路径.csv.gz")
        rb = rb.drop(columns=[c for c in ("entry_date", "entry") if c in rb.columns])
        rb = rb.merge(p, on=["code", "date"], how="left")
        out["rebound"] = rb

    # --- 流动性扫荡：有出场，补路径 ---
    sw = rd("流动性扫荡_信号.csv")
    if len(sw):
        sw["date"] = sw["date"].astype(str)
        sw["need_exit"] = False
        p = build_extra_paths(d, sw, cache="流动性扫荡_路径.csv.gz")
        sw = sw.drop(columns=[c for c in ("entry_date", "entry") if c in sw.columns])
        sw = sw.merge(p, on=["code", "date"], how="left")
        out["sweep"] = sw

    # --- 组合（生产档 A-PLUS：当日 atr20 升序 · 每天 5 只）；路径从其它策略按 (code,date) 借 ---
    cb = rd("高胜率组合_信号_atr.csv")
    if len(cb):
        cb["date"] = cb["date"].astype(str)
        pidx = {}
        for k, t in out.items():
            if "entry" not in t.columns:
                continue
            sub = t.dropna(subset=["entry"])
            for r in sub.itertuples():
                pidx[(r.code, str(r.date))] = [getattr(r, c, np.nan) for c in DPATH]
        cb["entry_date"] = cb["entry_date"].astype(str)
        paths = [pidx.get((r.code, str(r.date)), [np.nan] * MAXD) for r in cb.itertuples()]
        for j, c in enumerate(DPATH):
            cb[c] = [p[j] for p in paths]
        out["combo"] = cb

    keep = ["code", "date", "entry_date", "entry", "exit_ret", "exit_day", "exit_way"] + DPATH
    for k in list(out):
        t = out[k]
        for c in keep:
            if c not in t.columns:
                t[c] = np.nan
        t = t.dropna(subset=["exit_ret", "entry"]).copy()
        t["exit_day"] = t["exit_day"].astype(int)
        t["entry_date"] = t["entry_date"].astype(str)
        # 组合保留 CSV 自带的来源列（A-PLUS 档为「策略」，R8 档为 src），不要覆盖成 COMBO
        if "src" not in t.columns:
            t["src"] = t["策略"] if "策略" in t.columns else k.upper()
        # 槽位满时的取用顺序：用固定种子随机，避免按代码排序导致系统性偏向 000xxx 大盘股
        t["rk"] = np.random.RandomState(42).rand(len(t))
        out[k] = t[keep + ["src", "rk"]].sort_values(["entry_date", "code"]).reset_index(drop=True)
    return out


def simulate(df, cal, cost):
    """20 槽位等权（单笔 5% 净值），A股 100 股一手，逐日盯市。

    同一天信号多于空闲槽位时，按固定随机序取（不用代码顺序，避免隐性偏向大盘股）。
    返回 (净值数组, 成交笔数, 跳过笔数)。
    """
    pos = {x: i for i, x in enumerate(cal)}
    n = len(cal)
    by_day = {}
    for r in df.sort_values("rk").itertuples():
        i = pos.get(r.entry_date)
        if i is not None:
            by_day.setdefault(i, []).append(r)

    cash, last_eq, opens = INIT, INIT, []
    taken = skipped = 0
    eq = np.zeros(n)
    for t in range(n):
        keep = []
        for o in opens:
            if o["xi"] <= t:
                cash += o["sh"] * o["en"] * (1 + (o["xret"] - cost) / 100.0)
            else:
                keep.append(o)
        opens = keep
        for r in by_day.get(t, []):
            budget = last_eq * PCT
            if cash < budget * 0.999:
                skipped += 1
                continue
            sh = int(budget / (r.entry * 100)) * 100
            if sh <= 0:
                skipped += 1
                continue
            cash -= sh * r.entry
            taken += 1
            opens.append({"t0": t, "xi": min(t + int(r.exit_day), n - 1), "sh": sh,
                          "en": r.entry, "xret": float(r.exit_ret),
                          "path": np.array([getattr(r, c, np.nan) for c in DPATH], dtype=float)})
        val = 0.0
        for o in opens:
            k = min(t - o["t0"], MAXD - 1)
            d = o["path"][k] if k >= 0 else 0.0
            val += o["sh"] * o["en"] * (1 + (d if np.isfinite(d) else 0.0) / 100.0)
        eq[t] = cash + val
        last_eq = eq[t]
    return eq, taken, skipped


def stats(t, cost):
    net = t["exit_ret"].to_numpy() - cost
    win, loss = net[net > 0], net[net < 0]
    wr = (net > 0).mean() * 100
    mean = net.mean()
    med = float(np.median(net))
    payoff = (win.mean() / abs(loss.mean())) if len(win) and len(loss) and loss.mean() != 0 else 0.0
    pf = (win.sum() / abs(loss.sum())) if len(loss) and loss.sum() != 0 else 99.0
    return dict(wr=round(wr, 2), mean=round(float(mean), 3), med=round(med, 3),
                payoff=round(float(payoff), 2), pf=round(float(pf), 2))


def yearly(t, cost):
    y = t.copy()
    y["yr"] = y["date"].str[:4]
    net = y["exit_ret"].to_numpy() - cost
    y["net"] = net
    g = y.groupby("yr").agg(n=("net", "size"), wr=("net", lambda s: (s > 0).mean() * 100),
                            mean=("net", "mean"))
    return {str(k): dict(n=int(v["n"]), wr=round(float(v["wr"]), 1), mean=round(float(v["mean"]), 3))
            for k, v in g.iterrows()}


def yearly_acct(eq, cal):
    """年度账户收益 = 资金加权。

    eq 是逐日净值（20 槽位、单笔 5%、逐日盯市）。每一元本金在任一天都压在某一只
    股票上，持有越久/占用越大，该股对年度收益贡献越大——所以净值首尾相除就是
    天然的「集中度加权」年度收益，不需要再对逐笔做等权平均。
    """
    eq = np.asarray(eq, dtype=float)
    yrs = np.array([x[:4] for x in cal])
    out = {}
    for y in sorted(set(yrs.tolist())):
        idxs = np.where(yrs == y)[0]
        if not len(idxs):
            continue
        i0 = idxs[0] - 1 if idxs[0] > 0 else idxs[0]
        out[y] = round(float((eq[idxs[-1]] / eq[i0] - 1) * 100), 2)
    return out


def bench_index(cal_win, me_dates):
    """上证指数（市值加权 = 集中度口径，SPY 替代）：曲线 + 分年 + 回撤。"""
    p = os.path.join(mdirs("A股").data, "index", "000001.SS.csv.gz")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        ss = pd.read_csv(io.StringIO(f.read()), usecols=["date", "close"])
    ss["date"] = ss["date"].astype(str)
    ss = ss.dropna().drop_duplicates("date").set_index("date")["close"].sort_index()
    s = ss.reindex(cal_win).ffill().bfill()
    eq = (s / s.iloc[0]).to_numpy()
    yrs = len(cal_win) / 244.0
    mpos = {x: i for i, x in enumerate(cal_win)}
    return dict(name="上证指数（市值加权）",
                tot=round(float((eq[-1] - 1) * 100), 2),
                cagr=round(float((eq[-1] ** (1 / yrs) - 1) * 100), 2),
                dd=round(float((eq / np.maximum.accumulate(eq) - 1).min() * 100), 2),
                curve={d: round(float((eq[mpos[d]] - 1) * 100), 2) for d in me_dates if d in mpos},
                yearly=yearly_acct(eq, cal_win))


def month_ends(cal):
    out, last = [], None
    for dd in cal:
        m = dd[:7]
        if last is not None and m != last:
            out.append(prev)
        prev, last = dd, m
    out.append(cal[-1])
    return out


def bench_curve(cal_full, cal_win):
    bf = rd("benchmark_forward.csv")
    bf = bf[bf["horizon"] == 1].set_index("date")["mean"]
    fwd = bf.reindex(cal_full).fillna(0).to_numpy() / 100.0
    # horizon=1 的 mean 是「t → t+1」的前向收益，指数要用「t-1 → t」的当日收益。
    # 不 shift 会让整条基准曲线错位一天（market_state.py 里已做过同样修正）。
    rets = np.concatenate([[0.0], fwd[:-1]])
    idx = np.cumprod(1 + rets)
    pos = {x: i for i, x in enumerate(cal_full)}
    sub = np.array([idx[pos[x]] for x in cal_win])
    sub = sub / sub[0]
    return (sub - 1) * 100


def main():
    d = mdirs("A股")
    cache = os.path.join(d.output, "回测数据_html.json")
    if "--html-only" in sys.argv and os.path.exists(cache):
        with io.open(cache, encoding="utf-8") as f:
            data = json.load(f)
        render(data)
        return

    print("载入信号…", flush=True)
    pools = load_all(d)

    bf = rd("benchmark_forward.csv")
    cal_full = sorted(bf[bf["horizon"] == 1]["date"].astype(str).unique())
    cal_win = [x for x in cal_full if x >= START]
    end = cal_win[-1]
    print(f"区间 {cal_win[0]} ~ {end}（{len(cal_win)} 交易日）", flush=True)

    bcurve = bench_curve(cal_full, cal_win)
    me = month_ends(cal_win)
    mpos = {x: i for i, x in enumerate(cal_win)}
    dates = me

    strategies = []
    full_rows = []
    for key in ("v3", "k7", "k6", "d1", "d2", "daily", "rebound", "sweep", "combo"):
        t = pools.get(key)
        if t is None or not len(t):
            continue
        name, short, desc, exit_rule = META[key]
        tw = t[(t["entry_date"] >= cal_win[0]) & (t["entry_date"] <= end)].copy()
        if not len(tw):
            continue
        print(f"  {key}: 全历史 {len(t):,} / 区间 {len(tw):,}", flush=True)

        tiers = {}
        taken_skip = (0, 0)
        for cs in COSTS:
            cost = float(cs)
            st = stats(tw, cost)
            # 账户侧必须是多次随机取用的均值：满仓时「同日多信号谁先进槽位」是随机的，
            # 单次抽样下 D1 的 2024 年收益能在 −0.1%~+9.4% 之间跳（实测），不能当结论用。
            yrs = len(cal_win) / 244.0
            tots, dds, curves, accts = [], [], [], []
            for k in range(MC_RUNS):
                tk = tw.copy()
                tk["rk"] = np.random.RandomState(100 + k).rand(len(tk))
                eq, n_take, n_skip = simulate(tk, cal_win, cost)
                if not np.isfinite(eq[-1]):
                    continue
                tots.append(float(eq[-1] / INIT - 1) * 100)
                dds.append(float((eq / np.maximum.accumulate(eq) - 1).min() * 100))
                curves.append([float(eq[mpos[x]] / INIT - 1) * 100 for x in dates])
                accts.append(yearly_acct(eq, cal_win))
                if cs == "0.3":
                    taken_skip = (n_take, n_skip)
            if not tots:
                continue
            tot = float(np.mean(tots))
            years_all = sorted({y for a in accts for y in a})
            acct = {y: round(float(np.mean([a[y] for a in accts if y in a])), 2) for y in years_all}
            st.update(port_tot=round(tot, 2),
                      port_cagr=round(float(((1 + tot / 100) ** (1 / yrs) - 1) * 100), 2) if tot > -100 else -100.0,
                      port_dd=round(float(np.mean(dds)), 2),
                      mc_std=round(float(np.std(tots)), 2),
                      curve=[round(float(v), 2) for v in np.mean(np.array(curves), axis=0)],
                      yearly=yearly(tw, cost), acct=acct)
            tiers[cs] = st

        ways = tw["exit_way"].astype(str)
        tp = float((ways.str.contains("止盈")).mean() * 100)
        sl = float((ways.str.contains("止损")).mean() * 100)
        ex = max(0.0, 100 - tp - sl)
        rec = dict(id=key, name=name, short=short, is_combo=(key == "combo"),
                   desc=desc, exit_rule=exit_rule, color=COLORS[key],
                   settled_n=int(len(tw)), total_n=int(len(tw)),
                   avg_hold=round(float(tw["exit_day"].mean()), 1),
                   tp_pct=round(tp, 1), sl_pct=round(sl, 1), exp_pct=round(ex, 1),
                   first_date=str(tw["entry_date"].min()), last_date=str(tw["entry_date"].max()),
                   tiers=tiers, taken=taken_skip[0], skipped=taken_skip[1])
        if key == "combo":
            comp = tw["src"].value_counts()
            rec["composition"] = {k: dict(n=int(v), pct=round(v / len(tw) * 100, 1))
                                  for k, v in comp.items()}
        strategies.append(rec)

        # 全历史
        eqf, _tf, _sf = simulate(t, cal_full, 0.3)
        yrsf = len(cal_full) / 244.0
        full_rows.append(dict(
            id=key, short=short, is_combo=(key == "combo"), color=COLORS[key],
            n=int(len(t)), **stats(t, 0.3),
            hold=round(float(t["exit_day"].mean()), 1),
            tot=round(float((eqf[-1] / INIT - 1) * 100), 1),
            cagr=round(float(((eqf[-1] / INIT) ** (1 / yrsf) - 1) * 100), 2),
            dd=round(float((eqf / np.maximum.accumulate(eqf) - 1).min() * 100), 2),
            first=str(t["entry_date"].min()), last=str(t["entry_date"].max())))

    # 基准：等权全市场
    yrs = len(cal_win) / 244.0
    bench = dict(name="等权全市场（A股 全样本）",
                 tot=round(float(bcurve[-1]), 2),
                 cagr=round(float(((1 + bcurve[-1] / 100) ** (1 / yrs) - 1) * 100), 2),
                 dd=0.0,
                 curve=[round(float(bcurve[mpos[x]]), 2) for x in dates],
                 yearly={})
    # 基准最大回撤
    eqb = 1 + bcurve / 100
    bench["dd"] = round(float((eqb / np.maximum.accumulate(eqb) - 1).min() * 100), 2)
    # 分年：按年度首尾净值算，不能用累计值直接当年度涨幅
    yrs_idx = pd.Series(cal_win)
    for y in sorted({x[:4] for x in cal_win}):
        mask = (yrs_idx.str[:4] == y).to_numpy()
        idxs = np.where(mask)[0]
        if not len(idxs):
            continue
        i0 = idxs[0] - 1 if idxs[0] > 0 else 0
        bench["yearly"][y] = round(float((eqb[idxs[-1]] / eqb[i0] - 1) * 100), 2)

    nb = len([f for f in os.listdir(d.bars) if f.endswith(".csv.gz")]) if os.path.isdir(d.bars) else 0
    if not nb and os.path.exists(d.universe):      # 干净 clone（无 bars）时回退到股票池文件
        try:
            nb = int(pd.read_csv(d.universe)["symbol"].nunique())
            if os.path.exists(d.failed):           # 扣掉抓不到日线的（failed.txt），与 bars 口径对齐
                nb -= sum(1 for x in open(d.failed, encoding="utf-8").read().splitlines() if x.strip())
        except Exception:
            nb = 0

    # ---- 组合优先级档位对照（A股 适配问题：照搬 R8 在本市场不是最优）----
    ALT_LABEL = {
        "": ("R8 状态路由（美股定稿原样）", True),
        "_r8a_top3": ("R8-A 弱市反弹降级", False),
        "_r8c_top3": ("R8-C 弱市不放反弹", False),
        "_r8d_top3": ("R8-D 扫荡+反弹都不放", False),
        "_d1_top3": ("D1 优先（不分状态）", False),
        "_new_top3": ("D2=D1 优先（12-05 旧档）", False),
        "_old_top3": ("旧固定优先级", False),
        "_new_top5": ("D2=D1 优先 / 每天5只", False),
    }
    combo_alt = []
    for suf, (lab, is_prod) in ALT_LABEL.items():
        t = rd(f"高胜率组合_信号{suf}.csv")
        if not len(t):
            continue
        t["entry_date"] = t["entry_date"].astype(str)
        w5 = t[t["entry_date"] >= START]
        if not len(w5):
            continue
        combo_alt.append(dict(
            label=lab, prod=is_prod,
            n=int(len(t)), wr=round(float((t["net_ret"] > 0).mean()) * 100, 2),
            mean=round(float(t["net_ret"].mean()), 3),
            n5=int(len(w5)), wr5=round(float((w5["net_ret"] > 0).mean()) * 100, 2),
            mean5=round(float(w5["net_ret"].mean()), 3),
        ))
    combo_alt.sort(key=lambda x: (-x["mean5"]))

    data = dict(
        meta=dict(start=cal_win[0], end=end, trading_days=len(cal_win), universe_count=nb,
                  generated_at=datetime.now().strftime("%Y-%m-%d"), market="A股",
                  cost_note="双边成本含佣金+印花税+滑点"),
        bench=bench, idx=bench_index(cal_win, dates), dates=dates, strategies=strategies,
        full=full_rows, combo_alt=combo_alt)

    with io.open(cache, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    render(data)


def render(data):
    tpl = os.path.join(BASE, "scripts", "report_template.html")
    with io.open(tpl, encoding="utf-8") as f:
        html = f.read()
    html = html.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, ensure_ascii=False) + ";")
    op = os.path.join(BASE, "回测报告_A股_20261214.html")
    with io.open(op, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n已写入 {op}")
    for s in data["strategies"]:
        t = s["tiers"]["0.3"]
        print(f"  {s['short']:<10} n={s['settled_n']:>7,} 胜率{t['wr']:>6.2f}% 净均{t['mean']:>+7.3f}% "
              f"账户{t['port_tot']:>+9.2f}% 年化{t['port_cagr']:>+6.2f}% 回撤{t['port_dd']:>7.2f}%")


if __name__ == "__main__":
    main()
