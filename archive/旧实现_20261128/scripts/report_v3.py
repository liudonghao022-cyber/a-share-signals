# -*- coding: utf-8 -*-
"""V3 回测报告：统计 / 出场分布 / 路径分位数 / 42 组止盈止损 / 资金占用·IRR / 分区。

输入：output/v3/signals_v3.csv、持仓路径.csv、grid_ret.npz
输出：output/v3/ 下的 Excel、Markdown 与各明细 CSV
"""
import os
import sys

import json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib import profiles  # noqa: E402
from lib.paths import mdirs  # noqa: E402

D = mdirs("A股", create=True)
OUT = os.path.join(D.output, "v3")
P = profiles.get("A股", "v3")


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        cells = ["" if isinstance(r[c], float) and np.isnan(r[c]) else str(r[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- 统计
def overview(df):
    closed = df[~df["open"]]
    r30 = pd.to_numeric(df["r30"], errors="coerce")
    er = pd.to_numeric(closed["exit_ret"], errors="coerce")
    money_ret = (closed["entry"].astype(float) * er / 100).sum() \
        / closed["entry"].astype(float).sum() * 100
    rows = [
        ("信号数", len(df), len(df)),
        ("胜率", f"{(r30 > 0).mean():.1%}", f"{(er > 0).mean():.1%}"),
        ("平均收益", f"{r30.mean():+.2f}%", f"{er.mean():+.2f}%"),
        ("按金额加权收益率", "—", f"{money_ret:+.2f}%"),
        ("中位收益", f"{r30.median():+.2f}%", f"{er.median():+.2f}%"),
        ("最好单笔", f"{r30.max():+.1f}%", f"{er.max():+.1f}%"),
        ("最差单笔", f"{r30.min():+.1f}%", f"{er.min():+.1f}%"),
        ("平均持有", "30.0 天", f"{pd.to_numeric(closed['hold_days'], errors='coerce').mean():.1f} 天"),
        ("标准差", f"{r30.std():.2f}%", f"{er.std():.2f}%"),
    ]
    return pd.DataFrame(rows, columns=["指标", "持满30日", f"清仓标准(+{P.take_profit:.0%}/-{P.stop_loss:.0%}/{P.max_hold}日)"])


def exit_dist(df):
    g = df.groupby("exit_type").agg(笔数=("exit_ret", "size"),
                                    平均收益=("exit_ret", "mean"),
                                    中位=("exit_ret", "median"),
                                    平均持有=("hold_days", "mean")).reset_index()
    g["占比"] = (g["笔数"] / len(df) * 100).round(1).astype(str) + "%"
    g["平均收益"] = g["平均收益"].round(2)
    g["中位"] = g["中位"].round(2)
    g["平均持有"] = g["平均持有"].round(1)
    order = {"止盈": 0, "止损": 1, "到期": 2, "未到期": 3}
    g["_o"] = g["exit_type"].map(order).fillna(9)
    g = g.sort_values("_o").drop(columns="_o")
    g.columns = ["退出方式", "笔数", "平均收益%", "中位数%", "平均持有日", "占比"]
    return g.reset_index(drop=True)


def by_path(df):
    g = df.groupby("path").agg(信号数=("exit_ret", "size"),
                               清仓胜率=("exit_ret", lambda s: (s > 0).mean() * 100),
                               清仓平均=("exit_ret", "mean"),
                               三十日平均=("r30", "mean"),
                               三十日胜率=("r30", lambda s: (s > 0).mean() * 100)).reset_index()
    g.columns = ["触发路径", "信号数", "清仓胜率%", "清仓平均%", "30日平均%", "30日胜率%"]
    g["触发路径"] = g["触发路径"].map({"A": "A 多头突破", "B": "B 箱体回踩"}).fillna(g["触发路径"])
    return g.round(2)


def by_period(df, key, label):
    g = df.groupby(key).agg(信号数=("exit_ret", "size"),
                            清仓胜率=("exit_ret", lambda s: (s > 0).mean() * 100),
                            清仓平均=("exit_ret", "mean"),
                            三十日平均=("r30", "mean"),
                            三十日胜率=("r30", lambda s: (s > 0).mean() * 100)).reset_index()
    g.columns = [label, "信号数", "清仓胜率%", "清仓平均%", "30日平均%", "30日胜率%"]
    return g.round(2)


def path_quantiles(df):
    mx = pd.to_numeric(df["max30"], errors="coerce").dropna()
    mn = pd.to_numeric(df["min30"], errors="coerce").dropna()
    qs = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    out = pd.DataFrame({"分位": [f"{q}%" for q in qs],
                        "30日内最大涨幅%": [round(np.percentile(mx, q), 2) for q in qs],
                        "30日内最大跌幅%": [round(np.percentile(mn, q), 2) for q in qs]})
    out.loc[len(out)] = ["均值", round(mx.mean(), 2), round(mn.mean(), 2)]
    return out


# ---------------------------------------------------------------- 42 组网格
def grid_table():
    fp = os.path.join(OUT, "grid_ret.npz")
    if not os.path.exists(fp):
        return None, None
    z = np.load(fp)
    ret, tp, sl = z["ret"], z["tp"], z["sl"]
    hold = z["hold"] if "hold" in z.files else None
    n = ret.shape[0]
    rows = []
    for i in range(len(tp)):
        r = ret[:, i]
        rows.append({"止盈%": tp[i], "止损%": -sl[i], "样本": n,
                     "平均收益%": round(float(np.nanmean(r)), 2),
                     "中位%": round(float(np.nanmedian(r)), 2),
                     "胜率%": round(float((r > 0).mean() * 100), 1),
                     "平均持有日": round(float(np.nanmean(hold[:, i])), 1) if hold is not None else np.nan,
                     "止盈笔占比%": round(float((r >= tp[i] - 1e-6).mean() * 100), 1),
                     "止损笔占比%": round(float((r <= -sl[i] + 1e-6).mean() * 100), 1)})
    detail = pd.DataFrame(rows)
    pivot = detail.pivot(index="止盈%", columns="止损%", values="平均收益%")
    pivot = pivot.reset_index()
    return detail, pivot


# ---------------------------------------------------------------- 资金
def capital(df, path):
    """1 股/笔：逐日资金占用 + 逐日盈亏（含浮动）+ 月度 + 三种年化 + IRR。"""
    df = df.copy()
    df["entry"] = df["entry"].astype(float)
    df["exit_ret"] = pd.to_numeric(df["exit_ret"], errors="coerce")
    df["hold_days"] = pd.to_numeric(df["hold_days"], errors="coerce").fillna(1).astype(int)

    cal_set = set(df["entry_date"]) | set(df["exit_date"])
    # 用长历史个股的 K 线日期补齐真实交易日历（避免只用信号日导致日历稀梳）
    cal_src = os.path.join(D.data, "bars", "600000.SS.csv.gz")
    if os.path.exists(cal_src):
        try:
            cal_set |= set(pd.read_csv(cal_src, usecols=["date"])["date"].astype(str))
        except Exception:  # noqa: BLE001
            pass
    cal = pd.Index(sorted(cal_set))
    pos = {d: i for i, d in enumerate(cal)}

    # ---- 资金占用（差分累积：建仓日 +entry，退出次日 -entry）
    cap = np.zeros(len(cal))
    cnt = np.zeros(len(cal))
    add = df.groupby("entry_date")["entry"].agg(["sum", "size"])
    for dstr, row in add.iterrows():
        cap[pos[dstr]] += row["sum"]
        cnt[pos[dstr]] += row["size"]
    for _, r in df.iterrows():
        k = pos[r["exit_date"]] + 1
        if k < len(cal):
            cap[k] -= r["entry"]
            cnt[k] -= 1
    cap = np.cumsum(cap)
    cnt = np.cumsum(cnt)

    # ---- 逐日盈亏（持仓期 mark-to-market，退出日按实际清仓价）
    dcols = [c for c in path.columns if c.startswith("d") and c[1:].isdigit()]
    dmat = path[dcols].to_numpy(dtype=float) / 100.0
    daily_pnl = np.zeros(len(cal))
    for i, r in enumerate(df.itertuples(index=False)):
        j = pos[r.entry_date]
        span = max(1, pos[r.exit_date] - j + 1)
        prev = 0.0
        for k in range(1, span + 1):
            if k == span:
                val = r.exit_ret / 100.0
            else:
                val = dmat[i, min(k - 1, dmat.shape[1] - 1)]
            if not np.isfinite(val):
                val = prev
            daily_pnl[j + k - 1] += (val - prev) * r.entry
            prev = val

    daily = pd.DataFrame({"日期": cal, "在持只数": np.round(cnt).astype(int),
                          "在持本金": np.round(cap, 2), "当日盈亏": np.round(daily_pnl, 2)})
    daily["累计盈亏"] = daily["当日盈亏"].cumsum().round(2)

    daily["月"] = pd.to_datetime(daily["日期"]).dt.to_period("M").astype(str)
    mon = daily.groupby("月").agg(交易日=("日期", "size"),
                                  月均在持本金=("在持本金", "mean"),
                                  月均只数=("在持只数", "mean"),
                                  月盈亏=("当日盈亏", "sum")).reset_index()
    mon["月收益率%"] = (mon["月盈亏"] / mon["月均在持本金"].replace(0, np.nan) * 100).round(3)
    closed_m = df[~df["open"]].copy()
    closed_m["月"] = pd.to_datetime(closed_m["exit_date"]).dt.to_period("M").astype(str)
    cnt_m = closed_m.groupby("月").size().rename("平仓笔数")
    mon = mon.merge(cnt_m, on="月", how="left").fillna({"平仓笔数": 0})
    mon["平仓笔数"] = mon["平仓笔数"].astype(int)
    mon["月均在持本金"] = mon["月均在持本金"].round(2)
    mon["月均只数"] = mon["月均只数"].round(2)
    mon["月盈亏"] = mon["月盈亏"].round(2)

    total_pnl = float(daily_pnl.sum())
    n_month = len(mon)
    avg_cap = float(daily["在持本金"].mean())
    monthly_pnl = total_pnl / n_month if n_month else np.nan
    monthly_ret = monthly_pnl / avg_cap if avg_cap else np.nan
    simple = monthly_ret * 12
    comp = (1 + monthly_ret) ** 12 - 1

    # ---- IRR（交易日折现，252 日/年；无解时置空）
    cf = np.zeros(len(cal))
    for dstr, v in df.groupby("entry_date")["entry"].sum().items():
        cf[pos[dstr]] -= v
    for r in df.itertuples(index=False):
        cf[pos[r.exit_date]] += r.entry * (1 + r.exit_ret / 100)
    t = np.arange(len(cal)) / 252.0

    def npv(rate):
        return float((cf / (1 + rate) ** t).sum())

    irr = float("nan")
    grid = np.linspace(-0.9, 3.0, 391)
    vals = [npv(x) for x in grid]
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa == 0:
            irr = float(a)
            break
        if fa * fb < 0:
            lo, hi = float(a), float(b)
            for _ in range(120):
                mid = (lo + hi) / 2
                if npv(mid) * fa > 0:
                    lo = mid
                else:
                    hi = mid
            irr = (lo + hi) / 2
            break

    stats = pd.DataFrame([
        ("月均在持本金", f"{avg_cap:,.0f} 元"),
        ("月均盈亏", f"{monthly_pnl:+,.2f} 元"),
        ("月均收益率", f"{monthly_ret:+.3%}"),
        ("年化（简单）", f"{simple:+.2%}"),
        ("年化（复利）", f"{comp:+.2%}"),
        ("年化（IRR）", f"{irr:+.2%}" if np.isfinite(irr) else "无解（资金流总净额为负）"),
        ("月度收益率中位", f"{mon['月收益率%'].median():+.3f}%"),
        ("盈利月", f"{(mon['月盈亏'] > 0).sum()} / {n_month}（{(mon['月盈亏'] > 0).mean():.1%}）"),
        ("峰值占用", f"{daily['在持本金'].max():,.0f} 元（{daily.loc[daily['在持本金'].idxmax(), '日期']}）"),
        ("平均同时在持", f"{daily['在持只数'].mean():.2f} 只"),
        ("总盈亏", f"{total_pnl:+,.0f} 元"),
        ("区间月数", f"{n_month}"),
    ], columns=["指标", "值"])

    # 数值版汇总（给看板用，避免前端再算一遍）
    peak_i = int(daily["在持本金"].idxmax())
    summary = {
        "avg_month_capital_1": round(avg_cap, 2),
        "avg_month_pnl_1": round(monthly_pnl, 2),
        "avg_month_ret": round(monthly_ret * 100, 3),
        "annual_ret": round(comp * 100, 2),
        "simple_annual": round(simple * 100, 2),
        "annual_irr": round(irr * 100, 2) if np.isfinite(irr) else None,
        "peak_capital_1": round(float(daily["在持本金"].max()), 2),
        "peak_date": str(daily.loc[peak_i, "日期"]),
        "avg_positions": round(float(daily["在持只数"].mean()), 2),
        "win_months": int((mon["月盈亏"] > 0).sum()),
        "valid_months": int(n_month),
        "total_pnl": round(total_pnl, 2),
        "months": [
            {"月份": r["月"], "平均在持仓位数": r["月均只数"],
             "月均在持本金_1股": r["月均在持本金"], "当月平仓笔数": int(r["平仓笔数"]),
             "当月盈亏_1股": r["月盈亏"],
             "月度收益率%": None if pd.isna(r["月收益率%"]) else r["月收益率%"]}
            for _, r in mon.iterrows()
        ],
    }
    with open(os.path.join(OUT, "资金占用_汇总.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return stats, mon, daily


# ---------------------------------------------------------------- 主流程
def main():
    df = pd.read_csv(os.path.join(OUT, "signals_v3.csv"), dtype={"code": str, "symbol": str})
    for c in ("date", "entry_date", "exit_date"):
        df[c] = df[c].astype(str)
    df["年份"] = df["date"].str[:4]
    y = pd.to_numeric(df["年份"], errors="coerce")
    seg = pd.cut(y, bins=[2004, 2009, 2014, 2019, 2024, 2026],
                 labels=["2005-2009", "2010-2014", "2015-2019", "2020-2024", "2025-2026"])
    df["五年段"] = seg.astype(str)

    ov = overview(df)
    dist = exit_dist(df)
    paths = by_path(df)
    years = by_period(df, "年份", "年份")
    segs = by_period(df, "五年段", "五年段")
    pq = path_quantiles(df)
    gdetail, gpivot = grid_table()
    path = pd.read_csv(os.path.join(OUT, "持仓路径.csv"))
    if len(path) != len(df):
        raise SystemExit("持仓路径.csv 与 signals_v3.csv 行数不一致，请重跑 run_v3.py")
    cstats, monthly, daily = capital(df, path)

    top = df[df["score"] >= P.min_score].sort_values(["date", "score", "vr"],
                                                     ascending=[True, False, True])
    top["rank"] = top.groupby("date").cumcount() + 1
    top = top[top["rank"] <= P.top_n]

    prof = pd.DataFrame([
        ("参数档", P.name),
        ("股价区间（元）", f"{P.min_price:g} ~ {P.max_price:g}"),
        ("ADV20 下限（元）", f"{P.min_adv:,.0f}"),
        ("ATR20 上限", f"{P.atr20_max:.0%}"),
        ("距 MA60 上限", f"{P.dist_ma60_max:.0%}"),
        ("60 日涨幅上限", f"{P.gain60_max:.0%}"),
        ("量比区间", f"{P.vol_ratio_lo} ~ {P.vol_ratio_hi}"),
        ("大阳线阈值", f"max({P.big_yang_pct:.0%}, {P.big_yang_atr_mult}×ATR20)"),
        ("K4 实体要求", f"{P.pierce_body_pct:.0%}（严格穿三线）"),
        ("事件冷却", f"|涨跌|≥{P.shock_pct:.0%} 或 跳空≥{P.shock_gap:.0%} → {P.cooldown_days} 日"),
        ("K7 箱体", f"{P.box_lookback} 根 / 高≤{P.box_height_max:.0%} / 上沿≥{P.box_touch_upper} 次 / "
                    f"下沿≥{P.box_touch_lower} 次 / 追踪 {P.box_track_max} 日 / 冷却 {P.box_cooldown} 日"),
        ("清仓", f"+{P.take_profit:.0%} 止盈 / -{P.stop_loss:.0%} 止损 / {P.max_hold} 日到期"),
        ("入场", "次日开盘，高开>3% 放弃，一字板放弃"),
        ("股单", f"总分 ≥{P.min_score} 每日前 {P.top_n}"),
    ], columns=["项目", "取值"])

    bench_p = os.path.join(D.output, "市场基准.csv")
    bench = pd.read_csv(bench_p) if os.path.exists(bench_p) else None

    # ---------- 导出 CSV ----------
    rename = {"date": "信号日", "entry_date": "建仓日", "exit_date": "退出日", "code": "代码",
              "name": "名称", "board": "板块", "score": "总分", "pattern": "触发形态",
              "path": "路径", "close": "信号日收盘", "entry": "建仓价", "pct": "当日涨幅%",
              "vr": "量比", "atr20": "ATR20%", "adv20": "20日均额(万元)", "dist_ma60": "距MA60%",
              "gain60": "60日涨幅%", "gap_next": "次日跳空%", "hold_days": "持有日",
              "exit_type": "退出方式", "exit_ret": "清仓收益率%"}
    keep = ["date", "entry_date", "code", "name", "board", "score", "pattern", "path", "close",
            "entry", "pct", "vr", "atr20", "adv20", "dist_ma60", "gain60", "gap_next",
            "exit_date", "exit_type", "hold_days", "exit_ret", "r1", "r5", "r15", "r30",
            "max30", "min30"]
    mainout = df[[c for c in keep if c in df.columns]].rename(columns=rename)
    mainout.to_csv(os.path.join(OUT, "全部信号_V3.csv"), index=False, encoding="utf-8-sig")

    topr = top[[c for c in keep if c in df.columns]].rename(columns=rename)
    topr.to_csv(os.path.join(OUT, "每日股单_前5.csv"), index=False, encoding="utf-8-sig")
    pq.to_csv(os.path.join(OUT, "路径分位数.csv"), index=False, encoding="utf-8-sig")
    if gdetail is not None:
        gdetail.to_csv(os.path.join(OUT, "止盈止损回测.csv"), index=False, encoding="utf-8-sig")
    monthly.to_csv(os.path.join(OUT, "资金占用_月度.csv"), index=False, encoding="utf-8-sig")
    daily.to_csv(os.path.join(OUT, "资金占用_日度.csv"), index=False, encoding="utf-8-sig")
    segs.to_csv(os.path.join(OUT, "分区回测_五年段.csv"), index=False, encoding="utf-8-sig")
    years.to_csv(os.path.join(OUT, "分区回测_年度.csv"), index=False, encoding="utf-8-sig")

    # ---------- Excel ----------
    excel = os.path.join(OUT, "回测结果_V3.xlsx")
    with pd.ExcelWriter(excel, engine="openpyxl") as w:
        ov.to_excel(w, sheet_name="总览", index=False)
        dist.to_excel(w, sheet_name="出场分布", index=False)
        paths.to_excel(w, sheet_name="路径对比", index=False)
        topr.to_excel(w, sheet_name="每日股单(前5)", index=False)
        mainout.to_excel(w, sheet_name="全部信号", index=False)
        years.to_excel(w, sheet_name="按年统计", index=False)
        segs.to_excel(w, sheet_name="五年段统计", index=False)
        pq.to_excel(w, sheet_name="路径分位数", index=False)
        if gdetail is not None:
            gdetail.to_excel(w, sheet_name="止盈止损42组", index=False)
            gpivot.to_excel(w, sheet_name="止盈止损矩阵", index=False)
        cstats.to_excel(w, sheet_name="资金占用", index=False)
        monthly.to_excel(w, sheet_name="资金占用_月度", index=False)
        prof.to_excel(w, sheet_name="参数档", index=False)
        if bench is not None:
            bench.to_excel(w, sheet_name="市场基准", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                cells = list(col)[:400]
                width = max((len(str(c.value)) for c in cells if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(max(9, width * 1.5), 30)
            ws.freeze_panes = "A2"

    # ---------- Markdown ----------
    lines = [
        "# A股 V3 回测报告（按 `系统说明.md` 规则复刻）\n",
        f"- 信号区间：{df['date'].min()} ~ {df['date'].max()}",
        f"- 全部信号 **{len(df):,}** 条；个股 {df['symbol'].nunique():,} 只；每日前 5 股单 {len(topr):,} 条",
        f"- 建仓 = 信号日**次日开盘**；清仓 = +{P.take_profit:.0%} 止盈 / -{P.stop_loss:.0%} 止损 / "
        f"{P.max_hold} 日到期（逐日检查，同日双触发按止损）\n",
        "## 一、总览\n", md_table(ov), "",
        "## 二、出场分布\n", md_table(dist), "",
        "## 三、两条触发路径\n", md_table(paths), "",
        "## 四、按年统计\n", md_table(years), "",
        "## 五、五年段统计\n", md_table(segs), "",
        "## 六、持仓路径分位数（30 日内盘中最大涨/跌幅）\n", md_table(pq), "",
        "## 七、资金占用与年化（1 股/笔）\n", md_table(cstats), "",
    ]
    if gpivot is not None:
        lines += ["## 八、42 组止盈止损规则（平均收益%，行=止盈，列=止损）\n", md_table(gpivot), ""]
    if bench is not None:
        lines += ["## 九、同期市场基准\n", md_table(bench), ""]
    lines += ["## 十、参数档\n", md_table(prof), "",
              "## 十一、口径与已知局限\n",
              "1. 价格用 Yahoo `adjclose` 比例还原 O/H/L/C；股价带与 ADV20 用未复权价 × 原始量。",
              "2. 股票池为「今天仍在交易」的 5,222 只，存在幸存者偏差；早期年份偏差更大。",
              "3. 未扣佣金、印花税、滑点。",
              "4. 止盈止损按盘中最高/最低价成交；跳空开盘直接穿越时实际成交更差。",
              "5. 同日同时触及止盈与止损按最坏（止损）处理。",
              "6. 调仓假设为满仓等权 1 股/笔，未做资金约束与市值中性化。",
              "7. A股 适配：仅额外剔除 ST/退市整理（美股原文为剔除优先股/权证/SPAC）。"]
    with open(os.path.join(OUT, "回测报告_V3.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"信号 {len(df):,} 条 | 清仓胜率 {(df['exit_ret'] > 0).mean():.1%} | "
          f"清仓平均 {df['exit_ret'].mean():+.2f}% | 30日平均 {df['r30'].mean():+.2f}%")
    print(f"Excel -> {excel}")
    print(f"Markdown -> {os.path.join(OUT, '回测报告_V3.md')}")


if __name__ == "__main__":
    main()
