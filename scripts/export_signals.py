# -*- coding: utf-8 -*-
"""导出可入库的信号包（signals/）。

产物：
  signals/组合_ATR生产档.csv     全量 A-PLUS 生产档信号（含事后结果，可复核回测）
  signals/最新信号.csv           最近 N 个交易日、各策略的「待执行」信号（统一字段）
  signals/策略信号摘要.csv       每策略的信号条数 / 覆盖股票 / 起止日期 / 笔均净收益
  signals/README.md              字段字典与重建命令

原始大表（D2 43MB、V3 2.3MB、精选 2.3 万条）不入库，用 scripts 重建。
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import mdirs  # noqa: E402

OUT = mdirs("A股").output
SIG = os.path.join(mdirs("A股").base, "signals")
LAST_N_DAYS = 3

# 策略 -> (文件, 字段映射)
SRC = {
    "V3路径A": ("signals_v3.csv", dict(score="score", close="close", note="pattern")),
    "K6星线": ("早晨之星/signals_k6.csv", dict(score="score", close="close", note="")),
    "D1回踩": ("MA60策略/signals_d1.csv", dict(score="score", close="close", note="")),
    "D2缠绕": ("MA60缠绕/signals_d2.csv", dict(score="score", close="close", note="")),
    "弱市反弹": ("弱市反弹_信号.csv", dict(score="score", close="close", note="")),
    "流动性扫荡": ("流动性扫荡_信号.csv", dict(score="score", close="close", note="")),
}


def load(rel):
    p = os.path.join(OUT, rel)
    if not os.path.exists(p):
        print(f"  跳过（缺文件）{rel}")
        return None
    d = pd.read_csv(p, dtype={"code": str}, low_memory=False)
    d["date"] = d["date"].astype(str)
    if "entry_date" in d.columns:
        d["entry_date"] = d["entry_date"].astype(str)
    return d


def main():
    os.makedirs(SIG, exist_ok=True)
    frames, summary = [], []

    for name, (rel, mp) in SRC.items():
        d = load(rel)
        if d is None or not len(d):
            continue
        latest = d["date"].max()
        win = sorted(d["date"].unique())[-LAST_N_DAYS:]
        w = d[d["date"].isin(win)].copy()
        note_col = mp["note"]
        f = pd.DataFrame({
            "date": w["date"],
            "entry_date": w.get("entry_date", w["date"]),
            "code": w["code"],
            "name": w["name"],
            "策略": name,
            "评分": pd.to_numeric(w.get(mp["score"]), errors="coerce"),
            "收盘": pd.to_numeric(w.get(mp["close"]), errors="coerce"),
            "atr20": pd.to_numeric(w.get("atr20"), errors="coerce"),
            "备注": (w[note_col].astype(str) if note_col and note_col in w.columns else ""),
        })
        frames.append(f)

        net = None
        if "exit_ret" in d.columns:
            c = 0.3
            net = pd.to_numeric(d["exit_ret"], errors="coerce") - c
        summary.append(dict(
            策略=name, 信号条数=len(d),
            覆盖股票=d["code"].nunique(),
            起始日=d["date"].min(), 最新日=latest,
            笔均净收益=round(float(net.mean()), 3) if net is not None else None,
            胜率=round(float((net > 0).mean() * 100), 1) if net is not None else None,
        ))
        print(f"  {name:<6} 表内 {len(d):>7} 条，最新 {latest}，近 {LAST_N_DAYS} 日 {len(f)} 条")

    if frames:
        allsig = pd.concat(frames, ignore_index=True)
        allsig = allsig.sort_values(["date", "策略", "评分"], ascending=[False, True, False])
        allsig.to_csv(os.path.join(SIG, "最新信号.csv"), index=False, encoding="utf-8-sig")
        print(f"  最新信号.csv  {len(allsig)} 条，日期 {allsig['date'].min()} ~ {allsig['date'].max()}")

    combo = os.path.join(OUT, "高胜率组合_信号_atr.csv")
    if os.path.exists(combo):
        c = pd.read_csv(combo, dtype={"code": str})
        c.to_csv(os.path.join(SIG, "组合_ATR生产档.csv"), index=False, encoding="utf-8-sig")
        print(f"  组合_ATR生产档.csv  {len(c)} 条，最新入场 {c['entry_date'].astype(str).max()}")

    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(SIG, "策略信号摘要.csv"), index=False, encoding="utf-8-sig")
        print(f"  策略信号摘要.csv  {len(summary)} 个策略")

    write_readme(summary)


def write_readme(summary):
    lines = [
        "# signals/ —— A股信号包",
        "",
        "这里只放**可直接查看/复核**的信号产物。大数据表不入库，用脚本本地重建（见下）。",
        "",
        "| 文件 | 内容 | 说明 |",
        "| --- | --- | --- |",
        "| `组合_ATR生产档.csv` | A-PLUS 生产档全部信号（5,900 条） | 含 `exit_ret/exit_day/exit_way`，是回测的原始底表 |",
        "| `最新信号.csv` | 6 个策略各自最近 3 个信号日（约 180 条） | 统一字段，按日期倒序；各策略节奏不同，日期跨度不等 |",
        "| `策略信号摘要.csv` | 每策略条数 / 覆盖股票 / 起止日 / 笔均与胜率 | 成本按 0.3% 双边扣 |",
        "",
        "## 字段",
        "",
        "`date` 信号日（收盘后生成）、`entry_date` 执行日（次日开盘买入）、`code` 6 位代码带交易所后缀、",
        "`name` 名称、`策略` 来源策略、`评分` 策略内打分（越高越优先）、`收盘` 信号日收盘价、",
        "`atr20` 20 日均幅（% 价格）、`备注` V3 的形态标签。",
        "",
        "组合表另有 `entry` 实际入场价、`exit_ret` 持有收益（%）、`exit_day` 持有天数、",
        "`exit_way` 离场原因（到期/止盈/止损）、`rank_in_day` 当日 slot 序、`net_ret` 扣成本后收益。",
        "",
        "## 重建",
        "",
        "```bash",
        "python scripts/fetch_incremental.py      # 增量个股日线",
        "python scripts/fetch_index_bars.py       # 上证/深成/沪深300",
        "python scripts/benchmark_forward.py --market A股",
        "python scripts/run_backtest.py --profile A股-V3 --out output/signals_v3.csv",
        "python scripts/run_k6_strategy.py && python scripts/run_ma60_strategy.py && python scripts/run_ma60_hug_strategy.py",
        "python scripts/build_weak_rebound.py && python scripts/build_liquidity_sweep.py",
        "python scripts/optimize_sort.py          # A-PLUS 生产档（atr20 升序，每天 5 只）",
        "python scripts/export_signals.py         # 本目录",
        "```",
        "",
        "## 不入库的大表",
        "",
        "| 文件 | 体量 |",
        "| --- | ---: |",
        "| `output/MA60缠绕/signals_d2.csv` | ~43 MB（14.5 万条） |",
        "| `output/signals_v3.csv` | ~2.3 MB |",
        "| `output/每日精选_模型_信号.csv` | ~2.3 万条 |",
        "",
    ]
    if summary:
        lines += ["## 当前摘要", "", "| 策略 | 条数 | 覆盖股票 | 最新日 | 笔均净收益 | 胜率 |", "| --- | ---: | ---: | --- | ---: | ---: |"]
        for s in summary:
            m = "" if s["笔均净收益"] is None else f"{s['笔均净收益']:.3f}%"
            w = "" if s["胜率"] is None else f"{s['胜率']:.1f}%"
            lines.append(f"| {s['策略']} | {s['信号条数']:,} | {s['覆盖股票']:,} | {s['最新日']} | {m} | {w} |")
        lines.append("")

    p = os.path.join(SIG, "README.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  写出 {p}")


if __name__ == "__main__":
    main()
