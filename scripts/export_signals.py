# -*- coding: utf-8 -*-
"""导出可入库的信号包（signals/）。

产物：
  signals/组合_ATR生产档.csv     全量 A-PLUS 生产档信号（含事后结果，可复核回测）
  signals/最新信号.csv           最近 N 个交易日、各策略的「待执行」信号（统一字段）
  signals/策略信号摘要.csv       每策略的信号条数 / 覆盖股票 / 起止日期 / 笔均净收益
  signals/README.md              字段字典与重建命令

原始大表（D2 43MB、V3 2.3MB、精选 2.3 万条）不入库，用 scripts 重建。
"""
import gzip
import os
import shutil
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

    gz_full()
    write_readme(summary)


FULL = [
    ("V3路径A.csv.gz", "signals_v3.csv"),
    ("K6星线.csv.gz", "早晨之星/signals_k6.csv"),
    ("D1回踩.csv.gz", "MA60策略/signals_d1.csv"),
    ("D2缠绕.csv.gz", "MA60缠绕/signals_d2.csv"),
    ("弱市反弹.csv.gz", "弱市反弹_信号.csv"),
    ("流动性扫荡.csv.gz", "流动性扫荡_信号.csv"),
    ("每日精选.csv.gz", "每日精选_模型_信号.csv"),
]


def gz_full():
    """全量信号压缩入库（原始 CSV 最大 43 MB，gz 后 0.2~15 MB）。"""
    d = os.path.join(SIG, "全量信号")
    os.makedirs(d, exist_ok=True)
    total = 0
    for out_name, rel in FULL:
        src = os.path.join(OUT, rel)
        if not os.path.exists(src):
            print(f"  跳过（缺文件）{rel}")
            continue
        dst = os.path.join(d, out_name)
        with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
        sz = os.path.getsize(dst)
        total += sz
        print(f"  全量信号/{out_name}  {sz / 1048576:.1f} MB")
    print(f"  全量信号合计 {total / 1048576:.1f} MB")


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
        "## 信号日 / 建仓日 / 出场（先看这个）",
        "",
        "**所有信号都是「收盘后生成、下一交易日开盘执行」。**",
        "",
        "| 列 / 概念 | 含义 |",
        "| --- | --- |",
        "| `date` | **信号日**：D0 收盘后用它及之前的数据算出来，写进表里 |",
        "| `entry_date` | **建仓日**：D1（下一交易日，跨周末/长假日历差 1~5 天）开盘买入；**空 = 还没到建仓日** |",
        "| `entry` | **建仓价** = D1 开盘价（原始价，便于对帐） |",
        "| `exit_day` | 持有交易日数（1~30，从建仓日起算） |",
        "| `exit_way` | 出场原因：`止盈` / `止损` / `结构止损` / `到期`；`未到期`·`持有中` = 数据末尾还没走，不计入统计 |",
        "",
        "**入场硬约束（所有策略共用）**：高开 ≥3% 放弃、一字板（振幅<0.5% 且收阳）跳过、",
        "换手率 >5% 剔除、ST/退市 剔除、T+1（建仓当天不卖）。",
        "",
        "**出场逐策略**（止盈看盘中最高、止损看盘中最低；同日双触按止损）：",
        "",
        "| 策略 | 止盈 | 止损 | 结构止损 | 时间止损 |",
        "| --- | ---: | ---: | --- | ---: |",
        "| V3 路径A（含 K7） | +8% | −15% | K7 用箱体下沿，与 −15% 取更紧者 | 30 日 |",
        "| K6 早晨之星 | +5% | −15% | 星线（T−1）最低价 | 30 日 |",
        "| D1 回踩 | +8% | −15% | 跌破 MA60 —— **当前关闭** | 30 日 |",
        "| D2 缠绕 | +8% | −15% | — | 30 日 |",
        "| 每日精选 | +8% | −15% | — | 30 日 |",
        "| 弱市反弹 | min(2×风险, +8%) | 信号日低点 − 0.3×ATR | — | 10 日 |",
        "| 流动性扫荡 | +8% | −15% | — | 30 日 |",
        "| A-PLUS 组合 | 沿用来源策略，不自设进出场 | | | |",
        "",
        "**信号归属**：组合表 `策略` 列 = 这条来自哪个策略（D1/D2/V3/K6），",
        "`rank_in_day` = 当天按 atr20 升序的顺位，**只有 1~5 真正买入**；组合不是新策略，只是重新排队。",
        "",
        "> 完整口径（时间轴图、字段字典、5 个常见坑）：[`docs/输出与执行口径_20261214.md`](../docs/输出与执行口径_20261214.md)",
        "",
        "## 字段",
        "",
        "`code` 6 位代码带交易所后缀、`name` 名称、`策略` 来源策略、`评分` 策略内打分（**跨策略不可比**）、",
        "`收盘` 信号日收盘价、`atr20` 20 日均幅（% 价格）、`备注` V3 的形态标签（其余策略空）。",
        "",
        "组合表另有 `exit_ret` 毛收益（%）、`net_ret` 扣 0.3% 双边后的净收益、`rank_in_day` 当日 slot 顺位。",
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
        "## 全量信号（`全量信号/`）",
        "",
        "原始 CSV 太大，压缩入库；`gunzip` 后即可用 pandas 直接读：",
        "",
        "| 文件 | 解压后 | 条数 |",
        "| --- | ---: | ---: |",
        "| `全量信号/D2缠绕.csv.gz` | ~43 MB | 145,266 |",
        "| `全量信号/D1回踩.csv.gz` | ~7.9 MB | 26,503 |",
        "| `全量信号/流动性扫荡.csv.gz` | ~5.0 MB | 24,363 |",
        "| `全量信号/V3路径A.csv.gz` | ~2.3 MB | 9,293 |",
        "| `全量信号/弱市反弹.csv.gz` | ~1.9 MB | 3,814 |",
        "| `全量信号/K6星线.csv.gz` | ~640 KB | 3,097 |",
        "| `全量信号/每日精选.csv.gz` | ~1.1 MB | 23,550 |",
        "",
        "个股日线（`data/bars/`，386 MB）与 `output/` 全量产物不入库，用 `fetch_incremental.py` 重建。",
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
