# -*- coding: utf-8 -*-
"""每日一键更新：抓取 → 基准 → 市场状态 → 回测 → 退出/路径 → 资金 → 早晨之星 → 看板。

被 `dashboard/serve.py` 的「更新数据」按钮调用，也可以手动跑：
    python scripts/daily_update.py
进度写到 output/update_status.json，页面轮询这个文件显示步骤。
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

D = mdirs("A股", create=True)
STATUS = os.path.join(D.output, "update_status.json")
LOGDIR = os.path.join(BASE, "logs")


def write_status(**kw):
    cur = {}
    if os.path.exists(STATUS):
        try:
            cur = json.load(open(STATUS, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cur = {}
    cur.update(kw)
    cur["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


STEPS = [
    ("抓取最新行情", ["scripts/fetch_incremental.py"]),
    ("重建全市场等权基准", ["scripts/benchmark_forward.py"]),
    ("更新市场状态（MA200）", ["lib/market_state.py"]),
    ("重跑 V3 回测", ["scripts/run_backtest.py", "--profile", "A股-V3", "--end", "{END}",
                     "--out", "output/signals_v3.csv"]),
    ("计算持仓路径与退出", ["scripts/path_stats.py"]),
    ("资金占用（1 股口径）", ["scripts/capital_stats.py"]),
    ("收益率分布（30日最大涨跌幅）", ["scripts/dist_chart.py"]),
    ("早晨之星策略", ["scripts/run_k6_strategy.py", "--end", "{END}"]),
    ("D1 MA60 突破回踩", ["scripts/run_ma60_strategy.py", "--drop", "r3", "--end", "{END}"]),
    ("D2 MA60 缠绕突破", ["scripts/run_ma60_hug_strategy.py", "--end", "{END}"]),
    ("净值模拟", ["scripts/capital_sim.py"]),
    ("分策略资金（槽位）", ["scripts/capital_plan.py"]),
    ("四策略统计（资金/分布/分位）", ["scripts/build_strategy_stats.py"]),
    ("回撤明细", ["scripts/build_drawdown.py"]),
    ("基准对比", ["scripts/benchmark_compare.py"]),
    ("分策略股单", ["scripts/build_picks.py"]),
    ("图表（SVG）", ["scripts/build_charts.py"]),
    ("图表（PNG）", ["scripts/render_png.py"]),
    ("全量报告（股单/Excel/MD）", ["scripts/build_all_reports.py"]),
    ("看板数据", ["scripts/build_dashboard.py", "--recent-days", "260"]),
    ("条件说明页（HTML）", ["scripts/build_conditions_page.py"]),
]


def run_step(i, name, cmd, log_path):
    write_status(state="running", step=i, total=len(STEPS), step_name=name,
                 message=f"正在{name}…", started=START,
                 progress=f"{i}/{len(STEPS)}")
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== [{i}/{len(STEPS)}] {name}  {time.strftime('%H:%M:%S')} =====\n")
        lf.flush()
        p = subprocess.run([sys.executable] + cmd, cwd=BASE, stdout=lf,
                           stderr=subprocess.STDOUT, text=True)
    el = round(time.time() - t0, 1)
    if p.returncode != 0:
        tail = ""
        try:
            with open(log_path, encoding="utf-8", errors="ignore") as f:
                tail = "".join(f.readlines()[-25:])
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"{name} 失败（exit {p.returncode}）\n{tail[-1500:]}")
    return el


def last_closed_day():
    """最后一个已收盘交易日：15:05 之前算昨天，之后算今天（按本地日期）。"""
    now = time.localtime()
    day = time.strftime("%Y-%m-%d")
    if now.tm_hour * 60 + now.tm_min >= 15 * 60 + 5:
        return day
    prev = time.localtime(time.mktime(now) - 86400)
    return time.strftime("%Y-%m-%d", prev)


def last_data_date():
    try:
        import gzip
        import pandas as pd
        p = os.path.join(D.bars, "600519.SS.csv.gz")
        df = pd.read_csv(gzip.open(p, "rt", encoding="utf-8"), usecols=["date"])
        return str(df["date"].iloc[-1])
    except Exception:  # noqa: BLE001
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="跳过抓取（调试用）")
    ap.add_argument("--only", default="", help="只跑名字里含该关键字的步骤（调试用）")
    args = ap.parse_args()

    global START
    START = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(LOGDIR, exist_ok=True)
    log_path = os.path.join(LOGDIR, "daily_update_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
    write_status(state="running", step=0, total=len(STEPS), step_name="准备中",
                 message="开始更新…", started=START, log=os.path.relpath(log_path, BASE),
                 last_data_date=last_data_date())

    name = ""
    try:
        for i, (name, cmd) in enumerate(STEPS, 1):
            if args.skip_fetch and name.startswith("抓取"):
                continue
            if args.only and args.only not in name:
                continue
            end_day = last_closed_day()
            cmd = [c.replace("{END}", end_day) for c in cmd]
            run_step(i, name, cmd, log_path)
        ld = last_data_date()
        write_status(state="ok", step=len(STEPS), step_name="完成",
                     message=f"更新成功，数据日期 {ld}", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                     last_data_date=ld, log=os.path.relpath(log_path, BASE))
        print(f"更新成功，数据日期 {ld}")
        return 0
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        write_status(state="fail", step_name=name or "失败",
                     message=f"更新失败：{e}", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                     log=os.path.relpath(log_path, BASE))
        return 1


if __name__ == "__main__":
    sys.exit(main())
