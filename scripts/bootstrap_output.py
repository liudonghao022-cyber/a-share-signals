# -*- coding: utf-8 -*-
"""离线还原 output/：不抓个股日线也能重算报告。

数据来源只有两处（都在仓库里）：
  signals/全量信号/*.csv.gz      各策略全量信号（7 张）
  signals/组合_ATR生产档.csv      A-PLUS 生产档交易记录
  data/precomputed/*.csv.gz      报告所需的路径/基准/组合对照档（见 build_precomputed.py）

跑法：
  python scripts/bootstrap_output.py            # 还原（已存在则跳过）
  python scripts/bootstrap_output.py --force    # 覆盖
随后即可：
  python scripts/build_report_html.py           # 重算报告（数字应与仓库 HTML 一致）

说明：本脚本只「复制/解压」，不计算任何指标；抓数（fetch_incremental.py）仍是
增量更新个股日线的唯一途径，386 MB 日线不入库。
"""
import argparse
import gzip
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import mdirs  # noqa: E402

d = mdirs("A股")
SIG = os.path.join(d.base, "signals")
PRE = os.path.join(d.data, "precomputed")

# signals/全量信号/<源> → output/<目标>
FROM_SIGNALS = [
    ("V3路径A.csv.gz", "signals_v3.csv"),
    ("K6星线.csv.gz", "早晨之星/signals_k6.csv"),
    ("D1回踩.csv.gz", "MA60策略/signals_d1.csv"),
    ("D2缠绕.csv.gz", "MA60缠绕/signals_d2.csv"),
    ("弱市反弹.csv.gz", "弱市反弹_信号.csv"),
    ("流动性扫荡.csv.gz", "流动性扫荡_信号.csv"),
    ("每日精选.csv.gz", "每日精选_模型_信号.csv"),
]
FROM_SIGNALS_PLAIN = [
    ("组合_ATR生产档.csv", "高胜率组合_信号_atr.csv"),
]


def gunzip(src, dst):
    with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return os.path.getsize(dst)


def restore_dashboard(force=False):
    """还原看板静态数据：dashboard/pack/*.js.gz → dashboard/data/*.js"""
    pack = os.path.join(d.base, "dashboard", "pack")
    out = os.path.join(d.base, "dashboard", "data")
    if not os.path.isdir(pack):
        print(f"  看板数据包不存在：{pack}")
        return 0
    os.makedirs(out, exist_ok=True)
    n = 0
    for fn in sorted(os.listdir(pack)):
        if not fn.endswith(".js.gz"):
            continue
        dst = os.path.join(out, fn[:-3])
        if os.path.exists(dst) and not force:
            continue
        gunzip(os.path.join(pack, fn), dst)
        n += 1
    print(f"  看板：还原 {n} 个 js 到 dashboard/data/（个股 K 线 bars/ 不入库）")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    ap.add_argument("--dashboard", action="store_true", help="同时还原看板静态数据（10.7 MB）")
    ap.add_argument("--only-dashboard", action="store_true", help="只还原看板数据")
    a = ap.parse_args()

    if a.only_dashboard:
        restore_dashboard(a.force)
        return
    if a.dashboard:
        restore_dashboard(a.force)

    os.makedirs(d.output, exist_ok=True)
    ok, skip, miss = 0, 0, []

    for src_name, rel in FROM_SIGNALS:
        src = os.path.join(SIG, "全量信号", src_name)
        dst = os.path.join(d.output, rel)
        if not os.path.exists(src):
            miss.append(src_name)
            continue
        if os.path.exists(dst) and not a.force:
            skip += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sz = gunzip(src, dst)
        ok += 1
        print(f"  {rel:<34} {sz / 1048576:6.2f} MB  ← signals/全量信号/{src_name}")

    for src_name, rel in FROM_SIGNALS_PLAIN:
        src = os.path.join(SIG, src_name)
        dst = os.path.join(d.output, rel)
        if not os.path.exists(src):
            miss.append(src_name)
            continue
        if os.path.exists(dst) and not a.force:
            skip += 1
            continue
        shutil.copyfile(src, dst)
        ok += 1
        print(f"  {rel:<34} {os.path.getsize(dst) / 1048576:6.2f} MB  ← signals/{src_name}")

    if os.path.isdir(PRE):
        for fn in sorted(os.listdir(PRE)):
            if not fn.endswith(".csv.gz"):
                continue
            src = os.path.join(PRE, fn)
            dst = os.path.join(d.output, fn[:-3])
            if os.path.exists(dst) and not a.force:
                skip += 1
                continue
            sz = gunzip(src, dst)
            ok += 1
            print(f"  {fn[:-3]:<34} {sz / 1048576:6.2f} MB  ← data/precomputed/{fn}")

    print(f"\n  还原 {ok} 个文件，跳过 {skip} 个（已存在，--force 覆盖）")
    if miss:
        print(f"  缺失 {len(miss)} 个：{', '.join(miss)}（仓库不完整？）")
    print("\n  下一步：python scripts/build_report_html.py   （重算报告）")
    print("         或直接打开仓库根目录的 回测报告_A股_20261214.html（现成结果）")


if __name__ == "__main__":
    main()
