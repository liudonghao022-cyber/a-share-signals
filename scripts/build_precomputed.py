# -*- coding: utf-8 -*-
"""把「重算报告/看板必需、但原始 CSV 太大」的表压到 data/precomputed/ 入库。

目的：别人 clone 下来**不抓 386 MB 个股日线**，也能重算出与仓库里 HTML 报告一致的数字。

产物（全部 gz）：
  信号退出明细.csv.gz        V3/K7 出场结果（path_stats.py）
  持仓路径.csv.gz            V3/K7 的 d1..d30 路径（path_stats.py）
  benchmark_forward.csv.gz   等权/上证基准的前向收益
  高胜率组合_信号{档}.csv.gz  8 个组合对照档（报告里的「组合适配对照表」）
  每日精选_路径.csv.gz        每日精选的建仓价 + d1..d30 + 出场（需 bars，一次性算好）
  弱市反弹_路径.csv.gz        弱市反弹的建仓价 + d1..d30
  流动性扫荡_路径.csv.gz      流动性扫荡的建仓价 + d1..d30

跑法：python scripts/build_precomputed.py         （数据更新后重跑一次即可）
"""
import gzip
import io
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build_report_html as B  # noqa: E402
from lib.paths import mdirs  # noqa: E402

d = mdirs("A股")
PRE = os.path.join(d.data, "precomputed")

# 直接复制的小表
COPY = [
    "信号退出明细.csv",
    "持仓路径.csv",
    "benchmark_forward.csv",
    "高胜率组合_信号.csv",
    "高胜率组合_信号_atr.csv",
    "高胜率组合_信号_d1_top3.csv",
    "高胜率组合_信号_new_top3.csv",
    "高胜率组合_信号_new_top5.csv",
    "高胜率组合_信号_old_top3.csv",
    "高胜率组合_信号_r8a_top3.csv",
    "高胜率组合_信号_r8c_top3.csv",
    "高胜率组合_信号_r8d_top3.csv",
]


def gz_copy(src, dst):
    with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)
    return os.path.getsize(dst)


def main():
    os.makedirs(PRE, exist_ok=True)
    total = 0

    for name in COPY:
        src = os.path.join(d.output, name)
        if not os.path.exists(src):
            print(f"  跳过（缺文件）{name}")
            continue
        dst = os.path.join(PRE, name.replace(".csv", ".csv.gz"))
        sz = gz_copy(src, dst)
        total += sz
        print(f"  {os.path.basename(dst):<34} {sz / 1048576:6.2f} MB")

    # 每日精选：信号表本身没有出场，用 bars 现算一次并缓存
    dl = B.rd("每日精选_模型_信号.csv")
    if len(dl):
        dl["date"] = dl["date"].astype(str)
        dl["need_exit"] = True
        p = B.build_extra_paths(d, dl)          # 不传 cache，强制现算
        dst = os.path.join(PRE, "每日精选_路径.csv.gz")
        with gzip.open(dst, "wt", encoding="utf-8-sig", newline="") as f:
            p.to_csv(f, index=False)
        sz = os.path.getsize(dst)
        total += sz
        print(f"  每日精选_路径.csv.gz               {sz / 1048576:6.2f} MB（{len(p):,} 条）")

    sw = B.rd("流动性扫荡_信号.csv")
    if len(sw):
        sw["date"] = sw["date"].astype(str)
        sw["need_exit"] = False
        p = B.build_extra_paths(d, sw)
        dst = os.path.join(PRE, "流动性扫荡_路径.csv.gz")
        with gzip.open(dst, "wt", encoding="utf-8-sig", newline="") as f:
            p.to_csv(f, index=False)
        sz = os.path.getsize(dst)
        total += sz
        print(f"  流动性扫荡_路径.csv.gz             {sz / 1048576:6.2f} MB（{len(p):,} 条）")

    rb = B.rd("弱市反弹_信号.csv")
    if len(rb):
        rb["date"] = rb["date"].astype(str)
        rb["need_exit"] = False
        p = B.build_extra_paths(d, rb)
        dst = os.path.join(PRE, "弱市反弹_路径.csv.gz")
        with gzip.open(dst, "wt", encoding="utf-8-sig", newline="") as f:
            p.to_csv(f, index=False)
        sz = os.path.getsize(dst)
        total += sz
        print(f"  弱市反弹_路径.csv.gz               {sz / 1048576:6.2f} MB（{len(p):,} 条）")

    print(f"\n  data/precomputed 合计 {total / 1048576:.1f} MB，{len(os.listdir(PRE))} 个文件")


if __name__ == "__main__":
    main()
