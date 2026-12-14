# -*- coding: utf-8 -*-
"""把看板的静态数据（dashboard/data/*.js，不含个股 K 线）压成 gz 入库。

看板是纯前端：index.html 用 <script src="data/xxx.js"> 加载数据。
这些 js 合计 ~55 MB（其中 signals_d2.js 44 MB），gz 后能压到 ~10 MB，适合入库。

产物：dashboard/pack/*.js.gz
还原：python scripts/bootstrap_output.py --dashboard

个股 K 线（dashboard/data/bars/，812 MB / 7,976 个文件）**不入库**，
需要时用 python scripts/build_dashboard.py 重生（依赖 data/bars/）。
"""
import gzip
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import mdirs  # noqa: E402

d = mdirs("A股")
DATA = os.path.join(d.base, "dashboard", "data")
PACK = os.path.join(d.base, "dashboard", "pack")


def main():
    os.makedirs(PACK, exist_ok=True)
    total = 0
    n = 0
    for fn in sorted(os.listdir(DATA)):
        src = os.path.join(DATA, fn)
        if not fn.endswith(".js") or not os.path.isfile(src):
            continue
        dst = os.path.join(PACK, fn + ".gz")
        with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
        a, b = os.path.getsize(src), os.path.getsize(dst)
        total += b
        n += 1
        print(f"  {fn:<24} {a / 1048576:6.2f} MB → {b / 1048576:6.2f} MB")
    print(f"\n  dashboard/pack 合计 {total / 1048576:.1f} MB，{n} 个文件")
    print("  还原：python scripts/bootstrap_output.py --dashboard")


if __name__ == "__main__":
    main()
