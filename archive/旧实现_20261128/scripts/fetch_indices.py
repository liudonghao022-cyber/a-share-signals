# -*- coding: utf-8 -*-
"""A股 基准指数区间涨跌 -> ../output/市场基准.csv"""
import argparse
import json
import os
import sys
import time
import urllib.request

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
P1, P2 = 1104508800, 1795622400
IDX = {"000001.SS": "上证指数", "399001.SZ": "深证成指"}


def fetch(sym):
    u = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
         f"?period1={P1}&period2={P2}&interval=1d")
    for _ in range(3):
        try:
            req = urllib.request.Request(u, headers=UA)
            doc = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
            res = (doc.get("chart") or {}).get("result")
            if not res:
                return None
            d = res[0]
            q = d["indicators"]["quote"][0]["close"]
            return [(time.strftime("%Y-%m-%d", time.gmtime(t + 8 * 3600)), c)
                    for t, c in zip(d["timestamp"], q) if c]
        except Exception:  # noqa: BLE001
            time.sleep(1.5)
    return None


def main():
    out = []
    for sym, name in IDX.items():
        rows = fetch(sym)
        if not rows or len(rows) < 5:
            print(f"{name} 无数据")
            continue
        a, b = rows[0], rows[-1]
        out.append({"指数": name, "代码": sym, "起始日": a[0], "起始点位": round(a[1], 2),
                    "结束日": b[0], "结束点位": round(b[1], 2),
                    "区间涨跌幅%": round((b[1] / a[1] - 1) * 100, 2)})
    d = mdirs(create=True)
    path = os.path.join(d.output, "市场基准.csv")
    pd.DataFrame(out).to_csv(path, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(out).to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
