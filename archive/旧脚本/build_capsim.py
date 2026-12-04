# -*- coding: utf-8 -*-
"""把资金模拟结果打包给看板：dashboard/data/capsim.js"""
import json
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

STEP = 3   # 曲线降采样（每 3 个交易日取 1 个点）


def main():
    d = mdirs("A股", create=True)
    cur = pd.read_csv(os.path.join(d.output, "资金曲线.csv"), index_col=0)
    met = pd.read_csv(os.path.join(d.output, "资金模拟.csv"))
    var = pd.read_csv(os.path.join(d.output, "提收益方案对比.csv"))

    dates = list(cur.index)[::STEP]
    series = {}
    for c in cur.columns:
        series[c] = [round(float(v), 1) for v in cur[c].values[::STEP]]

    payload = {
        "mode": str(met["模式"].iloc[0]) if "模式" in met else "",
        "dates": dates,
        "series": series,
        "base": met.to_dict(orient="records"),
        "variants": var.to_dict(orient="records"),
    }
    out = os.path.join(d.base, "dashboard", "data", "capsim.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.__CAPSIM=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"-> {out}  ({os.path.getsize(out)/1024:.0f} KB, {len(dates)} 个点)")


if __name__ == "__main__":
    main()
