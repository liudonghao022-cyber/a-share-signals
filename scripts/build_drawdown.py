# -*- coding: utf-8 -*-
"""生成回撤明细数据给看板：dashboard/data/drawdown.js"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

NAMES = {"V3": "V3 多头策略", "K7": "突破回踩 K7", "K6": "早晨之星",
         "D1": "D1 MA60 回踩", "D2": "D2 MA60 缠绕"}


def episodes(eq, dates, topn=5):
    eq = np.asarray(eq, float)
    dd = eq / np.maximum.accumulate(eq) - 1
    out, used = [], np.zeros(len(eq), bool)
    for _ in range(topn):
        d = np.where(used, 0, dd)
        t = int(d.argmin())
        if d[t] >= -0.01:
            break
        p = int(np.argmax(eq[: t + 1]))
        rec = None
        for k in range(t, len(eq)):
            if eq[k] >= eq[p]:
                rec = k
                break
        out.append({
            "rank": len(out) + 1,
            "peak": dates[p], "pv": round(float(eq[p]), 2),
            "trough": dates[t], "tv": round(float(eq[t]), 2),
            "dd": round(float(dd[t]) * 100, 2),
            "dn_days": int(t - p),
            "rec": dates[rec] if rec is not None else None,
            "up_days": int(rec - t) if rec is not None else None,
        })
        used[p: (rec if rec is not None else len(eq))] = True
    return out


def main():
    d = mdirs("A股", create=True)
    cur = pd.read_csv(os.path.join(d.output, "资金曲线.csv"), index_col=0)
    dates = list(cur.index)

    payload = {"strategies": []}
    rows = []
    for col in (c for c in ("V3", "K7", "K6", "D1", "D2") if c in cur.columns):
        if col not in cur.columns:
            continue
        eq = cur[col].values.astype(float)
        eps = episodes(eq, dates)
        # 本金口径：净值相对初始本金的最大亏损（非标准，仅回答「有没有亏到本金」）
        init = float(eq[0])
        rel = eq / init - 1
        k = int(np.argmin(rel))
        # 最长水下期：净值低于历史前高的最长连续天数
        peak = np.maximum.accumulate(eq)
        under = eq < peak
        run = best = 0
        for u in under:
            run = run + 1 if u else 0
            best = max(best, run)
        payload["strategies"].append({
            "key": col, "name": NAMES.get(col, col),
            "max_dd": eps[0]["dd"] if eps else 0,
            "episodes": eps,
            "init": round(init, 2),
            "init_dd": round(float(rel[k]) * 100, 2),
            "init_dd_date": dates[k],
            "init_low": round(float(eq[k]), 2),
            "underwater_days": int(best),
        })
        for e in eps:
            rows.append({"策略": NAMES.get(col, col), **e})
    pd.DataFrame(rows).to_csv(os.path.join(d.output, "回撤明细.csv"),
                              index=False, encoding="utf-8-sig")

    out = os.path.join(d.base, "dashboard", "data", "drawdown.js")
    with io.open(out, "w", encoding="utf-8") as f:
        f.write("window.__DRAWDOWN=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"-> {out}  ({os.path.getsize(out)/1024:.0f} KB)")
    for s in payload["strategies"]:
        e = s["episodes"][0]
        print(f"  {s['name']}: 最大回撤 {e['dd']:.1f}%  {e['peak']} → {e['trough']}")


if __name__ == "__main__":
    main()
