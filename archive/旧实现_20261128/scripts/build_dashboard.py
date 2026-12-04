# -*- coding: utf-8 -*-
"""生成 A股 V3 信号看板的数据：signals.js / bars/<代码>.js / pathstats.js / capital.js

用法: python scripts/build_dashboard.py
输入: output/v3/signals_v3.csv、路径分位数.csv、止盈止损回测.csv、资金占用_汇总.json
输出: dashboard/data/ 下 4 类文件（index.html 直接双击即可打开）
"""
import gzip
import io
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

PAD = 120                                   # 最早/最晚信号前后各留多少根
TRIGGER = ["大阳线", "看涨吞没", "红三兵", "一阳穿多线", "突破回踩"]


def load_bars(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        df = pd.read_csv(io.StringIO(f.read()))
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date", keep="last")
    if "adjclose" not in df or df["adjclose"].isna().all():
        df["adjclose"] = df["close"]
    df["adjclose"] = df["adjclose"].fillna(df["close"])
    f = (df["adjclose"] / df["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return pd.DataFrame({
        "date": df["date"].astype(str).values,
        "o": (df["open"].astype(float) * f).values,
        "h": (df["high"].astype(float) * f).values,
        "l": (df["low"].astype(float) * f).values,
        "c": df["adjclose"].astype(float).values,
        "v": df["volume"].fillna(0).astype(float).values,
    })


def trig_only(p):
    arr = [x for x in str(p or "").split("/") if x in TRIGGER]
    return "/".join(arr) if arr else "—"


def num(v, n=2):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), n)


def main():
    d = mdirs("A股", create=True)
    out = os.path.join(d.output, "v3")
    dash = os.path.join(d.base, "dashboard")
    dd = os.path.join(dash, "data")
    dbars = os.path.join(dd, "bars")
    if os.path.isdir(dbars):
        shutil.rmtree(dbars)
    os.makedirs(dbars, exist_ok=True)

    sig = pd.read_csv(os.path.join(out, "signals_v3.csv"), dtype={"code": str, "symbol": str})
    for c in ("date", "entry_date", "exit_date"):
        sig[c] = sig[c].astype(str)
    for c in ["close", "entry", "r1", "r5", "r15", "r30", "r_now", "hold_days", "score", "pct",
              "vr", "atr20", "adv20", "dist_ma60", "gain60", "max30", "min30", "exit_ret"]:
        sig[c] = pd.to_numeric(sig[c], errors="coerce")
    sig = sig.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)

    rows = []
    for r in sig.itertuples():
        rows.append({
            "c": r.code, "n": r.name, "b": r.board, "d": r.date, "e": r.entry_date,
            "cl": num(r.close), "en": num(r.entry, 3),
            "r1": num(r.r1), "r5": num(r.r5), "r15": num(r.r15), "r30": num(r.r30),
            "rn": num(r.r_now), "hd": None if pd.isna(r.hold_days) else int(r.hold_days),
            "ex": num(r.exit_ret), "exd": None if pd.isna(r.hold_days) else int(r.hold_days),
            "exw": str(r.exit_type),
            "s": int(r.score), "p": trig_only(r.pattern), "pa": str(r.pattern),
            "pc": num(r.pct), "vr": num(r.vr), "at": num(r.atr20),
            "ad": None if pd.isna(r.adv20) else int(r.adv20),
            "dm": num(r.dist_ma60), "g6": num(r.gain60),
        })
    with open(os.path.join(dd, "signals.js"), "w", encoding="utf-8") as f:
        f.write("window.__SIGNALS=")
        json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"信号 {len(rows):,} 条 -> data/signals.js")

    # ---------------- 每只股票一段 K 线 ----------------
    # 代码列用 6 位 ticker（600519），K 线文件名也用 ticker；原始文件名是 symbol（600519.SS）
    sym_of = dict(zip(sig["code"], sig["symbol"]))
    done = missing = total_bars = 0
    for code, g in sig.groupby("code"):
        sym = sym_of.get(code, code)
        fp = os.path.join(d.bars, str(sym).replace("/", "_") + ".csv.gz")
        if not os.path.exists(fp):
            missing += 1
            continue
        try:
            bars = load_bars(fp)
        except Exception:  # noqa: BLE001
            missing += 1
            continue
        pos = {x: i for i, x in enumerate(bars["date"].tolist())}
        idxs = [pos[x] for x in g["date"] if x in pos]
        if not idxs:
            missing += 1
            continue
        lo = max(0, min(idxs) - PAD)
        hi = min(len(bars), max(idxs) + PAD + 1)
        sel = bars.iloc[lo:hi]
        bl = [[x.date, round(x.o, 2), round(x.h, 2), round(x.l, 2), round(x.c, 2), int(x.v)]
              for x in sel.itertuples()]
        keep = {b[0] for b in bl}
        marks = []
        for s, rr in g.drop_duplicates("date").set_index("date").iterrows():
            if s in keep:
                marks.append({"t": s, "s": int(rr["score"]), "en": rr["entry_date"],
                              "x": f"{trig_only(rr['pattern'])} · {rr['pct']:+.1f}% · 量比{rr['vr']:.1f}"})
        payload = {"k": code, "n": str(g["name"].iloc[0]), "bars": bl, "m": marks}
        with open(os.path.join(dbars, code.replace("/", "_") + ".js"), "w", encoding="utf-8") as f:
            f.write("window.__BARPAYLOAD=")
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        done += 1
        total_bars += len(bl)

    files = os.listdir(dbars)
    size = sum(os.path.getsize(os.path.join(dbars, x)) for x in files)
    print(f"K 线文件 {len(files):,} 个（股票 {done}，缺失 {missing}），"
          f"共 {total_bars:,} 根，{size/1e6:.1f} MB")

    # ---------------- 路径分位数 + 42 组止盈止损 ----------------
    payload = {}
    qf = os.path.join(out, "路径分位数.csv")
    if os.path.exists(qf):
        q = pd.read_csv(qf).rename(columns={"30日内最大涨幅%": "最大涨幅%",
                                            "30日内最大跌幅%": "最大跌幅%"})
        payload["q"] = q.to_dict(orient="records")
    rf = os.path.join(out, "止盈止损回测.csv")
    if os.path.exists(rf):
        gr = pd.read_csv(rf)
        r30 = pd.to_numeric(sig["r30"], errors="coerce")
        rules = [{"规则": "基线：持满 30 日（不设清仓）",
                  "平均收益%": round(float(r30.mean()), 2),
                  "中位%": round(float(r30.median()), 2),
                  "胜率%": round(float((r30 > 0).mean() * 100), 1),
                  "平均持有日": 30.0, "止盈占比%": 0.0, "止损占比%": 0.0}]
        for _, r in gr.iterrows():
            rules.append({
                "规则": f"止盈 {r['止盈%']:g}% / 止损 {abs(r['止损%']):g}%",
                "平均收益%": round(float(r["平均收益%"]), 2),
                "中位%": round(float(r["中位%"]), 2),
                "胜率%": round(float(r["胜率%"]), 1),
                "平均持有日": round(float(r["平均持有日"]), 1),
                "止盈占比%": round(float(r["止盈笔占比%"]), 1),
                "止损占比%": round(float(r["止损笔占比%"]), 1)})
        payload["rules"] = rules
    with open(os.path.join(dd, "pathstats.js"), "w", encoding="utf-8") as f:
        f.write("window.__PATHSTATS=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"路径面板 -> data/pathstats.js（{len(payload.get('q', []))} 分位 · "
          f"{len(payload.get('rules', []))} 组规则）")

    # ---------------- 资金占用 ----------------
    cf = os.path.join(out, "资金占用_汇总.json")
    if os.path.exists(cf):
        with open(cf, encoding="utf-8") as f:
            cap = json.load(f)
        with open(os.path.join(dd, "capital.js"), "w", encoding="utf-8") as f:
            f.write("window.__CAPITAL=")
            json.dump({"overall": {k: v for k, v in cap.items() if k != "months"},
                       "months": cap.get("months", [])},
                      f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        print(f"资金面板 -> data/capital.js（{len(cap.get('months', []))} 个月）")

    print(f"看板目录: {dash}")


if __name__ == "__main__":
    main()
