# -*- coding: utf-8 -*-
"""生成 V3 精选信号看板：表格数据 + 每只股票一段 K 线（覆盖该股全部信号）+ 前端页面。

每只股票一个 K 线文件：从「最早信号 -120 根」到「最新信号 +120 根」，
这样拖动/缩放能在这只股票的整个信号区间里移动，不会因为窗口太小看不到别的信号。

用法: python scripts/build_dashboard.py
输出: dashboard/data/signals.js、dashboard/data/bars/<代码>.js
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
from lib import engine  # noqa: E402
from lib.paths import mdirs  # noqa: E402

PAD = 120         # 最早/最晚信号前后各留多少根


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



def _write_gz_js(path):
    """给大 js 再写一份 .gz，供 serve.py 直接返回 gzip。"""
    import gzip
    try:
        with open(path, "rb") as f:
            raw = f.read()
        with gzip.open(path + ".gz", "wb", compresslevel=6) as g:
            g.write(raw)
    except Exception:  # noqa: BLE001
        pass


def _dump_js(path, var, payload):
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(f"window.{var}=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    _write_gz_js(path)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recent-days", type=int, default=0,
                    help=">0 时只重刷「最近 N 天内有信号」的股票 K 线（日常增量更新用）")
    args = ap.parse_args()

    d = mdirs("A股", create=True)
    dash = os.path.join(d.base, "dashboard")
    dd = os.path.join(dash, "data")
    dbars = os.path.join(dd, "bars")
    if args.recent_days <= 0 and os.path.isdir(dbars):
        shutil.rmtree(dbars)
    os.makedirs(dbars, exist_ok=True)

    sig = pd.read_csv(os.path.join(d.output, "signals_v3.csv"),
                      dtype={"code": str, "symbol": str})
    sig["date"] = sig["date"].astype(str)
    sig["entry_date"] = sig["entry_date"].astype(str)
    for c in ["close", "entry", "r1", "r5", "r15", "r30", "r_now", "hold_days", "score", "pct",
              "vr", "atr20", "adv20", "dist_ma60", "gain60", "max30", "min30"]:
        sig[c] = pd.to_numeric(sig[c], errors="coerce")
    sig = sig.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)

    # 合并 -15% 止损的退出结果
    ef = os.path.join(d.output, "信号退出明细.csv")
    if os.path.exists(ef):
        ex = pd.read_csv(ef, dtype={"code": str})
        ex["date"] = ex["date"].astype(str)
        ex = ex[["code", "date", "exit_ret", "exit_day", "exit_way"]]
        sig = sig.merge(ex, on=["code", "date"], how="left")
        print(f"已合并退出明细 {sig['exit_ret'].notna().sum()} 条")

    rows = []
    for r in sig.itertuples():
        rows.append({
            "c": r.code, "n": r.name, "b": r.board, "d": r.date, "e": r.entry_date,
            "cl": None if pd.isna(r.close) else round(float(r.close), 2),
            "en": None if pd.isna(r.entry) else round(float(r.entry), 3),
            "r0": None if pd.isna(getattr(r, "r0", None)) else round(float(r.r0), 2),
            "r1": None if pd.isna(r.r1) else round(float(r.r1), 2),
            "r5": None if pd.isna(r.r5) else round(float(r.r5), 2),
            "r15": None if pd.isna(r.r15) else round(float(r.r15), 2),
            "r30": None if pd.isna(r.r30) else round(float(r.r30), 2),
            "rn": None if pd.isna(r.r_now) else round(float(r.r_now), 2),
            "hd": None if pd.isna(r.hold_days) else int(r.hold_days),
            "ex": None if pd.isna(getattr(r, "exit_ret", None)) else round(float(r.exit_ret), 2),
            "exd": None if pd.isna(getattr(r, "exit_day", None)) else int(r.exit_day),
            "exw": "待开盘" if int(getattr(r, "pending", 0) or 0) else
                   (None if pd.isna(getattr(r, "exit_way", None)) else str(r.exit_way)),
            "pd": int(getattr(r, "pending", 0) or 0),
            "s": int(r.score), "p": r.pattern, "pa": r.pattern_all,
            "pc": round(float(r.pct), 2), "vr": round(float(r.vr), 2),
            "at": round(float(r.atr20), 2), "ad": int(r.adv20),
            "dm": round(float(r.dist_ma60), 2), "g6": round(float(r.gain60), 2),
        })
    with open(os.path.join(dd, "signals.js"), "w", encoding="utf-8") as f:
        f.write("window.__SIGNALS=")
        json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print(f"信号 {len(rows)} 条 -> data/signals.js")

    # ---------------- 第二条策略：早晨之星（独立数据文件） ----------------
    k6_path = os.path.join(d.output, "早晨之星", "signals_k6.csv")
    k6_rows = []
    if os.path.exists(k6_path):
        k6 = pd.read_csv(k6_path, dtype={"code": str})
        k6["date"] = k6["date"].astype(str)
        k6["entry_date"] = k6["entry_date"].astype(str)
        for r in k6.itertuples():
            k6_rows.append({
                "c": r.code, "n": r.name, "b": "", "d": r.date,
                "e": ("" if (pd.isna(getattr(r, "entry_date", None)) or str(r.entry_date) in ("nan", "NaT")) else str(r.entry_date)),
                "cl": None if pd.isna(r.close) else round(float(r.close), 2),
                "en": None if pd.isna(r.entry) else round(float(r.entry), 3),
                "r0": None if pd.isna(getattr(r, "r0", None)) else round(float(r.r0), 2),
            "r1": None if pd.isna(r.r1) else round(float(r.r1), 2),
                "r5": None if pd.isna(r.r5) else round(float(r.r5), 2),
                "r15": None if pd.isna(r.r15) else round(float(r.r15), 2),
                "r30": None if pd.isna(r.r30) else round(float(r.r30), 2),
                "rn": None, "hd": None,
                "ex": None if pd.isna(r.exit_ret) else round(float(r.exit_ret), 2),
                "exd": None if pd.isna(r.exit_day) else int(r.exit_day),
                "exw": str(r.exit_way),
                "s": None, "p": "早晨之星", "pa": "早晨之星",
                "pc": round(float(r.pct), 2), "vr": round(float(r.vr), 2),
                "at": round(float(r.atr20), 2), "ad": 0,
                "dm": round(float(r.dist_ma60), 2), "g6": round(float(r.gain60), 2),
            })
        with open(os.path.join(dd, "signals_k6.js"), "w", encoding="utf-8") as f:
            f.write("window.__SIGNALS_K6=")
            json.dump(k6_rows, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        print(f"早晨之星 {len(k6_rows)} 条 -> data/signals_k6.js")

    # ---------------- 第四条策略：D1（MA60 突破回踩） ----------------
    d1_rows = []
    d1_path = os.path.join(d.output, "MA60策略", "signals_d1.csv")
    if os.path.exists(d1_path):
        d1 = pd.read_csv(d1_path, dtype={"code": str})
        d1["date"] = d1["date"].astype(str)
        d1["entry_date"] = d1["entry_date"].astype(str)
        for c in ["close", "entry", "r1", "r5", "r15", "r30", "exit_ret", "exit_day",
                  "score", "pct", "vr", "atr20", "dist_ma60", "gain60"]:
            d1[c] = pd.to_numeric(d1[c], errors="coerce")
        for r in d1.itertuples():
            d1_rows.append({
                "c": r.code, "n": r.name, "b": "", "d": r.date,
                "e": ("" if (pd.isna(getattr(r, "entry_date", None)) or str(r.entry_date) in ("nan", "NaT")) else str(r.entry_date)),
                "cl": None if pd.isna(r.close) else round(float(r.close), 2),
                "en": None if pd.isna(r.entry) else round(float(r.entry), 3),
                "r0": None if pd.isna(getattr(r, "r0", None)) else round(float(r.r0), 2),
            "r1": None if pd.isna(r.r1) else round(float(r.r1), 2),
                "r5": None if pd.isna(r.r5) else round(float(r.r5), 2),
                "r15": None if pd.isna(r.r15) else round(float(r.r15), 2),
                "r30": None if pd.isna(r.r30) else round(float(r.r30), 2),
                "rn": (None if pd.isna(getattr(r, "r_now", np.nan)) else round(float(r.r_now), 2)),
                "hd": (int(getattr(r, "hold_days", 0) or 0) if not pd.isna(getattr(r, "hold_days", np.nan))
                       else (None if pd.isna(r.exit_day) else int(r.exit_day))),
                "ex": None if pd.isna(r.exit_ret) else round(float(r.exit_ret), 2),
                "exd": None if pd.isna(r.exit_day) else int(r.exit_day),
                "exw": str(r.exit_way),
                "s": int(r.score) if not pd.isna(r.score) else None,
                "p": "MA60回踩", "pa": "MA60回踩",
                "pc": round(float(r.pct), 2), "vr": round(float(r.vr), 2),
                "at": round(float(r.atr20), 2), "ad": 0,
                "dm": round(float(r.dist_ma60), 2), "g6": round(float(r.gain60), 2),
            })
        with open(os.path.join(dd, "signals_d1.js"), "w", encoding="utf-8") as f:
            f.write("window.__SIGNALS_D1=")
            json.dump(d1_rows, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        top = d1[d1["score"] >= 60].sort_values(["date", "score"], ascending=[True, False])
        top["rk"] = top.groupby("date").cumcount() + 1
        top[top["rk"] <= 5].drop(columns="rk").to_csv(
            os.path.join(d.output, "MA60策略", "每日股单_D1.csv"), index=False, encoding="utf-8-sig")
        print(f"D1 {len(d1_rows):,} 条 -> data/signals_d1.js（股单 {len(top[top['rk'] <= 5]):,}）")

    # ---------------- 第五条策略：D2（MA60 缠绕突破） ----------------
    d2_rows = []
    d2_path = os.path.join(d.output, "MA60缠绕", "signals_d2.csv")
    if os.path.exists(d2_path):
        d2 = pd.read_csv(d2_path, dtype={"code": str})
        d2["date"] = d2["date"].astype(str)
        d2["entry_date"] = d2["entry_date"].astype(str)
        for c in ["close", "entry", "r0", "r1", "r5", "r15", "r30", "exit_ret", "exit_day",
                  "score", "pct", "vr", "atr20", "dist_ma60", "gain60"]:
            if c in d2.columns:
                d2[c] = pd.to_numeric(d2[c], errors="coerce")
        for r in d2.itertuples():
            d2_rows.append({
                "c": r.code, "n": r.name, "b": "", "d": r.date,
                "e": ("" if (pd.isna(getattr(r, "entry_date", None)) or str(r.entry_date) in ("nan", "NaT")) else str(r.entry_date)),
                "cl": None if pd.isna(r.close) else round(float(r.close), 2),
                "en": None if pd.isna(r.entry) else round(float(r.entry), 3),
                "r0": None if pd.isna(getattr(r, "r0", np.nan)) else round(float(r.r0), 2),
                "r1": None if pd.isna(r.r1) else round(float(r.r1), 2),
                "r5": None if pd.isna(r.r5) else round(float(r.r5), 2),
                "r15": None if pd.isna(r.r15) else round(float(r.r15), 2),
                "r30": None if pd.isna(r.r30) else round(float(r.r30), 2),
                "rn": (None if pd.isna(getattr(r, "r_now", np.nan)) else round(float(r.r_now), 2)),
                "hd": int(getattr(r, "hold_days", 0) or 0),
                "ex": None if pd.isna(r.exit_ret) else round(float(r.exit_ret), 2),
                "exd": None if pd.isna(r.exit_day) else int(r.exit_day),
                "exw": str(r.exit_way),
                "s": int(r.score) if not pd.isna(r.score) else None,
                "p": "MA60缠绕", "pa": "MA60缠绕",
                "pc": round(float(r.pct), 2), "vr": round(float(r.vr), 2),
                "at": round(float(r.atr20), 2), "ad": 0,
                "dm": round(float(r.dist_ma60), 2), "g6": round(float(r.gain60), 2),
            })
        with open(os.path.join(dd, "signals_d2.js"), "w", encoding="utf-8") as f:
            f.write("window.__SIGNALS_D2=")
            json.dump(d2_rows, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        print(f"D2 {len(d2_rows):,} 条 -> data/signals_d2.js")

    # ---------------- 各策略最新信号日 / 今日新增（给顶部小面板） ----------------
    try:
        _v3 = sig.copy()
        _v3["date"] = _v3["date"].astype(str)
        _k7mask = _v3["pattern"].fillna("").str.contains("突破回踩")
        _sets = [("A", "A 多头突破", _v3[~_k7mask]["date"]), ("K7", "K7 箱体回踩", _v3[_k7mask]["date"])]
        if "k6_rows" in dir() and k6_rows:
            _sets.append(("K6", "K6 早晨之星", pd.Series([r["d"] for r in k6_rows])))
        if "d1_rows" in dir() and d1_rows:
            _sets.append(("D1", "D1 MA60 回踩", pd.Series([r["d"] for r in d1_rows])))
        if "d2_rows" in dir() and d2_rows:
            _sets.append(("D2", "D2 MA60 缠绕", pd.Series([r["d"] for r in d2_rows])))
        _alldates = [d for _, _, s_ in _sets for d in s_.tolist()]
        _today = max(_alldates) if _alldates else ""
        _rows = []
        for k, name, ser in _sets:
            if len(ser) == 0:
                continue
            _latest = ser.max()
            _rows.append({"k": k, "name": name,
                          "latest": _latest,
                          "latest_n": int((ser == _latest).sum()),
                          "today": int((ser == _today).sum()),
                          "total": int(len(ser))})
        with open(os.path.join(dd, "summary.js"), "w", encoding="utf-8") as f:
            f.write("window.__STRATSUM=")
            json.dump({"date": _today, "rows": _rows}, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        print("策略摘要 -> data/summary.js", "今日", _today)
    except Exception as _e:
        print("策略摘要跳过：", _e)

    # ---------------- 每只股票一段 K 线（V3 + 早晨之星 取并集） ----------------
    frames = [sig[["code", "date", "entry_date", "pattern", "pct", "vr", "score", "name"]]]
    if "d1_rows" in dir() and d1_rows:
        d1f = pd.DataFrame(d1_rows)
        d1f = d1f.assign(entry_date=d1f["e"], pattern="MA60回踩", pct=d1f["pc"], vr=d1f["vr"],
                         score=d1f["s"], name=d1f["n"], code=d1f["c"], date=d1f["d"])
        frames.append(d1f[["code", "date", "entry_date", "pattern", "pct", "vr", "score", "name"]])
    if "d2_rows" in dir() and d2_rows:
        d2f = pd.DataFrame(d2_rows)
        d2f = d2f.assign(entry_date=d2f["e"], pattern="MA60缠绕", pct=d2f["pc"], vr=d2f["vr"],
                         score=d2f["s"], name=d2f["n"], code=d2f["c"], date=d2f["d"])
        frames.append(d2f[["code", "date", "entry_date", "pattern", "pct", "vr", "score", "name"]])
    if k6_rows:
        k6f = pd.DataFrame(k6_rows)
        k6f = k6f.assign(entry_date=k6f["e"], pattern="早晨之星", pct=0.0, vr=0.0,
                         score=0, name=k6f["n"], code=k6f["c"], date=k6f["d"])
        frames.append(k6f[["code", "date", "entry_date", "pattern", "pct", "vr", "score", "name"]])
    allsig = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])

    if args.recent_days > 0:
        import datetime as _dt
        last_date = max(pd.to_datetime(sig["date"]).max(), pd.to_datetime(
            pd.Series(list(allsig["date"]))).max())
        cutoff = (last_date - _dt.timedelta(days=args.recent_days)).strftime("%Y-%m-%d")
        recent_codes = set(allsig.loc[allsig["date"] >= cutoff, "code"])
        have = {f[:-3] for f in os.listdir(dbars)}
        need = recent_codes | {c for c in allsig["code"].unique() if c not in have}
        allsig = allsig[allsig["code"].isin(need)]
        print(f"[增量] 只刷 {len(need)} 只（最近 {args.recent_days} 天有信号 {len(recent_codes)} 只）")

    done, missing, total_bars = 0, 0, 0
    for code, g in allsig.groupby("code"):
        fp = engine.resolve_bar_file(d.bars, code)
        if fp is None:
            missing += 1
            continue
        try:
            bars = load_bars(fp)
        except Exception:  # noqa: BLE001
            missing += 1
            continue
        pos = {x: i for i, x in enumerate(bars["date"].tolist())}
        gmap = g.drop_duplicates("date").set_index("date")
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
        for s, rr in gmap.iterrows():
            if s in keep:
                marks.append({
                    "t": s,
                    "x": f"{rr['pattern']} · {rr['pct']:+.1f}% · 量比{rr['vr']:.1f}",
                    "s": int(rr["score"]), "en": rr["entry_date"],
                })
        payload = {"k": code, "n": str(g["name"].iloc[0]), "bars": bl, "m": marks}
        with open(os.path.join(dbars, code.replace("/", "_") + ".js"), "w", encoding="utf-8") as f:
            f.write("window.__BARPAYLOAD=")
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        done += 1
        total_bars += len(bl)

    files = os.listdir(dbars)
    size = sum(os.path.getsize(os.path.join(dbars, x)) for x in files)
    print(f"K 线文件 {len(files)} 个（股票 {done}，缺失 {missing}），"
          f"共 {total_bars:,} 根，{size/1e6:.1f} MB")

    # ---------------- 市场状态（MA200 闸门） ----------------
    ms = os.path.join(d.output, "市场状态.csv")
    if os.path.exists(ms):
        m = pd.read_csv(ms, dtype={"date": str}).tail(1)
        if len(m):
            r = m.iloc[0]
            from lib import profiles as _pf
            _p = _pf.get("A股-V3")
            payload = {"date": str(r["date"]),
                       "index": None if pd.isna(r["index"]) else round(float(r["index"]), 0),
                       "ma200": None if pd.isna(r["ma200"]) else round(float(r["ma200"]), 0),
                       "ok": bool(r["ok"]),
                       "filter": bool(getattr(_p, "use_market_ma", False))}
            with open(os.path.join(dd, "market.js"), "w", encoding="utf-8") as f:
                f.write("window.__MARKET=")
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
                f.write(";")
            print(f"市场状态 -> data/market.js（{payload['date']} {'可开仓' if payload['ok'] else '停止开仓'}）")

    # ---------------- 路径分位数 + 止盈止损回测面板 ----------------
    qf = os.path.join(d.output, "路径分位数.csv")
    rf = os.path.join(d.output, "止盈止损回测.csv")
    payload = {}
    if os.path.exists(qf):
        q = pd.read_csv(qf)
        payload["q"] = q.to_dict(orient="records")
    if os.path.exists(rf):
        r = pd.read_csv(rf)
        payload["rules"] = r.to_dict(orient="records")
    if payload:
        with open(os.path.join(dd, "pathstats.js"), "w", encoding="utf-8") as f:
            f.write("window.__PATHSTATS=")
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            f.write(";")
        print("路径面板 -> data/pathstats.js")

    print(f"看板目录: {dash}")


if __name__ == "__main__":
    main()
