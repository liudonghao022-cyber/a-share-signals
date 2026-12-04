# -*- coding: utf-8 -*-
"""市场状态（MA200 过滤）：等权全市场指数 > 其 200 日均线 时才允许开新仓。

指数构造：用 benchmark_forward.csv 的日度等权收益复利（同池同期，无外部数据依赖）。
输出：output/市场状态.csv（date, index, ma200, ok）
"""
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

FILE = "市场状态.csv"


def _last_bar_date(d):
    """取一只长历史股票的最后一根 K 线日期（用于把指数补到最新交易日）。"""
    import gzip
    p = os.path.join(d.bars, "600519.SS.csv.gz")
    if not os.path.exists(p):
        return None
    try:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            lines = f.readlines()
        return lines[-1].split(",")[0].strip() if len(lines) > 1 else None
    except Exception:  # noqa: BLE001
        return None


def build(d, ma=200, src="ew"):
    if src == "spy":
        from lib import engine
        b = engine.load_bars(d.bars, "SPY")
        s2 = b.set_index(b["date"].astype(str))["adjclose"].astype(float).rename("index")
        idx = s2
    else:
        b = pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"), dtype={"date": str})
        b = b[b["horizon"] == 1].sort_values("date")
        # benchmark_forward 的 mean 是「t → t+1」的前向收益；指数要用「t-1 → t」的当日收益，
        # 否则①最新交易日没有值 ②用到了未来一天的信息（前视）。
        fwd = b.set_index("date")["mean"].astype(float) / 100.0
        ret = fwd.shift(1).fillna(0.0)
        # benchmark 的最后一根前向收益（t→t+1）正好等于 t+1 的当日收益，
        # 用它把指数补到「K 线最新一天」，否则最新交易日永远缺 MA200 判定。
        last_bar = _last_bar_date(d)
        if last_bar and last_bar > ret.index[-1]:
            ret.loc[last_bar] = float(fwd.iloc[-1])
        idx = (100000 * (1 + ret).cumprod()).rename("index")
    ma_s = idx.rolling(ma).mean().rename("ma200")
    out = pd.concat([idx, ma_s], axis=1).reset_index().rename(columns={"date": "date"})
    out = out.rename(columns={"index": "index_raw"})
    out["ok"] = (out["index_raw"] > out["ma200"]).fillna(True)
    out = out.rename(columns={"index_raw": "index"})
    fname = "市场状态.csv" if src == "ew" else f"市场状态_{src}.csv"
    path = os.path.join(d.output, fname)
    out.round(2).to_csv(path, index=False, encoding="utf-8-sig")
    return out


def load_ok(d):
    """返回 {date: True/False}；文件不存在则全部放行。"""
    path = os.path.join(d.output, FILE)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, dtype={"date": str})
    return dict(zip(df["date"], df["ok"].astype(bool)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ew", choices=["ew", "spy"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = mdirs("A股", create=True)
    out = build(d, src=a.src)
    if a.out:
        out.round(2).to_csv(os.path.join(d.output, a.out), index=False, encoding="utf-8-sig")
        print("->", a.out)
    ok = out["ok"].mean() * 100
    print(f"市场状态：{len(out)} 个交易日，处于 MA200 之上的比例 {ok:.1f}%")
    last = out.iloc[-1]
    print(f"最新 {last['date']}：指数 {last['index']:,.0f}  MA200 {last['ma200']:,.0f}  "
          f"{'✅ 可开仓' if last['ok'] else '⛔ 停止开仓'}")


if __name__ == "__main__":
    main()
