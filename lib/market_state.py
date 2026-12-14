# -*- coding: utf-8 -*-
"""市场状态（MA200 过滤）：两套口径

1) 等权全市场指数（`ew`，默认）：用 benchmark_forward.csv 的日度等权收益复利，
   代表「全市场平均个股」——回答「大多数股票在不在生命线上」。
2) 上证指数（`idx`）：data/index/000001.SS.csv.gz 的收盘价，代表「大盘」——
   美股体系里 SPY 的角色由它顶替（2026-12-14 用户指定）。

输出：output/市场状态.csv（等权）、output/市场状态_上证.csv（上证）

口径说明：两者不冲突，组合的强/弱市路由用**上证**（对应美股用 SPY），
弱市反弹的市场层用「等权 或 上证 任一跌破」（对应美股的 ew or SPY）。
"""
import gzip
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

FILE = "市场状态.csv"
FILE_IDX = "市场状态_上证.csv"
INDEX_FILE = "000001.SS.csv.gz"      # data/index/ 下的上证指数日线


def index_path(d):
    return os.path.join(os.path.dirname(d.bars), "index", INDEX_FILE)


def load_index_bars(d):
    """读上证指数日线；无数据返回 None。"""
    p = index_path(d)
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    if df.empty or "close" not in df:
        return None
    df["date"] = df["date"].astype(str)
    if "adjclose" not in df:
        df["adjclose"] = df["close"]
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _last_bar_date(d):
    """取一只长历史股票的最后一根 K 线日期（用于把等权指数补到最新交易日）。"""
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
    if src == "idx":
        b = load_index_bars(d)
        if b is None:
            raise SystemExit("缺少上证指数日线：先跑 python scripts/fetch_index_bars.py")
        idx = b.set_index(b["date"])["adjclose"].astype(float).rename("index")
    elif src == "ew":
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
    else:
        raise SystemExit(f"未知 src={src}（ew|idx）")

    ma_s = idx.rolling(ma).mean().rename("ma200")
    out = pd.concat([idx, ma_s], axis=1).reset_index()
    out = out.rename(columns={out.columns[0]: "date", "index": "index_raw"})
    out["ok"] = (out["index_raw"] > out["ma200"]).fillna(True)
    out = out.rename(columns={"index_raw": "index"})
    fname = FILE if src == "ew" else FILE_IDX
    out.round(2).to_csv(os.path.join(d.output, fname), index=False, encoding="utf-8-sig")
    return out


def load_ok(d, src="ew"):
    """返回 {date: True/False}；文件不存在则返回 None（调用方按全放行处理）。"""
    path = os.path.join(d.output, FILE if src == "ew" else FILE_IDX)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, dtype={"date": str})
    return dict(zip(df["date"], df["ok"].astype(bool)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ew", choices=["ew", "idx"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = mdirs("A股", create=True)
    out = build(d, src=a.src)
    if a.out:
        out.round(2).to_csv(os.path.join(d.output, a.out), index=False, encoding="utf-8-sig")
        print("->", a.out)
    ok = out["ok"].mean() * 100
    name = "上证指数" if a.src == "idx" else "等权全市场指数"
    print(f"{name}：{len(out)} 个交易日，处于 MA200 之上的比例 {ok:.1f}%")
    last = out.iloc[-1]
    print(f"最新 {last['date']}：指数 {last['index']:,.0f}  MA200 {last['ma200']:,.0f}  "
          f"{'✅ 强市' if last['ok'] else '⛔ 弱市'}")


if __name__ == "__main__":
    main()
