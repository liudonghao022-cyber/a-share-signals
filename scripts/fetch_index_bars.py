# -*- coding: utf-8 -*-
"""抓上证指数日线，落 data/index/000001.SS.csv.gz（替代美股体系里的 SPY）。

为什么单独放 data/index 而不是 data/bars：
- bars 是「可交易股票池」，指数不可交易，混进去会被口径检查误算
- 但字段格式与 bars 完全一致（date,open,high,low,close,volume,adjclose），
  engine.load_bars 能直接读，market_state / 组合路由拿到的结构不变

数据源：新浪财经 KLineData（symbol=sh000001，scale=240 日线）
  - 东财 push2his 会断连、Yahoo 000001.SS 只到 2026-11-25，新浪是最新且最稳的
  - 指数不复权，adjclose = close

用法：
  python scripts/fetch_index_bars.py            # 抓 sh000001
  python scripts/fetch_index_bars.py --symbol sz399001 --out 399001.SZ   # 深证成指（对照用）
输出：data/index/<out>.csv.gz + output/指数状态.json
"""
import argparse
import gzip
import io
import json
import os
import sys
import urllib.request

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Referer": "https://finance.sina.com.cn"}
KLINE = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
         "CN_MarketData.getKLineData?symbol={sym}&scale=240&ma=no&datalen={n}")

INDEX_NAME = {"sh000001": "上证指数", "sz399001": "深证成指", "sz399006": "创业板指",
              "sh000300": "沪深300", "sh000905": "中证500"}


def fetch(sym, n=8000):
    u = KLINE.format(sym=sym, n=n)
    req = urllib.request.Request(u, headers=UA)
    s = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "ignore")
    s = s.strip()
    if not s.startswith("["):
        raise RuntimeError(f"返回非 JSON：{s[:120]}")
    arr = json.loads(s)
    df = pd.DataFrame(arr)
    df = df.rename(columns={"day": "date"})
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    df["adjclose"] = df["close"]          # 指数不复权
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="sh000001")
    ap.add_argument("--out", default="000001.SS")
    a = ap.parse_args()

    d = mdirs("A股", create=True)
    idx_dir = os.path.join(os.path.dirname(d.bars), "index")
    os.makedirs(idx_dir, exist_ok=True)

    df = fetch(a.symbol)
    # 与个股同格式落盘（csv.gz，不带 BOM，engine 用 utf-8 读）
    buf = io.StringIO()
    df.round(6).to_csv(buf, index=False)
    path = os.path.join(idx_dir, a.out + ".csv.gz")
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())

    st = {"symbol": a.symbol, "name": INDEX_NAME.get(a.symbol, a.symbol),
          "rows": int(len(df)), "start": df["date"].iloc[0], "end": df["date"].iloc[-1],
          "last_close": float(df["close"].iloc[-1]), "path": path}
    with open(os.path.join(d.output, "指数状态.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    print(f"{st['name']} {st['rows']} 根：{st['start']} ~ {st['end']}  最新 {st['last_close']:.2f}")
    print("->", path)


if __name__ == "__main__":
    main()
