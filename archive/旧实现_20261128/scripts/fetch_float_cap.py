# -*- coding: utf-8 -*-
"""抓取 A 股流通市值快照（新浪行情中心 nmc 字段，单位万元）。

输出 data/float_cap.csv: ticker,nmc_wan,mktcap_wan
"""
import json
import os
import re
import time
import urllib.request
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.paths import mdirs  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn",
}


def http_get(url, timeout=30, retry=3):
    last = None
    for i in range(retry):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.0 * (i + 1))
    raise last


def main():
    rows, page = [], 1
    while True:
        url = (
            "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=hs_a"
        )
        try:
            raw = http_get(url)
        except Exception as e:  # noqa: BLE001
            print("stop at page", page, e)
            break
        if not raw.strip() or raw.strip() in (b"null", b"[]"):
            break
        try:
            items = json.loads(raw.decode("utf-8", "ignore"))
        except Exception:  # noqa: BLE001
            items = json.loads(re.sub(r"([{,])(\w+):", r'\1"\2":', raw.decode("utf-8", "ignore")))
        if not items:
            break
        rows.extend(items)
        page += 1
        if page > 80:
            break
        time.sleep(0.12)
    path = mdirs("A股", create=True).float_cap
    n = 0
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("ticker,nmc_wan,mktcap_wan\n")
        for it in rows:
            code = str(it.get("code", "")).strip()
            if not code:
                continue
            nmc = it.get("nmc") or 0
            mktcap = it.get("mktcap") or 0
            try:
                nmc = float(nmc)
                mktcap = float(mktcap)
            except Exception:  # noqa: BLE001
                nmc = mktcap = 0.0
            f.write(f"{code},{nmc:.0f},{mktcap:.0f}\n")
            n += 1
    print(f"写入 {path} 共 {n} 行")


if __name__ == "__main__":
    main()
