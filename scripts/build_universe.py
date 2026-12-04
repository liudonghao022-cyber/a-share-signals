# -*- coding: utf-8 -*-
"""A股 股票池抓取（本项目专用）-> ../data/universe.csv"""
import json
import os
import re
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}


def http_get(url, timeout=60, retry=3, referer=None):
    last = None
    for i in range(retry):
        try:
            h = dict(UA)
            if referer:
                h["Referer"] = referer
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.2 * (i + 1))
    raise last


def main():
    rows = []
    page = 1
    seen = set()
    while page <= 80:
        url = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
               f"Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1&node=hs_a")
        try:
            raw = http_get(url, referer="https://finance.sina.com.cn")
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
        for it in items:
            code = str(it.get("code", "")).strip()
            if not code or code in seen:
                continue
            seen.add(code)
            if not code.startswith(("600", "601", "603", "605", "000", "001", "002", "003",
                                    "300", "301", "688", "689")):
                continue
            board = ("科创板" if code.startswith(("688", "689")) else
                     "创业板" if code.startswith(("300", "301")) else
                     "沪主板" if code.startswith("6") else "深主板")
            rows.append({"symbol": code + (".SS" if code.startswith("6") else ".SZ"),
                         "ticker": code, "name": str(it.get("name", "")).strip(), "board": board})
        page += 1
        time.sleep(0.12)
    d = mdirs(create=True)
    with open(d.universe, "w", encoding="utf-8-sig", newline="") as f:
        f.write("symbol,ticker,name,market,board\n")
        for r in rows:
            nm = r["name"].replace(",", " ").replace('"', "")
            f.write(f'{r["symbol"]},{r["ticker"]},"{nm}",A股,{r["board"]}\n')
    print(f"写入 {d.universe} 共 {len(rows)} 行")
    from collections import Counter
    print(Counter(r["board"] for r in rows))


if __name__ == "__main__":
    main()
