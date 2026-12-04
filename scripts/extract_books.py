# -*- coding: utf-8 -*-
"""把有正文的 4~6 本书抽成纯文本语料，便于检索规则。"""
import io
import json
import os
import re

SRC = r"E:\THS OPC\日常对话\每日技术指标看板"
OUT = r"E:\THS OPC\日常对话\运营功能之收费选股指标\A股\output\教程索引"
os.makedirs(OUT, exist_ok=True)

books = ["新生300天图解教程", "跟庄从入门到精通", "选股从入门到精通",
         "经典K线组合图解", "KDJ从入门到精通", "成交量从入门到精通",
         "分时图从入门到精通", "K线从入门到精通", "MACD从入门到精通", "均线从入门到精通"]

out = io.open(os.path.join(OUT, "正文.txt"), "w", encoding="utf-8")
n_chars = 0
for book in books:
    sp = os.path.join(SRC, book, "source-pages")
    if not os.path.isdir(sp):
        continue
    out.write(f"\n\n{'='*20} {book} {'='*20}\n")
    for f in sorted(os.listdir(sp)):
        if not f.endswith(".json"):
            continue
        try:
            d = json.load(io.open(os.path.join(sp, f), encoding="utf-8"))
        except Exception:
            continue
        for url, pg in (d.get("pages") or {}).items():
            t = (pg.get("bodyText") or "").strip()
            if not t:
                continue
            t = re.sub(r"\s+", " ", t)
            out.write(f"\n[{pg.get('title') or ''}] {t}\n")
            n_chars += len(t)
out.close()
print("chars", n_chars)
