# -*- coding: utf-8 -*-
"""扫描「每日技术指标看板」下的 10 套教程：统计正文文本量、章节标题，生成知识地图。

只读源目录，输出写到本项目 A股/output/教程索引/。
"""
import json
import io
import os
import re

SRC = r"E:\THS OPC\日常对话\每日技术指标看板"
OUT = r"E:\THS OPC\日常对话\运营功能之收费选股指标\A股\output\教程索引"

rows = []
titles_all = {}
for book in sorted(os.listdir(SRC)):
    bp = os.path.join(SRC, book)
    if not os.path.isdir(bp):
        continue
    cat = os.path.join(bp, "kline-catalog.json")
    sp = os.path.join(bp, "source-pages")
    n_pages = n_text = 0
    text_len = 0
    if os.path.isdir(sp):
        for f in os.listdir(sp):
            if not f.endswith(".json"):
                continue
            try:
                d = json.load(io.open(os.path.join(sp, f), encoding="utf-8"))
            except Exception:
                continue
            for url, pg in (d.get("pages") or {}).items():
                n_pages += 1
                t = (pg.get("bodyText") or "").strip()
                if t:
                    n_text += 1
                    text_len += len(t)
                titles_all.setdefault(book, []).append(pg.get("title") or d.get("name") or "")
    rows.append({"书": book, "章": len(os.listdir(sp)) if os.path.isdir(sp) else 0,
                 "页": n_pages, "有正文页": n_text, "正文总字数": text_len,
                 "有目录": os.path.exists(cat)})

os.makedirs(OUT, exist_ok=True)
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "书目录_统计.csv"), index=False, encoding="utf-8-sig")
print(df.to_string(index=False))

# 章节标题清单（去重、按书）
lines = ["# 10 套教程章节标题索引\n"]
for book, ts in titles_all.items():
    uniq = []
    seen = set()
    for t in ts:
        t = re.sub(r"\s+", " ", (t or "").strip())
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    lines.append(f"\n## {book}（{len(uniq)} 个标题）\n")
    lines += [f"- {t}" for t in uniq]
io.open(os.path.join(OUT, "章节标题.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n->", OUT)
