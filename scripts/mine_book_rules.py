# -*- coding: utf-8 -*-
"""从语料里挖「带数字的可执行规则」：关键词 + 百分比/倍数/天数，输出摘要。"""
import io
import os
import re
from collections import Counter

OUT = r"E:\THS OPC\日常对话\运营功能之收费选股指标\A股\output\教程索引"
text = io.open(os.path.join(OUT, "正文.txt"), encoding="utf-8").read()

TERMS = ["均线", "MA60", "60日均线", "回踩", "放量", "缩量", "量比", "换手率",
         "止损", "止盈", "仓位", "背离", "金叉", "死叉", "洗盘", "出货",
         "涨停", "平台", "突破", "箱体", "筹码", "主力", "资金", "跳空",
         "上影线", "下影线", "十字星", "三连阳", "缺口", "颈线"]
cnt = Counter({t: text.count(t) for t in TERMS})
print("关键词频次：")
for t, c in cnt.most_common():
    print(f"  {t:6} {c}")

# 规则句：含数字 + 关键词，长度 30~120
sents = re.split(r"(?<=[。！？；])", text)
pat_num = re.compile(r"(\d+(\.\d+)?\s*(%|倍|天|日|个交易日|成|万|亿))")
hits = []
for s in sents:
    s = s.strip()
    if not (30 <= len(s) <= 140):
        continue
    if not pat_num.search(s):
        continue
    kws = [t for t in TERMS if t in s]
    if not kws:
        continue
    hits.append((len(kws), kws, s))

hits.sort(key=lambda x: (-x[0], -len(x[2])))
seen = set()
lines = ["# 语料里的「带数字规则」摘录", ""]
for n, kws, s in hits:
    key = s[:20]
    if key in seen:
        continue
    seen.add(key)
    lines.append(f"- 【{'/'.join(kws[:3])}】{s}")
    if len(lines) > 160:
        break
io.open(os.path.join(OUT, "规则句摘录.md"), "w", encoding="utf-8").write("\n".join(lines))
print(f"\n候选规则句 {len(hits)} 条，摘录 {len(lines)-2} 条 -> 规则句摘录.md")
