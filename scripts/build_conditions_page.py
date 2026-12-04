# -*- coding: utf-8 -*-
"""生成「四策略 · 条件说明」页面：四个独立 Tab，每个策略自成一页。

数据部分（信号数/胜率/均值/出场）在生成时从 CSV 现算，避免文档里的数字过期。
输出: dashboard/条件说明.html
"""
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402


def pct(x):
    return "—" if pd.isna(x) else f"{x:.2f}%"


def load(d):
    v3 = pd.read_csv(os.path.join(d.output, "signals_v3.csv"), dtype={"code": str})
    ex = pd.read_csv(os.path.join(d.output, "信号退出明细.csv"), dtype={"code": str})
    v3["date"] = v3["date"].astype(str); ex["date"] = ex["date"].astype(str)
    v3 = v3.merge(ex[["code", "date", "exit_ret", "exit_day", "exit_way"]],
                  on=["code", "date"], how="left", suffixes=("", "_ex"))
    v3["k7"] = v3["pattern"].fillna("").str.contains("突破回踩")
    out = {"A": v3[~v3.k7].copy(), "K7": v3[v3.k7].copy()}
    for key, fp in (("K6", os.path.join(d.output, "早晨之星", "signals_k6.csv")),
                    ("D1", os.path.join(d.output, "MA60策略", "signals_d1.csv")),
                    ("D2", os.path.join(d.output, "MA60缠绕", "signals_d2.csv"))):
        if os.path.exists(fp):
            t = pd.read_csv(fp, dtype={"code": str})
            t["date"] = t["date"].astype(str)
            out[key] = t
    return out


def stats(df):
    r = pd.to_numeric(df.get("exit_ret"), errors="coerce")
    r30 = pd.to_numeric(df.get("r30"), errors="coerce")
    hold = pd.to_numeric(df.get("exit_day"), errors="coerce")
    exi = df.get("exit_way")
    row = {
        "n": int(len(df)),
        "stocks": int(df["code"].nunique()),
        "from": df["date"].min(), "to": df["date"].max(),
        "win": (r > 0).mean() * 100, "mean": r.mean(), "median": r.median(),
        "r30mean": r30.mean(), "r30win": (r30 > 0).mean() * 100,
        "hold": hold.mean(),
    }
    for k in ("止盈", "止损", "结构止损", "到期", "未到期", "跌破MA60"):
        row[k] = (exi == k).mean() * 100 if exi is not None else np.nan
    return row


PAGES = {
    "A": {
        "name": "A · 多头突破",
        "tag": "趋势启动型｜与 K7 合成 V3 主策略",
        "position": [
            "买「多头排列 + 放量 + 形态」的启动点，是四条策略里信号最多的主动策略。",
            "与 D1（缩量回踩）的（股票, 日期）交集为 <b>0</b>，两者互补不重叠。",
            "清仓用固定 +8% / −15%，没有结构止损；平均只有约一半资金在场。",
        ],
        "params": [
            ("股价区间", "3 ~ 1,000 元"), ("ADV20", "≥ 2,000 万元"), ("ATR20", "≤ 4%"),
            ("距 MA60", "≤ 10%"), ("换手率", "≤ 5%"), ("60 日涨幅", "≤ 40%"),
            ("量比", "1.5 ~ 5.0 倍"), ("事件冷却", "3 个交易日"),
            ("止盈 / 止损 / 最长持有", "+8% / −15% / 30 日"),
        ],
        "rules": [
            ("趋势 T1", "<code>C &gt; MA20</code> 且 <code>MA20 &gt; MA60</code>（中期向上）"),
            ("趋势 T2", "<code>MA20</code> 不向下：<code>MA20 ≥ MA20.shift(3)</code>"),
            ("趋势 T3", "<code>MA5 &gt; MA10 &gt; MA20 &gt; MA60</code>（多头排列）"),
            ("趋势 T4", "<code>C / MA60 − 1 &lt; 10%</code>（不追高）"),
            ("动能 M1", "<code>DIF &gt; DEA</code> 且 <code>DIF &gt; −0.05</code>"),
            ("动能 M2", "MACD 红柱放大（<code>MCD &gt; MCD.shift(1)</code>）"),
            ("动能 M3", "<code>DIF</code> 上翘（<code>DIF &gt; DIF.shift(1)</code>）"),
            ("量能 V1", "<code>1.5 × VMA5 &lt; V &lt; 5.0 × VMA5</code>（放量但不失控）"),
            ("形态（任一）", "K1 大阳线 ｜ K2 看涨吞没 ｜ K3 红三兵 ｜ K4 一阳穿多线"),
            ("排除", "E1 高位大阴线 ｜ E2 三只乌鸦 ｜ E3 看跌吞没 ｜ E4 乌云盖顶 ｜ E5 长上影"),
            ("基础池", "上市 ≥ 60 根、<code>V &gt; 0</code>、非一字涨停、非停牌、60 日涨幅 ≤ 40%"),
        ],
        "entry": [
            ("入场", "信号日次一交易日<b>开盘价</b>买入；高开 ≥ 3% 放弃，一字板 / 停牌放弃"),
            ("T+1", "建仓当天不可卖（A股 T+1）"),
            ("清仓", "盘中触及 <b>+8%</b> 止盈；跌破 <b>−15%</b> 止损；满 <b>30 个交易日</b>到期"),
            ("同日双触", "同一天既止盈又止损，按<b>止损</b>记（最坏情况）"),
        ],
        "notes": [
            "信号量约为 D1 的 1/5，适合做「精选」而不是「扫描」。",
            "净值模拟里平均占用率 51%，说明槽位给多了（32.9 个），还有加仓空间。",
            "不接 MA200 市场过滤（当前关闭），所以系统性下跌时会满仓吃回撤。",
        ],
    },
    "K7": {
        "name": "K7 · 箱体突破回踩",
        "tag": "回踩确认型｜与 A 合成 V3 主策略",
        "position": [
            "平台突破后<b>回踩不破</b>再买，比 A 的追突破更保守。",
            "回踩期间多头排列必然被破坏，所以只要求 <code>T1 ∧ T4</code>，不要求 T2/T3。",
            "结构止损用<b>箱体下沿</b>，这是它和 A 最大的差别。",
        ],
        "params": [
            ("箱体窗口", "突破前 40 根（最少 30 根）"), ("箱体高度", "≤ 12%"),
            ("上沿", "≥ 2 个波峰"), ("下沿", "≥ 2 次（或跌进下部 30% 且总分 ≥ 70）"),
            ("箱内净涨跌", "≤ 10%"), ("突破幅度", "收盘 &gt; 上沿 × 1.02"),
            ("追踪窗口", "突破后 1 ~ 5 根"), ("冷却", "5 个交易日；上市 ≥ 252 日"),
            ("止盈 / 止损 / 最长持有", "+8% / 箱体下沿或 −15% 取更紧 / 30 日"),
        ],
        "rules": [
            ("① 箱体", "突破前 <code>40</code> 根（≥30）；上下沿由 MA5 求；高度 ≤ 12%；上沿 ≥ 2 波峰"),
            ("② 突破", "<code>C(b) &gt; 上沿 × 1.02</code>"),
            ("③ 追踪", "只跟踪突破后 <code>1 ~ 5</code> 根 K 线"),
            ("④ 回踩", "<code>L ≤ 上沿 × 1.015</code> 且 <code>C ≥ 上沿</code> 且为阳线且 <code>pct ≥ 1%</code>"),
            ("⑤ 确认", "回踩日收盘仍站在突破位之上（上一条的 <code>C ≥ 上沿</code>）"),
            ("组合条件", "<code>T1 ∧ T4 ∧ K7</code>，另加 3 条与 A 相同的准入（换手、ATR、ADV20）"),
            ("排除", "E1~E5 + 一字板 / 停牌 / ST"),
        ],
        "entry": [
            ("入场", "次日开盘；高开 ≥ 3% 放弃"),
            ("清仓", "+8% 止盈；跌破<b>箱体下沿</b>（或 −15%，取更紧）结构止损；30 日到期"),
        ],
        "notes": [
            "信号量只有 A 的 1/3，但胜率与均值都明显低于 A（54.7% / +0.67%）。",
            "结构止损给得比固定 −15% 更紧，所以更容易被扫，是它胜率偏低的原因之一。",
        ],
    },
    "K6": {
        "name": "K6 · 早晨之星",
        "tag": "三段式反转｜独立形态策略（A股 8 条版）",
        "position": [
            "只认「阴线 → 星线 → 阳线」的三根组合，不看均线排列，属于<b>抄底型</b>。",
            "美股版有 12 条，A股 上归因后 <b>退回到 8 条 + 缩量</b>——12 条版在这里只有 50.5% 胜率。",
            "持有期最短（8.9 天），30 日收益最高（+4.31%），是四条里最“短平快”的。",
        ],
        "params": [
            ("① 阴线实体", "≥ 2%"), ("② 星线开盘", "T-3 收盘 ±1% 内"),
            ("③ 星线开盘离低", "≥ 2%"), ("④ 星线位置", "≤ 20 日最低 × 1.05"),
            ("⑤ 星线实体", "≤ 1.5%"), ("⑥ 星线下影", "≥ 2 × 自身实体"),
            ("⑦ 不破低", "T-3 与 T 的最低价 ≥ 星线低 + 0.75×(星线开 − 星线低)"),
            ("⑧ MACD", "绿柱转强（<code>MCD &gt; MCD.shift(1)</code>）"),
            ("附加", "T-1 缩量：<code>V(T-1) &lt; 0.95 × VMA5(T-1)</code>"),
            ("止盈 / 止损 / 最长持有", "+8% / 星线最低价或 −15% 取更紧 / 30 日"),
        ],
        "rules": [
            ("形态主体", "T-3 阴线、T-2 星线、T-1 小实体十字、T 阳线（四根结构）"),
            ("①~③", "阴线够长 + 星线跳空在 ±1% + 开盘离最低 ≥2%"),
            ("④~⑦", "星线贴 20 日低 + 小实体 + 长下影 + 前后不破低"),
            ("⑧", "MACD 绿柱转强（下跌动能衰竭）"),
            ("缩量", "星线当天必须缩量（&lt;0.95 × VMA5）"),
            ("排除", "E1~E5 + 一字板 / 停牌 / 过热（60 日涨幅 &gt; 40%）"),
        ],
        "entry": [
            ("入场", "次日开盘；若次日高开 ≥ 3%，则在 3 日内回到信号日收盘价附近按收盘买入"),
            ("清仓", "+8% 止盈；跌破<b>星线最低价</b>结构止损；30 日到期"),
        ],
        "notes": [
            "曾用美股 12 条版：3,952 条 / 50.5% / +1.09%，比现在差 5pp 胜率。",
            "历史记录里 8 条严格版做到过 2,372 条 / 58.2%，但那份代码已覆盖，无法 1:1 复现。",
        ],
    },
    "D1": {
        "name": "D1 · MA60 突破回踩",
        "tag": "生命线回踩型｜信号量最大",
        "position": [
            "只做一件事：<b>站上 MA60 之后的第一次缩量回踩不破</b>。",
            "与 A 的（股票, 日期）交集为 <b>0</b>：A 买放量突破，D1 买缩量回踩。",
            "信号量是 A 的 4.8 倍，适合做「候选池 + 二次排序」，不适合直接满仓。",
        ],
        "params": [
            ("回踩窗口", "上穿后 30 个交易日内"), ("回踩带", "MA60 ± 2%"),
            ("破位容差", "上穿后收盘不破 MA60 × 0.97"), ("量比", "0.5 ~ 1.5 且出现过 &lt; 0.8"),
            ("位置", "距 120 日高点 ≤ 20%"), ("区间", "C &gt; MA60 &gt; MA120（2+3 区间）"),
            ("换手率", "≤ 5%"), ("冷却", "同票 10 个交易日"),
            ("止盈 / 止损 / 最长持有", "+8% / −15% / 30 日（<b>不用 MA60 当止损</b>）"),
        ],
        "rules": [
            ("① 事件", "过去 30 个交易日内出现过 <code>C</code> 上穿 <code>MA60</code>"),
            ("② 不破", "上穿之后收盘从未跌破 <code>MA60 × 0.97</code>"),
            ("③ 首次回踩", "当日 <code>L ≤ MA60 × 1.02</code> 且 <code>C ≥ MA60 × 0.99</code>，且是这次上穿后<b>第一次</b>触及"),
            ("④ 缩量", "当日量比 ∈ [0.5, 1.5]，且上穿以来至少有一天 <code>VR &lt; 0.8</code>"),
            ("⑤ 形态", "阳线 或 下影 ≥ 1.5×实体 或 K1 大阳线 或 K2 看涨吞没（任一）"),
            ("⑥ 位置", "<code>C ≥ 120 日最高 × 0.80</code>（距高点回撤 ≤ 20%）"),
            ("⑦ 干净", "E1~E5 不命中、60 日涨幅 ≤ 40%、非一字、非停牌、上市 ≥ 252 根"),
            ("⑧ 2+3 区间", "<code>C &gt; MA60 &gt; MA120</code>（生命线上方 + 长均线多头）"),
            ("⑨ 换手率", "≤ 5%（成交额 / 流通市值），剔除放量对倒型回踩"),
        ],
        "entry": [
            ("入场", "次日开盘；高开 ≥ 3% 放弃，一字板放弃"),
            ("清仓", "+8% 止盈；<b>−15%</b> 硬止损；30 日到期"),
            ("为什么不设 MA60 止损", "入场就在 MA60 上，用 MA60×0.98 当止损等于 3% 窄止损，"
                                    "实测胜率从 58% 掉到 38%、60% 被扫"),
        ],
        "notes": [
            "高抛低吸型：+10% 止盈能把单笔提到 +1.11%，但胜率降到 56.5%。",
            "资金模拟里 136.8 个并发被压到 40 槽位，37,366 笔只成交 8,191 笔——是资金受限口径。",
        ],
    },
    "D2": {
        "name": "D2 · MA60 缠绕突破",
        "tag": "生命线缠绕型｜信号量最大",
        "position": [
            "只做一种形态：股价在 MA60 附近<b>反复纠缠</b>一段时间后，最近两天重新站到线上，且没跑远。",
            "与 D1 的区别：D1 要求「上穿后首次回踩」，D2 要求「10 天里 7 天贴着线」——它抓的是横盘蓄势，不是回踩。",
            "信号量极大（14.5 万条，日均约 57 条），只能当候选池，用总分筛。",
        ],
        "params": [
            ("缠绕窗口", "最近 10 个交易日"), ("附近带宽", "|C/MA60 − 1| ≤ 3%"),
            ("贴线次数", "≥ 7 天（「超过 6 次」）"), ("站上", "最近 2 日收盘都在 MA60 上方"),
            ("不追高", "最近 2 日 C/MA60 − 1 ≤ 5%"), ("换手率", "≤ 5%"),
            ("区间", "C > MA60 > MA120（2+3 区间）"), ("冷却", "同票 10 个交易日"),
            ("止盈 / 止损 / 最长持有", "+8% / −15% / 30 日"),
        ],
        "rules": [
            ("① 缠绕", "近 10 个交易日里，<code>|C/MA60 − 1| ≤ 3%</code> 的天数 <code>≥ 7</code>"),
            ("② 站上", "最近 2 个交易日 <code>C &gt; MA60</code>（都要满足）"),
            ("③ 不追高", "最近 2 日 <code>C/MA60 − 1 ≤ 5%</code>（离生命线太远就不算「刚站上」）"),
            ("④ 干净", "E1~E5 不命中、60 日涨幅 ≤ 40%、非一字、非停牌、上市 ≥ 252 根"),
            ("⑤ 换手", "换手率 ≤ 5%（成交额 / 流通市值）"),
            ("出信号后", "同票冷却 10 个交易日，避免同一段缠绕反复报"),
        ],
        "entry": [
            ("入场", "次日开盘；高开 ≥ 3% 放弃，一字板 / 停牌放弃"),
            ("清仓", "+8% 止盈；−15% 硬止损；30 日到期"),
        ],
        "notes": [
            "规则本身很宽：10 天内 7 天贴线在 A股 很常见，所以 21 年出 14.5 万条、日均 57 条。",
            "按总分（缠绕次数 30 + 贴线 25 + 缩量 15 + 位置 15 + 趋势 15）取每日前 5 才有实操意义。",
            "净值口径：年化 16.38%、波动 18.73%、夏普 0.90、回撤 −41.0%，是五条里夏普最高的。",
        ],
    },
}

ORDER = ["A", "K7", "K6", "D1", "D2"]



def _md_table(rows, head=("项", "说明")):
    out = [f"| {head[0]} | {head[1]} |", "| --- | --- |"]
    out += [f"| {a} | {b} |" for a, b in rows]
    return "\n".join(out)


def _strip(html):
    import re
    t = re.sub(r"<code>(.*?)</code>", r"`\1`", html)
    t = re.sub(r"<b>(.*?)</b>", r"**\1**", t)
    t = re.sub(r"<[^>]+>", "", t)
    return t


def build_md(k, S):
    P = PAGES[k]
    pos = "\n".join(f"- {_strip(x)}" for x in P["position"])
    notes = "\n".join(f"- {_strip(x)}" for x in P["notes"])
    params = _md_table([(a, _strip(b)) for a, b in P["params"]])
    rules = _md_table([(a, _strip(b)) for a, b in P["rules"]], head=("条件", "规则"))
    entry = _md_table([(a, _strip(b)) for a, b in P["entry"]], head=("项", "说明"))
    exits = " ｜ ".join([
        f"止盈 {S['止盈']:.1f}%", f"止损 {S['止损']:.1f}%",
        f"结构止损 {S['结构止损']:.1f}%", f"到期 {S['到期']:.1f}%",
        f"未到期 {S['未到期']:.1f}%"])
    return f"""# {P["name"]}

> {P["tag"]}

## 一、定位

{pos}

## 二、回测结果

| 项目 | 数值 |
| --- | --- |
| 信号数 | **{S["n"]:,}** 条 |
| 覆盖股票 | {S["stocks"]:,} 只 |
| 信号区间 | {S["from"]} ~ {S["to"]} |
| 清仓胜率 | **{pct(S["win"])}** |
| 清仓均值 / 中位 | {pct(S["mean"])} / {pct(S["median"])} |
| 30 日均值 / 胜率 | {pct(S["r30mean"])} / {pct(S["r30win"])} |
| 平均持有 | {S["hold"]:.1f} 天 |
| 出场分布 | {exits} |

## 三、参数

{params}

## 四、触发条件（全部 AND）

{rules}

## 五、入场与清仓

{entry}

## 六、要知道的坑

{notes}
"""


def write_markdown(d, stats_map):
    outdir = os.path.join(d.base, "说明")
    os.makedirs(outdir, exist_ok=True)
    files = {"A": "策略A_多头突破.md", "K7": "策略B_K7箱体回踩.md",
             "K6": "策略C_K6早晨之星.md", "D1": "策略D_D1_MA60回踩.md",
             "D2": "策略E_D2_MA60缠绕.md"}
    for k, fn in files.items():
        with io.open(os.path.join(outdir, fn), "w", encoding="utf-8") as f:
            f.write(build_md(k, stats_map[k]))
    # 合并版
    allmd = ["# A股 五策略 · 规则与结果（合并版）\n",
             "| 策略 | 信号 | 清仓胜率 | 清仓均值 | 30 日均值 |",
             "| --- | --- | --- | --- | --- |"]
    for k in ORDER:
        S = stats_map[k]
        allmd.append(f"| {PAGES[k]['name']} | {S['n']:,} | {pct(S['win'])} | "
                     f"{pct(S['mean'])} | {pct(S['r30mean'])} |")
    for k in ORDER:
        allmd += ["\n---\n", build_md(k, stats_map[k])]
    with io.open(os.path.join(outdir, "五策略说明.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(allmd))
    # 索引
    idx = ["# A股 五策略 · 说明索引\n",
           "| 文件 | 内容 |", "| --- | --- |"]
    for k in ORDER:
        idx.append(f"| [{files[k]}]({files[k]}) | {PAGES[k]['name']}：{PAGES[k]['tag']} |")
    idx.append("| [五策略说明.md](五策略说明.md) | 五份合并，便于一次发送 |")
    with io.open(os.path.join(outdir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(idx))
    return outdir

def build_html(stats_map):
    tabs = "".join(
        f'<button class="tab{" on" if i == 0 else ""}" data-t="{k}">{PAGES[k]["name"]}</button>'
        for i, k in enumerate(ORDER))
    panels = []
    for i, k in enumerate(ORDER):
        P, S = PAGES[k], stats_map[k]
        params = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in P["params"])
        rules = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in P["rules"])
        entry = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in P["entry"])
        pos = "".join(f"<li>{x}</li>" for x in P["position"])
        notes = "".join(f"<li>{x}</li>" for x in P["notes"])
        panels.append(f'''
<section class="panel{' on' if i == 0 else ''}" id="p-{k}">
  <h2>{P["name"]}<span class="tag">{P["tag"]}</span></h2>
  <ul class="pos">{pos}</ul>

  <h3>回测结果</h3>
  <table class="kv">
    <tr><th>信号数</th><td><b>{S["n"]:,}</b> 条</td><th>覆盖股票</th><td>{S["stocks"]:,} 只</td></tr>
    <tr><th>区间</th><td colspan="3">{S["from"]} ~ {S["to"]}</td></tr>
    <tr><th>清仓胜率</th><td class="up">{pct(S["win"])}</td>
        <th>清仓均值 / 中位</th><td>{pct(S["mean"])} / {pct(S["median"])}</td></tr>
    <tr><th>30 日均值 / 胜率</th><td>{pct(S["r30mean"])} / {pct(S["r30win"])}</td>
        <th>平均持有</th><td>{S["hold"]:.1f} 天</td></tr>
    <tr><th>出场分布</th><td colspan="3">止盈 {S["止盈"]:.1f}% ｜ 止损 {S["止损"]:.1f}% ｜
        结构止损 {S["结构止损"]:.1f}% ｜ 到期 {S["到期"]:.1f}% ｜ 未到期 {S["未到期"]:.1f}%</td></tr>
  </table>

  <h3>参数</h3>
  <table class="kv">{params}</table>

  <h3>触发条件（全部 AND）</h3>
  <table class="kv">{rules}</table>

  <h3>入场与清仓</h3>
  <table class="kv">{entry}</table>

  <h3>要知道的坑</h3>
  <ul class="pos">{notes}</ul>
</section>''')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>A股 五策略 · 规则说明</title>
<style>
body{{margin:0;background:#f6f7f9;font-family:"Microsoft YaHei",system-ui;color:#111}}
.wrap{{max-width:1080px;margin:0 auto;padding:16px}}
.head{{display:flex;align-items:baseline;gap:12px;padding:6px 2px 12px}}
.head h1{{font-size:19px;margin:0}}
.head a{{font-size:13px;color:#2563eb;text-decoration:none}}
.tabs{{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px}}
.tab{{border:1px solid #e5e7eb;background:#fff;color:#374151;padding:8px 14px;border-radius:8px 8px 0 0;
      font-size:14px;cursor:pointer}}
.tab.on{{background:#2563eb;border-color:#2563eb;color:#fff}}
.panel{{display:none;background:#fff;border:1px solid #e5e7eb;border-radius:0 10px 10px 10px;padding:18px 20px}}
.panel.on{{display:block}}
h2{{font-size:17px;margin:2px 0 10px}}
h2 .tag{{font-size:12px;color:#6b7280;font-weight:400;margin-left:10px}}
h3{{font-size:14px;margin:20px 0 8px;color:#1f2937;border-left:3px solid #2563eb;padding-left:8px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
.kv th,.kv td{{border:1px solid #eef0f4;padding:6px 9px;text-align:left;vertical-align:top}}
.kv th{{background:#fafafa;color:#374151;width:150px;font-weight:600}}
.up{{color:#dc2626;font-weight:600}}
.pos{{margin:6px 0 0 18px;padding:0;font-size:13.5px;line-height:1.85;color:#374151}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-size:12.5px}}
</style></head><body><div class="wrap">
<div class="head"><h1>A股 五策略 · 规则说明</h1>
  <a href="index.html">← 返回信号看板</a></div>
<div class="tabs">{tabs}</div>
{"".join(panels)}
</div>
<script>
document.querySelectorAll(".tab").forEach(b=>b.addEventListener("click",()=>{{
  document.querySelectorAll(".tab").forEach(x=>x.classList.remove("on"));
  document.querySelectorAll(".panel").forEach(x=>x.classList.remove("on"));
  b.classList.add("on");
  document.getElementById("p-"+b.dataset.t).classList.add("on");
}}));
</script></body></html>'''


def main():
    d = mdirs("A股", create=True)
    trades = load(d)
    stats_map = {k: stats(trades[k]) for k in ORDER}
    html = build_html(stats_map)
    mddir = write_markdown(d, stats_map)
    out = os.path.join(d.base, "dashboard", "条件说明.html")
    with io.open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"-> {out} ({os.path.getsize(out)/1024:.1f} KB)")
    print(f"-> {mddir}（4 份策略 md + 合并版 + 索引）")
    for k in ORDER:
        s = stats_map[k]
        print(f"  {k}: {s['n']:,} 条 · 胜率 {s['win']:.1f}% · 均值 {s['mean']:+.2f}%")


if __name__ == "__main__":
    main()
