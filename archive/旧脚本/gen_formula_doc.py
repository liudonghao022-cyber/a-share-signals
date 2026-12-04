# -*- coding: utf-8 -*-
"""生成 A股 项目的《选股条件公式.md》＋通达信源码。

文档里的阈值全部从该项目自己的 lib/profiles.py 里读，保证与代码一致。
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # A股/
sys.path.insert(0, BASE)


def load_profile(market=None):
    from lib.profiles import PROFILE
    return PROFILE


def pct(v):
    return f"{v*100:g}%"


def build(market="A股"):
    p = load_profile()
    is_a = market == "A股"

    # ---------------- 通达信公式（仅 A股） ----------------
    tdx = f"""MA5:=MA(C,5);
MA10:=MA(C,10);
MA20:=MA(C,20);
MA60:=MA(C,60);
DIF:=EMA(C,12)-EMA(C,26);
DEA:=EMA(DIF,9);
MCD:=2*(DIF-DEA);
VMA5:=MA(V,5);
ATR20:=MA((H-L)/REF(C,1),20);
{{========== 一、趋势（均线）==========}}
T1:=C>MA20 AND MA20>MA60;
T2:=MA20>REF(MA20,5) AND MA60>=REF(MA60,5);
T3:=MA5>MA10 AND MA10>MA20 AND MA20>MA60;
T4:=C/MA60<{1 + p.dist_ma60_max:.4f};
{{========== 二、动能（MACD）==========}}
M1:=DIF>DEA AND DIF>-0.05;
M2:=MCD>0 AND MCD>REF(MCD,1);
M3:=DIF>REF(DIF,1);
{{========== 三、量能 ==========}}
V1:=V>VMA5*{p.vol_ratio_lo:g} AND V<VMA5*{p.vol_ratio_hi:g};
{{========== 四、形态（任一）==========}}
{{K1 大阳线：涨幅≥max(基础阈值, ATR倍率×ATR20)，实体占振幅>60%}}
TH:=MAX({p.big_yang_pct:.4f},{p.big_yang_atr_mult:g}*ATR20);
K1:=(C-REF(C,1))/REF(C,1)>=TH AND C>O AND (C-O)/(H-L+0.0001)>{p.big_yang_body:g};
{{K2 看涨吞没 / 穿头破脚}}
K2:=C>O AND REF(C,1)<REF(O,1) AND C>REF(O,1) AND O<REF(C,1);
{{K3 红三兵}}
K3:=EVERY(C>O AND C>REF(C,1),3);
{{K4 一阳穿多线（出水芙蓉）}}
K4:=O<MA5 AND C>MA5 AND C>MA10 AND C>MA20 AND (C-O)/O>{p.pierce_body_pct:g};
{{========== 五、基础池（先排雷）==========}}
{{非ST、上市>60交易日、流通市值20~800亿、非一字板、非停牌、近60日涨幅<{pct(p.gain60_max)}}}
POOL:=BARSCOUNT(C)>{p.min_bars} AND V>0
      AND (H-L)/REF(C,1)>0.005
      AND C/REF(C,60)-1<{p.gain60_max:g};
{{========== 六、排除项（出现任一不进池）==========}}
E1:=C<O AND (C-REF(C,1))/REF(C,1)<-0.03 AND C<MA5 AND C<MA10 AND C<MA20;  {{断头铡刀}}
E2:=EVERY(C<O AND C<REF(C,1),3);                                          {{三只乌鸦}}
E3:=C<O AND REF(C,1)>REF(O,1) AND C<REF(O,1) AND O>REF(C,1);              {{看跌吞没}}
E4:=C<O AND REF(C,1)>REF(O,1) AND O>REF(C,1) AND C<(REF(O,1)+REF(C,1))/2; {{乌云盖顶}}
E5:=(H-MAX(O,C))>=2*ABS(C-O) AND (H-MAX(O,C))/REF(C,1)>0.03;              {{射击之星/长上影}}
EXCL:=E1 OR E2 OR E3 OR E4 OR E5;
{{========== 七、最终信号 ==========}}
XG:T1 AND T2 AND T3 AND T4 AND M1 AND M2 AND M3 AND V1 AND (K1 OR K2 OR K3 OR K4)
   AND POOL AND NOT(EXCL);"""

    # ---------------- 美股：等价的伪代码 ----------------
    us_code = f"""# 美股版等价判定（Python 伪代码，参数来自 美股/lib/profiles.py）
MA5, MA10, MA20, MA60 = C.rolling(5).mean(), C.rolling(10).mean(), C.rolling(20).mean(), C.rolling(60).mean()
DIF = EMA(C,12) - EMA(C,26); DEA = EMA(DIF,9); MCD = 2*(DIF-DEA)
VR  = V / V.rolling(5).mean()
ATR20 = ((H-L)/C.shift(1)).rolling(20).mean()
ADV20 = (C_raw * V).rolling(20).mean()

T1 = (C > MA20) & (MA20 > MA60)
T2 = (MA20 > MA20.shift(5)) & (MA60 >= MA60.shift(5))
T3 = (MA5 > MA10) & (MA10 > MA20) & (MA20 > MA60)
T4 = (C / MA60) < {1 + p.dist_ma60_max:.4f}
M1 = (DIF > DEA) & (DIF > -0.05)
M2 = (MCD > 0) & (MCD > MCD.shift(1))
M3 = DIF > DIF.shift(1)
V1 = (V > V.rolling(5).mean()*{p.vol_ratio_lo:g}) & (V < V.rolling(5).mean()*{p.vol_ratio_hi:g})

TH = np.maximum({p.big_yang_pct:.4f}, {p.big_yang_atr_mult:g} * ATR20)        # 大阳线阈值（波动率自适应）
K1 = ((C/C.shift(1)-1) >= TH) & (C > O) & ((C-O)/(H-L) > {p.big_yang_body:g})
K2 = (C > O) & (C.shift(1) < O.shift(1)) & (C > O.shift(1)) & (O < C.shift(1))
K3 = 三连阳且收盘抬高
K4 = (O < MA5) & (C > MA5) & (C > MA10) & (C > MA20) & ((C-O)/O > {p.pierce_body_pct:g})

准入 = (C_raw >= {p.min_price:g}) & (ADV20 >= {p.min_adv:,.0f}) & (过去{p.cooldown_days}日无单日±{pct(p.shock_pct)}/跳空±{pct(p.shock_gap)})
XG = T1&T2&T3&T4 & M1&M2&M3 & V1 & (K1|K2|K3|K4) & 准入 & ~排除项
"""

    formula_block = tdx if is_a else us_code
    formula_title = "通达信选股源码（可直接粘贴到「条件选股」）" if is_a else "等价判定代码（美股无通达信，给出与引擎一致的伪代码）"
    fence = "" if is_a else "python"
    entry_note = ("次日开盘买入；次日高开 >3% 放弃；次日一字涨停（振幅<0.5%且上涨）放弃。"
                  if is_a else "次日开盘买入；次日高开 >3% 放弃（美股无涨跌停）。")

    md = f"""# {market} 选股条件公式

> 上游文档：同目录 `每日选股条件.md`（A股 独立副本）（三本书合成版）。
> 本文档由 `{market}/lib/profiles.py` 里的参数自动生成，**与代码完全一致**；改参数请改那个文件，再重跑本文档生成脚本。
> 代码实现见 `{market}/lib/indicators.py`（判定表达式）与 `{market}/lib/engine.py`（入场与收益）。

## 一、指标定义（两边写法相同）

| 指标 | 定义 |
| --- | --- |
| MA5 / MA10 / MA20 / MA60 | 收盘价 5/10/20/60 日简单均线（复权价） |
| DIF | EMA(C,12) − EMA(C,26) |
| DEA | EMA(DIF, 9) |
| MCD（MACD 柱） | 2 × (DIF − DEA) |
| 量比 VR | V / MA(V,5) |
| ATR20 | MA((H−L)/REF(C,1), 20)，即 20 日平均振幅（%） |
| ADV20 | MA(收盘价 × 成交量, 20)，20 日日均成交额 |

> 价格全部用**复权价**（Yahoo `adjclose` 比例还原 O/H/L/C）；ADV20 用未复权价 × 量，才是真实成交额。

## 二、硬性条件（{market} 实际生效阈值）

### 1. 趋势（必须全部满足）

| 代号 | 条件 | 表达式 | 本市场取值 |
| --- | --- | --- | --- |
| T1 | 站上中期均线 | C > MA20 且 MA20 > MA60 | 固定 |
| T2 | 均线上行 | MA20 > REF(MA20,5) 且 MA60 ≥ REF(MA60,5) | 固定 |
| T3 | 多头排列 | MA5 > MA10 > MA20 > MA60 | 固定 |
| T4 | 不追高 | C / MA60 − 1 < 上限 | **{pct(p.dist_ma60_max)}** |

### 2. 动能（MACD，必须全部满足）

| 代号 | 条件 | 表达式 |
| --- | --- | --- |
| M1 | 金叉且在零轴附近或上方 | DIF > DEA 且 DIF > −0.05 |
| M2 | 红柱放大 | MCD > 0 且 MCD > REF(MCD,1) |
| M3 | DIF 上行 | DIF > REF(DIF,1) |

### 3. 量能

| 代号 | 条件 | 本市场取值 |
| --- | --- | --- |
| V1 | 放量但不过分 | **{p.vol_ratio_lo:g} < 量比 < {p.vol_ratio_hi:g}** |

### 4. 触发形态（最近 1~3 日出现**任一**即可）

| 代号 | 形态 | 判定 | 本市场取值 |
| --- | --- | --- | --- |
| K1 | 大阳线 | 涨幅 ≥ max(基础阈值, 倍率×ATR20)，且实体占振幅 > 比例 | 基础 **{pct(p.big_yang_pct)}** / 倍率 **{p.big_yang_atr_mult:g}** / 实体 **{pct(p.big_yang_body)}** |
| K2 | 看涨吞没 / 穿头破脚 | 收阳，前一根收阴，今日收盘 > 前一根开盘，今日开盘 < 前一根收盘 | 固定 |
| K3 | 红三兵 | 连续 3 根收阳且收盘逐日抬高 | 固定 |
| K4 | 一阳穿多线 / 出水芙蓉 | 开在 MA5 下、收在 MA5/MA10/MA20 上，实体涨幅 > 要求 | 实体 **{pct(p.pierce_body_pct)}** |

### 5. 基础池（先排雷，不满足直接剔除）

| 条件 | {market} 取值 |
| --- | --- |
| 非 ST / 非退市整理 | {'是' if p.exclude_st else '不适用（美股无 ST）'} |
| 上市（有数据）至少 | {p.min_bars} 个交易日 |
| 股价下限 | {'不限' if not p.min_price else f'{p.min_price:g}'} |
| 20 日日均成交额下限 | {'不单独卡' if not p.min_adv else f'{p.min_adv/1e4:,.0f} 万'} |
| 流通市值 | {'不限' if not (p.min_float_cap or p.max_float_cap) else f'{p.min_float_cap:g} ~ {p.max_float_cap:g} 亿'} |
| 一字涨停剔除（买不到） | {'是' if is_a else '不适用'} |
| 停牌（成交量为 0）剔除 | 是 |
| 近 60 日涨幅过热剔除 | 上限 **{pct(p.gain60_max)}** |
| 事件冷却 | {'不设' if not p.cooldown_days else f'单日涨跌 ≥{pct(p.shock_pct)} 或跳空 ≥{pct(p.shock_gap)} 后 {p.cooldown_days} 日不开仓'} |

### 6. 排除项（出现任一，当天不进池）

| 代号 | 形态 |
| --- | --- |
| E1 | 断头铡刀：大阴线跌破 MA5/MA10/MA20 |
| E2 | 三只乌鸦：三连阴且收盘逐日走低 |
| E3 | 看跌吞没 |
| E4 | 乌云盖顶 |
| E5 | 射击之星 / 高位长上影（上影 ≥ 2 倍实体且 > 3%） |

## 三、打分与排序（100 分制）

| 项 | 分值 | 细则 |
| --- | --- | --- |
| 趋势 | 35 | 多头排列 15；MA60 向上 10；距 MA60 <10% 10 |
| 动能 | 30 | 零轴上方金叉 15；红柱放大 10；无顶背离 5 |
| 形态 | 25 | 多方炮/吞没/红三兵 15；一阳穿多线 10；仅大阳线触发保底 10 |
| 量能 | 10 | 量比 {p.vol_ratio_lo:g}~3 得 10；3~{p.vol_ratio_hi:g} 得 5；其余 0 |

**每天取 ≥60 分的前 5 只作为股单**；低于 60 分不进股单（但仍记录在「全部信号」里）。

## 四、完整信号表达式

```
XG = T1 ∧ T2 ∧ T3 ∧ T4 ∧ M1 ∧ M2 ∧ M3 ∧ V1 ∧ (K1 ∨ K2 ∨ K3 ∨ K4)
     ∧ 基础池 ∧ ¬排除项
     ∧ 入场过滤（{entry_note}）
```

## 五、{formula_title}

```{fence}
{formula_block}
```

## 六、入场与收益口径

- 信号在**收盘后**产生（当日收盘价确定条件）
- {entry_note}
- 收益 = 持有 N 个交易日的收盘价 / 建仓价 − 1，N ∈ {{1,3,5,7,15,30}}；「至今」= 数据最后一根收盘 / 建仓价 − 1
- 同时保留「信号日收盘建仓」作为参考列（`rc*`），用于对比 T+1 的差异

## 七、与原文档的对应关系

| 原文档章节 | 本文档位置 |
| --- | --- |
| 二、A 基础池 | 二、5 基础池 |
| 二、B 趋势（均线） | 二、1 趋势 T1-T4 |
| 二、C 动能（MACD） | 二、2 动能 M1-M3 |
| 二、D 触发（K线） | 二、4 形态 K1-K4 |
| 二、E 排除 | 二、6 排除项 E1-E5 |
| 三、打分排序 | 三、打分与排序 |
| 五、通达信公式 | 五、{'通达信源码' if is_a else '等价代码'} |
"""
    path = os.path.join(BASE, "选股条件公式.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"{market}: 写入 {path}")

    if is_a:
        tpath = os.path.join(BASE, "选股公式_通达信.txt")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(tdx + "\n")
        print(f"        写入 {tpath}（可直接粘贴到通达信条件选股）")


if __name__ == "__main__":
    build()
