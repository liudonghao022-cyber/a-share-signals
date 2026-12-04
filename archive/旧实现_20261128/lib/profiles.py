# -*- coding: utf-8 -*-
"""A股 参数档（本项目独立维护，不与另一个市场共用文件）。

设计原则：
- 指标算法、形态识别、打分框架、回测引擎 → 本项目自带一份（A股/lib/indicators.py、engine.py）
- 与另一个市场无任何 import 关系，改这里的参数不影响对方
- 只有“准入门槛、动作阈值、交易制度”按市场配置 → 就是这里的 Profile

两套参数档：
- PROFILE      ：A股 老口径（7 层趋势突破，N 日前瞻收益，无清仓规则）——保留可复跑
- PROFILE_V3   ：按 `A股/系统说明.md` 的 V3 规则，A股 数据上复刻
                 （ATR20 上限、离均线 10%、箱体突破回踩 K7、
                   +8% 止盈 / -20% 止损 / 30 日到期清仓、100 分制取前 5）
"""
from dataclasses import dataclass


@dataclass
class Profile:
    name: str
    market: str
    # ---------- 准入（基础池） ----------
    min_bars: int = 60              # 上市后至少 N 根K线
    min_price: float = 0.0          # 信号日收盘价下限（本币）
    max_price: float = 0.0          # 信号日收盘价上限（本币），0=不限
    min_adv: float = 0.0            # 20日日均成交额下限（本币）
    min_float_cap: float = 0.0      # 流通市值下限（亿）
    max_float_cap: float = 0.0      # 流通市值上限（亿），0=不限
    exclude_st: bool = False
    gain60_max: float = 0.60        # 近60日涨幅超过则剔除（过热）
    atr20_max: float = 0.0          # ATR20 上限（0=不限）
    # ---------- 动作阈值 ----------
    big_yang_pct: float = 0.04      # 大阳线基础阈值（涨幅）
    big_yang_atr_mult: float = 1.5  # 大阳线阈值 = max(基础阈值, mult×ATR20%)
    big_yang_body: float = 0.60     # 实体占振幅比例
    pierce_body_pct: float = 0.03   # 一阳穿多线的实体涨幅要求
    k4_strict: bool = False         # True=开在三条均线下方、收在三条均线上方（严格穿）
    k3_platform_guard: bool = False # True=剔除横盘平台上沿贴顶的红三兵
    vol_ratio_lo: float = 1.5
    vol_ratio_hi: float = 4.0
    dist_ma60_max: float = 0.15     # 距 MA60 偏离上限
    # ---------- 事件冷却 ----------
    shock_pct: float = 0.0          # 单日涨跌幅超过该值视为事件日
    shock_gap: float = 0.0          # 单日跳空超过该值视为事件日
    cooldown_days: int = 3          # 事件后 N 个交易日不开新仓
    # ---------- 箱体突破-回踩（K7） ----------
    box_enabled: bool = False
    box_lookback: int = 40          # 箱体窗口（突破前 N 根，要求 ≥30 根）
    box_height_max: float = 0.12    # 箱体高度上限
    box_touch_tol: float = 0.005    # 触碰判定容差
    box_touch_upper: int = 3        # 上沿最少触碰次数
    box_touch_lower: int = 2        # 下沿最少触碰次数
    box_net_ratio: float = 0.5      # 净涨跌 ≤ 箱体高度 × 该比例
    box_breakout_mult: float = 1.02 # 突破：收盘 > 上沿 × 该倍数
    box_track_max: int = 5          # 突破后 1~N 根内回踩有效
    box_pullback_mult: float = 1.015 # 回踩：最低 ≤ 上沿 × 该倍数
    box_cooldown: int = 5           # 箱体信号冷却交易日
    box_min_bars: int = 252         # 箱体信号要求上市满 N 根
    # ---------- 入场（交易制度） ----------
    entry: str = "next_open"        # next_open=次日开盘（A股T+1真实口径）；close=信号日收盘
    gap_skip: float = 0.03          # 次日高开超过该比例则放弃（文档：高开>3%不追）
    limit_skip: bool = True         # 次日一字涨停（买不到）则放弃
    # ---------- 清仓规则（V3） ----------
    take_profit: float = 0.0        # 止盈线（0=不设）
    stop_loss: float = 0.0          # 止损线（0=不设）
    max_hold: int = 0               # 最长持有交易日（0=不设）
    t_plus_1: bool = False          # True=A股 T+1：建仓当天不能卖，最早次日检查清仓
    # ---------- 股单 ----------
    top_n: int = 5
    min_score: int = 60


PROFILE = Profile(
    name="A股",
    market="A股",
    min_bars=60,
    min_price=1.0,
    min_adv=0.0,
    min_float_cap=20.0,
    max_float_cap=800.0,
    exclude_st=True,
    gain60_max=0.6,
    big_yang_pct=0.05,
    big_yang_atr_mult=1.5,
    big_yang_body=0.6,
    pierce_body_pct=0.03,
    vol_ratio_lo=1.5,
    vol_ratio_hi=4.0,
    dist_ma60_max=0.15,
    shock_pct=0.0,
    shock_gap=0.0,
    cooldown_days=0,
    entry="next_open",
    gap_skip=0.03,
    limit_skip=True,
)


# ======================================================================
# V3：严格按 `A股/系统说明.md`（原文为 美股-V3）在 A股 上复刻
#   文档单位按 1:1 映射到人民币（美元 → 元），A股 仅补一条市场必需项：剔除 ST/退市
# ======================================================================
PROFILE_V3 = Profile(
    name="A股-V3",
    market="A股",
    # 第 1 层 · 基础池
    min_bars=60,
    gain60_max=0.40,          # 非过热：60日涨幅 ≤ 40%
    exclude_st=True,          # A股 适配：剔除 ST / 退市整理（美股为剔除优先股等特别证券）
    # 第 2 层 · 准入
    min_price=3.0,            # 原始收盘 ≥ 3 元
    max_price=1000.0,         # 原始收盘 ≤ 1000 元
    min_adv=2000e4,           # ADV20 ≥ 2000 万元
    atr20_max=0.04,           # ATR20 ≤ 4%
    dist_ma60_max=0.10,       # C/MA60 - 1 ≤ 10%
    # 第 4/5 层 · 动能与量能
    vol_ratio_lo=1.5,
    vol_ratio_hi=5.0,         # 1.5×VMA5 < V < 5.0×VMA5
    # 第 6 层 · 形态阈值
    big_yang_pct=0.03,        # 大阳线基础阈值 3%
    big_yang_atr_mult=1.5,    # th = max(3%, 1.5×ATR20)
    big_yang_body=0.60,
    pierce_body_pct=0.02,     # K4 实体涨幅 > 2%
    k4_strict=True,           # K4 三条均线必须落在实体内部
    k3_platform_guard=True,   # 平台上沿的红三兵不算
    # 事件冷却：过去 3 日 |pct| ≥ 8% 或 跳空 ≥ 5%
    shock_pct=0.08,
    shock_gap=0.05,
    cooldown_days=3,
    # K7 长方形箱体突破-回踩
    box_enabled=True,
    box_lookback=40,
    box_height_max=0.12,
    box_touch_tol=0.005,
    box_touch_upper=3,
    box_touch_lower=2,
    box_net_ratio=0.5,
    box_breakout_mult=1.02,
    box_track_max=5,
    box_pullback_mult=1.015,
    box_cooldown=5,
    box_min_bars=252,
    # 入场
    entry="next_open",
    gap_skip=0.03,
    limit_skip=True,
    # 清仓：+8% 止盈 / -20% 止损 / 30 日到期
    take_profit=0.08,
    stop_loss=0.20,
    max_hold=30,
    t_plus_1=True,            # A股 交易制度：建仓当天不能卖（美股原文为 T+0 逐日检查）
    top_n=5,
    min_score=60,
)


def get(market=None, version="v3"):
    """本项目只有 A股 一个市场；version 选参数档。

    version: "v3"（默认，按系统说明.md）| "a股"/"base"（老口径）
    """
    v = str(version or "v3").lower()
    return PROFILE if v in ("a股", "base", "v0", "legacy") else PROFILE_V3
