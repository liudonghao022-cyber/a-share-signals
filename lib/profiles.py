# -*- coding: utf-8 -*-
"""A股 参数档（本项目独立维护，不与另一个市场共用文件）。

设计原则：
- 指标算法、形态识别、打分框架、回测引擎 → 本项目自带一份（A股/lib/indicators.py、engine.py）
- 与另一个市场无任何 import 关系，改这里的参数不影响对方
- 只有“准入门槛、动作阈值、交易制度”按市场配置 → 就是这里的 Profile

三条策略（与美股最新版一致）：
  路径 A  多头突破：T1~T4 ∧ M1~M3 ∧ V1 ∧ (K1∨K2∨K3∨K4)
  路径 B  箱体回踩：T1 ∧ T4 ∧ K7（突破-回踩确认）
  第三条  早晨之星：K6 独立策略（scripts/run_k6_strategy.py）
外加：等权全市场指数 > MA200 才开新仓（市场状态过滤）
"""
from dataclasses import dataclass, replace


@dataclass
class Profile:
    name: str
    market: str
    # ---------- 准入（基础池） ----------
    min_bars: int = 60
    min_price: float = 0.0
    max_price: float = 0.0
    min_adv: float = 0.0
    min_float_cap: float = 0.0
    max_float_cap: float = 0.0
    exclude_st: bool = False
    gain60_max: float = 0.60
    # ---------- 动作阈值 ----------
    big_yang_pct: float = 0.04
    big_yang_atr_mult: float = 1.5
    big_yang_body: float = 0.60
    pierce_body_pct: float = 0.03
    k3_pos_min: float = 0.90
    k3_body_min: float = 0.005
    k3_body_max: float = 0.06
    k3_near_high: float = 0.25
    k3_pos_max: float = 1.00
    k3_open_rule: str = "mid"
    k3_close_above_prev_high: bool = True
    vol_ratio_lo: float = 1.5
    vol_ratio_hi: float = 4.0
    dist_ma60_max: float = 0.15
    # ---------- 事件冷却 ----------
    shock_pct: float = 0.0
    shock_gap: float = 0.0
    cooldown_days: int = 3
    # ---------- 排除项（归因得出） ----------
    atr_max: float = 0.0
    max_turnover: float = 0.0     # 换手率上限（成交额/流通市值），0=不限制
    require_2_3: bool = False     # 是否要求 C>MA60>MA120（2+3 区间）
    exclude_flags: tuple = ()
    # ---------- 路径开关 / K7 / K6 ----------
    k3_min_vr: float = 1.0
    use_k3_path: bool = False
    stop_combo: str = "max"
    require_mcd_up: bool = False
    mcd_up_days: int = 3
    k3_mcd_up_days: int = 0
    use_market_ma: bool = True
    use_retest: bool = False
    break_win: int = 40
    plat_max_height: float = 0.10
    plat_max_drift: float = 0.0
    break_box_height: float = 0.12
    plat_touch_top: int = 2
    plat_touch_bot: int = 2
    plat_bottom_strict: int = 1
    break_box_drift: float = 0.10
    k7_confirm_pct: float = 0.01
    k6_body1: float = 0.02
    k6_body2: float = 0.015
    k6_allow_doji4: bool = False
    k6_doji_body: float = 0.01
    k6_doji_gap: float = 0.015
    k6_shadow_mode: str = "ratio"
    k6_shadow_ratio: float = 0.70
    k6_min_vr: float = 0.9
    k6_use_price_band: bool = False
    k6_price_band: float = 0.05
    k6_body_ratio_min: float = 0.60
    k6_body_ratio_max: float = 1.20
    k6_shadow_mult: float = 2.0
    k6_pierce: float = 0.667
    k6_low_band: float = 0.05
    k6_open_gap: float = 0.01
    k6_open_low: float = 0.02
    k6_drop: tuple = ()          # 关闭的 K6 条款（A股 归因：r2/r8/r11/r12）
    k6_vol_shrink: float = 0.95
    # ---- 2026-12-08 从美股移植的 K6 双通道 / K7 防假突破参数 ----
    k6_low_alt: bool = False          # 低点替代通道（星线最低价低于左右两根即认）
    k6_low_alt_mode: str = "full"     # full=⑤⑦⑪ 全豁免 / keep5=只豁免 ⑦⑪
    k6_low_alt_eps: float = 0.0       # >0 时要求星线最低价比左右两根低至少该比例
    k6_min_gain: float = 0.0          # ⑬ T 日涨幅下限（0=不用）
    k7_max_brk: float = 0.03          # K7 突破幅度上限（超过视为冲太猛）
    k7_min_ma60: float = 0.045        # K7 确认日收盘距 MA60 至少 +4.5%
    k7_max_vr: float = 2.0            # K7 确认日量比上限（缩量回踩）
    k7_relax_pos: float = 0.70
    k7_relaxed_score: int = 70
    break_min_pct: float = 0.02
    retest_days: int = 5
    retest_band: float = 0.015
    retest_min_bars: int = 252
    k7_cool: int = 5
    retest_max_dd: float = 0.08
    k7_min_pct: float = 0.0
    k7_vr_lo: float = 0.0
    k7_vr_hi: float = 99.0
    # ---------- 入场（交易制度） ----------
    entry: str = "next_open"
    gap_skip: float = 0.03
    limit_skip: bool = True
    # ---------- 清仓（A股：T+1，建仓当天不卖） ----------
    take_profit: float = 0.10
    stop_loss: float = 0.15
    max_hold: int = 30
    t_plus_1: bool = True


# ---------------- A股-V0：改造前（老口径，归档对比） ----------------
PROFILE_V0 = Profile(
    name="A股-V0",
    market="A股",
    min_bars=60,
    min_price=1.0,
    min_adv=0.0,
    exclude_st=True,
    gain60_max=0.60,
    big_yang_pct=0.05,
    big_yang_atr_mult=1.5,
    big_yang_body=0.60,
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
    use_market_ma=False,
)

# ---------------- A股-V2：加流动性 / 波动过滤 ----------------
PROFILE = replace(
    PROFILE_V0, name="A股",
    min_adv=20_000_000.0,     # 2000 万元
    atr_max=0.04,
)
PROFILE_V2 = PROFILE

# ---------------- A股-V3：当前生效档（对齐美股最新版） ----------------
PROFILE_V3 = replace(
    PROFILE_V2, name="A股-V3",
    min_price=3.0,
    max_price=1000.0,
    dist_ma60_max=0.10,
    gain60_max=0.40,
    vol_ratio_hi=5.0,
    big_yang_pct=0.03,
    pierce_body_pct=0.02,
    shock_pct=0.08,
    shock_gap=0.05,
    cooldown_days=3,
    use_retest=True,          # 路径 B：K7 箱体突破-回踩
    break_win=40,
    plat_max_height=0.10,
    break_min_pct=0.02,
    retest_days=5,
    retest_band=0.015,
    retest_min_bars=252,
    k7_cool=5,
    # 2026-12-01：K6 退回 A股 8 条版（k6_drop 机制已停用）
    # 2026-12-08：改为「美股仓库最新版」——K6 双通道（标准 ∨ 低点替代）+ K7 三道防假突破
    k6_drop=(),
    k6_low_alt=True,
    k6_low_alt_mode="full",
    k6_low_alt_eps=0.02,
    k6_min_vr=0.9,
    k6_min_gain=0.0,
    k6_vol_shrink=0.0,        # 美股 2026-12 已取消「T-1 缩量」要求
    k7_max_brk=0.030,
    k7_min_ma60=0.045,
    k7_max_vr=2.00,
    max_turnover=0.05,        # 换手 ≥5% 剔除（实验台：剩余均值 0.81→1.05）
    require_2_3=False,        # V3 只做打分参考，不硬卡
    use_market_ma=False,      # 2026-11-30 起先关闭 MA200 过滤（信号全量输出）
    stop_combo="max",
    take_profit=0.08,         # +8% 止盈（2026-11-28 由 10% 下调）
    stop_loss=0.15,           # 路径A -15%；K7 用箱体下沿结构止损
    max_hold=30,
    t_plus_1=True,
)

PROFILES = {"A股": PROFILE, "A股-V0": PROFILE_V0, "A股-V2": PROFILE_V2, "A股-V3": PROFILE_V3}


def get(market=None, version=None):
    """按名字取参数档；默认返回当前生效档（V3）。"""
    key = version if version and version in PROFILES else market
    if key in PROFILES:
        return PROFILES[key]
    return PROFILE_V3
