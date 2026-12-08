# -*- coding: utf-8 -*-
"""每日精选的「位置过热」门槛。

用户口径：信号日之前已经涨了一大截的票（例：3 天从 74 拉到 90，+20%），
追进去就是接最后一棒，不算精选信号。

两条一起用：
  r5      近 5 个交易日涨幅 C[i]/C[i-5]-1      ≤ R5_MAX
  dm60    收盘距 MA60 的偏离 C[i]/MA60-1       ≤ DM60_MAX

为什么用 5 日而不是 3 日：TARS 2026-09-08 那天本身是 −3.9% 的回落日，
3 日涨幅只剩 +5.4%，3 日口径根本拦不住；5 日涨幅 +17.5% 才是真实的拉升幅度。

注意：候选池本来就要求 60 日涨幅 ≤40%（build_ml_dataset 里的 gain60），
但那只管"两个月涨了多少"，管不住"一周冲了多少"，也管不住离均线有多远。
"""

R5_MAX = 0.15       # 近 5 日涨幅上限 15%
DM60_MAX = 0.25     # 距 MA60 偏离上限 25%

ENABLED = True
EPS = 1e-6


def bad(r5, dm60):
    """返回 (是否排除, 原因)。"""
    if not ENABLED:
        return False, ""
    if r5 is None or dm60 is None:
        return False, ""
    if r5 != r5 or dm60 != dm60:              # NaN
        return False, ""
    if r5 > R5_MAX + EPS:
        return True, "5日涨超15%"
    if dm60 > DM60_MAX + EPS:
        return True, "高于MA60超25%"
    return False, ""


def mask(r5, dm60):
    """向量版：返回「要排除」的布尔数组（NaN 视为不排除）。"""
    import numpy as np
    a = np.asarray(r5, dtype=float)
    b = np.asarray(dm60, dtype=float)
    with np.errstate(invalid="ignore"):
        m = (a > R5_MAX + EPS) | (b > DM60_MAX + EPS)
    m &= np.isfinite(a) | np.isfinite(b)
    return m if ENABLED else np.zeros(len(a), dtype=bool)


def label():
    return f"近5日涨幅≤{R5_MAX*100:.0f}% / 距MA60≤{DM60_MAX*100:.0f}%"
