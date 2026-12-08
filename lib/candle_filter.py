# -*- coding: utf-8 -*-
"""每日精选的「信号日 K 线形态」门槛。

用户口径：信号日那根 K 线如果是**跳空 / 小实体 / 十字星**，说明当天多空没有结果，
不能算作信号，直接排除（由当天下一个候选补位）。

判定（全部基于复权后的 O/H/L/C，与图上看到的形态一致）：
  十字星   |C-O| / (H-L) ≤ DOJI_BODY
  小实体   |C-O| / (H-L) ≤ SMALL_BODY        （包含十字星）
  跳空     开盘价跳出前一日 [L, H] 区间，缺口幅度 ≥ GAP_PCT（相对前收）

注意：这里用的是「图上能看见的缺口」，不是 indicators 里 d["gap"]（开盘相对前收的偏离，
用来做暴涨暴跌冷却，两者不是一回事）。
"""

DOJI_BODY = 0.10     # 十字星：实体不到振幅 10%
SMALL_BODY = 0.30    # 小实体：实体不到振幅 30%
GAP_PCT = 0.005      # 跳空：缺口 ≥0.5%（相对前收），太小的缺口图上看不出来

ENABLED = True
EPS = 1e-6           # 边界容差：body_r 存 float32，0.29999 与 0.30001 不能算两种结论


def bad(body_r, up_sh, dn_sh):
    """body_r=|C-O|/(H-L)；up_sh=O/前H-1（>0 为向上跳空）；dn_sh=前L/O-1（>0 为向下跳空）。

    返回 (是否排除, 原因)。
    """
    if not ENABLED:
        return False, ""
    if body_r is None or up_sh is None or dn_sh is None:
        return False, ""
    vals = (body_r, up_sh, dn_sh)
    if any(v != v for v in vals):             # NaN
        return False, ""
    if body_r <= DOJI_BODY + EPS:
        return True, "十字星"
    if body_r <= SMALL_BODY + EPS:
        return True, "小实体"
    if up_sh >= GAP_PCT - EPS:
        return True, "向上跳空"
    if dn_sh >= GAP_PCT - EPS:
        return True, "向下跳空"
    return False, ""


def mask(body_r, up_sh, dn_sh):
    """向量版：返回「要排除」的布尔数组（NaN 视为不排除）。"""
    import numpy as np
    br = np.asarray(body_r, dtype=float)
    u = np.asarray(up_sh, dtype=float)
    dn = np.asarray(dn_sh, dtype=float)
    with np.errstate(invalid="ignore"):
        m = ((br <= SMALL_BODY + EPS) | (u >= GAP_PCT - EPS) | (dn >= GAP_PCT - EPS))
    m &= np.isfinite(br) | np.isfinite(u) | np.isfinite(dn)
    return m if ENABLED else np.zeros(len(br), dtype=bool)


def label():
    return (f"十字星实体≤{DOJI_BODY:.2f} / 小实体≤{SMALL_BODY:.2f} / "
            f"跳空缺口≥{GAP_PCT*100:.1f}%")
