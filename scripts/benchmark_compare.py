# -*- coding: utf-8 -*-
"""策略 vs 基准对比：本金 10 万、每笔 = 净值 2.5%。

基准两条：
  1) 等权全市场（同一股票池、同一区间，用 benchmark_forward 的日度等权收益复利）—— 可比的对照组
  2) 上证指数（只有首尾点位，按年化折算；回撤用 2008 年的 -72.8%）

输出: output/基准对比.csv、output/基准对比.png、dashboard/data/bench.js
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

# A股：上证指数 2005-01-04 1242.77 → 2026-11-25 3476.47；2007-10 6124 → 2008-10 1664 约 -72.8%
SP_START, SP_END = 1242.77, 3476.47
SP_DD = -72.8


def maxdd(eq):
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min() * 100)


def stat(eq, name):
    eq = np.asarray(eq, dtype=float)
    yrs = len(eq) / 252.0
    cagr = (eq[-1] / eq[0]) ** (1 / yrs) - 1
    dd = maxdd(eq)
    return {"名称": name, "期末": eq[-1], "总收益%": (eq[-1] / eq[0] - 1) * 100,
            "年化%": cagr * 100, "最大回撤%": dd,
            "收益/回撤": (cagr * 100) / abs(dd) if dd else np.nan}


def main():
    d = mdirs("A股", create=True)
    # 策略（2.5% 净值）的 ALL 曲线
    cur = pd.read_csv(os.path.join(d.output, "资金曲线.csv"), index_col=0)
    col = "V3" if "V3" in cur.columns else cur.columns[0]
    print(f"基准对比使用曲线: {col}")
    dates = list(cur.index)
    eq_strat = cur[col].to_numpy(float)

    # 等权全市场
    b = pd.read_csv(os.path.join(d.output, "benchmark_forward.csv"))
    b = b[b["horizon"] == 1].set_index("date")["mean"]
    rets = b.reindex(dates).fillna(0).to_numpy(float) / 100.0
    eq_ew = 100000 * np.cumprod(1 + rets)

    # 标普（首尾折算，等比插值成日线，仅用于收益水平对照）
    yrs = len(dates) / 252.0
    sp_cagr = (SP_END / SP_START) ** (1 / yrs) - 1
    eq_sp = 100000 * (1 + sp_cagr) ** (np.arange(len(dates)) / 252.0)

    STRAT_NAMES = {"V3": "V3 多头（A+B）", "K7": "K7 箱体回踩", "K6": "K6 早晨之星", "D1": "D1 MA60 回踩"}
    rows = []
    curves = {}
    for c in [x for x in ("V3", "K7", "K6", "D1") if x in cur.columns]:
        eq_c = cur[c].to_numpy(float)
        curves[c] = eq_c
        rows.append(stat(eq_c, STRAT_NAMES.get(c, c)))
    rows.append(stat(eq_ew, "等权全市场（同池同期）"))
    rows.append(stat(eq_sp, "上证指数（仅首尾点位）"))
    sp = rows[-1]
    sp["最大回撤%"] = SP_DD
    sp["收益/回撤"] = sp["年化%"] / abs(SP_DD)
    out = pd.DataFrame(rows).round(2)
    print("\n=== 基准对比（本金 10 万，2005-04 ~ 2026-11）===")
    print(out.to_string(index=False))
    out.to_csv(os.path.join(d.output, "基准对比.csv"), index=False, encoding="utf-8-sig")

    # 曲线数据给看板
    step = 3
    idx = list(range(0, len(dates), step))
    if idx[-1] != len(dates) - 1:
        idx.append(len(dates) - 1)
    js = {
        "dates": [dates[i] for i in idx],
        "strat": [round(float(eq_strat[i]), 1) for i in idx],
        "ew": [round(float(eq_ew[i]), 1) for i in idx],
        "sp": [round(float(eq_sp[i]), 1) for i in idx],
        "series": {k: [round(float(v[i]), 1) for i in idx] for k, v in curves.items()},
        "table": out.to_dict(orient="records"),
    }
    with io.open(os.path.join(d.base, "dashboard", "data", "bench.js"), "w", encoding="utf-8") as f:
        f.write("window.__BENCH=")
        json.dump(js, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print("-> dashboard/data/bench.js")

    # 图
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow 缺失，跳过 PNG")
        return
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), "#ffffff")
    dr = ImageDraw.Draw(img, "RGBA")
    fp = r"C:\Windows\Fonts\msyh.ttc"
    def F(sz):
        try:
            return ImageFont.truetype(fp, sz)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()
    ft, fs, fl = F(24), F(13), F(14)
    L, R, T, B = 88, 200, 84, 62
    pw, ph = W - L - R, H - T - B
    lo = min(eq_strat.min(), eq_ew.min(), eq_sp.min()) * 0.95
    hi = max(eq_strat.max(), eq_ew.max(), eq_sp.max()) * 1.03
    n = len(dates)
    def X(i):
        return L + i / (n - 1) * pw
    def Y(v):
        return T + ph - (v - lo) / (hi - lo) * ph

    dr.text((L, 26), "策略 vs 基准：本金 100,000，每笔 = 净值 2.5%", font=ft, fill="#111827")
    dr.text((L, 58), "策略=三合一(V3+K7+K6) · 等权全市场=同池同期买入持有 · 标普仅首尾点位折算", font=fs, fill="#6b7280")
    for g in range(6):
        v = lo + (hi - lo) * g / 5
        y = Y(v)
        dr.line([L, y, L + pw, y], fill="#f0f2f5", width=1)
        dr.text((L - 74, y - 7), f"{v:,.0f}", font=fs, fill="#6b7280")
    years = {}
    for i, dt in enumerate(dates):
        years.setdefault(str(dt)[:4], i)
    for y4, i in years.items():
        if int(y4) % 3 == 0:
            dr.text((X(i) - 14, T + ph + 12), y4, font=fs, fill="#6b7280")
    for eq, col, wd in ((eq_sp, (156, 163, 175), 2), (eq_ew, (245, 158, 11), 2), (eq_strat, (37, 99, 235), 3)):
        pts = [(X(i), Y(v)) for i, v in enumerate(eq)]
        dr.line(pts, fill=col, width=wd)
    ly = T + 8
    for txt, col, eq in (("策略（2.5%/笔）", (37, 99, 235), eq_strat),
                         ("等权全市场", (245, 158, 11), eq_ew),
                         ("标普500", (156, 163, 175), eq_sp)):
        dr.line([L + pw + 14, ly + 7, L + pw + 40, ly + 7], fill=col, width=3)
        dr.text((L + pw + 46, ly - 6), txt, font=fl, fill="#374151")
        dr.text((L + pw + 46, ly + 12), f"{eq[-1]:,.0f}  ({(eq[-1]/1e5-1)*100:+.0f}%)", font=fs, fill=col)
        ly += 56
    p = os.path.join(d.output, "基准对比.png")
    img.save(p)
    print("->", p)


if __name__ == "__main__":
    main()
