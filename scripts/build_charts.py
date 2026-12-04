# -*- coding: utf-8 -*-
"""生成图表（零依赖 SVG）：资金曲线 / 基准对比 / 收益分布。

读 output/ 下的 CSV，写 output/图表/*.svg 与 图表.html。
用法: python scripts/build_charts.py
"""
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

W, H = 1000, 420
PAD_L, PAD_R, PAD_T, PAD_B = 70, 20, 30, 50
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#0f766e"]


def scale(v, vmin, vmax, out_lo, out_hi):
    if vmax <= vmin:
        return (out_lo + out_hi) / 2
    return out_lo + (v - vmin) / (vmax - vmin) * (out_hi - out_lo)


def line_chart(series, title, ylabel):
    """series: [(name, [(x_index, value), ...])]"""
    xs = [p[1] for _, pts in series for p in pts]
    if not xs:
        return ""
    vmin, vmax = min(xs), max(xs)
    n = max(len(pts) for _, pts in series)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei,Arial">',
             f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="{W//2}" y="20" text-anchor="middle" font-size="15" fill="#111">{title}</text>']
    for frac in (0, .25, .5, .75, 1):
        y = PAD_T + (H - PAD_T - PAD_B) * frac
        val = vmax - (vmax - vmin) * frac
        parts.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" '
                     f'fill="#6b7280">{val:,.0f}</text>')
    for i, (name, pts) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        d = " ".join(
            f"{'M' if k == 0 else 'L'}{PAD_L + (W-PAD_L-PAD_R) * (p[0] / max(1, n - 1)):.1f},"
            f"{H-PAD_B - (H-PAD_T-PAD_B) * ((p[1]-vmin)/(vmax-vmin) if vmax>vmin else .5):.1f}"
            for k, p in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        parts.append(f'<text x="{PAD_L + 10 + i*170}" y="{PAD_T + 14}" font-size="12" '
                     f'fill="{color}">■ {name}</text>')
    parts.append(f'<text x="18" y="{H//2}" font-size="12" fill="#6b7280" '
                 f'transform="rotate(-90 18 {H//2})" text-anchor="middle">{ylabel}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def log_line_chart(series, title, ylabel="净值倍数（对数轴）"):
    """series: [(name, [(i, multiple), ...])]，纵轴取 log10，倍数刻度 1/2/3/5/7/10/15/20。"""
    import math
    vals = [v for _, pts in series for _, v in pts if v > 0]
    if not vals:
        return ""
    R = 96                       # 右侧留给末端标签
    lo, hi = max(0.5, min(vals)), max(vals)
    lo10, hi10 = math.log10(lo), math.log10(hi)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei,Arial">',
             f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="{W//2}" y="20" text-anchor="middle" font-size="15" fill="#111">{title}</text>']
    ticks = [t for t in (0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30) if lo <= t <= hi]
    for t in ticks:
        y = H - PAD_B - (math.log10(t) - lo10) / (hi10 - lo10) * (H - PAD_T - PAD_B)
        parts.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" '
                     f'fill="#6b7280">{t:g}×</text>')
    n = max(len(pts) for _, pts in series)
    for i, (name, pts) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        d = " ".join(
            f"{'M' if k == 0 else 'L'}{PAD_L + (W-PAD_L-R) * (p[0] / max(1, n - 1)):.1f},"
            f"{H-PAD_B - (math.log10(max(p[1],1e-6)) - lo10) / (hi10 - lo10) * (H-PAD_T-PAD_B):.1f}"
            for k, p in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        parts.append(f'<text x="{PAD_L + 10 + i*150}" y="{PAD_T + 14}" font-size="12" '
                     f'fill="{color}">■ {name}</text>')
        last = pts[-1]
        yl = H - PAD_B - (math.log10(max(last[1], 1e-6)) - lo10) / (hi10 - lo10) * (H - PAD_T - PAD_B)
        parts.append(f'<text x="{W-PAD_R-4}" y="{yl-6:.1f}" text-anchor="end" font-size="11" '
                     f'fill="{color}">{name} {last[1]:.2f}×</text>')
    parts.append(f'<text x="18" y="{H//2}" font-size="12" fill="#6b7280" '
                 f'transform="rotate(-90 18 {H//2})" text-anchor="middle">{ylabel}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def bar_chart(rows, title, ylabel, pct=False):
    """rows: [(name, value)]"""
    vals = [v for _, v in rows]
    vmin = min(0, min(vals))
    vmax = max(vals) * 1.18 if max(vals) > 0 else max(vals) * 0.82
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei,Arial">',
             f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="{W//2}" y="20" text-anchor="middle" font-size="15" fill="#111">{title}</text>']
    zero_y = H - PAD_B - (H - PAD_T - PAD_B) * ((0 - vmin) / (vmax - vmin) if vmax > vmin else 0)
    parts.append(f'<line x1="{PAD_L}" y1="{zero_y:.1f}" x2="{W-PAD_R}" y2="{zero_y:.1f}" stroke="#9ca3af"/>')
    bw = (W - PAD_L - PAD_R) / (len(rows) * 1.6)
    for i, (name, v) in enumerate(rows):
        x = PAD_L + (i + 0.3) * (W - PAD_L - PAD_R) / len(rows)
        y = H - PAD_B - (H - PAD_T - PAD_B) * ((v - vmin) / (vmax - vmin) if vmax > vmin else 0)
        top, hgt = min(y, zero_y), abs(zero_y - y)
        color = COLORS[i % len(COLORS)]
        parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hgt:.1f}" fill="{color}" opacity="0.85"/>')
        label = f"{v:+.1f}%" if pct else f"{v:,.0f}"
        parts.append(f'<text x="{x+bw/2:.1f}" y="{top-6:.1f}" text-anchor="middle" font-size="12" fill="#111">{label}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{H-PAD_B+18:.1f}" text-anchor="middle" font-size="12" fill="#374151">{name}</text>')
    parts.append(f'<text x="18" y="{H//2}" font-size="12" fill="#6b7280" '
                 f'transform="rotate(-90 18 {H//2})" text-anchor="middle">{ylabel}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def hist_chart(values, title, ylabel, bins=30):
    vals = [v for v in values if pd.notna(v)]
    if not vals:
        return ""
    vmin, vmax = min(vals), max(vals)
    step = (vmax - vmin) / bins or 1
    counts = [0] * bins
    for v in vals:
        k = min(bins - 1, int((v - vmin) / step))
        counts[k] += 1
    cmax = max(counts)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei,Arial">',
             f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="{W//2}" y="20" text-anchor="middle" font-size="15" fill="#111">{title}</text>']
    bw = (W - PAD_L - PAD_R) / bins
    for i, c in enumerate(counts):
        h = (H - PAD_T - PAD_B) * (c / cmax if cmax else 0)
        x = PAD_L + i * bw
        color = "#16a34a" if (vmin + (i + .5) * step) > 0 else "#dc2626"
        parts.append(f'<rect x="{x:.1f}" y="{H-PAD_B-h:.1f}" width="{bw-1:.1f}" height="{h:.1f}" fill="{color}" opacity="0.75"/>')
    for frac in (0, .5, 1):
        x = PAD_L + (W - PAD_L - PAD_R) * frac
        val = vmin + (vmax - vmin) * frac
        parts.append(f'<text x="{x:.1f}" y="{H-PAD_B+18:.1f}" text-anchor="middle" font-size="11" fill="#6b7280">{val:,.1f}%</text>')
    parts.append(f'<text x="18" y="{H//2}" font-size="12" fill="#6b7280" '
                 f'transform="rotate(-90 18 {H//2})" text-anchor="middle">{ylabel}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    d = mdirs("A股", create=True)
    out = os.path.join(d.output, "图表")
    os.makedirs(out, exist_ok=True)
    charts = []

    # 1) 资金曲线（多条净值）
    fp = os.path.join(d.output, "资金曲线.csv")
    if os.path.exists(fp):
        cur = pd.read_csv(fp, index_col=0)
        ser = []
        for c in list(cur.columns)[:4]:
            v = cur[c].to_numpy(float)
            ser.append((str(c), [(i, float(x)) for i, x in enumerate(v) if pd.notna(x)]))
        svg = line_chart(ser, "净值曲线（本金 10 万，每笔 = 净值 × 1/槽位）", "权益（元）")
        charts.append(("资金曲线", svg))
        # 同一个数据，换成「倍数 + 对数纵轴」，四条线的斜率可横向比较
        ser2 = []
        for c in list(cur.columns)[:4]:
            v = pd.to_numeric(cur[c], errors="coerce").dropna().to_numpy(float)
            if len(v) == 0:
                continue
            base = v[0] if v[0] else 1.0
            ser2.append((str(c), [(i, float(x) / base) for i, x in enumerate(v)]))
        charts.append(("净值倍数_对数", log_line_chart(
            ser2, "净值倍数（对数纵轴，起点 = 1.0；斜率可直接比较）")))

    # 2) 基准对比（年化）
    bp = os.path.join(d.output, "基准对比.csv")
    if os.path.exists(bp):
        b = pd.read_csv(bp)
        rows = [(str(r["名称"]).replace("（同池同期）", "").replace("（仅首尾点位）", ""),
                 float(r["年化%"])) for _, r in b.iterrows()]
        charts.append(("基准对比", bar_chart(rows, "年化收益对比（%）", "年化 %", pct=True)))

    # 3) 收益分布（V3 清仓收益）
    sp = os.path.join(d.output, "signals_v3.csv")
    if os.path.exists(sp):
        r30 = pd.to_numeric(pd.read_csv(sp, dtype={"code": str}, usecols=["r30"])["r30"],
                            errors="coerce").dropna()
        lo, hi = r30.quantile(0.005), r30.quantile(0.995)
        r30 = r30[(r30 >= lo) & (r30 <= hi)]
        charts.append(("收益分布", hist_chart(r30.tolist(),
                                          "V3 持满 30 日收益分布（%）", "笔数")))

    # 4) 30 日内最大涨幅 / 最大跌幅分布（数据来自 持仓路径.csv）
    pp = os.path.join(d.output, "持仓路径.csv")
    if os.path.exists(pp):
        path = pd.read_csv(pp, dtype={"code": str}, usecols=["max_gain", "max_dd"])
        g = pd.to_numeric(path["max_gain"], errors="coerce").dropna().clip(-30, 60)
        dd = pd.to_numeric(path["max_dd"], errors="coerce").dropna().clip(-60, 30)
        charts.append(("涨跌分布", hist_chart(g.tolist(), f"30 日内最大涨幅分布（n={len(g):,}）", "笔数", bins=40)))
        charts.append(("跌幅分布", hist_chart(dd.tolist(), f"30 日内最大跌幅分布（n={len(dd):,}）", "笔数", bins=40)))

    for name, svg in charts:
        with open(os.path.join(out, f"{name}.svg"), "w", encoding="utf-8") as f:
            f.write(svg)
    html = ["<!doctype html><meta charset='utf-8'><title>A股 策略图表</title>",
            "<body style='margin:0;background:#f6f7f9;font-family:Microsoft YaHei'>",
            "<div style='max-width:1040px;margin:0 auto;padding:16px'>"]
    for name, svg in charts:
        html.append(f"<div style='background:#fff;border:1px solid #e5e7eb;border-radius:10px;"
                    f"margin-bottom:14px'>{svg}</div>")
    html.append("</div></body>")
    with open(os.path.join(out, "图表.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    print(f"图表 {len(charts)} 张 -> {out}")


if __name__ == "__main__":
    main()
