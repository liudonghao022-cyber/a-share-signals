# -*- coding: utf-8 -*-
"""持仓路径分布图：30 日内「最大涨幅」与「最大跌幅」的分布（正态拟合 + 实测密度）。

输出:
  output/分布图.png            可直接看的图片
  dashboard/data/dist.js       给看板 canvas 用的分箱数据
用法: python scripts/dist_chart.py
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from lib.paths import mdirs  # noqa: E402

XMIN, XMAX, NBIN = -20.0, 20.0, 160
BW = 0.6          # 核密度带宽（%）
EDGES = np.linspace(XMIN, XMAX, NBIN + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
W = EDGES[1] - EDGES[0]


def fit(x):
    mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    pdf = np.exp(-(CENTERS - mu) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi))
    return mu, sd, pdf


def kde(x, centers, bw=BW):
    """高斯核密度，返回与 centers 等长的密度序列。"""
    z = (centers[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(x) * bw * np.sqrt(2 * np.pi))


def main():
    d = mdirs("A股", create=True)
    p = pd.read_csv(os.path.join(d.output, "持仓路径.csv"), dtype={"code": str})
    gain = pd.to_numeric(p["max_gain"], errors="coerce").dropna().to_numpy()
    dd = pd.to_numeric(p["max_dd"], errors="coerce").dropna().to_numpy()

    h_gain = kde(gain, CENTERS)
    h_dd = kde(dd, CENTERS)
    mu_g, sd_g, pdf_g = fit(gain)
    mu_d, sd_d, pdf_d = fit(dd)

    print(f"n={len(gain)}")
    print(f"最大涨幅: 均值 {mu_g:.2f}%  σ {sd_g:.2f}  中位 {np.median(gain):.2f}%  >0 占比 {(gain>0).mean()*100:.1f}%")
    print(f"最大跌幅: 均值 {mu_d:.2f}%  σ {sd_d:.2f}  中位 {np.median(dd):.2f}%  <0 占比 {(dd<0).mean()*100:.1f}%")

    # ---------- 给看板的 JSON ----------
    import json
    payload = {
        "n": int(len(gain)),
        "xmin": XMIN, "xmax": XMAX, "centers": [round(float(c), 3) for c in CENTERS],
        "gain": {"hist": [round(float(v), 5) for v in h_gain],
                 "norm": [round(float(v), 5) for v in pdf_g],
                 "mu": round(mu_g, 2), "sd": round(sd_g, 2),
                 "median": round(float(np.median(gain)), 2),
                 "pos_share": round(float((gain > 0).mean() * 100), 1)},
        "dd": {"hist": [round(float(v), 5) for v in h_dd],
               "norm": [round(float(v), 5) for v in pdf_d],
               "mu": round(mu_d, 2), "sd": round(sd_d, 2),
               "median": round(float(np.median(dd)), 2),
               "neg_share": round(float((dd < 0).mean() * 100), 1)},
    }
    out = os.path.join(d.base, "dashboard", "data", "dist.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.__DIST=")
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";")
    print("->", out)

    # ---------- PNG ----------
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow 未安装，跳过 PNG")
        return

    W_, H_ = 1280, 800
    img = Image.new("RGB", (W_, H_), "#ffffff")
    dr = ImageDraw.Draw(img, "RGBA")
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    def F(sz):
        try:
            return ImageFont.truetype(font_path, sz)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()
    ft, fb, fs = F(26), F(17), F(15)

    L, R, T, B = 90, 40, 96, 116
    pw, ph = W_ - L - R, H_ - T - B
    xmax_d = max(h_gain.max(), h_dd.max(), pdf_g.max(), pdf_d.max()) * 1.10
    def X(v): return L + (v - XMIN) / (XMAX - XMIN) * pw
    def Y(v): return T + ph - v / xmax_d * ph

    dr.text((L, 30), "30 日内最大涨幅 vs 最大跌幅分布（次日开盘建仓，n=%d）" % len(gain), font=ft, fill="#111827")
    dr.text((L, 62), "曲线=实测密度（分箱平滑）　细线=同均值/方差的正态拟合", font=fs, fill="#6b7280")

    # 网格
    for x in np.arange(XMIN, XMAX + 0.1, 5):
        dr.line([X(x), T, X(x), T + ph], fill="#f0f2f5", width=1)
        dr.text((X(x) - 12, T + ph + 8), f"{x:.0f}%", font=fs, fill="#6b7280")
    for i in range(5):
        yv = xmax_d * i / 4
        dr.line([L, Y(yv), L + pw, Y(yv)], fill="#f0f2f5", width=1)

    def curve(dens, color_fill, color_line, norm):
        pts = [(X(c), Y(d)) for c, d in zip(CENTERS, dens)]
        dr.polygon(pts + [(X(CENTERS[-1]), T + ph), (X(CENTERS[0]), T + ph)],
                   fill=color_fill)
        dr.line(pts, fill=color_line, width=3)
        npts = [(X(c), Y(d)) for c, d in zip(CENTERS, norm)]
        dr.line(npts, fill=color_line + (150,), width=1)

    curve(h_gain, (220, 38, 38, 46), (220, 38, 38), pdf_g)
    curve(h_dd, (22, 163, 74, 46), (22, 163, 74), pdf_d)

    # 零线
    dr.line([X(0), T, X(0), T + ph], fill="#9ca3af", width=1)
    # 均值线
    for mu, col in ((mu_g, "#dc2626"), (mu_d, "#16a34a")):
        dr.line([X(mu), T + 8, X(mu), T + ph], fill=col, width=2)
        dr.ellipse([X(mu) - 4, T + ph - 6, X(mu) + 4, T + ph + 2], fill=col)
    dr.text((X(mu_g) + 8, T + 12), f"均值 +{mu_g:.2f}%", font=fb, fill="#dc2626")
    dr.text((X(mu_d) - 96, T + 12), f"均值 {mu_d:.2f}%", font=fb, fill="#16a34a")

    # 图例
    y0 = T + ph + 40
    dr.rectangle([L, y0 + 4, L + 26, y0 + 16], fill=(220, 38, 38, 60), outline="#dc2626")
    dr.text((L + 34, y0), f"最大涨幅　中位 +{np.median(gain):.2f}%　σ {sd_g:.2f}　{(gain>0).mean()*100:.1f}% 为正",
            font=fb, fill="#374151")
    dr.rectangle([L, y0 + 34, L + 26, y0 + 46], fill=(22, 163, 74, 60), outline="#16a34a")
    dr.text((L + 34, y0 + 30), f"最大跌幅　中位 {np.median(dd):.2f}%　σ {sd_d:.2f}　{(dd<0).mean()*100:.1f}% 为负",
            font=fb, fill="#374151")

    png = os.path.join(d.output, "分布图.png")
    img.save(png)
    print("->", png)


if __name__ == "__main__":
    main()
