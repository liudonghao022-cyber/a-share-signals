# -*- coding: utf-8 -*-
"""把 output/图表/*.svg 渲染成同目录 *.png（用本机 Chrome/Edge 无头模式）。

找不到浏览器时安静跳过（SVG 本身仍可看）。
用法: python scripts/render_png.py [--dir 目录]
"""
import argparse
import glob
import os
import subprocess
import sys

CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser():
    for p in CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="")
    a = ap.parse_args()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chart_dir = a.dir or os.path.join(base, "output", "图表")
    svgs = sorted(glob.glob(os.path.join(chart_dir, "*.svg")))
    if not svgs:
        print("没有 SVG")
        return
    exe = find_browser()
    if not exe:
        print("未找到 Chrome/Edge，跳过 PNG（SVG 可直接看）")
        return
    profile = os.path.join(os.environ.get("TEMP", "."), "dsh_png_profile")
    ok = 0
    for svg in svgs:
        png = svg[:-4] + ".png"
        if os.path.exists(png):
            try:
                os.remove(png)          # 先删，防止旧文件被当成本次结果
            except OSError:
                pass
        uri = "file:///" + svg.replace("\\", "/").replace(" ", "%20")
        try:
            subprocess.run([exe, "--headless=new", "--no-sandbox", "--disable-gpu",
                            "--disable-crash-reporter", f"--user-data-dir={profile}",
                            "--hide-scrollbars", "--window-size=1000,420",
                            f"--screenshot={png}", uri],
                           capture_output=True, timeout=120)
            if os.path.exists(png) and os.path.getsize(png) > 2000:
                ok += 1
            else:
                print("  未生成：", os.path.basename(svg))
        except Exception as e:  # noqa: BLE001
            print("渲染失败", os.path.basename(svg), e)
    print(f"PNG {ok}/{len(svgs)} -> {chart_dir}")


if __name__ == "__main__":
    main()
