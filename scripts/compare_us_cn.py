"""拆解「同一套规则在美股 vs A股 的差距」——两边放到同一张表上。

数据来源（均为「近 5 年、逐笔同口径出场」）：
  美股  C:/Users/Mr.Liu/Desktop/美股7策略5年回测报告_20261208.html 内联 const DATA
  A股   output/回测数据_html.json（build_report_html.py 产出）

用法: python scripts/compare_us_cn.py
输出: output/美中差距对比.csv
"""
import io
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output", "美中差距对比.csv")


def load_us():
    p = r"C:/Users/Mr.Liu/Desktop/美股7策略5年回测报告_20261208.html"
    s = io.open(p, encoding="utf-8").read()
    i = s.index("const DATA =") + len("const DATA =")
    depth, started, k = 0, False, i
    while k < len(s):
        if s[k] == "{":
            depth += 1
            started = True
        elif s[k] == "}":
            depth -= 1
            if started and depth == 0:
                break
        k += 1
    return json.loads(s[i:k + 1])


def load_cn():
    return json.load(io.open(os.path.join(BASE, "output", "回测数据_html.json"), encoding="utf-8"))


NAME = {
    "v3": "V3 多头突破", "k7": "K7 箱体突破回踩", "k6": "K6 早晨之星",
    "d1": "D1 MA60 回踩", "d2": "D2 MA60 缠绕", "daily": "每日精选（ML）",
    "rebound": "弱市反弹", "sweep": "流动性扫荡", "combo": "高胜率组合",
}


def row(s, tier="0"):
    t = s["tiers"][tier]
    return dict(
        信号数=s.get("settled_n"), 持仓=round(s.get("avg_hold") or 0, 1),
        胜率=round(t["wr"], 2), 均值=round(t["mean"], 3),
        盈亏比=round(t.get("payoff") or 0, 2),
        止盈=s.get("tp_pct"), 止损=s.get("sl_pct"), 到期=s.get("exp_pct"),
        账户收益=round(t.get("port_tot") or 0, 1), 年化=round(t.get("port_cagr") or 0, 2),
        回撤=round(t.get("port_dd") or 0, 1),
        成交=t.get("taken"), 跳过=t.get("skipped"),
    )


def main():
    us, cn = load_us(), load_cn()
    um = {s["id"]: s for s in us["strategies"]}
    cm = {s["id"]: s for s in cn["strategies"]}
    print("美股区间 %s ~ %s（%d 日，%d 只）" % (us["meta"]["start"], us["meta"]["end"],
                                        us["meta"]["trading_days"], us["meta"]["universe_count"]))
    print("A股区间 %s ~ %s（%d 日，%d 只）" % (cn["meta"]["start"], cn["meta"]["end"],
                                       cn["meta"]["trading_days"], cn["meta"]["universe_count"]))
    print("美股基准 SPY  %.2f%% 总收益 / %.2f%% 年化 / 回撤 %.1f%%" % (
        us["spy"]["tot"], us["spy"]["cagr"], us["spy"]["dd"]))
    print("A股基准 等权  %.2f%% 总收益 / %.2f%% 年化 / 回撤 %.1f%%" % (
        cn["bench"]["tot"], cn["bench"]["cagr"], cn["bench"]["dd"]))
    print()

    keys = [k for k in ("v3", "k7", "k6", "d1", "d2", "daily", "rebound", "sweep", "combo")
            if k in um or k in cm]
    hdr = ("%-16s %6s %7s %7s %8s | %6s %7s %7s %8s | %7s %7s" %
           ("策略", "US条", "US胜率", "US均值", "US账户", "CN条", "CN胜率", "CN均值", "CN账户", "胜率差", "账户差"))
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for k in keys:
        a = row(um[k]) if k in um else None
        b = row(cm[k]) if k in cm else None
        nm = NAME.get(k, k)
        if a and b:
            print("%-16s %6d %6.1f%% %6.2f%% %7.1f%% | %6d %6.1f%% %6.2f%% %7.1f%% | %+6.1f %+7.1f" % (
                nm, a["信号数"], a["胜率"], a["均值"], a["账户收益"],
                b["信号数"], b["胜率"], b["均值"], b["账户收益"],
                b["胜率"] - a["胜率"], b["账户收益"] - a["账户收益"]))
        elif a:
            print("%-16s %6d %6.1f%% %6.2f%% %7.1f%% | %s" % (nm, a["信号数"], a["胜率"], a["均值"], a["账户收益"], "  —"))
        else:
            print("%-16s %-32s | %6d %6.1f%% %6.2f%% %7.1f%%" % (nm, "—", b["信号数"], b["胜率"], b["均值"], b["账户收益"]))
        for tag, r in (("US", a), ("CN", b)):
            if r:
                r = dict(r)
                r["市场"] = tag
                r["策略"] = nm
                rows.append(r)
    print()
    # 明细：出场结构
    print("%-16s %-4s %6s %8s %8s %8s %8s %8s" % ("策略", "市场", "持仓", "止盈%", "止损%", "到期%", "盈亏比", "回撤%"))
    print("-" * 72)
    for k in keys:
        for tag, src in (("US", us), ("CN", cn)):
            m = {s["id"]: s for s in src["strategies"]}
            if k not in m:
                continue
            r = row(m[k])
            print("%-16s %-4s %6.1f %7.1f%% %7.1f%% %7.1f%% %8.2f %7.1f%%" % (
                NAME.get(k, k), tag, r["持仓"], r["止盈"] or 0, r["止损"] or 0,
                r["到期"] or 0, r["盈亏比"], r["回撤"]))
    # 落盘
    import csv
    with io.open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["策略", "市场", "信号数", "持仓", "胜率", "均值",
                                          "盈亏比", "止盈", "止损", "到期", "账户收益", "年化", "回撤", "成交", "跳过"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in w.fieldnames})
    print("\n已写出", OUT)


if __name__ == "__main__":
    main()
