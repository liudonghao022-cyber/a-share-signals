# -*- coding: utf-8 -*-
"""用「路径质量」模型做每日精选：滚动训练（walk-forward），每天按概率取前 N。

训练/预测切分（全部为样本外预测）：
  训练 2005-2009 → 预测 2010-2013
  训练 2005-2013 → 预测 2014-2017
  训练 2005-2017 → 预测 2018-2021
  训练 2005-2021 → 预测 2022-2026

输出 output/每日精选_模型_信号.csv（code/date/p）

用法：
  python scripts/run_daily_model.py             # 默认每天 3 只，写标准 CSV
  python scripts/run_daily_model.py --top 8     # 每天 8 只
  python scripts/run_daily_model.py --sweep     # 一次训练，3/5/8/10/15 档横向对比（不落盘）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
OUT = os.path.join(BASE, "output")

from lib import candle_filter, hot_filter  # noqa: E402

SPLITS = [(2005, 2009, 2010, 2013), (2005, 2013, 2014, 2017),
          (2005, 2017, 2018, 2021), (2005, 2021, 2022, 2026)]
TOP_N = 8
# 2026-12-06 修正：文档（README / 选股条件总表）与 build_daily_model_dashboard.py
# 的 DAILY_TOP 都是 8，但这里原来是 3，而 update_daily.py 调本脚本时不传 --top，
# 于是「手动跑 --top 8」的结果会被下一次全量流水线悄悄改回每天 3 只
# （2026-12-06 14:05 那次流水线就把 30,134 条打回 12,174 条）。
# 统一改成 8，实时信号 predict_live.py 直接 import 这个常量，不再各写各的。
#
# 2026-12-06 二次修正（强弱市配额统一）：
#   之前回测「不分强弱一律 8 只」，而实时 predict_live.py 是「强 8 / 弱 3」，
#   两套口径不一致 —— 看板统计按弱市也出 8 只算，实盘弱市只出 3 只，对不上。
#   实测（同一套 4×ATR/2×ATR 出场，扣 0.3%）：
#     A 弱市也 8 只：30,072 条  净胜率 46.79%  净均值 +0.067%
#     B 强8/弱3    ：27,358 条  净胜率 47.01%  净均值 +0.107%
#   B 两项都略优，弱市少出手 2,714 笔。取 B。
#   弱市不空仓是用户硬要求（领导要求必须给信号），所以只调配额、不设 0。
WEAK_N = 3    # 弱市每天出几只；与 predict_live.py / build_daily_model_dashboard.py 共用
COOL = 6      # 同一只票间隔至少 6 个交易日（= 连续 5 个交易日内最多 1 次）
# 放量确认（2026-12-06）：MACD柱变好但量比不够 → 排除。
# X[:,10] 是量比 vr=当日量/5日均量；X[:,20] 是「红柱且放大」。
# 实测 top8 四档对比（output/每日精选_放量确认口径对比.csv）：
#   基线 净均值8 +0.468/破15 23.56%；>1.1 净均值8 +0.462/破15 19.70%；
#   >1.2 收益掉到 +0.405；>1.5 掉到 +0.308。取 >1.1：收益几乎不降、风险明显下降。
VOL_VR_MIN = 1.1
VOL_COL = 10  # 量比在特征向量里的列号（顺序见 build_ml_dataset.py 第114行）


def fit(X, y, lr=0.15, l2=1e-4, iters=400):
    w = np.zeros(X.shape[1], dtype=np.float32); b = 0.0
    pos = y.mean(); sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)).astype(np.float32)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def main():
    z = np.load(os.path.join(OUT, "daily_ml.npz"))
    X, y, day = z["X"], z["y"], z["day"]
    # 2026-12-08 移植修正：A股 停牌日成交量为 0 → 量比 vr = V/VMA5 除零产生 NaN，
    # 归一化后整列变 NaN、回归权重全污染、样本外预测全部失效。这里先清洗。
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    r2, r8 = z["r2"], z["r8"]
    cidx, codes = z["cidx"], z["codes"]
    mg, md = z["mg"], z["md"]
    cal = sorted(pd.read_csv(os.path.join(OUT, "benchmark_forward.csv"),
                             dtype={"date": str}).query("horizon == 1")["date"].unique())
    years = np.array([int(cal[d][:4]) if 0 <= d < len(cal) else 0 for d in day])
    # 市场状态（等权指数是否在 MA200 上方）：决定当天按强市还是弱市配额。
    # 缺日期一律按弱市（保守），与 predict_live.py / lib.market_state.load_ok 一致。
    _ms = os.path.join(OUT, "市场状态.csv")
    okmap = {}
    if os.path.exists(_ms):
        _ew = pd.read_csv(_ms, dtype={"date": str})
        okmap = dict(zip(_ew["date"], _ew["ok"].astype(bool)))
    else:
        print("！缺少 市场状态.csv，全部按弱市配额")

    prob = np.full(len(y), np.nan, dtype=np.float32)
    for tr0, tr1, te0, te1 in SPLITS:
        tr = (years >= tr0) & (years <= tr1)
        te = (years >= te0) & (years <= te1)
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
        Xt = np.clip((X[tr] - mu) / sd, -6, 6)
        Xe = np.clip((X[te] - mu) / sd, -6, 6)
        w, b = fit(Xt, y[tr].astype(np.float32))
        prob[te] = 1 / (1 + np.exp(-(Xe @ w + b)))
        print(f"训练 {tr0}-{tr1} → 预测 {te0}-{te1}：{te.sum()} 条", flush=True)

    valid = np.isfinite(prob)
    print(f"样本外预测 {valid.sum()} 条（{years[valid].min()}-{years[valid].max()}）")

    # 信号日 K 线形态（跳空/小实体/十字星 不算信号）
    cpath = os.path.join(OUT, "daily_ml_candle.npz")
    nanv = np.full(len(y), np.nan)
    if os.path.exists(cpath):
        cf = np.load(cpath)
        body_r, up_sh, dn_sh = cf["body_r"], cf["up_sh"], cf["dn_sh"]
        r5, dm60 = cf["r5"], cf["dm60"]
        if len(body_r) != len(y):
            print("！形态特征与数据集长度不一致，跳过形态过滤")
            body_r = up_sh = dn_sh = r5 = dm60 = nanv
    else:
        print("！缺少 daily_ml_candle.npz（先跑 scripts/build_candle_feat.py），本次不做形态过滤")
        body_r = up_sh = dn_sh = r5 = dm60 = nanv
    bad_candle = candle_filter.mask(body_r, up_sh, dn_sh)
    # 位置过热（已经涨了一大截的不追）
    bad_hot = hot_filter.mask(r5, dm60)
    print(f"形态过滤：{candle_filter.label()}，候选里剔除 {int(bad_candle[valid].sum())} 条"
          f"（{bad_candle[valid].mean()*100:.1f}%）")
    print(f"过热过滤：{hot_filter.label()}，候选里剔除 {int(bad_hot[valid].sum())} 条"
          f"（{bad_hot[valid].mean()*100:.1f}%）")

    # 每天取前 N；同一只票 5 个交易日内只触发一次
    idx0 = np.flatnonzero(valid)
    order = np.lexsort((-prob[idx0], day[idx0]))
    idx_sorted = idx0[order]

    def pick(n_top, n_weak=None):
        """n_top = 强市每天上限；n_weak = 弱市每天上限（None 表示与强市相同）。
        2026-12-06 起回测与实时统一为「强 8 / 弱 3」，不再一律 8 只。"""
        if n_weak is None:
            n_weak = n_top
        picked, cnt, last_day = [], {}, {}
        n_mcd = n_candle = n_hot = n_vol = 0
        for i in idx_sorted:
            d = day[i]
            cap = n_top if okmap.get(cal[d], False) else n_weak
            if cnt.get(d, 0) >= cap:    # 当天已选满，后面的候选不再考虑
                continue
            if X[i, -1] < 0.5:          # MACD 能量柱走弱（红缩/转绿/绿放大）→ 过滤
                n_mcd += 1
                continue
            if bad_candle[i]:           # 跳空 / 小实体 / 十字星 → 不算信号
                n_candle += 1
                continue
            if bad_hot[i]:              # 短期涨太多 / 离 MA60 太远 → 不追
                n_hot += 1
                continue
            # 放量确认（2026-12-06）：MACD柱已变好(X[:,-1]>=0.5)，但量比不够 → 排除，
            # 避免「柱变好却没量、假突破」；当天由后面排名更高的候选补上。
            if X[i, VOL_COL] < VOL_VR_MIN:
                n_vol += 1
                continue
            c = int(cidx[i])
            if d - last_day.get(c, -10 ** 9) <= 5:
                continue
            cnt[d] = cnt.get(d, 0) + 1
            last_day[c] = d
            picked.append(i)
        return np.array(picked), (n_mcd, n_candle, n_hot, n_vol)

    def summarize(pk):
        yy = y[pk]
        net8 = r8[pk] - 0.3
        return dict(笔数=len(pk), 覆盖天数=len({day[i] for i in pk}),
                    日均=round(len(pk) / max(len({day[i] for i in pk}), 1), 2),
                    达标率=round(yy.mean() * 100, 1),
                    摸8=round((mg[pk] >= 8).mean() * 100, 1),
                    破15=round((md[pk] < -15).mean() * 100, 1),
                    净胜率8档=round((net8 > 0).mean() * 100, 1),
                    净均值8档=round(float(net8.mean()), 3))

    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=TOP_N, help="强市每天最多几只")
    ap.add_argument("--weak", type=int, default=WEAK_N, help="弱市每天最多几只")
    ap.add_argument("--sweep", default="", help="横向比较，如 3,5,8,10,15（不落盘）")
    args = ap.parse_args()

    if args.sweep:
        rows = []
        for n in [int(x) for x in args.sweep.split(",") if x.strip()]:
            pk, sk = pick(n, n)   # 档位对比时强弱同配额，隔离「配额」单一变量
            s = summarize(pk)
            s["每天上限"] = n
            s["跳过_MACD"] = sk[0]
            s["跳过_形态"] = sk[1]
            s["跳过_过热"] = sk[2]
            s["跳过_量能"] = sk[3]
            rows.append(s)
        df = pd.DataFrame(rows)[["每天上限", "笔数", "覆盖天数", "日均", "达标率",
                                 "摸8", "破15", "净胜率8档", "净均值8档",
                                 "跳过_MACD", "跳过_形态", "跳过_过热", "跳过_量能"]]
        print("\n" + df.to_string(index=False))
        df.to_csv(os.path.join(OUT, "每日精选_数量档位对比.csv"), index=False,
                  encoding="utf-8-sig")
        return

    picked, (n_mcd, n_candle, n_hot, n_vol) = pick(args.top, args.weak)
    codes_sel = codes[cidx[picked]]
    dates = np.array([cal[d] for d in day[picked]])
    out = pd.DataFrame({"code": codes_sel, "date": dates, "p": prob[picked].round(4),
                        # 条件快照（浮窗复核用，2026-12-05；vol 2026-12-06 新增）
                        "mcd": (X[picked, -1] >= 0.5).astype(int),
                        "cand": (~bad_candle[picked]).astype(int),
                        "hot": (~bad_hot[picked]).astype(int),
                        "vol": (X[picked, VOL_COL] >= VOL_VR_MIN).astype(int)})
    out["weak"] = [not okmap.get(dt, False) for dt in dates]
    out = out.sort_values(["date", "p"], ascending=[True, False])
    out["rank"] = out.groupby("date").cumcount() + 1
    out.to_csv(os.path.join(OUT, "每日精选_模型_信号.csv"), index=False, encoding="utf-8-sig")

    yy = y[picked]; hit = mg[picked] >= 8; brk = md[picked] < -15
    _w = out["weak"]
    print(f"样本外精选 {len(out)} 条（强市上限 {args.top} / 弱市上限 {args.weak}），"
          f"覆盖 {out['date'].nunique()} 天，日均 {len(out)/out['date'].nunique():.2f}"
          f"（跳过：MACD 走弱 {n_mcd}、形态 {n_candle}、过热 {n_hot}、量能不足 {n_vol}）")
    print(f"  强市 {int((~_w).sum())} 条 / 弱市 {int(_w.sum())} 条")
    print(f"达标率 {(yy.mean()*100):.1f}%  摸8% {hit.mean()*100:.1f}%  破15% {brk.mean()*100:.1f}%")
    print(f"8%档 胜率 {(r8[picked]>0).mean()*100:.1f}%  均值 {r8[picked].mean():+.3f}%")
    print(f"2%档 胜率 {(r2[picked]>0).mean()*100:.1f}%  均值 {r2[picked].mean():+.3f}%")
    pd.DataFrame([{"笔数": len(out), "覆盖天数": int(out["date"].nunique()),
                   "强市笔数": int((~_w).sum()), "弱市笔数": int(_w.sum()),
                   "强市上限": args.top, "弱市上限": args.weak,
                   "日均": round(len(out) / out["date"].nunique(), 2),
                   "达标率%": round(yy.mean() * 100, 1), "摸8%": round(hit.mean() * 100, 1),
                   "破15%": round(brk.mean() * 100, 1),
                   "8%档胜率%": round((r8[picked] > 0).mean() * 100, 1),
                   "8%档均值%": round(float(r8[picked].mean()), 3),
                   "2%档胜率%": round((r2[picked] > 0).mean() * 100, 1),
                   "2%档均值%": round(float(r2[picked].mean()), 3)}]).to_csv(
        os.path.join(OUT, "每日精选_模型_汇总.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
