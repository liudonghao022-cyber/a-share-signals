# -*- coding: utf-8 -*-
"""条件归因：在全市场可交易样本上统计单条件 / 两两组合的前瞻胜率与收益。

用途：找出“一出现就大概率亏”的条件，把它们做成备选池的排除项。
口径与回测一致：信号日收盘出条件，次日开盘建仓，持有 N 个交易日收盘。
"""
import numpy as np
import pandas as pd

from .indicators import ATTR_FLAGS, FLAG_LABELS, attr_flags

HORIZONS = [1, 5, 30]


def sample_mask(d, p):
    """可交易样本：与回测基础池同一口径（上市满 N 根、非停牌/一字、价格与成交额达标）。"""
    return np.asarray(
        (d["bar_no"] >= p.min_bars) & (~d["yizi"]) & (~d["halt"])
        & (d["C"] >= p.min_price * (d["C"] / d["raw"]))
        & (d["adv20"] >= p.min_adv), dtype=bool)


def fwd_returns(d, horizons=HORIZONS):
    """次日开盘买入、持有 h 个交易日收盘卖出的收益（复权口径）。"""
    C = d["C"].to_numpy(float)
    O = d["O"].to_numpy(float)
    V = d["V"].to_numpy(float)
    n = len(d)
    j = np.arange(n) + 1
    ok_entry = j < n
    Vj = np.zeros(n)
    Oj = np.zeros(n)
    Vj[ok_entry] = V[j[ok_entry]]
    Oj[ok_entry] = O[j[ok_entry]]
    ok_entry &= (Vj > 0) & (Oj > 0) & (C[np.clip(j, 0, n - 1)] > 0)
    out = {}
    for h in horizons:
        k = j + h
        ok = ok_entry & (k < n)
        r = np.full(n, np.nan)
        r[ok] = C[k[ok]] / Oj[ok] - 1.0
        out[h] = r
    return out


class Accum:
    """按 (i,j) 累加：样本数、有效数、收益和、胜场数、超额和。"""

    def __init__(self, names=ATTR_FLAGS, horizons=HORIZONS):
        self.names = list(names)
        self.horizons = list(horizons)
        m = len(self.names)
        self.n1 = np.zeros((m, m))
        self.cnt = {h: np.zeros((m, m)) for h in horizons}
        self.sm = {h: np.zeros((m, m)) for h in horizons}
        self.win = {h: np.zeros((m, m)) for h in horizons}
        self.ecnt = {h: np.zeros((m, m)) for h in horizons}
        self.esm = {h: np.zeros((m, m)) for h in horizons}
        # 基线（不加任何条件）
        self.b_n = 0.0
        self.b_cnt = {h: 0.0 for h in horizons}
        self.b_sm = {h: 0.0 for h in horizons}
        self.b_win = {h: 0.0 for h in horizons}
        self.b_ecnt = {h: 0.0 for h in horizons}
        self.b_esm = {h: 0.0 for h in horizons}

    def add(self, d, p, bm):
        m = sample_mask(d, p)
        if not m.any():
            return 0
        f = attr_flags(d)
        M = np.column_stack([f[c] for c in self.names]).astype(float) * m[:, None]
        self.n1 += M.T @ M
        r_all = fwd_returns(d, self.horizons)
        self.b_n += float(m.sum())
        for h in self.horizons:
            r = r_all[h]
            v = ~np.isnan(r)
            rr = np.where(v, r, 0.0)
            wv = (v & (r > 0)).astype(float)
            self.cnt[h] += (M * v[:, None]).T @ M
            self.sm[h] += (M * rr[:, None]).T @ M
            self.win[h] += (M * wv[:, None]).T @ M
            self.b_cnt[h] += float((m & v).sum())
            self.b_sm[h] += float(rr[m & v].sum())
            self.b_win[h] += float(wv[m & v].sum())
            b = bm.get(h)
            if b is not None:
                ev = v & ~np.isnan(b)
                e = np.where(ev, r - b, 0.0)
                self.ecnt[h] += (M * ev[:, None]).T @ M
                self.esm[h] += (M * e[:, None]).T @ M
                self.b_ecnt[h] += float((m & ev).sum())
                self.b_esm[h] += float(e[m & ev].sum())
        return int(m.sum())


def _agg(cnt, sm, win, ecnt=None, esm=None):
    mean = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan) * 100
    wr = np.where(cnt > 0, win / np.maximum(cnt, 1), np.nan) * 100
    ex = (np.where(ecnt > 0, esm / np.maximum(ecnt, 1), np.nan) * 100
          if ecnt is not None else None)
    return mean, wr, ex


def baseline_table(acc):
    rows = []
    for h in acc.horizons:
        cnt = acc.b_cnt[h]
        rows.append({
            "持有期": f"{h}日", "样本数": int(acc.b_n), "有效": int(cnt),
            "平均收益%": round(acc.b_sm[h] / cnt * 100, 3) if cnt else np.nan,
            "胜率%": round(acc.b_win[h] / cnt * 100, 2) if cnt else np.nan,
            "超额均值%": (round(acc.b_esm[h] / acc.b_ecnt[h] * 100, 3)
                       if acc.b_ecnt[h] else np.nan),
        })
    return pd.DataFrame(rows)


def single_table(acc):
    rows = []
    for k, name in enumerate(acc.names):
        rec = {"条件": name, "说明": FLAG_LABELS.get(name, name),
               "样本数": int(acc.n1[k, k])}
        for h in acc.horizons:
            cnt = acc.cnt[h][k, k]
            rec[f"{h}日平均%"] = round(acc.sm[h][k, k] / cnt * 100, 3) if cnt else np.nan
            rec[f"{h}日胜率%"] = round(acc.win[h][k, k] / cnt * 100, 2) if cnt else np.nan
            if acc.ecnt[h][k, k]:
                rec[f"{h}日超额%"] = round(acc.esm[h][k, k] / acc.ecnt[h][k, k] * 100, 3)
            else:
                rec[f"{h}日超额%"] = np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    base = {h: acc.b_win[h] / acc.b_cnt[h] * 100 if acc.b_cnt[h] else np.nan
            for h in acc.horizons}
    base_mean = {h: acc.b_sm[h] / acc.b_cnt[h] * 100 if acc.b_cnt[h] else np.nan
                 for h in acc.horizons}
    for h in acc.horizons:
        out[f"{h}日胜率差pp"] = (out[f"{h}日胜率%"] - base[h]).round(2)
    out.attrs["baseline"] = base
    out.attrs["baseline_mean"] = base_mean
    out["样本占比%"] = (out["样本数"] / acc.b_n * 100).round(1)
    return out.sort_values("30日胜率%").reset_index(drop=True)


def pair_table(acc, min_n=3000):
    rows = []
    names = acc.names
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n = acc.n1[i, j]
            if n < min_n:
                continue
            rec = {"条件A": names[i], "条件B": names[j], "样本数": int(n),
                   "A说明": FLAG_LABELS.get(names[i], names[i]),
                   "B说明": FLAG_LABELS.get(names[j], names[j])}
            for h in acc.horizons:
                cnt = acc.cnt[h][i, j]
                rec[f"{h}日平均%"] = round(acc.sm[h][i, j] / cnt * 100, 3) if cnt else np.nan
                rec[f"{h}日胜率%"] = round(acc.win[h][i, j] / cnt * 100, 2) if cnt else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)
