# -*- coding: utf-8 -*-
"""A股高胜率规则（小盘放量阳线平开承接）· 每日候选股单过滤器

严格复刻 2026-12-23 定稿回测口径（20 年 3,589 笔，详见
docs/高胜率规则_小盘放量阳线_20261223.md）：

  信号池：V3路径A(含K7) / K6星线 / D1回踩 / D2缠绕 / 弱市反弹
  过滤  ：沪深主板 + 20日均成交额 < 0.3亿 + 信号日涨幅 >= 2% + 量比 >= 1.0
          + 次日跳空 gap ∈ [-3%, +3%] + 次日开盘非涨跌停
          + 入场日收盘非涨跌停封死（与定稿回测一致）
  出场  ：1:1 = +8%/-8% ；1:2 = +8%/-16% ；30 交易日；同日双触按止损
  仓位  ：10 等权槽位、量比高优先（输出列「当日槽位排序」即优先级）

口径说明：
  定稿回测没有显式剔除 ST（ST 主板按 5% 涨跌停判定，仍计入 3,589 笔，共 171 笔）；
  本脚本默认与定稿一致，如需剔除 ST 请加 --exclude-st。
  成交额按前复权 close × volume 估算；量比 = 信号日量 / 前 5 日均量（均按行情重算，
  不使用信号表字段，避免与前视/口径不一致）；特征按缓存精度（pct/vr/gap 3 位、
  amt20 4 位）四舍五入后再过滤，与定稿 3,589 笔逐笔 0 差异。

用法：
  python scripts/high_winrate_filter.py                     # 全历史股单（2007 起）
  python scripts/high_winrate_filter.py --latest            # 最新信号日股单（含待次日开盘）
  python scripts/high_winrate_filter.py --start 2026-01-01  # 指定区间
  python scripts/high_winrate_filter.py --exclude-st        # 额外剔除 ST
  python scripts/high_winrate_filter.py --top 5             # 每天最多保留量比前 5 只

输出：output/高胜率过滤_股单.csv（默认，UTF-8-SIG）
"""
import argparse
import csv
import glob
import gzip
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG_FILES = {
    'V3':  ('signals/全量信号/V3路径A.csv.gz',  'V3 路径A（含K7）'),
    'K6':  ('signals/全量信号/K6星线.csv.gz',   'K6 早晨之星'),
    'D1':  ('signals/全量信号/D1回踩.csv.gz',   'D1 · MA60回踩'),
    'D2':  ('signals/全量信号/D2缠绕.csv.gz',   'D2 · MA60缠绕'),
    'WMR': ('signals/全量信号/弱市反弹.csv.gz', '弱市反弹'),
}
AMT_MAX, PCT_MIN, VR_MIN, GAP_LO, GAP_HI = 0.3, 2.0, 1.0, -3.0, 3.0
TP, SL_11, SL_12, HOLD = 8.0, -8.0, -16.0, 30
COLS = ['信号日', '入场日', '代码', '名称', '板块', '策略', '状态', '是否ST',
        '信号日涨幅%', '量比', '20日均成交额(亿)', '跳空%', '信号日收盘', '入场开盘',
        '1:1止盈价', '1:1止损价', '1:2止盈价', '1:2止损价', '30日到期日',
        '当日槽位排序', '备注']


def board_of(sym):
    c = sym.split('.')[0]
    if c.startswith(('300', '301')): return '创业板'
    if c.startswith(('688', '689')): return '科创板'
    if c.startswith(('8', '4', '92')) or sym.endswith('.BJ'): return '北交所'
    if c.startswith('6'): return '沪主板'
    return '深主板'


def limit_of(sym, name):
    if 'ST' in (name or '').upper(): return 0.05
    c = sym.split('.')[0]
    if c.startswith(('300', '301', '688', '689')): return 0.20
    if c.startswith(('8', '4', '92')) or sym.endswith('.BJ'): return 0.30
    return 0.10


def load_bars(root):
    files = {os.path.basename(f)[:-7]: f for f in glob.glob(os.path.join(root, 'data', 'bars', '*.csv.gz'))}
    if not files:
        sys.exit('未找到 data/bars/*.csv.gz，请先按 README 第六节执行 python scripts/fetch_incremental.py')
    cache = {}
    def bars_of(sym):
        if sym in cache: return cache[sym]
        fp = files.get(sym)
        if not fp:
            cache[sym] = None
            return None
        with gzip.open(fp, 'rt', encoding='utf-8', errors='ignore') as fh:
            ls = [l.strip().split(',') for l in fh if l.strip() and not l.startswith('date,')]
        bs = [(l[0], float(l[1]), float(l[2]), float(l[3]), float(l[4]), float(l[5]))
              for l in ls if len(l) >= 6]
        cache[sym] = (bs, {x[0]: i for i, x in enumerate(bs)}) if bs else None
        return cache[sym]
    return len(files), bars_of


def load_signals(root, start, end):
    sig, seen = [], set()
    for tag, (rel, cn) in SIG_FILES.items():
        fp = os.path.join(root, rel.replace('/', os.sep))
        if not os.path.exists(fp):
            print(f'跳过缺失信号表: {rel}', file=sys.stderr)
            continue
        with gzip.open(fp, 'rt', encoding='utf-8-sig', errors='ignore') as fh:
            for r in csv.DictReader(fh):
                d = r.get('date', '')
                if not (start <= d <= end): continue
                sym = r.get('symbol') or r.get('code') or ''
                if not sym.endswith(('.SS', '.SZ', '.BJ')):
                    c = r.get('code', '')
                    sym = c + ('.SS' if c.startswith('6') else
                               ('.BJ' if c.startswith(('8', '4', '92')) else '.SZ'))
                k = (tag, sym, d)
                if k in seen: continue
                seen.add(k)
                sig.append((tag, cn, sym, d, r.get('name', '')))
    return sig


def main():
    ap = argparse.ArgumentParser(description='A股高胜率规则（小盘放量阳线平开承接）候选股单过滤')
    ap.add_argument('--root', default=ROOT, help='仓库根目录（默认本脚本上级目录）')
    ap.add_argument('--start', default='2007-01-01', help='信号日起始（含）')
    ap.add_argument('--end', default='9999-12-31', help='信号日截止（含）')
    ap.add_argument('--latest', action='store_true', help='只输出最新一个信号日的候选')
    ap.add_argument('--exclude-st', action='store_true', help='额外剔除名称含 ST 的股票（定稿回测未剔）')
    ap.add_argument('--top', type=int, default=0, help='每天最多保留量比前 N 只（0=不限）')
    ap.add_argument('--out', default=None, help='输出 CSV 路径')
    args = ap.parse_args()

    t0 = time.time()
    root = os.path.abspath(args.root)
    n_bars, bars_of = load_bars(root)
    sig = load_signals(root, args.start, args.end)
    print(f'日线 {n_bars} 只 ｜ 信号 {len(sig):,} 条', flush=True)

    rows = []
    for tag, cn, sym, sd, name in sig:
        got = bars_of(sym)
        if not got: continue
        bs, idx = got
        j = idx.get(sd)
        if j is None or j < 61: continue
        b = board_of(sym)
        if b not in ('沪主板', '深主板'): continue
        is_st = 'ST' in (name or '').upper()
        if args.exclude_st and is_st: continue
        lim = limit_of(sym, name)
        sc, sv = bs[j][4], bs[j][5]
        prev = bs[j - 1][4]
        if sc <= 0 or prev <= 0 or sv <= 0: continue
        pct = (sc / prev - 1) * 100
        v5 = statistics.mean(bs[k][5] for k in range(j - 5, j))
        vr = sv / v5 if v5 > 0 else 0
        amt20 = statistics.mean(bs[k][4] * bs[k][5] for k in range(j - 19, j + 1)) / 1e8
        # 与定稿特征缓存精度对齐（缓存保留 pct/vr/gap 3 位、amt20 4 位）
        pct, vr, amt20 = round(pct, 3), round(vr, 3), round(amt20, 4)
        if pct < PCT_MIN: continue
        if vr < VR_MIN: continue
        if amt20 >= AMT_MAX: continue

        # 信号日即最新交易日：次日尚未开盘，输出待确认候选
        if j == len(bs) - 1:
            rows.append(dict(zip(COLS, [
                sd, '', sym, name, b, cn, '待次日开盘', '是' if is_st else '否',
                f'{pct:.2f}', f'{vr:.2f}', f'{amt20:.4f}', '', f'{sc:.3f}', '',
                '', '', '', '', '', 0,
                f'开盘须在 {sc*0.97:.3f}~{sc*1.03:.3f} 且非涨跌停'
                f'（涨停 {sc*(1+lim):.3f} / 跌停 {sc*(1-lim):.3f}）'
            ])))
            continue

        i = j + 1
        eo = bs[i][1]
        if eo <= 0: continue
        gap = round((eo / sc - 1) * 100, 3)
        if not (GAP_LO <= gap <= GAP_HI): continue
        if eo >= sc * (1 + lim) * 0.998 or eo <= sc * (1 - lim) * 1.002:
            continue  # 开盘涨跌停买不进
        # 与定稿回测一致：入场日收盘封死涨跌停跳过（next_limitup / next_limitdn）
        if bs[i][4] >= eo * (1 + lim) * 0.998 or bs[i][4] <= eo * (1 - lim) * 1.002:
            continue
        # 与定稿回测一致：入场日须早于最后一根 bar（否则无法计算出场）
        if i >= len(bs) - 1: continue

        notes = []
        exp = bs[i + HOLD][0] if i + HOLD < len(bs) else ''
        rows.append(dict(zip(COLS, [
            sd, bs[i][0], sym, name, b, cn, '已确认', '是' if is_st else '否',
            f'{pct:.2f}', f'{vr:.2f}', f'{amt20:.4f}', f'{gap:.2f}', f'{sc:.3f}', f'{eo:.3f}',
            f'{eo*(1+TP/100):.3f}', f'{eo*(1+SL_11/100):.3f}',
            f'{eo*(1+TP/100):.3f}', f'{eo*(1+SL_12/100):.3f}',
            exp, 0, '；'.join(notes)
        ])))

    if args.latest and rows:
        latest = max(r['信号日'] for r in rows)
        rows = [r for r in rows if r['信号日'] == latest]

    # 同入场日按量比降序排，写入 10 槽优先级
    rows.sort(key=lambda r: (r['入场日'] or r['信号日'], -float(r['量比']), r['代码']))
    rank = defaultdict(int)
    for r in rows:
        key = r['入场日'] or r['信号日']
        rank[key] += 1
        r['当日槽位排序'] = rank[key]
    if args.top > 0:
        rows = [r for r in rows if r['当日槽位排序'] <= args.top]

    out = args.out or os.path.join(root, 'output', '高胜率过滤_股单.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    print(f'筛出 {len(rows):,} 笔 → {out} ｜ 耗时 {time.time()-t0:.1f}s')
    if rows:
        print('按策略:', dict(Counter(r['策略'] for r in rows)))
        print('按年份:', dict(sorted(Counter(r['信号日'][:4] for r in rows).items())))
        print('最近 5 笔:')
        for r in rows[-5:]:
            print(' ', r['信号日'], r['代码'], r['名称'], r['策略'],
                  '量比', r['量比'], 'gap', r['跳空%'], r['状态'])


if __name__ == '__main__':
    main()
