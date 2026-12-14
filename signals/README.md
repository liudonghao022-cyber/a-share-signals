# signals/ —— A股信号包

这里只放**可直接查看/复核**的信号产物。大数据表不入库，用脚本本地重建（见下）。

| 文件 | 内容 | 说明 |
| --- | --- | --- |
| `组合_ATR生产档.csv` | A-PLUS 生产档全部信号（5,900 条） | 含 `exit_ret/exit_day/exit_way`，是回测的原始底表 |
| `最新信号.csv` | 6 个策略各自最近 3 个信号日（约 180 条） | 统一字段，按日期倒序；各策略节奏不同，日期跨度不等 |
| `策略信号摘要.csv` | 每策略条数 / 覆盖股票 / 起止日 / 笔均与胜率 | 成本按 0.3% 双边扣 |

## 字段

`date` 信号日（收盘后生成）、`entry_date` 执行日（次日开盘买入）、`code` 6 位代码带交易所后缀、
`name` 名称、`策略` 来源策略、`评分` 策略内打分（越高越优先）、`收盘` 信号日收盘价、
`atr20` 20 日均幅（% 价格）、`备注` V3 的形态标签。

组合表另有 `entry` 实际入场价、`exit_ret` 持有收益（%）、`exit_day` 持有天数、
`exit_way` 离场原因（到期/止盈/止损）、`rank_in_day` 当日 slot 序、`net_ret` 扣成本后收益。

## 重建

```bash
python scripts/fetch_incremental.py      # 增量个股日线
python scripts/fetch_index_bars.py       # 上证/深成/沪深300
python scripts/benchmark_forward.py --market A股
python scripts/run_backtest.py --profile A股-V3 --out output/signals_v3.csv
python scripts/run_k6_strategy.py && python scripts/run_ma60_strategy.py && python scripts/run_ma60_hug_strategy.py
python scripts/build_weak_rebound.py && python scripts/build_liquidity_sweep.py
python scripts/optimize_sort.py          # A-PLUS 生产档（atr20 升序，每天 5 只）
python scripts/export_signals.py         # 本目录
```

## 全量信号（`全量信号/`）

原始 CSV 太大，压缩入库；`gunzip` 后即可用 pandas 直接读：

| 文件 | 解压后 | 条数 |
| --- | ---: | ---: |
| `全量信号/D2缠绕.csv.gz` | ~43 MB | 145,266 |
| `全量信号/D1回踩.csv.gz` | ~7.9 MB | 26,503 |
| `全量信号/流动性扫荡.csv.gz` | ~5.0 MB | 24,363 |
| `全量信号/V3路径A.csv.gz` | ~2.3 MB | 9,293 |
| `全量信号/弱市反弹.csv.gz` | ~1.9 MB | 3,814 |
| `全量信号/K6星线.csv.gz` | ~640 KB | 3,097 |
| `全量信号/每日精选.csv.gz` | ~1.1 MB | 23,550 |

个股日线（`data/bars/`，386 MB）与 `output/` 全量产物不入库，用 `fetch_incremental.py` 重建。

## 当前摘要

| 策略 | 条数 | 覆盖股票 | 最新日 | 笔均净收益 | 胜率 |
| --- | ---: | ---: | --- | ---: | ---: |
| V3路径A | 9,293 | 2,878 | 2026-12-14 |  |  |
| K6星线 | 3,097 | 2,214 | 2026-11-30 | 1.068% | 56.8% |
| D1回踩 | 26,503 | 4,310 | 2026-12-14 | 0.498% | 58.5% |
| D2缠绕 | 145,266 | 5,091 | 2026-12-14 | 0.461% | 58.1% |
| 弱市反弹 | 3,814 | 2,229 | 2026-12-11 | 0.029% | 42.6% |
| 流动性扫荡 | 24,363 | 4,612 | 2026-12-11 | -0.894% | 56.3% |
