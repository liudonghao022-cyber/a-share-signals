# 归档区（`A股/archive/`）

这里放**已停用但保留可查**的东西。当前生效的入口只有根目录三份文档 + `lib/` + `scripts/` + `output/` + `dashboard/`。

| 目录 | 内容 | 为什么归档 |
| --- | --- | --- |
| `2026-12-08/` | **美股仓库移植前的口径**：旧 V3 信号（10,305 条 / 胜率 59.81%）及其退出明细、持仓路径、资金曲线、资金模拟、回撤、止盈档位扫描；旧 K6（1,919 条）、旧 D1（37,360 条）、旧 D2（145,108 条）、旧股单；旧文档（`系统说明_V3落地A股.md`、`每日选股条件.md`、`策略优化建议_基于10套教程.md`、`说明/` 策略A~E） | 2026-12-08 移植美股版 K6 双通道 / K7 防假突破，新增每日精选与弱市反弹；旧条件与旧结果整体作废，详见 `2026-12-08/归档说明.md` |
| `旧实现_20261128/` | 2026-11-27 单策略版本的 `lib/`、`scripts/` 副本（含 `run_v3.py`、`report_v3.py`、`verify_v3.py`），以及旧流水线写出的 `output_v3_旧结果/`（27 MB：signals/回测结果.xlsx/股单/资金） | 已被三策略流水线取代（`run_backtest.py` + `path_stats.py` + `capital_stats.py`…） |
| `旧口径_5-15/` | `+5%/−15%/30日` 口径的完整输出（signals、持仓路径、Excel、报告） | 阈值已换，保留做对照 |
| `旧口径_10pct/` | `+10%` 止盈口径的输出：signals_v3、退出明细、资金占用、资金曲线、回撤、基准，以及 `早晨之星/`（K6 全量） | 2026-11-28 止盈下调为 +8%，保留做对照 |
| `旧脚本/` | `gen_formula_doc.py`、`report_market.py`、`verify_signal.py`、`build_capsim.py`，以及 `lib/attribution.py`、`lib/dailystats.py` | 都读旧版 `output/signals.csv`（已不存在）或依赖已废弃的文件；当前流水线不再引用（已 grep 确认无 import） |
| `旧文档/` | `系统说明.md`（美股 V3 原文副本）、`选股条件公式.md`、`选股公式_通达信.txt` | 公式文档按**旧参数档**生成（+5/−15 时代），与现在的代码不一致，避免误用；最新口径见 `系统说明_V3落地A股.md` |
| `logs/` | 2026-11-27 ~ 11-28 的运行日志 | 只是历史输出，当前 `logs/` 已清空 |

## 恢复某个旧文件

直接从这里拷回原位即可，例如：

```powershell
Copy-Item archive\旧脚本\report_market.py scripts\
Copy-Item archive\旧文档\选股条件公式.md .
Copy-Item archive\旧实现_20261128\lib\engine.py lib\   # 旧引擎（慎用）
```

> 注意：旧脚本依赖的 `output/signals.csv` 已经不存在；要复跑旧口径，请用当前流水线配合参数档切换
> （`python scripts\run_backtest.py --profile A股-V2`），或从 `旧口径_*/` 里取历史结果。
