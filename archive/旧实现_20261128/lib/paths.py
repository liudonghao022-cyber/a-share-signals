# -*- coding: utf-8 -*-
"""A股 项目路径：本目录下 data / output / logs，与本文件同根。"""
import os
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # A股/
MARKET = "A股"


def mdirs(market=None, create=False):
    """参数保留为兼容旧调用；无论如何都返回本市场目录。"""
    base = ROOT
    d = SimpleNamespace(
        market=MARKET,
        base=base,
        data=os.path.join(base, "data"),
        bars=os.path.join(base, "data", "bars"),
        output=os.path.join(base, "output"),
        logs=os.path.join(base, "logs"),
    )
    d.universe = os.path.join(d.data, "universe.csv")
    d.float_cap = os.path.join(d.data, "float_cap.csv")
    d.failed = os.path.join(d.data, "failed.txt")
    d.signals = os.path.join(d.output, "signals.csv")
    d.benchmark = os.path.join(d.output, "benchmark_forward.csv")
    if create:
        for p in (d.data, d.bars, d.output, d.logs):
            os.makedirs(p, exist_ok=True)
    return d


def ensure():
    return mdirs(create=True)
