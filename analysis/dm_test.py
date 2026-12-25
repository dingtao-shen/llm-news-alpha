"""均值的 Newey–West t 检验。日频序列用默认滞后 5；季度序列要显式传 1（docs/plan.md 第 4 节第 8 项）。"""
from __future__ import annotations

import numpy as np

LAG = 5


def nw_tstat(d: np.ndarray, lag: int = LAG) -> tuple[float, float]:
    """均值的 Newey–West t 统计量（Bartlett 核）。返回 (mean, t)。"""
    d = np.asarray(d, dtype=float); d = d[~np.isnan(d)]
    n = len(d); mu = d.mean(); e = d - mu
    s = e @ e / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    return float(mu), float(mu / np.sqrt(s / n)) if s > 0 else float("nan")
