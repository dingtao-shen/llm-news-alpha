"""从文本向量里减去“早就知道的部分”（docs/plan.md 16.4 节）。只用受理时间更早的文本，逐条严格比较。

减历史   x − [w·m + (1−w)·μ]
  m = 同一家公司更早的事件向量的指数加权平均：第 k 近的一期权重正比于 0.1 × 0.9^k，归一化。历史很长时最近一期的权重就是 0.1
  w = min(期数, 4) / 4：历史不足 4 期时向 μ 收缩；没有历史时只减 μ
  μ = 2015 年全部事件的平均。2015 年属于每个滚动窗口的训练期，所以 μ 对任何测试年都不含未来信息，也不必逐年重算
减同业   再减去同行业其他公司的平均偏离（它们各自减历史之后的向量），只取之前 45 天内受理的；不足 5 家公司时不减
"""
from __future__ import annotations

import numpy as np

LATEST, FULL_HISTORY = 0.1, 4
PEER_DAYS, MIN_PEERS = 45, 5
MEAN_YEAR = 2015


def _check(X: np.ndarray, *cols: np.ndarray) -> None:
    if any(len(c) != len(X) for c in cols):
        raise ValueError("vectors and keys have different lengths")


def reference_mean(X: np.ndarray, year: np.ndarray, fit_year: int = MEAN_YEAR) -> np.ndarray:
    if not (year == fit_year).any():
        raise ValueError(f"no events in {fit_year}, the year used for the reference mean")
    return X[year == fit_year].mean(0, dtype=np.float64)


def subtract_history(X: np.ndarray, firm: np.ndarray, ts: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """X：事件 × 维度。firm：公司标识（CIK）。ts：受理时间。返回 float32，行序不变。同一时刻受理的互不当作历史。"""
    _check(X, firm, ts)
    out, order = np.empty(X.shape, dtype=np.float32), np.lexsort((ts, firm))
    keep, start = 1.0 - LATEST, 0
    while start < len(order):
        end = start
        while end < len(order) and firm[order[end]] == firm[order[start]]:
            end += 1
        total, weight, n, waiting = np.zeros(X.shape[1]), 0.0, 0, []                 # total ÷ weight = 归一化的指数加权平均
        for k in range(start, end):
            i = order[k]
            if waiting and ts[waiting[0]] < ts[i]:
                for j in waiting:
                    total, weight, n = keep * total + LATEST * X[j], keep * weight + LATEST, n + 1
                waiting = []
            w = min(n, FULL_HISTORY) / FULL_HISTORY
            out[i] = X[i] - (w * total / weight if n else 0.0) - (1 - w) * mean
            waiting.append(i)
        start = end
    return out


def subtract_peers(D: np.ndarray, firm: np.ndarray, industry: np.ndarray, ts: np.ndarray, days: int = PEER_DAYS, min_peers: int = MIN_PEERS) -> tuple[np.ndarray, np.ndarray]:
    """D：减历史之后的向量。返回 (再减同业的向量, 每个事件用到的同业公司数；不足 min_peers 家的没有减，记 0)。"""
    _check(D, firm, industry, ts)
    out, used, t = D.astype(np.float32, copy=True), np.zeros(len(D), dtype=int), ts.astype("datetime64[us]")
    for g in np.unique(industry):
        idx = np.flatnonzero(industry == g); idx = idx[np.argsort(t[idx], kind="stable")]
        tg, fg = t[idx], firm[idx]
        cum = np.vstack([np.zeros(D.shape[1]), np.cumsum(D[idx], axis=0, dtype=np.float64)])
        lo, hi = np.searchsorted(tg, tg - np.timedelta64(days, "D"), side="left"), np.searchsorted(tg, tg, side="left")
        for k, i in enumerate(idx):
            f = fg[lo[k]:hi[k]]; own = f == fg[k]
            peers = len(np.unique(f[~own]))
            if peers < min_peers:
                continue
            total = cum[hi[k]] - cum[lo[k]]
            if own.any():
                total = total - D[idx[lo[k]:hi[k]][own]].sum(0, dtype=np.float64)
            out[i], used[i] = D[i] - total / (~own).sum(), peers
    return out, used
