"""多空组合的基础函数（docs/plan.md C6）：权重、事件持有、逐日收益、换手成本与指标。只做计算，不读文件；入口在 analysis/backtest.py。

- 权重矩阵 W 的行 = 收益日 t（t−1 收盘到 t 收盘），列 = 股票；W_t 在 t−1 收盘建好。
- 事件持有：事件日 d0 的事件从收益日 d0+2 持有到 d0+H，也就是 d0+1 收盘建仓、d0+H 收盘离场。
  同一只股票的新事件从它自己的 d0+2 起取代旧事件，即使新事件不在两端的组里。
- 做多最高组、做空最低组，两边各归一到 1（等权，或按前一日收盘的市值加权）；任何一边不足 MIN_SIDE 只时当天空仓。
- 换手 Σ|W_t − W_{t−1}|，成本 = 费率 × 换手；不计价格漂移引起的再平衡交易。
- 指标按全部交易日算，空仓的日子收益为 0。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.limits import MIN_SIDE

MIN_NAMES = 10
COSTS_BPS = [0, 5, 10, 20]
BASE_COST = 10
ANN = 252


# ---------------------------------------------------------------- 按当日排名的权重（v1 保留；用作分组方式的稳健性）
def quintile_weights(scores: pd.DataFrame, min_names: int = MIN_NAMES, n_groups: int = 5, size: pd.DataFrame | None = None) -> pd.DataFrame:
    """scores: 行 = 日期，列 = 股票，NaN = 当天无预测。返回美元中性的目标权重矩阵（同形状，0 填充）：
    做多最高 1/n_groups、做空最低 1/n_groups；size 为 None 时等权，否则按 size（市值）加权，size 缺失的股票不进组合。"""
    W = pd.DataFrame(0.0, index=scores.index, columns=scores.columns)
    for d, row in scores.iterrows():
        s = row.dropna()
        if size is not None and d in size.index:
            sz = size.loc[d].reindex(s.index)
            s = s[sz.notna() & (sz > 0)]
        n = len(s)
        if n < min_names:
            continue
        k = max(int(np.floor(n / n_groups)), 1)
        order = s.sort_values(kind="mergesort")
        long, short = order.index[-k:], order.index[:k]
        if size is None:
            W.loc[d, long] = 1.0 / k; W.loc[d, short] = -1.0 / k
        else:
            wl, ws = size.loc[d, long], size.loc[d, short]
            W.loc[d, long] = (wl / wl.sum()).values; W.loc[d, short] = -(ws / ws.sum()).values
    return W


def ewct(W_target: pd.DataFrame, omega: float) -> pd.DataFrame:
    """w_t = ω w*_t + (1−ω) w_{t−1}。"""
    if omega >= 1.0:
        return W_target
    out = np.zeros(W_target.shape)
    prev = np.zeros(W_target.shape[1])
    tgt = W_target.to_numpy()
    for i in range(len(tgt)):
        prev = omega * tgt[i] + (1 - omega) * prev
        out[i] = prev
    return pd.DataFrame(out, index=W_target.index, columns=W_target.columns)


# ---------------------------------------------------------------- 事件持有
def active_event(pos: np.ndarray, col: np.ndarray, shape: tuple[int, int], horizon: int) -> np.ndarray:
    """每个收益日、每只股票持有的是第几个事件，−1 为没有。pos：事件日在日历里的行号；col：股票列号。"""
    out = np.full(shape, -1, dtype=int)
    for e in np.argsort(pos, kind="stable"):                       # 按事件日先后写入，后来的盖住先来的
        out[pos[e] + 2:pos[e] + horizon + 1, col[e]] = e
    return out


def side_weights(side: np.ndarray, size: np.ndarray | None = None, min_side: int = MIN_SIDE) -> np.ndarray:
    """side：收益日 × 股票，+1 做多、−1 做空、0 不持有。size：前一日收盘的市值，缺失的股票不进组合；None 为等权。"""
    base = np.ones(side.shape) if size is None else np.where(np.isfinite(size) & (size > 0), size, 0.0)
    legs = [np.where(side == s, base, 0.0) for s in (1, -1)]
    enough = np.logical_and(*((x > 0).sum(1) >= min_side for x in legs))[:, None]
    long, short = (np.divide(x, x.sum(1, keepdims=True), out=np.zeros_like(x), where=enough) for x in legs)
    return long - short


def portfolio_series(W: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """逐日：gross 收益、换手 Σ|Δw|、总敞口 Σ|w|。R 与 W 同形状，NaN 收益按 0（极少数退市日）。"""
    Rz = R.reindex_like(W).fillna(0.0)
    gross = (W * Rz).sum(axis=1)
    dW = W.diff(); dW.iloc[0] = W.iloc[0]
    turnover = dW.abs().sum(axis=1)
    exposure = W.abs().sum(axis=1)
    return pd.DataFrame({"gross": gross, "turnover": turnover, "exposure": exposure})


def max_drawdown(r: pd.Series) -> float:
    """逐日复利的最大回撤（负数）；起点净值 1 也算峰值。"""
    v = np.concatenate([[1.0], np.cumprod(1 + r.to_numpy())])
    return float((v / np.maximum.accumulate(v) - 1).min())


def summarize(ps: pd.DataFrame, cost_bps: float) -> dict:
    net = ps["gross"] - cost_bps / 1e4 * ps["turnover"]
    active = ps["exposure"] > 1e-9
    def sharpe(x):
        return float(x.mean() / x.std() * np.sqrt(ANN)) if x.std() > 0 else float("nan")
    return {"ann_return_gross": float(ps["gross"].mean() * ANN), "ann_vol": float(ps["gross"].std() * np.sqrt(ANN)),
            "sharpe_gross": sharpe(ps["gross"]), "ann_return_net": float(net.mean() * ANN), "sharpe_net": sharpe(net),
            "turnover_daily": float(ps["turnover"].mean()), "exposure_daily": float(ps["exposure"].mean()),
            "max_drawdown_net": max_drawdown(net), "active_days": int(active.sum()), "days": int(len(ps))}


def net_return(ps: pd.DataFrame, cost_bps: float = BASE_COST) -> pd.Series:
    return ps["gross"] - cost_bps / 1e4 * ps["turnover"]


def alpha(y: pd.Series, factors: pd.DataFrame, lag: int = 5) -> dict:
    """y 对因子的日频回归，截距年化；标准误用 Newey–West，滞后 lag 天。全为 0 的因子（没有持仓的对照组合）去掉。"""
    import statsmodels.api as sm
    X = factors.loc[:, factors.std() > 0]
    if y.std() == 0 or len(y) < 60:
        return {"alpha_ann": None, "t": None, "beta": {}}
    r = sm.OLS(y.to_numpy(), sm.add_constant(X.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return {"alpha_ann": float(r.params[0] * ANN), "t": float(r.tvalues[0]), "beta": dict(zip(X.columns, map(float, r.params[1:])))}
