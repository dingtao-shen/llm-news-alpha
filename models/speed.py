"""第二轮第二步：消化速度（docs/plan.md 16.1 节）。文本价值 v 里还没进价格的比例 δ(z)，信号 = δ(z)·v。

  drift_1_5 ~ a + δ(z)·v，δ(z) = θ0 + θ·z，截断在 0 到 0.5
z 只有五个变量，都在 d0 当天 15:30 时已知：市值分位、是否盘后发布、同日已受理公告数的对数、成交额比例分位、波动率分位。
  - 截距 a 只在拟合时吸收平均漂移，不进入信号。
  - z 用训练期的均值和标准差标准化；Ridge 只惩罚 θ，不惩罚 θ0 和 a，所以惩罚越强越接近“所有公司速度相同”。惩罚无穷大（θ = 0）也是候选。
  - 惩罚强度按日历季度留一交叉验证，只用训练年。
训练样本：测试年开始之前持有期（d0+5）已经结束、当天 15:30 前受理的事件；v 必须是样本外预测（check_out_of_sample）。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import polars as pl

from common import round2 as r2c
from models.labels_r2 import DRIFTS

Z = ("size_rank", "after_hours", "log_crowding", "turnover_rank", "vol_rank")
CLIP = (0.0, 0.5)
STRENGTHS = (*np.logspace(-2, 4, 13), np.inf)           # × trace(θ 部分的 X'X)/5


@dataclass(frozen=True)
class Speed:
    theta0: float
    theta: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    strength: float
    n: int

    def delta(self, z: np.ndarray) -> np.ndarray:
        return np.clip(self.theta0 + (z - self.mean) / self.std @ self.theta, *CLIP)

    def as_dict(self) -> dict:
        return {"theta0": round(self.theta0, 5), "theta": {k: round(float(x), 5) for k, x in zip(Z, self.theta)}, "strength": self.strength if np.isfinite(self.strength) else "inf", "n": self.n}


def crowding(ev: pl.DataFrame) -> pl.DataFrame:
    """每个事件日 15:30 前已受理的公告数。ev：datetime、doc_id、tradable，可以是几个数据集合起来的，同一份文档只数一次。"""
    return ev.filter("tradable").unique("doc_id").group_by("datetime").agg(pl.len().alias("announcements"))


def z_matrix(ev: pl.DataFrame, counts: pl.DataFrame) -> np.ndarray:
    """n×5；任何一个变量缺值的行整行为 NaN。"""
    d = ev.join(counts, on="datetime", how="left", maintain_order="left").with_columns((pl.col("timing") == "after_hours").cast(pl.Float64).alias("after_hours"), pl.col("announcements").cast(pl.Float64).log().alias("log_crowding"))
    z = d.select(pl.col(c).cast(pl.Float64) for c in Z).fill_null(np.nan).to_numpy()
    return np.where(np.isfinite(z).all(1, keepdims=True), z, np.nan)


def _solve(A: np.ndarray, y: np.ndarray, strength: float) -> np.ndarray:
    """A 的列：1、v、v·z。只惩罚后五列。strength 无穷大时后五个系数为 0。"""
    if not np.isfinite(strength):
        b, *_ = np.linalg.lstsq(A[:, :2], y, rcond=None)
        return np.r_[b, np.zeros(A.shape[1] - 2)]
    S = A.T @ A; k = S.shape[0] - 2
    S[np.arange(2, k + 2), np.arange(2, k + 2)] += strength * np.trace(S[2:, 2:]) / k
    return np.linalg.lstsq(S, A.T @ y, rcond=None)[0]


def fit(v: np.ndarray, z: np.ndarray, y: np.ndarray, fold: np.ndarray, strengths=STRENGTHS) -> Speed:
    """fold：每个事件所属的日历季度，交叉验证按它留一。含缺值的行先由 training_rows 去掉。"""
    mean, std = z.mean(0), z.std(0); std = np.where(std > 0, std, 1.0)
    A = np.column_stack([np.ones(len(v)), v, v[:, None] * (z - mean) / std])
    folds = np.unique(fold)
    if len(folds) < 2:
        raise ValueError("the speed model needs at least two calendar quarters")
    loss = [sum(float(((y[fold == q] - A[fold == q] @ _solve(A[fold != q], y[fold != q], s)) ** 2).sum()) for q in folds) for s in strengths]
    best = strengths[int(np.argmin(loss))]
    b = _solve(A, y, best)
    return Speed(float(b[1]), b[2:], mean, std, float(best), len(v))


def training_rows(ev: pl.DataFrame, days: np.ndarray, test_year: int, first_year: int = r2c.VALUE_YEARS[0]) -> np.ndarray:
    """first_year 到 test_year − 1 年的可交易事件里，d0+5 收盘早于测试年第一天的。days：交易日历。"""
    d = ev["datetime"].to_numpy().astype("datetime64[D]"); end = np.searchsorted(days, d) + DRIFTS[r2c.MAIN_DRIFT][1]
    closed = end < len(days)
    done = np.zeros(len(d), dtype=bool); done[closed] = days[end[closed]] < np.datetime64(dt.date(test_year, 1, 1), "D")
    return done & ev["tradable"].to_numpy() & (d >= np.datetime64(dt.date(first_year, 1, 1), "D"))


def check_out_of_sample(report: dict) -> None:
    """每个测试年的 v 都由只用到上一年为止的模型给出。"""
    for w in report["windows"]:
        if not (w["train_years"][1] < w["val_year"] < w["test_year"] and w["refit_through"] < w["test_year"]):
            raise ValueError(f"the text values of {w['test_year']} are not out of sample: {w}")


def walk_forward(ev: pl.DataFrame, v: np.ndarray, z: np.ndarray, y: np.ndarray, days: np.ndarray, test_years) -> dict[int, Speed]:
    """ev：全部有分数的事件（非 lead），与 v、z、y 同序。每个测试年一组参数，只用更早的数据。"""
    ok, quarter, out = np.isfinite(v) & np.isfinite(y) & np.isfinite(z).all(1), ev["quarter"].to_numpy(), {}
    for ty in test_years:
        at = training_rows(ev, days, ty) & ok
        if not at.any():
            raise ValueError(f"no training events before {ty}")
        out[ty] = fit(v[at], z[at], y[at], quarter[at])
    return out


def signal(v: np.ndarray, z: np.ndarray, model: Speed | None) -> np.ndarray:
    """model 为 None 是简单版本：速度相同，直接用 v。z 有缺值的事件用平均速度 θ0。"""
    if model is None:
        return v
    known = np.isfinite(z).all(1)
    return v * np.where(known, model.delta(np.where(known[:, None], z, model.mean)), np.clip(model.theta0, *CLIP))
