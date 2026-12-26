"""价格 CSV → 天 × 股票的矩阵（第二轮用）。日历是同一目录里 SPY 的交易日；没有价格的格子是 NaN。

价格口径与 data/download_prices.py 相同：open/high/low/close/volume 按今日口径拆股调整，adj_close 再含分红。
unadjusted 把收盘价换回当天实际成交的水平：判断“股价不低于 5 美元”必须用当时的价格，不能用之后的拆股、并股调整过的价格。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl

from filings.align import load_calendar_from_prices

COLUMNS = ("open", "high", "low", "close", "volume", "adj_close")


@dataclass(frozen=True)
class Panel:
    days: np.ndarray                      # datetime64[D]，升序
    tickers: tuple[str, ...]
    data: dict[str, np.ndarray]           # 列名 → 天 × 股票

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name]

    @property
    def index(self) -> dict[str, int]:
        return {t: j for j, t in enumerate(self.tickers)}


def load_panel(prices: Path, tickers: Iterable[str], columns: Iterable[str] = COLUMNS) -> Panel:
    """没有 CSV 的代码留一列 NaN。"""
    days, tickers, columns = load_calendar_from_prices(prices / "SPY.csv"), tuple(tickers), tuple(columns)
    data = {c: np.full((len(days), len(tickers)), np.nan) for c in columns}
    for j, t in enumerate(tickers):
        f = prices / f"{t}.csv"
        if not f.exists():
            continue
        d = pl.read_csv(f, columns=["date", *columns], schema_overrides={"date": pl.Utf8, **{c: pl.Float64 for c in columns}})
        x = d["date"].str.to_date().to_numpy().astype("datetime64[D]")
        i = np.minimum(np.searchsorted(days, x), len(days) - 1); ok = days[i] == x
        for c in columns:
            data[c][i[ok], j] = d[c].to_numpy()[ok]
    return Panel(days, tickers, data)


def row_before(days: np.ndarray, day: dt.date) -> int:
    """严格早于 day 的最后一个交易日的行号；没有则为 -1。"""
    return int(np.searchsorted(days, np.datetime64(day, "D"), side="left")) - 1


def unadjusted(close: np.ndarray, days: np.ndarray, symbols: Iterable[str], splits: pd.DataFrame) -> np.ndarray:
    """当天实际成交的价格 = 拆股调整价 × 之后各次拆股比例的乘积。splits：date、yf、ratio（4 拆 1 记 4，1 并 10 记 0.1）；symbols 与各列对应。"""
    out, by = close.copy(), {s: g for s, g in splits.groupby("yf")}
    for j, s in enumerate(symbols):
        for d, r in by[s][["date", "ratio"]].itertuples(index=False) if s in by else ():
            out[days < np.datetime64(pd.Timestamp(d).date(), "D"), j] *= r
    return out


def rolling_vol(adj: np.ndarray, window: int = 63, min_obs: int = 40) -> np.ndarray:
    """日收益的滚动标准差，含当天。"""
    r = pd.DataFrame(adj).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    return r.rolling(window, min_periods=min_obs).std().to_numpy()


def align(df: pl.DataFrame, value: str, days: np.ndarray, tickers: tuple[str, ...]) -> np.ndarray:
    """长表（datetime、instrument、value）→ 与面板同形的矩阵。"""
    out, col = np.full((len(days), len(tickers)), np.nan), {t: j for j, t in enumerate(tickers)}
    d = df.select("datetime", "instrument", pl.col(value).cast(pl.Float64)).filter(pl.col("instrument").is_in(list(tickers)))
    x = d["datetime"].to_numpy().astype("datetime64[D]"); i = np.minimum(np.searchsorted(days, x), len(days) - 1); ok = days[i] == x
    j = np.array([col[t] for t in d["instrument"]], dtype=int)
    out[i[ok], j[ok]] = d[value].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
    return out
