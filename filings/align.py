"""事件日对齐（docs/plan.md 5.5 节）：事件日只由 EDGAR 受理时间决定。

规则：美东 16:00 之前且当天是交易日 → 归当日；16:00 及以后、周末、节假日 → 归下一交易日。
等价写法：day0 = 第一个满足 τ < d 16:00 的交易日 d。
前视偏差红线：不用价格反应反推更早的事件日；用 acceptanceDateTime，不用 filingDate。
日历范围之外（受理日早于日历首日，或 day0 晚于日历末日）返回 NaT，由调用方剔除并计数。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

ET = "America/New_York"
CLOSE = np.timedelta64(16 * 3600, "s")


def to_et(ts_utc: pl.Expr) -> pl.Expr:
    """UTC 时间戳 → naive 美东本地时间（自动处理夏令时）。"""
    return ts_utc.dt.replace_time_zone("UTC").dt.convert_time_zone(ET).dt.replace_time_zone(None)


def to_utc(ts_et: pl.Expr) -> pl.Expr:
    """naive 美东本地时间 → naive UTC。"""
    return ts_et.dt.replace_time_zone(ET, ambiguous="earliest").dt.convert_time_zone("UTC").dt.replace_time_zone(None)


def load_calendar_from_prices(csv_path: Path) -> np.ndarray:
    """用 SPY 的交易日作为日历。返回升序 datetime64[D]。"""
    d = pl.read_csv(csv_path, columns=["date"])["date"].str.to_date().unique().sort()
    return d.to_numpy().astype("datetime64[D]")


def event_days(ts_et: np.ndarray, cal: np.ndarray) -> np.ndarray:
    """受理时间（naive 美东）→ 事件日 day0，datetime64[D]；日历范围之外为 NaT。"""
    cal = np.asarray(cal).astype("datetime64[D]")
    ts = np.asarray(ts_et).astype("datetime64[s]")
    # τ < d 16:00 ⇔ d > floor(τ − 16h)
    idx = np.searchsorted(cal, (ts - CLOSE).astype("datetime64[D]"), side="right")
    ok = (idx < len(cal)) & (ts.astype("datetime64[D]") >= cal[0])
    out = np.full(len(ts), np.datetime64("NaT", "D"))
    out[ok] = cal[idx[ok]]
    return out


def next_trading_days(cal: np.ndarray, t: np.ndarray, k: int = 1) -> np.ndarray:
    """t 之后第 k 个交易日（标签窗口与测试用）。"""
    idx = np.searchsorted(cal, t, side="left") + k
    out = np.full(len(t), np.datetime64("NaT", "D"))
    ok = idx < len(cal)
    out[ok] = cal[idx[ok]]
    return out
