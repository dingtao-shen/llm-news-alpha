"""测试共用的合成数据：交易日历、价格、标签、事件表。收益里埋了已知的公告反应和漂移。"""
import datetime as dt

import numpy as np
import pandas as pd
import polars as pl

from models.labels import LABELS, WINDOWS, excess


def labels_from_returns(days, tickers, ret, mkt):
    """ret：天 × 股票；按 WINDOWS 的端点直接从累计价格算标签（不经 Qlib）。"""
    n = len(days)
    def frame(name, r):
        p = np.cumprod(1 + r)
        at = lambda k: np.array([p[i + k] if 0 <= i + k < n else np.nan for i in range(n)])
        return pl.DataFrame({"datetime": days, "instrument": [name] * n, **{k: at(b) / at(a) - 1 for k, (a, b) in WINDOWS.items()}, "ret": np.r_[np.nan, r[1:]]})
    raw = pl.concat([frame("SPY", mkt), *(frame(t, ret[:, j]) for j, t in enumerate(tickers))]).with_columns(pl.col([*LABELS, "ret"]).fill_nan(None))
    return excess(raw)


def world(n_tickers=60, start="2018-10-01", end="2024-06-28", drift=0.06, react=0.05, noise=0.004, seed=0):
    """每只股票每季一个事件。score ~ N(0,1)：公告两天内反应 react·x/2，d0+2 到 d0+60 平均每天漂移 drift·x/59（x = 截尾到 ±1 的 score）。
    返回 (events, labels, pred, days)。"""
    rng = np.random.default_rng(seed)
    days = [d.date() for d in pd.bdate_range(start, end)]
    tickers = [f"T{i:03d}" for i in range(n_tickers)]
    mkt = rng.normal(0.0003, 0.008, len(days))
    ret = mkt[:, None] + rng.normal(0, noise, (len(days), n_tickers))
    rows, preds = [], []
    quarters = sorted({(d.year, (d.month - 1) // 3) for d in days})
    for y, q in quarters:
        inq = [i for i, d in enumerate(days) if (d.year, (d.month - 1) // 3) == (y, q)]
        for j, t in enumerate(tickers):
            i, s = int(rng.choice(inq[5:45])), float(rng.normal())
            x = float(np.clip(s, -1, 1))
            ret[i:i + 2, j] += react * x / 2
            ret[i + 2:i + 61, j] += drift * x / 59
            rows.append({"event_id": f"{t}:{days[i]}", "doc_id": f"{t}-{y}{q}:EX-99.1", "ticker": t, "ts_et": dt.datetime.combine(days[i], dt.time(8)), "day0": days[i], "timing": "pre_market" if j % 2 else "after_hours",
                         "fiscal_period_end": dt.date(y, 3 * q + 1, 1) - dt.timedelta(days=1), "is_amendment": False, "is_prelim": False, "late_filing": False, "in_sp500": True, "role": "official", "cik": j})
            preds.append({"datetime": days[i], "instrument": t, "score": s})
    return pl.DataFrame(rows), labels_from_returns(days, tickers, ret, mkt), pl.DataFrame(preds), days
