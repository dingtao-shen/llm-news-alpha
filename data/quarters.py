"""逐季度的成分与分组（paths.round2.quarters）和公司信息（paths.round2.companies），两类股票池同一格式。

每行是一只股票在一个日历季度里的状态，数值全部取自季度第一天之前的最后一个交易日（as_of），季度内不变：
  quarter, end      季度的第一天、最后一天
  ticker, cik
  as_of
  at_start          季度第一天已在池；只有这些行参与分组断点和基准。季度中途加入标普 500 的股票为 False
  price             当时实际成交的收盘价
  mcap, adv20, turnover, vol63     市值、20 日平均成交额、成交额 ÷ 市值、63 日波动率
  size_tercile      0 小、1 中、2 大；larger_half 市值在中位数以上。没有市值时为空
  industry, sic     12 个行业组（common/industry.py）
标普 500 的表由本模块生成（make quarters-sp500）；中小盘的由 data/universe_smid.py 用同一个函数生成。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from common import load_paths
from common.industry import industry
from data.download_prices import load_aliases, to_yf
from data.panel import Panel, align, load_panel, rolling_vol, row_before, unadjusted
from filings.schema import check_schema
from filings.submissions import Read, open_reader

QUARTERS = {"quarter": pl.Date, "end": pl.Date, "ticker": pl.Utf8, "cik": pl.Int64, "as_of": pl.Date, "at_start": pl.Boolean, "price": pl.Float64, "mcap": pl.Float64, "adv20": pl.Float64,
            "turnover": pl.Float64, "vol63": pl.Float64, "size_tercile": pl.Int8, "larger_half": pl.Boolean, "industry": pl.Utf8, "sic": pl.Int64}
COMPANIES = {"cik": pl.Int64, "name": pl.Utf8, "sic": pl.Int64, "industry": pl.Utf8}
FIRST = dt.date(2015, 1, 1)
DAY = dt.timedelta(days=1)


def quarter_of(day: dt.date) -> dt.date:
    return dt.date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def next_quarter(q: dt.date) -> dt.date:
    return dt.date(q.year + (q.month == 10), 1 if q.month == 10 else q.month + 3, 1)


def quarter_expr(col: str) -> pl.Expr:
    return pl.col(col).dt.truncate("1q")


def quarter_starts(days: np.ndarray, first: dt.date = FIRST) -> list[dt.date]:
    """日历覆盖到的每个季度；季度第一天之前至少要有一个交易日。"""
    q, last, out = quarter_of(first), days[-1].astype(dt.date), []
    while q <= last:
        if row_before(days, q) >= 0:
            out.append(q)
        q = next_quarter(q)
    return out


def companies(read: Read, ciks: list[int]) -> pl.DataFrame:
    rows = []
    for c in ciks:
        raw = read(f"CIK{c:010d}.json")
        head = json.loads(raw) if raw is not None else {}
        sic = int(head["sic"]) if str(head.get("sic") or "").isdigit() else None
        rows.append((c, head.get("name"), sic, industry(sic)))
    return pl.DataFrame(rows, schema=COMPANIES, orient="row")


def daily_stats(panel: Panel, market_cap: pl.DataFrame, splits: pd.DataFrame, symbols: list[str]) -> dict[str, np.ndarray]:
    """面板上每一天的状态，都只用到当天为止的数据。panel 需要 close、adj_close。"""
    mcap, adv = (align(market_cap, c, panel.days, panel.tickers) for c in ("mcap", "adv20"))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"price": unadjusted(panel["close"], panel.days, symbols, splits), "mcap": mcap, "adv20": adv, "turnover": adv / mcap, "vol63": rolling_vol(panel["adj_close"])}


def quarter_rows(q: dt.date, members: list[tuple[str, int | None, bool]], stats: dict[str, np.ndarray], panel: Panel, sic: dict[int, int | None]) -> pl.DataFrame:
    """members：(ticker, cik, at_start)。断点只用 at_start 的股票。"""
    i, col = row_before(panel.days, q), panel.index
    j = np.array([col[t] for t, _, _ in members], dtype=int)
    v = {k: stats[k][i, j] if len(j) else np.empty(0) for k in ("price", "mcap", "adv20", "turnover", "vol63")}
    start = np.array([s for _, _, s in members], dtype=bool); known = np.isfinite(v["mcap"])
    base = v["mcap"][start & known]
    tercile, half = np.full(len(j), None, dtype=object), np.full(len(j), None, dtype=object)
    if len(base):
        cuts = np.quantile(base, [1 / 3, 2 / 3])
        tercile[known], half[known] = np.searchsorted(cuts, v["mcap"][known], side="left"), v["mcap"][known] >= np.median(base)
    sics = [sic.get(c) for _, c, _ in members]
    return pl.DataFrame({"quarter": [q] * len(j), "end": [next_quarter(q) - DAY] * len(j), "ticker": [t for t, _, _ in members], "cik": [c for _, c, _ in members],
                         "as_of": [panel.days[i].astype(dt.date)] * len(j), "at_start": start.tolist(), **{k: x.tolist() for k, x in v.items()},
                         "size_tercile": [None if x is None else int(x) for x in tercile], "larger_half": [None if x is None else bool(x) for x in half],
                         "industry": [industry(s) for s in sics], "sic": sics}, schema=QUARTERS).with_columns(pl.col(pl.Float64).fill_nan(None))


def membership_quarters(cik_map: pl.DataFrame, starts: list[dt.date]) -> dict[dt.date, list[tuple[str, int | None, bool]]]:
    """标普 500：季度内任何一天在池的股票。同一只股票在季度内有几段时取最早的一段。"""
    rows = cik_map.sort("ticker", "start").select("ticker", "start", "end", "cik").rows()
    out = {}
    for q in starts:
        seen: dict[str, tuple[str, int | None, bool]] = {}
        for t, a, b, c in rows:
            if a < next_quarter(q) and b >= q and t not in seen:
                seen[t] = (t, c, a <= q)
        out[q] = list(seen.values())
    return out


def write(df: pl.DataFrame, schema: dict, out: Path, overwrite: bool = False) -> None:
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} already exists; not overwriting it")
    check_schema(df, schema, out.stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); df.write_parquet(tmp, compression="zstd"); tmp.replace(out)


def load_splits(prices: Path, sec_dir: Path) -> pd.DataFrame:
    """付费价格自带的拆股表优先；否则用 data/market_cap.py 缓存的 yfinance 拆股事件（取最新一份）。"""
    own = prices / "_meta" / "splits.csv"
    files = [own] if own.exists() else sorted(sec_dir.glob("splits_yfinance_*.csv"))
    if not files:
        raise SystemExit(f"no split events in {prices} or {sec_dir}; run the market cap step first")
    return pd.read_csv(files[-1], parse_dates=["date"])


def main() -> None:
    """标普 500 的公司信息与季度表。"""
    paths = load_paths()
    r2, prices = paths["round2"], Path(paths["raw"]["prices_csv"])
    cik_map = pl.read_parquet(paths["cik_map"])
    from filings.edgar_client import EdgarClient
    comp = companies(open_reader(EdgarClient(), Path(paths["raw"]["edgar"])), sorted(cik_map["cik"].drop_nulls().unique().to_list()))
    tickers = sorted(set(cik_map["ticker"]))
    panel = load_panel(prices, tickers, ("close", "adj_close"))
    aliases = load_aliases()
    stats = daily_stats(panel, pl.read_parquet(paths["market_cap"]), load_splits(prices, Path(paths["sec_dir"])), [to_yf(t, aliases) for t in tickers])
    members = membership_quarters(cik_map, quarter_starts(panel.days))
    sic = dict(comp.select("cik", "sic").iter_rows())
    table = pl.concat([quarter_rows(q, m, stats, panel, sic) for q, m in members.items()])
    write(comp, COMPANIES, Path(r2["companies"])); write(table, QUARTERS, Path(r2["quarters"]))
    print(f"{r2['quarters']}: {len(table):,} stock-quarters, {table['quarter'].n_unique()} quarters, mcap for {table['mcap'].is_not_null().mean():.1%}, SIC for {table['sic'].is_not_null().mean():.1%}")


if __name__ == "__main__":
    main()
