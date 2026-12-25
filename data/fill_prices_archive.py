"""用历史价格包补 yfinance 拿不到的退市股价格。

数据来源：价格包是 FNSPID 数据集（Hugging Face `Zihan1004/FNSPID`，CC BY-NC 4.0）附带的 `Stock_price/full_history.zip`，
2023 年末从 Yahoo 抓取，含当时的退市股；路径读 paths.raw.price_archive。这里只用它的价格，与 FNSPID 的新闻无关。

- 缺失名单 = 成分股全集（paths.raw.membership）中没有 `<ticker>.csv` 的代码；在 zip 的 `full_history/<name>.csv` 里按 ticker、'.'→'-'、去掉 '.' 找。
  不用别名：zip 里同一个文件可能拼接了先后使用同一代码的不同公司（见下），别名只会放大这个风险。
- 已知 zip 的坑：
  1. 不少文件是两次抓取拼接的（旧段止于 2020-07-02 或 2020-04-01），旧段没有按之后的拆股调整（AAPL 在 2020-07-02/07-06 之间有 4 倍断点）；
  2. 代码复用：FI.csv 前段是 Frank's International、后段才是 Fiserv（46 倍断点）；CTRA.csv 前段是 Contura Energy、后段才是 Coterra（5.5 倍）；
     PLL.csv 是 Piedmont Lithium 而不是成分股 Pall，ALTR.csv 是 Altair 而不是 Altera。
  对策：只保留该代码在成分股区间内（前推 LOOKBACK_DAYS 天供 Alpha158 回看、后推 LABEL_DAYS 天供标签）的行；
  拼接处（2020-07-02→07-06、2020-04-01→04-02）若 |log 收益| > 0.4，丢掉拼接前的全部行；末行离群值丢弃；
  "跳 ±40% 后下一天跳回"的乒乓错行把当天 OHLC 置 NaN。剩余 |日对数收益| > 0.4 的日子写进 _meta/price_archive_fill.json 供人工核对。
- LABEL_DAYS = 100：drift_2_60 要用到事件日之后第 60 个交易日的收盘价，约 90 个日历日。
- 转换成与 download_prices 相同的 schema：date, symbol, open, high, low, close, volume, adj_close, factor=adj_close/close，日期升序，裁到 paths.sample 的范围。
  价格包的 adj close 以 2023 年末为基准、yfinance 的以下载日为基准：同一只股票只用一个来源，factor 的常数差不影响收益率。
- 来源写进 `_meta/sources.json`（ticker -> SOURCE_TAG），之后重算覆盖率报告。
- 价格包止于 2023-12-28：2024 年以后仍在池、但价格提前中断或完全没有的股票写进 results/prices/price_gaps_since_2024.csv（只有退市后 yfinance 不再提供的才会这样）。
运行：python -m data.fill_prices_archive [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from common import ROOT, load_paths
from data.download_prices import coverage_report

SOURCE_TAG = "fnspid_full_history"         # 照实记录来源；与 v1 的 sources.json 用同一个值，E1 复制过来的文件能直接识别
LOOKBACK_DAYS, LABEL_DAYS = 120, 100
GAP_SINCE, GAP_TOLERANCE_DAYS = dt.date(2024, 1, 1), 7
STITCHES = [("2020-07-02", "2020-07-06"), ("2020-04-01", "2020-04-02")]


def candidates(ticker: str) -> list[str]:
    return list(dict.fromkeys([ticker, ticker.replace(".", "-"), ticker.replace(".", "")]))


def restrict_to_intervals(df: pd.DataFrame, intervals: list[tuple[str, str]],
                          lookback_days: int = LOOKBACK_DAYS, label_days: int = LABEL_DAYS) -> pd.DataFrame:
    """只保留落在任一成分股区间 [start - lookback, end + label] 内的行（防止同代码的其他公司数据混入）。"""
    d = pd.to_datetime(df["date"])
    keep = pd.Series(False, index=df.index)
    for s, e in intervals:
        keep |= (d >= pd.Timestamp(s) - pd.Timedelta(days=lookback_days)) & (d <= pd.Timestamp(e) + pd.Timedelta(days=label_days))
    return df[keep].reset_index(drop=True)


def drop_before_stitch(df: pd.DataFrame, max_abs_logret: float = 0.4) -> tuple[pd.DataFrame, str | None]:
    """两次抓取的拼接处若有断点，丢掉拼接前的全部行；返回 (df, 丢弃截止日期或 None)。"""
    dates = df["date"].to_list()
    for before, after in STITCHES:
        if before in dates and after in dates:
            i, j = dates.index(before), dates.index(after)
            r = abs(math.log(float(df["close"].iloc[j]) / float(df["close"].iloc[i])))
            if r > max_abs_logret:
                return df.iloc[j:].reset_index(drop=True), before
    return df, None


def trim_trailing_outlier(df: pd.DataFrame, max_abs_logret: float = 0.4) -> pd.DataFrame:
    """最后一行相对前一行 |log 收益| 过大时丢弃（抓取末尾的坏行）。"""
    if len(df) >= 2:
        r = abs(math.log(float(df["close"].iloc[-1]) / float(df["close"].iloc[-2])))
        if r > max_abs_logret:
            return df.iloc[:-1].reset_index(drop=True)
    return df


def repair_pingpong(df: pd.DataFrame, max_abs_logret: float = 0.4, tol: float = 0.1) -> tuple[pd.DataFrame, list[str]]:
    """抓取错误的典型形态：某天价格跳 ±40% 以上、下一天几乎原样跳回（两段对数收益之和 ≈ 0）。
    这不是真实行情（真实暴跌不会次日精确回补），把这一天的 OHLC 置为 NaN（成交量保留），返回被置空的日期。"""
    c = df["close"].astype(float).to_numpy()
    lr = np.diff(np.log(c))
    bad = [i + 1 for i in range(len(lr) - 1)
           if abs(lr[i]) > max_abs_logret and abs(lr[i + 1]) > max_abs_logret and abs(lr[i] + lr[i + 1]) < tol]
    if bad:
        df = df.copy()
        df.loc[df.index[bad], ["open", "high", "low", "close", "adj_close"]] = np.nan
    return df, [df["date"].iloc[i] for i in bad]


def extreme_moves(df: pd.DataFrame, max_abs_logret: float = 0.4) -> list[tuple[str, float]]:
    c = df["close"].astype(float).to_numpy()
    c = c[~np.isnan(c)]; dates = df["date"][df["close"].notna()].to_list()
    lr = np.diff(np.log(c))
    return [(dates[i + 1], round(float(np.exp(lr[i])), 3)) for i in np.where(np.abs(lr) > max_abs_logret)[0]]


def convert_archive(df: pd.DataFrame, symbol: str, start: str, end: str) -> pd.DataFrame:
    df = df.rename(columns={c: c.strip().lower() for c in df.columns}).rename(columns={"adj close": "adj_close"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[(df["date"] >= start) & (df["date"] <= end)].dropna(subset=["close"]).drop_duplicates("date").sort_values("date")
    df.insert(1, "symbol", symbol)
    df["factor"] = df["adj_close"] / df["close"]
    return df[["date", "symbol", "open", "high", "low", "close", "volume", "adj_close", "factor"]].reset_index(drop=True)


def price_gaps(intervals: list[tuple[str, dt.date, dt.date]], last_price: dict[str, dt.date], as_of: dt.date,
               since: dt.date = GAP_SINCE, tolerance_days: int = GAP_TOLERANCE_DAYS) -> list[dict]:
    """since 之后仍在池、但价格提前中断或完全没有的成分股区间。as_of 是价格应当覆盖到的日期；缺口不超过 tolerance_days 天的忽略。"""
    out = []
    for ticker, start, end in intervals:
        need_to = min(end, as_of)
        last = last_price.get(ticker)
        missing_from = max(start, since) if last is None else max(start, since, last + dt.timedelta(days=1))
        days = (need_to - missing_from).days + 1
        if days > tolerance_days:
            out.append({"ticker": ticker, "member_start": start, "member_end": end, "last_price": last, "missing_from": missing_from,
                        "missing_to": need_to, "missing_days": days})
    return sorted(out, key=lambda r: (-r["missing_days"], r["ticker"]))


def last_price_dates(prices: Path) -> dict[str, dt.date]:
    out = {}
    for p in prices.glob("*.csv"):
        d = pl.read_csv(p, columns=["date"])["date"]
        if len(d):
            out[p.stem] = dt.date.fromisoformat(d.max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh-archive", action="store_true", help="重写 _meta/sources.json 里来源为价格包的 CSV（修复规则变了时用；会覆盖已有文件，先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    prices = Path(paths["raw"]["prices_csv"])
    start, end = paths["sample"]["prices_start"], paths["sample"]["prices_end"] or dt.date.today().isoformat()
    membership = Path(paths["raw"]["membership"])
    mem = pl.read_parquet(membership)
    sources_path = prices / "_meta" / "sources.json"
    sources = json.loads(sources_path.read_text()) if sources_path.exists() else {}
    have = {p.stem for p in prices.glob("*.csv")}
    if args.refresh_archive:
        have -= {t for t, src in sources.items() if src == SOURCE_TAG}
    missing = sorted(set(mem["ticker"]) - have)
    z = zipfile.ZipFile(paths["raw"]["price_archive"])
    names = {n.split("/")[-1][:-4]: n for n in z.namelist() if n.startswith("full_history/") and n.endswith(".csv")}
    print(f"zip has {len(names)} tickers; {len(missing)} missing in {prices}")
    filled, unmatched = {}, []
    for t in missing:
        hit = next((c for c in candidates(t) if c in names), None)
        if hit is None:
            unmatched.append(t); continue
        df = convert_archive(pd.read_csv(io.BytesIO(z.read(names[hit]))), t, start, end)
        df, cut = drop_before_stitch(df)
        iv = [(str(a), str(b)) for a, b in mem.filter(pl.col("ticker") == t).select("start", "end").rows()]
        df = trim_trailing_outlier(restrict_to_intervals(df, iv))
        if len(df) < 20:
            unmatched.append(t); continue
        df, repaired = repair_pingpong(df)
        filled[t] = {"zip_name": hit, "rows": len(df), "first": df["date"].iloc[0], "last": df["date"].iloc[-1],
                     "dropped_before_stitch": cut, "pingpong_blanked": repaired, "extreme_moves": extreme_moves(df)}
        if not args.dry_run:
            df.to_csv(prices / f"{t}.csv", index=False)
            sources[t] = SOURCE_TAG
    print(f"matched {len(filled)}, unmatched {len(unmatched)}: {unmatched}")
    if args.dry_run:
        print(json.dumps(filled, indent=1)[:3000]); return
    if args.refresh_archive:
        for t in [t for t, src in sources.items() if src == SOURCE_TAG and t not in filled]:
            (prices / f"{t}.csv").unlink(missing_ok=True); sources.pop(t)
    sources_path.parent.mkdir(exist_ok=True)
    sources_path.write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")
    (prices / "_meta" / "price_archive_fill.json").write_text(json.dumps({"filled": filled, "unmatched": unmatched}, indent=2) + "\n")
    res = ROOT / paths["results"] / "prices"
    coverage_report(prices, membership, res)
    last = last_price_dates(prices)
    as_of = last.get("SPY") or dt.date.fromisoformat(end)          # 以 SPY 的最后一个交易日为准，周末和假日不算缺口
    gaps = price_gaps(list(mem.select("ticker", "start", "end").iter_rows()), last, as_of)
    cols = {"ticker": pl.Utf8, "member_start": pl.Date, "member_end": pl.Date, "last_price": pl.Date, "missing_from": pl.Date, "missing_to": pl.Date, "missing_days": pl.Int64}
    pl.DataFrame(gaps, schema=cols).write_csv(res / "price_gaps_since_2024.csv")
    print(f"price gaps since {GAP_SINCE}: {len(gaps)} membership intervals: {[g['ticker'] for g in gaps]}")


if __name__ == "__main__":
    main()
