"""两项时间戳校验（判定门 A）。

1. 时区：submissions 的 acceptanceDateTime（UTC）换成美东时间后，应当与申报索引页写的美东受理时间逐秒相同，
   也就是差值恰好等于当天的时区偏移（冬令时 5 小时、夏令时 4 小时）。索引页的时间在下载时已经存下，所以全部申报都核对；
   另按年份 × 冬夏令时分层抽 SAMPLE 份单独列出，对应计划里的 200 份。
   接口把美东时间标成 UTC 的少数几份由 filings/sources/edgar8k.py 的 correct_times 改正，这里单独计数；事件表用的时间再与索引页核对一次。
2. 事件日：[−1, +1] 三个交易日里，绝对超额收益（减 SPY）和成交量的峰值落在 d0 的比例。随机为 1/3，判定门要求前者不低于 65%。
   峰值系统性落在 −1 的公司，说明新闻稿在申报之前就已发出，写进 late_filers.csv，由 filings/events.py 标记 late_filing。
   这里只用三天内的绝对收益和成交量，不涉及文本信号和漂移，确认期的事件也可以做。
运行：make ts-check；名单有变化时再跑一次 make events。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, load_paths
from filings.align import to_et
from filings.events import main_sample
from filings.sources.edgar8k import correct_times

SAMPLE, SEED = 200, 0
LATE_MIN_EVENTS, LATE_MIN_SHARE = 8, 0.5         # 至少这么多个事件、绝对超额收益与成交量的峰值都有这么大比例落在 −1


# ---------------------------------------------------------------- 时区
def compare_times(index: pl.DataFrame, headers: pl.DataFrame) -> pl.DataFrame:
    """每份申报一行：ts_utc、ts_header_et、year、dst、gap_hours（UTC 减美东）、ok。"""
    et = to_et(pl.col("ts_utc")).dt.truncate("1s")
    return (index.select("accession", "ts_utc").join(headers.select("accession", "ts_header_et"), on="accession")
                 .filter(pl.col("ts_header_et").is_not_null())
                 .with_columns(pl.col("ts_header_et").dt.year().alias("year"), ((pl.col("ts_utc") - to_et(pl.col("ts_utc"))) == pl.duration(hours=4)).alias("dst"),
                               ((pl.col("ts_utc").dt.truncate("1s") - pl.col("ts_header_et")).dt.total_seconds() / 3600).alias("gap_hours"), (et == pl.col("ts_header_et")).alias("ok")))


def stratified(df: pl.DataFrame, n: int = SAMPLE, seed: int = SEED) -> pl.DataFrame:
    """按 year × dst 尽量平均地抽 n 份；某层不够时名额分给其他层。"""
    if len(df) <= n:
        return df
    ranked = df.sort("accession").sample(fraction=1.0, shuffle=True, seed=seed).with_columns(pl.int_range(pl.len()).over("year", "dst").alias("_k"))
    return ranked.sort("_k", "year", "dst").head(n).drop("_k").sort("accession")


# ---------------------------------------------------------------- 事件日
def daily_moves(prices_dir: Path, tickers: list[str]) -> pl.DataFrame:
    """(ticker, date, abs_ar, volume)：绝对超额收益与成交量。没有价格文件的代码跳过。"""
    def one(t: str) -> pl.DataFrame:
        return pl.read_csv(prices_dir / f"{t}.csv", columns=["date", "adj_close", "volume"], schema_overrides={"adj_close": pl.Float64, "volume": pl.Float64}, try_parse_dates=True).sort("date")
    spy = one("SPY").select("date", pl.col("adj_close").pct_change().alias("mkt"))
    out = [spy.join(one(t).with_columns(pl.col("adj_close").pct_change().alias("r")), on="date").select(
        pl.lit(t).alias("ticker"), "date", (pl.col("r") - pl.col("mkt")).abs().alias("abs_ar"), "volume") for t in tickers if (prices_dir / f"{t}.csv").exists()]
    return pl.concat(out) if out else pl.DataFrame(schema={"ticker": pl.Utf8, "date": pl.Date, "abs_ar": pl.Float64, "volume": pl.Float64})


def peaks(events: pl.DataFrame, moves: pl.DataFrame, cal: np.ndarray) -> pl.DataFrame:
    """每个三天数据齐全的事件一行：ar_peak、volume_peak ∈ {−1, 0, 1}。并列时取靠近 d0 之前的那天，不偏向 d0。"""
    days = pl.DataFrame({"date": cal.astype("datetime64[D]")}).with_columns(pl.col("date").cast(pl.Date), pl.int_range(pl.len()).alias("i"))
    m = moves.join(days, on="date").select("ticker", "i", "abs_ar", "volume")
    e = events.select("event_id", "ticker", "day0").join(days, left_on="day0", right_on="date")
    w = pl.concat([e.with_columns((pl.col("i") + k).alias("i"), pl.lit(k).alias("k")) for k in (-1, 0, 1)]).join(m, on=["ticker", "i"]).drop_nulls()
    full = w.filter(pl.len().over("event_id") == 3).sort("event_id", "k")
    return (full.group_by("event_id", "ticker", "day0", maintain_order=True)
                .agg(pl.col("k").get(pl.col("abs_ar").arg_max()).alias("ar_peak"), pl.col("k").get(pl.col("volume").arg_max()).alias("volume_peak")))


def late_filers(pk: pl.DataFrame, min_events: int = LATE_MIN_EVENTS, min_share: float = LATE_MIN_SHARE) -> pl.DataFrame:
    return (pk.group_by("ticker").agg(pl.len().alias("events"), (pl.col("ar_peak") == -1).mean().alias("ar_peak_before"), (pl.col("volume_peak") == -1).mean().alias("volume_peak_before"))
              .filter((pl.col("events") >= min_events) & (pl.col("ar_peak_before") >= min_share) & (pl.col("volume_peak_before") >= min_share)).sort("ticker"))


def event_times(events: pl.DataFrame, headers: pl.DataFrame) -> int:
    """事件表里受理时间与索引页不同的事件数。"""
    e = events.select("accession", pl.col("ts_et").dt.truncate("1s")).join(headers.select("accession", "ts_header_et"), on="accession")
    return int((e["ts_et"] != e["ts_header_et"]).sum())


def summary(times: pl.DataFrame, sample: pl.DataFrame, pk: pl.DataFrame, late: pl.DataFrame, n_events: int) -> dict:
    share = lambda c, k: round(float((pk[c] == k).mean()), 4) if len(pk) else None
    return {"filings_compared": len(times), "filings_mismatched": int((~times["ok"]).sum()), "mismatched_accessions": times.filter(~pl.col("ok"))["accession"].head(20).to_list(),
            "sample": len(sample), "sample_mismatched": int((~sample["ok"]).sum()), "sample_strata": sample.group_by("year", "dst").len().height, "seed": SEED,
            "events": n_events, "events_with_three_days": len(pk), "ar_peak": {str(k): share("ar_peak", k) for k in (-1, 0, 1)},
            "volume_peak": {str(k): share("volume_peak", k) for k in (-1, 0, 1)}, "late_filers": late["ticker"].to_list()}


def run(index: pl.DataFrame, headers: pl.DataFrame, events: pl.DataFrame, prices_dir: Path, cal: np.ndarray, res: Path) -> dict:
    raw = compare_times(index, headers)
    sample = stratified(raw)                                   # 抽样核对的是接口原样的时间
    times = compare_times(correct_times(index, headers), headers)
    main = main_sample(events)
    pk = peaks(main, daily_moves(prices_dir, sorted(main["ticker"].unique())), cal)
    late = late_filers(pk)
    out = summary(times, sample, pk, late, len(main)) | {"labelled_utc_by_mistake": raw.filter(pl.col("ts_utc").dt.truncate("1s") == pl.col("ts_header_et"))["accession"].to_list(),
                                                         "events_mismatched": event_times(events, headers)}
    res.mkdir(parents=True, exist_ok=True)
    late.write_csv(res / "late_filers.csv")
    (res / "ts_check.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    from filings.align import load_calendar_from_prices
    paths = load_paths()
    f, prices = paths["filings"], Path(paths["raw"]["prices_csv"])
    out = run(pl.read_parquet(f["index"]), pl.read_parquet(f["headers"]), pl.read_parquet(f["events"]), prices, load_calendar_from_prices(prices / "SPY.csv"), ROOT / paths["results"] / "edgar")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
