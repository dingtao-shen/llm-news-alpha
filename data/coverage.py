"""数据底座的覆盖率：以成分股-交易日为分母，逐年统计有价格、有市值的比例（docs/plan.md E1 的验收项）。

交易日取 SPY 的日期。价格看当天的 close，市值看 paths.market_cap 里当天的 mcap（adv20 代理不算）。
产出：results/prices/member_day_coverage.md、.csv。运行：make data-coverage（在 make prices-fill 与 make market-cap 之后）。
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from common import ROOT, load_paths


def member_days(membership: pl.DataFrame, days: pl.Series) -> pl.DataFrame:
    """成分股区间 × 交易日 → (ticker, date)。"""
    cal = pl.DataFrame({"date": days}).sort("date")
    return (membership.select("ticker", "start", "end").join(cal, how="cross")
            .filter(pl.col("date").is_between("start", "end")).select("ticker", "date").unique().sort("ticker", "date"))


def by_year(md: pl.DataFrame, prices: pl.DataFrame, mcap: pl.DataFrame) -> pl.DataFrame:
    """prices: ticker, date（有收盘价的日子）；mcap: ticker, date（有市值的日子）。"""
    j = (md.join(prices.select("ticker", "date").unique().with_columns(pl.lit(True).alias("p")), on=["ticker", "date"], how="left")
         .join(mcap.select("ticker", "date").unique().with_columns(pl.lit(True).alias("m")), on=["ticker", "date"], how="left")
         .with_columns(pl.col("p", "m").fill_null(False)))
    return (j.group_by(pl.col("date").dt.year().alias("year"))
            .agg(pl.len().alias("member_days"), pl.col("p").mean().alias("price"), (pl.col("p") & pl.col("m")).mean().alias("mcap"),
                 pl.col("ticker").filter(~pl.col("p")).n_unique().alias("tickers_missing_price")).sort("year"))


def read_prices(folder: Path, tickers: set[str]) -> pl.DataFrame:
    fs = [folder / f"{t}.csv" for t in sorted(tickers) if (folder / f"{t}.csv").exists()]
    return pl.concat([pl.read_csv(f, columns=["date", "close"], schema_overrides={"date": pl.Date, "close": pl.Float64}).drop_nulls()
                      .select(pl.lit(f.stem).alias("ticker"), "date") for f in fs])


def main() -> None:
    paths = load_paths()
    folder, mem = Path(paths["raw"]["prices_csv"]), pl.read_parquet(paths["raw"]["membership"])
    days = pl.read_csv(folder / "SPY.csv", columns=["date"], schema_overrides={"date": pl.Date})["date"]
    mc = pl.scan_parquet(paths["market_cap"]).filter(pl.col("mcap").is_not_null()).select(pl.col("instrument").alias("ticker"), pl.col("datetime").alias("date")).collect()
    t = by_year(member_days(mem, days), read_prices(folder, set(mem["ticker"])), mc)
    res = ROOT / paths["results"] / "prices"; res.mkdir(parents=True, exist_ok=True)
    t.write_csv(res / "member_day_coverage.csv", float_precision=4)
    md = [f"# 价格与市值覆盖（成分股-交易日，截至 {days.max()}）", "",
          "缺的主要是被收购或退市、Yahoo 已不提供历史的公司。它们不是随机缺失：结果会带幸存者偏差。", "",
          "| 年 | 成分股-日 | 有价格 | 有市值 | 当年缺过价格的股票 |", "| --- | ---: | ---: | ---: | ---: |"]
    md += [f"| {r['year']} | {r['member_days']:,} | {r['price']:.1%} | {r['mcap']:.1%} | {r['tickers_missing_price']} |" for r in t.to_dicts()]
    (res / "member_day_coverage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
