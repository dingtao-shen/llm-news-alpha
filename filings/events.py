"""docs.parquet → events.parquet（接口文件 1）。事件日、合并、业绩预告与修订稿的标记在 C3 实现（docs/plan.md 第 7 节）；
这里先保留从 v1 沿用的成分股判断。"""
from __future__ import annotations

import polars as pl


def add_in_sp500(df: pl.DataFrame, membership: pl.DataFrame, key: str = "event_id", day_col: str = "day0") -> pl.DataFrame:
    """in_sp500：day_col 落在该 ticker 的任一成分股区间内（区间含两端）。key 必须唯一；不改变行序。"""
    hit = (df.select(key, "ticker", day_col).join(membership.select("ticker", "start", "end"), on="ticker", how="inner")
             .filter((pl.col(day_col) >= pl.col("start")) & (pl.col(day_col) <= pl.col("end")))
             .select(key).unique().with_columns(pl.lit(True).alias("in_sp500")))
    return df.join(hit, on=key, how="left", maintain_order="left").with_columns(pl.col("in_sp500").fill_null(False))
