"""每个事件的单边交易成本（docs/plan.md 16.6 节）→ paths.round2.costs：event_id、spread_bp、floor_bp、cost_bp。

单边成本 = max(下限, 价差 ÷ 2)。价差用 bidask 包的 EDGE 估计量（Ardia、Guidotti、Kroencke 2024），只用公告前 63 个交易日（d0−63 到 d0−1）的开高低收。
下限（假设值）：标普 500 为 3 个基点，中小盘市值较大一半 5 个、较小一半 10 个；没有市值的按 10 个。
估计不出价差时用下限，个数写进报告。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from data.panel import Panel, load_panel, row_before
from data.quarters import quarter_expr, write

COSTS = {"event_id": pl.Utf8, "spread_bp": pl.Float64, "floor_bp": pl.Float64, "cost_bp": pl.Float64}
MIN_OBS = 40


def spread_bp(panel: Panel, j: int, i0: int, days: int = r2c.SPREAD_DAYS) -> float:
    """第 j 只股票在第 i0 行（事件日）之前 days 个交易日的价差，基点；有效天数不足时为 NaN。"""
    from bidask import edge
    x = [panel[c][max(i0 - days, 0):i0, j] for c in ("open", "high", "low", "close")]
    ok = np.all([np.isfinite(v) & (v > 0) for v in x], axis=0)
    return float(edge(*(v[ok] for v in x))) * 1e4 if ok.sum() >= MIN_OBS else np.nan


def floors(events: pl.DataFrame, quarters: pl.DataFrame, sp500: bool) -> np.ndarray:
    if sp500:
        return np.full(len(events), r2c.FLOOR_SP500)
    larger = events.with_columns(quarter_expr("day0").alias("quarter")).join(quarters.select("quarter", "ticker", "larger_half"), on=["quarter", "ticker"], how="left", maintain_order="left")["larger_half"]
    return np.where(larger.fill_null(False).to_numpy(), r2c.FLOOR_LARGER, r2c.FLOOR_SMALLER)


def event_costs(events: pl.DataFrame, panel: Panel, quarters: pl.DataFrame, sp500: bool) -> pl.DataFrame:
    col, floor = panel.index, floors(events, quarters, sp500)
    s = np.array([spread_bp(panel, col[t], row_before(panel.days, d) + 1) if t in col else np.nan for t, d in events.select("ticker", "day0").iter_rows()], dtype=float)
    cost = np.where(np.isfinite(s), np.maximum(floor, s / 2), floor)
    return pl.DataFrame({"event_id": events["event_id"], "spread_bp": s, "floor_bp": floor, "cost_bp": cost}, schema=COSTS).with_columns(pl.col("spread_bp").fill_nan(None))


def report_md(events: pl.DataFrame, costs: pl.DataFrame, quarters: pl.DataFrame, name: str) -> str:
    d = (events.with_columns(quarter_expr("day0").alias("quarter")).join(costs, on="event_id").join(quarters.select("quarter", "ticker", "size_tercile"), on=["quarter", "ticker"], how="left"))
    g = d.group_by(pl.col("day0").dt.year().alias("year"), "size_tercile").agg(pl.len().alias("n"), pl.col("spread_bp").median().alias("spread"), pl.col("cost_bp").median().alias("median"), pl.col("cost_bp").mean().alias("mean"),
                                                                              (pl.col("cost_bp") == pl.col("floor_bp")).mean().alias("at_floor")).sort("year", "size_tercile", nulls_last=True)
    md = [f"## {name}", "", f"事件 {len(d):,} 个；估计不出价差、直接用下限的 {costs['spread_bp'].null_count()} 个。单位：基点，单边。", "",
          "| 年 | 市值组 | 事件 | 价差中位数 | 成本中位数 | 成本均值 | 取下限的比例 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    label = {0: "小", 1: "中", 2: "大", None: "未知"}
    f = lambda x: "" if x is None else f"{x:.1f}"
    return "\n".join(md + [f"| {r['year']} | {label[r['size_tercile']]} | {r['n']} | {f(r['spread'])} | {f(r['median'])} | {f(r['mean'])} | {r['at_floor']:.0%} |" for r in g.iter_rows(named=True)]) + "\n"


def main() -> None:
    from filings.events import main_sample
    paths = load_paths()
    events = main_sample(pl.read_parquet(paths["filings"]["events"]))
    quarters = pl.read_parquet(paths["round2"]["quarters"])
    panel = load_panel(Path(paths["raw"]["prices_csv"]), sorted(set(events["ticker"])), ("open", "high", "low", "close"))
    costs = event_costs(events, panel, quarters, paths["dataset"] == r2c.SP500)
    write(costs, COSTS, Path(paths["round2"]["costs"]))
    res = ROOT / paths["round2"]["results"]; res.mkdir(parents=True, exist_ok=True)
    md = report_md(events, costs, quarters, paths["dataset"])
    (res / f"cost_{paths['dataset']}.md").write_text("# 交易成本估计\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
