"""docs.parquet → events.parquet（接口文件 1）。规则在 configs/event_rules.yaml，只用受理时间、标题和正文，不看收益。

  1. 每份申报取主文档；受理时间（美东）→ 事件日 day0（filings/align.py）；日历之外的剔除并计数。
  2. 时段：受理日当天归当日且早于 9:30 为盘前，9:30–16:00 为盘中，其余（16:00 起、周末、节假日）为盘后。
  3. 合并：同一公司的 8-K，事件日相差不超过 merge_days 个交易日的归成一个事件，取最早的一份。
  4. 8-K/A 只标记 is_amendment，不参加合并，不占正式稿的位置；与原稿同一事件日时不单列。
  5. 财季：事件日之前最近的一个 10-Q / 10-K 期末日（申报历史里的 reportDate）。
  6. role：official（该财季第一份正式业绩稿）、prelim（预告或月度数据）、other（不是业绩稿，如重述附表）、repeat（该财季已有正式稿）。
     is_prelim = role 不是 official。判断只用这份申报和同一财季更早的申报，所以在公告当时就能做出同样的判断。
  7. in_sp500 按 day0；late_filing 取自时间戳校验的名单（results/edgar/late_filers.csv，有则用）。
运行：make events（要先有 docs.parquet、SPY 价格）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from common import load_paths
from filings.align import event_days, load_calendar_from_prices, to_et
from filings.parse_exhibit import is_headline
from filings.schema import EVENTS, check_schema

ROOT = Path(__file__).resolve().parents[1]
OPEN = dt.time(9, 30)
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


@dataclass(frozen=True)
class Rules:
    merge_days: int
    max_period_lag_days: int
    body_head_chars: int
    prelim_title: re.Pattern
    official_lead: re.Pattern
    prelim_title_weak: re.Pattern
    official_title: re.Pattern
    official_period_title: re.Pattern
    official_body: re.Pattern
    not_official_body: re.Pattern


def load_rules(path: Path = ROOT / "configs" / "event_rules.yaml") -> Rules:
    c = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Rules(**{k: v if isinstance(v, int) else re.compile("|".join(f"(?:{p})" for p in ([v] if isinstance(v, str) else v)), re.I | re.S) for k, v in c.items()})


def add_in_sp500(df: pl.DataFrame, membership: pl.DataFrame, key: str = "event_id", day_col: str = "day0") -> pl.DataFrame:
    """in_sp500：day_col 落在该 ticker 的任一成分股区间内（区间含两端）。key 必须唯一；不改变行序。"""
    hit = (df.select(key, "ticker", day_col).join(membership.select("ticker", "start", "end"), on="ticker", how="inner")
             .filter((pl.col(day_col) >= pl.col("start")) & (pl.col(day_col) <= pl.col("end")))
             .select(key).unique().with_columns(pl.lit(True).alias("in_sp500")))
    return df.join(hit, on=key, how="left", maintain_order="left").with_columns(pl.col("in_sp500").fill_null(False))


def timing(ts_et: dt.datetime, day0: dt.date) -> str:
    if ts_et.date() != day0:
        return "after_hours"
    return "pre_market" if ts_et.time() < OPEN else "intraday"


def merge(days: list[int], window: int) -> list[bool]:
    """days：同一公司各申报事件日的交易日序号，按受理时间排好。返回是否保留；窗口从每个事件的第一份算起，不连锁。"""
    keep, anchor = [], None
    for d in days:
        first = anchor is None or d - anchor > window
        keep.append(first)
        anchor = d if first else anchor
    return keep


def content_role(title: str, body: str, period_end: dt.date | None, rules: Rules) -> str:
    """只看这份申报自己：official、prelim 或 other。"""
    month = MONTHS[period_end.month - 1] if period_end else None
    # 按月公布业绩的公司（Progressive）：季末那个月的 "Reports March Results" 就是季报
    quarter_month = month is not None and re.search(rf"\b{month}\b.{{0,12}}\b(results|earnings)\b", title, re.I) is not None
    head = body[: rules.body_head_chars]
    if rules.prelim_title.search(title):
        return "prelim"
    if rules.official_lead.search(head):
        return "official"
    if rules.prelim_title_weak.search(title) and not quarter_month:
        return "prelim"
    if (is_headline(title) and rules.official_title.search(title)) or rules.official_period_title.search(title):
        return "official"
    return "official" if rules.official_body.search(head) and not rules.not_official_body.search(head) else "other"


def fiscal_period(day: dt.date, ends: list[dt.date], max_lag: int) -> dt.date | None:
    past = [e for e in ends if e < day]
    return past[-1] if past and (day - past[-1]).days <= max_lag else None


def build_events(docs: pl.DataFrame, periods: pl.DataFrame, membership: pl.DataFrame, cal: np.ndarray, rules: Rules, late: set[str] = frozenset()) -> tuple[pl.DataFrame, dict]:
    """periods：(cik, period_end)。返回 (events, 计数)；events 在 EVENTS 之后另带 role、cik、accession、merged（并入的申报数）。"""
    d = docs.filter(pl.col("is_main")).with_columns(to_et(pl.col("ts_utc")).alias("ts_et"))
    d = d.with_columns(pl.Series("day0", event_days(d["ts_et"].to_numpy(), cal)).cast(pl.Date)).sort("cik", "ts_et", "accession")
    stats = {"filings": len(d), "outside_calendar": int(d["day0"].null_count())}
    d = d.filter(pl.col("day0").is_not_null())
    ends = {k[0]: sorted(set(g["period_end"])) for k, g in periods.group_by("cik")}
    pos = {day: i for i, day in enumerate(cal.astype("datetime64[D]").astype(object))}

    rows: list[dict] = []
    absorbed = {"official": 0, "into_other_role": 0}
    for (cik,), g in d.group_by("cik", maintain_order=True):
        rs = list(g.iter_rows(named=True))
        for r in rs:
            r["fiscal_period_end"] = fiscal_period(r["day0"], ends.get(cik, []), rules.max_period_lag_days)
            r["is_amendment"], r["merged"] = r["form"].endswith("/A"), 0
            r["role"] = content_role(r["title"], r["body"], r["fiscal_period_end"], rules)
        first = [r for r in rs if not r["is_amendment"]]
        events, seen = [], set()
        for r, keep in zip(first, merge([pos[r["day0"]] for r in first], rules.merge_days)):
            if not keep:
                events[-1]["merged"] += 1
                if r["role"] == "official":
                    absorbed["official"] += 1
                    absorbed["into_other_role"] += events[-1]["role"] in ("prelim", "other")
                continue
            if r["role"] == "official" and r["fiscal_period_end"] is not None:
                if r["fiscal_period_end"] in seen:
                    r["role"] = "repeat"
                seen.add(r["fiscal_period_end"])
            events.append(r)
        taken = {(r["ticker"], r["day0"]) for r in events}
        for r in rs:
            if r["is_amendment"] and (r["ticker"], r["day0"]) not in taken:
                taken.add((r["ticker"], r["day0"])); events.append(r)
        rows += events

    cols = {"doc_id": pl.Utf8, "ticker": pl.Utf8, "ts_et": pl.Datetime("us"), "day0": pl.Date, "fiscal_period_end": pl.Date, "is_amendment": pl.Boolean, "role": pl.Utf8,
            "cik": pl.Int64, "accession": pl.Utf8, "merged": pl.Int32}
    e = pl.DataFrame([{c: r[c] for c in cols} for r in rows], schema=cols)
    e = e.with_columns(pl.concat_str([pl.col("ticker"), pl.lit(":"), pl.col("day0").dt.to_string("%Y-%m-%d")]).alias("event_id"),
                       pl.Series("timing", [timing(a, b) for a, b in zip(e["ts_et"], e["day0"])], dtype=pl.Utf8),
                       (pl.col("role") != "official").alias("is_prelim"), pl.col("ticker").is_in(sorted(late)).alias("late_filing"))
    e = add_in_sp500(e, membership).select([*EVENTS, "role", "cik", "accession", "merged"]).sort("day0", "ticker")
    assert e["event_id"].is_unique().all(), "duplicate event_id: " + ", ".join(e.filter(pl.col("event_id").is_duplicated())["event_id"].head(5))
    check_schema(e, EVENTS, "events")
    check_point_in_time(e, docs, cal)
    stats |= {"events": len(e), "merged_filings": int(e["merged"].sum()), "official_filings_merged_away": absorbed["official"],
              "official_lost_to_other_role": absorbed["into_other_role"], "amendments": int(e["is_amendment"].sum()), "without_fiscal_period": int(e["fiscal_period_end"].null_count()),
              "roles": dict(e.filter(~pl.col("is_amendment")).group_by("role").len().sort("role").iter_rows()), "in_sp500": int(e["in_sp500"].sum()), "main_sample": len(main_sample(e))}
    return e, stats


class LeakError(ValueError):
    """某个事件用到了公告当时还拿不到的内容。"""


def check_point_in_time(events: pl.DataFrame, docs: pl.DataFrame, cal: np.ndarray) -> int:
    """泄漏断言：每个事件的文档受理于 day0 当天 16:00（美东）之前，并且不早于上一交易日 16:00。
    直接拿受理时间和收盘时刻比较，不经过 filings/align.py，所以那边写错时这里会报出来。docs：doc_id、ts_utc、form、is_main。返回核对的事件数。"""
    d = events.select("event_id", "doc_id", "ts_et", "day0", "is_amendment").join(docs.select("doc_id", "ts_utc", "form", "is_main"), on="doc_id", how="left", maintain_order="left")
    days = cal.astype("datetime64[D]"); day0 = d["day0"].to_numpy().astype("datetime64[D]")
    i = np.searchsorted(days, day0); found = np.minimum(i, len(days) - 1); prev = days[np.maximum(found - 1, 0)]
    close = pl.duration(hours=16)
    d = d.with_columns(to_et(pl.col("ts_utc")).alias("_et"), pl.when(pl.Series(found > 0)).then(pl.Series(prev).cast(pl.Date)).alias("_prev"), pl.Series("_trading", days[found] == day0))
    problems = {"has no document": pl.col("ts_utc").is_null(), "does not use the main document": ~pl.col("is_main"), "day0 is not a trading day": ~pl.col("_trading"),
                "ts_et differs from the acceptance time": pl.col("_et") != pl.col("ts_et"), "was accepted at or after 16:00 ET on day0": pl.col("_et") >= pl.col("day0").cast(pl.Datetime("us")) + close,
                "was accepted before the previous close": pl.col("_et") < pl.col("_prev").cast(pl.Datetime("us")) + close, "is_amendment differs from the form": pl.col("is_amendment") != pl.col("form").str.ends_with("/A")}
    for what, bad in problems.items():
        b = d.filter(bad)["event_id"].to_list()
        if b:
            raise LeakError(f"{len(b)} of {len(d)} events: {what}, e.g. {b[:3]}")
    return len(d)


def main_sample(events: pl.DataFrame) -> pl.DataFrame:
    """主样本：在池、不是修订稿、是该财季第一份正式业绩稿。"""
    return events.filter(pl.col("in_sp500") & ~pl.col("is_amendment") & ~pl.col("is_prelim"))


def load_late(path: Path) -> set[str]:
    return set(pl.read_csv(path, schema_overrides={"ticker": pl.Utf8})["ticker"]) if path.exists() else set()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true", help="重建已有的 events.parquet（先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    out = Path(paths["filings"]["events"])
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists; pass --overwrite to rebuild it (ask the user first)")
    events, stats = build_events(pl.read_parquet(paths["filings"]["docs"]), pl.read_parquet(paths["filings"]["periods"]), pl.read_parquet(paths["raw"]["membership"]),
                                 load_calendar_from_prices(Path(paths["raw"]["prices_csv"]) / "SPY.csv"), load_rules(), load_late(ROOT / paths["results"] / "edgar" / "late_filers.csv"))
    tmp = out.with_suffix(".tmp")
    events.write_parquet(tmp); tmp.replace(out)
    out.with_name("events_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
