"""docs.parquet → events.parquet（接口文件 1）。规则在 configs/event_rules.yaml，只用受理时间、标题、正文和财务表格的大小，不看收益。

  1. 每份申报取主文档；受理时间（美东）→ 事件日 day0（filings/align.py）；日历之外的剔除并计数。
  2. 时段：受理日当天归当日且早于 9:30 为盘前，9:30–16:00 为盘中，其余（16:00 起、周末、节假日）为盘后。
  3. 合并：同一公司的 8-K，事件日相差不超过 merge_days 个交易日的归成一个事件，取最早的一份。
     正式稿不并进更早的非正式稿（业绩发布前一两天换 CEO、出售业务的 8-K）：同一事件日时取代它，否则另立一个事件。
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
from filings.parse_exhibit import is_headline, is_results_headline
from filings.schema import EVENTS, check_schema

ROOT = Path(__file__).resolve().parents[1]
OPEN = dt.time(9, 30)
FOOTNOTE = re.compile(r"\(?\d{1,2}[).]")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


@dataclass(frozen=True)
class Rules:
    merge_days: int
    max_period_lag_days: int
    body_head_chars: int
    min_statement_chars: int
    min_prelim_chars: int
    min_body_chars: int
    max_notice_chars: int
    ignore_in_title: re.Pattern
    results_phrase: re.Pattern
    notice: re.Pattern
    month_data: re.Pattern
    preliminary: re.Pattern
    prelim: re.Pattern
    side_topic: re.Pattern
    supplement: re.Pattern
    transcript: re.Pattern
    recast: re.Pattern
    official_lead: re.Pattern
    period_title: re.Pattern
    results_outline: re.Pattern
    period: re.Pattern
    income_statement_in_text: re.Pattern
    balance_sheet_in_text: re.Pattern
    cash_flow_in_text: re.Pattern
    official_body: re.Pattern
    not_official_body: re.Pattern
    later_results: re.Pattern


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


def has_statements(body: str, table_chars: int, rules: Rules) -> bool:
    """附有财务报表：去掉的财务表格够大；整页一行的附件没有表格，改看正文里有没有三张报表的名称。"""
    if table_chars >= rules.min_statement_chars:
        return True
    return table_chars < 500 and len(body) >= 10_000 and all(p.search(body) for p in (rules.income_statement_in_text, rules.balance_sheet_in_text, rules.cash_flow_in_text))


def content_role(title: str, body: str, period_end: dt.date | None, rules: Rules, table_chars: int = 0) -> str:
    """只看这份申报自己：official、prelim 或 other。"""
    role = _content_role(title, body, period_end, rules, table_chars)
    notice = table_chars < 500 and len(body) < rules.max_notice_chars and rules.later_results.search(" ".join(body.split())) is not None          # 正式业绩还在后面
    return "prelim" if role == "official" and notice else role


def _content_role(title: str, body: str, period_end: dt.date | None, rules: Rules, table_chars: int) -> str:
    title = "" if FOOTNOTE.match(title) else rules.ignore_in_title.sub(" ", title)          # 找不到标题时可能拿到脚注
    head, full = " ".join(body[: rules.body_head_chars].split()), has_statements(body, table_chars, rules)
    month = MONTHS[period_end.month - 1] if period_end else None
    # 按月公布业绩的公司（Progressive）：季末那个月的 "Reports March Results" 就是季报
    if month and is_headline(title) and re.search(rf"\b{month}\b.{{0,12}}\b(results|earnings)\b", title, re.I):
        return "official"
    phrase, headline = rules.results_phrase.search(title), is_results_headline(title)
    lead = rules.official_lead.search(head) is not None
    before = lambda p: (m := p.search(title)) is not None and (phrase is None or m.start() < phrase.end())
    if rules.month_data.search(title) or (before(rules.notice) and not (phrase and headline and table_chars >= rules.min_prelim_chars)):
        return "prelim"
    if not lead and ((not title and rules.notice.search(head[:200])) or (rules.notice.search(title) and table_chars < 500)):
        return "prelim"
    if len(body) >= 3 * rules.min_body_chars and rules.results_outline.search(f"{title} {head[:500]}"):
        return "official"
    if before(rules.prelim) and not (lead and not rules.preliminary.search(title)):           # "Raises Outlook; …" 加上业绩导语是正式稿
        need = rules.min_statement_chars if phrase and not before(rules.preliminary) else rules.min_prelim_chars
        return "official" if table_chars >= need else "prelim"
    if before(rules.side_topic) and not full and not (lead and headline):
        # "Completes Time Warner Acquisition; …; Reports Second-Quarter Results"：后面的分句单独看
        rest = title.partition(";")[2].strip()
        return "official" if rest and content_role(rest, "", None, rules) == "official" else "other"
    if headline and (phrase or rules.period.search(head) or (full and rules.period.search(body))):
        return "official"
    if (lead or rules.period_title.search(title)) and not rules.supplement.search(title):
        return "official"
    if rules.supplement.search(title) or rules.recast.search(head) or rules.transcript.search(title + " " + head[:400]):
        return "official" if full and rules.official_lead.search(body) else "other"
    if not phrase and rules.not_official_body.search(head):                                    # 投资者更新：谈指引又没有业绩标题，要有完整的表
        full = full and not 500 <= table_chars < rules.min_prelim_chars
    if full and len(body) >= rules.min_body_chars and rules.period.search(f"{title} {body if phrase or table_chars >= rules.min_prelim_chars else head}"):
        return "official"
    return "official" if rules.official_body.search(head) and not rules.not_official_body.search(head) else "other"


def group(filings: list[dict], window: int) -> tuple[list[dict], dict[str, int]]:
    """filings：同一公司的申报（不含修订稿），按受理时间排好，带 pos（事件日的交易日序号）、role、fiscal_period_end。
    返回 (事件, 计数)。窗口从每个事件的第一份算起，不连锁；每份申报的去留只取决于它自己和更早的申报，
    只有一个例外：同一事件日里后到的正式稿取代先到的非正式稿，两份都在当天收盘前受理。"""
    events, seen, n = [], set(), {"official_merged": 0, "replaced": 0}
    for r in filings:
        official = r["role"] == "official"
        first = official and (r["fiscal_period_end"] is None or r["fiscal_period_end"] not in seen)          # 该财季的第一份正式稿
        last = events[-1] if events else None
        if last is not None and r["pos"] - last["pos"] <= window and (last["role"] == "official" or not first):
            last["merged"] += 1
            n["official_merged"] += official
            continue
        if official and not first:
            r["role"] = "repeat"
        if first and r["fiscal_period_end"] is not None:
            seen.add(r["fiscal_period_end"])
        if last is not None and r["pos"] == last["pos"]:
            r["merged"] = last["merged"] + 1
            events[-1] = r; n["replaced"] += 1
        else:
            events.append(r)
    return events, n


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
    counts = {"official_merged": 0, "replaced": 0}
    for (cik,), g in d.group_by("cik", maintain_order=True):
        rs = list(g.iter_rows(named=True))
        for r in rs:
            r["fiscal_period_end"] = fiscal_period(r["day0"], ends.get(cik, []), rules.max_period_lag_days)
            r["is_amendment"], r["merged"], r["pos"] = r["form"].endswith("/A"), 0, pos[r["day0"]]
            r["role"] = content_role(r["title"], r["body"], r["fiscal_period_end"], rules, r["table_chars"])
        events, n = group([r for r in rs if not r["is_amendment"]], rules.merge_days)
        counts = {k: v + n[k] for k, v in counts.items()}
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
    stats |= {"events": len(e), "merged_filings": int(e["merged"].sum()), "official_filings_merged_away": counts["official_merged"],
              "same_day_replaced_by_official": counts["replaced"], "amendments": int(e["is_amendment"].sum()), "without_fiscal_period": int(e["fiscal_period_end"].null_count()),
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
