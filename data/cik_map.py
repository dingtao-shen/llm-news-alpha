"""成分股代码 → SEC 的 CIK（paths.cik_map），按成分股区间给出，因为同一代码可能先后属于不同公司。

映射分三层，后一层更具体，与前一层冲突时以后一层为准，冲突写进报告：
  1. SEC 现用代码表 company_tickers.json（只含现在的代码，退市公司没有，也可能把旧代码给了新公司）；
  2. data/ticker_aliases.yaml（同一公司改名）；
  3. data/cik_overrides.yaml（手工查证，可以只覆盖区间的一段）。

校验（用每个 CIK 的完整申报历史）：
  - 申报日期覆盖成分股区间：首份申报不晚于区间起点，末份申报不早于区间终点前 END_SLACK_DAYS 天；
  - 区间内按季交了 10-K / 10-Q，至少达到应有份数的 MIN_PERIODIC。只看首末日期不够：代码被别的公司接手时，新公司可能早就在 SEC 注册，
    只是当时还没上市；
  - 旧代码被另一家早已上市的公司改名后接手时，上面几条都查不出来（实例：派拉蒙的 PARA 在 2026-10 归了原代码 BNZI 的公司）。
    所以对来自 SEC 代码表的映射再看两条线索，命中的要人工确认：公司在区间结束之后改过名；区间内的 10-K/10-Q 文件名以别的代码开头；
  - 名称相符：手工映射记录的名称要与 EDGAR 的现用名或曾用名之一对得上。
    前两层没有独立的名称来源，只能把名称列进报告供人工过目，不能算已经核对过。
另外检查：同一 CIK 同时在池而没有写进 data/share_classes.yaml 的股票；CIK 在区间内变化过、因而需要核对价格归属的代码（data/price_valid_from.yaml）。

产出：
  - paths.cik_map：ticker, start, end, cik（可空）, name, source, issues。一个成分股区间可能拆成几行，拼起来恰好等于原区间；
  - results/universe/cik_coverage.md、cik_unmapped.csv、cik_map_review.csv。
运行：make cik-map（要先有成分股表；有价格 CSV 时报告同时给出"有价格的区间中有 CIK 的比例"）。首次运行会下载申报历史批量包。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import polars as pl
import yaml

from common import ROOT, load_paths
from data.download_prices import load_aliases, load_valid_from, price_spans
from filings.edgar_client import COMPANY_TICKERS, SecClient, default_client
from filings.submissions import Read, company_history, open_reader

END_SLACK_DAYS = 100          # 上市公司至少每季度申报一次
PERIODIC_FORMS = ("10-K", "10-Q", "10-K405", "10-KT", "10-QT", "20-F", "40-F")
MIN_PERIODIC = 0.6
DAY = dt.timedelta(days=1)
Interval = tuple[str, dt.date, dt.date]          # (ticker, start, end)，两端都含


@dataclass(frozen=True)
class Override:
    ticker: str
    cik: int
    name: str
    basis: str
    date: dt.date
    start: dt.date = dt.date.min
    end: dt.date = dt.date.max


@dataclass
class Row:
    ticker: str
    start: dt.date
    end: dt.date
    cik: int | None
    name: str | None
    source: str | None                            # sec_table / alias / override
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 读入
def parse_sec_table(raw: bytes) -> dict[str, tuple[int, str]]:
    return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in json.loads(raw).values()}


def parse_overrides(items: Iterable[dict]) -> list[Override]:
    out = []
    for d in items:
        missing = {"ticker", "cik", "name", "basis", "date"} - set(d)
        if missing:
            raise ValueError(f"cik_overrides: {d.get('ticker', d)} lacks {sorted(missing)}")
        o = Override(**{k: dt.date.fromisoformat(str(v)) if k in ("start", "end", "date") else v for k, v in d.items()})
        if o.start > o.end:
            raise ValueError(f"cik_overrides: {o.ticker} start {o.start} is after end {o.end}")
        out.append(o)
    out.sort(key=lambda o: (o.ticker, o.start))
    for a, b in zip(out, out[1:]):
        if a.ticker == b.ticker and b.start <= a.end:
            raise ValueError(f"cik_overrides: overlapping entries for {a.ticker}")
    return out


def load_overrides() -> list[Override]:
    return parse_overrides(yaml.safe_load((ROOT / "data" / "cik_overrides.yaml").read_text(encoding="utf-8"))["overrides"] or [])


def load_share_classes() -> dict[str, str]:
    return yaml.safe_load((ROOT / "data" / "share_classes.yaml").read_text(encoding="utf-8"))["representatives"]


# ---------------------------------------------------------------- 映射
def resolve(ticker: str, sec: dict[str, tuple[int, str]], aliases: dict[str, str]) -> tuple[int | None, str | None, str | None, str | None]:
    """前两层：(cik, name, source, 冲突说明)。SEC 代码表用连字符（BRK-B）。"""
    direct, alias = (sec.get(t.replace(".", "-").upper()) if t else None for t in (ticker, aliases.get(ticker)))
    if alias:
        clash = f"sec_table has {ticker} = {direct[0]} {direct[1]}" if direct and direct[0] != alias[0] else None
        return alias[0], alias[1], "alias", clash
    if direct:
        return direct[0], direct[1], "sec_table", None
    return None, None, None, None


def build_map(intervals: Iterable[Interval], sec: dict[str, tuple[int, str]], aliases: dict[str, str], overrides: list[Override]) -> list[Row]:
    by_ticker = defaultdict(list)
    for o in overrides:
        by_ticker[o.ticker].append(o)
    rows, used = [], set()
    for ticker, start, end in sorted(intervals):
        cik, name, source, clash = resolve(ticker, sec, aliases)

        def table_row(a: dt.date, b: dt.date) -> Row:
            return Row(ticker, a, b, cik, name, source, [f"conflict: {clash}"] if clash else [])
        cur = start
        for o in by_ticker[ticker]:
            a, b = max(o.start, start), min(o.end, end)
            if a > b:
                continue
            used.add(o)
            if cur < a:
                rows.append(table_row(cur, a - DAY))
            rows.append(Row(ticker, a, b, o.cik, o.name, "override", [f"conflict: {source} has {cik} {name}"] if cik not in (None, o.cik) else []))
            cur = b + DAY
        if cur <= end:
            rows.append(table_row(cur, end))
    unused = [o.ticker for o in overrides if o not in used]
    if unused:
        raise ValueError(f"cik_overrides: entries match no membership interval: {unused}")
    return rows


# ---------------------------------------------------------------- 校验
_SUFFIX = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES", "COS", "LTD", "LIMITED", "PLC", "LLC", "LP", "NV", "SA", "AG", "THE",
           "HOLDINGS", "HOLDING", "GROUP", "NEW", "DE", "MD", "NJ", "NY", "PA", "OH", "VA", "MN", "WI", "IN", "TX"}


def name_key(name: str) -> tuple[str, ...]:
    """公司名的比较键：去掉标点、州缩写和公司形式后缀；全是后缀时保留原词。"""
    words = re.sub(r"[^A-Z0-9 ]", "", re.sub(r"[/\-,.&]", " ", name.upper().replace("'", ""))).split()
    return tuple(w for w in words if w not in _SUFFIX) or tuple(words)


def names_match(recorded: str, sec_names: Iterable[str]) -> bool:
    return name_key(recorded) in {name_key(n) for n in sec_names}


def recycled_hints(row: Row, head: dict, periodic: pl.DataFrame) -> list[str]:
    """旧代码可能已被另一家上市公司接手的线索。periodic：区间内的 10-K / 10-Q。"""
    out = []
    renamed = max((x["to"][:10] for x in head.get("formerNames") or [] if x.get("to")), default="")
    if renamed > row.end.isoformat():
        out.append(f"check: company was renamed on {renamed}, after the interval ended")
    prefix = [m[1] for d in periodic["primary_doc"] if (m := re.match(r"([a-z]{1,5})-\d{8}", d or ""))]      # 2019 年起的惯用文件名 <代码>-<期末日>.htm
    if prefix and len(prefix) >= periodic.height / 2:
        top, t = max(set(prefix), key=prefix.count), re.sub(r"[^a-z]", "", row.ticker.lower())
        if not (top.startswith(t[:3]) or t.startswith(top[:3])):
            out.append(f"check: reports in this period are named {top}-*")
    return out


def check_row(row: Row, head: dict | None, history: pl.DataFrame, as_of: dt.date, slack_days: int = END_SLACK_DAYS) -> list[str]:
    if head is None:
        return ["no EDGAR submissions for this CIK"]
    if history.is_empty():
        return ["no filings"]
    issues, slack = [], dt.timedelta(days=slack_days)
    first, last = history["filing_date"].min(), history["filing_date"].max()
    if first > row.start:
        issues.append(f"first filing {first} is after {row.start}")
    if last < min(row.end, as_of) - slack:
        issues.append(f"last filing {last} is before {min(row.end, as_of) - slack}")
    lo, hi = row.start - slack, min(row.end + slack, as_of)
    periodic = history.filter(pl.col("form").is_in(PERIODIC_FORMS) & pl.col("filing_date").is_between(lo, hi))
    n = periodic.height
    expected = int((hi - lo).days / 91.25)
    if n < MIN_PERIODIC * expected:
        issues.append(f"only {n} of about {expected} periodic reports while in the index")
    if row.source == "sec_table":
        issues += recycled_hints(row, head, periodic)
    names = [head["name"], *(x["name"] for x in head.get("formerNames") or [])]
    if row.source == "override" and not names_match(row.name or "", names):
        issues.append(f"name mismatch: EDGAR has {' / '.join(names)}")
    return issues


# ---------------------------------------------------------------- 双重股权
def representative(ticker: str, in_pool: set[str], classes: dict[str, str]) -> str:
    """事件归到哪只股票：代表股票当天也在池时归代表股票，否则归自己。"""
    rep = classes.get(ticker, ticker)
    return rep if rep in in_pool else ticker


def unlisted_share_classes(rows: list[Row], classes: dict[str, str]) -> list[tuple[int, str, str, dt.date, dt.date]]:
    """同一 CIK 同时在池、但没有归到同一只代表股票的代码对：(cik, a, b, 重叠起, 重叠止)。"""
    by_cik = defaultdict(list)
    for r in rows:
        if r.cik is not None:
            by_cik[r.cik].append(r)
    out = []
    for cik, rs in sorted(by_cik.items()):
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                lo, hi = max(a.start, b.start), min(a.end, b.end)
                if a.ticker != b.ticker and lo <= hi and classes.get(a.ticker, a.ticker) != classes.get(b.ticker, b.ticker):
                    out.append((cik, a.ticker, b.ticker, lo, hi))
    return out


def changed_cik(rows: list[Row]) -> dict[str, list[int]]:
    """CIK 在成分股区间内变化过的代码：价格文件按代码存，要核对每一段的价格属于哪家公司。"""
    seen: dict[str, list[int]] = {}
    for r in sorted(rows, key=lambda r: (r.ticker, r.start)):
        if r.cik is not None and r.cik not in seen.setdefault(r.ticker, []):
            seen[r.ticker].append(r.cik)
    return {t: c for t, c in seen.items() if len(c) > 1}


# ---------------------------------------------------------------- 报告
Spans = dict[str, tuple[dt.date, dt.date]]       # 代码 -> 价格的首末日期


def has_price(spans: Spans, ticker: str, start: dt.date, end: dt.date) -> bool:
    """价格要与区间重叠才算有：旧代码可能已经归了新公司（SNDK），文件在但不覆盖当年的区间。"""
    s = spans.get(ticker)
    return s is not None and s[0] <= end and s[1] >= start


def coverage(rows: list[Row], spans: Spans) -> dict:
    """按成分股区间统计：一个区间的所有分段都有 CIK 才算有。"""
    by_interval = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r.ticker, r.start)):
        prev = by_interval[r.ticker][-1] if by_interval[r.ticker] else None
        if prev and prev[-1].end + DAY == r.start:
            prev.append(r)
        else:
            by_interval[r.ticker].append([r])
    ivs = [(all(r.cik is not None for r in seg), has_price(spans, t, seg[0].start, seg[-1].end)) for t, segs in by_interval.items() for seg in segs]
    p = [ok for ok, priced in ivs if priced]
    return {"intervals": len(ivs), "with_cik": sum(ok for ok, _ in ivs), "priced": len(p), "priced_with_cik": sum(p)}


def report_md(rows: list[Row], spans: Spans, classes: dict[str, str], valid_from: dict[str, str], as_of: dt.date) -> str:
    c = coverage(rows, spans)
    pct = f"{c['priced_with_cik'] / c['priced']:.1%}" if c["priced"] else "无（还没有价格 CSV）"
    flagged = [r for r in rows if r.issues]
    shared, changed = unlisted_share_classes(rows, classes), changed_cik(rows)
    n_src = defaultdict(int)
    for r in rows:
        n_src[r.source or "unmapped"] += 1
    md = [f"# 成分股代码 → CIK 覆盖（截至 {as_of}）", "",
          f"- 成分股区间 {c['intervals']} 个，有 CIK 的 {c['with_cik']} 个（{c['with_cik'] / max(c['intervals'], 1):.1%}）",
          f"- 有价格的区间 {c['priced']} 个，其中有 CIK 的比例：{pct}（要求 98% 以上）",
          "- 分段来源：" + "，".join(f"{k} {v}" for k, v in sorted(n_src.items())),
          "- 名称只对手工映射做了核对；来自 SEC 代码表和别名的名称没有独立来源，请过目 `cik_map_review.csv`。", "",
          f"## 没有通过校验或有冲突的 {len(flagged)} 段", ""]
    md += ["| 代码 | 起 | 止 | CIK | 名称 | 来源 | 问题 |", "| --- | --- | --- | ---: | --- | --- | --- |"] if flagged else ["无。"]
    md += [f"| {r.ticker} | {r.start} | {r.end} | {r.cik} | {r.name} | {r.source} | {'；'.join(r.issues)} |" for r in flagged]
    md += ["", "## 同一 CIK 同时在池、但没有写进 share_classes.yaml 的股票", ""]
    md += [f"- CIK {cik}：{a} 与 {b}，{lo} 至 {hi}" for cik, a, b, lo, hi in shared] or ["无。"]
    md += ["", "## CIK 在区间内变化过的代码（要核对价格归属）", ""]
    md += [f"- {t}：{' → '.join(map(str, cs))}；" + (f"价格从 {valid_from[t]} 起有效" if t in valid_from else "price_valid_from.yaml 里没有这一只") for t, cs in changed.items()] or ["无。"]
    un = [r for r in rows if r.cik is None]
    names = lambda want: ", ".join(sorted({r.ticker for r in un if has_price(spans, r.ticker, r.start, r.end) == want})) or "无"
    md += ["", f"## 没有 CIK 的 {len({r.ticker for r in un})} 只", "", f"有价格：{names(True)}", "", f"没有价格：{names(False)}"]
    return "\n".join(md) + "\n"


def to_frame(rows: list[Row]):
    return pl.DataFrame({"ticker": [r.ticker for r in rows], "start": [r.start for r in rows], "end": [r.end for r in rows], "cik": [r.cik for r in rows],
                         "name": [r.name for r in rows], "source": [r.source for r in rows], "issues": ["; ".join(r.issues) for r in rows]},
                        schema={"ticker": pl.Utf8, "start": pl.Date, "end": pl.Date, "cik": pl.Int64, "name": pl.Utf8, "source": pl.Utf8, "issues": pl.Utf8})


def run(client: SecClient, read: Read, membership: Path, prices: Path, sec_dir: Path, out: Path, res: Path, as_of: dt.date,
        refresh: bool = False, tickers: set[str] | None = None) -> list[Row]:
    mem = pl.read_parquet(membership).select("ticker", "start", "end")
    intervals = [r for r in mem.iter_rows() if tickers is None or r[0] in tickers]
    overrides = [o for o in load_overrides() if tickers is None or o.ticker in tickers]
    raw = client.get(COMPANY_TICKERS, cache=sec_dir / "company_tickers.json", refresh=refresh)
    if raw is None:
        raise RuntimeError("SEC company_tickers.json is missing (404)")
    classes, valid_from = load_share_classes(), load_valid_from()
    rows = build_map(intervals, parse_sec_table(raw), load_aliases(), overrides)
    hist = {cik: company_history(read, cik) for cik in sorted({r.cik for r in rows if r.cik is not None})}
    for r in rows:
        if r.cik is not None:
            r.issues += check_row(r, *hist[r.cik], as_of)
    spans = price_spans(prices)
    df = to_frame(rows)
    out.parent.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    df.write_csv(res / "cik_map_review.csv")
    un = [r for r in rows if r.cik is None]
    pl.DataFrame({"ticker": [r.ticker for r in un], "start": [r.start for r in un], "end": [r.end for r in un],
                  "has_price": [has_price(spans, r.ticker, r.start, r.end) for r in un]},
                 schema={"ticker": pl.Utf8, "start": pl.Date, "end": pl.Date, "has_price": pl.Boolean}).write_csv(res / "cik_unmapped.csv")
    md = report_md(rows, spans, classes, valid_from, as_of)
    (res / "cik_coverage.md").write_text(md, encoding="utf-8")
    print("\n".join(md.splitlines()[:7]), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=None, help="试跑：逗号分隔")
    ap.add_argument("--out", default=None, help="试跑：映射表与报告写到这个目录（SEC 缓存仍用 paths.yaml 的目录）")
    ap.add_argument("--api", action="store_true", help="试跑：逐家公司请求申报历史，不下载 1.6 GB 的批量包")
    ap.add_argument("--refresh", action="store_true", help="重新下载 SEC 代码表和申报历史（覆盖缓存）")
    args = ap.parse_args()
    paths = load_paths()
    out = Path(args.out) if args.out else None
    client = default_client()
    run(client, open_reader(client, Path(paths["raw"]["edgar"]), args.api, args.refresh), Path(paths["raw"]["membership"]), Path(paths["raw"]["prices_csv"]), Path(paths["sec_dir"]),
        out / "cik_map.parquet" if out else Path(paths["cik_map"]), out or ROOT / paths["results"] / "universe",
        dt.datetime.now(dt.timezone.utc).date(), args.refresh, set(args.tickers.split(",")) if args.tickers else None)


if __name__ == "__main__":
    main()
