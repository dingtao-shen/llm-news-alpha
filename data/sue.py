"""时间序列 SUE：季度 EPS 的同比变化 ÷ 之前 8 期同比变化的标准差。只作对照：EPS 取自公告之后才提交的 10-Q / 10-K，不进入可交易信号。

- EPS：companyfacts 的稀释 EPS；某季算不出同比时退到基本 EPS。同比两端总是同一个口径，不拿稀释去减基本。
- 每个财期取最早申报的值，接近当时公布的数字。绝对值达到 MAX_EPS 的不是每股金额（申报方把单位标成百万，如 0.86 写成 860,000），跳过，用下一次申报的值。
- 第四季度：10-K 自己列了单季值就用它，否则用全年减前三季。
- 拆股：每个值按申报日之后的拆股换算到今日口径，用 make market-cap 存下的拆股表。Yahoo 把部分分拆上市也记成拆股（如 1.046），
  那不改变每股口径，按比例是不是简单分数识别并忽略。
- 缺哪一季就空着，不填补；前 8 期的同比必须齐全且连续。
输出 paths.sue：每家公司每个财季一行（cik, period_end, eps, eps_change, sue, element, filed）。运行：make sue（在 make market-cap 之后）。
"""
from __future__ import annotations

import datetime as dt
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl

from common import load_paths
from common import round2 as r2c
from data.download_prices import load_aliases, to_yf
from data.market_cap import cik_windows, fetch_facts
from filings.edgar_client import default_client

ELEMENTS = {"diluted": "EarningsPerShareDiluted", "basic": "EarningsPerShareBasic"}
FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "10-QT", "10-KT")
QUARTER, YEAR = (70, 125), (340, 385)            # 天数；零售商的季度有 12 周和 16 周，一年有 52 周和 53 周
HISTORY = 8
MAX_HISTORY_DAYS = HISTORY * 92 + 45             # 前 8 期必须落在这么多天之内，否则中间有缺口
MATCH_DAYS = 10                                  # 事件的财季期末日与 EPS 期末日最多差这么多天（52/53 周的财年）
MIN_STD = 1e-4
MAX_EPS = 10_000                                 # 美元；只有伯克希尔 A 股的 EPS 会到这个量级，companyfacts 的这两个标签里没有它的这种值
SUE = {"cik": pl.Int64, "period_end": pl.Date, "eps": pl.Float64, "eps_change": pl.Float64, "sue": pl.Float64, "element": pl.Utf8, "filed": pl.Date}

Splits = list[tuple[dt.date, float]]


def is_split(ratio: float) -> bool:
    """真正的拆股、合股或送股，比例是简单分数（2、3/2、1/8、21/20）；分拆上市的折算比例不是。"""
    r = ratio if ratio >= 1 else 1 / ratio
    return any(abs(r - float(Fraction(r).limit_denominator(d))) < 1e-4 * r for d in (10, 20))


def to_today(value: float, filed: dt.date, splits: Splits) -> float:
    return value / float(np.prod([r for d, r in splits if d > filed and is_split(r)]))


def periods(facts: dict, element: str, splits: Splits) -> list[dict]:
    """每个财期最早申报的值（今日口径）：start, end, days, eps, filed。"""
    recs = facts.get("facts", {}).get("us-gaap", {}).get(element, {}).get("units", {}).get("USD/shares", [])
    out: dict[tuple[dt.date, int], dict] = {}
    for r in sorted((r for r in recs if r.get("form") in FORMS and "start" in r and abs(float(r["val"])) < MAX_EPS), key=lambda r: r["filed"]):
        start, end, filed = (dt.date.fromisoformat(r[k]) for k in ("start", "end", "filed"))
        days = (end - start).days + 1
        kind = 1 if QUARTER[0] <= days <= QUARTER[1] else 4 if YEAR[0] <= days <= YEAR[1] else 0
        if kind and (end, kind) not in out:
            out[(end, kind)] = {"start": start, "end": end, "quarters": kind, "eps": to_today(float(r["val"]), filed, splits), "filed": filed}
    return sorted(out.values(), key=lambda p: (p["end"], p["quarters"]))


def quarterly(ps: list[dict]) -> dict[dt.date, tuple[float, dt.date]]:
    """单季 EPS：期末日 → (eps, filed)。"""
    q = {p["end"]: p for p in ps if p["quarters"] == 1}
    out = {e: (p["eps"], p["filed"]) for e, p in q.items()}
    for y in (p for p in ps if p["quarters"] == 4):
        if y["end"] in q and q[y["end"]]["filed"] <= y["filed"]:
            continue                                                                       # 10-K 当时就列了第四季度
        first = sorted((p for e, p in q.items() if p["start"] >= y["start"] - dt.timedelta(days=MATCH_DAYS) and e < y["end"] - dt.timedelta(days=60)), key=lambda p: p["end"])
        if len(first) == 3 and QUARTER[0] <= (y["end"] - first[-1]["end"]).days <= QUARTER[1]:
            out[y["end"]] = (y["eps"] - sum(p["eps"] for p in first), y["filed"])
    return dict(sorted(out.items()))


def changes(q: dict[dt.date, tuple[float, dt.date]]) -> dict[dt.date, tuple[float, float, dt.date]]:
    """同比：期末日 → (eps, 变化, filed)。去年同季 = 相隔 350–385 天里最接近 365 天的一期。"""
    ends, out = list(q), {}
    for e in ends:
        prior = [x for x in ends if 350 <= (e - x).days <= 385]
        if prior:
            p = min(prior, key=lambda x: abs((e - x).days - 365))
            out[e] = (q[e][0], q[e][0] - q[p][0], q[e][1])
    return out


def company_sue(facts: dict, splits: Splits) -> list[dict]:
    by = {name: changes(quarterly(periods(facts, el, splits))) for name, el in ELEMENTS.items()}
    ch = {e: (*v, "basic") for e, v in by["basic"].items()} | {e: (*v, "diluted") for e, v in by["diluted"].items()}
    rows, ends = [], sorted(ch)
    for i, e in enumerate(ends):
        eps, d, filed, element = ch[e]
        past = ends[max(i - HISTORY, 0):i]
        sue = None
        if len(past) == HISTORY and (e - past[0]).days <= MAX_HISTORY_DAYS:
            s = float(np.std([ch[p][1] for p in past], ddof=1))
            sue = d / s if s > MIN_STD else None
        rows.append({"period_end": e, "eps": eps, "eps_change": d, "sue": sue, "element": element, "filed": filed})
    return rows


def attach(events: pl.DataFrame, sue: pl.DataFrame) -> pl.DataFrame:
    """给事件（event_id, cik, fiscal_period_end）配上同一财季的 SUE；期末日最多差 MATCH_DAYS 天，取最近的。不改变行序和行数。"""
    near = (events.select("event_id", "cik", "fiscal_period_end").join(sue.select("cik", "period_end", "sue"), on="cik")
                  .with_columns((pl.col("period_end") - pl.col("fiscal_period_end")).dt.total_days().abs().alias("gap")).filter(pl.col("gap") <= MATCH_DAYS)
                  .sort("event_id", "gap", "period_end").unique("event_id", keep="first"))
    return events.join(near.select("event_id", "sue"), on="event_id", how="left", maintain_order="left")


def company_splits(cik_map: pl.DataFrame, splits: pl.DataFrame, aliases: dict) -> dict[int, Splits]:
    """每家公司用过的代码的拆股事件；同一事件经几只代码重复出现时只算一次。"""
    events = {s: list(g.select("date", "ratio").iter_rows()) for (s,), g in splits.group_by("yf")}
    out: dict[int, set] = {}
    for ticker, windows in cik_windows(cik_map).items():
        for cik, _, _ in windows:
            out.setdefault(cik, set()).update(events.get(to_yf(ticker, aliases), []))
    return {c: sorted(s) for c, s in out.items()}


def build(facts_of, cik_map: pl.DataFrame, splits: pl.DataFrame, aliases: dict) -> pl.DataFrame:
    rows = []
    for cik, sp in sorted(company_splits(cik_map, splits, aliases).items()):
        facts = facts_of(cik)
        rows += [{"cik": cik, **r} for r in company_sue(facts, sp)] if facts else []
    return pl.DataFrame(rows, schema=SUE).sort("cik", "period_end")


def main() -> None:
    paths = load_paths()
    out, sec = Path(paths["sue"]), Path(paths["sec_dir"])
    if out.exists():
        raise SystemExit(f"{out} already exists; delete it first (ask the user before deleting anything under /workspace/data)")
    own = Path(paths["raw"]["prices_csv"]) / "_meta" / "splits.csv"                         # 付费价格自带的拆股表
    files = [own] if own.exists() else sorted(sec.glob("splits_yfinance_*.csv"))
    if not files:
        raise SystemExit(f"no split table in {sec}; run `make market-cap` first")
    client, cache = default_client(), sec / "companyfacts"
    df = build(lambda c: fetch_facts(client, c, cache), pl.read_parquet(paths["cik_map"]), pl.read_csv(files[-1], schema_overrides={"date": pl.Date}),
               load_aliases() if paths["dataset"] == r2c.SP500 else {})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); df.write_parquet(tmp); tmp.replace(out)
    recent = df.filter(pl.col("period_end") >= dt.date(2015, 1, 1))
    print(f"{out}: {df['cik'].n_unique()} companies, {len(recent):,} fiscal quarters since 2015, {recent['sue'].count() / max(len(recent), 1):.1%} with SUE; splits from {files[-1].name}")


if __name__ == "__main__":
    main()
