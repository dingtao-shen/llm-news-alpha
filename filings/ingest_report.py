"""接入报告 results/edgar/ingest_report.md：判定门 A 的四项指标，加过滤漏斗、逐年覆盖率、价格缺口、受理时刻和解析质量。

- 应有公司-季度数：成分股公司在池天数 ÷ 一季度的天数，双重股权公司按一家算，区间截到日历末日。
- 事件：主样本（filings/events.py 的 main_sample）。
- 价格完整：d0−1 到 d0+60 每天都有收盘价；窗口超出日历末日的事件单列，不算缺价格。
运行：make ingest-report（在 ts-check 之后）。第二轮的中小盘用同一份报告，门槛换成判定门 2B（make ingest-report-r2）。
"""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from data.cik_map import load_share_classes
from filings.align import load_calendar_from_prices
from filings.events import main_sample
from filings.filters import MAX_CHARS, MIN_CHARS

QUARTER_DAYS = 365.25 / 4
SEGMENTS = {"训练期（2015–2019）": (2015, 2019), "选择期（2020–2023）": (2020, 2023), "确认期（2024 起）": (2024, 2100)}
GATE = {"coverage": 0.90, "ar_peak": 0.65, "parsed": 0.97}         # 判定门 A 的阈值（docs/plan.md 第 6 节），不要改
PRICE_WINDOW = (-1, 60)


def expected_company_quarters(membership: pl.DataFrame, classes: dict[str, str], since: dt.date, until: dt.date) -> dict[int, float]:
    """每年的公司-季度数。同一公司的几只股票先并集，再数在池天数。"""
    days = defaultdict(set)
    for t, a, b in membership.select("ticker", "start", "end").iter_rows():
        a, b = max(a, since), min(b, until)
        days[classes.get(t, t)].update(range(a.toordinal(), b.toordinal() + 1))
    out: dict[int, float] = defaultdict(float)
    for s in days.values():
        for y in range(since.year, until.year + 1):
            lo, hi = dt.date(y, 1, 1).toordinal(), dt.date(y, 12, 31).toordinal()
            out[y] += sum(lo <= d <= hi for d in s) / QUARTER_DAYS
    return dict(out)


def price_status(events: pl.DataFrame, prices_dir: Path, cal: np.ndarray, window: tuple[int, int] = PRICE_WINDOW) -> pl.DataFrame:
    """每个事件的 price：complete、missing，或 too_recent（窗口超出日历末日，已有的部分不缺）。"""
    pos = {d: i for i, d in enumerate(cal.astype("datetime64[D]").astype(object))}
    out = []
    for (t,), g in events.group_by("ticker", maintain_order=True):
        f = prices_dir / f"{t}.csv"
        have = set() if not f.exists() else {pos.get(d) for d in pl.read_csv(f, columns=["date", "close"], try_parse_dates=True).drop_nulls()["date"]}
        for e, d0 in g.select("event_id", "day0").iter_rows():
            want = range(pos[d0] + window[0], pos[d0] + window[1] + 1)
            inside = [i for i in want if i < len(cal)]
            out.append((e, "missing" if any(i not in have for i in inside) else "complete" if len(inside) == len(want) else "too_recent"))
    return pl.DataFrame(out, schema={"event_id": pl.Utf8, "price": pl.Utf8}, orient="row")


def segment(year: pl.Expr) -> pl.Expr:
    e = pl.lit(None, dtype=pl.Utf8)
    for name, (a, b) in SEGMENTS.items():
        e = pl.when(year.is_between(a, b)).then(pl.lit(name)).otherwise(e)
    return e


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(str(x) for x in r) + " |" for r in rows), ""]


def pct(a: float, b: float) -> str:
    return f"{a / b:.1%}" if b else "—"


def report(index_stats: dict, events_stats: dict, ts: dict, headers: pl.DataFrame, docs: pl.DataFrame, quality: pl.DataFrame, events: pl.DataFrame, membership: pl.DataFrame,
           prices_dir: Path, cal: np.ndarray, classes: dict[str, str], gate: dict[str, float] = GATE, name: str = "A", note: str = "") -> tuple[str, dict]:
    last = cal[-1].astype("datetime64[D]").astype(object)
    ev = main_sample(events).with_columns(pl.col("day0").dt.year().alias("year")).join(docs.select("doc_id", "title", "body", "body_chars", "table_chars"), on="doc_id", how="left")
    ev = ev.join(price_status(ev, prices_dir, cal), on="event_id").with_columns(segment(pl.col("year")).alias("segment"))
    exp = expected_company_quarters(membership, classes, dt.date(2015, 1, 1), last)
    good = ev.filter((pl.col("title") != "") & pl.col("body").str.strip_chars().str.len_chars().is_between(MIN_CHARS, MAX_CHARS))
    m = {"events": len(ev), "expected": round(sum(exp.values()), 1), "coverage": len(ev) / sum(exp.values()), "times_ok": ts["sample_mismatched"] == ts["filings_mismatched"] == ts["events_mismatched"] == 0,
         "ar_peak": ts["ar_peak"]["0"], "parsed": len(good) / max(len(ev), 1)}
    passed = {"coverage": m["coverage"] >= gate["coverage"], "times": m["times_ok"], "ar_peak": m["ar_peak"] is not None and m["ar_peak"] >= gate["ar_peak"], "parsed": m["parsed"] >= gate["parsed"]}
    mark = lambda k: "通过" if passed[k] else "**不通过**"
    L = [f"# EDGAR 接入报告（数据截至 {last}）", "", *([note, ""] if note else []), f"## 判定门 {name}", ""]
    L += table(["指标", "结果", "要求", "结论"], [
        ["事件数 ÷ 应有公司-季度数", f"{m['events']:,} ÷ {m['expected']:,.0f} = {m['coverage']:.1%}", f"≥ {gate['coverage']:.0%}", mark("coverage")],
        ["受理时间与索引页一致", f"抽样 {ts['sample']} 份不一致 {ts['sample_mismatched']} 份；全部 {ts['filings_compared']:,} 份里，接口把美东时间标成 UTC 的 {len(ts['labelled_utc_by_mistake'])} 份（已改正），其余不一致 {ts['filings_mismatched']} 份；事件表不一致 {ts['events_mismatched']} 份", "抽样全部一致", mark("times")],
        ["绝对超额收益峰值落在 d0", pct(m["ar_peak"] or 0, 1) if m["ar_peak"] is not None else "无价格", f"≥ {gate['ar_peak']:.0%}（随机 33%）", mark("ar_peak")],
        [f"有标题且正文 ≥ {MIN_CHARS} 字符", f"{len(good):,} ÷ {len(ev):,} = {m['parsed']:.1%}", f"≥ {gate['parsed']:.0%}", mark("parsed")]])
    st = dict(headers["status"].value_counts().iter_rows())
    roles = events_stats["roles"]
    L += ["## 过滤漏斗", ""] + table(["步骤", "申报数"], [
        ["映射内公司的 Item 2.02 申报（全部历史）", f"{index_stats['item_202_filings']:,}"], ["2015 年起、在成分股区间附近", f"{index_stats['near_membership']:,}"],
        ["去掉联合申报的重复", f"{index_stats['filings']:,}"], ["已下载", f"{len(headers):,}"], ["有 EX-99 类 HTML 附件", f"{st.get('ok', 0):,}"],
        ["　没有 EX-99 附件 / 附件不是 HTML / 清单或附件取不到", f"{st.get('no_ex99', 0):,} / {st.get('not_html', 0):,} / {st.get('no_header', 0) + st.get('exhibit_missing', 0):,}"],
        ["事件日在日历之外", f"{events_stats['outside_calendar']:,}"], ["3 个交易日内合并掉", f"{events_stats['merged_filings']:,}"],
        ["　其中同一天的正式稿取代了先到的其他 8-K", f"{events_stats['same_day_replaced_by_official']:,}"], ["修订稿 8-K/A（只标记）", f"{events_stats['amendments']:,}"],
        ["预告与月度数据 / 非业绩稿 / 同一财季的后续稿", f"{roles.get('prelim', 0):,} / {roles.get('other', 0):,} / {roles.get('repeat', 0):,}"],
        ["**主样本：在池的正式稿**", f"**{len(ev):,}**"]])
    by = {y: g for (y,), g in ev.group_by("year")}
    L += ["## 逐年覆盖率与受理时段", ""] + table(["年", "事件", "应有公司-季度", "覆盖率", "盘前", "盘中", "盘后"], [
        [y, len(g := by.get(y, ev.head(0))), f"{exp[y]:,.0f}", pct(len(g), exp[y]), *(pct((g["timing"] == t).sum(), len(g)) for t in ("pre_market", "intraday", "after_hours"))] for y in sorted(exp)])
    hours = dict(ev.group_by(pl.col("ts_et").dt.hour().alias("h")).len().sort("h").iter_rows())
    L += ["受理时刻（美东，小时）：" + "，".join(f"{h} 时 {n:,}" for h, n in hours.items()), ""]
    miss = ev.filter(pl.col("price") == "missing")
    L += ["## 价格缺口", "", "缺价格的主要是已退市的公司，它们多因并购或破产离开指数，所以有价格的样本带幸存者偏差。", ""]
    L += table(["分段", "事件", "价格完整", "缺价格", "窗口未满"], [[s, len(g := ev.filter(pl.col("segment") == s)), *(f"{(n := (g['price'] == k).sum()):,}（{pct(n, len(g))}）" for k in ("complete", "missing", "too_recent"))] for s in SEGMENTS])
    names = miss.group_by("segment", "ticker").len().sort("segment", "ticker")
    L += [f"- {s}缺价格：" + ("，".join(f"{t}（{n}）" for t, n in names.filter(pl.col("segment") == s).select("ticker", "len").iter_rows()) or "无") for s in SEGMENTS] + [""]
    q = quality.join(docs.select("doc_id", "body_chars", "table_chars"), on="doc_id").filter("is_main")
    quant = lambda c: " / ".join(f"{ev[c].quantile(x):,.0f}" if len(ev) else "—" for x in (.05, .5, .95))
    bad = ev.filter(~pl.col("event_id").is_in(good["event_id"].to_list()))
    L += ["## 解析质量", ""] + table(["项目", "结果"], [
        ["正文字符数 5% / 50% / 95% 分位", quant("body_chars")], ["去掉的表格字符数 5% / 50% / 95% 分位", quant("table_chars")],
        ["没有标题的事件", f"{(ev['title'] == '').sum():,}"], [f"正文不足 {MIN_CHARS} 字符的事件", f"{(ev['body_chars'] < MIN_CHARS).sum():,}"],
        ["改选其他附件为主文档的申报", f"{q['main_switched'].sum():,}"], ["样板文字切到上限的主文档", f"{q['capped'].sum():,}"], ["文字层是乱码的主文档", f"{q['garbled'].sum():,}"],
        ["标题或正文不达标最多的公司", "，".join(f"{t}（{n}）" for t, n in bad.group_by("ticker").len().sort(["len", "ticker"], descending=[True, False]).head(15).iter_rows()) or "无"]])
    L += ["## 事件日校验", ""] + table(["峰值位置", "d0−1", "d0", "d0+1"], [[n, *(f"{ts[k][i]:.1%}" if ts[k][i] is not None else "—" for i in ("-1", "0", "1"))] for n, k in (("绝对超额收益", "ar_peak"), ("成交量", "volume_peak"))])
    L += [f"有三天数据的事件 {ts['events_with_three_days']:,} 个。峰值系统性落在 d0−1、标记 late_filing 的公司：" + ("，".join(ts["late_filers"]) or "无"), ""]
    return "\n".join(L), m | {"passed": passed}


def round2_options(paths: dict) -> dict:
    """中小盘数据集的门槛与说明；标普 500 用第一轮的判定门 A。"""
    if paths["dataset"] == r2c.SP500:
        return {}
    note = "**价格只含存活到今天的公司：这份数据只用来看公告日反应，不计算公告后收益。**" if paths["survivor_only"] else "价格含退市股。"
    return {"gate": r2c.GATE_2B, "name": "2B", "note": note + "逐季度家数见 universe.md；下文“在成分股区间”指在中小盘股票池里。"}


def main() -> None:
    paths = load_paths()
    f, prices, res = paths["filings"], Path(paths["raw"]["prices_csv"]), ROOT / paths["results"] / "edgar"
    side = lambda key, name: json.loads(Path(f[key]).with_name(name).read_text())
    text, m = report(side("index", "filings_index_stats.json"), side("events", "events_stats.json"), json.loads((res / "ts_check.json").read_text()), pl.read_parquet(f["headers"]),
                     pl.read_parquet(f["docs"]), pl.read_parquet(f["parse_quality"]), pl.read_parquet(f["events"]), pl.read_parquet(paths["raw"]["membership"]), prices,
                     load_calendar_from_prices(prices / "SPY.csv"), load_share_classes(), **round2_options(paths))
    if paths["dataset"] == r2c.SP500:
        (res / "ingest_report.md").write_text(text)
        (res / "gate_a.json").write_text(json.dumps(m, indent=2, default=float))
    else:
        (ROOT / paths["round2"]["results"] / f"ingest_{paths['dataset']}.md").write_text(text)
        (ROOT / paths["results"] / "gate_2b.json").write_text(json.dumps(m, indent=2, default=float))
    print(text)


if __name__ == "__main__":
    main()
