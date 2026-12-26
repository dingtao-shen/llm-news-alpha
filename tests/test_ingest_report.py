"""接入报告：应有公司-季度数、价格完整性、判定门 A 的判断。全部用手写数据。"""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from filings.events import build_events, load_rules
from filings.ingest_report import expected_company_quarters, price_status, report
from filings.schema import DOCS
from filings.sources.edgar8k import HEADERS, QUALITY

D, T = dt.date, dt.datetime
CAL = np.arange("2019-12-02", "2021-01-01", dtype="datetime64[D]")
CAL = CAL[np.is_busday(CAL)]


def members(*rows):
    return pl.DataFrame([dict(zip(("ticker", "start", "end"), r)) for r in rows])


def test_expected_company_quarters_counts_a_company_once():
    m = members(("GOOG", D(2015, 1, 1), D(2026, 12, 31)), ("GOOGL", D(2015, 1, 1), D(2026, 12, 31)), ("OLD", D(2015, 1, 1), D(2020, 6, 30)))
    e = expected_company_quarters(m, {"GOOG": "GOOGL"}, D(2019, 1, 1), D(2020, 12, 31))
    assert e[2019] == pytest.approx(8, abs=0.02) and e[2020] == pytest.approx(6, abs=0.03) and set(e) == {2019, 2020}


def test_price_status(tmp_path):
    days = [str(d) for d in CAL]
    pl.DataFrame({"date": days, "close": [1.0] * len(days)}).write_csv(tmp_path / "FULL.csv")
    pl.DataFrame({"date": days[:40], "close": [1.0] * 40}).write_csv(tmp_path / "GONE.csv")          # 退市
    d = [x.astype(dt.date) for x in CAL]
    ev = pl.DataFrame({"event_id": ["a", "b", "c", "e"], "ticker": ["FULL", "FULL", "GONE", "NONE"], "day0": [d[10], d[-5], d[20], d[10]]})
    assert dict(price_status(ev, tmp_path, CAL).iter_rows()) == {"a": "complete", "b": "too_recent", "c": "missing", "e": "missing"}


def test_report_and_gate(tmp_path):
    pl.DataFrame({"date": [str(d) for d in CAL], "close": [1.0] * len(CAL)}).write_csv(tmp_path / "A.csv")
    quarters = [(D(2019, 12, 31), T(2020, 1, 28, 13, 0)), (D(2020, 3, 31), T(2020, 4, 28, 13, 0)), (D(2020, 6, 30), T(2020, 7, 28, 21, 0)), (D(2020, 9, 30), T(2020, 10, 27, 13, 0))]
    rows = [{"doc_id": f"{t}{i}:EX-99.1", "ticker": t, "cik": c, "accession": f"{t}{i}", "form": "8-K", "items": "2.02", "exhibit_type": "EX-99.1", "ts_utc": ts,
             "title": "" if (t, i) == ("B", 3) else f"{t} Reports Quarterly Results", "body": f"{t} today announced its first quarter results. " * 20, "body_chars": 900, "table_chars": 10, "url": "u", "is_main": True}
            for t, c in (("A", 1), ("B", 2)) for i, (_, ts) in enumerate(quarters)]
    docs = pl.DataFrame(rows, schema=DOCS)
    m = members(("A", D(2020, 1, 1), D(2020, 12, 31)), ("B", D(2020, 1, 1), D(2020, 12, 31)))
    events, st = build_events(docs, pl.DataFrame({"cik": [1] * 4 + [2] * 4, "period_end": [q for q, _ in quarters] * 2}), m, CAL, load_rules())
    heads = pl.DataFrame([{"accession": a, "cik": 1, "ts_header_et": None, "ex99": "", "status": "ok"} for a in docs["accession"]], schema=HEADERS)
    quality = pl.DataFrame([{"doc_id": i, "accession": a, "is_main": True, "main_switched": False, "boilerplate_chars": 0, "tables": 1, "tables_dropped": 1, "capped": False, "garbled": False}
                            for i, a in docs.select("doc_id", "accession").iter_rows()], schema=QUALITY)
    ts = {"sample": 8, "sample_mismatched": 0, "filings_compared": 8, "filings_mismatched": 0, "labelled_utc_by_mistake": [], "events_mismatched": 0, "events_with_three_days": 8, "ar_peak": {"-1": .1, "0": .8, "1": .1}, "volume_peak": {"-1": .1, "0": .7, "1": .2}, "late_filers": []}
    idx = {"item_202_filings": 9, "near_membership": 8, "filings": 8}
    text, g = report(idx, st, ts, heads, docs, quality, events, m, tmp_path, CAL, {})
    assert g["events"] == 8 and g["passed"] == {"coverage": True, "times": True, "ar_peak": True, "parsed": False} and g["parsed"] == 7 / 8        # 一份没有标题
    assert "**不通过**" in text and "B（4）" in text and "| 选择期（2020–2023） | 8 | 3（37.5%） | 4（50.0%） | 1（12.5%） |" in text
    _, g = report(idx, st, ts | {"filings_mismatched": 1, "ar_peak": {"-1": .3, "0": .6, "1": .1}}, heads, docs, quality, events, m, tmp_path, CAL, {})
    assert not g["passed"]["times"] and not g["passed"]["ar_peak"]
    assert not report(idx, st, ts | {"events_mismatched": 1}, heads, docs, quality, events, m, tmp_path, CAL, {})[1]["passed"]["times"]
    from common import round2 as r2c
    text, g = report(idx, st, ts | {"ar_peak": {"-1": .3, "0": .6, "1": .1}}, heads, docs, quality, events, m, tmp_path, CAL, {}, gate=r2c.GATE_2B, name="2B", note="只有存活公司")
    assert g["passed"]["ar_peak"] and "判定门 2B" in text and "≥ 85%" in text and "≥ 60%" in text and "只有存活公司" in text
