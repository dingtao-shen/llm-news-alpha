"""用提交进仓库的真实申报（tests/fixtures/edgar/）检查从附件清单到事件表的整条链路。"""
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from filings.events import build_events, load_rules
from filings.schema import DOCS, EVENTS, check_schema
from filings.sources.edgar8k import INDEX, build_docs, download, folder_url, header_url
from filings.validate_timestamps import compare_times

ROOT = Path(__file__).parent / "fixtures" / "edgar"
FILINGS = json.loads((ROOT / "filings.json").read_text(encoding="utf-8"))
TICKERS = {731802: "ATO", 1045609: "PLD", 1067983: "BRK.B", 100517: "UAL", 745732: "ROST", 27904: "DAL", 37996: "F", 92380: "LUV"}
CAL = np.arange("2017-12-01", "2026-01-01", dtype="datetime64[D]")
CAL = CAL[np.is_busday(CAL, holidays=["2018-01-01", "2020-04-10"])]
D = dt.date


class Files:
    """把夹具目录当作 SEC：网址最后一段是文件名。"""

    def get(self, url, cache=None, refresh=False):
        folder, name = url.rsplit("/", 2)[1:]
        acc = f"{folder[:10]}-{folder[10:12]}-{folder[12:]}"
        f = ROOT / acc / ("header.html" if name.endswith("-index-headers.html") else name)
        return f.read_bytes() if f.exists() else None


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    ix = pl.DataFrame([{k: f[k] for k in ("accession", "cik", "form", "items")} | {"ts_utc": dt.datetime.fromisoformat(f["ts_utc"]), "filing_date": None, "report_date": None} for f in FILINGS], schema=INDEX)
    cm = pl.DataFrame({"ticker": list(TICKERS.values()), "start": [D(2015, 1, 1)] * 8, "end": [D(2026, 12, 31)] * 8, "cik": list(TICKERS)})
    assert download(Files(), ix, raw) == (len(FILINGS), [])
    docs, heads, quality = build_docs(ix, raw, cm, CAL, {})
    ends = [D(y, m, d) for y in range(2017, 2026) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]
    events, stats = build_events(docs, pl.DataFrame([(c, e) for c in TICKERS for e in ends], schema={"cik": pl.Int64, "period_end": pl.Date}, orient="row"), cm.drop("cik"), CAL, load_rules())
    return ix, docs, heads, quality, events, stats


def test_schemas_and_times(built):
    ix, docs, heads, _, events, _ = built
    check_schema(docs, DOCS, "docs"); check_schema(events, EVENTS, "events")
    t = compare_times(ix, heads)
    assert len(t) == len(FILINGS) and t["ok"].all() and set(t["gap_hours"]) == {4.0, 5.0}
    assert dict(heads.filter(pl.col("status") != "ok").select("accession", "status").iter_rows()) == {"0000037996-20-000034": "no_ex99"}


@pytest.mark.parametrize("doc_id, title, starts, chars, table_chars", [
    ("0000731802-25-000053:EX-99.1", "Atmos Energy Corporation Reports Earnings for Fiscal 2025; Initiates Fiscal 2026 Guidance; Raises Dividend", "DALLAS (November 5, 2025)", 2085, 0),
    ("0001564590-18-024299:EX-99.2", "Prologis Reports Third Quarter 2018 Earnings Results", "SAN FRANCISCO (October 16, 2018)", 4433, 1297),
    ("0001193125-18-317744:EX-99.1", "", "BERKSHIRE HATHAWAY INC.", 3681, 856),
    ("0000100517-18-000003:EX-99.1", "United Airlines to Hold Live Webcast of Second-Quarter 2018 Financial Results", "Route Impairment Special Charge", 1447, 0),
    ("0000745732-18-000013:EX-99.1", "ROSS STORES REPORTS FIRST QUARTER EARNINGS, PROVIDES SECOND QUARTER 2018 GUIDANCE", "Dublin, California, May 24, 2018", 2613, 3267),
    ("0001683168-18-000976:EX-99.1", "Delta Air Lines Announces March Quarter Profit", "• March quarter 2018 GAAP pre-tax income", 10329, 9405),
    ("0000037996-18-000082:EX-99.1", "Ford Delivers Third Quarter $1.0B Net Income", "$1.7B Adj. EBIT; On Track", 33682, 0),
    ("0000092380-18-000006:EX-99.1", "SOUTHWEST AIRLINES REPORTS DECEMBER TRAFFIC", "DALLAS, TEXAS – January 9, 2018", 1141, 960),
])
def test_main_documents(built, doc_id, title, starts, chars, table_chars):
    r = built[1].filter(pl.col("doc_id") == doc_id).row(0, named=True)
    assert r["is_main"] and r["title"] == title and r["body"].startswith(starts)
    assert (r["body_chars"], r["table_chars"]) == pytest.approx((chars, table_chars), rel=0.05)           # 规则微调允许小幅变化，大变化要看


def test_no_boilerplate_or_tables_left(built):
    main = built[1].filter(pl.col("is_main"))
    for r in main.iter_rows(named=True):
        assert not re.search(r"Private Securities Litigation Reform Act", r["body"]), r["doc_id"]
        assert not re.search(r"^About [A-Z]", r["body"], re.M), r["doc_id"]
    delta = main.filter(pl.col("ticker") == "DAL")["body"][0]
    assert "Salaries and related costs" not in delta                                                        # 利润表里的行名
    assert built[3].filter("main_switched")["accession"].to_list() == ["0001564590-18-024299"]


def test_events(built):
    e = {r["accession"]: (r["day0"], r["timing"], r["role"], r["is_amendment"]) for r in built[4].iter_rows(named=True)}
    assert e == {
        "0000731802-25-000053": (D(2025, 11, 6), "after_hours", "official", False), "0001564590-18-024299": (D(2018, 10, 16), "pre_market", "official", False),
        "0001193125-18-317744": (D(2018, 11, 5), "pre_market", "official", False), "0000100517-18-000003": (D(2018, 7, 9), "after_hours", "prelim", False),
        "0000745732-18-000013": (D(2018, 5, 25), "intraday", "official", True), "0001683168-18-000976": (D(2018, 4, 12), "pre_market", "official", False),
        "0000037996-18-000082": (D(2018, 10, 25), "after_hours", "official", False), "0000092380-18-000006": (D(2018, 1, 9), "intraday", "prelim", False)}
    assert built[5]["main_sample"] == 5


def test_fixtures_contain_no_real_email_addresses():
    for f in ROOT.rglob("*.htm*"):
        found = set(re.findall(rb"[\w.%+-]+@[\w-]+\.[A-Za-z.]{2,}", f.read_bytes()))
        assert found <= {b"contact@example.com"}, f.name


def test_urls():
    assert header_url(320193, "0000320193-26-000024") == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000024/0000320193-26-000024-index-headers.html"
    assert folder_url(1, "0000000001-20-000002").endswith("/data/1/000000000120000002/")


DEV = Path(__file__).resolve().parents[1] / "dev_data" / "dev_sample_edgar"


@pytest.mark.skipif(not DEV.exists(), reason="dev_data/ is not unpacked")
def test_dev_sample_interfaces():
    docs, events = pl.read_parquet(DEV / "docs.parquet"), pl.read_parquet(DEV / "events.parquet")
    check_schema(docs, DOCS, "docs"); check_schema(events, EVENTS, "events")
    assert docs["doc_id"].is_sorted() and docs["doc_id"].is_unique().all() and events["event_id"].is_unique().all()
    assert events["doc_id"].is_in(docs.filter("is_main")["doc_id"].to_list()).all()
