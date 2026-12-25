"""CIK 映射：三层来源、按日期拆分、冲突、校验、双重股权、报告。SEC 用假的客户端，不联网。"""
import datetime as dt
import json

import polars as pl
import pytest

import data.cik_map as m
from data.build_universe import SRC_DIR, build_intervals, load_years, members_on
from data.cik_map import (Row, build_map, changed_cik, check_row, coverage, load_overrides, load_share_classes, names_match, parse_overrides,
                          parse_sec_table, representative, resolve, unlisted_share_classes)
from filings.edgar_client import COMPANY_TICKERS
from filings.submissions import company_history

D = dt.date
START, END, AS_OF = D(2015, 1, 1), D(2026, 12, 31), D(2026, 12, 25)
SEC = {"AAPL": (320193, "Apple Inc."), "BRK-B": (1067983, "BERKSHIRE HATHAWAY INC"), "META": (1326801, "Meta Platforms, Inc."),
       "FB": (999, "Some ETF Trust"), "GOOGL": (1652044, "Alphabet Inc."), "GOOG": (1652044, "Alphabet Inc.")}


def ov(**kw):
    return {"cik": 1, "name": "X", "basis": "https://example.invalid", "date": D(2026, 12, 25)} | kw


def columns(rows, doc="x"):
    """[(form, 日期)] → EDGAR 的列式数组。"""
    return {"accessionNumber": [f"a{i}" for i in range(len(rows))], "form": [f for f, _ in rows], "items": [""] * len(rows),
            "acceptanceDateTime": [f"{d}T21:00:00.000Z" for _, d in rows], "filingDate": [str(d) for _, d in rows], "reportDate": [""] * len(rows),
            "primaryDocument": [f"{doc}-{d:%Y%m%d}.htm" if isinstance(d, D) else "" for _, d in rows]}


def sub(first, last, name="X Corp", former=(), periodic=True, doc="x", renamed="2010-01-01"):
    """一家公司的 submissions：首末各一份 8-K，之间每 91 天一份 10-Q（periodic=False 时没有，像还没上市的注册公司）。"""
    a, b = D.fromisoformat(first), D.fromisoformat(last)
    qs = [("10-Q", a + dt.timedelta(days=91 * k)) for k in range(1, (b - a).days // 91 + 1)] if periodic else []
    return {"name": name, "formerNames": [{"name": n, "to": f"{renamed}T04:00:00.000Z"} for n in former], "filings": {"recent": columns([("8-K", b), *reversed(qs), ("8-K", a)], doc), "files": []}}


def test_resolve_order_alias_dot_and_conflict():
    assert resolve("AAPL", SEC, {})[:3] == (320193, "Apple Inc.", "sec_table")
    assert resolve("BRK.B", SEC, {})[0] == 1067983
    cik, name, source, clash = resolve("FB", SEC, {"FB": "META"})
    assert (cik, source) == (1326801, "alias") and "999" in clash                    # 旧代码被别的实体占用：以别名为准并报告
    assert resolve("META", SEC, {"FB": "META"})[3] is None
    assert resolve("GONE", SEC, {}) == (None, None, None, None)
    assert resolve("BK", SEC, {"BK": "BNY"})[0] is None                              # 别名指向的代码也不在表里


def test_overrides_split_an_interval_by_date():
    """GOOGL 在 2015-10 前是 Google Inc.，之后是 Alphabet：手工只写旧的一段，其余仍按代码表。"""
    o = parse_overrides([ov(ticker="GOOGL", cik=1288776, name="Google Inc.", end=D(2015, 10, 1))])
    rows = build_map([("GOOGL", START, END), ("AAPL", START, END)], SEC, {}, o)
    assert [(r.ticker, r.start, r.end, r.cik, r.source) for r in rows] == [
        ("AAPL", START, END, 320193, "sec_table"), ("GOOGL", START, D(2015, 10, 1), 1288776, "override"), ("GOOGL", D(2015, 10, 2), END, 1652044, "sec_table")]
    assert "conflict" in rows[1].issues[0] and not rows[2].issues
    assert changed_cik(rows) == {"GOOGL": [1288776, 1652044]}


def test_override_in_the_middle_and_gap_between_memberships():
    o = parse_overrides([ov(ticker="DOW", cik=29915, end=D(2017, 8, 31)), ov(ticker="ZZ", cik=7, start=D(2018, 1, 1), end=D(2018, 12, 31))])
    rows = build_map([("DOW", START, D(2017, 8, 31)), ("DOW", D(2019, 4, 2), END), ("ZZ", START, END)], {"DOW": (1751788, "DOW INC.")}, {}, o)
    assert [(r.cik, r.source) for r in rows if r.ticker == "DOW"] == [(29915, "override"), (1751788, "sec_table")]
    zz = [r for r in rows if r.ticker == "ZZ"]
    assert [r.cik for r in zz] == [None, 7, None]
    assert zz[0].start == START and zz[-1].end == END and all(a.end + dt.timedelta(days=1) == b.start for a, b in zip(zz, zz[1:]))   # 拼起来等于原区间


@pytest.mark.parametrize("items, msg", [
    ([{"ticker": "A", "cik": 1}], "lacks"),
    ([ov(ticker="A", end=D(2020, 1, 1)), ov(ticker="A", start=D(2020, 1, 1))], "overlapping"),
    ([ov(ticker="A", start=D(2020, 1, 2), end=D(2020, 1, 1))], "after end")])
def test_bad_overrides_are_rejected(items, msg):
    with pytest.raises(ValueError, match=msg):
        parse_overrides(items)


def test_unused_override_is_an_error():
    with pytest.raises(ValueError, match="no membership interval"):
        build_map([("AAPL", START, END)], SEC, {}, parse_overrides([ov(ticker="APPL")]))      # 拼错代码不能悄悄失效


def test_names_match_ignores_form_and_state_but_not_the_company():
    assert names_match("Dow Chemical Co", ["DOW CHEMICAL CO /DE/"]) and names_match("The Kroger Co.", ["KROGER CO"])
    assert names_match("United Technologies Corp", ["RTX Corp", "UNITED TECHNOLOGIES CORP /DE/"])       # 曾用名
    assert not names_match("Dow Chemical Co", ["DOW INC."]) and not names_match("Altera Corp", ["Altair Engineering Inc."])


def history(s):
    return company_history(lambda name: json.dumps(s).encode(), 1)


def test_company_history_joins_older_files():
    s = sub("2023-01-05", "2026-12-01")
    s["filings"]["files"] = [{"name": "CIK0000000001-submissions-001.json"}]
    older = columns([("8-K", "2001-02-03")])
    head, h = company_history(lambda name: json.dumps(older if "submissions" in name else s).encode(), 1)
    assert head["name"] == "X Corp" and h["filing_date"].min() == D(2001, 2, 3) and h["ts_utc"][-1] == dt.datetime(2001, 2, 3, 21, 0)
    with pytest.raises(FileNotFoundError):                                           # 列出的附加文件缺失不能当成没有更早的申报
        company_history(lambda name: None if "submissions" in name else json.dumps(s).encode(), 1)
    assert company_history(lambda name: None, 1)[0] is None


def test_check_row():
    def issues(row, s):
        return check_row(row, *history(s), AS_OF)
    ok = Row("X", START, END, 1, "X", "sec_table")
    assert issues(ok, sub("2005-01-01", "2026-12-01")) == []
    assert issues(ok, sub("2005-01-01", "2026-10-01")) == []                          # 季度申报的正常间隔
    assert "after" in issues(ok, sub("2017-03-01", "2026-12-01"))[0]                  # 代码现在属于后来才上市的公司
    assert "before" in issues(ok, sub("2005-01-01", "2020-05-01"))[0]
    gone = Row("B", START, D(2016, 6, 1), 2, "Old Name Inc", "override")
    assert issues(gone, sub("2005-01-01", "2016-06-10", name="New Name Inc", former=["OLD NAME INC"])) == []
    assert "name mismatch" in issues(gone, sub("2005-01-01", "2016-06-10", name="Other Inc"))[0]
    # 注册得早、但当时没有上市的公司接手了旧代码：首末日期都覆盖，靠定期报告识别（PARA）
    para = Row("PARA", D(2022, 2, 17), D(2025, 8, 7), 3, "Parabolic", "sec_table")
    assert issues(para, sub("2020-09-01", "2026-12-01", periodic=False)) == ["only 0 of about 16 periodic reports while in the index"]
    assert issues(Row("NEW", D(2026, 12, 21), END, 4, "", "sec_table"), sub("2020-09-01", "2026-12-20", doc="new")) == []      # 刚加入的看加入前一季
    assert check_row(ok, None, history(sub("2005-01-01", "2026-12-01"))[1], AS_OF) == ["no EDGAR submissions for this CIK"]


def test_recycled_code_of_a_company_that_was_already_listed():
    """派拉蒙的 PARA：现在的持有者 2020 年就上市（代码 BNZI），2026-10 改名后才接手。首末日期和定期报告都正常。"""
    para = Row("PARA", D(2022, 2, 17), D(2025, 8, 7), 3, "Parabolic", "sec_table")
    now = sub("2020-10-23", "2026-12-18", "Parabolic Technologies, Inc.", ["Banzai International, Inc."], doc="bnzi", renamed="2026-10-22")
    assert check_row(para, *history(now), AS_OF) == ["check: company was renamed on 2026-10-22, after the interval ended", "check: reports in this period are named bnzi-*"]
    old = sub("1995-01-01", "2026-12-18", "Paramount Global", ["ViacomCBS Inc."], doc="para", renamed="2022-02-16")
    assert check_row(para, *history(old), AS_OF) == []
    assert check_row(Row("GOOGL", D(2016, 1, 1), END, 4, "", "sec_table"), *history(sub("2015-10-02", "2026-12-18", doc="goog")), AS_OF) == []
    assert check_row(Row("BRK.B", START, END, 5, "", "sec_table"), *history(sub("2000-01-01", "2026-12-18", doc="brka")), AS_OF) == []


def test_representative_only_when_both_are_in_the_pool():
    c = load_share_classes()
    assert representative("GOOG", {"GOOG", "GOOGL"}, c) == "GOOGL" and representative("GOOGL", {"GOOG", "GOOGL"}, c) == "GOOGL"
    assert representative("UA", {"UA"}, c) == "UA" and representative("AAPL", {"AAPL"}, c) == "AAPL"


def test_share_class_config_matches_membership():
    """配置里的每一对都确实同时在池过；链式配置（代表股票自己又有代表）不允许。"""
    iv = build_intervals(load_years(SRC_DIR, START, END), START, END)
    c = load_share_classes()
    assert c == {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA", "UA": "UAA", "DISCK": "DISCA", "CMCSK": "CMCSA", "KORS": "CPRI"} and not set(c) & set(c.values())
    for a, b in c.items():
        assert any(x.ticker == a and y.ticker == b and x.start <= y.end and y.start <= x.end for x in iv for y in iv), (a, b)


def test_unlisted_share_classes_are_found():
    rows = [Row("GOOG", START, END, 5, "", ""), Row("GOOGL", START, END, 5, "", ""), Row("QA", START, D(2016, 1, 1), 6, "", ""), Row("QB", D(2015, 6, 1), END, 6, "", ""),
            Row("FB", START, D(2022, 6, 8), 7, "", ""), Row("META", D(2022, 6, 9), END, 7, "", "")]
    assert unlisted_share_classes(rows, load_share_classes()) == [(6, "QA", "QB", D(2015, 6, 1), D(2016, 1, 1))]      # 先后相接的改名不算


def test_coverage_counts_whole_intervals_and_overlapping_prices():
    rows = [Row("A", START, D(2016, 1, 1), 1, "", ""), Row("A", D(2016, 1, 2), END, None, None, None),              # 同一区间，一段没有 CIK → 不算有
            Row("SNDK", START, D(2016, 5, 11), None, None, None), Row("SNDK", D(2025, 11, 28), END, 3, "", "")]
    spans = {"A": (D(2014, 6, 2), AS_OF), "SNDK": (D(2025, 2, 13), AS_OF)}
    assert coverage(rows, spans) == {"intervals": 3, "with_cik": 1, "priced": 2, "priced_with_cik": 1}               # 旧 SNDK 区间没有价格


def test_committed_overrides_file_is_valid():
    load_overrides()


class FakeSec:
    def __init__(self, book):
        self.book, self.asked = book, []

    def get(self, url, cache=None, refresh=False):
        self.asked.append(url)
        return self.book.get(url)


def test_run_end_to_end_with_fake_client(tmp_path, monkeypatch):
    table = {str(i): {"cik_str": c, "ticker": t, "title": n} for i, (t, (c, n)) in enumerate(SEC.items())}
    book, subs = {COMPANY_TICKERS: json.dumps(table).encode()}, {}
    for cik, s in {320193: sub("1994-01-26", "2026-12-01", "Apple Inc.", doc="aapl"), 1326801: sub("2005-01-01", "2026-12-01", "Meta Platforms, Inc.", ["Facebook Inc"], doc="meta"),
                   1652044: sub("2015-08-10", "2026-12-01", "Alphabet Inc.", doc="goog")}.items():
        subs[f"CIK{cik:010d}.json"] = json.dumps(s).encode()
    pl.DataFrame({"ticker": ["AAPL", "FB", "META", "GOOG", "GOOGL", "GONE"], "start": [START, START, D(2022, 6, 9), START, START, START],
                  "end": [END, D(2022, 6, 8), END, END, END, D(2016, 1, 1)]}).write_parquet(tmp_path / "mem.parquet")
    (tmp_path / "prices").mkdir()
    for t in ("AAPL", "GONE"):
        (tmp_path / "prices" / f"{t}.csv").write_text("date,close\n2015-01-02,1\n2015-12-31,1\n")
    monkeypatch.setattr(m, "load_aliases", lambda: {"FB": "META"})
    monkeypatch.setattr(m, "load_overrides", lambda: [])
    client = FakeSec(book)
    m.run(client, subs.get, tmp_path / "mem.parquet", tmp_path / "prices", tmp_path / "sec", tmp_path / "o" / "cik_map.parquet", tmp_path / "res", AS_OF)
    assert client.asked == [COMPANY_TICKERS]
    df = pl.read_parquet(tmp_path / "o" / "cik_map.parquet")
    assert df.columns == ["ticker", "start", "end", "cik", "name", "source", "issues"] and len(df) == 6
    got = {r["ticker"]: r for r in df.to_dicts()}
    assert got["AAPL"]["issues"] == "" and "conflict" in got["FB"]["issues"] and got["GONE"]["cik"] is None
    assert "first filing 2015-08-10" in got["GOOGL"]["issues"]                       # 提示需要为 Google Inc. 那一段补手工映射
    md = (tmp_path / "res" / "cik_coverage.md").read_text()
    assert "其中有 CIK 的比例：50.0%" in md and "有价格：GONE" in md
    assert pl.read_csv(tmp_path / "res" / "cik_unmapped.csv").to_dicts() == [{"ticker": "GONE", "start": "2015-01-01", "end": "2016-01-01", "has_price": True}]


def test_parse_sec_table():
    assert parse_sec_table(b'{"0":{"cik_str":320193,"ticker":"aapl","title":"Apple Inc."}}') == {"AAPL": (320193, "Apple Inc.")}
