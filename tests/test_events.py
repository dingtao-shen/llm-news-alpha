"""事件表：事件日边界、时段、合并、修订稿、财季与预告的区分、是否在池。"""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from filings.align import event_days
from filings.events import build_events, content_role, fiscal_period, group, has_statements, load_rules, main_sample, timing
from filings.schema import DOCS, EVENTS

D, T = dt.date, dt.datetime
RULES = load_rules()
HOLIDAYS = np.array(["2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03"], dtype="datetime64[D]")
CAL = np.arange("2019-12-02", "2020-12-01", dtype="datetime64[D]")
CAL = CAL[np.is_busday(CAL, holidays=HOLIDAYS)]
BODY = "The company today reported results for its first quarter ended March 31, 2020. " * 10


def docs(*rows):
    """rows: (受理号, cik, ticker, form, UTC 受理时间, 标题[, 正文])"""
    out = []
    for a, cik, ticker, form, ts, title, *body in rows:
        text = body[0] if body else BODY
        out.append({"doc_id": f"{a}:EX-99.1", "ticker": ticker, "cik": cik, "accession": a, "form": form, "items": "2.02", "exhibit_type": "EX-99.1", "ts_utc": ts, "title": title,
                    "body": text, "body_chars": len(text), "table_chars": 0, "url": "u", "is_main": True})
    return pl.DataFrame(out, schema=DOCS)


PERIODS = pl.DataFrame({"cik": [1, 1, 1], "period_end": [D(2019, 12, 31), D(2020, 3, 31), D(2020, 6, 30)]})
MEMBERS = pl.DataFrame({"ticker": ["A", "B"], "start": [D(2015, 1, 1)] * 2, "end": [D(2020, 7, 31), D(2026, 12, 31)]})
Q1 = "Example Reports First Quarter Results"


def build(*rows, late=frozenset()):
    return build_events(docs(*rows), PERIODS, MEMBERS, CAL, RULES, late)


@pytest.mark.parametrize("utc, day0, when", [
    (T(2020, 4, 28, 19, 59, 59), D(2020, 4, 28), "intraday"),         # 美东 15:59:59（夏令时）
    (T(2020, 4, 28, 20, 0, 0), D(2020, 4, 29), "after_hours"),        # 16:00 整归下一交易日
    (T(2020, 1, 28, 20, 59, 59), D(2020, 1, 28), "intraday"),         # 冬令时的 15:59:59
    (T(2020, 1, 28, 21, 0, 0), D(2020, 1, 29), "after_hours"),
    (T(2020, 4, 28, 13, 29, 59), D(2020, 4, 28), "pre_market"),       # 9:29:59
    (T(2020, 4, 28, 13, 30, 0), D(2020, 4, 28), "intraday"),
    (T(2020, 4, 25, 14, 0, 0), D(2020, 4, 27), "after_hours"),        # 周六上午
    (T(2020, 4, 10, 12, 0, 0), D(2020, 4, 13), "after_hours"),        # 耶稣受难日休市
    (T(2020, 4, 9, 20, 30, 0), D(2020, 4, 13), "after_hours"),        # 休市前一天盘后
    (T(2020, 3, 6, 20, 30, 0), D(2020, 3, 6), "intraday"),            # 换夏令时前的周五：15:30
    (T(2020, 3, 9, 20, 30, 0), D(2020, 3, 10), "after_hours"),        # 换夏令时后的周一：同样的 UTC 已是 16:30
])
def test_event_day_and_timing(utc, day0, when):
    e, _ = build(("x", 1, "A", "8-K", utc, Q1))
    assert (e["day0"][0], e["timing"][0]) == (day0, when)


def test_outside_calendar_is_dropped_and_counted():
    e, st = build(("a", 1, "A", "8-K", T(2020, 11, 30, 22, 0), Q1), ("b", 1, "A", "8-K", T(2020, 4, 28, 12, 0), Q1), ("c", 1, "A", "8-K", T(2019, 11, 1, 12, 0), Q1))
    assert e["accession"].to_list() == ["b"] and st["outside_calendar"] == 2
    assert timing(T(2020, 4, 28, 8, 0), D(2020, 4, 28)) == "pre_market" and np.isnat(event_days(np.array(["2030-01-01"], dtype="datetime64[s]"), CAL))[0]


def filings(*rows):
    """rows: (事件日的交易日序号, role[, 财季])"""
    return [{"pos": p, "role": role, "fiscal_period_end": q[0] if q else D(2020, 3, 31), "merged": 0} for p, role, *q in rows]


def summary(events):
    return [(r["pos"], r["role"], r["merged"]) for r in events]


def test_merge_window_does_not_chain():
    assert summary(group(filings(*[(p, "other") for p in (10, 13, 16, 17, 20)]), 3)[0]) == [(10, "other", 1), (16, "other", 1), (20, "other", 0)]
    assert group([], 3)[0] == [] and summary(group(filings((5, "other"), (5, "other")), 0)[0]) == [(5, "other", 1)]


def test_an_official_release_is_not_swallowed_by_an_earlier_filing():
    ev, n = group(filings((10, "other"), (11, "official"), (12, "other")), 3)              # 前一天换 CEO 的 8-K
    assert summary(ev) == [(10, "other", 0), (11, "official", 1)] and n == {"official_merged": 0, "replaced": 0}
    ev, n = group(filings((10, "prelim"), (10, "official")), 3)                            # 同一事件日：正式稿取代
    assert summary(ev) == [(10, "official", 1)] and n["replaced"] == 1
    ev, n = group(filings((10, "official"), (12, "official"), (30, "official"), (75, "official", D(2020, 6, 30))), 3)
    assert summary(ev) == [(10, "official", 1), (30, "repeat", 0), (75, "official", 0)] and n["official_merged"] == 1


def test_filings_within_three_trading_days_become_the_earliest():
    e, st = build(("a", 1, "A", "8-K", T(2020, 4, 24, 12, 0), Q1), ("b", 1, "A", "8-K", T(2020, 4, 29, 12, 0), Q1),      # 周五到下周三：3 个交易日
                  ("c", 1, "A", "8-K", T(2020, 4, 30, 12, 0), Q1), ("d", 2, "B", "8-K", T(2020, 4, 24, 12, 0), Q1))
    assert e.sort("accession")["accession"].to_list() == ["a", "c", "d"] and e.filter(pl.col("accession") == "a")["merged"][0] == 1
    assert st["merged_filings"] == 1 and e.filter(pl.col("accession") == "c")["role"][0] == "repeat"      # c 仍在同一财季，正式稿已有


def test_amendments_are_flagged_and_never_in_the_main_sample():
    e, st = build(("a", 1, "A", "8-K", T(2020, 4, 28, 12, 0), Q1), ("b", 1, "A", "8-K/A", T(2020, 4, 28, 15, 0), Q1), ("c", 1, "A", "8-K/A", T(2020, 5, 15, 12, 0), Q1),
                  ("d", 2, "B", "8-K/A", T(2020, 4, 27, 12, 0), Q1), ("e", 2, "B", "8-K", T(2020, 4, 28, 12, 0), Q1))
    assert e.select("accession", "is_amendment").sort("accession").rows() == [("a", False), ("c", True), ("d", True), ("e", False)]   # b 与原稿同一事件日，不单列
    assert main_sample(e)["accession"].sort().to_list() == ["a", "e"]                                                                  # 先到的 8-K/A 不会吞掉原稿
    assert st["amendments"] == 2


def test_preannouncement_then_official_release():
    e, _ = build(("a", 1, "A", "8-K", T(2020, 4, 8, 12, 0), "Example Announces Preliminary First Quarter Results"), ("b", 1, "A", "8-K", T(2020, 4, 28, 12, 0), Q1),
                 ("c", 1, "A", "8-K", T(2020, 5, 20, 12, 0), "Example Reports Recast First Quarter Results"), ("d", 1, "A", "8-K", T(2020, 7, 28, 12, 0), "Example Reports Second Quarter Results"))
    assert e["role"].to_list() == ["prelim", "official", "repeat", "official"] and e["is_prelim"].to_list() == [True, False, True, False]
    assert e["fiscal_period_end"].to_list() == [D(2020, 3, 31)] * 3 + [D(2020, 6, 30)]


@pytest.mark.parametrize("title, role", [
    ("ROSS STORES REPORTS FIRST QUARTER EARNINGS, PROVIDES SECOND QUARTER 2018 GUIDANCE", "official"),
    ("Microsoft Cloud Powers Third Quarter Results", "official"),
    ("CON EDISON REPORTS 2015 EARNINGS", "official"),
    ("SOUTHWEST AIRLINES REPORTS MARCH TRAFFIC", "prelim"),
    ("CHICAGO, April 9, 2018 – United Airlines (UAL) today reported March 2018 operational results.", "prelim"),
    ("United Airlines to Hold Live Webcast of Second-Quarter 2018 Financial Results", "prelim"),
    ("Example Raises Full-Year 2020 Guidance", "prelim"),
    ("MACY'S, INC. EXPECTS FULL-YEAR 2014 EARNINGS PER SHARE TO EXCEED PREVIOUS GUIDANCE", "prelim"),
    ("COSTCO WHOLESALE CORPORATION REPORTS FEBRUARY SALES RESULTS", "prelim"),
    ("COSTCO WHOLESALE CORPORATION REPORTS SECOND QUARTER AND YEAR-TO-DATE OPERATING RESULTS FOR FISCAL 2019 AND FEBRUARY SALES RESULTS", "official"),
    ("PROGRESSIVE REPORTS FEBRUARY RESULTS", "prelim"),
    ("PROGRESSIVE REPORTS MARCH RESULTS", "official"),                # 按月公布的公司，季末月即季报
])
def test_roles_from_real_titles(title, role):
    assert content_role(title, "", D(2018, 3, 31), RULES) == role


def test_the_lead_sentence_overrides_a_vague_title():
    lead = "CHICAGO, Oct. 15, 2019 – United Airlines (UAL) today announced its third-quarter 2019 financial results, including pre-tax earnings of $1.3 billion. The company raised its outlook."
    for title in ("United Airlines Raises Full Year 2019", "United Airlines Expects To Deliver Peer-Leading Pre-Tax Margin Growth During First-Quarter 2019", ""):
        assert content_role(title, lead, None, RULES) == "official"
    assert content_role("", lead.replace("today announced its", "today announced preliminary"), None, RULES) == "other"
    notice = "CHICAGO, July 6, 2018 – United Airlines today announced that it will hold a conference call to discuss second-quarter 2018 financial results."
    assert content_role("Investor Relations", notice, None, RULES) == "other"
    assert content_role("Example Announces Preliminary First Quarter Results", lead, None, RULES) == "prelim"


RELEASE = "NEW YORK, April 28, 2020 – Example Inc. today reported financial results for the first quarter ended March 31, 2020. " + "Revenue grew. " * 100
PLAIN = "Our teams delivered in the first quarter while the industry faced a difficult market. " * 20


@pytest.mark.parametrize("title, body, tables, role", [
    # 标题写着 preliminary / estimated 的正式稿附有完整报表；真正的预告只有一张简表
    ("JUNIPER NETWORKS REPORTS PRELIMINARY FIRST QUARTER 2020 FINANCIAL RESULTS", RELEASE, 9000, "official"),
    ("Hess Reports Estimated Results for the First Quarter of 2020", RELEASE, 9000, "official"),
    ("Example Announces Preliminary First Quarter 2020 Results", RELEASE, 3000, "prelim"),
    ("Example Announces Preliminary First Quarter 2020 Results", RELEASE, 0, "prelim"),
    # "好于预期"不是预告
    ("Example Reports Better-Than-Expected First Quarter Results", "", 0, "official"),
    ("Example Reports First Quarter Results Above Guidance", "", 0, "official"),
    ("Example Reports Strong 2020 First Quarter and Raises Guidance", RELEASE, 0, "official"),
    ("Example Raises Full-Year Guidance", "NEW YORK – Example Inc. today raised its outlook for 2020.", 0, "prelim"),
    # 没有常规标题：股东信、"Q1 2021 Update"、直接列要点
    ("", "Fellow shareholders, " + PLAIN, 6000, "official"),
    ("Q1 2020 Update", PLAIN, 6000, "official"),
    ("Q1 2020 Update", PLAIN, 0, "other"),
    ("Example Vehicle Production & Deliveries and Date for Financial Results & Webcast for First Quarter 2020", PLAIN, 0, "prelim"),
    # 会议通知和正式稿写在同一个标题里
    ("J.B. HUNT REPORTS EARNINGS FOR THE FIRST QUARTER 2020 AND SCHEDULES CONFERENCE CALL", RELEASE, 7000, "official"),
    ("Example Announces Date of First Quarter 2020 Results", "", 0, "prelim"),
    ("Travelers Reports First Quarter and Year-to-Date Results", RELEASE, 0, "official"),
    # 别的主题
    ("Example Announces Agreement to Acquire Another Company", PLAIN, 0, "other"),
    ("Example Completes Acquisition; Agrees to Acquire Another; Reports First-Quarter Results", "", 0, "official"),
    ("Example Announces First Quarter Catastrophe Losses", PLAIN, 0, "other"),
    # 补充材料、重述：里面有业绩稿导语的才算
    ("Supplemental Financial Information", "Table of contents. " + RELEASE, 20000, "official"),
    ("Supplemental Segment Information (Revised)", PLAIN, 20000, "other"),
    ("", "Prior periods have been recast for the new segments in the first quarter. " + PLAIN, 20000, "other"),
    # 定稿后补的：DLR 的 "announced today"，BAC、TSLA 的整页图片附件只有目录或首页要点
    ("Table of Contents Third Quarter 2020", "Financial Supplement. " + PLAIN + "Digital Realty (NYSE: DLR) announced today financial results for the third quarter of 2020. " + PLAIN, 46000, "official"),
    ("Table of Contents Third Quarter 2020", "Financial Supplement. " + PLAIN, 46000, "other"),
    ("", "1 Q4-21 Financial Highlights1 Q4-21 Business Segment Highlights1,2(A) Consumer Banking Global Markets " + PLAIN * 3, 0, "official"),
    ("1 2Q26 Financial Highlights3(B) 2Q26 Business Segment Highlights", "• Net income of $3.3 billion " + PLAIN * 3, 0, "official"),
    ("Q1 2021 Update Exhibit 99.1", "Highlights 03 Financial Summary 04 Operational Summary 06 Outlook 10 Photos 11 Key Metrics 21 Financial Statements 23 Additional Information 29 " + PLAIN * 3, 90, "official"),
    ("", "Highlights 03 Financial Summary 04 Operational Summary 06 Outlook 10 Financial Statements 23", 0, "other"),                      # 只有目录
    # 快报写着正式业绩还在后面：特斯拉的交付量、Gap 的季度销售
    ("Thank you to all our customers, employees and supporters who helped us achieve these results.", "Tesla will post its financial results for the first quarter of 2025 after market close on Tuesday, April 22, 2025.", 129, "prelim"),
    ("GAP INC. REPORTS JULY AND SECOND QUARTER SALES RESULTS", "Net sales were $3.85 billion for the second quarter. Gap Inc. will release its second quarter earnings results on August 18.", 420, "prelim"),
    ("Example Reports First Quarter Results", RELEASE + "Example will report second quarter results in July.", 9000, "official"),       # 附有报表的正式稿不受影响
    ("(1) Definitions of reported and comparable, as well as reconciliations, are contained elsewhere", PLAIN, 14000, "official"),      # 拿到脚注当标题
])
def test_roles_that_depend_on_the_statements(title, body, tables, role):
    assert content_role(title, body, None, RULES, tables) == role


def test_statements_named_in_a_page_long_text():
    names = "Consolidated Statements of Operations. Consolidated Balance Sheets. Consolidated Statements of Cash Flows. "
    assert has_statements(names + "x " * 6000, 0, RULES) and not has_statements(names, 0, RULES)
    assert not has_statements("Consolidated Statements of Operations. Consolidated Balance Sheets. " + "x " * 6000, 0, RULES)
    assert has_statements("", RULES.min_statement_chars, RULES) and not has_statements("", RULES.min_statement_chars - 1, RULES)


def test_role_from_the_body_when_there_is_no_title():
    berkshire = "Berkshire’s operating results for the second quarter and first six months of 2021 and 2020 are summarized in the following paragraphs."
    assert content_role("", berkshire, None, RULES) == "official"
    assert content_role("", "Berkshire’s operating results for the first quarters of 2020 and 2019 are summarized in the following paragraphs.", None, RULES) == "official"
    assert content_role("", "Ford announced its outlook for the first quarter and will provide guidance next week.", None, RULES) == "other"
    assert content_role("Condensed Consolidated Statement of Income", "As recast for the adoption of new accounting standards.", None, RULES) == "other"


def test_fiscal_period():
    ends = [D(2020, 3, 31), D(2020, 6, 30)]
    assert fiscal_period(D(2020, 4, 20), ends, 125) == D(2020, 3, 31) and fiscal_period(D(2020, 6, 30), ends, 125) == D(2020, 3, 31)
    assert fiscal_period(D(2020, 3, 1), ends, 125) is None and fiscal_period(D(2021, 1, 20), ends, 125) is None        # 期末日还没有申报：留空，不猜


def test_role_does_not_depend_on_later_filings():
    """加入后来的申报，不改变已有事件的角色（同一事件日内除外，见 group）。"""
    rows = [("a", 1, "A", "8-K", T(2020, 4, 8, 12, 0), "Example Provides Business Update"), ("b", 1, "A", "8-K", T(2020, 4, 28, 12, 0), Q1), ("c", 1, "A", "8-K", T(2020, 5, 20, 12, 0), Q1)]
    full = dict(build(*rows)[0].select("accession", "role").iter_rows())
    for k in (1, 2):
        part = dict(build(*rows[:k])[0].select("accession", "role").iter_rows())
        assert part == {a: full[a] for a in part}


def test_membership_late_flag_and_schema():
    e, _ = build(("a", 1, "A", "8-K", T(2020, 7, 31, 12, 0), Q1), ("b", 1, "A", "8-K", T(2020, 8, 20, 12, 0), Q1), ("d", 2, "B", "8-K", T(2020, 8, 20, 12, 0), Q1), late={"B"})
    assert e.select("accession", "in_sp500", "late_filing").sort("accession").rows() == [("a", True, False), ("b", False, False), ("d", True, True)]
    assert list(e.columns)[: len(EVENTS)] == list(EVENTS) and e["event_id"][0] == "A:2020-07-31" and e.filter(pl.col("ticker") == "B")["fiscal_period_end"][0] is None
