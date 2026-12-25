"""SUE：第四季度推导、最早申报、拆股、同比与缺口。companyfacts 用手写的最小结构。"""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from data.sue import attach, build, changes, company_sue, is_split, periods, quarterly, to_today

D = dt.date
Q = [(3, 31), (6, 30), (9, 30), (12, 31)]


def rec(start, end, val, filed, form="10-Q"):
    return {"start": str(start), "end": str(end), "val": val, "filed": str(filed), "form": form}


def facts(diluted=(), basic=()):
    return {"facts": {"us-gaap": {k: {"units": {"USD/shares": list(v)}} for k, v in (("EarningsPerShareDiluted", diluted), ("EarningsPerShareBasic", basic)) if v}}}


def year(y, q1, q2, q3, total, late=0):
    """一个日历财年：三份 10-Q 和一份 10-K（只有全年值）。"""
    out = [rec(D(y, 3 * i + 1, 1), D(y, *Q[i]), v, D(y, 3 * i + 5, 1)) for i, v in enumerate((q1, q2, q3))]
    return out + [rec(D(y, 1, 1), D(y, 12, 31), total, D(y + 1, 2, 20), "10-K")]


def test_fourth_quarter_is_the_year_minus_three_quarters():
    q = quarterly(periods(facts(year(2019, 1.0, 1.1, 1.2, 5.0)), "EarningsPerShareDiluted", []))
    assert list(q) == [D(2019, *m) for m in Q] and q[D(2019, 12, 31)] == (pytest.approx(1.7), D(2020, 2, 20))


def test_fourth_quarter_reported_in_the_10k_wins_but_a_later_restatement_does_not():
    base = year(2019, 1.0, 1.1, 1.2, 5.0)
    own = rec(D(2019, 10, 1), D(2019, 12, 31), 1.65, D(2020, 2, 20), "10-K")
    later = rec(D(2019, 10, 1), D(2019, 12, 31), 9.0, D(2021, 2, 20), "10-K")
    get = lambda r: quarterly(periods(facts([*base, *r]), "EarningsPerShareDiluted", []))[D(2019, 12, 31)][0]
    assert get([own]) == 1.65 and get([later]) == pytest.approx(1.7)


def test_no_fourth_quarter_when_a_quarter_is_missing():
    assert D(2019, 12, 31) not in quarterly(periods(facts(year(2019, 1.0, 1.1, 1.2, 5.0)[1:]), "EarningsPerShareDiluted", []))


def test_first_filed_value_is_kept_and_half_years_are_ignored():
    r = [rec(D(2020, 1, 1), D(2020, 3, 31), 0.9, D(2021, 5, 1)), rec(D(2020, 1, 1), D(2020, 3, 31), 1.0, D(2020, 5, 1)), rec(D(2020, 1, 1), D(2020, 6, 30), 2.2, D(2020, 8, 1)),
         rec(D(2020, 4, 1), D(2020, 6, 30), 1.2, D(2020, 8, 1), "8-K")]
    assert quarterly(periods(facts(r), "EarningsPerShareDiluted", [])) == {D(2020, 3, 31): (1.0, D(2020, 5, 1))}


@pytest.mark.parametrize("ratio, real", [(2, True), (1.5, True), (0.125, True), (20, True), (1.05, True), (1 / 3, True), (0.3333, True), (1.046, False), (1.0978, False), (1.281, False), (1.253, False), (2.202, False)])
def test_split_ratios(ratio, real):
    assert is_split(ratio) is real


def test_splits_after_the_filing_are_applied():
    s = [(D(2020, 8, 31), 4.0), (D(2021, 1, 1), 1.046)]
    assert to_today(4.0, D(2020, 5, 1), s) == 1.0 and to_today(1.0, D(2020, 8, 31), s) == 1.0
    # 2020 年 8 月 1 拆 4：之前申报的除以 4，之后申报的不动，同比不出现假的下跌
    r = year(2019, 4.0, 4.0, 4.0, 16.0) + [rec(D(2020, 7, 1), D(2020, 9, 30), 1.1, D(2020, 11, 1))]
    ch = changes(quarterly(periods(facts(r), "EarningsPerShareDiluted", s)))
    assert ch[D(2020, 9, 30)][1] == pytest.approx(0.1)


def history(vals, y0=2015):
    """vals：逐季 EPS（整年数）。"""
    out = []
    for i in range(0, len(vals), 4):
        out += year(y0 + i // 4, *vals[i:i + 3], sum(vals[i:i + 4]))
    return out


def test_sue_by_hand():
    v = [1.0, 1.1, 1.2, 1.3, 1.1, 1.3, 1.3, 1.6, 1.3, 1.2, 1.6, 1.7, 1.5, 1.4, 1.7, 2.2]
    rows = {r["period_end"]: r for r in company_sue(facts(history(v)), [])}
    d = [v[i] - v[i - 4] for i in range(4, 16)]
    assert len(rows) == 12 and rows[D(2017, 12, 31)]["sue"] is None                                          # 只有 7 期历史
    assert rows[D(2018, 3, 31)]["sue"] == pytest.approx(d[8] / np.std(d[:8], ddof=1))                         # 标准差不含当期
    assert rows[D(2018, 12, 31)]["sue"] == pytest.approx(d[11] / np.std(d[3:11], ddof=1)) and rows[D(2018, 12, 31)]["filed"] == D(2019, 2, 20)


def test_a_gap_is_not_filled():
    v = [1.0 + 0.01 * i * i for i in range(24)]
    r = [x for x in history(v) if x["end"] != "2017-06-30"]
    rows = {x["period_end"]: x for x in company_sue(facts(r), [])}
    assert D(2017, 6, 30) not in rows and D(2017, 12, 31) not in rows and D(2018, 6, 30) not in rows          # 缺的季度、推不出的第四季度、它的同比
    assert rows[D(2019, 3, 31)]["sue"] is None


def test_basic_eps_fills_in_only_with_its_own_base():
    v = [1.0, 1.1, 1.2, 1.3] * 4
    dil, bas = history(v), history([x + 0.5 for x in v])
    rows = {r["period_end"]: r for r in company_sue(facts([r for r in dil if r["end"] < "2018-01-01"], bas), [])}
    assert rows[D(2017, 9, 30)]["element"] == "diluted" and rows[D(2018, 9, 30)]["element"] == "basic"
    assert rows[D(2018, 9, 30)]["eps_change"] == pytest.approx(0)                                              # 基本减基本


def test_attach_and_build():
    cm = pl.DataFrame({"ticker": ["NEW", "OLD"], "start": [D(2018, 1, 1), D(2015, 1, 1)], "end": [D(2026, 12, 31), D(2017, 12, 31)], "cik": [7, 7]})
    sp = pl.DataFrame({"date": [D(2017, 6, 1), D(2017, 6, 1)], "yf": ["OLD", "NEW"], "ratio": [2.0, 2.0]})
    v = [1.0, 1.1, 1.2, 1.3, 1.1, 1.3, 1.3, 1.6, 1.3, 1.2, 1.6, 1.7, 1.5, 1.4, 1.7, 2.2]
    s = build(lambda c: facts(history(v)), cm, sp, {})
    assert s.filter(pl.col("period_end") == D(2016, 3, 31))["eps"][0] == pytest.approx(0.55)                   # 同一次拆股只算一次
    ev = pl.DataFrame({"event_id": ["b", "a", "c"], "cik": [7, 7, 8], "fiscal_period_end": [D(2018, 6, 29), D(2018, 5, 1), D(2018, 6, 30)]})
    out = attach(ev, s)
    assert out["event_id"].to_list() == ["b", "a", "c"] and out["sue"].is_null().to_list() == [False, True, True]


def test_values_tagged_in_the_wrong_unit_are_skipped():
    bad = rec(D(2020, 1, 1), D(2020, 3, 31), 860_000, D(2020, 5, 1))                      # 0.86 标成百万
    later = rec(D(2020, 1, 1), D(2020, 3, 31), 0.86, D(2021, 5, 1))
    get = lambda r: quarterly(periods(facts(r), "EarningsPerShareDiluted", []))
    assert get([bad]) == {} and get([bad, later]) == {D(2020, 3, 31): (0.86, D(2021, 5, 1))}
