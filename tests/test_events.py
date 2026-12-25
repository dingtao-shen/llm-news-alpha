import datetime as dt

import polars as pl

from filings.events import add_in_sp500


def test_in_sp500_uses_day0_and_all_intervals():
    d = dt.date
    ev = pl.DataFrame({"event_id": ["B:1", "A:1", "A:2", "A:3", "C:1"], "ticker": ["B", "A", "A", "A", "C"],
                       "day0": [d(2020, 1, 6), d(2019, 12, 31), d(2020, 6, 1), d(2021, 3, 1), d(2020, 1, 6)]})
    mem = pl.DataFrame({"ticker": ["A", "A", "B"], "start": [d(2015, 1, 1), d(2021, 1, 1), d(2020, 1, 6)], "end": [d(2019, 12, 31), d(2026, 12, 31), d(2020, 1, 6)]})
    out = add_in_sp500(ev, mem)
    assert out["event_id"].to_list() == ev["event_id"].to_list()                 # 行序不变
    assert out["in_sp500"].to_list() == [True, True, False, True, False]         # 区间含两端；两段之间不算；不在表里不算
