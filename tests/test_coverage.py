"""成分股-日覆盖率：手写小例子。"""
import datetime as dt

import polars as pl

from data.coverage import by_year, member_days, read_prices

D = dt.date


def test_member_day_coverage_by_year(tmp_path):
    days = pl.Series([D(2023, 12, 28), D(2023, 12, 29), D(2024, 1, 2), D(2024, 1, 3)])
    mem = pl.DataFrame({"ticker": ["A", "GONE", "NONE"], "start": [D(2015, 1, 1), D(2015, 1, 1), D(2024, 1, 3)], "end": [D(2026, 12, 31), D(2024, 1, 2), D(2026, 12, 31)]})
    md = member_days(mem, days)
    assert len(md) == 4 + 3 + 1                                                       # 离开成分股之后的日子不算
    (tmp_path / "A.csv").write_text("date,close\n2023-12-28,1\n2023-12-29,1\n2024-01-02,1\n2024-01-03,\n")       # 收盘价为空不算有价格
    (tmp_path / "GONE.csv").write_text("date,close\n2023-12-28,1\n")
    prices = read_prices(tmp_path, {"A", "GONE", "NONE"})
    mcap = pl.DataFrame({"ticker": ["A", "A"], "date": [D(2023, 12, 28), D(2024, 1, 3)]})
    r = {x["year"]: x for x in by_year(md, prices, mcap).to_dicts()}
    assert (r[2023]["member_days"], r[2023]["price"], r[2023]["mcap"], r[2023]["tickers_missing_price"]) == (4, 0.75, 0.25, 1)
    assert (r[2024]["member_days"], r[2024]["price"], r[2024]["mcap"], r[2024]["tickers_missing_price"]) == (4, 0.25, 0.0, 3)      # 有市值但没有价格的那天不算
