import datetime as dt
import json
import sys
import types

import pandas as pd
import polars as pl
import pytest

import data.market_cap as m
from data.market_cap import cik_windows, daily_market_cap, drop_scale_errors, shares_records, shares_today_basis
from filings.edgar_client import COMPANY_FACTS

D = dt.date


def test_shares_records_and_split_basis():
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2019-12-31", "filed": "2020-01-30", "val": 4000},
        {"end": "2019-12-31", "filed": "2020-02-15", "val": 4001},      # 同一 end 的后续重复 → 取最早 filed
        {"end": "2020-09-30", "filed": "2020-10-30", "val": 16000},
        {"end": "2021-03-31", "filed": "2021-04-30", "val": 16000000},  # 按千股填报的量级错误 → 剔除
        {"end": "2021-06-30", "filed": "2021-07-30", "val": 12000},     # 两个股票类别同一文件分别披露 → 求和
        {"end": "2021-06-30", "filed": "2021-07-30", "val": 4000},
    ]}}}}}
    rec, element = shares_records(facts)
    assert element == "dei:EntityCommonStockSharesOutstanding"
    assert rec["val"].tolist() == [4000, 16000, 16000000, 16000]
    splits = pd.DataFrame({"date": [pd.Timestamp("2020-08-31")], "yf": ["X"], "ratio": [4.0]})
    rec = drop_scale_errors(shares_today_basis(rec, splits))
    assert rec["val_today"].tolist() == [16000.0, 16000.0, 16000.0]     # 拆股前申报的披露换算到今日口径；量级错误在换算后剔除
    # 期末在拆股前、申报在拆股后的披露已按拆股后口径列报，不再乘拆股比例
    r2 = pd.DataFrame({"end": pd.to_datetime(["2020-06-30"]), "filed": pd.to_datetime(["2020-09-15"]), "val": [16000]})
    assert shares_today_basis(r2, splits)["val_today"].tolist() == [16000.0]


def test_fallback_to_consolidated_element():
    facts = {"facts": {"dei": {}, "us-gaap": {"CommonStockSharesOutstanding": {"units": {"shares": [
        {"end": f"20{y}-12-31", "filed": f"20{y + 1}-02-01", "val": 100 + y, "form": "10-K"} for y in range(15, 21)]}}}}}
    rec, element = shares_records(facts)
    assert element == "us-gaap:CommonStockSharesOutstanding" and len(rec) == 6


def test_daily_market_cap_asof_filed():
    px = pd.DataFrame({"date": pd.to_datetime(["2020-01-29", "2020-01-30", "2020-02-03"]), "close": [10.0, 10.0, 20.0], "volume": [1, 1, 1]})
    rec = pd.DataFrame({"end": pd.to_datetime(["2019-12-31"]), "filed": pd.to_datetime(["2020-01-30"]), "val": [100], "val_today": [100.0]})
    d = daily_market_cap(px, rec)
    assert pd.isna(d.loc[0, "mcap"]) and d.loc[1, "mcap"] == 1000.0 and d.loc[2, "mcap"] == 2000.0   # filed 当天起生效


def dei(rows):
    return {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": e, "filed": f, "val": v} for e, f, v in rows]}}}}}


def quarters(first_year, n, val):
    return [(f"{first_year + i // 4}-{3 * (i % 4) + 1:02d}-15", f"{first_year + i // 4}-{3 * (i % 4) + 1:02d}-28", val) for i in range(n)]


def test_cik_windows_cut_where_the_company_changes():
    df = pl.DataFrame({"ticker": ["DOW", "DOW", "AAPL", "EQT", "EQT", "NA"],
                       "start": [D(2015, 1, 1), D(2019, 4, 2), D(2015, 1, 1), D(2015, 1, 1), D(2022, 10, 3), D(2015, 1, 1)],
                       "cik": [29915, 1751788, 320193, 33213, 33213, None]})
    w = cik_windows(df)
    assert w["DOW"] == [(29915, pd.Timestamp.min, pd.Timestamp("2019-04-01")), (1751788, pd.Timestamp("2019-04-02"), pd.Timestamp.max)]
    assert w["AAPL"] == [(320193, pd.Timestamp.min, pd.Timestamp.max)] and len(w["EQT"]) == 1 and "NA" not in w


class FakeSec:
    def __init__(self, facts):
        self.book = {COMPANY_FACTS.format(cik=c): json.dumps(f).encode() for c, f in facts.items()}

    def get(self, url, cache=None, refresh=False):
        return self.book.get(url)


def test_run_uses_each_company_only_in_its_own_window(tmp_path, monkeypatch):
    """T 在 2018-01-01 换了公司：旧公司 1000 股，新公司 50 股（相差 20 倍，合在一起会被当成量级错误）。新公司更早的披露不能用到旧公司的时期。"""
    prices = tmp_path / "prices"; prices.mkdir()
    days = pd.bdate_range("2015-01-01", "2019-12-31")
    for t in ("T", "NOCIK", "NOFACTS", "SPY"):
        pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "close": 2.0, "volume": 10}).to_csv(prices / f"{t}.csv", index=False)
    pl.DataFrame({"ticker": ["T", "T", "NOCIK", "NOFACTS"], "start": [D(2015, 1, 1), D(2018, 1, 1), D(2015, 1, 1), D(2015, 1, 1)], "cik": [1, 2, None, 3]},
                 schema={"ticker": pl.Utf8, "start": pl.Date, "cik": pl.Int64}).write_parquet(tmp_path / "map.parquet")
    client = FakeSec({1: dei(quarters(2014, 20, 1000)), 2: dei(quarters(2016, 16, 50))})
    asked = []
    monkeypatch.setattr(m, "fetch_splits", lambda syms, a, b: asked.append((syms, b)) or pd.DataFrame({"date": pd.to_datetime([]), "yf": [], "ratio": []}))
    m.run(client, prices, tmp_path / "map.parquet", tmp_path / "sec", tmp_path / "o" / "mc.parquet", tmp_path / "res", "2015-01-01")
    df = pl.read_parquet(tmp_path / "o" / "mc.parquet")
    assert df.columns == ["datetime", "instrument", "shares", "mcap", "adv20", "size_source"] and "SPY" not in df["instrument"]
    at = lambda t, d: df.filter((pl.col("instrument") == t) & (pl.col("datetime") == d))["shares"].item()
    assert at("T", D(2017, 12, 29)) == 1000 and at("T", D(2018, 6, 1)) == 50
    assert pd.isna(at("NOCIK", D(2018, 6, 1)))
    assert asked == [(["NOFACTS", "T"], "2020-01-01")] and (tmp_path / "sec" / "splits_yfinance_2019-12-31.csv").exists()      # 缓存名带价格截止日
    md = (tmp_path / "res" / "market_cap_coverage.md").read_text()
    assert "无 CIK，多为退市公司）：NOCIK" in md and "SEC 没有 companyfacts 的 CIK：3" in md


def test_run_needs_the_cik_map(tmp_path):
    with pytest.raises(FileNotFoundError, match="cik-map"):
        m.run(FakeSec({}), tmp_path, tmp_path / "none.parquet", tmp_path, tmp_path / "x.parquet", tmp_path, "2015-01-01")


def test_missing_splits_batch_is_an_error(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: calls.append(1) or pd.DataFrame()))
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="splits"):
        m.fetch_splits(["AAPL"], "2000-01-01", "2026-12-25")
    assert len(calls) == 3
