import datetime as dt

import numpy as np
import pandas as pd

from data.download_prices import LABEL_DAYS, restrict_to_intervals
from data.fill_prices_archive import (candidates, convert_archive, drop_before_stitch, extreme_moves, price_gaps, repair_pingpong,
                                      trim_trailing_outlier)


def test_candidates():
    assert candidates("BRK.B") == ["BRK.B", "BRK-B", "BRKB"] and candidates("AAPL") == ["AAPL"]


def test_trailing_outlier_and_extreme_moves():
    df = pd.DataFrame({"date": ["2020-01-02", "2020-01-03", "2020-01-06"], "close": [100.0, 101.0, 55.0]})
    assert list(trim_trailing_outlier(df)["date"]) == ["2020-01-02", "2020-01-03"]
    assert extreme_moves(df) == [("2020-01-06", 0.545)]
    assert len(trim_trailing_outlier(pd.DataFrame({"date": ["a", "b"], "close": [100.0, 110.0]}))) == 2


def test_convert_archive_schema_order_and_range():
    df = pd.DataFrame({"date": ["2023-12-28", "2023-12-27", "2010-01-04"], "open": [3, 2, 1], "high": [3, 2, 1], "low": [3, 2, 1],
                       "close": [3.0, 2.0, 1.0], "adj close": [3.0, 1.9, 0.5], "volume": [30, 20, 10]})
    out = convert_archive(df, "XYZ", start="2014-06-01", end="2024-01-31")
    assert list(out.columns) == ["date", "symbol", "open", "high", "low", "close", "volume", "adj_close", "factor"]
    assert list(out["date"]) == ["2023-12-27", "2023-12-28"] and (out["symbol"] == "XYZ").all()
    assert abs(out["factor"].iloc[0] - 0.95) < 1e-12


def test_repair_pingpong_blanks_glitch_but_keeps_real_crash():
    df = pd.DataFrame({"date": [f"d{i}" for i in range(6)], "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": [100.0, 100.0, 50.0, 100.0, 60.0, 61.0], "adj_close": 1.0, "volume": 1})
    out, blanked = repair_pingpong(df)
    assert blanked == ["d2"]                              # 跳到 50 又跳回 100：错行
    assert np.isnan(out.loc[2, "close"]) and out.loc[4, "close"] == 60.0   # 真实暴跌（60 之后没有回补）保留
    assert extreme_moves(out) == [("d4", 0.6)]


def test_restrict_to_intervals_and_stitch():
    df = pd.DataFrame({"date": ["2020-06-30", "2020-07-01", "2020-07-02", "2020-07-06", "2020-07-07", "2021-11-01"],
                       "close": [3.5, 3.6, 3.6, 100.0, 101.0, 105.0]})
    out, cut = drop_before_stitch(df)                      # 3.6 -> 100：拼接处断点，丢掉前段
    assert cut == "2020-07-02" and list(out["date"]) == ["2020-07-06", "2020-07-07", "2021-11-01"]
    same, cut2 = drop_before_stitch(pd.DataFrame({"date": ["2020-07-02", "2020-07-06"], "close": [10.0, 10.5]}))
    assert cut2 is None and len(same) == 2
    r = restrict_to_intervals(df, [("2021-10-04", "2023-12-31")], lookback_days=120, label_days=10)
    assert list(r["date"]) == ["2021-11-01"]               # 2020 年的行不在 Coterra 的成分股窗口内


def test_label_window_covers_drift_2_60():
    """离开成分股前最后一天的事件，仍要有之后 61 个交易日的价格。"""
    days = pd.bdate_range("2021-09-01", "2022-06-30").strftime("%Y-%m-%d")
    df = pd.DataFrame({"date": days, "close": 1.0})
    kept = restrict_to_intervals(df, [("2021-09-01", "2021-11-15")])
    assert (kept["date"] > "2021-11-15").sum() >= 61 + 5          # 另留 5 天给节假日（bdate_range 不剔除）
    assert LABEL_DAYS < 120                                       # 不要留得过长：代码可能很快被别的公司复用


def test_price_gaps_since_2024():
    d = dt.date
    iv = [("OK", d(2015, 1, 1), d(2026, 12, 31)),                  # 价格到最新
          ("GONE", d(2015, 1, 1), d(2024, 6, 30)),                 # 价格包止于 2023-12-28
          ("NEW", d(2025, 3, 1), d(2025, 12, 31)),                 # 完全没有价格
          ("OLD", d(2015, 1, 1), d(2020, 5, 1)),                   # 2024 年前就离开，不在这份名单里
          ("EDGE", d(2015, 1, 1), d(2024, 1, 5))]                  # 缺口不超过 7 天
    last = {"OK": d(2026, 12, 24), "GONE": d(2023, 12, 28), "EDGE": d(2023, 12, 28)}
    g = price_gaps(iv, last, as_of=d(2026, 12, 24))
    assert [(r["ticker"], r["missing_from"], r["missing_to"], r["missing_days"]) for r in g] == [
        ("NEW", d(2025, 3, 1), d(2025, 12, 31), 306), ("GONE", d(2024, 1, 1), d(2024, 6, 30), 182)]


def test_main_end_to_end_on_synthetic_archive(tmp_path, monkeypatch, capsys):
    """合成价格包走完主流程：补一只、匹配不到一只、已有的不动，来源与缺口名单照实写出。"""
    import json
    import zipfile

    import polars as pl

    import data.fill_prices_archive as m
    days = pd.bdate_range("2023-01-02", "2023-12-28").strftime("%Y-%m-%d")
    raw = pd.DataFrame({"date": days, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "adj close": 0.9, "volume": 5})
    prices = tmp_path / "prices"; prices.mkdir()
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("full_history/GONE.csv", raw.to_csv(index=False)); z.writestr("full_history/HAVE.csv", raw.to_csv(index=False))
    for t in ("SPY", "HAVE"):
        pd.DataFrame({"date": ["2023-01-02", "2024-12-31"], "close": [1.0, 1.0], "volume": [5, 5]}).to_csv(prices / f"{t}.csv", index=False)
    before = (prices / "HAVE.csv").read_bytes()
    d = dt.date
    pl.DataFrame({"ticker": ["GONE", "HAVE", "NONE"], "start": [d(2023, 1, 1)] * 3, "end": [d(2024, 6, 30), d(2026, 12, 31), d(2023, 12, 31)]}).write_parquet(tmp_path / "mem.parquet")
    monkeypatch.setattr(m, "load_paths", lambda: {"sample": {"prices_start": "2014-06-01", "prices_end": "2024-12-31"}, "results": str(tmp_path / "res"),
                                                  "raw": {"membership": str(tmp_path / "mem.parquet"), "prices_csv": str(prices), "price_archive": str(tmp_path / "a.zip")}})
    monkeypatch.setattr("sys.argv", ["x", "--dry-run"]); m.main()
    assert not (prices / "GONE.csv").exists() and not (prices / "_meta").exists()          # 试跑不写文件
    monkeypatch.setattr("sys.argv", ["x"]); m.main()
    got = pd.read_csv(prices / "GONE.csv")
    assert got["date"].iloc[-1] == "2023-12-28" and abs(got["factor"].iloc[0] - 0.9) < 1e-12
    assert (prices / "HAVE.csv").read_bytes() == before
    assert json.loads((prices / "_meta" / "sources.json").read_text()) == {"GONE": "fnspid_full_history"}
    assert json.loads((prices / "_meta" / "price_archive_fill.json").read_text())["unmatched"] == ["NONE"]
    gaps = pl.read_csv(tmp_path / "res" / "prices" / "price_gaps_since_2024.csv")
    assert gaps["ticker"].to_list() == ["GONE"] and gaps["missing_to"].to_list() == ["2024-06-30"]
