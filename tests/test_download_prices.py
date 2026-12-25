import datetime as dt
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

import data.download_prices as m
from data.download_prices import (coverage_report, download, load_aliases, load_valid_from, price_range, refresh, refresh_problem, thin_trading, tidy, to_yf,
                                  usable)


def series(start: str, end: str, seed: int = 0, scale: float = 1.0) -> pd.DataFrame:
    """yfinance 样式的单只表（索引为日期）。同一 seed 的收益序列相同，scale 只改水平（复权基准）。"""
    idx = pd.bdate_range("2014-06-02", "2026-12-24")
    px = 100 * np.exp(np.random.default_rng(seed).normal(0, 0.02, len(idx)).cumsum()) * scale
    df = pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px, "Volume": 1000.0, "Adj Close": px * 0.9}, index=idx)
    return df.loc[start:end]


@pytest.fixture
def yahoo(monkeypatch):
    """假的 Yahoo：dict 代码 -> 表；记录每次请求的代码。"""
    book, calls = {}, []

    def fake(syms, start, end):
        calls.append(list(syms))
        got = {s: book[s].loc[start:].loc[lambda d: d.index < end] for s in syms if s in book}
        return {s: d for s, d in got.items() if len(d)}
    monkeypatch.setattr(m, "fetch_batch", fake)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    book["calls"] = calls
    return book


def test_to_yf_dots_and_aliases():
    aliases = {"FB": "META"}
    assert to_yf("BRK.B", aliases) == "BRK-B" and to_yf("BF.B", aliases) == "BF-B"
    assert to_yf("FB", aliases) == "META" and to_yf("AAPL", aliases) == "AAPL"


def test_alias_file_is_one_step():
    """别名必须一步到位：指向的代码自己不能再有别名（FISV -> FI -> FISV 这种循环会取不到数据）。"""
    a = load_aliases()
    assert not set(a) & set(a.values())
    assert a["FI"] == "FISV" and a["MMC"] == "MRSH" and a["SATS"] == "ECHO"


def test_tidy_columns_factor_and_order():
    idx = pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-02", "2020-01-06"]).tz_localize("America/New_York")
    df = pd.DataFrame({"Open": [10, 9, 9, np.nan], "High": [11, 10, 10, np.nan], "Low": [9, 8, 8, np.nan],
                       "Close": [10.5, 9.5, 9.5, np.nan], "Volume": [100, 90, 90, np.nan], "Adj Close": [10.0, 9.0, 9.0, np.nan]}, index=idx)
    out = tidy(df, "ABC")
    assert list(out.columns) == ["date", "symbol", "open", "high", "low", "close", "volume", "adj_close", "factor"]
    assert list(out["date"]) == ["2020-01-02", "2020-01-03"]      # 去重、去全空行、升序
    assert (out["symbol"] == "ABC").all()
    assert np.allclose(out["factor"], out["adj_close"] / out["close"])


def test_price_range_defaults_to_today_exclusive():
    s, e = price_range({"sample": {"prices_start": "2014-06-01", "prices_end": None}})
    assert s == "2014-06-01" and e == dt.datetime.now(dt.timezone.utc).date().isoformat()
    assert price_range({"sample": {"prices_start": "2014-06-01", "prices_end": "2026-11-30"}})[1] == "2026-11-30"


def test_usable_rejects_fragments_and_recycled_codes():
    one_row = pd.DataFrame({"date": ["2026-10-05"]})
    assert not usable(one_row, [("2022-04-11", "2026-10-05")])                       # 退市后只剩一行（WBD）
    recycled = pd.DataFrame({"date": pd.bdate_range("2026-10-20", "2026-12-24").strftime("%Y-%m-%d")})
    assert not usable(recycled, [("2026-03-23", "2026-06-23")])                      # 代码已归别的公司（SATS）
    ok = pd.DataFrame({"date": pd.bdate_range("2026-01-02", "2026-12-24").strftime("%Y-%m-%d")})
    assert usable(ok, [("2026-12-21", "2026-12-31")])                                # 刚加入的成分股靠加入前的历史
    assert usable(one_row, None)                                                     # SPY 与试跑不查区间


def test_download_rejects_fragments_trims_ownership_and_resumes(tmp_path, yahoo):
    yahoo.update({"AAA": series("2014-06-02", "2026-12-24"), "FRAG": series("2026-10-05", "2026-10-05"), "IR": series("2017-05-12", "2026-12-24", 3)})
    iv = {"AAA": [("2015-01-01", "2026-12-31")], "FRAG": [("2022-04-11", "2026-10-05")], "IR": [("2015-01-01", "2026-12-31")], "GONE": [("2015-01-01", "2016-01-01")]}
    man = download(list(iv), tmp_path, "2014-06-01", "2026-12-25", intervals=iv)
    assert {p.stem for p in tmp_path.glob("*.csv")} == {"AAA", "IR"}
    assert man["rejected_fragments"] == {"FRAG": 1} and sorted(man["failed"]) == ["FRAG", "GONE"]
    assert pd.read_csv(tmp_path / "IR.csv")["date"].iloc[0] == load_valid_from()["IR"] == "2020-03-02"
    yahoo["calls"].clear()
    download(["AAA", "IR"], tmp_path, "2014-06-01", "2026-12-25", intervals=iv)
    assert yahoo["calls"] == []                                                      # 已有的跳过


def test_refresh_problem():
    old = tidy(series("2014-06-02", "2024-01-30"), "X")
    assert refresh_problem(old, tidy(series("2014-06-02", "2026-12-24", scale=0.8), "X")) is None          # 复权基准不同，收益相同
    assert "returns differ" in refresh_problem(old, tidy(series("2014-06-02", "2026-12-24", seed=9), "X"))  # 代码归了别的公司
    assert "starts later" in refresh_problem(old, tidy(series("2019-01-02", "2026-12-24"), "X"))
    assert "ends earlier" in refresh_problem(old, tidy(series("2014-06-02", "2023-01-02"), "X"))
    # 旧文件里属于另一家公司的早期行不参与比较
    assert refresh_problem(old, tidy(series("2020-03-02", "2026-12-24"), "X"), valid_from="2020-03-02") is None


def test_refresh_replaces_only_verified_files(tmp_path, yahoo):
    out = tmp_path / "prices"
    old = {"AAA": series("2014-06-02", "2024-01-30"), "BAD": series("2014-06-02", "2024-01-30", 1), "GONE": series("2014-06-02", "2024-01-30", 2),
           "DD": series("2014-06-02", "2024-01-30", 4), "ARCH": series("2016-01-04", "2023-12-28", 5)}
    out.mkdir(); (out / "_meta").mkdir()
    for t, d in old.items():
        tidy(d, t).to_csv(out / f"{t}.csv", index=False)
    (out / "_meta" / "sources.json").write_text(json.dumps({"ARCH": "fnspid_full_history", "GONE": "fnspid_full_history"}))
    bad, gone = (out / "BAD.csv").read_bytes(), (out / "GONE.csv").read_bytes()
    yahoo.update({"AAA": series("2014-06-02", "2026-12-24", scale=0.5), "BAD": series("2014-06-02", "2026-12-24", 8), "NEW": series("2018-01-02", "2026-12-24", 6),
                  "ARCH": series("2014-06-02", "2026-12-24", 5)})                     # DD 这次没取到
    res = refresh(["AAA", "BAD", "GONE", "DD", "ARCH", "NEW"], out, "2014-06-01", "2026-12-25")
    assert res["replaced"] == ["AAA", "ARCH"] and res["new"] == ["NEW"] and list(res["kept_old"]) == ["BAD"]
    assert res["not_on_yahoo_old_file_kept"] == ["GONE", "DD"]
    a = pd.read_csv(out / "AAA.csv")
    assert (a["date"].iloc[0], a["date"].iloc[-1]) == ("2014-06-02", "2026-12-24")
    assert np.allclose(a["adj_close"], tidy(series("2014-06-02", "2026-12-24", scale=0.5), "AAA")["adj_close"])     # 整段来自同一次下载
    assert (out / "BAD.csv").read_bytes() == bad and (out / "GONE.csv").read_bytes() == gone
    assert (out / "_refresh" / "2026-12-25" / "BAD.csv").exists()                     # 没采用的留着备查
    assert pd.read_csv(out / "DD.csv")["date"].min() >= "2017-09-01"                  # 没换成的旧文件也去掉别家公司的行
    assert json.loads((out / "_meta" / "sources.json").read_text()) == {"GONE": "fnspid_full_history"}


def test_replace_swaps_a_file_known_to_be_another_company(tmp_path, yahoo):
    out = tmp_path / "prices"; out.mkdir()
    for t, seed in (("PARA", 1), ("BBT", 2)):
        tidy(series("2021-02-12", "2024-01-30", seed), t).to_csv(out / f"{t}.csv", index=False)
    yahoo.update({"SKYD": series("2014-06-02", "2026-12-24", 8), "TFC": series("2014-06-02", "2026-12-24", 9)})       # 改名表：PARA -> SKYD，BBT -> TFC
    assert list(refresh(["PARA", "BBT"], out, "2014-06-01", "2026-12-24")["kept_old"]) == ["BBT", "PARA"]              # 默认仍然拦下
    res = refresh(["PARA", "BBT"], out, "2014-06-01", "2026-12-25", wrong_owner=["PARA"], tag="_PARA")
    assert res["replaced"] == ["PARA"] and list(res["kept_old"]) == ["BBT"]
    assert pd.read_csv(out / "PARA.csv")["date"].iloc[0] == "2014-06-02" and pd.read_csv(out / "BBT.csv")["date"].iloc[0] == "2021-02-12"
    assert (out / "_meta" / "refresh_2026-12-25_PARA.json").exists()                  # 不覆盖全量那次的记录


def test_thin_trading_flags_a_reused_ticker(tmp_path):
    for t, volume in (("BIG", 5e6), ("PARA", 10.0)):
        tidy(series("2021-01-04", "2023-12-29"), t).assign(close=100.0, volume=volume).to_csv(tmp_path / f"{t}.csv", index=False)
    iv = {"BIG": [("2022-01-01", "2023-12-31")], "PARA": [("2022-01-01", "2023-12-31")], "NONE": [("2022-01-01", "2023-12-31")]}
    assert thin_trading(tmp_path, iv) == [("PARA", 1000.0)]


def test_coverage_report_uses_last_price_day(tmp_path):
    d = dt.date
    prices = tmp_path / "p"; prices.mkdir()
    for t, a, b in (("SPY", "2014-06-02", "2026-12-24"), ("OK", "2014-06-02", "2026-12-24"), ("SHORT", "2014-06-02", "2023-12-28")):
        tidy(series(a, b), t).to_csv(prices / f"{t}.csv", index=False)
    pl.DataFrame({"ticker": ["OK", "SHORT", "NONE", "FUTURE"], "start": [d(2015, 1, 1)] * 3 + [d(2026, 12, 28)],
                  "end": [d(2026, 12, 31), d(2026, 12, 31), d(2016, 5, 1), d(2026, 12, 31)]}).write_parquet(tmp_path / "mem.parquet")
    r = coverage_report(prices, tmp_path / "mem.parquet", tmp_path / "res")
    assert r == {"n_tickers": 3, "n_have": 2, "n_intervals": 3, "n_covered": 1}       # 区间末日按最后一个交易日截断；之后才加入的不算
    md = (tmp_path / "res" / "price_coverage.md").read_text()
    assert "截至 2026-12-24" in md and "完全没有价格的 1 只：NONE" in md and "没有覆盖整个区间的 1 只：SHORT" in md
