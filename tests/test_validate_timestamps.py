"""时间戳校验：时区差、分层抽样、峰值位置、迟交名单。价格是手写的合成数据。"""
import datetime as dt

import numpy as np
import polars as pl

from filings.sources.edgar8k import correct_times
from filings.validate_timestamps import compare_times, daily_moves, late_filers, peaks, run, stratified

D, T = dt.date, dt.datetime
CAL = np.arange("2020-01-01", "2020-12-31", dtype="datetime64[D]")
CAL = CAL[np.is_busday(CAL)]


def test_gap_must_equal_the_eastern_offset():
    ix = pl.DataFrame({"accession": ["w", "s", "bad", "none"], "ts_utc": [T(2020, 1, 28, 21, 30, 5, 123000), T(2020, 7, 28, 20, 30, 5), T(2020, 7, 28, 21, 30, 5), T(2020, 7, 28)]})
    hd = pl.DataFrame({"accession": ["w", "s", "bad", "none"], "ts_header_et": [T(2020, 1, 28, 16, 30, 5), T(2020, 7, 28, 16, 30, 5), T(2020, 7, 28, 16, 30, 5), None]})
    r = {x["accession"]: x for x in compare_times(ix.with_columns(pl.col("ts_utc").cast(pl.Datetime("us"))), hd).iter_rows(named=True)}
    assert (r["w"]["ok"], r["w"]["dst"], r["s"]["ok"], r["s"]["dst"], r["s"]["gap_hours"]) == (True, False, True, True, 4.0)
    assert not r["bad"]["ok"] and r["bad"]["gap_hours"] == 5.0 and "none" not in r          # 夏天差 5 小时说明时区口径不对


def test_stratified_sample_is_balanced_and_repeatable():
    df = pl.DataFrame({"accession": [f"{i:04d}" for i in range(1000)], "year": [2015] * 900 + [2016] * 95 + [2017] * 5, "dst": [i % 2 == 0 for i in range(1000)]})
    s = stratified(df, 120)
    n = dict(s.group_by("year").len().iter_rows())
    assert len(s) == 120 and n[2017] == 5 and abs(n[2015] - n[2016]) <= 2 and s.equals(stratified(df, 120))
    assert len(stratified(df[:50], 120)) == 50


def write_prices(folder, jumps):
    """jumps: {ticker: {交易日序号: 收益}}，其余日子收益为 0；跳动当天成交量放大。"""
    folder.mkdir(exist_ok=True)
    for t, j in jumps.items():
        r = np.array([j.get(i, 0.0) for i in range(len(CAL))])
        pl.DataFrame({"date": CAL.astype(str), "adj_close": 100 * np.cumprod(1 + r), "volume": [1e6 * (1 + 100 * abs(x)) for x in r]}).write_csv(folder / f"{t}.csv")


def events(rows):
    return pl.DataFrame([{"event_id": f"{t}:{i}", "ticker": t, "day0": CAL[i].astype(dt.date), "accession": "a", "ts_et": T(2020, 1, 15, 8, 0), "in_sp500": True, "is_amendment": False, "is_prelim": False} for t, i in rows])


def test_peaks_and_late_filers(tmp_path):
    days = list(range(10, 100, 10))
    write_prices(tmp_path, {"SPY": {11: 0.03}, "ON": {d: 0.05 for d in days}, "LATE": {d - 1: -0.06 for d in days}, "FEW": {9: 0.05}})
    ev = events([(t, d) for t in ("ON", "LATE") for d in days] + [("FEW", 10), ("NOPRICE", 10), ("ON", len(CAL) - 1)])
    pk = peaks(ev, daily_moves(tmp_path, ["ON", "LATE", "FEW", "NOPRICE"]), CAL)
    assert len(pk) == 19                                                                    # 没有价格的、窗口超出日历的不算
    assert set(pk.filter(pl.col("ticker") == "ON")["ar_peak"]) == {0} and set(pk.filter(pl.col("ticker") == "LATE")["volume_peak"]) == {-1}
    assert late_filers(pk)["ticker"].to_list() == ["LATE"]                                   # FEW 只有一个事件，不下结论


def test_run_writes_results(tmp_path):
    write_prices(tmp_path / "p", {"SPY": {}, "ON": {10: 0.05}})
    ix = pl.DataFrame({"accession": ["a"], "ts_utc": [T(2020, 1, 15, 13, 0)]}, schema_overrides={"ts_utc": pl.Datetime("us")})
    out = run(ix, pl.DataFrame({"accession": ["a"], "ts_header_et": [T(2020, 1, 15, 8, 0)]}), events([("ON", 10)]), tmp_path / "p", CAL, tmp_path / "res")
    assert out["filings_mismatched"] == out["sample_mismatched"] == 0 and out["ar_peak"]["0"] == 1.0 and out["late_filers"] == []
    assert out["labelled_utc_by_mistake"] == [] and out["events_mismatched"] == 0
    assert (tmp_path / "res" / "late_filers.csv").read_text().startswith("ticker,") and (tmp_path / "res" / "ts_check.json").exists()


def test_eastern_times_labelled_as_utc_are_corrected_and_counted(tmp_path):
    """贝莱德 2024-10-11：接口写 06:24:41Z，索引页是美东 06:24:41。"""
    write_prices(tmp_path / "p", {"SPY": {}, "ON": {10: 0.05}})
    ix = pl.DataFrame({"accession": ["a", "blk", "off"], "ts_utc": [T(2020, 1, 15, 13, 0), T(2024, 10, 11, 6, 24, 41), T(2024, 10, 11, 9, 0)]}, schema_overrides={"ts_utc": pl.Datetime("us")})
    hd = pl.DataFrame({"accession": ["a", "blk", "off"], "ts_header_et": [T(2020, 1, 15, 8, 0), T(2024, 10, 11, 6, 24, 41), T(2024, 10, 11, 8, 0)]}, schema_overrides={"ts_header_et": pl.Datetime("us")})
    fixed = correct_times(ix, hd)
    assert fixed["ts_utc"].to_list() == [T(2020, 1, 15, 13, 0), T(2024, 10, 11, 10, 24, 41), T(2024, 10, 11, 9, 0)] and fixed.schema == ix.schema      # 只改这一种不一致
    out = run(ix, hd, events([("ON", 10)]), tmp_path / "p", CAL, tmp_path / "res")
    assert out["labelled_utc_by_mistake"] == ["blk"] and out["filings_mismatched"] == 1 and out["mismatched_accessions"] == ["off"] and out["sample_mismatched"] == 2
    wrong = events([("ON", 10)]).with_columns(pl.lit(T(2020, 1, 15, 3, 0)).alias("ts_et"))
    assert run(ix, hd, wrong, tmp_path / "p", CAL, tmp_path / "res")["events_mismatched"] == 1                       # 事件表还在用没改正的时间
