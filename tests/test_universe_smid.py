"""中小盘股票池：普通股判断、季度初点时可得、每家公司一只、区间；付费价格转换；成本估计。"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

from common import round2 as r2c
from data import prices_vendor as pv
from data.panel import align, load_panel, rolling_vol, row_before, unadjusted
from data.quarters import QUARTERS, companies, daily_stats, membership_quarters, next_quarter, quarter_of, quarter_rows, quarter_starts, write
from data.spread_cost import event_costs, spread_bp
from data.universe_smid import CANDIDATES, candidates, common_stock, float_check, intervals, parse_exchange_table, pool, report_md
from filings.schema import check_schema

D = dt.date


def write_prices(folder, series, days):
    """series：代码 → (收盘价数组, 成交量)；缺的日子用 NaN。"""
    folder.mkdir(parents=True, exist_ok=True)
    for t, (px, vol) in {"SPY": (np.full(len(days), 100.0), 1e6), **series}.items():
        px = np.asarray(px, float); ok = np.isfinite(px)
        pd.DataFrame({"date": [d.isoformat() for d in days], "symbol": t, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": float(vol), "adj_close": px, "factor": 1.0})[ok].to_csv(folder / f"{t}.csv", index=False)


def submissions(sic, dates_8k, name="Co"):
    n = len(dates_8k)
    recent = {"accessionNumber": [f"{i}" for i in range(n)], "form": ["8-K"] * n, "items": [""] * n, "acceptanceDateTime": [f"{d}T12:00:00.000Z" for d in dates_8k], "filingDate": list(dates_8k), "reportDate": [""] * n, "primaryDocument": [""] * n}
    return json.dumps({"name": name, "sic": sic, "filings": {"recent": recent, "files": []}}).encode()


# ---------------------------------------------------------------- 面板
def test_panel_uses_the_spy_calendar_and_unadjusted_prices(tmp_path):
    days = [d.date() for d in pd.bdate_range("2020-01-01", "2020-01-10")]
    write_prices(tmp_path, {"AAA": (np.r_[np.nan, np.arange(1.0, len(days))], 10)}, days)
    p = load_panel(tmp_path, ["AAA", "NONE"], ("close", "adj_close"))
    assert p["close"].shape == (len(days), 2) and np.isnan(p["close"][0, 0]) and p["close"][1, 0] == 1 and np.isnan(p["close"][:, 1]).all()
    assert row_before(p.days, days[3]) == 2 and row_before(p.days, days[0]) == -1 and row_before(p.days, D(2020, 1, 5)) == 2          # 1 月 5 日是周日
    splits = pd.DataFrame({"date": [days[4]], "yf": ["AAA"], "ratio": [0.1]})                                                       # 1 并 10：并股前的实际价格是调整价的十分之一
    raw = unadjusted(p["close"], p.days, ["AAA", "NONE"], splits)
    assert raw[3, 0] == pytest.approx(p["close"][3, 0] / 10) and raw[4, 0] == p["close"][4, 0]
    m = align(pl.DataFrame({"datetime": [days[2], D(2019, 1, 1)], "instrument": ["AAA", "AAA"], "x": [5.0, 6.0]}), "x", p.days, p.tickers)
    assert m[2, 0] == 5 and np.isfinite(m).sum() == 1


def test_rolling_volatility_only_looks_back():
    r = np.random.default_rng(0).normal(0, 0.02, 200); a = np.cumprod(1 + r)[:, None]
    v = rolling_vol(a); b = a.copy(); b[150:] *= 5
    assert np.allclose(v[:150], rolling_vol(b)[:150], equal_nan=True) and v[199, 0] == pytest.approx(r[137:].std(ddof=1)) and np.isnan(v[39, 0]) and np.isfinite(v[40, 0])


# ---------------------------------------------------------------- 季度表
def test_quarter_arithmetic():
    assert quarter_of(D(2020, 5, 31)) == D(2020, 4, 1) and next_quarter(D(2020, 10, 1)) == D(2021, 1, 1) and next_quarter(D(2020, 1, 1)) == D(2020, 4, 1)
    days = np.array(["2019-12-31", "2020-01-02", "2020-04-01"], dtype="datetime64[D]")
    assert quarter_starts(days, D(2019, 10, 1)) == [D(2020, 1, 1), D(2020, 4, 1)]


def world(tmp_path):
    days = [d.date() for d in pd.bdate_range("2018-06-01", "2020-06-30")]
    n = len(days); cut = next(i for i, d in enumerate(days) if d >= D(2020, 1, 1))
    grow = np.full(n, 20.0); grow[cut:] = 100.0                       # 市值在 2020-01-01 之后才够
    rev = np.full(n, 40.0)                                            # 后来 1 并 10：当时实际股价 4 美元
    series = {"BIG": (np.full(n, 50.0), 1e6), "GROW": (grow, 1e6), "REV": (rev, 1e6), "THIN": (np.full(n, 50.0), 100), "IDX": (np.full(n, 50.0), 1e6), "BIG.B": (np.full(n, 50.0), 9e5), "QUIET": (np.full(n, 50.0), 1e6)}
    write_prices(tmp_path, series, days)
    p = load_panel(tmp_path, sorted(series), ("close", "adj_close"))
    shares = {"BIG": 1e7, "BIG.B": 1e7, "GROW": 1e7, "REV": 1e8, "THIN": 1e8, "IDX": 1e9, "QUIET": 1e8}
    mc = pl.concat([pl.DataFrame({"datetime": days, "instrument": [t] * n, "mcap": np.asarray(px) * shares[t], "adv20": np.asarray(px) * v}) for t, (px, v) in series.items()])
    splits = pd.DataFrame({"date": [pd.Timestamp("2020-06-15")], "yf": ["REV"], "ratio": [0.1]})
    stats = daily_stats(p, mc, splits, [t.replace(".", "-") for t in p.tickers])
    k8 = [D(2018, 9, 1), D(2019, 3, 1), D(2019, 9, 1), D(2020, 2, 1)]
    cik = {"BIG": 1, "BIG.B": 1, "GROW": 2, "REV": 3, "THIN": 4, "IDX": 5, "QUIET": 6}
    c = pl.DataFrame([(t, cik[t], t, 2834, "NYSE", D(1990, 1, 1), D(2100, 1, 1), [D(2017, 1, 1)] if t == "QUIET" else k8) for t in sorted(series)], schema=CANDIDATES, orient="row")
    sp = pl.DataFrame({"ticker": ["IDX"], "start": [D(2019, 5, 1)], "end": [D(2019, 12, 31)], "cik": [5]})
    return c, p, stats, sp


def test_pool_only_uses_what_was_known_at_the_start_of_the_quarter(tmp_path):
    c, p, stats, sp = world(tmp_path)
    starts = quarter_starts(p.days, D(2019, 1, 1))
    q, funnel = pool(c, p, stats, sp, starts)
    check_schema(q, QUARTERS, "quarters")
    got = {s: set(q.filter(pl.col("quarter") == s)["ticker"]) for s in starts}
    assert got[D(2019, 4, 1)] == {"BIG", "IDX"}                                     # 5 月才进指数
    assert got[D(2019, 7, 1)] == {"BIG"} and got[D(2020, 1, 1)] == {"BIG", "IDX"}   # 季度第一天已退出指数；GROW 在 1 月 1 日之后才涨上来
    assert got[D(2020, 4, 1)] == {"BIG", "IDX", "GROW"}
    assert "REV" not in set(q["ticker"]) and "THIN" not in set(q["ticker"]) and "QUIET" not in set(q["ticker"]) and "BIG.B" not in set(q["ticker"])
    assert (q["as_of"] < q["quarter"]).all() and funnel["每家公司一只"].to_list() == [len(got[s]) for s in starts]
    # 改掉季度开始之后的数据，结果不变
    i = row_before(p.days, D(2020, 1, 1))
    later = {k: v.copy() for k, v in stats.items()}
    for v in later.values():
        v[i + 1:] = 1e12
    again, _ = pool(c, p, later, sp, [s for s in starts if s <= D(2020, 1, 1)])
    assert again.equals(q.filter(pl.col("quarter") <= D(2020, 1, 1)))
    iv = intervals(q, c)
    assert iv.filter(pl.col("ticker") == "IDX").select("start", "end").rows() == [(D(2019, 1, 1), D(2019, 6, 30)), (D(2020, 1, 1), D(2020, 6, 30))]
    assert iv.columns == ["ticker", "start", "end", "cik", "name", "source", "issues"] and iv.filter(pl.col("ticker") == "BIG")["cik"].to_list() == [1]
    md = report_md(q, funnel, [("X", D(2020, 1, 1), 50.0)], True)
    assert "只有存活到今天的公司" in md and "X：2020-01-01" in md


def test_breakpoints_ignore_stocks_that_join_during_the_quarter():
    days = np.array(["2019-12-31", "2020-01-02"], dtype="datetime64[D]")
    from data.panel import Panel
    t = tuple("ABCDEFG"); p = Panel(days, t, {})
    m = np.array([[1, 2, 3, 4, 5, 6, 1e9], [9, 9, 9, 9, 9, 9, 9]], float); m[0, 1] = np.nan
    s = {k: m for k in ("price", "mcap", "adv20", "turnover", "vol63")}
    q = quarter_rows(D(2020, 1, 1), [(x, i, x != "G") for i, x in enumerate(t)], s, p, {0: 6021})
    assert q["size_tercile"].to_list() == [0, None, 0, 1, 2, 2, 2] and q["larger_half"].to_list() == [False, None, False, True, True, True, True]
    assert q["industry"][0] == "banks" and q["industry"][1] == "other_services" and q["as_of"][0] == D(2019, 12, 31)


def test_sp500_quarters_mark_late_joiners(tmp_path):
    cm = pl.DataFrame({"ticker": ["A", "B", "C"], "start": [D(2015, 1, 1), D(2020, 2, 3), D(2015, 1, 1)], "end": [D(2026, 1, 1), D(2026, 1, 1), D(2019, 12, 31)], "cik": [1, 2, 3]})
    assert membership_quarters(cm, [D(2020, 1, 1)]) == {D(2020, 1, 1): [("A", 1, True), ("B", 2, False)]}
    c = companies({"CIK0000000001.json": submissions("6021", [], "Bank")}.get, [1, 2])
    assert c.rows() == [(1, "Bank", 6021, "banks"), (2, None, None, "other_services")]
    out = tmp_path / "x.parquet"; write(c, {"cik": pl.Int64}, out)
    with pytest.raises(SystemExit, match="not overwriting"):
        write(c, {"cik": pl.Int64}, out)


# ---------------------------------------------------------------- 候选
def test_common_stock_and_candidates():
    assert all(common_stock(t, {t, "GOOG", "XYZW"}) for t in ("AAPL", "BRK-B", "XYZWA", "ABCDW", "FWONK"))
    assert not any(common_stock(t, {t, "XYZW", "BAC"}) for t in ("BAC-PL", "XYZ-WT", "XYZ-UN", "XYZWW", "XYZWU", "XYZWP"))
    raw = json.dumps({"fields": ["cik", "name", "ticker", "exchange"], "data": [[1, "One", "ONE", "NYSE"], [1, "One", "ONE-WT", "NYSE"], [2, "Shell", "SPAC", "Nasdaq"], [3, "Otc", "OTCX", "OTC"], [4, "New", "NEWW", "Nasdaq"], [5, "Gold Trust", "GLDX", "NYSE"], [6, "B Co", "BB-B", "NYSE"]]}).encode()
    files = {"CIK0000000001.json": submissions("3570", ["2020-01-02", "2020-01-02", "2019-05-01"]), "CIK0000000002.json": submissions("6770", ["2020-01-02"]), "CIK0000000004.json": submissions("", []),
             "CIK0000000005.json": submissions("6221", ["2020-01-02"]), "CIK0000000006.json": submissions("", ["2020-01-02"])}
    c = candidates(parse_exchange_table(raw), files.get)
    check_schema(c, CANDIDATES, "candidates")
    assert c["ticker"].to_list() == ["BB.B", "ONE"] and c["filed_8k"][1].to_list() == [D(2019, 5, 1), D(2020, 1, 2)] and c["sic"].to_list() == [None, 3570]


def test_public_float_flags_prices_of_another_company():
    days = np.array(["2020-06-29", "2020-06-30"], dtype="datetime64[D]")
    f = lambda v: {"facts": {"dei": {"EntityPublicFloat": {"units": {"USD": [{"end": "2020-06-30", "val": v}, {"end": "2010-06-30", "val": 1}]}}}}}
    assert float_check(f(8e8), days, np.array([1e9, 1e9])) == [] and float_check(f(9e10), days, np.array([1e9, 1e9])) == [(D(2020, 6, 30), 90.0)] and float_check({"facts": {}}, days, np.ones(2)) == []


def test_download_does_not_apply_sp500_aliases_to_current_tickers(tmp_path, monkeypatch):
    import data.download_prices as dp
    asked = []
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    monkeypatch.setattr(dp, "fetch_batch", lambda syms, a, b: asked.extend(syms) or {s: pd.DataFrame({k: 10.0 for k in dp.FIELDS}, index=idx) for s in syms})
    monkeypatch.setattr(dp.time, "sleep", lambda s: None); monkeypatch.setattr(dp, "load_aliases", lambda: {"PARA": "PSKY"})
    dp.download(["PARA"], tmp_path / "a", "2020-01-01", "2020-04-01", own_codes=True); dp.download(["PARA"], tmp_path / "b", "2020-01-01", "2020-04-01")
    assert asked == ["PARA", "PSKY"]


# ---------------------------------------------------------------- 付费价格
def sep(ticker, days, unadj, factor, div=1.0):
    """factor：之后拆股比例的乘积（closeunadj ÷ close）。"""
    c = np.asarray(unadj) / np.asarray(factor)
    return pd.DataFrame({"ticker": ticker, "date": days, "open": c, "high": c, "low": c, "close": c, "volume": 1.0, "closeadj": c * div, "closeunadj": unadj, "lastupdated": "x"})


def test_vendor_prices_become_csvs_with_splits(tmp_path):
    days = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    raw = pd.concat([sep("AAA", days, [40, 40.4, 10.1, 10.2], [4, 4, 1, 1], 0.9), sep("BRK.B", days, [1, 1, 10, 10], [0.1, 0.1, 1, 1]), sep("CCC", days, [10.0, 10.01, 10.02, 10.0], [1, 1.004, 1, 1])])
    (tmp_path / "raw").mkdir(); pl.from_pandas(raw).write_parquet(tmp_path / "raw/p.parquet"); (tmp_path / "SPY.csv").write_text("date\n2020-01-02\n")
    s = pv.write_csvs([tmp_path / "raw/p.parquet"], tmp_path / "out", tmp_path / "SPY.csv")
    assert s.values.tolist() == [["2020-01-06", "AAA", 4.0], ["2020-01-06", "BRK-B", 0.1]]                          # CCC 只有舍入误差
    d = pd.read_csv(tmp_path / "out/AAA.csv")
    assert list(d.columns[:9]) == ["date", "symbol", "open", "high", "low", "close", "volume", "adj_close", "factor"] and d["close"].tolist() == [10, 10.1, 10.1, 10.2] and (tmp_path / "out/SPY.csv").exists()
    days64 = np.array(days, dtype="datetime64[D]"); s["date"] = pd.to_datetime(s["date"])
    assert np.allclose(unadjusted(d[["close"]].to_numpy(), days64, ["AAA"], s)[:, 0], [40, 40.4, 10.1, 10.2])
    assert pv.compare(d, d.assign(adj_close=d["adj_close"] * 3))["agree"] == 1 and pv.compare(d, d.assign(adj_close=[1, 2, 3, 4]))["agree"] < 0.5


def test_vendor_candidates_keep_delisted_common_stock():
    t = pl.DataFrame([{"table": "SEP", "ticker": k, "name": k, "exchange": x, "category": c, "siccode": s, "firstpricedate": "2015-01-02", "lastpricedate": e, "secfilings": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}"}
                      for k, x, c, s, e, cik in (("OLD1", "NASDAQ", "Domestic Common Stock", 3570, "2019-03-01", "0000000001"), ("LIVE", "NYSE", "Domestic Common Stock Primary Class", None, "2026-12-24", "0000000002"),
                                                 ("ADRX", "NYSE", "ADR Common Stock", 3570, "2026-12-24", "0000000001"), ("OTCX", "OTC", "Domestic Common Stock", 3570, "2026-12-24", "0000000001"), ("SPAC", "NYSE", "Domestic Common Stock", 6770, "2026-12-24", "0000000001"))])
    files = {f"CIK{k:010d}.json": submissions("6021", ["2018-01-02"]) for k in (1, 2)}
    c = pv.to_candidates(t, files.get)
    assert c.select("ticker", "sic", "exchange", "end").rows() == [("LIVE", 6021, "NYSE", D(2026, 12, 24)), ("OLD1", 3570, "Nasdaq", D(2019, 3, 1))]
    assert pv.trial_sample(c, D(2026, 12, 26), 1) == ["LIVE", "OLD1"]


def test_vendor_key_stays_in_the_header(monkeypatch):
    seen = []

    class R:
        def __init__(self, code, d=None): self.status_code, self.d = code, d
        def json(self): return self.d

    class S:
        replies = [R(429), R(200, {"datatable": {"data": [["A", 1]], "columns": [{"name": "ticker"}, {"name": "x"}]}, "meta": {"next_cursor_id": "c"}}), R(200, {"datatable": {"data": [["B", None]], "columns": [{"name": "ticker"}, {"name": "x"}]}, "meta": {"next_cursor_id": None}}), R(403)]
        def get(self, url, params, headers, timeout): seen.append((url, dict(params), headers)); return self.replies.pop(0)

    monkeypatch.delenv(pv.KEY, raising=False)
    with pytest.raises(SystemExit, match="is not set"):
        pv.http_get()
    monkeypatch.setenv(pv.KEY, "k-test")
    get = pv.http_get(sleep=lambda s: None, session=S())
    assert pv.fetch_table(get, "SEP", ticker="A,B").rows() == [("A", 1), ("B", None)]
    assert all("k-test" not in url + str(p) and h == {"x-api-token": "k-test"} for url, p, h in seen) and seen[2][1]["qopts.cursor_id"] == "c"
    with pytest.raises(RuntimeError) as e:
        get("SEP", {})
    assert "403" in str(e.value) and "k-test" not in str(e.value)


# ---------------------------------------------------------------- 成本
def ohlc(spread, n=2000, seed=1):
    """有效价做随机游走，成交价在买卖价之间随机。"""
    rng = np.random.default_rng(seed); m = np.exp(np.cumsum(rng.normal(0, 0.02 / np.sqrt(390), (n, 390)).ravel()).reshape(n, 390)) * 50
    p = m * (1 + spread / 2 * rng.choice([-1, 1], (n, 390)))
    return {"open": p[:, 0], "high": p.max(1), "low": p.min(1), "close": p[:, -1]}


def test_cost_is_half_the_spread_with_a_floor_and_only_uses_earlier_prices():
    from data.panel import Panel
    days = np.array([d.date() for d in pd.bdate_range("2019-01-01", periods=2000)], dtype="datetime64[D]")
    x = ohlc(0.02); full = Panel(days, ("AAA",), {k: v[:, None] for k, v in x.items()})
    assert spread_bp(full, 0, 2000, 2000) == pytest.approx(200, rel=0.15)                    # 大样本能还原 200 个基点
    i = 500; event = days[i].astype(dt.date)
    ev = pl.DataFrame({"event_id": ["AAA:x", "ZZZ:x"], "ticker": ["AAA", "ZZZ"], "day0": [event, event]})
    q = pl.DataFrame({"quarter": [quarter_of(event)] * 2, "ticker": ["AAA", "ZZZ"], "larger_half": [True, None]})
    c = event_costs(ev, full, q, sp500=False)
    assert c["cost_bp"][0] == pytest.approx(max(c["spread_bp"][0] / 2, r2c.FLOOR_LARGER)) and c["cost_bp"][0] > 30 and c.row(1) == ("ZZZ:x", None, 10.0, 10.0)
    later = Panel(days, ("AAA",), {k: np.where(np.arange(2000)[:, None] >= i, 1.0, v[:, None]) for k, v in x.items()})
    assert event_costs(ev, later, q, False).equals(c) and event_costs(ev, full, q, True)["floor_bp"].to_list() == [3.0, 3.0]
    short = Panel(days, ("AAA",), {k: np.where(np.arange(2000)[:, None] < i - 30, np.nan, v[:, None]) for k, v in x.items()})
    assert event_costs(ev, short, q, False)["cost_bp"][0] == 5.0


# ---------------------------------------------------------------- 接入（K3）
def test_pool_intervals_drive_the_same_ingestion_code(tmp_path):
    """接入代码没有为第二轮改动：换一份 cik_map 和成分股表，就只收在池季度的申报。"""
    from filings.events import add_in_sp500
    from filings.sources.edgar8k import assign_tickers, build_index
    c, p, stats, sp = world(tmp_path)
    q, _ = pool(c, p, stats, sp, quarter_starts(p.days, D(2019, 1, 1)))
    iv = intervals(q, c)
    when = ["2019-02-05", "2019-08-06", "2020-02-04"]
    recent = {"accessionNumber": [f"x{i}" for i in range(3)], "form": ["8-K"] * 3, "items": ["2.02,9.01"] * 3, "acceptanceDateTime": [f"{d}T13:00:00.000Z" for d in when], "filingDate": when, "reportDate": [""] * 3, "primaryDocument": [""] * 3}
    raw = json.dumps({"name": "Idx", "filings": {"recent": recent, "files": []}}).encode()
    ix, _, st = build_index({"CIK0000000005.json": raw}.get, iv)
    assert ix["accession"].to_list() == ["x0", "x2"]                                         # 2019 年下半年它在标普 500，不在这个池里
    t = assign_tickers(ix, iv, p.days, {})
    assert t["ticker"].to_list() == ["IDX", "IDX"]
    ev = pl.DataFrame({"event_id": ["a", "b"], "ticker": ["IDX", "IDX"], "day0": [D(2019, 2, 5), D(2019, 8, 6)]})
    assert add_in_sp500(ev, iv.select("ticker", "start", "end"))["in_sp500"].to_list() == [True, False]
