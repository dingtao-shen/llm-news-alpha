"""第二轮标签：窗口端点、基准、退市、可交易标记、分位，以及只含存活公司时拒绝计算公告后收益。"""
import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest

from common import load_paths
from data.panel import load_panel
from data.quarters import QUARTERS, quarter_of
from models import labels_r2 as m

D = dt.date
N = 400
DAYS = [d.date() for d in pd.bdate_range("2019-01-01", periods=N)]
E0 = 300                                                      # 事件日的行号
Q = quarter_of(DAYS[E0])


def prices(folder, series, gone=None):
    """series：代码 → 收盘价；开盘价 = 收盘价 × 1.01；AAA 的复权因子不是 1。gone：代码 → 最后一个有价格的行号。"""
    folder.mkdir(parents=True, exist_ok=True)
    for t, px in series.items():
        px = np.asarray(px, float); f = np.where(np.arange(N) < E0, 0.95, 1.0) if t == "AAA" else np.ones(N)        # AAA 在 E0 除息
        d = pd.DataFrame({"date": [str(x) for x in DAYS], "symbol": t, "open": px * 1.01, "high": px * 1.02, "low": px * 0.98, "close": px, "volume": 1e6, "adj_close": px * f, "factor": f})
        d.iloc[: (gone or {}).get(t, N - 1) + 1].to_csv(folder / f"{t}.csv", index=False)


def series(n_peers=8, seed=0):
    rng = np.random.default_rng(seed)
    path = lambda: 50 * np.cumprod(1 + rng.normal(0, 0.02, N))
    return {"SPY": path(), "AAA": path(), **{f"P{k}": path() for k in range(n_peers)}}


def quarter_table(rows):
    """rows：(ticker, size, industry, at_start)"""
    base = {"end": D(2030, 1, 1), "cik": 1, "as_of": DAYS[0], "price": 50.0, "adv20": 1e7, "larger_half": True, "sic": 2834}
    out = [{**base, "quarter": Q, "ticker": t, "at_start": s, "mcap": 1e9 * (n + 1), "turnover": 0.01 * (n + 1), "vol63": 0.01 * (n + 1), "size_tercile": z, "industry": g} for n, (t, z, g, s) in enumerate(rows)]
    return pl.DataFrame(out).select([pl.col(c).cast(t) for c, t in QUARTERS.items()])


def event(t="AAA", i=E0, at=dt.time(8)):
    return {"event_id": f"{t}:{DAYS[i]}", "doc_id": f"{t}{i}", "ticker": t, "ts_et": dt.datetime.combine(DAYS[i], at), "day0": DAYS[i], "timing": "pre_market", "cik": 1}


def caps(tickers, value=2.5e9):
    return pl.DataFrame([{"datetime": d, "instrument": t, "mcap": value, "adv20": 2.5e7} for t in tickers for d in DAYS])


def make(tmp_path, s, table, events, survivor_only=False, gone=None, delistings=None):
    prices(tmp_path, s, gone)
    p = load_panel(tmp_path, ["SPY", *sorted(set(s) - {"SPY"})], ("open", "close", "adj_close"))
    return m.build(pl.DataFrame(events), p, table, caps(s), survivor_only, delistings), p


SAME = [("AAA", 1, "banks", True), *((f"P{k}", 1, "banks", True) for k in range(6)), ("P6", 2, "banks", True), ("P7", 1, "food_agriculture", True)]


def test_window_endpoints_and_benchmark(tmp_path):
    s = series(); df, _ = make(tmp_path, s, quarter_table(SAME), [event()])
    r = df.row(0, named=True)
    a = s["AAA"] * np.where(np.arange(N) < E0, 0.95, 1.0); spy = s["SPY"]
    assert r["ret_d0"] == pytest.approx(a[E0] / a[E0 - 1] - spy[E0] / spy[E0 - 1])                    # 含除息
    assert r["overnight"] == pytest.approx(1.01 * a[E0] / a[E0 - 1] - 1.01 * spy[E0] / spy[E0 - 1])
    assert r["pre_20_2"] == pytest.approx(a[E0 - 2] / a[E0 - 21] - spy[E0 - 2] / spy[E0 - 21])
    for name, k in (("drift_1_1", 1), ("drift_1_5", 5), ("drift_1_20", 20), ("drift_1_60", 60)):
        peers = np.mean([s[f"P{j}"][E0 + k] / s[f"P{j}"][E0] - 1 for j in range(6)])                  # 不含本公司、别的市值组和别的行业
        assert r[f"raw_{name}"] == pytest.approx(a[E0 + k] / a[E0] - 1) and r[name] == pytest.approx(a[E0 + k] / a[E0] - 1 - peers)
    assert r["bench_level"] == "industry" and r["biotech"] and r["mom_12_1"] == pytest.approx(a[E0 - 21] / a[E0 - 252] - 1) and not r["ended_early"]
    assert (r["mcap"], r["turnover"]) == (2.5e9, 0.01) and r["size_rank"] == pytest.approx(2 / 9) and r["turnover_rank"] == pytest.approx(1 / 9)


def test_benchmark_falls_back_and_skips_late_joiners(tmp_path):
    s = series()
    few = [("AAA", 1, "banks", True), *((f"P{k}", 1, "banks", k > 1) for k in range(6)), ("P6", 1, "energy_mining", True), ("P7", 2, "banks", True)]          # P0、P1 季度中途才进来
    df, _ = make(tmp_path, s, quarter_table(few), [event()])
    peers = np.mean([s[f"P{j}"][E0 + 5] / s[f"P{j}"][E0] - 1 for j in range(2, 7)])
    assert df["bench_level"][0] == "size" and df["raw_drift_1_5"][0] - df["drift_1_5"][0] == pytest.approx(peers)
    df, _ = make(tmp_path, s, quarter_table([("AAA", None, "banks", True), *few[1:]]), [event()])
    assert df["bench_level"][0] == "pool" and df["drift_1_5"][0] is not None
    df, _ = make(tmp_path, s, quarter_table(few[:3]), [event()])
    assert df["bench_level"][0] is None and df["drift_1_5"][0] is None and df["raw_drift_1_5"][0] is not None


def test_delisted_stock_keeps_its_last_price_then_cash(tmp_path):
    s = series(); gone = {"AAA": E0 + 2, "P0": E0 + 1, "P1": E0 - 1}
    df, _ = make(tmp_path, s, quarter_table(SAME), [event()], gone=gone)
    r = df.row(0, named=True); own = s["AAA"][E0 + 2] / s["AAA"][E0] - 1
    assert r["raw_drift_1_5"] == pytest.approx(own) and r["raw_drift_1_60"] == pytest.approx(own) and r["ended_early"]
    peers = np.mean([s["P0"][E0 + 1] / s["P0"][E0] - 1, *(s[f"P{j}"][E0 + 5] / s[f"P{j}"][E0] - 1 for j in range(2, 6))])          # P1 在建仓前已退市，不进基准
    assert r["drift_1_5"] == pytest.approx(own - peers)
    dl = pd.DataFrame({"symbol": ["AAA", "P0"], "date": ["x", "y"], "ret": [-0.3, np.nan]})
    df, _ = make(tmp_path, s, quarter_table(SAME), [event()], gone=gone, delistings=dl)
    assert df["raw_drift_1_5"][0] == pytest.approx((1 + own) * 0.7 - 1) and df["raw_drift_1_1"][0] == pytest.approx(s["AAA"][E0 + 1] / s["AAA"][E0] - 1)


def test_windows_past_the_calendar_and_missing_prices_are_empty(tmp_path):
    s = series(); late = event(i=N - 3); none = event("ZZZ")
    q = quarter_table([*SAME, ("ZZZ", 1, "banks", True)])
    q = pl.concat([q, q.with_columns(pl.lit(quarter_of(DAYS[N - 3])).alias("quarter"))])
    df, _ = make(tmp_path, s, q, [late, none])
    a, z = df.filter(pl.col("instrument") == "AAA").row(0, named=True), df.filter(pl.col("instrument") == "ZZZ").row(0, named=True)
    assert a["drift_1_1"] is not None and a["drift_1_5"] is None and not a["ended_early"] and z["ret_d0"] is None and z["drift_1_5"] is None and z["bench_level"] is None


def test_tradable_needs_acceptance_before_half_past_three(tmp_path):
    ev = [event(at=dt.time(15, 29, 59)), event("P0", at=dt.time(15, 30)), {**event("P1"), "ts_et": dt.datetime.combine(DAYS[E0 - 1], dt.time(18)), "timing": "after_hours"}]
    df, _ = make(tmp_path, series(), quarter_table(SAME), ev)
    assert dict(df.select("instrument", "tradable").iter_rows()) == {"AAA": True, "P0": False, "P1": True}


def test_features_only_use_the_day_before(tmp_path):
    s = series(); a, p = make(tmp_path / "a", s, quarter_table(SAME), [event()])
    later = {t: np.where(np.arange(N) >= E0, x * 7, x) for t, x in s.items()}
    b, _ = make(tmp_path / "b", later, quarter_table(SAME), [event()])
    cols = ["mcap", "turnover", "vol63", "size_rank", "turnover_rank", "vol_rank", "mom_12_1", "pre_20_2"]
    assert a.select(cols).equals(b.select(cols))


def test_survivor_only_prices_refuse_forward_returns(tmp_path):
    df, p = make(tmp_path, series(), quarter_table(SAME), [event()], survivor_only=True)
    assert not [c for c in df.columns if "drift" in c] and df["ret_d0"][0] is not None
    with pytest.raises(PermissionError, match="only cover companies that still exist"):
        m.forward_returns(df, p, quarter_table(SAME), survivor_only=True)
    load_paths.cache_clear()
    with pytest.raises(PermissionError):
        m.load_drift(load_paths("edgar8k_smid"))
    load_paths.cache_clear()


def test_independent_recomputation_finds_a_wrong_value(tmp_path):
    s = series(); q = quarter_table(SAME)
    df, _ = make(tmp_path, s, q, [event(), event("P0"), event("P7")], gone={"P2": E0 + 3})
    v = m.verify(df, tmp_path, q)
    assert v["events"] == 3 and v["values"] == 9 and v["mismatched"] == []
    wrong = df.with_columns(pl.when(pl.col("instrument") == "P0").then(pl.col("drift_1_5") + 1e-6).otherwise(pl.col("drift_1_5")).alias("drift_1_5"))
    assert m.verify(wrong, tmp_path, q)["mismatched"] == [f"P0:{DAYS[E0]} drift_1_5"]
