"""组合回测：建仓与离场的日子、断点、对照同构、市值加权、确认期隔离、alpha、判定门 C、稳健性与安慰剂。"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from analysis import backtest as bt, robustness as rb
from analysis.longshort import MIN_SIDE, active_event, alpha, max_drawdown, portfolio_series, side_weights, summarize
from analysis.prereg import Access
from data.sue import SUE
from tests.synthetic import world

D = dt.date
dates = lambda m: [d.date() for d in m.index]
KEY = Access({}, "p" * 40, "f" * 40)


# ---------------------------------------------------------------- 基础函数
def test_an_event_is_held_from_day_2_to_day_h():
    a = active_event(np.array([3]), np.array([1]), (20, 2), 5)
    assert np.flatnonzero(a[:, 1] == 0).tolist() == [5, 6, 7, 8] and (a[:, 0] == -1).all()              # d0 = 3：收益日 d0+2 … d0+5
    assert np.flatnonzero(active_event(np.array([17]), np.array([0]), (20, 1), 60)[:, 0] == 0).tolist() == [19]          # 样本末端截断


def test_a_newer_event_replaces_the_old_one_from_its_own_day_2():
    a = active_event(np.array([10, 0]), np.array([0, 0]), (40, 1), 20)[:, 0]                             # 输入不必按时间排序
    assert np.flatnonzero(a == 1).tolist() == list(range(2, 12)) and np.flatnonzero(a == 0).tolist() == list(range(12, 31))


def test_side_weights_are_dollar_neutral_and_need_both_sides():
    s = np.zeros((3, 20), dtype=int); s[0, :5] = 1; s[0, 5:15] = -1; s[1, :5] = 1; s[1, 5:9] = -1        # 第 1 天空头只有 4 只
    w = side_weights(s)
    assert np.allclose(w[0, :5], 0.2) and np.allclose(w[0, 5:15], -0.1) and not w[1:].any()
    size = np.ones((3, 20)); size[0, 0] = 6; size[0, 14] = np.nan
    v = side_weights(s, size)
    assert v[0, 0] == pytest.approx(0.6) and v[0, 14] == 0 and v[0].sum() == pytest.approx(0) and np.abs(v[0]).sum() == pytest.approx(2)
    size[0, 0] = np.nan
    assert not side_weights(s, size)[0].any()                                                          # 缺市值后多头只剩 4 只


def test_turnover_and_costs_of_a_round_trip():
    """10 只股票同一天建仓、同一天离场：换手 2 + 2，成本 = 费率 × 4。"""
    pos, col = np.zeros(10, dtype=int), np.arange(10)
    held = active_event(pos, col, (10, 10), 5)
    side = np.r_[np.ones(5, dtype=int), -np.ones(5, dtype=int)]
    W = pd.DataFrame(side_weights(np.where(held >= 0, side[held], 0)))
    R = pd.DataFrame(np.where(np.arange(10) < 5, 0.01, 0.0) * np.ones((10, 1)))
    ps = portfolio_series(W, R)
    assert ps["turnover"].round(12).tolist() == [0, 0, 2, 0, 0, 0, 2, 0, 0, 0] and ps["gross"].round(12).tolist() == [0, 0, .01, .01, .01, .01, 0, 0, 0, 0]
    s = summarize(ps, 10)
    assert s["ann_return_net"] == pytest.approx((0.04 - 0.004) / 10 * 252) and s["active_days"] == 4


def test_max_drawdown():
    assert max_drawdown(pd.Series([-0.1, 0.5, -0.2, 0.1])) == pytest.approx(-0.2) and max_drawdown(pd.Series([-0.1, 0.0])) == pytest.approx(-0.1) and max_drawdown(pd.Series([0.1, 0.1])) == 0


def test_alpha_recovers_a_known_intercept():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"car01": rng.normal(0, .01, 1500), "mkt": rng.normal(0, .01, 1500), "sue": 0.0})
    y = 0.0005 + 0.8 * X["car01"] + pd.Series(rng.normal(0, .003, 1500))
    a = alpha(y, X)
    assert a["alpha_ann"] == pytest.approx(0.126, abs=0.04) and a["t"] > 4 and a["beta"]["car01"] == pytest.approx(0.8, abs=0.03) and "sue" not in a["beta"]


# ---------------------------------------------------------------- 合成数据
@pytest.fixture(scope="module")
def data():
    events, labels, pred, days = world(n_tickers=100, end="2025-06-30", noise=0.01, react=0.02)
    sue = pl.DataFrame({"cik": events["cik"], "period_end": events["fiscal_period_end"], "sue": np.random.default_rng(1).normal(size=len(events))}).with_columns(eps=0.0, eps_change=0.0, element=pl.lit("diluted"), filed=pl.col("period_end")).select(list(SUE))
    mcap = pl.DataFrame({"datetime": days}).join(pl.DataFrame({"instrument": events["ticker"].unique().sort()}).with_row_index("k"), how="cross").select("datetime", "instrument", (1e9 * (1 + pl.col("k"))).alias("mcap"))
    pred = pred.with_columns((pl.col("score") * 0.5).alias("score_fixed"), pl.col("score").alias("score_car_m1_p1"))
    return {"events": events, "labels": labels, "sue": sue, "mcap": mcap}, pred


def preds(pred):
    p = pred.select("datetime", "instrument", "score")
    return {"pred": p, "prev_q4": p.filter(pl.col("datetime").dt.quarter() == 4)}


def tables(inputs, pred, period="full"):
    k = KEY if period == "full" else None
    return {"text": bt.event_table("finbert__head", period, inputs, preds(pred), k)} | {c: bt.event_table(c, period, inputs, access=k) for c in bt.CONTROLS}


@pytest.fixture(scope="module")
def full(data):
    inputs, pred = data
    t, m = tables(inputs, pred), bt.load_market(inputs["labels"], inputs["mcap"], "full")
    return t, m, *bt.run(t, m)


def test_weights_follow_the_event_table(full):
    """逐日用事件表手工重算等权权重。"""
    t, m, *_ = full
    W = bt.weights(t["text"], m, 20)
    day = {d: i for i, d in enumerate(dates(m.R))}
    for i in (300, 700, 1200):
        latest = {}
        for r in t["text"].sort("day0").iter_rows(named=True):
            if 2 <= i - day[r["day0"]]:
                latest[r["ticker"]] = r
        held = {k: r["group"] for k, r in latest.items() if i - day[r["day0"]] <= 20}
        want = {s: sorted(k for k, g in held.items() if g == s) for s in (1, 5)}
        got = W.iloc[i]
        ok = min(len(want[1]), len(want[5])) >= MIN_SIDE
        assert sorted(got[got > 0].index) == (want[5] if ok else []) and sorted(got[got < 0].index) == (want[1] if ok else [])


def test_known_drift_is_earned_and_costs_reduce_it(full):
    """最高组与最低组每天相差约 0.12 / 59；60 天等权组合的毛收益应当接近它。"""
    *_, res, series = full
    p = res["portfolios"]["text"]["60_ew"]["spans"]
    assert set(p) == {"全期", "选择期", "确认期"} and series["text", 60, "ew"]["gross"][series["text", 60, "ew"]["exposure"] > 0].mean() == pytest.approx(0.12 / 59, rel=0.2)
    s = [p["全期"][str(c)]["sharpe_net"] for c in (0, 5, 10, 20)]
    assert s == sorted(s, reverse=True) and s[0] == p["全期"]["0"]["sharpe_gross"] and p["选择期"]["0"]["days"] + p["确认期"]["0"]["days"] == p["全期"]["0"]["days"]
    assert bt.gate_c(res)["horizons"][60]["sharpe_ok"] and abs(res["portfolios"]["sue"]["60_ew"]["spans"]["全期"]["0"]["sharpe_gross"]) < 2.5


def test_control_portfolios_have_the_same_structure(data, full):
    """把文本信号换成 car01 本身：组合逐日与 car01 对照组合相同。"""
    inputs, _ = data
    t, m, _, series = full
    lab = inputs["labels"].select("datetime", "instrument", pl.col("car01").alias("score")).drop_nulls()
    same = bt.event_table("finbert__head", "full", inputs, preds(inputs["events"].select(pl.col("day0").alias("datetime"), pl.col("ticker").alias("instrument")).join(lab, on=["datetime", "instrument"])), KEY)
    for w in ("ew", "vw"):
        assert np.allclose(bt.portfolio(same, m, 20, w), series["car01", 20, w])


def test_later_signals_in_the_same_quarter_do_not_move_the_weights(data, full):
    inputs, pred = data
    t, m, *_ = full
    cut = D(2022, 5, 13)
    changed = pred.with_columns(pl.when((pl.col("datetime") > cut)).then(-3 * pl.col("score") + 1).otherwise(pl.col("score")).alias("score"))
    a, b = bt.weights(t["text"], m, 20), bt.weights(bt.event_table("finbert__head", "full", inputs, preds(changed), KEY), m, 20)
    known = np.arange(len(m.R)) <= dates(m.R).index(cut) + 2                                               # 到 cut 当天公告的事件，最早在两个收益日之后进组合
    assert a[known].equals(b[known]) and not a[~known].equals(b[~known])


def test_value_weights_use_the_previous_close(data):
    inputs, pred = data
    day = D(2022, 8, 10)
    bumped = inputs["mcap"].with_columns(pl.when(pl.col("datetime") == day).then(pl.col("mcap") * pl.col("instrument").hash(1).mod(7).add(1)).otherwise(pl.col("mcap")).alias("mcap"))
    t = bt.event_table("finbert__head", "selection", inputs, preds(pred))
    a, b = (bt.weights(t, bt.load_market(inputs["labels"], x, "selection"), 60, "vw") for x in (inputs["mcap"], bumped))
    moved = [d for d in a.index if not np.allclose(a.loc[d], b.loc[d])]
    assert moved == [a.index[dates(a).index(day) + 1]]


def test_events_without_a_price_at_entry_are_left_out(data):
    inputs, pred = data
    t = bt.event_table("finbert__head", "selection", inputs, preds(pred))
    one = t.filter(pl.col("group") == 5).row(40, named=True)
    t = t.filter((pl.col("ticker") != one["ticker"]) | (pl.col("event_id") == one["event_id"]))              # 这只股票只留一个事件
    m = bt.load_market(inputs["labels"], None, "selection")
    i = dates(m.R).index(one["day0"])
    before = bt.weights(t, m, 60)
    m.R.iloc[i + 1:, m.R.columns.get_loc(one["ticker"])] = np.nan
    after = bt.weights(t, m, 60)
    assert m.size is None and before.iloc[i + 2][one["ticker"]] > 0 and after.iloc[i + 2][one["ticker"]] == 0


def test_the_selection_period_backtest_cannot_see_2024(data):
    """2024 年起的收益、漂移和预测全换掉，选择期的结果一个数都不变；没有通行证也进不了全期。"""
    inputs, pred = data
    late = pl.col("datetime") >= D(2024, 1, 1)
    bad = inputs | {"labels": inputs["labels"].with_columns(pl.when(late).then(float("inf")).otherwise(pl.col(c)).alias(c) for c in ("ret", "mkt", "drift_2_5", "drift_2_20", "drift_2_60"))}
    other = pred.with_columns(pl.when(late).then(-pl.col("score")).otherwise(pl.col("score")).alias("score"))
    a, b = (bt.run(tables(i, p, "selection"), bt.load_market(i["labels"], i["mcap"], "selection"))[0] for i, p in ((inputs, pred), (bad, other)))
    assert json.dumps(a) == json.dumps(b) and a["last"] <= "2023-12-31" and list(a["portfolios"]["text"]["20_ew"]["spans"]) == ["选择期"]
    with pytest.raises(PermissionError, match="locked"):
        bt.event_table("finbert__head", "full", inputs, preds(pred))


@pytest.mark.parametrize("s, late, t, ok", [(0.51, 0.01, 2.1, True), (0.5, 0.01, 2.1, False), (0.9, -0.01, 2.1, False), (0.9, 0.01, 2.0, False)])
def test_gate_c_needs_all_three_on_one_horizon(s, late, t, ok):
    def res(**k):
        cell = lambda h: k.get(h, (0.0, -1.0, 0.0))
        return {"portfolios": {"text": {f"{h}_ew": {"spans": {"全期": {"10": {"sharpe_net": cell(f"h{h}")[0]}}, "确认期": {"10": {"ann_return_net": cell(f"h{h}")[1]}}}} for h in (20, 60)}},
                "alpha": {f"{h}_ew": {bt.GATE_FACTORS: {"全期": {"t": cell(f"h{h}")[2]}}} for h in (20, 60)}}
    assert bt.gate_c(res(h20=(s, late, t)))["passed"] is ok and bt.gate_c(res(h60=(s, late, t)))["passed"] is ok
    assert not bt.gate_c(res(h20=(0.9, 0.01, 0.0), h60=(0.0, 0.01, 3.0)))["passed"]                       # 三条分散在两个持有期不算


# ---------------------------------------------------------------- 稳健性与入口
@pytest.fixture(scope="module")
def files(data, tmp_path_factory):
    d = tmp_path_factory.mktemp("bt")
    inputs, pred = data
    for n in ("events", "labels", "sue", "mcap"):
        inputs[n].write_parquet(d / f"{n}.parquet")
    for k, m in enumerate(("finbert", "chronobert", "llama3_base-pca256")):
        p = pred.with_columns(pl.col("score") + pl.Series(k * np.random.default_rng(k).normal(size=len(pred))))
        p.write_parquet(d / f"{m}__head.parquet"); p.filter(pl.col("datetime").dt.quarter() == 4).write_parquet(d / f"{m}__head__prev_q4.parquet")
    return d, {"filings": {"events": str(d / "events.parquet")}, "labels": str(d / "labels.parquet"), "sue": str(d / "sue.parquet"), "market_cap": str(d / "mcap.parquet"), "pred_dir": str(d), "results": "results"}


def test_robustness_changes_one_thing_at_a_time(files):
    d, paths = files
    r = bt.start(paths, "c" * 40, "selection", "finbert__head", "robustness", "x", d)
    res = rb.run(r, paths, n_shuffles=20)
    v = res["variants"]
    assert list(v)[0] == "主设定" and len(v) == 1 + 6 + 2 + 2 + 1 and v["只用盘前公告"]["events"] + v["只用盘后公告"]["events"] == v["主设定"]["events"]
    a, b = v["主设定"]["horizons"][20]["选择期"], v["固定相对 λ = 10"]["horizons"][20]["选择期"]
    assert a == b                                                                                          # 只差倍数，分组不变
    p = res["placebo"][60]
    assert p["actual"] == pytest.approx(v["主设定"]["horizons"][60]["选择期"]["sharpe_gross"]) and p["actual"] > 5 and abs(p["mean"]) < 0.5 and p["share_above"] == 0
    text = rb.report(res, bt.head_of(r))
    assert "## 持有 60 天" in text and "安慰剂" in text and "确认期" not in text


def test_shuffling_keeps_each_quarter_s_groups(data):
    """打乱只在季度内进行：某个季度全是最高组时，它打乱后仍然全是最高组。"""
    inputs, pred = data
    t = bt.event_table("finbert__head", "selection", inputs, preds(pred))
    m = bt.load_market(inputs["labels"], None, "selection")
    odd = t.with_columns(pl.when(pl.col("quarter") % 2 == 0).then(5).otherwise(1).cast(pl.Int32).alias("group"))
    s = rb.shuffled_sharpes(odd, m, 60, n=5)
    assert np.isnan(rb.shuffled_sharpes(t.head(20), m, 5, n=5)["share_above"])                          # 从来没有持仓：没有实际值可比
    assert s["p05"] == pytest.approx(s["actual"]) and s["p95"] == pytest.approx(s["actual"])


def test_backtest_writes_the_selection_report(files):
    d, paths = files
    r = bt.start(paths, "c" * 40, "selection", "finbert__head", "backtest", "x", d)
    res = bt.backtest(r, paths)
    text = r.out.with_suffix(".md").read_text()
    assert "gate_c" not in res and "判定门 C" not in text and "### SUE 组合" in text and r.out.with_suffix(".png").stat().st_size > 10_000 and json.loads(r.out.read_text())["signal"] == "finbert__head"


def test_the_full_period_needs_the_lock_and_gate_b2(files, tmp_path, monkeypatch):
    _, paths = files
    with pytest.raises(PermissionError, match="does not exist"):
        bt.start(paths, "c" * 40, "full", None, "backtest", "x", tmp_path)
    with pytest.raises(SystemExit, match="drop --signal"):
        bt.start(paths, "c" * 40, "full", "minilm__head", "backtest", "x", tmp_path)
    with pytest.raises(SystemExit, match="needs --signal"):
        bt.start(paths, "c" * 40, "selection", None, "backtest", "x", tmp_path)
    used = []
    monkeypatch.setattr(bt.prereg, "check_lock", lambda root: Access({"model": "finbert"}, "p", "f"))
    monkeypatch.setattr(bt.prereg, "open_confirmation", lambda *a: used.append(a) or KEY)
    out = tmp_path / "results/edgar/confirmation"; out.mkdir(parents=True)
    for b2 in (None, False):
        if b2 is not None:
            (out / "primary.json").write_text(json.dumps({"gate_b2": {"passed": b2}}))
        with pytest.raises(SystemExit, match="gate B2"):
            bt.start(paths, "c" * 40, "full", None, "backtest", "x", tmp_path)
    (out / "primary.json").write_text(json.dumps({"gate_b2": {"passed": True}}))
    assert not used
    r = bt.start(paths, "c" * 40, "full", None, "backtest", "组合回测", tmp_path)
    assert r.signal == "finbert__head" and used[0][1] == "组合回测" and used[0][2] == "results/edgar/backtest/finbert__head__full.json"
    r.out.parent.mkdir(parents=True); r.out.write_text("{}")
    with pytest.raises(SystemExit, match="computed once"):
        bt.start(paths, "c" * 40, "full", None, "backtest", "x", tmp_path)
