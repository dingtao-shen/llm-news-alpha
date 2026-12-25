"""事件研究：合成数据上还原已知系数、断点只用上一季度、路径与标签一致、时期限制。"""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from analysis import event_study as es
from data.sue import SUE
from tests.synthetic import world

D = dt.date


@pytest.fixture(scope="module")
def w():
    events, labels, pred, days = world()
    sue = pl.DataFrame({"cik": events["cik"], "period_end": events["fiscal_period_end"], "sue": np.random.default_rng(1).normal(size=len(events))}).with_columns(
        eps=0.0, eps_change=0.0, element=pl.lit("diluted"), filed=pl.col("period_end")).select(list(SUE))
    mcap = pl.DataFrame({"datetime": days}).join(pl.DataFrame({"instrument": events["ticker"].unique().sort()}).with_row_index("k"), how="cross").select(
        pl.col("datetime"), "instrument", (1e9 * (1 + pl.col("k"))).alias("mcap"))
    return events, labels, pred, sue, mcap


def q4(pred):
    """每年模型相同时，上年第四季度的分数就是它自己。"""
    return pred.filter(pl.col("datetime").dt.quarter() == 4)


def table(w, signal="finbert__head", period="selection"):
    events, labels, pred, sue, mcap = w
    return es.build_table(signal, period, events, labels, sue, pred, q4(pred), mcap)


def test_known_coefficients_are_recovered(w):
    """漂移 = 0.06·clip(score, ±1)：最低组约 −6%，最高组约 +6%；排名系数用同一批事件的真值算出来比较。"""
    t = table(w)
    truth = t.with_columns((0.06 * pl.col("signal").clip(-1, 1)).alias("drift_2_60"))
    for est in (es.fama_macbeth, es.pooled):
        got, want = est(t, "drift_2_60", ["signal"]), est(truth, "drift_2_60", ["signal"])
        assert got["coef"] == pytest.approx(want["coef"], abs=0.012) and got["t"] > 10 and got["n"] == len(t.drop_nulls("drift_2_60"))
    s = es.spread(t, "drift_2_60")
    assert s["spread"] == pytest.approx(0.12, abs=0.015) and s["means"][0] < s["means"][2] < s["means"][4]
    assert es.fama_macbeth(t, "drift_2_60", ["signal"])["quarters"] == 16


def test_control_absorbs_a_signal_that_only_repeats_it(w):
    """信号 = car01 加噪声，漂移只取决于 car01：不控制时显著，控制后接近零。"""
    rng = np.random.default_rng(3)
    t = table(w).with_columns(pl.Series("n1", rng.normal(size=len(table(w)))), pl.Series("n2", rng.normal(size=len(table(w)))))
    z = (pl.col("car01") - pl.col("car01").mean()) / pl.col("car01").std()
    t = t.with_columns((z + pl.col("n1")).alias("signal"), (0.02 * z + 0.02 * pl.col("n2")).alias("drift_2_20"))
    alone, controlled = es.pooled(t, "drift_2_20", ["signal"]), es.pooled(t, "drift_2_20", ["signal", "car01"])
    assert alone["t"] > 10 and abs(controlled["t"]) < 3 and abs(controlled["coef"]) < 0.2 * alone["coef"]


def test_nothing_is_found_in_noise(w):
    t = table(w).with_columns(pl.Series("signal", np.random.default_rng(5).normal(size=len(table(w)))))
    assert abs(es.pooled(t, "drift_2_60", ["signal"])["t"]) < 3 and abs(es.fama_macbeth(t, "drift_2_60", ["signal"])["t"]) < 3


def test_newey_west_uses_one_lag(w, monkeypatch):
    seen = []
    monkeypatch.setattr(es, "nw_tstat", lambda b, lag: seen.append(lag) or (0.0, 0.0))
    es.fama_macbeth(table(w), "drift_2_20", ["signal"])
    assert seen == [1]


def test_breakpoints_come_from_the_previous_quarter(w):
    events, labels, pred, sue, mcap = w
    a = table(w)
    first = a.filter(pl.col("quarter") == a["quarter"].min())
    assert first["group"].null_count() == 0                                          # 2020 年一季度用 2019 年四季度的信号
    q = 2021 * 4 + 2
    prev = pred.filter((pl.col("datetime") >= D(2021, 1, 1)) & (pl.col("datetime") < D(2021, 4, 1)))["score"]
    cut = [prev.quantile(i / 5, "linear") for i in range(1, 5)]
    this = a.filter(pl.col("quarter") == q)
    assert this["group"].to_list() == [1 + sum(s > c for c in cut) for s in this["signal"]]
    # 改动同季其他公司的信号，不影响一家公司的分组；季度内分组会变
    one = this["ticker"][0]
    bumped = pred.with_columns(pl.when((pl.col("datetime") >= D(2021, 4, 1)) & (pl.col("datetime") < D(2021, 7, 1)) & (pl.col("instrument") != one)).then(pl.col("score") + 5).otherwise(pl.col("score")).alias("score"))
    b = es.build_table("finbert__head", "selection", events, labels, sue, bumped, q4(bumped), mcap).filter((pl.col("quarter") == q) & (pl.col("ticker") == one)).row(0, named=True)
    assert b["group"] == this["group"][0] and b["group_within"] == 1


def test_yearly_model_changes_do_not_distort_first_quarter_groups(w):
    """2021 年的模型把分数压到十分之一：用当年模型给 2020 年四季度重新打分后，分组与没有变化时一样。"""
    events, labels, pred, sue, mcap = w
    y = pl.col("datetime").dt.year()
    shrunk = pred.with_columns(pl.when(y == 2021).then(pl.col("score") / 10).otherwise(pl.col("score")).alias("score"))
    lead = q4(pred).with_columns(pl.when(y == 2020).then(pl.col("score") / 10).otherwise(pl.col("score")).alias("score"))
    base, fixed, naive = table(w), es.build_table("finbert__head", "selection", events, labels, sue, shrunk, lead, mcap), es.build_table("finbert__head", "selection", events, labels, sue, shrunk, q4(pred), mcap)
    q1 = pl.col("quarter") == 2021 * 4 + 1
    assert fixed["group"].equals(base["group"]) and np.allclose(fixed.filter(q1)["signal_pit"], base.filter(q1)["signal_pit"])
    assert naive.filter(q1)["group"].is_in([1, 5]).sum() == 0                         # 直接用旧模型的分数：没有一个事件进得了两端
    none = es.build_table("finbert__head", "selection", events, labels, sue, pred, q4(pred).filter(y != 2020), mcap)
    assert none.filter(q1)["group"].null_count() == len(none.filter(q1)) and none.filter(~q1)["group"].equals(base.filter(~q1)["group"])
    with pytest.raises(ValueError, match="previous fourth quarter"):
        es.build_table("finbert__head", "selection", events, labels, sue, pred)


def test_too_few_events_for_groups_is_a_clear_error(w, tmp_path):
    t = table(w)
    with pytest.raises(ValueError, match="no event has a quintile group"):
        es.study("finbert__head", "selection", t.with_columns(pl.lit(None, dtype=pl.Int32).alias("group")), w[1], tmp_path / "r")
    assert not (tmp_path / "r").exists()


def test_paths_end_at_the_label(w):
    events, labels, *_ = w
    t = table(w)
    p = es.car_paths(t, labels)
    assert p["events"] == len(t) and p["days"][0] == -5 and p["days"][-1] == 60 and p["drift_days"][0] == 2
    want = dict(t.group_by("group").agg(pl.col("drift_2_60").mean()).iter_rows())
    for g in range(1, 6):
        assert p["drift"][g][-1] == pytest.approx(want[g]) and p["drift"][g][3] == pytest.approx(t.filter(pl.col("group") == g)["drift_2_5"].mean())


def test_size_is_known_before_the_event(w):
    events, labels, pred, sue, mcap = w
    t = table(w).sort("ticker")
    assert t.filter(pl.col("ticker") == "T000")["size"].unique().to_list() == [1] and t.filter(pl.col("ticker") == "T059")["size"].unique().to_list() == [3]
    late = es.build_table("finbert__head", "selection", events, labels, sue, pred, q4(pred), mcap.join(events.select(pl.col("day0").alias("datetime"), pl.col("ticker").alias("instrument")), on=["datetime", "instrument"], how="semi"))
    assert late["size"].null_count() == len(late)                                    # 只有事件日当天的市值：不能用


def test_period_limits(w):
    with pytest.raises(PermissionError, match="text signals"):
        table(w, "finbert__head", "full")
    for s in ("finbert__head", "car01"):
        with pytest.raises(PermissionError, match="locked"):
            table(w, s, "confirmation")
    t = table(w)
    assert t["day0"].min() >= D(2020, 1, 1) and t["day0"].max() <= D(2023, 12, 31)
    full = table(w, "car01", "full")
    assert full["day0"].max() >= D(2024, 1, 1) and full["day0"].min() < D(2019, 1, 1)
    with pytest.raises(ValueError):
        table(w, "car01", "everything")


def test_text_signal_never_reads_drift_after_the_selection_period(w):
    """把确认期的漂移换成会报错的值：文本信号的结果不变。"""
    events, labels, pred, sue, mcap = w
    poisoned = labels.with_columns(pl.when(pl.col("datetime") >= D(2024, 1, 1)).then(float("inf")).otherwise(pl.col(c)).alias(c) for c in es.DRIFTS)
    a, b = table(w), es.build_table("finbert__head", "selection", events, poisoned, sue, pred, q4(pred), mcap)
    assert a.equals(b)


def test_study_writes_the_report(w, tmp_path):
    events, labels, *_ = w
    r = es.study("sue", "full", table(w, "sue", "full"), labels, tmp_path)
    assert {x["subset"] for x in r["splits"]} >= {"2020", "盘前", "盘后", "小市值", "大市值"} and len(r["regressions"]) == 3 * 2 * 5
    text = (tmp_path / "sue__full.md").read_text()
    assert "## 五分组平均漂移" in text and "sue__full.png" in text and (tmp_path / "sue__full.png").stat().st_size > 10_000
