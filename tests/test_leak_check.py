"""泄漏断言：每一类违规都要报错，正常的产物要通过。"""
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from filings.events import LeakError, check_point_in_time
from models import leak_check as lc
from models.aggregate import write_year
from text.embed import write_shard

D, T = dt.date, dt.datetime


def weekdays(a: dt.date, b: dt.date) -> list[dt.date]:
    return [d for i in range((b - a).days + 1) if (d := a + dt.timedelta(days=i)).weekday() < 5]


CAL = np.array(weekdays(D(2020, 1, 2), D(2021, 12, 31)), dtype="datetime64[D]")


def tables(ts_utc=T(2020, 7, 23, 20, 5), day0=D(2020, 7, 24), form="8-K", is_main=True, ts_et=T(2020, 7, 23, 16, 5), amended=False):
    e = pl.DataFrame({"event_id": ["A:x"], "doc_id": ["a:EX-99.1"], "ts_et": [ts_et], "day0": [day0], "is_amendment": [amended]})
    return e, pl.DataFrame({"doc_id": ["a:EX-99.1"], "ts_utc": [ts_utc], "form": [form], "is_main": [is_main]})


def test_after_close_filing_belongs_to_the_next_trading_day():
    assert check_point_in_time(*tables(), CAL) == 1
    assert check_point_in_time(*tables(ts_utc=T(2020, 7, 23, 19, 59, 59), ts_et=T(2020, 7, 23, 15, 59, 59), day0=D(2020, 7, 23)), CAL) == 1
    assert check_point_in_time(*tables(ts_utc=T(2020, 7, 25, 14), ts_et=T(2020, 7, 25, 10), day0=D(2020, 7, 27)), CAL) == 1                # 周六提交归周一


@pytest.mark.parametrize("change, message", [
    (dict(day0=D(2020, 7, 23)), "at or after 16:00"),                                                                     # 盘后的稿子算成当天
    (dict(ts_utc=T(2020, 7, 23, 20), ts_et=T(2020, 7, 23, 16), day0=D(2020, 7, 23)), "at or after 16:00"),                # 恰好 16:00
    (dict(day0=D(2020, 7, 27)), "before the previous close"),                                                             # 事件日记晚了
    (dict(ts_et=T(2020, 7, 23, 15, 5)), "differs from the acceptance time"),                                              # 时区偏了一小时
    (dict(day0=D(2020, 7, 25)), "not a trading day"), (dict(is_main=False), "main document"), (dict(form="8-K/A"), "is_amendment")])
def test_each_violation_is_reported(change, message):
    with pytest.raises(LeakError, match=message):
        check_point_in_time(*tables(**change), CAL)


def test_event_without_document_is_reported():
    e, d = tables()
    with pytest.raises(LeakError, match="no document"):
        check_point_in_time(e, d.with_columns(pl.lit("b").alias("doc_id")), CAL)


@pytest.fixture
def world(tmp_path):
    """两家公司、2019 Q4 至 2021 Q2 的事件，配好文档、嵌入分片、聚合、预测和 Ridge 报告。"""
    rng, rows = np.random.default_rng(0), []
    cal = np.array(weekdays(D(2019, 9, 2), D(2021, 12, 31)), dtype="datetime64[D]")
    for t in "AB":
        for d in (D(2019, 10, 22), D(2020, 1, 21), D(2020, 10, 20), D(2021, 1, 19), D(2021, 4, 20)):
            rows.append({"event_id": f"{t}:{d}", "doc_id": f"{t}-{d}:EX-99.1", "ticker": t, "ts_et": T.combine(d, dt.time(7)), "day0": d, "is_amendment": False, "is_prelim": False, "in_sp500": True})
    events = pl.DataFrame(rows)
    docs = events.select("doc_id", (pl.col("ts_et").dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").dt.replace_time_zone(None)).alias("ts_utc"), pl.lit("8-K").alias("form"), pl.lit(True).alias("is_main"))
    paths = {"filings": {"events": str(tmp_path / "events.parquet"), "docs": str(tmp_path / "docs.parquet")}, "raw": {"prices_csv": str(tmp_path)}, "results": "results",
             "agg_dir": str(tmp_path / "agg"), "emb_dir": str(tmp_path / "emb"), "pred_dir": str(tmp_path / "preds")}
    events.write_parquet(paths["filings"]["events"]); docs.write_parquet(paths["filings"]["docs"])
    pl.DataFrame({"date": [str(d) for d in cal]}).write_csv(tmp_path / "SPY.csv")
    ids, E = docs["doc_id"].to_list(), rng.normal(size=(len(docs), 4)).astype(np.float16)
    (tmp_path / "emb/minilm/head").mkdir(parents=True); write_shard(tmp_path / "emb/minilm/head/part-00000.parquet", ids, E)
    keys = lc.event_keys(events)
    for name, meta in (("minilm", {"events": len(keys)}), ("tfidf", {"fit_years": [2015, 2018]})):
        out = tmp_path / "agg" / name / "head"
        for (y,), g in keys.group_by(pl.col("datetime").dt.year(), maintain_order=True):
            write_year(out / f"year={y}.parquet", g, E[[ids.index(i) for i in g["doc_id"]]])
        (out / "_meta.json").write_text(json.dumps(meta))
    (tmp_path / "preds").mkdir(); (tmp_path / "results/edgar/ridge").mkdir(parents=True)
    score = keys.select("datetime", "instrument").with_columns(pl.lit(0.0).alias("score"))
    score.filter(pl.col("datetime") >= D(2021, 1, 1)).write_parquet(tmp_path / "preds/minilm__head.parquet")
    score.filter(pl.col("datetime").is_between(D(2020, 10, 1), D(2020, 12, 31))).write_parquet(tmp_path / "preds/minilm__head__prev_q4.parquet")
    window = {"test_year": 2021, "train_years": [2015, 2019], "val_year": 2020, "embedding": "minilm"}
    (tmp_path / "results/edgar/ridge/minilm__head.json").write_text(json.dumps({"model": "minilm", "windows": [window]}))
    return tmp_path, paths, events


def test_clean_artifacts_pass(world):
    root, paths, events = world
    out = lc.run(paths, root)
    assert out == {"events": 10, "aggregates": {"minilm/head": 10, "tfidf/head": 10}, "ridge_windows": {"minilm__head": 1}, "predictions": {"minilm__head": 4}}


def test_swapped_vectors_and_wrong_documents_are_reported(world):
    root, paths, events = world
    f = root / "agg/minilm/head/year=2021.parquet"
    k, X = lc.read_year(f)
    write_year(f, k, X[::-1].copy())
    with pytest.raises(LeakError, match="vectors differ"):
        lc.run(paths, root)
    write_year(f, k.with_columns(pl.col("doc_id").reverse()), X)
    with pytest.raises(LeakError, match="main document"):
        lc.run(paths, root)


def test_predictions_outside_their_period_are_reported(world):
    root, paths, events = world
    p = root / "preds/minilm__head__prev_q4.parquet"
    pl.read_parquet(root / "preds/minilm__head.parquet").write_parquet(p)
    with pytest.raises(LeakError, match="fourth quarter"):
        lc.run(paths, root)
    pl.read_parquet(p).with_columns(pl.lit("Z").alias("instrument")).unique().write_parquet(root / "preds/minilm__head.parquet")
    with pytest.raises(LeakError, match="not a main-sample event"):
        lc.run(paths, root)


@pytest.mark.parametrize("change, message", [(dict(val_year=2021), "overlap"), (dict(train_years=[2015, 2020]), "overlap"), (dict(embedding="chronobert-20211231"), "knows the test year")])
def test_window_violations_are_reported(change, message):
    w = {"test_year": 2021, "train_years": [2015, 2019], "val_year": 2020, "embedding": "chronobert-20201231"}
    assert lc.check_windows({"model": "chronobert", "windows": [w]}) == 1
    with pytest.raises(LeakError, match=message):
        lc.check_windows({"model": "chronobert", "windows": [w | change]})


def test_pca_and_vocabulary_must_be_fitted_before_the_first_validation_year():
    lc.check_fit_years({"fit_years": [2015, 2018]}, "tfidf")
    with pytest.raises(LeakError, match="first validation year"):
        lc.check_fit_years({"fit_years": [2015, 2019]}, "tfidf")
