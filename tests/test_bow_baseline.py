import datetime as dt

import numpy as np
import polars as pl
import pytest

from models.aggregate import read_year
from text.bow_baseline import event_texts, lm_polarity, lm_report, lm_scores, load_lm, tfidf

D = dt.date


def test_lm_polarity_counts():
    pos, neg = {"GAIN", "STRONG"}, {"LOSS", "WEAK", "DECLINE"}
    assert lm_polarity("Strong gain offsets a weak loss, loss again", pos, neg) == (2, 3, 8) and lm_polarity("", pos, neg) == (0, 0, 0)


def test_load_lm(tmp_path):
    (tmp_path / "LM.csv").write_text("Word,Negative,Positive\nGAIN,0,2009\nLOSS,2009,0\nTABLE,0,0\n")
    assert load_lm(tmp_path / "LM.csv") == ({"GAIN"}, {"LOSS"})


def test_event_texts_use_the_main_document_of_main_sample_events():
    ev = pl.DataFrame({"doc_id": ["b", "a", "c"], "ticker": ["B", "A", "C"], "day0": [D(2020, 1, 3), D(2020, 1, 3), D(2020, 1, 2)], "in_sp500": [True, True, False], "is_amendment": False, "is_prelim": False})
    docs = pl.DataFrame({"doc_id": ["a", "b", "c"], "title": ["Ta", "", "Tc"], "body": ["x", "y", "z"]})
    assert event_texts(ev, docs).select("instrument", "text").rows() == [("A", "Ta\nx"), ("B", "y")]
    with pytest.raises(ValueError, match="1 events have no document"):
        event_texts(ev, docs.filter(pl.col("doc_id") != "a"))


def test_lm_scores_and_report_skip_the_confirmation_period():
    n = 40
    df = pl.DataFrame({"datetime": [D(y, 2, 3) for y in (2021, 2025) for _ in range(n)], "instrument": [f"T{i}" for _ in range(2) for i in range(n)], "doc_id": "d", "text": ["gain " * i + "loss " * (n - i) for _ in range(2) for i in range(n)]})
    s = lm_scores(df, {"GAIN"}, {"LOSS"})
    assert s["score"][0] == -1 and s["score"][n // 2] == 0
    r = lm_report(s, s.select("datetime", "instrument", pl.col("score").alias("car01")))
    by = {w["test_year"]: w["targets"]["car01"] for w in r["windows"]}
    assert by[2021]["test"]["rank_ic"]["mean"] == pytest.approx(1) and by[2025] == {} and by[2020] == {}


def test_tfidf_vocabulary_comes_from_2015_to_2018(tmp_path):
    words = {2016: "revenue growth", 2017: "revenue decline", 2020: "pandemic revenue"}
    df = pl.DataFrame([{"datetime": D(y, 3, 2), "instrument": f"T{i}", "doc_id": f"{y}{i}", "text": w if i % 2 else "margin"} for y, w in words.items() for i in range(10)])
    m = tfidf(df, tmp_path, min_df=2)
    assert m["vocabulary"] == 4 and m["n_fit"] == 20                                       # pandemic 只在 2020 年出现，不进词表
    k, x = read_year(tmp_path / "year=2020.parquet")
    assert x.shape == (10, 4) and x.dtype == np.float16 and k["instrument"].to_list() == [f"T{i}" for i in range(10)]
