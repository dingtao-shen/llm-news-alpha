"""嵌入的输入表、分块池化与 ChronoBERT 版本对应。不加载模型。"""
import datetime as dt

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from common.periods import CHRONOBERT_VERSIONS, agg_name, chronobert_version, chronobert_years
from text.embed import HEAD_CHARS, build_inputs, check_inputs, existing_ids, pool_chunks, tokenize, write_shard
from text.embed_all import JOBS, coverage, job_dir


@pytest.fixture
def docs(tmp_path):
    n = 10
    df = pl.DataFrame({"doc_id": [f"a{i}:EX-99.1" for i in range(n)], "ts_utc": [dt.datetime(2015 + i, 12, 31, 22) for i in range(n)], "title": ["", None, *[f"T{i}" for i in range(2, n)]], "body": ["b" * 10_000] * n})
    df.write_parquet(tmp_path / "docs.parquet")
    return tmp_path / "docs.parquet"


def test_chronobert_versions():
    assert {y: chronobert_version(y) for y in range(2020, 2027)} == {2020: "20191231", 2021: "20201231", 2022: "20211231", 2023: "20221231", 2024: "20231231", 2025: "20241231", 2026: "20241231"}
    assert len(CHRONOBERT_VERSIONS) == 6 and chronobert_years("20191231") == (2015, 2020) and chronobert_years("20241231") == (2015, 2026)
    for y in range(2020, 2027):
        assert int(chronobert_version(y)[:4]) < y                                  # 知识截止早于测试年
    with pytest.raises(ValueError):
        chronobert_version(2019)
    assert agg_name("chronobert", 2026) == "chronobert-20241231" and agg_name("finbert", 2026) == "finbert"


def test_inputs_text_years_and_row_groups(docs, tmp_path):
    out = tmp_path / "_inputs" / "head.parquet"
    assert build_inputs(docs, "head", out, 4) == 10
    df, pf = pl.read_parquet(out), pq.ParquetFile(out)
    assert df["text"][0] == "b" * HEAD_CHARS and df["text"][2] == "T2\n" + "b" * HEAD_CHARS             # 没有标题时不留空行
    assert [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)] == [4, 4, 2]
    assert build_inputs(docs, "head", out, 4, years=(2016, 2018)) == 3 and build_inputs(docs, "full", out, 4, limit=1) == 1
    assert len(pl.read_parquet(out)["text"][0]) == 10_000
    assert build_inputs(docs, "head", tmp_path / "none.parquet", 4, exclude_ids=set(pl.read_parquet(docs)["doc_id"])) == 0 and not (tmp_path / "none.parquet").exists()
    with pytest.raises(ValueError):
        build_inputs(docs, "title", out, 4)


def test_inputs_from_an_older_docs_table_are_refused(docs, tmp_path):
    out = tmp_path / "_inputs" / "head.parquet"
    build_inputs(docs, "head", out, 4)
    check_inputs(out, docs)
    pl.read_parquet(docs).with_columns(pl.lit("new").alias("body")).write_parquet(docs)
    with pytest.raises(SystemExit, match="older docs.parquet"):
        check_inputs(out, docs)


def test_unsorted_documents_are_refused(docs, tmp_path):
    pl.read_parquet(docs).reverse().write_parquet(docs)
    with pytest.raises(ValueError, match="sorted"):
        build_inputs(docs, "head", tmp_path / "x.parquet", 4)


def test_chunks_are_weighted_by_tokens():
    emb = np.array([[1, 0], [4, 0], [0, 2]], dtype=np.float16)
    assert pool_chunks(emb, np.array([0, 0, 1]), [30, 10, 7], 2).tolist() == [[1.75, 0], [0, 2]]


def test_tokenize_modes():
    class Tok:
        def __call__(self, texts, truncation, max_length, return_overflowing_tokens, **kw):
            assert truncation and kw["add_special_tokens"]
            parts = [(i, list(range(k, min(k + max_length, len(t))))) for i, t in enumerate(texts) for k in range(0, len(t), max_length)]
            if not return_overflowing_tokens:
                return {"input_ids": [list(range(min(len(t), max_length))) for t in texts]}
            return {"input_ids": [p for _, p in parts], "overflow_to_sample_mapping": [i for i, _ in parts]}
    ids, owner = tokenize(Tok(), ["x" * 5, "x" * 2], 2)
    assert [len(x) for x in ids] == [2, 2] and owner.tolist() == [0, 1]
    ids, owner = tokenize(Tok(), ["x" * 5, "x" * 2], 2, chunk=True)
    assert [len(x) for x in ids] == [2, 2, 1, 2] and owner.tolist() == [0, 0, 0, 1]


def test_coverage_counts_each_model(docs, tmp_path):
    ids = pl.read_parquet(docs)["doc_id"].to_list()
    for m, keep in (("minilm", ids), ("chronobert-20191231", ids[:6]), ("finbert", ids[:9])):
        (tmp_path / m / "head").mkdir(parents=True)
        write_shard(tmp_path / m / "head" / "part-00000.parquet", keep, np.zeros((len(keep), 4), dtype=np.float16))
    assert existing_ids(tmp_path / "finbert" / "head") == set(ids[:9])
    c = coverage(tmp_path, pl.read_parquet(docs), "head", [("minilm", None), ("chronobert", "20191231"), ("finbert", None)])
    assert [(x["documents"], x["missing"], x["extra"]) for x in c] == [(10, 0, 0), (6, 0, 0), (10, 1, 0)]


def test_all_jobs_run_small_to_large():
    assert [job_dir(*j) for j in JOBS] == ["minilm", "finbert", *(f"chronobert-{v}" for v in CHRONOBERT_VERSIONS), "llama3_base"]
