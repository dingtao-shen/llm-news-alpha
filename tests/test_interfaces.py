"""接口文件的 schema 断言（docs/plan.md 5.2 节），用手写最小表。开发样本 dev_sample_edgar 的检查在 C3 加。"""
import datetime as dt

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from filings.schema import DOCS, EVENTS, PRED, TIMINGS, check_schema


def docs_row() -> dict:
    return {"doc_id": "0000320193-26-000024:EX-99.1", "ticker": "AAPL", "cik": 320193, "accession": "0000320193-26-000024", "form": "8-K", "items": "2.02,9.01",
            "exhibit_type": "EX-99.1", "ts_utc": dt.datetime(2026, 11, 2, 21, 30, 23), "title": "t", "body": "b", "body_chars": 1, "table_chars": 0, "url": "https://x", "is_main": True}


def events_row() -> dict:
    return {"event_id": "AAPL:2026-11-03", "doc_id": "0000320193-26-000024:EX-99.1", "ticker": "AAPL", "ts_et": dt.datetime(2026, 11, 2, 16, 30, 23),
            "day0": dt.date(2026, 11, 3), "timing": "after_hours", "fiscal_period_end": None, "is_amendment": False, "is_prelim": False, "late_filing": False, "in_sp500": True}


@pytest.mark.parametrize("row, schema", [(docs_row(), DOCS), (events_row(), EVENTS), ({"datetime": dt.date(2026, 11, 3), "instrument": "AAPL", "score": 0.1}, PRED)])
def test_schemas_accept_minimal_and_reject_missing_or_wrong_type(row, schema):
    df = pl.DataFrame([row], schema=schema)
    check_schema(df, schema, "x")
    check_schema(df.with_columns(pl.lit(1).alias("extra")), schema, "x")          # 允许额外列在后面
    first = next(iter(schema))
    with pytest.raises(AssertionError):
        check_schema(df.drop(first), schema, "x")
    with pytest.raises(AssertionError):
        check_schema(df.with_columns(pl.lit(1.5).cast(pl.Float32).alias(first)), schema, "x")


def test_v1_columns_are_gone():
    assert not {"news_id", "has_time", "time_precision", "date_fix", "source_file", "feature_day"} & (set(DOCS) | set(EVENTS))
    assert events_row()["timing"] in TIMINGS


def test_embedding_shard_schema():
    """接口文件 2：doc_id + fixed_size_list<float16, H>。"""
    emb = np.zeros((3, 8), dtype=np.float16)
    t = pa.table({"doc_id": pa.array(["a", "b", "c"]), "emb": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 8)})
    assert t.schema.field("emb").type == pa.list_(pa.float16(), 8) and t.schema.field("doc_id").type == pa.string()
