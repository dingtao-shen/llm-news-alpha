"""事件嵌入：键对得上、缺嵌入报错、按事件日年份分片；PCA 只看拟合期。"""
import datetime as dt

import numpy as np
import polars as pl
import pytest

from models.aggregate import aggregate, load_embeddings, read_year, write_year
from models.pca_export import export, fit_pca, transform
from text.embed import write_shard

D = dt.date


def events(rows):
    return pl.DataFrame([{"event_id": f"{t}:{d}", "doc_id": i, "ticker": t, "day0": d, "in_sp500": True, "is_amendment": a, "is_prelim": p} for i, t, d, a, p in rows])


EV = events([("d1", "B", D(2020, 1, 2), False, False), ("d2", "A", D(2020, 1, 2), False, False), ("d3", "A", D(2021, 1, 4), False, False), ("d4", "A", D(2020, 1, 15), False, True), ("d5", "B", D(2020, 5, 1), True, False)])


def shard(path, ids, vals):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_shard(path, ids, np.array([[v, -v] for v in vals], dtype=np.float16))


def test_each_event_gets_the_embedding_of_its_document(tmp_path):
    e = tmp_path / "emb"
    shard(e / "part-00000.parquet", ["d0", "d1", "d3"], [0, 1, 3]); shard(e / "delta-x-part-00000.parquet", ["d2", "d4"], [2, 4])
    s = aggregate(EV, e, tmp_path / "agg")
    k, x = read_year(tmp_path / "agg" / "year=2020.parquet")
    assert k["instrument"].to_list() == ["A", "B"] and x.tolist() == [[2, -2], [1, -1]] and x.dtype == np.float16          # 预告与修订稿不进
    assert s["years"] == {2020: 2, 2021: 1} and k["doc_id"].to_list() == ["d2", "d1"]


def test_a_missing_embedding_is_an_error_unless_the_version_does_not_cover_the_year(tmp_path):
    shard(tmp_path / "emb" / "part-00000.parquet", ["d1", "d2"], [1, 2])
    with pytest.raises(ValueError, match="1 of 3 events have no embedding"):
        aggregate(EV, tmp_path / "emb", tmp_path / "agg")
    assert aggregate(EV, tmp_path / "emb", tmp_path / "agg", last_year=2020)["years"] == {2020: 2}


def test_duplicate_documents_are_refused(tmp_path):
    shard(tmp_path / "part-00000.parquet", ["d1"], [1]); shard(tmp_path / "delta-x-part-00000.parquet", ["d1"], [9])
    with pytest.raises(ValueError, match="more than one shard"):
        load_embeddings(tmp_path, {"d1"})


def test_pca_is_fitted_on_2015_to_2018_only(tmp_path):
    rng = np.random.default_rng(0)
    B = rng.standard_normal((5, 40))
    def fill(root, shift):
        for y in range(2015, 2022):
            r = np.random.default_rng(y)
            X = r.standard_normal((30, 5)) @ B + 3 + (shift if y > 2018 else 0)
            write_year(root / "m" / "head" / f"year={y}.parquet", pl.DataFrame({"datetime": [D(y, 3, 2)] * 30, "instrument": [f"T{i}" for i in range(30)], "doc_id": [f"{y}-{i}" for i in range(30)]}), X.astype(np.float16))
        return export(root, root / "pca", "m", "head", k=8)
    a, b = fill(tmp_path / "a", 0), fill(tmp_path / "b", 50)
    assert a["n_fit"] == 120 and a["variance_explained"] == b["variance_explained"] > 0.99                                  # 2019 年起的数据怎么变，主成分都不变
    za, zb = (np.load(tmp_path / x / "pca" / "m" / "head" / "pca_model.npz")["components"] for x in "ab")
    assert np.array_equal(za, zb)
    k, z = read_year(tmp_path / "a" / "m-pca8" / "head" / "year=2021.parquet")
    assert z.shape == (30, 8) and z.dtype == np.float32 and k["doc_id"][0] == "2021-0"
    with pytest.raises(SystemExit, match="already exists"):
        export(tmp_path / "a", tmp_path / "a" / "pca", "m", "head", k=8)


def test_pca_transform_uses_the_stored_mean():
    X = (np.random.default_rng(0).standard_normal((300, 20)) + 3).astype(np.float32)
    p = fit_pca(X, 4)
    assert np.allclose(transform(X[:10], p), transform(X, p)[:10], atol=1e-4) and abs(transform(X, p).mean()) < 1e-3
    with pytest.raises(ValueError, match="more than 400"):
        fit_pca(X, 400)
