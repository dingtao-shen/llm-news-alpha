"""第二轮的文本一侧：2,048 token 输入、编码器包装与下载核对、减历史与减同业、文本配置。"""
import datetime as dt
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import common.encoders as ce
from common.encoders import Encoder
from infra import run_manifest
from models import text_config as tc
from text import novelty as nv
from text.embed import CausalEncoder, TEXT_LEN, build_inputs, write_shard
from text.embed_r2 import JOBS_SP500, coverage, jobs, llama_jobs

GOOD = {"encoder": "pit4b_201312", "encoder_from_2020": "pit4b_201312", "text_type": "head2048", "history": True, "peers": False, "scales": True, "llama3_secondary": False}


# ---------------------------------------------------------------- 嵌入
def test_long_text_and_main_documents_only(tmp_path):
    docs = pl.DataFrame({"doc_id": ["a", "b"], "ts_utc": [dt.datetime(2020, 1, 1)] * 2, "title": ["T", "U"], "body": ["x" * 50_000] * 2, "is_main": [True, False]})
    docs.write_parquet(tmp_path / "docs.parquet")
    assert build_inputs(tmp_path / "docs.parquet", "head2048", tmp_path / "in.parquet", 4, main_only=True) == 1
    t = pl.read_parquet(tmp_path / "in.parquet")
    assert t["doc_id"].to_list() == ["a"] and len(t["text"][0]) == 32_002 and TEXT_LEN["head2048"] == 2048


def test_causal_encoder_returns_the_final_layer():
    asked = {}

    class Model:
        config = SimpleNamespace(n_embd=7)
        def __call__(self, **kw): asked.update(kw); return SimpleNamespace(hidden_states=("first", "last"))
    e = CausalEncoder(Model())
    assert e.config.hidden_size == 7 and e(input_ids=1, attention_mask=2).last_hidden_state == "last"
    assert asked == {"input_ids": 1, "attention_mask": 2, "use_cache": False, "output_hidden_states": True, "logits_to_keep": 1}


def test_embedding_jobs_and_coverage(tmp_path):
    assert jobs("edgar8k", None) == JOBS_SP500 and jobs("edgar8k_smid", GOOD) == [("pit4b_201312", "head2048")]
    assert jobs("edgar8k_smid", GOOD | {"encoder_from_2020": "pit4b_201912"}) == [("pit4b_201312", "head2048"), ("pit4b_201912", "head2048")]
    with pytest.raises(SystemExit, match="text_r2.yaml"):
        jobs("edgar8k_smid", None)
    assert llama_jobs("edgar8k_smid_full", GOOD | {"llama3_secondary": True}) == [("llama3_base", "head2048")]
    for ds, c in (("edgar8k_smid_full", GOOD), ("edgar8k_smid", GOOD | {"llama3_secondary": True})):
        with pytest.raises(SystemExit, match="only when R1 registered"):
            llama_jobs(ds, c)
    d = tmp_path / "pit4b_201312/head2048"; d.mkdir(parents=True)
    write_shard(d / "part-00000.parquet", ["a", "x"], np.zeros((2, 4), dtype=np.float16)); (d / "_meta.json").write_text(json.dumps({"model_commit": "c", "tokens_per_sec_overall": 9}))
    assert coverage(tmp_path, {"a", "b"}, [("pit4b_201312", "head2048")]) == [{"model": "pit4b_201312", "text_type": "head2048", "documents": 2, "embedded": 1, "missing": 1, "revision": "c", "tokens_per_sec": 9}]


def test_models_are_fetched_at_the_pinned_revision_and_checked(tmp_path, monkeypatch):
    code = b"x = 1"
    reg = {"pit": Encoder("pit", "a/pit", "f" * 40, dt.date(2013, 12, 31), "main", 2048, (("modeling.py", hashlib.sha256(code).hexdigest()),)), "llama": Encoder("llama", "a/llama", "e" * 40, dt.date(2023, 3, 31), "control", 2048, ())}
    monkeypatch.setattr(run_manifest, "encoders", lambda: reg)
    asked = []

    def download(i, revision, allow_patterns, body=code):
        asked.append((i, revision, [p for p in allow_patterns if p.endswith(".py")]))
        d = tmp_path / f"models--{i.replace('/', '--')}/snapshots/{revision}"; d.mkdir(parents=True); (d / "model.safetensors").write_bytes(b"0" * 10)
        if i == "a/pit":
            (d / "modeling.py").write_bytes(body)
    run_manifest.fetch_round2(tmp_path, download)
    assert asked == [("a/pit", "f" * 40, ["modeling.py"]), ("a/llama", "e" * 40, [])]
    run_manifest.fetch_round2(tmp_path, download)
    assert len(asked) == 2 and run_manifest.describe(reg["pit"], tmp_path)["cutoff"] == "2013-12-31"                          # 已有的不重下
    (ce.snapshot_dir(reg["pit"], tmp_path) / "modeling.py").write_bytes(b"x = 2")
    for f in (lambda: run_manifest.fetch_round2(tmp_path, download), lambda: run_manifest.describe(reg["pit"], tmp_path)):
        with pytest.raises(SystemExit, match="differs"):
            f()


# ---------------------------------------------------------------- 减历史
def times(*days):
    return np.array([np.datetime64("2015-01-01T09:00", "us") + np.timedelta64(d, "D") for d in days])


def test_history_is_a_normalised_ewma_that_shrinks_to_the_mean():
    x = np.array([[1.0], [2.0], [4.0], [8.0], [16.0], [32.0], [5.0]]); firm = np.array([1, 1, 1, 1, 1, 1, 2]); mu = np.array([10.0])
    d = nv.subtract_history(x, firm, times(0, 90, 180, 270, 360, 450, 100), mu)[:, 0]
    w = lambda n: np.array([0.1 * 0.9 ** k for k in range(n)])[::-1]
    base = lambda n: (lambda m, s: s * m + (1 - s) * 10)(float(w(n) @ x[:n, 0] / w(n).sum()), min(n, 4) / 4) if n else 10.0
    assert np.allclose(d[:6], [x[n, 0] - base(n) for n in range(6)]) and d[6] == -5                                          # 第一次出现的公司只减均值
    long = np.zeros((200, 1)); long[-2] = 1.0
    assert nv.subtract_history(long, np.ones(200), times(*range(200)), np.zeros(1))[-1, 0] == pytest.approx(-0.1, abs=1e-6)   # 历史很长时，最近一期权重 0.1


def test_only_earlier_text_is_used():
    rng = np.random.default_rng(0); n = 120
    x, firm, ts, ind = rng.normal(size=(n, 3)), rng.integers(0, 12, n), times(*rng.integers(0, 200, n)), np.array(["a", "b"])[rng.integers(0, 2, n)]
    mu = np.zeros(3); h = nv.subtract_history(x, firm, ts, mu); p, used = nv.subtract_peers(h, firm, ind, ts)
    assert (used >= nv.MIN_PEERS).any()
    for i in rng.choice(n, 25, replace=False):
        y = x.copy(); y[(ts >= ts[i]) & (np.arange(n) != i)] = 1e6                       # 改掉同时或更晚受理的全部文本
        h2 = nv.subtract_history(y, firm, ts, mu); p2, _ = nv.subtract_peers(h2, firm, ind, ts)
        assert np.allclose(h2[i], h[i], atol=1e-5) and np.allclose(p2[i], p[i], atol=1e-4)
    o = rng.permutation(n)                                                                # 与输入顺序无关
    assert np.allclose(nv.subtract_peers(nv.subtract_history(x[o], firm[o], ts[o], mu), firm[o], ind[o], ts[o])[0], p[o], atol=1e-5)


def test_peers_need_five_other_firms_in_the_window():
    firm = np.array([1, 2, 3, 4, 5, 9, 9, 8]); d = np.arange(8.0)[:, None]; ind = np.array(["a"] * 7 + ["b"]); ts = times(0, 10, 20, 30, 40, 41, 45, 45)
    out, used = nv.subtract_peers(d, firm, ind, ts)
    assert used.tolist() == [0, 0, 0, 0, 0, 5, 5, 0] and out[5, 0] == 5 - 2 and out[6, 0] == 6 - 2 and out[7, 0] == 7        # 自己更早的那份不算同业
    assert nv.subtract_peers(d, firm, ind, times(0, 10, 20, 30, 40, 41, 46, 45))[1][6] == 0                                 # 第一家在 46 天前，超出窗口


def test_reference_mean_comes_from_the_first_training_year():
    x = np.array([[1.0], [3.0], [100.0]]); assert nv.reference_mean(x, np.array([2015, 2015, 2016])).tolist() == [2.0]
    with pytest.raises(ValueError, match="2015"):
        nv.reference_mean(x, np.array([2016] * 3))
    with pytest.raises(ValueError, match="lengths"):
        nv.subtract_history(x, np.array([1]), times(0), np.zeros(1))


# ---------------------------------------------------------------- 文本配置
def test_text_config_is_written_once_and_only_accepts_point_in_time_encoders(tmp_path):
    f = tmp_path / "text_r2.yaml"
    with pytest.raises(SystemExit, match="is missing"):
        tc.load_text_config(f)
    tc.save_text_config(GOOD, f)
    assert tc.load_text_config(f) == GOOD
    with pytest.raises(SystemExit, match="already exists"):
        tc.save_text_config(GOOD, f)
    for bad in ({"encoder": "llama3_base"}, {"encoder_from_2020": "llama3_base"}, {"encoder": "pit4b_201912"}, {"text_type": "full"}, {"history": 1}):
        with pytest.raises(ValueError):
            tc.check(GOOD | bad)


def test_encoder_blocks_switch_in_2020():
    assert tc.encoder_blocks(GOOD, range(2017, 2024)) == [("pit4b_201312", tuple(range(2017, 2024)))]
    late = GOOD | {"encoder_from_2020": "pit4b_201912"}
    assert tc.encoder_blocks(late, range(2017, 2024)) == [("pit4b_201312", (2017, 2018, 2019)), ("pit4b_201912", (2020, 2021, 2022, 2023))]
    assert tc.encoder_blocks(late, (2021,)) == [("pit4b_201912", (2021,))]
