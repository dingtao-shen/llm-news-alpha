"""v2 不碰 v1 的目录（docs/plan.md 5.6 节）：配置、脚本和代码里都不出现 v1 路径，也不能用 DATASET 指回去。"""
import re

import pytest

import common
from common import ROOT, load_paths

V1 = re.compile(r"/workspace/(?:data/(?:fnspid|news|prices|labels|market_cap|dev_sample|raw/(?:fnspid|sec|universe|lm))|qlib_data/us_sp500(?:_news_\w+)?)(?!\w)")
# 重写之前直接退出的脚本，里面还留着旧路径；重写后从这里删掉
DISABLED = {"infra/make_dev_sample.py": "C3", "infra/backup.sh": "C7"}
SCAN = ["Makefile", "paths.yaml", "configs", "infra", "common", "data", "filings", "text", "models", "analysis", "qlib_ext"]


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif x is not None:
        yield str(x)


@pytest.fixture(autouse=True)
def fresh_cache():
    load_paths.cache_clear()
    yield
    load_paths.cache_clear()


def test_pattern_separates_v1_from_v2():
    for p in ("/workspace/data/fnspid/emb", "/workspace/data/prices", "/workspace/data/dev_sample.tgz", "/workspace/data/raw/lm/LM.csv", "/workspace/data/labels/x.parquet",
              "/workspace/qlib_data/us_sp500", "/workspace/qlib_data/us_sp500_news_fnspid", "/workspace/data/news/fnspid_parquet"):
        assert V1.search(p), p
    for p in ("/workspace/data/edgar8k/docs.parquet", "/workspace/data/prices_v2", "/workspace/data/dev_sample_edgar", "/workspace/data/raw/lm_v2/LM.csv",
              "/workspace/data/labels_v2/x.parquet", "/workspace/qlib_data/us_sp500_v2", "/workspace/qlib_data/us_sp500_v2_edgar8k", "/workspace/data/raw/price_archive"):
        assert not V1.search(p), p


@pytest.mark.parametrize("dataset", [None, "edgar8k_e2e"])
def test_resolved_paths_have_no_v1_directory(monkeypatch, dataset):
    monkeypatch.delenv("DATASET", raising=False)
    if dataset:
        monkeypatch.setenv("DATASET", dataset)
    paths = load_paths()
    assert paths["dataset"] == (dataset or "edgar8k")
    assert not [p for p in leaves(paths) if V1.search(p)]


def test_dataset_env_cannot_point_back_to_v1(monkeypatch):
    monkeypatch.setenv("DATASET", "fnspid")
    with pytest.raises(ValueError):
        load_paths()


def test_no_v1_path_in_code_or_scripts():
    files = [f for s in SCAN for f in ([ROOT / s] if (ROOT / s).is_file() else sorted((ROOT / s).rglob("*")))
             if f.is_file() and f.suffix in {"", ".py", ".sh", ".yaml", ".md"}]
    assert len(files) > 30
    bad = {}
    for f in files:
        rel = str(f.relative_to(common.ROOT))
        hits = [m.group(0) for m in V1.finditer(f.read_text(encoding="utf-8"))]
        if hits and rel not in DISABLED:
            bad[rel] = hits
    assert not bad


def test_scripts_with_old_paths_are_disabled():
    for rel, step in DISABLED.items():
        assert f"disabled until it is rewritten in {step}" in (ROOT / rel).read_text(encoding="utf-8")
