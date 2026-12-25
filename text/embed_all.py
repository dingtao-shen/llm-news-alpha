"""依次跑完全部嵌入（由小到大），每个模型一个子进程，跑完释放显存。已有的分片跳过，所以中断后重跑即可续上。
最后核对每个模型的嵌入条数等于它应嵌入的文档数，写 results/edgar/embeddings.json。
运行：make embed-all（后台）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

from common import ROOT, load_paths
from common.periods import CHRONOBERT_VERSIONS, chronobert_years
from text.embed import existing_ids

JOBS = [("minilm", None), ("finbert", None), *(("chronobert", v) for v in CHRONOBERT_VERSIONS), ("llama3_base", None)]


def job_dir(model: str, version: str | None) -> str:
    return f"{model}-{version}" if version else model


def coverage(emb_root: Path, docs: pl.DataFrame, text_type: str, jobs: list[tuple[str, str | None]]) -> list[dict]:
    """docs：doc_id、ts_utc。每个模型：应嵌入数、已嵌入数、缺多少、多出多少。"""
    out = []
    for model, version in jobs:
        want = docs.filter(pl.col("ts_utc").dt.year().is_between(*chronobert_years(version))) if version else docs
        want, have = set(want["doc_id"]), existing_ids(emb_root / job_dir(model, version) / text_type)
        out.append({"model": job_dir(model, version), "documents": len(want), "embedded": len(have), "missing": len(want - have), "extra": len(have - want)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--text-type", default="head")
    args = ap.parse_args()
    paths = load_paths()
    for model, version in JOBS:
        print(f"== {job_dir(model, version)}", flush=True)
        subprocess.run([sys.executable, "-m", "text.embed", "--model", model, "--text-type", args.text_type, *(["--version", version] if version else [])], check=True)
    cov = coverage(Path(paths["emb_dir"]), pl.read_parquet(paths["filings"]["docs"], columns=["doc_id", "ts_utc"]), args.text_type, JOBS)
    res = ROOT / paths["results"] / "edgar"; res.mkdir(parents=True, exist_ok=True)
    (res / "embeddings.json").write_text(json.dumps(cov, indent=1) + "\n")
    for c in cov:
        print(c)
    if any(c["missing"] or c["extra"] for c in cov):
        raise SystemExit("embedding counts do not match the documents")


if __name__ == "__main__":
    main()
