"""实验开始前的运行清单（docs/plan.md E0）：代码提交、时间、依赖版本、各模型权重的版本号，写 results/edgar/run_manifest.json。

代码没提交时拒绝；清单已存在时拒绝（它记录的是这一轮实验的起点）。缺权重只列出来，不算失败：make fetch-models 会补。
运行：make run-manifest；补权重：make fetch-models
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.prereg import clean_code_commit  # noqa: E402
from common import guard, load_paths  # noqa: E402
from text.embed_all import JOBS, job_dir  # noqa: E402

PACKAGES = ("numpy", "pandas", "polars", "pyarrow", "duckdb", "scikit-learn", "statsmodels", "torch", "transformers", "pyqlib", "lightgbm", "yfinance", "lxml", "matplotlib")


def model_ids(models: dict) -> dict[str, str]:
    """嵌入目录名 → Hugging Face 模型名。"""
    return {job_dir(m, v): models["chronobert_prefix"] + v if v else models[m] for m, v in JOBS}


def cached(model_id: str, hub: Path) -> dict | None:
    """本地缓存的提交号与权重大小；没有权重文件时为 None。"""
    root = hub / f"models--{model_id.replace('/', '--')}"
    ref = root / "refs" / "main"
    if not ref.exists():
        return None
    commit = ref.read_text().strip()
    weights = [p for p in (root / "snapshots" / commit).rglob("*") if p.suffix in (".safetensors", ".bin") and p.exists()]
    return {"commit": commit, "weights_gb": round(sum(p.stat().st_size for p in weights) / 1e9, 2)} if weights else None


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="只下载缺的模型权重，不写清单")
    args = ap.parse_args()
    paths = load_paths()
    hub = Path(os.environ.get("HF_HOME", f"{paths['workspace']}/hf_cache")) / "hub"
    ids = model_ids(paths["models"])
    if args.fetch:
        from huggingface_hub import snapshot_download
        for name, i in ids.items():
            if cached(i, hub) is None:
                print(f"downloading {i}", flush=True)
                snapshot_download(i, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "pytorch_model*.bin"])
        left = [i for i in ids.values() if cached(i, hub) is None]
        raise SystemExit(f"still missing: {left}" if left else 0)
    out = ROOT / paths["results"] / "edgar" / "run_manifest.json"
    guard(out)
    models = {name: {"id": i, **(cached(i, hub) or {"commit": None})} for name, i in ids.items()}
    lock = ROOT / "requirements-main.lock"
    m = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_commit": clean_code_commit(), "dataset": paths["dataset"], "python": platform.python_version(),
         "packages": {p: installed(p) for p in PACKAGES}, "requirements_main_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None, "models": models}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps(m, indent=1))
    missing = [v["id"] for v in models.values() if v["commit"] is None]
    if missing:
        print(f"missing weights (make fetch-models): {', '.join(missing)}")


if __name__ == "__main__":
    main()
