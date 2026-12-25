"""LLaMA3 事件嵌入的 PCA-256：只在 2015–2018 年的事件上拟合一次，早于所有验证年（2019 起）和测试年，对每个滚动窗口都没有泄漏。

输出与事件嵌入同一格式：agg_dir/<model>-pca<k>/<text_type>/year=YYYY.parquet，Ridge 把它当成另一个模型读；主成分存 pca_dir/<model>/<text_type>/pca_model.npz。
768 维以内的模型直接用全维，不做 PCA。运行：make aggregate（末尾自动做），或 python -m models.pca_export --model llama3_base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import guard, load_paths
from common.periods import FIT_YEARS
from models.aggregate import read_year, write_year

K_MAX = 256


def fit_pca(X: np.ndarray, k: int = K_MAX, seed: int = 0) -> dict:
    """中心化后做截断 SVD（随机化），返回 mean、components(k×P)、explained_variance_ratio。"""
    from sklearn.utils.extmath import randomized_svd
    if len(X) <= k:
        raise ValueError(f"PCA-{k} needs more than {k} events, got {len(X)}")
    mu = X.mean(0)
    Xc = (X - mu).astype(np.float64)
    _, S, Vt = randomized_svd(Xc, n_components=k, n_iter=5, random_state=seed)
    evr = S ** 2 / (Xc ** 2).sum()
    return {"mean": mu.astype(np.float32), "components": Vt.astype(np.float32), "explained_variance_ratio": evr.astype(np.float32),
            "n_fit": len(X), "fit_years": list(FIT_YEARS), "seed": seed}


def transform(X: np.ndarray, pca: dict) -> np.ndarray:
    return (X - pca["mean"]) @ pca["components"].T


def export(agg_root: Path, pca_root: Path, model: str, text_type: str, k: int = K_MAX, overwrite: bool = False) -> dict:
    src, out, store = agg_root / model / text_type, agg_root / f"{model}-pca{k}" / text_type, pca_root / model / text_type
    guard(out / "_meta.json", overwrite)
    years = sorted(int(p.stem.split("=")[1]) for p in src.glob("year=*.parquet"))
    fit = range(FIT_YEARS[0], FIT_YEARS[1] + 1)
    if not set(fit) <= set(years):
        raise FileNotFoundError(f"{src}: the fit years {FIT_YEARS} are not all there")
    X = np.concatenate([read_year(src / f"year={y}.parquet")[1] for y in fit]).astype(np.float32)
    pca = fit_pca(X, k)
    Z, evr = transform(X, pca), pca["explained_variance_ratio"]
    meta = {"model": model, "text_type": text_type, "k": k, "fit_years": list(FIT_YEARS), "n_fit": len(X), "variance_explained_64": float(evr[:64].sum()),
            "variance_explained": float(evr.sum()), "pc1_corr_norm": float(np.corrcoef(Z[:, 0], np.linalg.norm(X, axis=1))[0, 1]), "years": {}}
    for y in years:
        keys, E = read_year(src / f"year={y}.parquet")
        write_year(out / f"year={y}.parquet", keys, transform(E.astype(np.float32), pca).astype(np.float32))
        meta["years"][y] = len(keys)
    store.mkdir(parents=True, exist_ok=True)
    np.savez(store / "pca_model.npz", **{n: v for n, v in pca.items() if isinstance(v, np.ndarray)})
    (out / "_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="llama3_base"); ap.add_argument("--text-type", default="head"); ap.add_argument("--k", type=int, default=K_MAX)
    ap.add_argument("--overwrite", action="store_true", help="重算已有的产物（先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    print(json.dumps(export(Path(paths["agg_dir"]), Path(paths["pca_dir"]), args.model, args.text_type, args.k, args.overwrite), indent=1))


if __name__ == "__main__":
    main()
