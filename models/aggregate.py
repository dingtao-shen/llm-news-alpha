"""事件嵌入：每个主样本事件取其主文档的嵌入（接口文件 1 + 2），按事件日年份分片，供 Ridge 读取。

输出：agg_dir/<model>/<text_type>/year=YYYY.parquet：datetime（= day0）, instrument, doc_id, emb(fixed_size_list)。
ChronoBERT 每一版只覆盖到用它的最后一个测试年。应有嵌入的事件缺了任何一个都报错，不悄悄丢事件。
--all：全部模型，再加 LLaMA3 的 PCA-256（models/pca_export.py）。
运行：make aggregate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from common import guard, load_paths
from common.periods import chronobert_years
from filings.events import main_sample
from text.embed_all import JOBS, job_dir


def load_embeddings(emb_dir: Path, doc_ids: set[str]) -> tuple[pl.DataFrame, np.ndarray]:
    """只保留 doc_ids 里的行。返回 (doc_id, row) 与矩阵。"""
    ids, mats = [], []
    for f in sorted(emb_dir.glob("*part-*.parquet")):
        t = pq.read_table(f)
        keep = np.array([d in doc_ids for d in t["doc_id"].to_pylist()], dtype=bool)
        if keep.any():
            t = t.filter(pa.array(keep))
            ids += t["doc_id"].to_pylist(); mats.append(np.stack(t["emb"].to_numpy(zero_copy_only=False)))
    if not ids:
        raise FileNotFoundError(f"no embeddings for these events in {emb_dir}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{emb_dir}: the same doc_id appears in more than one shard")
    return pl.DataFrame({"doc_id": ids, "row": np.arange(len(ids))}), np.concatenate(mats)


def write_year(path: Path, keys: pl.DataFrame, emb: np.ndarray) -> None:
    """keys：datetime、instrument、doc_id，与 emb 同序。"""
    col = pa.FixedSizeListArray.from_arrays(pa.array(np.ascontiguousarray(emb).reshape(-1)), emb.shape[1])
    table = pa.table({"datetime": pa.array(keys["datetime"].to_list(), pa.date32()), "instrument": pa.array(keys["instrument"].to_list(), pa.string()),
                      "doc_id": pa.array(keys["doc_id"].to_list(), pa.string()), "emb": col})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp"); pq.write_table(table, tmp, compression="zstd"); tmp.replace(path)


def read_year(path: Path) -> tuple[pl.DataFrame, np.ndarray]:
    t = pq.read_table(path)
    return pl.from_arrow(t.select(["datetime", "instrument", "doc_id"])), np.stack(t["emb"].to_numpy(zero_copy_only=False))


def event_keys(events: pl.DataFrame) -> pl.DataFrame:
    return main_sample(events).select(pl.col("day0").alias("datetime"), pl.col("ticker").alias("instrument"), "doc_id").sort("datetime", "instrument")


def aggregate(events: pl.DataFrame, emb_dir: Path, out_dir: Path, last_year: int | None = None) -> dict:
    keys = event_keys(events).filter(pl.lit(True) if last_year is None else pl.col("datetime").dt.year() <= last_year)
    rows, emb = load_embeddings(emb_dir, set(keys["doc_id"]))
    j = keys.join(rows, on="doc_id", how="left", maintain_order="left")
    lost = j.filter(pl.col("row").is_null())
    if len(lost):
        raise ValueError(f"{emb_dir}: {len(lost)} of {len(j)} events have no embedding, e.g. {lost['doc_id'].head(3).to_list()}")
    years = {}
    for (y,), g in j.group_by(pl.col("datetime").dt.year(), maintain_order=True):
        write_year(out_dir / f"year={y}.parquet", g, emb[g["row"].to_numpy()])
        years[int(y)] = len(g)
    stats = {"events": len(j), "hidden": int(emb.shape[1]), "years": years}
    (out_dir / "_meta.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def main() -> None:
    from models.pca_export import K_MAX, export
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="嵌入目录名，如 finbert、chronobert-20191231"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--text-type", default="head"); ap.add_argument("--overwrite", action="store_true", help="重算已有的产物（先问用户）")
    ap.add_argument("--resume", action="store_true", help="跳过已完成的模型，用于中断后续跑；上游变了要重算时不能用")
    args = ap.parse_args()
    if bool(args.model) == args.all:
        ap.error("pass either --model or --all")
    paths = load_paths()
    emb_root, agg_root, events = Path(paths["emb_dir"]), Path(paths["agg_dir"]), pl.read_parquet(paths["filings"]["events"])
    for name in [job_dir(*j) for j in JOBS] if args.all else [args.model]:
        out = agg_root / name / args.text_type
        if args.resume and (out / "_meta.json").exists():                 # _meta.json 最后写，有它就是做完了
            print(f"{name}/{args.text_type}: already there, skipped", flush=True)
            continue
        guard(out / "_meta.json", args.overwrite)
        s = aggregate(events, emb_root / name / args.text_type, out, chronobert_years(name.split("-")[1])[1] if name.startswith("chronobert-") else None)
        print(f"{name}/{args.text_type}: {s['events']:,} events, {s['hidden']} dimensions, years {min(s['years'])}–{max(s['years'])}", flush=True)
    if args.all and not (args.resume and (agg_root / f"llama3_base-pca{K_MAX}" / args.text_type / "_meta.json").exists()):
        print(export(agg_root, Path(paths["pca_dir"]), "llama3_base", args.text_type, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
