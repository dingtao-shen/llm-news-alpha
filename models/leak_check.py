"""泄漏检查：把"特征只来自事件日 16:00 之前受理的文档"做成断言，对卷上的实际产物逐项核对，任何一项不满足就报错（docs/plan.md C7 第 4 步）。

1. 事件：文档受理于 day0 当天 16:00（美东）之前，不早于上一交易日 16:00；主样本不含修订稿（filings/events.py 的 check_point_in_time，写事件表时也会跑）。
2. 事件嵌入：每一行的 doc_id 就是该事件的主文档，向量与嵌入分片里这份文档的向量逐位相同；PCA、TF-IDF 只核对 doc_id 和拟合年份。
3. PCA 与 TF-IDF 的拟合年份早于第一个验证年。
4. Ridge：训练年 < 验证年 < 测试年；ChronoBERT 版本的知识截止年早于测试年。
5. 预测：只给主样本事件打分，年份等于测试年；给断点用的分数只含上一年第四季度的事件。
数值 SUE 的 EPS 来自更晚的 10-Q，不在检查范围内：它只作对照，不进入信号。
运行：make leak-check（在 make ridge-all 之后、make selection 之前）。结果写 results/edgar/leak_check.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, load_paths
from common.periods import TEST_YEARS
from filings.align import load_calendar_from_prices
from filings.events import LeakError, check_point_in_time
from models.aggregate import event_keys, load_embeddings, read_year

KEY = ["datetime", "instrument"]


def need(ok: bool, message: str) -> None:
    if not ok:
        raise LeakError(message)


def check_aggregate(agg_dir: Path, keys: pl.DataFrame, emb_dir: Path | None = None) -> int:
    """agg_dir 下每个年份文件的行都要能在 keys（datetime、instrument、doc_id）里找到；给了 emb_dir 时逐位比较向量。返回行数。"""
    files, n, stored = sorted(agg_dir.glob("year=*.parquet")), 0, None
    need(bool(files), f"{agg_dir} has no year files")
    if emb_dir is not None:
        rows, E = load_embeddings(emb_dir, set(keys["doc_id"])); stored = dict(rows.iter_rows())
    for f in files:
        k, X = read_year(f)
        year = int(f.stem.split("=")[1])
        need(k.select(KEY).is_unique().all() and (k["datetime"].dt.year() == year).all(), f"{f}: duplicate events or events from another year")
        need(len(k.join(keys, on=[*KEY, "doc_id"], how="semi")) == len(k), f"{f}: some rows do not use their event's main document")
        if stored is not None:
            need(np.array_equal(X, E[[stored[d] for d in k["doc_id"]]], equal_nan=True), f"{f}: vectors differ from the embedding shards")
        n += len(k)
    return n


def check_fit_years(meta: dict, name: str) -> None:
    need(max(meta["fit_years"]) < min(TEST_YEARS) - 1, f"{name} was fitted on {meta['fit_years']}, which reaches the first validation year {min(TEST_YEARS) - 1}")


def check_windows(report: dict) -> int:
    """results/edgar/ridge/<key>.json 的滚动窗口。"""
    ws = [w for w in report["windows"] if "train_years" in w]                                   # 词典分数没有训练
    for w in ws:
        y, tag = w["test_year"], f"{report['model']} {w['test_year']}"
        need(w["train_years"][0] <= w["train_years"][1] < w["val_year"] < y, f"{tag}: training {w['train_years']}, validation {w['val_year']} and test years overlap")
        if w["embedding"].startswith("chronobert-"):
            need(int(w["embedding"].split("-")[1][:4]) < y, f"{tag}: {w['embedding']} knows the test year")
    return len(ws)


def check_predictions(pred: pl.DataFrame, lead: pl.DataFrame, keys: pl.DataFrame, name: str) -> int:
    for df, what, years in ((pred, "predictions", set(TEST_YEARS)), (lead, "breakpoint scores", {y - 1 for y in TEST_YEARS})):
        need(df.select(KEY).is_unique().all() and len(df.join(keys, on=KEY, how="semi")) == len(df), f"{name}: {what} for something that is not a main-sample event")
        need(set(df["datetime"].dt.year()) <= years, f"{name}: {what} outside {sorted(years)}")
    need((lead["datetime"].dt.quarter() == 4).all(), f"{name}: breakpoint scores outside the fourth quarter")
    return len(pred)


def run(paths: dict, root: Path = ROOT) -> dict:
    f = paths["filings"]
    events, docs = pl.read_parquet(f["events"]), pl.read_parquet(f["docs"], columns=["doc_id", "ts_utc", "form", "is_main"])
    out = {"events": check_point_in_time(events, docs, load_calendar_from_prices(Path(paths["raw"]["prices_csv"]) / "SPY.csv")), "aggregates": {}, "ridge_windows": {}, "predictions": {}}
    keys = event_keys(events)
    agg, emb, res = Path(paths["agg_dir"]), Path(paths["emb_dir"]), root / paths["results"] / "edgar" / "ridge"
    for d in sorted(p.parent for p in agg.glob("*/*/_meta.json")):
        name = str(d.relative_to(agg)); src = emb / name
        out["aggregates"][name] = check_aggregate(d, keys, src if src.is_dir() else None)
        meta = json.loads((d / "_meta.json").read_text())
        if "fit_years" in meta:
            check_fit_years(meta, name)
        else:
            need(src.is_dir(), f"{name}: no embedding shards to compare with")
    for p in sorted(Path(paths["pred_dir"]).glob("*.parquet")):
        if p.stem.endswith("__prev_q4"):
            continue
        out["ridge_windows"][p.stem] = check_windows(json.loads((res / f"{p.stem}.json").read_text()))
        out["predictions"][p.stem] = check_predictions(pl.read_parquet(p), pl.read_parquet(p.with_name(f"{p.stem}__prev_q4.parquet")), keys, p.stem)
    need(bool(out["aggregates"]) and bool(out["predictions"]), "nothing to check: run `make aggregate` and `make ridge-all` first")
    return out


def main() -> None:
    paths = load_paths()
    out = run(paths)
    res = ROOT / paths["results"] / "edgar"; res.mkdir(parents=True, exist_ok=True)
    (res / "leak_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"leak check passed: {out['events']:,} events, {len(out['aggregates'])} feature sets, {len(out['predictions'])} prediction files")


if __name__ == "__main__":
    main()
