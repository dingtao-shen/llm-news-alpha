"""词袋基线：LM 词典情绪分（不训练）与 TF-IDF（5,000 维）+ 同一套滚动 Ridge。

- 样本：主样本事件的主文档。文本与嵌入的 head 同源（标题 + 正文前 8,000 字符），但不再截到 512 token，所以词袋看到的内容更多。
- LM：Loughran-McDonald 主词典的正负词表。score = (正词数 − 负词数) ÷ 词数，写 pred_dir/lm_dict__head.parquet，只写测试年。
- TF-IDF：词表与 idf 只在 2015–2018 年事件的文本上拟合，早于所有验证年和测试年；向量写成事件嵌入的格式 agg_dir/tfidf/head/，由 make ridge-all 训练。
运行：make bow
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, guard, load_paths
from common.periods import TEST_YEARS, in_confirmation
from models.aggregate import event_keys, write_year
from models.labels import MAIN_LABEL
from models.pca_export import FIT_YEARS
from models.ridge_suffstats import link_check, save
from text.embed import doc_text

TOKEN = re.compile(r"[A-Za-z]+")
MAX_FEATURES, MIN_DF, MAX_DF = 5000, 20, 0.5


def load_lm(path: Path) -> tuple[set[str], set[str]]:
    lm = pl.read_csv(path, columns=["Word", "Negative", "Positive"], infer_schema_length=0)
    return tuple(set(lm.filter(pl.col(c) != "0")["Word"].to_list()) for c in ("Positive", "Negative"))


def lm_polarity(text: str, pos: set[str], neg: set[str]) -> tuple[int, int, int]:
    toks = [t.upper() for t in TOKEN.findall(text)]
    return sum(t in pos for t in toks), sum(t in neg for t in toks), len(toks)


def event_texts(events: pl.DataFrame, docs: pl.DataFrame, text_type: str = "head") -> pl.DataFrame:
    """datetime、instrument、doc_id、text，按 (datetime, instrument) 排序。"""
    df = event_keys(events).join(docs.select("doc_id", doc_text(text_type)), on="doc_id", how="left", maintain_order="left")
    if df["text"].null_count():
        raise ValueError(f"{df['text'].null_count()} events have no document")
    return df


def lm_scores(df: pl.DataFrame, pos: set[str], neg: set[str]) -> pl.DataFrame:
    n = np.array([lm_polarity(t, pos, neg) for t in df["text"]], dtype=np.float64).reshape(-1, 3)
    return df.select("datetime", "instrument", pl.Series("score", (n[:, 0] - n[:, 1]) / np.maximum(n[:, 2], 1)))


def lm_report(pred: pl.DataFrame, labels: pl.DataFrame) -> dict:
    """与 Ridge 报告同一结构；确认期的年份不评价。"""
    j = pred.join(labels.select("datetime", "instrument", MAIN_LABEL), on=["datetime", "instrument"], how="left", maintain_order="left")
    out = []
    for y in TEST_YEARS:
        g = j.filter(pl.col("datetime").dt.year() == y)
        rec = {} if in_confirmation(y) or g.is_empty() else {"test": link_check(g.select("datetime", "instrument"), g["score"].to_numpy(), g[MAIN_LABEL].fill_null(np.nan).to_numpy())}
        out.append({"test_year": y, "n_test": len(g), "targets": {MAIN_LABEL: rec}})
    return {"model": "lm_dict", "text_type": "head", "windows": out}


def tfidf(df: pl.DataFrame, out_dir: Path, min_df: int = MIN_DF, max_features: int = MAX_FEATURES) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    year = pl.col("datetime").dt.year()
    fit = df.filter(year.is_between(*FIT_YEARS))
    vec = TfidfVectorizer(max_features=max_features, min_df=min_df, max_df=MAX_DF, sublinear_tf=True, stop_words="english", dtype=np.float32).fit(fit["text"].to_list())
    meta = {"model": "tfidf", "vocabulary": len(vec.vocabulary_), "fit_years": list(FIT_YEARS), "n_fit": len(fit), "min_df": min_df, "max_df": MAX_DF, "years": {}}
    for (y,), g in df.group_by(year, maintain_order=True):
        write_year(out_dir / f"year={y}.parquet", g, vec.transform(g["text"].to_list()).toarray().astype(np.float16))
        meta["years"][int(y)] = len(g)
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true", help="重算已有的产物（先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    pred_dir, out = Path(paths["pred_dir"]), Path(paths["agg_dir"]) / "tfidf" / "head"
    guard(pred_dir / "lm_dict__head.parquet", args.overwrite); guard(out / "_meta.json", args.overwrite)
    df = event_texts(pl.read_parquet(paths["filings"]["events"]), pl.read_parquet(paths["filings"]["docs"], columns=["doc_id", "title", "body"]))
    scored = lm_scores(df, *load_lm(Path(paths["raw"]["lm_dictionary"])))
    pred = scored.filter(pl.col("datetime").dt.year().is_in(TEST_YEARS))
    lead = scored.filter((pl.col("datetime").dt.year() + 1).is_in(TEST_YEARS) & (pl.col("datetime").dt.quarter() == 4))       # 词典不变，分数就是它自己
    report = lm_report(pred, pl.read_parquet(paths["labels"], columns=["datetime", "instrument", MAIN_LABEL]))
    save(pred, lead, report, "lm_dict__head", pred_dir, ROOT / paths["results"] / "edgar" / "ridge")
    m = tfidf(df, out)
    print(f"lm_dict: {len(pred):,} events scored; tfidf: vocabulary {m['vocabulary']:,} fitted on {m['n_fit']:,} events from {FIT_YEARS[0]}–{FIT_YEARS[1]}")


if __name__ == "__main__":
    main()
