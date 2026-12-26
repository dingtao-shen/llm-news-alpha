"""新闻稿嵌入：HF 模型最后一层隐状态的掩码均值，按 doc_id 分片写出，支持断点续跑（接口文件 2）。

输入：docs.parquet（按 doc_id 排序）的全部附件。第一次运行时生成输入表 <emb_dir>/_inputs/<text_type><年份后缀>.parquet（doc_id, text），
  行组 = shard_size，第 i 片 = 第 i 个行组。旁边的 .json 记下 docs.parquet 的大小与修改时间；docs 重建过就拒绝沿用旧输入表。
文本类型：
  head  标题 + 换行 + 叙述正文，由分词器截到 512 token（MiniLM 256，它的训练长度）；没有标题时只有正文。
  full  标题 + 完整正文，切成同样长度的块，各块按 token 数加权平均。本轮只实现，不运行。
  head2048  同 head，截到 2,048 token（第二轮）。
输出：<emb_dir>/<model>/<text_type>/part-NNNNN.parquet：doc_id string, emb fixed_size_list<float16, H>；_meta.json 记录模型 commit 与设置。
  已存在的分片跳过；先写 .tmp 再 os.replace，不会留下半截分片。
分批：按 token 长度降序，len(batch) * max_len <= batch_tokens。bf16 推理，float16 落盘；含特殊 token 一起做均值池化。

模型：--model 取 paths.yaml models 里的键；ChronoBERT 用 --model chronobert --version YYYYMMDD，输出目录 chronobert-YYYYMMDD，
  只嵌入 2015 年到用这一版的最后一个测试年的文档（common/periods.py）。--years 可以另外指定受理年份（UTC）范围。
增量：--delta <tag> 只嵌入该目录还没有的 doc_id，分片名 delta-<tag>-part-NNNNN.parquet，与原分片并存。
试跑：python -m text.embed --model minilm --text-type head --limit 200 --out <dir> --verify-readback
放量：make embed-all（text/embed_all.py）
第二轮：--round2。--model 取 configs/encoders.yaml 的键，只嵌入主文档，写 paths.round2.emb_dir；权重和模型自带代码都从核对过版本号与哈希的
  本地快照加载，核对不过就拒绝（common/encoders.py）。放量用 text/embed_r2.py。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # 权重加载进度条不要刷日志
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from common import ROOT, load_paths, ncpu
from common.periods import chronobert_years
from filings.sources.edgar8k import DOCS_ROW_GROUP
from text.batching import make_batches, padded_tokens, shard_name

TEXT_TYPES = ("head", "full", "head2048")
HEAD_CHARS = 8000          # 512 token 约 2,000–2,500 字符；多留余量后再交给分词器截断
TEXT_CHARS = {"head": HEAD_CHARS, "head2048": 4 * HEAD_CHARS}
MAX_LEN, MAX_LEN_DEFAULT, TEXT_LEN = {"minilm": 256}, 512, {"head2048": 2048}
SEED = 0


# ------------------------------------------------------------------ 输入表
def existing_ids(out_dir: Path) -> set[str]:
    """该模型/文本目录下所有分片（含 delta）已有的 doc_id。"""
    ids: set[str] = set()
    for f in out_dir.glob("*part-*.parquet"):
        ids.update(pq.read_table(f, columns=["doc_id"])["doc_id"].to_pylist())
    return ids


def doc_text(text_type: str) -> pl.Expr:
    """模型看到的文本：标题 + 换行 + 正文；没有标题时只有正文。除 full 外，正文先粗截到 TEXT_CHARS 字符。"""
    if text_type not in TEXT_TYPES:
        raise ValueError(text_type)
    title, body = pl.col("title").fill_null(""), pl.col("body").fill_null("")
    body = body.str.slice(0, TEXT_CHARS[text_type]) if text_type in TEXT_CHARS else body
    return pl.when(title == "").then(body).otherwise(pl.concat_str([title, pl.lit("\n"), body])).alias("text")


def source_stamp(docs: Path) -> dict:
    s = docs.stat()
    return {"docs": str(docs), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def build_inputs(docs: Path, text_type: str, out: Path, shard_size: int, limit: int | None = None,
                 years: tuple[int, int] | None = None, exclude_ids: set[str] | None = None, main_only: bool = False) -> int:
    """docs.parquet → (doc_id, text) 输入表，按 doc_id 排序、行组 = shard_size。返回行数；0 行时不写文件。
    years 按受理年份（UTC）取；事件日不早于受理日，所以事件日在 Y 年之内的文档都在 [.., Y] 里。"""
    lf = pl.scan_parquet(str(docs))
    if main_only:
        lf = lf.filter(pl.col("is_main"))
    if years:
        lf = lf.filter(pl.col("ts_utc").dt.year().is_between(*years))
    if exclude_ids is not None:
        lf = lf.filter(~pl.col("doc_id").is_in(list(exclude_ids)))
    lf = lf.select("doc_id", doc_text(text_type))
    df = (lf.head(limit) if limit else lf).collect()
    ids = df["doc_id"]
    if not (ids.is_sorted() and ids.is_unique().all()):
        raise ValueError(f"{docs}: doc_id must be sorted and unique")
    if df.is_empty():
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.parquet")
    df.write_parquet(tmp, row_group_size=shard_size)
    os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps(source_stamp(docs)))
    return len(df)


def check_inputs(inputs: Path, docs: Path) -> None:
    """输入表必须来自现在这份 docs.parquet，否则新旧文本会混在同一个嵌入目录里。"""
    if json.loads(inputs.with_suffix(".json").read_text()) != source_stamp(docs):
        raise SystemExit(f"{inputs} was built from an older docs.parquet; embed new documents with --delta, or rebuild {inputs.parent.parent} (ask the user first)")


# ------------------------------------------------------------------ 模型
def local_commit(model_id: str) -> str | None:
    """HF 缓存里该模型 refs/main 指向的 commit（权重来自卷上的缓存，不联网）。"""
    from huggingface_hub.constants import HF_HUB_CACHE
    ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


class CausalEncoder:
    """把只有 CausalLM 接口的模型（PIT-4B）包成 embed_shard 要的样子：取最终归一化之后的末层向量，不算整段的词表输出。"""

    def __init__(self, model):
        from types import SimpleNamespace
        self.model, self.config = model, SimpleNamespace(hidden_size=model.config.n_embd)

    def __call__(self, input_ids, attention_mask):
        from types import SimpleNamespace
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        return SimpleNamespace(last_hidden_state=out.hidden_states[-1])


def load_encoder(e, dtype: str = "bf16"):
    """第二轮：从核对过的本地快照加载。只有登记了代码哈希的模型才允许运行它自带的代码。"""
    from huggingface_hub.constants import HF_HUB_CACHE
    from common.encoders import check_snapshot
    folder = str(check_snapshot(e, Path(HF_HUB_CACHE)))
    if not e.code:
        return load_model(folder, dtype)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert torch.cuda.is_available(), "CUDA not available"
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(folder); tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]).to("cuda").eval()
    print(f"model {e.id}@{e.revision[:7]} ({type(model).__name__}, {dtype}), gpu mem {torch.cuda.memory_allocated() / 1e9:.2f} GB, hidden {model.config.n_embd}", flush=True)
    return tok, CausalEncoder(model)


def load_model(model_id: str, dtype: str = "bf16"):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    assert torch.cuda.is_available(), "CUDA not available"
    torch.manual_seed(SEED)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except (ValueError, KeyError, OSError):
        # yiyanghkust/finbert-pretrain 只有 vocab.txt，config 没有 model_type / tokenizer_class；它就是 BERT 的 WordPiece 词表
        from transformers import BertTokenizerFast
        tok = BertTokenizerFast.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token          # LLaMA 3 没有 pad token（与 smoke 一致）
    tok.padding_side = "right"
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    try:
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype)
    except (ValueError, KeyError, OSError):
        # yiyanghkust/finbert-pretrain 的 config 没有 model_type，Auto 类推断不出架构；它就是 BERT
        from transformers import BertModel
        model = BertModel.from_pretrained(model_id, dtype=torch_dtype)
    model = model.to("cuda").eval()
    print(f"model {model_id} ({type(model).__name__}, {dtype}) loaded in {time.time() - t0:.1f}s, "
          f"gpu mem {torch.cuda.memory_allocated() / 1e9:.2f} GB, hidden {model.config.hidden_size}, commit {local_commit(model_id)}", flush=True)
    return tok, model


def tokenize(tok, texts: list[str], max_len: int, chunk: bool = False) -> tuple[list[list[int]], np.ndarray]:
    """返回 (token 序列, 每个序列属于第几篇)。chunk=False：每篇截到 max_len；chunk=True：每篇切成若干块，每块都带特殊 token。"""
    enc = tok(texts, add_special_tokens=True, truncation=True, max_length=max_len, padding=False, return_attention_mask=False, return_overflowing_tokens=chunk)
    owner = np.asarray(enc["overflow_to_sample_mapping"]) if chunk else np.arange(len(texts))
    return enc["input_ids"], owner


def pool_chunks(emb: np.ndarray, owner: np.ndarray, tokens: list[int], n: int) -> np.ndarray:
    """各块按 token 数加权平均成每篇一行（float16）。"""
    w = np.asarray(tokens, dtype=np.float64)
    total = np.bincount(owner, weights=w, minlength=n)
    out = np.zeros((n, emb.shape[1]))
    np.add.at(out, owner, emb.astype(np.float64) * w[:, None])
    return (out / total[:, None]).astype(np.float16)


def embed_shard(model, ids: list[list[int]], pad_id: int, batch_tokens: int, max_batch: int,
                max_pad_ratio: float = 1.25) -> tuple[np.ndarray, dict]:
    import torch
    from text.pooling import masked_mean
    H = model.config.hidden_size
    lengths = [len(x) for x in ids]
    batches = make_batches(lengths, batch_tokens, max_batch, max_pad_ratio)
    out = np.empty((len(ids), H), dtype=np.float16)
    for b in batches:
        L = max(lengths[i] for i in b)
        arr = np.full((len(b), L), pad_id, dtype=np.int64)
        mask = np.zeros((len(b), L), dtype=np.int64)
        for r, i in enumerate(b):
            arr[r, :lengths[i]] = ids[i]
            mask[r, :lengths[i]] = 1
        input_ids = torch.from_numpy(arr).pin_memory().to("cuda", non_blocking=True)
        attn = torch.from_numpy(mask).pin_memory().to("cuda", non_blocking=True)
        with torch.inference_mode():
            h = model(input_ids=input_ids, attention_mask=attn).last_hidden_state
            pooled = masked_mean(h, attn).to(torch.float16)
        out[b] = pooled.cpu().numpy()
    torch.cuda.synchronize()
    return out, {"tokens": int(sum(lengths)), "padded_tokens": padded_tokens(lengths, batches), "batches": len(batches)}


def write_shard(path: Path, doc_ids: list[str], emb: np.ndarray) -> None:
    flat = pa.array(emb.reshape(-1))                     # float16 -> halffloat
    col = pa.FixedSizeListArray.from_arrays(flat, emb.shape[1])
    table = pa.table({"doc_id": pa.array(doc_ids, pa.string()), "emb": col})
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def verify_readback(path: Path, doc_ids: list[str], emb: np.ndarray) -> dict:
    """用 pyarrow、polars、DuckDB 各读一遍，核对形状、dtype、数值。"""
    import duckdb
    res = {}
    t = pq.read_table(path)
    a = np.stack(t["emb"].to_numpy(zero_copy_only=False))
    res["pyarrow"] = {"dtype": str(a.dtype), "shape": list(a.shape), "ids_equal": t["doc_id"].to_pylist() == doc_ids,
                      "values_equal": bool(np.array_equal(a, emb))}
    d = pl.read_parquet(path)
    b = d["emb"].to_numpy()
    res["polars"] = {"dtype": str(d.schema["emb"]), "shape": list(b.shape), "ids_equal": d["doc_id"].to_list() == doc_ids,
                     "values_equal": bool(np.array_equal(b.astype(np.float16), emb))}
    rows = duckdb.connect().execute(f"SELECT doc_id, emb FROM read_parquet('{path}')").fetchall()
    c = np.array([r[1] for r in rows], dtype=np.float32)
    res["duckdb"] = {"dtype": "FLOAT[] (halffloat 无损上转)", "shape": list(c.shape), "ids_equal": [r[0] for r in rows] == doc_ids,
                     "values_equal": bool(np.array_equal(c, emb.astype(np.float32)))}
    res["all_ok"] = all(v["ids_equal"] and v["values_equal"] for v in res.values() if isinstance(v, dict))
    return res


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


# ------------------------------------------------------------------ 主流程
def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3_base", help="paths.yaml models 里的键，或 chronobert（配 --version）")
    ap.add_argument("--version", default=None, help="chronobert 的知识截止日 YYYYMMDD")
    ap.add_argument("--years", type=int, nargs=2, metavar=("Y0", "Y1"), default=None, help="只嵌入受理年份在 [Y0, Y1] 的文档；chronobert 默认按版本取")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--text-type", choices=TEXT_TYPES, required=True)
    ap.add_argument("--docs", default=None, help="试跑：另一份 docs.parquet")
    ap.add_argument("--limit", type=int, default=None, help="只取前 N 条（试跑）")
    ap.add_argument("--out", default=None, help="输出根目录（默认 paths.emb_dir）；试跑时指向临时目录")
    ap.add_argument("--shard-size", type=int, default=DOCS_ROW_GROUP)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--batch-tokens", type=int, default=32_768, help="批内 padded token 预算；试跑 16k–64k 吞吐相同（约 9.9k tok/s），96k 反而变慢，32k 峰值显存 23.5 GB")
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--max-pad-ratio", type=float, default=1.25, help="批内 padded/real token 上限")
    ap.add_argument("--verify-readback", action="store_true")
    ap.add_argument("--round2", action="store_true", help="第二轮的编码器与输出目录，只嵌入主文档")
    ap.add_argument("--delta", default=None, metavar="TAG", help="只嵌入该目录尚无嵌入的 doc_id，分片名 delta-<TAG>-part-NNNNN.parquet")
    args = ap.parse_args()

    if args.limit and not args.out:
        raise SystemExit("--limit 只用于试跑，必须同时指定 --out（否则会把截断的输入表写进正式 emb_dir）")
    paths = load_paths()
    enc = None
    if args.round2:
        from common.encoders import encoders
        enc = encoders()[args.model]
        model_id, model_key = enc.id, enc.key
    elif args.model == "chronobert":
        assert args.version and len(args.version) == 8, "chronobert 需要 --version YYYYMMDD"
        model_id, model_key = paths["models"]["chronobert_prefix"] + args.version, f"chronobert-{args.version}"
    else:
        model_id, model_key = paths["models"][args.model], args.model
    max_len = args.max_len or TEXT_LEN.get(args.text_type) or MAX_LEN.get(args.model, MAX_LEN_DEFAULT)
    if enc and max_len > enc.max_len:
        raise SystemExit(f"{enc.key} reads at most {enc.max_len} tokens")
    chunk = args.text_type == "full"
    years = tuple(args.years) if args.years else chronobert_years(args.version) if args.model == "chronobert" else None
    docs = Path(args.docs or paths["filings"]["docs"])
    emb_root = Path(args.out or (paths["round2"]["emb_dir"] if enc else paths["emb_dir"]))
    out_dir = emb_root / model_key / args.text_type
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(ncpu())

    suffix = f"_{years[0]}-{years[1]}" if years else ""
    prefix = f"delta-{args.delta}-" if args.delta else ""
    inputs = emb_root / "_inputs" / f"{args.text_type}{suffix}{'_delta-' + args.delta if args.delta else ''}.parquet"
    if not inputs.exists():
        t0 = time.time()
        exclude = existing_ids(out_dir) if args.delta else None
        n = build_inputs(docs, args.text_type, inputs, args.shard_size, args.limit, years, exclude, main_only=enc is not None)
        print(f"inputs {inputs}: {n:,} rows in {time.time() - t0:.1f}s" + (f" (excluded {len(exclude):,} existing)" if exclude is not None else ""), flush=True)
        if n == 0:
            print("nothing to embed"); return
    check_inputs(inputs, docs)
    pf = pq.ParquetFile(inputs)
    n_shards, n_rows = pf.metadata.num_row_groups, pf.metadata.num_rows
    todo = [i for i in range(n_shards) if not (out_dir / (prefix + shard_name(i))).exists()]
    print(f"{model_key}/{args.text_type}{suffix}: {n_rows:,} rows, {n_shards} shards, {n_shards - len(todo)} done, {len(todo)} to do; "
          f"max_len={max_len} batch_tokens={args.batch_tokens} max_batch={args.max_batch}", flush=True)
    if not todo:
        return

    tok, model = load_encoder(enc, args.dtype) if enc else load_model(model_id, args.dtype)
    meta = {
        "model_key": model_key, "model_id": model_id, "model_commit": enc.revision if enc else local_commit(model_id), "years": years,
        "hidden_size": model.config.hidden_size, "model_class": type(model).__name__,
        "dtype_infer": {"bf16": "bfloat16", "fp32": "float32"}[args.dtype], "dtype_store": "float16",
        "pooling": "masked mean of last_hidden_state", "add_special_tokens": True, "padding_side": "right",
        "pad_token": tok.pad_token, "max_len": max_len, "text_type": args.text_type, "head_chars": TEXT_CHARS.get(args.text_type),
        "shard_size": args.shard_size, "batch_tokens": args.batch_tokens, "max_batch": args.max_batch, "max_pad_ratio": args.max_pad_ratio,
        "inputs": str(inputs), "n_rows": n_rows, "n_shards": n_shards, "seed": SEED, "limit": args.limit,
        "transformers": __import__("transformers").__version__, "torch": torch.__version__,
        "code_commit": git_commit(), "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta_name = f"_meta{'-delta-' + args.delta if args.delta else ''}.json"
    (out_dir / meta_name).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    def load_and_tokenize(i: int):
        rg = pf.read_row_group(i, columns=["doc_id", "text"])
        doc_ids = rg["doc_id"].to_pylist()
        texts = [t if t is not None else "" for t in rg["text"].to_pylist()]
        return doc_ids, *tokenize(tok, texts, max_len, chunk)

    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(load_and_tokenize, todo[0])
    t_start, done_tokens, done_secs = time.time(), 0, 0.0
    for k, i in enumerate(todo):
        t0 = time.time()
        doc_ids, ids, owner = fut.result()
        t_tok = time.time() - t0
        if k + 1 < len(todo):
            fut = pool.submit(load_and_tokenize, todo[k + 1])
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        emb, st = embed_shard(model, ids, tok.pad_token_id, args.batch_tokens, args.max_batch, args.max_pad_ratio)
        t_gpu = time.time() - t1
        if chunk:
            emb = pool_chunks(emb, owner, [len(x) for x in ids], len(doc_ids))
        assert np.isfinite(emb.astype(np.float32)).all(), f"non-finite embeddings in shard {i}"
        write_shard(out_dir / (prefix + shard_name(i)), doc_ids, emb)
        secs = time.time() - t0
        done_tokens += st["tokens"]; done_secs += t_gpu
        tps = st["tokens"] / t_gpu
        eta = (len(todo) - k - 1) * (done_secs / (k + 1)) / 60
        print(f"shard {i + 1}/{n_shards}  rows={len(doc_ids):,}  tokens={st['tokens']:,}  padded={st['padded_tokens']:,}  "
              f"batches={st['batches']}  tok_wait={t_tok:.1f}s  gpu={t_gpu:.1f}s  total={secs:.1f}s  "
              f"{tps:,.0f} tok/s  peak_mem={torch.cuda.max_memory_allocated() / 1e9:.1f} GB  eta={eta:.1f} min", flush=True)
        if args.verify_readback and k == 0:
            print("readback:", json.dumps(verify_readback(out_dir / (prefix + shard_name(i)), doc_ids, emb), ensure_ascii=False), flush=True)
    pool.shutdown()
    meta.update(finished_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                tokens_per_sec_overall=round(done_tokens / max(done_secs, 1e-9)), wall_secs=round(time.time() - t_start, 1))
    (out_dir / meta_name).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"done {model_key}/{args.text_type}{suffix}: {len(todo)} shards, {done_tokens:,} tokens, {meta['tokens_per_sec_overall']:,} tok/s overall, "
          f"{meta['wall_secs']} s wall", flush=True)


if __name__ == "__main__":
    main()
