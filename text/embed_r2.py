"""第二轮的嵌入（docs/plan.md R1、R3）：依次跑每个（编码器, 文本类型），每个一个子进程；已有的分片跳过。最后核对主文档一份不缺。

  标普 500（R1）   2013 年版 512 与 2,048 token 各一版；2019 年版和 LLaMA3 只要 2,048 token。LLaMA3 的 512 token 用第一轮的
  中小盘（R3）     configs/text_r2.yaml 选定的编码器与文本类型；换用 2019 年版时 2013 年版也要（2017–2019 年的预测仍用它）
--pilot：每个模型先试 1,000 份，写到容器盘，记录吞吐和显存，不写正式目录。
--delta TAG：只补还没有嵌入的文档（R4 补退市公司）。
--llama3：只嵌入 LLaMA3，给确认期的次要规格用；R1 没有触发时拒绝。
结果写 results/round2/embeddings_<数据集>.json。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from text.embed import existing_ids

JOBS_SP500 = [("pit4b_201312", "head"), ("pit4b_201312", "head2048"), ("pit4b_201912", "head2048"), ("llama3_base", "head2048")]
PILOT_DOCS = 1000


def jobs(dataset: str, config: dict | None) -> list[tuple[str, str]]:
    if dataset == r2c.SP500:
        return JOBS_SP500
    if config is None:
        raise SystemExit("configs/text_r2.yaml is missing; `make reaction-ablation` writes it in R1")
    return [(e, config["text_type"]) for e in dict.fromkeys([config["encoder"], config["encoder_from_2020"]])]


def llama_jobs(dataset: str, config: dict) -> list[tuple[str, str]]:
    if dataset != r2c.SMID or not config["llama3_secondary"]:
        raise SystemExit(f"LLaMA3 is only embedded for {r2c.SMID}, and only when R1 registered it as a secondary specification")
    return [("llama3_base", config["text_type"])]


def coverage(emb_root: Path, main_docs: set[str], todo: list[tuple[str, str]]) -> list[dict]:
    out = []
    for model, text in todo:
        have, meta = existing_ids(emb_root / model / text), emb_root / model / text / "_meta.json"
        m = json.loads(meta.read_text()) if meta.exists() else {}
        out.append({"model": model, "text_type": text, "documents": len(main_docs), "embedded": len(main_docs & have), "missing": len(main_docs - have),
                    "revision": m.get("model_commit"), "tokens_per_sec": m.get("tokens_per_sec_overall")})
    return out


def main() -> None:
    from models.text_config import load_text_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", metavar="DIR", default=None); ap.add_argument("--delta", default=None); ap.add_argument("--llama3", action="store_true")
    args = ap.parse_args()
    paths = load_paths()
    todo = llama_jobs(paths["dataset"], load_text_config()) if args.llama3 else jobs(paths["dataset"], None if paths["dataset"] == r2c.SP500 else load_text_config())
    extra = ["--limit", str(PILOT_DOCS), "--out", args.pilot, "--verify-readback"] if args.pilot else ["--delta", args.delta] if args.delta else []
    for model, text in todo:
        print(f"== {model}/{text}", flush=True)
        subprocess.run([sys.executable, "-m", "text.embed", "--round2", "--model", model, "--text-type", text, *extra], check=True)
    if args.pilot:
        return
    docs = pl.read_parquet(paths["filings"]["docs"], columns=["doc_id", "is_main"]).filter("is_main")
    cov = coverage(Path(paths["round2"]["emb_dir"]), set(docs["doc_id"]), todo)
    res = ROOT / paths["round2"]["results"]; res.mkdir(parents=True, exist_ok=True)
    (res / f"embeddings_{paths['dataset']}{'_llama3' if args.llama3 else ''}.json").write_text(json.dumps(cov, indent=1) + "\n")
    for c in cov:
        print(c)
    if any(c["missing"] for c in cov):
        raise SystemExit("some main documents have no embedding")


if __name__ == "__main__":
    main()
