"""E1 的起点：把 v1 留下的三样东西复制到 v2 的新目录（docs/plan.md E1 第 1、3 步）。只读源目录，不移动、不删除。

- 历史价格包 → raw.price_archive；LM 主词典 → raw.lm_dictionary；
- 价格 CSV → raw.prices_csv，来源是历史价格包的除外（_meta/sources.json）：v1 只保留了离开成分股后 10 天的价格，由 make prices-fill 重新生成。
源路径由命令行给出，代码里不写 v1 的目录（tests/test_paths.py）。目标已存在就退出。复制后核对大小与 SHA-256。
运行：make seed-v2 ARCHIVE=<历史价格包.zip> LM=<LM.csv> PRICES=<v1 价格目录>，完整命令见 docs/plan.md E1。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from common import guard, load_paths
from data.fill_prices_archive import SOURCE_TAG


def digest(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    if tmp.stat().st_size != src.stat().st_size or digest(tmp) != digest(src):
        raise OSError(f"{dst}: the copy differs from {src}")
    tmp.replace(dst)


def price_files(prices: Path) -> tuple[list[Path], list[str]]:
    """(要复制的 CSV, 留给 make prices-fill 的代码)。"""
    f = prices / "_meta" / "sources.json"
    archived = {t for t, src in json.loads(f.read_text()).items() if src == SOURCE_TAG} if f.exists() else set()
    csv = sorted(prices.glob("*.csv"))
    if not csv:
        raise SystemExit(f"{prices} has no CSV files")
    return [p for p in csv if p.stem not in archived], sorted(archived & {p.stem for p in csv})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("archive", "lm", "prices"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    args = ap.parse_args()
    raw = load_paths()["raw"]
    targets = {args.archive: Path(raw["price_archive"]), args.lm: Path(raw["lm_dictionary"])}
    out = Path(raw["prices_csv"])
    for d in (*targets.values(), out):
        guard(d)
    files, left = price_files(args.prices)
    for src, dst in targets.items():
        copy(src, dst); print(f"{dst} ({dst.stat().st_size / 1e6:,.0f} MB)", flush=True)
    for p in files:
        copy(p, out / p.name)
    print(f"{out}: {len(files)} price files; {len(left)} from the archive left for `make prices-fill`")


if __name__ == "__main__":
    main()
