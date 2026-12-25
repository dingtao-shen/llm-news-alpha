"""EDGAR 开发样本（docs/plan.md C3）：分层抽约 300 份真实申报，走完整个接入流程，写到 paths.dev_sample。

用来打磨解析和事件规则，也给 Mac 上的测试用：打包后解到 dev_data/（见文末命令）。不进 git。
分层：每年 PER_YEAR 份 8-K，另加 AMENDMENTS 份 8-K/A；随机种子固定。
输出目录里有 filings_index / fiscal_periods / filings_headers / parse_quality / docs / events 六张表、原始响应 raw/，以及 sample_meta.json。
目录已存在时退出，不覆盖。
运行（Pod）：python infra/make_dev_sample.py [--api] [--cik-map X --membership Y --spy Z]
打包：tar czf /tmp/dev_sample.tgz -C /workspace/data dev_sample_edgar
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_paths, ncpu  # noqa: E402
from data.cik_map import load_share_classes  # noqa: E402
from filings.align import load_calendar_from_prices  # noqa: E402
from filings.edgar_client import EdgarClient, SecClient  # noqa: E402
from filings.events import build_events, load_rules  # noqa: E402
from filings.sources.edgar8k import build_docs, build_index, download  # noqa: E402
from filings.submissions import Read, open_reader  # noqa: E402

PER_YEAR, AMENDMENTS, SEED = 24, 12, 0


def sample_index(index: pl.DataFrame, per_year: int = PER_YEAR, amendments: int = AMENDMENTS, seed: int = SEED) -> pl.DataFrame:
    index = index.sort("accession")
    a = index.filter(pl.col("form") == "8-K/A")
    a = a.sample(min(amendments, len(a)), seed=seed)
    k = (index.filter(pl.col("form") == "8-K").sample(fraction=1.0, shuffle=True, seed=seed).with_columns(pl.col("ts_utc").dt.year().alias("_y"))
              .group_by("_y", maintain_order=True).head(per_year).select(index.columns))
    return pl.concat([a, k]).sort("accession")


def run(client: SecClient, read: Read, cik_map: pl.DataFrame, membership: pl.DataFrame, cal: np.ndarray, out: Path, workers: int, per_year: int = PER_YEAR, amendments: int = AMENDMENTS) -> dict:
    if (out / "docs.parquet").exists():
        raise SystemExit(f"{out} already has a sample; delete it yourself if you want a new one (ask the user first)")
    index, periods, _ = build_index(read, cik_map)
    s = sample_index(index, per_year, amendments)
    out.mkdir(parents=True, exist_ok=True)
    _, failed = download(client, s, out / "raw" / "filings")
    docs, heads, quality = build_docs(s, out / "raw" / "filings", cik_map, cal, load_share_classes(), workers)
    events, stats = build_events(docs, periods.filter(pl.col("cik").is_in(s["cik"].unique().to_list())), membership, cal, load_rules())
    for name, df in {"filings_index": s, "fiscal_periods": periods, "filings_headers": heads, "parse_quality": quality, "events": events, "docs": docs}.items():
        df.write_parquet(out / f"{name}.parquet")
    meta = {"filings": len(s), "companies": s["cik"].n_unique(), "seed": SEED, "per_year": per_year, "amendments": amendments, "failed": failed, "docs": len(docs), "events": stats}
    (out / "sample_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    paths = load_paths()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api", action="store_true", help="逐家公司请求申报历史，不用批量包")
    ap.add_argument("--cik-map", default=paths["cik_map"])
    ap.add_argument("--membership", default=paths["raw"]["membership"])
    ap.add_argument("--spy", default=str(Path(paths["raw"]["prices_csv"]) / "SPY.csv"))
    ap.add_argument("--out", default=paths["dev_sample"])
    args = ap.parse_args()
    client = EdgarClient()
    meta = run(client, open_reader(client, Path(paths["raw"]["edgar"]), args.api), pl.read_parquet(args.cik_map), pl.read_parquet(args.membership),
               load_calendar_from_prices(Path(args.spy)), Path(args.out), ncpu())
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
