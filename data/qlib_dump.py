"""价格 CSV（paths.raw.prices_csv）→ Qlib 二进制（paths.qlib_dir）：交易日历、features、instruments/all.txt。
instruments/sp500.txt 由 make universe 先生成，这里只检查它在不在。

- 目标目录里已有 features 时直接退出，要重建须加 --overwrite（会覆盖卷上已有的产物，先问用户）。
- dump_bin.py 只读目录下一层的 *.csv，所以 _meta/、_refresh/ 不会被当成股票。
- 转储后核对：日历要与 SPY 的交易日完全一致（任何一只股票多出一个日期都会污染日历）；股票数与 CSV 数一致；
  列出成分股里没有价格的代码。
运行：make qlib-dump。试跑：python -m data.qlib_dump --data-path /tmp/prices --qlib-dir /tmp/qlib
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import polars as pl

from common import load_paths, ncpu

DUMP_BIN = "src/qlib/scripts/dump_bin.py"
FIELDS = "open,high,low,close,volume,factor,adj_close"


def check_dump(data_path: Path, qlib_dir: Path) -> dict:
    """返回转储结果的概况；日历或股票数对不上时报错。"""
    csvs = sorted(data_path.glob("*.csv"))
    spy = pl.read_csv(data_path / "SPY.csv", columns=["date"], schema_overrides={"date": pl.Utf8})["date"].to_list()
    cal = (qlib_dir / "calendars" / "day.txt").read_text().split()
    extra, missing = sorted(set(cal) - set(spy)), sorted(set(spy) - set(cal))
    if extra or missing:
        raise ValueError(f"calendar differs from SPY trading days: extra {extra[:10]} ({len(extra)}), missing {missing[:10]} ({len(missing)})")
    n = sum(1 for p in (qlib_dir / "features").iterdir() if p.is_dir())
    if n != len(csvs):
        raise ValueError(f"{len(csvs)} price CSVs but {n} instruments in {qlib_dir / 'features'}")
    members = {line.split("\t")[0] for line in (qlib_dir / "instruments" / "sp500.txt").read_text().splitlines() if line}
    return {"calendar": (cal[0], cal[-1], len(cal)), "instruments": n, "members": len(members), "members_without_price": sorted(members - {p.stem for p in csvs})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default=None); ap.add_argument("--qlib-dir", default=None)
    ap.add_argument("--overwrite", action="store_true", help="重建已有的 Qlib 目录（先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    data_path, qlib_dir = Path(args.data_path or paths["raw"]["prices_csv"]), Path(args.qlib_dir or paths["qlib_dir"])
    if not (qlib_dir / "instruments" / "sp500.txt").exists():
        raise SystemExit(f"{qlib_dir}/instruments/sp500.txt is missing; run `make universe` first")
    if not (data_path / "SPY.csv").exists():
        raise SystemExit(f"{data_path}/SPY.csv is missing; run `make prices` first")
    if (qlib_dir / "features").exists() and not args.overwrite:
        raise SystemExit(f"{qlib_dir}/features already exists; pass --overwrite to rebuild it (ask the user first)")
    subprocess.run([sys.executable, str(Path(paths["workspace"]) / DUMP_BIN), "dump_all", "--data_path", str(data_path), "--qlib_dir", str(qlib_dir),
                    "--include_fields", FIELDS, "--date_field_name", "date", "--symbol_field_name", "symbol", "--max_workers", str(ncpu())],
                   check=True, env=os.environ | {"PYTHONWARNINGS": "ignore"})
    r = check_dump(data_path, qlib_dir)
    print(f"{qlib_dir}: calendar {r['calendar'][0]} to {r['calendar'][1]} ({r['calendar'][2]} days), {r['instruments']} instruments; "
          f"{len(r['members_without_price'])}/{r['members']} members have no price: {r['members_without_price']}")


if __name__ == "__main__":
    main()
