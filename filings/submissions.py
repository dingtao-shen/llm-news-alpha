"""公司的申报历史（EDGAR submissions）。两种读法，内容相同：每晚更新的批量包 submissions.zip，或逐家公司的 API（试跑用）。

data/cik_map.py 用它校验映射，filings/sources/edgar8k.py 用它建申报索引。批量包约 1.6 GB，直接从压缩包读，不解压到卷上。
受理时间 acceptanceDateTime 是 UTC；每份申报下载后都会与索引页的美东时间核对（filings/validate_timestamps.py）。
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Callable

import polars as pl

from filings.edgar_client import SUBMISSIONS_FILE, SUBMISSIONS_ZIP, EdgarClient, SecClient

Read = Callable[[str], bytes | None]             # 文件名（CIK##########.json 等）→ 内容；没有则为 None
_COLS = {"accession": "accessionNumber", "form": "form", "items": "items", "ts": "acceptanceDateTime", "filing": "filingDate", "report": "reportDate",
         "primary_doc": "primaryDocument"}


def zip_reader(path: Path) -> Read:
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    return lambda name: z.read(name) if name in names else None


def api_reader(client: SecClient, cache: Path, refresh: bool = False) -> Read:
    return lambda name: client.get(SUBMISSIONS_FILE.format(name=name), cache=cache / name, refresh=refresh)


def open_reader(client: EdgarClient, raw_edgar: Path, api: bool = False, refresh: bool = False) -> Read:
    """默认用批量包（没有就下载，refresh 时重新下载）；api=True 时逐家公司请求。"""
    if api:
        return api_reader(client, raw_edgar / "submissions", refresh)
    return zip_reader(client.download(SUBMISSIONS_ZIP, raw_edgar / "submissions.zip", refresh=refresh))


def company_history(read: Read, cik: int) -> tuple[dict | None, pl.DataFrame]:
    """(公司信息, 全部申报)。近期申报在主文件里，更早的在 filings.files 指向的附加文件里，两处都是列式数组。"""
    raw = read(f"CIK{cik:010d}.json")
    head = json.loads(raw) if raw is not None else None
    parts = []
    if head is not None:
        parts.append(head["filings"]["recent"])
        for f in head["filings"].get("files") or []:
            extra = read(f["name"])
            if extra is None:
                raise FileNotFoundError(f"submissions: {f['name']} is listed for CIK {cik} but missing")
            parts.append(json.loads(extra))
    d = {k: [x for p in parts for x in p[v]] for k, v in _COLS.items()}
    df = pl.DataFrame(d, schema={k: pl.Utf8 for k in _COLS})
    return head, df.select("accession", pl.lit(cik, dtype=pl.Int64).alias("cik"), "form", "items",
                           pl.col("ts").str.strip_suffix("Z").str.to_datetime(strict=False, time_unit="us").alias("ts_utc"),
                           pl.col("filing").str.to_date(strict=False).alias("filing_date"), pl.col("report").str.to_date(strict=False).alias("report_date"), "primary_doc")
