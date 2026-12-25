"""EDGAR 8-K Item 2.02 → docs.parquet（接口文件 0）。三个子命令，各自可以断点续跑：

  index     申报历史（submissions.zip，或逐家公司的 API）→ filings_index.parquet
            映射内的 CIK，form 为 8-K / 8-K/A，items 含 2.02，受理日在该公司的成分股区间附近。
  download  每份申报的 -index-headers.html（附件清单与美东受理时间）和 EX-99 类 HTML 附件，打包成分片
            raw.edgar/filings/year=YYYY/part-NNNNN.parquet。已在分片里的申报跳过，新申报只追加新分片。
  parse     分片 → docs.parquet：选主文档、解析正文、确定 ticker。

- 附件类型只有 -index-headers.html 里有，目录的 index.json 没有，所以不取后者。
- 主文档：EX-99.1 优先，其次 EX-99、EX-99.01，再按编号从小到大、按序号先后。其余 EX-99 类附件也进 docs.parquet，is_main = False。
- doc_id = <受理号>:<附件类型>；同一申报内同类型重复时，第二份起末尾加 :2、:3。
- 同一份申报挂在多个 CIK 名下时只保留一次（母子公司联合申报）。
运行：make edgar-index / edgar-download / edgar-parse。试跑见 infra/make_dev_sample.py。
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from common import load_paths, ncpu
from data.cik_map import load_share_classes, representative
from filings.align import event_days, load_calendar_from_prices, to_et
from filings.edgar_client import WWW, EdgarClient, SecClient
from filings.schema import DOCS, check_schema
from filings.submissions import Read, company_history, open_reader

FORMS, ITEM = ("8-K", "8-K/A"), "2.02"
SINCE = dt.date(2015, 1, 1)
EDGE_DAYS = 7                       # 受理日离成分股区间不超过这么多天的先收下，是否在池由事件表按 day0 判断
FILINGS_PER_SHARD, WORKERS = 400, 8
DOCS_ROW_GROUP = 4096               # 等于 text/embed.py 的嵌入分片大小

INDEX = {"accession": pl.Utf8, "cik": pl.Int64, "form": pl.Utf8, "items": pl.Utf8, "ts_utc": pl.Datetime("us"), "filing_date": pl.Date, "report_date": pl.Date}
RAW = {"accession": pl.Utf8, "cik": pl.Int64, "kind": pl.Utf8, "exhibit_type": pl.Utf8, "sequence": pl.Int32, "filename": pl.Utf8, "description": pl.Utf8,
       "url": pl.Utf8, "content": pl.Binary}


# ---------------------------------------------------------------- 索引
def earnings_8k(history: pl.DataFrame) -> pl.DataFrame:
    return history.select(list(INDEX)).filter(pl.col("form").is_in(FORMS) & pl.col("items").str.split(",").list.eval(pl.element().str.strip_chars()).list.contains(ITEM))


def near_membership(index: pl.DataFrame, cik_map: pl.DataFrame, since: dt.date = SINCE, edge_days: int = EDGE_DAYS) -> pl.DataFrame:
    """受理日（美东）落在该 CIK 任一成分股区间前后 edge_days 天内的申报。"""
    edge = pl.duration(days=edge_days)
    iv = cik_map.filter(pl.col("cik").is_not_null()).select("cik", (pl.col("start") - edge).alias("_a"), (pl.col("end") + edge).alias("_b"))
    et = index.with_columns(to_et(pl.col("ts_utc")).dt.date().alias("_d")).filter(pl.col("_d") >= since)
    keep = et.join(iv, on="cik", how="inner").filter(pl.col("_d").is_between("_a", "_b")).select("accession", "cik").unique()
    return index.join(keep, on=["accession", "cik"], how="semi")


def build_index(read: Read, cik_map: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    ciks = sorted(cik_map["cik"].drop_nulls().unique().to_list())
    frames, absent = [], []
    for cik in ciks:
        head, hist = company_history(read, cik)
        if head is None:
            absent.append(cik)
        frames.append(earnings_8k(hist))
    allf = pl.concat(frames) if frames else pl.DataFrame(schema=INDEX)
    bad_time = allf.filter(pl.col("ts_utc").is_null())
    near = near_membership(allf.filter(pl.col("ts_utc").is_not_null()), cik_map)
    out = near.sort("accession", "cik").unique("accession", keep="first", maintain_order=True).select(list(INDEX))
    stats = {"ciks": len(ciks), "ciks_without_submissions": absent, "item_202_filings": len(allf), "without_acceptance_time": bad_time["accession"].to_list(),
             "near_membership": len(near), "joint_filings_dropped": len(near) - len(out), "filings": len(out)}
    check_schema(out, INDEX, "filings_index")
    return out, stats


# ---------------------------------------------------------------- 附件清单
_DOC = re.compile(r"<DOCUMENT>\s*(.*?)(?=<DOCUMENT>|</PRE>|\Z)", re.S)
_ACCEPT = re.compile(r"<ACCEPTANCE-DATETIME>(\d{14})")
_EX99 = re.compile(r"EX-99(?:\.(\S+))?", re.I)


def folder_url(cik: int, accession: str) -> str:
    return f"{WWW}/Archives/edgar/data/{cik}/{accession.replace('-', '')}/"


def header_url(cik: int, accession: str) -> str:
    return folder_url(cik, accession) + f"{accession}-index-headers.html"


def parse_header(raw: bytes) -> tuple[dt.datetime | None, list[dict]]:
    """-index-headers.html → (美东受理时间, [{type, sequence, filename, description}])。"""
    text = html.unescape(raw.decode("utf-8", errors="replace"))
    m = _ACCEPT.search(text)
    docs = []
    for block in _DOC.findall(text):
        tag = lambda name: (re.search(rf"<{name}>([^\n<]*)", block) or [None, ""])[1].strip()
        if tag("TYPE") and tag("FILENAME"):
            docs.append({"type": tag("TYPE").upper(), "sequence": int(tag("SEQUENCE") or 0), "filename": tag("FILENAME"), "description": tag("DESCRIPTION")})
    return (dt.datetime.strptime(m[1], "%Y%m%d%H%M%S") if m else None), docs


def exhibit_rank(exhibit_type: str) -> tuple[float, str]:
    """主文档的优先级，越小越优先：EX-99.1、EX-99、EX-99.01，然后按编号。"""
    first = {"EX-99.1": 0.0, "EX-99": 0.1, "EX-99.01": 0.2}
    if exhibit_type in first:
        return first[exhibit_type], ""
    num = re.match(r"\d+", (_EX99.fullmatch(exhibit_type) or [None, None])[1] or "")
    return (float(num[0]) if num else 1000.0), exhibit_type


def html_exhibits(docs: list[dict]) -> list[dict]:
    """EX-99 类的 HTML 附件，主文档在前。"""
    ex = [d for d in docs if _EX99.fullmatch(d["type"]) and d["filename"].lower().endswith((".htm", ".html"))]
    return sorted(ex, key=lambda d: (exhibit_rank(d["type"]), d["sequence"]))


def doc_ids(accession: str, exhibits: list[dict]) -> list[str]:
    seen: dict[str, int] = defaultdict(int)
    out = []
    for d in exhibits:
        seen[d["type"]] += 1
        out.append(f"{accession}:{d['type']}" + (f":{seen[d['type']]}" if seen[d["type"]] > 1 else ""))
    return out


# ---------------------------------------------------------------- 下载
def fetch_filing(client: SecClient, accession: str, cik: int) -> list[dict]:
    """一份申报的清单与 EX-99 附件，按 RAW 的列。清单 404 时只写一行空内容的 header，之后不再重试。"""
    url = header_url(cik, accession)
    head = client.get(url)
    base = {"accession": accession, "cik": cik}
    rows = [base | {"kind": "header", "exhibit_type": None, "sequence": None, "filename": None, "description": None, "url": url, "content": head}]
    for d in html_exhibits(parse_header(head)[1]) if head is not None else []:
        u = folder_url(cik, accession) + d["filename"]
        rows.append(base | {"kind": "exhibit", "exhibit_type": d["type"], "sequence": d["sequence"], "filename": d["filename"], "description": d["description"],
                            "url": u, "content": client.get(u)})
    return rows


def shards(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("year=*/part-*.parquet"))


def download(client: SecClient, index: pl.DataFrame, raw_dir: Path, per_shard: int = FILINGS_PER_SHARD, workers: int = WORKERS) -> int:
    """下载 index 里还没有的申报，按受理年份写分片。返回新下载的申报数。"""
    done = {a for f in shards(raw_dir) for a in pl.read_parquet(f, columns=["accession"])["accession"].unique()}
    todo = index.filter(~pl.col("accession").is_in(sorted(done))).with_columns(pl.col("ts_utc").dt.year().alias("year")).sort("year", "accession")
    print(f"{len(index)} filings in the index, {len(index) - len(todo)} already stored, {len(todo)} to download", flush=True)
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for (year,), g in todo.group_by("year", maintain_order=True):
            out = raw_dir / f"year={year}"; out.mkdir(parents=True, exist_ok=True)
            for lo in range(0, len(g), per_shard):
                chunk = g[lo:lo + per_shard]
                rows = [r for rs in ex.map(lambda t: fetch_filing(client, *t), chunk.select("accession", "cik").iter_rows()) for r in rs]
                k = max((int(p.stem.split("-")[1]) for p in out.glob("part-*.parquet")), default=-1) + 1
                tmp = out / f"tmp-{k:05d}"
                pl.DataFrame(rows, schema=RAW).write_parquet(tmp, compression="zstd")
                tmp.rename(out / f"part-{k:05d}.parquet")
                n += len(chunk)
                print(f"year={year} part-{k:05d}: {len(chunk)} filings, {len(rows)} files ({n}/{len(todo)})", flush=True)
    return n
