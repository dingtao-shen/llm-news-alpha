"""EDGAR 8-K Item 2.02 → docs.parquet（接口文件 0）。三个子命令，各自可以断点续跑：

  index     申报历史（submissions.zip，或逐家公司的 API）→ filings_index.parquet
            映射内的 CIK，form 为 8-K / 8-K/A，items 含 2.02，受理日在该公司的成分股区间附近。
  download  每份申报的 -index-headers.html（附件清单与美东受理时间）和 EX-99 类 HTML 附件，打包成分片
            raw.edgar/filings/year=YYYY/part-NNNNN.parquet。已在分片里的申报跳过，新申报只追加新分片。
  parse     分片 → docs.parquet：选主文档、解析正文、确定 ticker。

- 附件类型只有 -index-headers.html 里有，目录的 index.json 没有，所以不取后者。个别申报的这个页面 SEC 一直返回 502，
  这时从全文 <受理号>.txt 取同样的内容。
- 单份申报失败不影响其余：失败的不写进分片，下次运行自动补；一批里失败过多视为 SEC 故障，停下。
- 主文档：EX-99.1 优先，其次 EX-99、EX-99.01，再按编号从小到大、按序号先后。选中的那份没有新闻标题（"X Reports … Results"）、
  而同一申报的另一个附件有时，改选后者：有的公司固定把财务附录放在 EX-99.1、新闻稿放在 EX-99.2（Prologis），强生用过 EX-99.15。
  只看申报自身的内容。其余 EX-99 类附件也进 docs.parquet，is_main = False。
- doc_id = <受理号>:<附件类型>；同一申报内同类型重复时，第二份起末尾加 :2、:3。
- 同一份申报挂在多个 CIK 名下时只保留一次（母子公司联合申报）。
运行：make edgar-index / edgar-download / edgar-parse。试跑见 infra/make_dev_sample.py。
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import multiprocessing
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from common import guard, load_paths, ncpu
from data.cik_map import PERIODIC_FORMS, load_share_classes, representative
from filings.align import event_days, load_calendar_from_prices, to_et, to_utc
from filings.edgar_client import WWW, EdgarClient, SecClient, SecError
from filings.filters import MIN_CHARS
from filings.parse_exhibit import is_headline, is_results_headline, is_results_release, parse
from filings.schema import DOCS, check_schema
from filings.submissions import Read, company_history, open_reader

FORMS, ITEM = ("8-K", "8-K/A"), "2.02"
SINCE = dt.date(2015, 1, 1)
EDGE_DAYS = 7                       # 受理日离成分股区间不超过这么多天的先收下，是否在池由事件表按 day0 判断
FILINGS_PER_SHARD, WORKERS = 400, 8
MAX_FAILED = 0.2                    # 一个分片里失败的申报超过这个比例就停下
DOCS_ROW_GROUP = 4096               # 等于 text/embed.py 的嵌入分片大小

INDEX = {"accession": pl.Utf8, "cik": pl.Int64, "form": pl.Utf8, "items": pl.Utf8, "ts_utc": pl.Datetime("us"), "filing_date": pl.Date, "report_date": pl.Date}
PERIODS = {"cik": pl.Int64, "period_end": pl.Date, "form": pl.Utf8, "filed": pl.Date}
RAW = {"accession": pl.Utf8, "cik": pl.Int64, "kind": pl.Utf8, "exhibit_type": pl.Utf8, "sequence": pl.Int32, "filename": pl.Utf8, "description": pl.Utf8,
       "url": pl.Utf8, "content": pl.Binary}


# ---------------------------------------------------------------- 索引
def earnings_8k(history: pl.DataFrame) -> pl.DataFrame:
    return history.select(list(INDEX)).filter(pl.col("form").is_in(FORMS) & pl.col("items").str.split(",").list.eval(pl.element().str.strip_chars()).list.contains(ITEM))


def fiscal_periods(history: pl.DataFrame) -> pl.DataFrame:
    """10-Q / 10-K 的期末日（reportDate）与首次申报日，事件表用它把新闻稿对到财季。"""
    return (history.filter(pl.col("form").is_in(PERIODIC_FORMS) & pl.col("report_date").is_not_null()).sort("filing_date")
                   .unique(["cik", "report_date"], keep="first", maintain_order=True)
                   .select("cik", pl.col("report_date").alias("period_end"), "form", pl.col("filing_date").alias("filed")))


def near_membership(index: pl.DataFrame, cik_map: pl.DataFrame, since: dt.date = SINCE, edge_days: int = EDGE_DAYS) -> pl.DataFrame:
    """受理日（美东）落在该 CIK 任一成分股区间前后 edge_days 天内的申报。"""
    edge = pl.duration(days=edge_days)
    iv = cik_map.filter(pl.col("cik").is_not_null()).select("cik", (pl.col("start") - edge).alias("_a"), (pl.col("end") + edge).alias("_b"))
    et = index.with_columns(to_et(pl.col("ts_utc")).dt.date().alias("_d")).filter(pl.col("_d") >= since)
    keep = et.join(iv, on="cik", how="inner").filter(pl.col("_d").is_between("_a", "_b")).select("accession", "cik").unique()
    return index.join(keep, on=["accession", "cik"], how="semi")


def build_index(read: Read, cik_map: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """返回 (申报索引, 财季期末日, 计数)。"""
    ciks = sorted(cik_map["cik"].drop_nulls().unique().to_list())
    frames, periods, absent = [], [], []
    for cik in ciks:
        head, hist = company_history(read, cik)
        if head is None:
            absent.append(cik)
        frames.append(earnings_8k(hist)); periods.append(fiscal_periods(hist))
    allf = pl.concat(frames) if frames else pl.DataFrame(schema=INDEX)
    bad_time = allf.filter(pl.col("ts_utc").is_null())
    near = near_membership(allf.filter(pl.col("ts_utc").is_not_null()), cik_map)
    out = near.sort("accession", "cik").unique("accession", keep="first", maintain_order=True).select(list(INDEX))
    stats = {"ciks": len(ciks), "ciks_without_submissions": absent, "item_202_filings": len(allf), "without_acceptance_time": bad_time["accession"].to_list(),
             "near_membership": len(near), "joint_filings_dropped": len(near) - len(out), "filings": len(out)}
    check_schema(out, INDEX, "filings_index")
    return out, pl.concat(periods or [pl.DataFrame(schema=PERIODS)]).sort("cik", "period_end"), stats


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
def fetch_header(client: SecClient, accession: str, cik: int) -> tuple[str, bytes | None]:
    """附件清单：先取 -index-headers.html，取不到时取全文并去掉各文档的正文。"""
    url = header_url(cik, accession)
    try:
        head = client.get(url)
    except SecError:
        head = None
    if head is None:
        url = folder_url(cik, accession) + f"{accession}.txt"
        full = client.get(url)
        head = re.sub(rb"<TEXT>.*?</TEXT>", b"", full, flags=re.S) if full is not None else None
    return url, head


def fetch_filing(client: SecClient, accession: str, cik: int) -> list[dict]:
    """一份申报的清单与 EX-99 附件，按 RAW 的列。清单和全文都是 404 时只写一行空内容的 header，之后不再重试。"""
    url, head = fetch_header(client, accession, cik)
    base = {"accession": accession, "cik": cik}
    rows = [base | {"kind": "header", "exhibit_type": None, "sequence": None, "filename": None, "description": None, "url": url, "content": head}]
    for d in html_exhibits(parse_header(head)[1]) if head is not None else []:
        u = folder_url(cik, accession) + d["filename"]
        rows.append(base | {"kind": "exhibit", "exhibit_type": d["type"], "sequence": d["sequence"], "filename": d["filename"], "description": d["description"],
                            "url": u, "content": client.get(u)})
    return rows


def shards(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("year=*/part-*.parquet"))


def download(client: SecClient, index: pl.DataFrame, raw_dir: Path, per_shard: int = FILINGS_PER_SHARD, workers: int = WORKERS) -> tuple[int, list[str]]:
    """下载 index 里还没有的申报，按受理年份写分片。返回 (新下载的申报数, 失败的受理号)；失败的下次运行会重试。"""
    def attempt(t: tuple[str, int]) -> tuple[str, list[dict] | None]:
        try:
            return t[0], fetch_filing(client, *t)
        except SecError as e:
            print(f"failed {t[0]}: {e}", flush=True)
            return t[0], None

    done = {a for f in shards(raw_dir) for a in pl.read_parquet(f, columns=["accession"])["accession"].unique()}
    todo = index.filter(~pl.col("accession").is_in(sorted(done))).with_columns(pl.col("ts_utc").dt.year().alias("year")).sort("year", "accession")
    print(f"{len(index)} filings in the index, {len(index) - len(todo)} already stored, {len(todo)} to download", flush=True)
    n, failed = 0, []
    with ThreadPoolExecutor(workers) as ex:
        for (year,), g in todo.group_by("year", maintain_order=True):
            out = raw_dir / f"year={year}"; out.mkdir(parents=True, exist_ok=True)
            for lo in range(0, len(g), per_shard):
                chunk = g[lo:lo + per_shard]
                got = list(ex.map(attempt, chunk.select("accession", "cik").iter_rows()))
                bad = [a for a, rs in got if rs is None]
                rows = [r for _, rs in got if rs is not None for r in rs]
                failed += bad
                if not rows:
                    raise SecError(f"year={year}: all {len(chunk)} filings of a shard failed")
                k = max((int(p.stem.split("-")[1]) for p in out.glob("part-*.parquet")), default=-1) + 1
                tmp = out / f"tmp-{k:05d}"
                pl.DataFrame(rows, schema=RAW).write_parquet(tmp, compression="zstd")
                tmp.rename(out / f"part-{k:05d}.parquet")
                n += len(chunk) - len(bad)
                print(f"year={year} part-{k:05d}: {len(chunk) - len(bad)} filings, {len(rows)} files, {len(bad)} failed ({n}/{len(todo)})", flush=True)
                if len(bad) > MAX_FAILED * len(chunk) and len(bad) >= 10:
                    raise SecError(f"year={year}: {len(bad)} of {len(chunk)} filings failed; run again later, stored filings are skipped")
    return n, failed


# ---------------------------------------------------------------- 解析
HEADERS = {"accession": pl.Utf8, "cik": pl.Int64, "ts_header_et": pl.Datetime("us"), "ex99": pl.Utf8, "status": pl.Utf8}
QUALITY = {"doc_id": pl.Utf8, "accession": pl.Utf8, "is_main": pl.Boolean, "main_switched": pl.Boolean, "boilerplate_chars": pl.Int32, "tables": pl.Int32,
           "tables_dropped": pl.Int32, "capped": pl.Boolean, "garbled": pl.Boolean}
_PARSED = {"doc_id": pl.Utf8, "accession": pl.Utf8, "exhibit_type": pl.Utf8, "title": pl.Utf8, "body": pl.Utf8, "table_chars": pl.Int32, "url": pl.Utf8} | {
    c: t for c, t in QUALITY.items() if c not in ("doc_id", "accession")}


def choose_main(docs: list[tuple[str, str]]) -> int:
    """docs：按附件优先级排好的 [(标题, 正文)]。返回主文档的位置：第一份附件不是业绩稿（财务附录、股息公告）而后面有业绩稿时，用后面那份。"""
    if len(docs) > 1 and not is_results_release(*docs[0]):
        ok = is_results_headline if is_headline(docs[0][0]) else is_headline
        return next((i for i, (title, body) in enumerate(docs) if ok(title) and len(body) >= MIN_CHARS), 0)
    return 0


def parse_filing(header: dict, exhibits: list[dict]) -> tuple[dict, list[dict]]:
    """一份申报 → (HEADERS 的一行, 每个 HTML 附件一行)。"""
    ts, listed = parse_header(header["content"]) if header["content"] is not None else (None, [])
    ex99 = [d for d in listed if _EX99.fullmatch(d["type"])]
    order = {d["filename"]: i for i, d in enumerate(html_exhibits(listed))}
    ex = sorted((e for e in exhibits if e["content"] is not None), key=lambda e: order[e["filename"]])
    status = ("no_header" if header["content"] is None else "no_ex99" if not ex99 else "not_html" if not order else "exhibit_missing" if not ex else "ok")
    head = {"accession": header["accession"], "cik": header["cik"], "ts_header_et": ts, "ex99": " ".join(f"{d['type']}={d['filename']}" for d in ex99), "status": status}
    parsed = [parse(e["content"]) for e in ex]
    main = choose_main([(p.title, p.body) for p in parsed]) if parsed else 0
    rows = [{"doc_id": i, "accession": e["accession"], "exhibit_type": e["exhibit_type"], "title": p.title, "body": p.body, "table_chars": p.table_chars, "url": e["url"],
             "is_main": k == main, "main_switched": k == main != 0, "boilerplate_chars": p.boilerplate_chars, "tables": p.tables, "tables_dropped": p.tables_dropped,
             "capped": p.capped, "garbled": p.garbled}
            for k, (i, e, p) in enumerate(zip(doc_ids(header["accession"], [{"type": e["exhibit_type"]} for e in ex]), ex, parsed))]
    return head, rows


def parse_shard(path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    heads, exhibits = [], defaultdict(list)
    for r in pl.read_parquet(path).iter_rows(named=True):
        (heads if r["kind"] == "header" else exhibits[r["accession"]]).append(r)
    done = [parse_filing(h, exhibits[h["accession"]]) for h in heads]
    return pl.DataFrame([h for h, _ in done], schema=HEADERS), pl.DataFrame([r for _, rs in done for r in rs], schema=_PARSED)


def assign_tickers(index: pl.DataFrame, cik_map: pl.DataFrame, cal: np.ndarray, classes: dict[str, str]) -> pl.DataFrame:
    """每份申报的 ticker：day0 当天在池的代码，多只时取代表股票；当天不在池时取区间最近的代码（in_sp500 会是 False）。"""
    iv = defaultdict(list)
    for r in cik_map.filter(pl.col("cik").is_not_null()).iter_rows(named=True):
        iv[r["cik"]].append((r["start"], r["end"], r["ticker"]))
    et = index.select("accession", "cik", to_et(pl.col("ts_utc")).alias("et"))
    day0 = event_days(et["et"].to_numpy(), cal)
    out = []
    for cik, ts, d0 in zip(et["cik"], et["et"], day0):
        day = ts.date() if np.isnat(d0) else d0.astype(dt.date)          # 日历之后的新申报：先按受理日归，事件表会剔除并计数
        pool = {t for a, b, t in iv[cik] if a <= day <= b}
        if pool:
            out.append(representative(min(pool), pool, classes))
        else:
            out.append(min(iv[cik], key=lambda x: (max((x[0] - day).days, (day - x[1]).days), x[2]))[2] if iv[cik] else None)
    return et.select("accession").with_columns(pl.Series("ticker", out, dtype=pl.Utf8))


def correct_times(index: pl.DataFrame, heads: pl.DataFrame) -> pl.DataFrame:
    """submissions 接口偶尔把美东时间直接标成 UTC（贝莱德 2024 年换 CIK 后的两份）：ts_utc 与索引页的美东时间逐秒相同，就按索引页换算。
    只改这一种；其他不一致留给 make ts-check 报出来。"""
    h = index.select("accession", pl.col("ts_utc").dt.truncate("1s").alias("_t")).join(heads.select("accession", "ts_header_et"), on="accession")
    wrong = h.filter(pl.col("_t") == pl.col("ts_header_et")).select("accession", to_utc(pl.col("ts_header_et")).cast(index.schema["ts_utc"]).alias("_utc"))
    return index.join(wrong, on="accession", how="left", maintain_order="left").with_columns(pl.coalesce("_utc", "ts_utc").alias("ts_utc")).drop("_utc")


def build_docs(index: pl.DataFrame, raw_dir: Path, cik_map: pl.DataFrame, cal: np.ndarray, classes: dict[str, str], workers: int = 1
               ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """返回 (docs, headers, quality)。只处理 index 里有的申报；还没下载的不会出现在 headers 里。"""
    files = shards(raw_dir)
    if workers > 1 and len(files) > 1:
        # 必须用 spawn：fork 会复制 polars 线程池里的锁，子进程一用 polars 就死锁。子进程各用一个线程（本进程的线程池已经建好，不受影响）。
        old = os.environ.get("POLARS_MAX_THREADS")
        os.environ["POLARS_MAX_THREADS"] = "1"
        try:
            with ProcessPoolExecutor(min(workers, len(files)), mp_context=multiprocessing.get_context("spawn")) as ex:
                parts = list(ex.map(parse_shard, files))
        finally:
            os.environ.pop("POLARS_MAX_THREADS") if old is None else os.environ.update(POLARS_MAX_THREADS=old)
    else:
        parts = [parse_shard(f) for f in files]
    heads = pl.concat([h for h, _ in parts] or [pl.DataFrame(schema=HEADERS)]).join(index, on="accession", how="semi").sort("accession")
    rows = pl.concat([r for _, r in parts] or [pl.DataFrame(schema=_PARSED)])
    index = correct_times(index, heads)
    meta = index.join(assign_tickers(index, cik_map, cal, classes), on="accession")
    docs = (rows.join(meta, on="accession", how="inner").with_columns(pl.col("body").str.len_chars().cast(pl.Int32).alias("body_chars"))
                .select(list(DOCS)).sort("doc_id"))
    assert docs["doc_id"].is_unique().all(), "duplicate doc_id"
    assert (docs.group_by("accession").agg(pl.col("is_main").sum())["is_main"] == 1).all(), "every filing needs exactly one main document"
    check_schema(docs, DOCS, "docs")
    return docs, heads, rows.join(index, on="accession", how="semi").select(list(QUALITY)).sort("doc_id")


def write_docs(docs: pl.DataFrame, heads: pl.DataFrame, quality: pl.DataFrame, paths: dict) -> None:
    for df, key in ((heads, "headers"), (quality, "parse_quality"), (docs, "docs")):
        out = Path(paths["filings"][key]); out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        df.write_parquet(tmp, row_group_size=DOCS_ROW_GROUP, compression="zstd")
        tmp.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["index", "download", "parse"])
    ap.add_argument("--api", action="store_true", help="index：逐家公司请求申报历史，不用批量包")
    ap.add_argument("--refresh", action="store_true", help="index：重新下载批量包或 API 缓存")
    ap.add_argument("--overwrite", action="store_true", help="重建已有的 filings_index / docs（先问用户）")
    args = ap.parse_args()
    paths = load_paths()
    edgar, idx = Path(paths["raw"]["edgar"]), Path(paths["filings"]["index"])
    if args.step == "index":
        guard(idx, args.overwrite)
        index, periods, stats = build_index(open_reader(EdgarClient(), edgar, args.api, args.refresh), pl.read_parquet(paths["cik_map"]))
        idx.parent.mkdir(parents=True, exist_ok=True)
        index.write_parquet(idx); periods.write_parquet(paths["filings"]["periods"])
        idx.with_name("filings_index_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
    elif args.step == "download":
        client = EdgarClient()
        n, failed = download(client, pl.read_parquet(idx), edgar / "filings")
        print(f"downloaded {n} filings, {client.n_requests} requests, {len(failed)} failed")
        if failed:
            raise SystemExit("run edgar-download again to retry: " + " ".join(failed))
    else:
        guard(Path(paths["filings"]["docs"]), args.overwrite)
        cal = load_calendar_from_prices(Path(paths["raw"]["prices_csv"]) / "SPY.csv")
        docs, heads, quality = build_docs(pl.read_parquet(idx), edgar / "filings", pl.read_parquet(paths["cik_map"]), cal, load_share_classes(), ncpu())
        write_docs(docs, heads, quality, paths)
        print(f"{len(heads)} filings, {len(docs)} exhibits, {docs['is_main'].sum()} main documents, {quality['main_switched'].sum()} switched")


if __name__ == "__main__":
    main()
