"""付费价格（含退市股）→ 与 yfinance 相同格式的 CSV，外加候选股票表。按 Sharadar（Nasdaq Data Link）的 TICKERS、SEP 两张表写。

用户购买之后才能运行（docs/plan.md R4）。步骤：
  tickers   TICKERS 表 → 候选股票（普通股，NYSE、Nasdaq、NYSE American，含退市）→ paths.round2.candidates
  trial     先取 50 只退市股和 50 只在市股，核对历史长度、复权、退市价格
  prices    全量，按批写原始分片（可断点续跑）再转 CSV
  compare   与免费价格重叠部分核对日收益 → results/round2/prices_vendor.md
密钥只从环境变量 NASDAQ_DATA_LINK_API_KEY 读，放在请求头里，不进 URL、日志或文件。原始价格不进仓库。

SEP 的 open/high/low/close/volume 按拆股调整，closeadj 再含分红，closeunadj 是当天实际价格；拆股事件由 closeunadj ÷ close 的跳变得到。
退市：价格止于最后成交日，SEP 不给退市收益；models/labels_r2.py 用最后价格，之后按现金处理。
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from data.quarters import write
from data.universe_smid import CANDIDATES, NOT_COMMON_SIC
from filings.submissions import Read, company_history

API = "https://data.nasdaq.com/api/v3/datatables/SHARADAR/{table}.json"
KEY = "NASDAQ_DATA_LINK_API_KEY"
COMMON = ("Domestic Common Stock", "Domestic Common Stock Primary Class", "Domestic Common Stock Secondary Class")
EXCHANGES = {"NYSE": "NYSE", "NASDAQ": "Nasdaq", "NYSEMKT": "NYSE American"}
BATCH, SPLIT_TOL, RET_TOL, MIN_AGREE = 50, 0.02, 0.005, 0.95
Get = Callable[[str, dict], dict]                 # (表名, 参数) → 接口返回的 JSON


def http_get(retries: int = 5, sleep: Callable[[float], None] = time.sleep, session=None) -> Get:
    import requests
    key = os.environ.get(KEY, "")
    if not key:
        raise SystemExit(f"{KEY} is not set; the user puts it into /workspace/.secrets/env after the purchase")
    s = session or requests.Session()

    def get(table: str, params: dict) -> dict:
        for k in range(retries):
            r = s.get(API.format(table=table), params=params, headers={"x-api-token": key}, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                break
            sleep(5 * 2 ** k)
        raise RuntimeError(f"{table}: HTTP {r.status_code}")                 # 不带响应正文和请求头，避免把密钥写进日志
    return get


def fetch_table(get: Get, table: str, **params) -> pl.DataFrame:
    """翻页取完。"""
    rows, columns, cursor = [], None, None
    while True:
        d = get(table, params | {"qopts.per_page": 10000} | ({"qopts.cursor_id": cursor} if cursor else {}))
        columns = [c["name"] for c in d["datatable"]["columns"]]
        rows += d["datatable"]["data"]
        cursor = (d.get("meta") or {}).get("next_cursor_id")
        if not cursor:
            return pl.DataFrame(rows, schema=columns, orient="row", infer_schema_length=None)


def to_candidates(tickers: pl.DataFrame, read: Read) -> pl.DataFrame:
    """TICKERS 表 → 候选股票。CIK 取自 secfilings 链接；没有 CIK 的接不上 SEC 数据，剔除。"""
    rows = []
    for r in tickers.filter(pl.col("table") == "SEP").sort("ticker").iter_rows(named=True):
        m = re.search(r"CIK=0*(\d+)", r["secfilings"] or "")
        if r["category"] not in COMMON or r["exchange"] not in EXCHANGES or not m:
            continue
        cik = int(m[1]); head, hist = company_history(read, cik)
        sic = int(r["siccode"]) if r["siccode"] else int(head["sic"]) if head and str(head.get("sic") or "").isdigit() else None
        filed = sorted(set(hist.filter(pl.col("form") == "8-K")["filing_date"].drop_nulls()))
        if filed and sic not in NOT_COMMON_SIC:
            rows.append((r["ticker"], cik, r["name"], sic, EXCHANGES[r["exchange"]], dt.date.fromisoformat(str(r["firstpricedate"])), dt.date.fromisoformat(str(r["lastpricedate"])), filed))
    return pl.DataFrame(rows, schema=CANDIDATES, orient="row")


def tidy(sep: pd.DataFrame) -> pd.DataFrame:
    """一只股票的 SEP 行 → 与 download_prices 相同的列，另带 close_unadj。"""
    d = sep.rename(columns={"ticker": "symbol", "closeadj": "adj_close", "closeunadj": "close_unadj"}).copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d = d.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    d["factor"] = d["adj_close"] / d["close"]
    return d[["date", "symbol", "open", "high", "low", "close", "volume", "adj_close", "factor", "close_unadj"]]


def splits_of(d: pd.DataFrame, tol: float = SPLIT_TOL) -> list[tuple[str, str, float]]:
    """closeunadj ÷ close 等于之后各次拆股比例的乘积；它的跳变就是拆股。低于 tol 的变动是价格的舍入误差。"""
    x, out, symbol = (d["close_unadj"] / d["close"]).to_numpy(), [], str(d["symbol"].iloc[0]).replace(".", "-") if len(d) else ""
    level = None
    for day, v in zip(d["date"], x):
        if not np.isfinite(v) or v <= 0:
            continue
        if level is not None and abs(level / v - 1) > tol:
            out.append((day, symbol, round(level / v, 4)))
            level = v
        level = v if level is None else level
    return out


def write_csvs(shards: Iterable[Path], out_dir: Path, spy: Path) -> pd.DataFrame:
    """原始分片 → 每只一个 CSV；SPY 取自免费价格（SEP 不含 ETF）。已有的 CSV 不覆盖。返回拆股表。"""
    out_dir.mkdir(parents=True, exist_ok=True); meta = out_dir / "_meta"; meta.mkdir(exist_ok=True)
    splits = []
    for f in shards:
        for t, g in pl.read_parquet(f).to_pandas().groupby("ticker"):
            d = tidy(g); splits += splits_of(d)
            if not (out_dir / f"{t}.csv").exists():
                d.to_csv(out_dir / f"{t}.csv", index=False)
    if not (out_dir / "SPY.csv").exists():
        shutil.copy(spy, out_dir / "SPY.csv")
    s = pd.DataFrame(splits, columns=["date", "yf", "ratio"]).sort_values(["yf", "date"])
    s.to_csv(meta / "splits.csv", index=False)
    return s


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """两个来源的重叠日收益一致的比例。"""
    m = a[["date", "adj_close"]].merge(b[["date", "adj_close"]], on="date", suffixes=("_a", "_b")).dropna()
    d = (m["adj_close_a"].pct_change() - m["adj_close_b"].pct_change()).abs().iloc[1:]
    return {"days": len(m), "agree": float((d <= RET_TOL).mean()) if len(d) else None}


def trial_sample(cands: pl.DataFrame, today: dt.date, n: int = 50, seed: int = 0) -> list[str]:
    """n 只退市股、n 只在市股。"""
    gone = pl.col("end") < today - dt.timedelta(days=30)
    return sorted(t for d in (cands.filter(gone), cands.filter(~gone)) for t in d["ticker"].sample(min(n, len(d)), seed=seed))


def report_md(cands: pl.DataFrame, vendor: Path, free: Path, sample: list[str], today: dt.date) -> str:
    rows, gone = [], cands.filter(pl.col("end") < today - dt.timedelta(days=30))
    for t in sample:
        f = vendor / f"{t}.csv"
        if not f.exists():
            rows.append((t, "", "", 0, None, None)); continue
        d = pd.read_csv(f)
        c = compare(d, pd.read_csv(free / f"{t}.csv")) if (free / f"{t}.csv").exists() else {"days": 0, "agree": None}
        rows.append((t, d["date"].iloc[0], d["date"].iloc[-1], len(d), float(d["close_unadj"].iloc[-1]), c["agree"]))
    known = [r[5] for r in rows if r[5] is not None]
    bad = [r for r in rows if r[5] is not None and r[5] < MIN_AGREE]
    md = ["# 付费价格核对", "", f"- 候选普通股 {len(cands)} 只，其中退市 {len(gone)} 只", f"- 核对 {len(sample)} 只，缺价格 {sum(r[3] == 0 for r in rows)} 只",
          f"- 与 yfinance 有重叠的 {len(known)} 只，重叠日收益一致（相差不超过 {RET_TOL:.1%}）的比例低于 {MIN_AGREE:.0%} 的 {len(bad)} 只", "",
          "| 代码 | 首日 | 末日 | 天数 | 最后实际收盘价 | 与 yfinance 一致 |", "| --- | --- | --- | ---: | ---: | ---: |"]
    show = bad + [r for r in rows if r not in bad][:120]
    return "\n".join(md + [f"| {t} | {a} | {b} | {n} | {'' if p is None else f'{p:.2f}'} | {'' if g is None else f'{g:.1%}'} |" for t, a, b, n, p, g in show]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["tickers", "trial", "prices", "compare"])
    step, paths = ap.parse_args().step, load_paths()
    if paths["dataset"] != r2c.SMID:
        raise SystemExit(f"use DATASET={r2c.SMID}")
    raw, out, cand_file = Path(paths["round2"]["vendor_raw"]), Path(paths["raw"]["prices_csv"]), Path(paths["round2"]["candidates"])
    free, today = Path(load_paths(r2c.SMID_FREE)["raw"]["prices_csv"]), dt.datetime.now(dt.timezone.utc).date()
    raw.mkdir(parents=True, exist_ok=True)
    if step == "tickers":
        from filings.edgar_client import EdgarClient
        from filings.submissions import open_reader
        t = fetch_table(http_get(), "TICKERS", table="SEP"); t.write_parquet(raw / "tickers.parquet")
        c = to_candidates(t, open_reader(EdgarClient(), Path(paths["raw"]["edgar"]))); write(c, CANDIDATES, cand_file)
        print(f"{len(c)} candidate stocks, {c.filter(pl.col('end') < today - dt.timedelta(days=30)).height} delisted"); return
    cands = pl.read_parquet(cand_file)
    sample = trial_sample(cands, today)
    if step in ("trial", "prices"):
        get, todo = http_get(), sample if step == "trial" else cands["ticker"].to_list()
        for i in range(0, len(todo), BATCH):
            f = raw / f"{step}-{i // BATCH:05d}.parquet"
            if f.exists():
                continue
            d = fetch_table(get, "SEP", ticker=",".join(todo[i:i + BATCH]), **{"date.gte": paths["sample"]["prices_start"]})
            tmp = f.with_suffix(".tmp"); d.write_parquet(tmp); tmp.replace(f)
            print(f"{step} {min(i + BATCH, len(todo))}/{len(todo)}: {len(d):,} rows", flush=True)
        dst = out if step == "prices" else raw / "trial_csv"
        print(f"{len(write_csvs(sorted(raw.glob(f'{step}-*.parquet')), dst, free / 'SPY.csv'))} splits")
        out = dst
    md = report_md(cands, out, free, sample if step != "compare" else sorted(cands["ticker"]), today)
    res = ROOT / paths["round2"]["results"]; res.mkdir(parents=True, exist_ok=True)
    (res / ("prices_vendor_trial.md" if step == "trial" else "prices_vendor.md")).write_text(md, encoding="utf-8")
    print("\n".join(md.splitlines()[:5]))


if __name__ == "__main__":
    main()
