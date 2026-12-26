"""中小盘股票池（docs/plan.md 16.2 节）。免费版与付费版来源不同，从候选表（paths.round2.candidates）往后完全相同：

  candidates   免费版：SEC 现用代码表 → 候选股票。付费版的候选表由 data/prices_vendor.py 写
  prices       免费版：yfinance。只有存活到今天的公司，所以这一套数据不能算公告后收益（paths.survivor_only）
  market-cap   SEC 披露的历史股数 × 收盘价
  pool         逐季度筛选 → quarters.parquet、membership.parquet、cik_map.parquet 和报告

候选表每行一只股票：ticker（BRK.B 写法）、cik、name、sic、exchange、start、end、filed_8k（该公司全部 8-K 的申报日）。
普通股的判断（免费版没有现成字段）：代码不带权证、单位、优先股、权利的后缀；剔除商品信托（SIC 6221，它们的份额不是普通股）。

每个日历季度第一天之前的最后一个交易日，用当时已知的信息判断，季度内不变：
  市值 ≥ 3 亿美元、当时的实际股价 ≥ 5 美元、20 日平均成交额 ≥ 200 万美元；过去一年交过 8-K（外国公司交 6-K，不会有财报 8-K）；
  季度第一天不在标普 500 里；同一家公司只留成交额最大的一只。
membership.parquet 是在池季度连成的区间，下游（edgar8k、events）照常读它；所以这个数据集里 events 的 in_sp500 表示“在这个股票池里”。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from common.industry import industry
from data.panel import Panel, load_panel, row_before
from data.quarters import COMPANIES, DAY, QUARTERS, daily_stats, load_splits, next_quarter, quarter_rows, quarter_starts, write
from filings.submissions import Read, company_history

EXCHANGE_TABLE = "https://www.sec.gov/files/company_tickers_exchange.json"
EXCHANGES = {"NYSE", "Nasdaq", "NYSE American"}
CANDIDATES = {"ticker": pl.Utf8, "cik": pl.Int64, "name": pl.Utf8, "sic": pl.Int64, "exchange": pl.Utf8, "start": pl.Date, "end": pl.Date, "filed_8k": pl.List(pl.Date)}
NOT_COMMON_SIC = (r2c.SHELL_SIC, 6221)
EVER, FAR = dt.date(1990, 1, 1), dt.date(2100, 1, 1)
RECENT = dt.timedelta(days=365)
FLOAT_RANGE = (0.02, 3.0)                 # 公众持股市值 ÷ 我们算的市值：超出这个范围多半是价格或股数对错了公司


# ---------------------------------------------------------------- 候选
def parse_exchange_table(raw: bytes) -> pl.DataFrame:
    t = json.loads(raw)
    return pl.DataFrame(t["data"], schema=t["fields"], orient="row").select(pl.col("ticker").str.to_uppercase(), pl.col("cik").cast(pl.Int64), "name", "exchange").drop_nulls("ticker")


def common_stock(ticker: str, siblings: set[str]) -> bool:
    """按代码判断是不是普通股。SEC 的写法：BRK-B 是股票类别，BAC-PL 优先股，XYZ-WT 权证，XYZ-UN 单位；
    纳斯达克把后缀直接接在四位代码后面（XYZWW、XYZWU），只有同一家公司另有那只四位代码时才当后缀看。siblings：同一家公司的全部代码。"""
    base, dash, suffix = ticker.partition("-")
    if dash:
        return re.fullmatch(r"[A-HJK]", suffix) is not None
    return not (len(base) == 5 and base[:4] in siblings and base[4] not in "ABK")


def candidates(table: pl.DataFrame, read: Read) -> pl.DataFrame:
    siblings: dict[int, set[str]] = {}
    for t, c in table.select("ticker", "cik").iter_rows():
        siblings.setdefault(c, set()).add(t)
    keep = [(t, c, x) for t, c, x in table.select("ticker", "cik", "exchange").iter_rows() if x in EXCHANGES and common_stock(t, siblings[c])]
    info: dict[int, tuple[str, int | None, list[dt.date]] | None] = {}
    for c in sorted({c for _, c, _ in keep}):
        head, hist = company_history(read, c)
        if head is None:
            info[c] = None; continue
        sic = int(head["sic"]) if str(head.get("sic") or "").isdigit() else None
        info[c] = head["name"], sic, sorted(set(hist.filter(pl.col("form") == "8-K")["filing_date"].drop_nulls()))
    rows = [(t.replace("-", "."), c, info[c][0], info[c][1], x, EVER, FAR, info[c][2]) for t, c, x in keep if info[c] and info[c][1] not in NOT_COMMON_SIC and info[c][2]]
    return pl.DataFrame(rows, schema=CANDIDATES, orient="row").unique("ticker", keep="first", maintain_order=True).sort("ticker")


# ---------------------------------------------------------------- 逐季度筛选
def sp500_ciks(cik_map: pl.DataFrame, day: dt.date) -> set[int]:
    return set(cik_map.filter((pl.col("start") <= day) & (pl.col("end") >= day))["cik"].drop_nulls())


def pool(cands: pl.DataFrame, panel: Panel, stats: dict[str, np.ndarray], sp500: pl.DataFrame, starts: list[dt.date]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """返回 (季度表, 逐季度的筛选漏斗)。"""
    col = panel.index
    c = [(t, k, np.array(f, dtype="datetime64[D]")) for t, k, f in cands.select("ticker", "cik", "filed_8k").iter_rows() if t in col]
    j = np.array([col[t] for t, _, _ in c], dtype=int)
    sic = dict(cands.select("cik", "sic").iter_rows())
    frames, funnel = [], []
    for q in starts:
        i, index = row_before(panel.days, q), sp500_ciks(sp500, q)
        as_of = panel.days[i]
        price, mcap, adv = (stats[k][i, j] for k in ("price", "mcap", "adv20"))
        filer = np.array([((f <= as_of) & (f > as_of - np.timedelta64(RECENT.days, "D"))).any() for _, _, f in c], dtype=bool)
        steps = {"有价格": np.isfinite(price), "过去一年交过 8-K": filer, "不在标普 500": np.array([k not in index for _, k, _ in c], dtype=bool), "股价": price >= r2c.MIN_PRICE,
                 "市值": mcap >= r2c.MIN_MCAP, "成交额": adv >= r2c.MIN_ADV}
        ok, row = np.ones(len(c), dtype=bool), {"quarter": q, "候选": len(c)}
        for name, s in steps.items():
            ok &= s; row[name] = int(ok.sum())
        best: dict[int, int] = {}
        for n in np.flatnonzero(ok):
            k = c[n][1]
            if k not in best or (adv[n], c[best[k]][0]) > (adv[best[k]], c[n][0]):          # 成交额相同时取代码靠前的，结果不依赖顺序
                best[k] = n
        row["每家公司一只"] = len(best)
        frames.append(quarter_rows(q, [(c[n][0], c[n][1], True) for n in sorted(best.values(), key=lambda n: c[n][0])], stats, panel, sic)); funnel.append(row)
    return pl.concat(frames), pl.DataFrame(funnel)


def intervals(quarters: pl.DataFrame, cands: pl.DataFrame) -> pl.DataFrame:
    """在池季度连成区间，格式同 data/cik_map.py 的输出。"""
    names, out = dict(cands.select("ticker", "name").iter_rows()), []
    for (t, k), g in quarters.sort("ticker", "quarter").group_by(["ticker", "cik"], maintain_order=True):
        run: list[dt.date] = []
        for q in g["quarter"]:
            if run and next_quarter(run[-1]) != q:
                out.append((t, run[0], next_quarter(run[-1]) - DAY, k)); run = []
            run.append(q)
        out.append((t, run[0], next_quarter(run[-1]) - DAY, k))
    df = pl.DataFrame(out, schema={"ticker": pl.Utf8, "start": pl.Date, "end": pl.Date, "cik": pl.Int64}, orient="row")
    return df.with_columns(pl.col("ticker").replace_strict(names, default=None, return_dtype=pl.Utf8).alias("name"), pl.lit("universe_smid").alias("source"), pl.lit("").alias("issues")).sort("ticker", "start")


# ---------------------------------------------------------------- 归属核对
def float_check(facts: dict, days: np.ndarray, mcap: np.ndarray) -> list[tuple[dt.date, float]]:
    """10-K 封面的公众持股市值（dei:EntityPublicFloat）÷ 当天我们算的市值，返回超出 FLOAT_RANGE 的 (日期, 比值)。与价格来源无关，能查出价格属于别家公司的情况。"""
    try:
        recs = facts["facts"]["dei"]["EntityPublicFloat"]["units"]["USD"]
    except KeyError:
        return []
    out = {}
    for r in recs:
        day = np.datetime64(r["end"], "D"); i = int(np.searchsorted(days, day, side="right")) - 1
        if i >= 0 and day - days[i] <= np.timedelta64(7, "D") and np.isfinite(mcap[i]) and mcap[i] > 0 and r["val"] > 0:
            x = r["val"] / mcap[i]
            if not FLOAT_RANGE[0] <= x <= FLOAT_RANGE[1]:
                out[day.astype(dt.date)] = round(float(x), 4)
    return sorted(out.items())


def report_md(quarters: pl.DataFrame, funnel: pl.DataFrame, doubtful: list[tuple[str, dt.date, float]], survivor_only: bool) -> str:
    n = quarters.group_by("quarter").agg(pl.len().alias("n"), pl.col("sic").is_in(r2c.BIOTECH_SIC).sum().alias("生物医药"), (pl.col("mcap").median() / 1e6).round(0).alias("市值中位数（百万美元）")).sort("quarter")
    t = funnel.join(n.drop("n"), on="quarter")
    md = ["# 中小盘股票池", "", "**只有存活到今天的公司，不能用来看公告后收益。**" if survivor_only else "含退市股。", "",
          f"- 股票 {quarters['ticker'].n_unique()} 只，公司 {quarters['cik'].n_unique()} 家；每季度家数中位数 {funnel['每家公司一只'].median():.0f}（计划估算约 2,000 家）",
          f"- 门槛：市值 ≥ {r2c.MIN_MCAP / 1e6:.0f} 百万美元、当时股价 ≥ {r2c.MIN_PRICE:.0f} 美元、20 日平均成交额 ≥ {r2c.MIN_ADV / 1e6:.0f} 百万美元", "", "各列是依次加上该条件后剩下的家数。", "",
          "| " + " | ".join(t.columns) + " |", "|" + " --- |" * len(t.columns)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in t.iter_rows()]
    md += ["", f"## 公众持股市值与我们算的市值对不上的 {len({d[0] for d in doubtful})} 只（价格或股数可能属于别家公司，逐只核对）", ""]
    return "\n".join(md + ([f"- {a}：{b}，比值 {x}" for a, b, x in doubtful] or ["无。"])) + "\n"


# ---------------------------------------------------------------- 步骤
def step_candidates(paths: dict) -> None:
    from filings.edgar_client import EdgarClient
    from filings.submissions import open_reader
    client = EdgarClient()
    raw = client.get(EXCHANGE_TABLE, cache=Path(paths["sec_dir"]) / "company_tickers_exchange.json")
    if raw is None:
        raise SystemExit("SEC company_tickers_exchange.json is missing (404)")
    df = candidates(parse_exchange_table(raw), open_reader(client, Path(paths["raw"]["edgar"])))
    write(df, CANDIDATES, Path(paths["round2"]["candidates"]))
    print(f"{len(df)} candidate stocks of {df['cik'].n_unique()} companies")


def step_prices(paths: dict) -> None:
    from data.download_prices import download, price_range
    tickers = pl.read_parquet(paths["round2"]["candidates"])["ticker"].to_list()
    download([*tickers, "SPY"], Path(paths["raw"]["prices_csv"]), *price_range(paths), own_codes=True)


def step_market_cap(paths: dict) -> None:
    from data import market_cap
    from data.download_prices import price_range
    from filings.edgar_client import default_client
    market_cap.run(default_client(), Path(paths["raw"]["prices_csv"]), Path(paths["round2"]["candidates"]), Path(paths["sec_dir"]), Path(paths["market_cap"]), ROOT / paths["results"] / "prices",
                   price_range(paths)[0], aliases={})


def step_pool(paths: dict) -> None:
    prices, sec = Path(paths["raw"]["prices_csv"]), Path(paths["sec_dir"])
    cands = pl.read_parquet(paths["round2"]["candidates"])
    panel = load_panel(prices, [t for t in cands["ticker"] if (prices / f"{t}.csv").exists()], ("close", "adj_close"))
    stats = daily_stats(panel, pl.read_parquet(paths["market_cap"]), load_splits(prices, sec), [t.replace(".", "-") for t in panel.tickers])
    table, funnel = pool(cands, panel, stats, pl.read_parquet(load_paths(r2c.SP500)["cik_map"]), quarter_starts(panel.days))
    iv = intervals(table, cands)
    used, col, doubtful = cands.filter(pl.col("ticker").is_in(iv["ticker"].unique().to_list())), panel.index, []
    for t, k in used.select("ticker", "cik").iter_rows():
        f = sec / "companyfacts" / f"CIK{k:010d}.json"
        if f.exists():
            doubtful += [(t, d, x) for d, x in float_check(json.loads(f.read_bytes()), panel.days, stats["mcap"][:, col[t]])]
    comp = used.unique("cik", keep="first", maintain_order=True).select("cik", "name", "sic", pl.col("sic").map_elements(industry, return_dtype=pl.Utf8, skip_nulls=False).alias("industry"))
    write(table, QUARTERS, Path(paths["round2"]["quarters"])); write(comp, COMPANIES, Path(paths["round2"]["companies"]))
    for df, out in ((iv, Path(paths["cik_map"])), (iv.select("ticker", "start", "end"), Path(paths["raw"]["membership"]))):
        write(df, {c: df.schema[c] for c in df.columns}, out)
    res = ROOT / paths["results"]; res.mkdir(parents=True, exist_ok=True)
    (res / "universe.md").write_text(report_md(table, funnel, doubtful, paths["survivor_only"]), encoding="utf-8")
    print(funnel.tail(4)); print(f"wrote {res / 'universe.md'}")


STEPS = {"candidates": step_candidates, "prices": step_prices, "market-cap": step_market_cap, "pool": step_pool}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="+", choices=list(STEPS), help="可以给几步，依次执行")
    todo, paths = ap.parse_args().step, load_paths()
    if paths["dataset"] not in (r2c.SMID_FREE, r2c.SMID) and not paths["dataset"].endswith("_e2e_r2"):
        raise SystemExit(f"DATASET={paths['dataset']} is not a small-cap dataset; use DATASET={r2c.SMID_FREE} or {r2c.SMID}")
    if {"candidates", "prices"} & set(todo) and not paths["survivor_only"]:
        raise SystemExit("this dataset takes its candidates and prices from the vendor; run data.prices_vendor")
    for step in todo:
        STEPS[step](paths)


if __name__ == "__main__":
    main()
