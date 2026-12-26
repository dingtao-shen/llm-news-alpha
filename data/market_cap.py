"""近似历史市值。

- 股数：SEC companyfacts `dei:EntityCommonStockSharesOutstanding`（10-K/10-Q 封面披露），记录 (end=股数截止日, filed=公开日, val)。
  按 **filed** 日期生效（避免前视），取每个交易日前最近一次披露。多类别股票同一文件里按类别分别披露，求和为公司总股数（两类的价格接近，
  市值 ≈ 总股数 × 本类价格，用于规模分组足够）；与中位数相差 SCALE_TOL 倍以上的披露视为量级错误剔除。
- 拆股一致性：披露股数反映申报日之前的全部拆股，而价格是 Yahoo 的拆股调整价（今日口径）。用 yfinance 的拆股事件把股数换算到今日口径：
  shares_today = val × Π(ratio of splits after filed)；mcap(d) = shares_today × close_adj(d)。
- ticker → CIK：读 paths.cik_map（先跑 make cik-map）。同一代码在不同时期对应不同 CIK 时，每家公司的披露只用在它自己的那一段。
- 代理：所有股票都算 adv20 = 20 日平均（close × volume），作为规模代理；报告中注明用哪一个。
- 输出：paths.market_cap（datetime, instrument, shares, mcap, adv20, size_source）与 results/prices/market_cap_coverage.md。
- SEC 请求走 filings/edgar_client.py 的共享客户端；JSON 缓存到 paths.sec_dir/companyfacts/，已有的跳过。
  拆股事件按价格的截止日缓存：价格整段重下之后必须重取，否则两边的复权基准不一致。
运行：make market-cap
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from common import ROOT, load_paths
from data.download_prices import load_aliases, price_range, price_spans, to_yf
from filings.edgar_client import COMPANY_FACTS, SecClient, default_client


def fetch_facts(client: SecClient, cik: int, cache: Path) -> dict | None:
    """companyfacts；SEC 没有这家公司的 XBRL 数据（404）时返回 None，其他失败由客户端抛出。"""
    raw = client.get(COMPANY_FACTS.format(cik=cik), cache=cache / f"CIK{cik:010d}.json")
    return None if raw is None else json.loads(raw)


def cik_windows(cik_map: pl.DataFrame) -> dict[str, list[tuple[int, pd.Timestamp, pd.Timestamp]]]:
    """每只代码的 (cik, 披露起, 披露止)：按时间先后，第一家公司向前不限、最后一家向后不限，换公司的那天切开。"""
    out: dict[str, list[tuple[int, pd.Timestamp, pd.Timestamp]]] = {}
    rows = cik_map.filter(pl.col("cik").is_not_null()).sort("ticker", "start").select("ticker", "start", "cik").iter_rows()
    for ticker, start, cik in rows:
        w = out.setdefault(ticker, [])
        if w and w[-1][0] == cik:
            continue
        if w:
            w[-1] = (w[-1][0], w[-1][1], pd.Timestamp(start - dt.timedelta(days=1)))
        w.append((cik, pd.Timestamp(start) if w else pd.Timestamp.min, pd.Timestamp.max))
    return out


SCALE_TOL = 8.0    # 与该公司（今日口径）股数中位数相差 8 倍以上的披露视为错误（PKG 有几期按千股填报；GOOG 有几期被重复乘了 20:1 拆股）
# companyfacts 只含非维度事实：多类别公司按类别披露的 dei 股数常常缺失或只剩零碎记录（GOOGL 没有、FOXA 只有 1 条、BRK 只有 2010–2011），
# 依次回退到合并口径的 us-gaap 元素。
SHARE_ELEMENTS = [("dei", "EntityCommonStockSharesOutstanding", "sum"),          # 封面披露；多类别时同一文件内各类求和
                  ("us-gaap", "CommonStockSharesOutstanding", "max"),            # 资产负债表
                  ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", "max"),
                  ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "max")]
MIN_RECORDS = 4
# 披露口径与价格口径不一致的特例：伯克希尔按 A 类等价股披露，B 股 = 1/1500 A 股
SHARE_MULTIPLIER = {"BRK.B": 1500.0, "BRK.A": 1.0}


def _records(facts: dict, taxonomy: str, element: str, agg: str) -> pd.DataFrame:
    try:
        recs = facts["facts"][taxonomy][element]["units"]["shares"]
    except KeyError:
        return pd.DataFrame(columns=["end", "filed", "val"])
    df = pd.DataFrame(recs)
    if "form" in df:
        df = df[df["form"].isin(["10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F"])]
    df = df[["end", "filed", "val"]].dropna()
    df["end"] = pd.to_datetime(df["end"]); df["filed"] = pd.to_datetime(df["filed"])
    df = df[df["val"] > 0].drop_duplicates(["end", "filed", "val"])
    df = df.groupby(["end", "filed"], as_index=False)["val"].agg(agg)
    return df.sort_values(["filed", "end"]).drop_duplicates("end", keep="first").reset_index(drop=True)


def shares_records(facts: dict, min_records: int = MIN_RECORDS) -> tuple[pd.DataFrame, str | None]:
    """按 SHARE_ELEMENTS 顺序取第一个 2014 年起记录数 >= min_records 的元素。返回 (记录, 元素名)。"""
    for tax, el, agg in SHARE_ELEMENTS:
        df = _records(facts, tax, el, agg)
        if (df["end"] >= "2014-01-01").sum() >= min_records:
            return df, f"{tax}:{el}"
    return pd.DataFrame(columns=["end", "filed", "val"]), None


def drop_scale_errors(rec: pd.DataFrame, scale_tol: float = SCALE_TOL) -> pd.DataFrame:
    """在换算到今日口径之后再剔除量级错误（否则拆股前后的正常差异会被误判）。"""
    if rec.empty:
        return rec
    med = rec["val_today"].median()
    return rec[(rec["val_today"] <= med * scale_tol) & (rec["val_today"] >= med / scale_tol)].reset_index(drop=True)


def fetch_splits(yf_symbols: list[str], start: str, end: str, batch: int = 50, retries: int = 3) -> pd.DataFrame:
    """yfinance 拆股事件 (date, yf_symbol, ratio)。整批取不到时重试，仍失败就报错：漏掉拆股会让市值差几倍。"""
    import yfinance as yf
    out = []
    for i in range(0, len(yf_symbols), batch):
        chunk = yf_symbols[i:i + batch]
        for k in range(retries):
            raw = yf.download(chunk, start=start, end=end, actions=True, auto_adjust=False, group_by="ticker", threads=False, progress=False)
            if raw is not None and not raw.empty:
                break
            time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"splits: Yahoo returned nothing for batch {i // batch + 1} ({chunk[0]} … {chunk[-1]})")
        for s in chunk:
            try:
                col = raw[s]["Stock Splits"] if isinstance(raw.columns, pd.MultiIndex) else raw["Stock Splits"]
            except KeyError:
                continue
            col = col.dropna(); col = col[col > 0]
            out.extend({"date": pd.Timestamp(d).tz_localize(None).normalize(), "yf": s, "ratio": float(v)} for d, v in col.items())
        time.sleep(1.0)
    return pd.DataFrame(out, columns=["date", "yf", "ratio"])


def shares_today_basis(rec: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """把每条披露的股数按 **filed 之后**的拆股换算到今日口径。
    用 filed 而不是 end：封面股数本来就是接近申报日的数字，资产负债表股数也会对申报前发生的拆股做追溯重述
    （GOOG 2022-06-30 期末股数在 7 月 27 日的 10-Q 里已按 20:1 拆股后口径列报，若按 end 再乘 20 就会多算 20 倍）。"""
    rec = rec.copy()
    if splits.empty:
        rec["val_today"] = rec["val"]; return rec
    rec["val_today"] = [v * float(np.prod(splits.loc[splits["date"] > f, "ratio"])) for f, v in zip(rec["filed"], rec["val"])]
    return rec


def ticker_shares(ticker: str, windows: list[tuple[int, pd.Timestamp, pd.Timestamp]], facts: dict[int, dict | None],
                  splits: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """一只代码的股数披露（今日口径）与所用元素。先按公司分段处理再拼接：两家公司的股数量级可以差很多，不能放在一起剔除离群值。"""
    parts, elements = [], []
    for cik, lo, hi in windows:
        if not facts.get(cik):
            continue
        rec, element = shares_records(facts[cik])
        rec = rec[(rec["filed"] >= lo) & (rec["filed"] <= hi)]
        if rec.empty:
            continue
        rec = shares_today_basis(rec, splits)
        rec["val_today"] = rec["val_today"] * SHARE_MULTIPLIER.get(ticker, 1.0)
        parts.append(drop_scale_errors(rec)); elements.append(element)
    if not parts:
        return pd.DataFrame(columns=["end", "filed", "val", "val_today"]), None
    return pd.concat(parts, ignore_index=True), " | ".join(dict.fromkeys(elements))


def daily_market_cap(prices: pd.DataFrame, rec: pd.DataFrame | None) -> pd.DataFrame:
    """prices: date, close, volume（升序）。返回 date, shares, mcap, adv20。股数按 filed 生效（as-of）。"""
    p = prices.copy()
    p["adv20"] = (p["close"] * p["volume"]).rolling(20, min_periods=10).mean()
    if rec is None or rec.empty:
        p["shares"] = np.nan; p["mcap"] = np.nan
        return p[["date", "shares", "mcap", "adv20"]]
    r = rec.sort_values("filed")[["filed", "val_today"]].rename(columns={"filed": "date", "val_today": "shares"})
    p = pd.merge_asof(p.sort_values("date"), r, on="date", direction="backward")
    p["mcap"] = p["shares"] * p["close"]
    return p[["date", "shares", "mcap", "adv20"]]


def run(client: SecClient, prices_dir: Path, cik_map: Path, sec_dir: Path, outp: Path, res: Path, start: str, only: set[str] | None = None,
        aliases: dict[str, str] | None = None) -> pd.DataFrame:
    """aliases：默认用标普 500 的历史代码表；第二轮的中小盘传空表。价格目录自带 _meta/splits.csv（付费价格）时用它，不查 yfinance。"""
    if not cik_map.exists():
        raise FileNotFoundError(f"{cik_map} is missing; run `make cik-map` first")
    spans = price_spans(prices_dir)
    tickers = sorted(t for t in spans if t != "SPY" and (only is None or t in only))
    windows = cik_windows(pl.read_parquet(cik_map))
    print(f"{len(tickers)} tickers with prices; CIK found for {sum(t in windows for t in tickers)}", flush=True)

    cache = sec_dir / "companyfacts"; cache.mkdir(parents=True, exist_ok=True)
    t0, facts = time.time(), {}
    ciks = sorted({w[0] for t in tickers for w in windows.get(t, [])})
    for i, cik in enumerate(ciks):
        facts[cik] = fetch_facts(client, cik, cache)
        if (i + 1) % 100 == 0:
            print(f"  facts {i + 1}/{len(ciks)} ({time.time() - t0:.0f}s)", flush=True)
    no_facts = [c for c in ciks if facts[c] is None]
    print(f"companyfacts for {len(ciks) - len(no_facts)}/{len(ciks)} CIKs ({time.time() - t0:.0f}s)", flush=True)

    aliases = load_aliases() if aliases is None else aliases
    last_day = max(b for _, b in spans.values())
    sp_file = sec_dir / f"splits_yfinance_{last_day}.csv"
    if (own := prices_dir / "_meta" / "splits.csv").exists():
        splits = pd.read_csv(own, parse_dates=["date"])
    elif sp_file.exists():
        splits = pd.read_csv(sp_file, parse_dates=["date"])
    else:
        splits = fetch_splits(sorted({to_yf(t, aliases) for t in tickers if t in windows}), "2000-01-01", (last_day + dt.timedelta(days=1)).isoformat())
        if only is None:                           # 试跑只取了几只，不能留作全集的缓存
            splits.to_csv(sp_file, index=False)
    print(f"splits: {len(splits)} events for {splits['yf'].nunique() if len(splits) else 0} symbols", flush=True)

    frames, cov = [], []
    for t in tickers:
        px = pd.read_csv(prices_dir / f"{t}.csv", usecols=["date", "close", "volume"], parse_dates=["date"]).sort_values("date")
        rec, element = ticker_shares(t, windows.get(t, []), facts, splits[splits["yf"] == to_yf(t, aliases)])
        d = daily_market_cap(px, rec if len(rec) else None)
        d.insert(1, "instrument", t)
        d["size_source"] = np.where(d["mcap"].notna(), "sec_shares_x_close", "adv20_proxy")
        frames.append(d)
        cov.append({"ticker": t, "has_cik": t in windows, "element": element, "n_share_records": len(rec),
                    "mcap_days": int(d["mcap"].notna().sum()), "days": len(d)})
    out = pd.concat(frames)
    out = out[out["date"] >= start]
    outp.parent.mkdir(parents=True, exist_ok=True)
    pl.from_pandas(out.rename(columns={"date": "datetime"})).with_columns(pl.col("datetime").cast(pl.Date)).sort("datetime", "instrument").write_parquet(outp, compression="zstd")
    cv = pd.DataFrame(cov)
    res.mkdir(parents=True, exist_ok=True)
    cv.to_csv(res / "market_cap_coverage.csv", index=False)
    md = ["# 近似历史市值覆盖", "",
          f"- 有价格的股票 {len(tickers)} 只：有 CIK {int(cv.has_cik.sum())}，有股数披露 {int((cv.n_share_records > 0).sum())}，"
          f"有市值的股票-日 {out['mcap'].notna().mean():.1%}（其余用 adv20 代理）",
          f"- 拆股事件 {len(splits)} 个（yfinance），用于把披露股数换算到今日口径", f"- 输出 `{outp}`", "",
          "| 年 | 股票-日 | 有市值 | 比例 |", "| --- | ---: | ---: | ---: |"]
    for y, g in out.groupby(out["date"].dt.year):
        md.append(f"| {y} | {len(g):,} | {int(g['mcap'].notna().sum()):,} | {g['mcap'].notna().mean():.1%} |")
    md += ["", "股数来源元素分布：" + json.dumps(cv["element"].fillna("none").value_counts().to_dict(), ensure_ascii=False),
           "", "缺市值的股票（无 CIK，多为退市公司）：" + ", ".join(cv[~cv.has_cik].ticker.tolist()),
           "", "有 CIK 但没有可用股数披露：" + ", ".join(cv[cv.has_cik & (cv.n_share_records == 0)].ticker.tolist()),
           "", "SEC 没有 companyfacts 的 CIK：" + (", ".join(map(str, no_facts)) or "无")]
    (res / "market_cap_coverage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:8]))
    return cv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=None, help="试跑：逗号分隔")
    ap.add_argument("--out", default=None, help="试跑：市值表与报告写到这个目录（SEC 缓存仍用 paths.yaml 的目录）")
    args = ap.parse_args()
    paths = load_paths()
    trial = Path(args.out) if args.out else None
    run(default_client(), Path(paths["raw"]["prices_csv"]), Path(paths["cik_map"]), Path(paths["sec_dir"]),
        trial / "market_cap.parquet" if trial else Path(paths["market_cap"]), trial or ROOT / paths["results"] / "prices",
        price_range(paths)[0], set(args.tickers.split(",")) if args.tickers else None)


if __name__ == "__main__":
    main()
