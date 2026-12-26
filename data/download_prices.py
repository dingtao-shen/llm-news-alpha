"""yfinance 日频 OHLCV 下载到 CSV 缓存（paths.raw.prices_csv，每只一个文件），供 Qlib dump_bin 使用。

- 股票池：成分股区间表（paths.raw.membership）的全集 + SPY（基准）。
- 代码：成分股表的点号记法换成 yfinance 的连字符（BRK.B -> BRK-B）；data/ticker_aliases.yaml 里的历史代码用现用代码取全部历史，
  文件仍按成分股表的代码命名（FB.csv 与 META.csv 内容相同，各自的在池区间由 instruments/sp500.txt 决定）。
- 下载：每批 BATCH 只，批间 sleep，auto_adjust=False 拿到未复权价与 Adj Close；每批下载完立刻写 CSV；
  整批里失败的单只再重试 RETRIES 次（Yahoo 对已退市/改名的代码直接返回"possibly delisted"，重试无用，默认只重试 1 次）。
- Yahoo 的 Close 已按拆股调整，Adj Close 再按分红调整，所以 factor 只含分红调整（与 Qlib 官方 Yahoo collector 的口径相同）。
- 残片不要：落在该代码成分股区间附近的行少于 MIN_ROWS 的按失败处理。退市后 Yahoo 可能只剩一两行，或者代码已经归了别的公司；
  存下来会让 fill_prices_archive 以为已有价格而不去补。
- 归属：data/price_valid_from.yaml 里的代码，早于指定日期的行属于另一家公司，删掉。
- 时间范围：paths.sample 的 prices_start（Alpha158 需要约 60 个交易日回看）到 prices_end（不含；默认当天，UTC）。
- 断点续跑：默认跳过已有的 CSV。
- 整段重下（--refresh）：在市股票从头到尾重下一遍，让同一只股票的复权基准一致、延长到最新。先全部下到暂存目录 _refresh/<end>/（可断点续跑），
  逐只核对后再替换：新序列的起止要覆盖旧文件，重叠日的收益要与旧文件一致（防止代码已被别的公司占用）。
  核对不过的保留旧文件，新文件留在暂存目录，原因写进 _meta/refresh_<end>.json。**会覆盖已有文件，卷上使用前先问用户。**
  这个核对的前提是旧文件属于对的公司。查明旧文件本身就是别家公司的（实例：PARA、BBT），先在 ticker_aliases.yaml 写对代码，
  再用 --refresh --tickers PARA,BBT --replace 跳过新旧比较直接替换。
- 字段：date, symbol, open, high, low, close, volume, adj_close, factor = adj_close / close（Qlib 的复权因子）。
- 产出：_meta/manifest.json、_meta/failed.csv；全集下载后按成分股区间写覆盖率报告 results/prices/price_coverage.md。
  报告列出在池期间日成交额中位数低于 MIN_DOLLAR_VOLUME 的股票：标普 500 成分股不会这么冷清，多半是代码归了别的公司。

试跑：python -m data.download_prices --tickers AAPL,BRK.B,FB,SPY --out /tmp/prices
全量：make prices
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml

from common import ROOT, load_paths

LOOKBACK_DAYS, LABEL_DAYS = 120, 100      # 成分股区间前后各留多少个日历日的价格：特征回看；drift_2_60 要用到之后第 60 个交易日
MIN_ROWS = 20
MIN_DOLLAR_VOLUME = 1e7                   # 只用来提示价格归属可疑，不删数据
Intervals = dict[str, list[tuple[str, str]]]      # ticker -> [(start, end)]，ISO 日期
BATCH, SLEEP, RETRIES = 25, 1.5, 1
FIELDS = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]


def load_aliases() -> dict[str, str]:
    return yaml.safe_load((ROOT / "data" / "ticker_aliases.yaml").read_text())["yfinance"] or {}


def to_yf(ticker: str, aliases: dict[str, str]) -> str:
    return aliases.get(ticker, ticker).replace(".", "-")


def load_valid_from() -> dict[str, str]:
    d = yaml.safe_load((ROOT / "data" / "price_valid_from.yaml").read_text(encoding="utf-8")) or {}
    return {t: str(v["from"]) for t, v in d.items()}


def price_range(paths: dict) -> tuple[str, str]:
    """(start, end)，end 不含。默认到当天（UTC）：最后一行是前一个交易日，不会混进盘中的半截数据。"""
    s = paths["sample"]
    return s["prices_start"], s["prices_end"] or dt.datetime.now(dt.timezone.utc).date().isoformat()


def load_intervals(membership: Path) -> Intervals:
    import polars as pl
    out: Intervals = {}
    for t, a, b in pl.read_parquet(membership).sort("ticker", "start").select("ticker", "start", "end").iter_rows():
        out.setdefault(t, []).append((a.isoformat(), b.isoformat()))
    return out


def restrict_to_intervals(df: pd.DataFrame, intervals: list[tuple[str, str]],
                          lookback_days: int = LOOKBACK_DAYS, label_days: int = LABEL_DAYS) -> pd.DataFrame:
    """只保留落在任一成分股区间 [start - lookback, end + label] 内的行（防止同代码的其他公司数据混入）。"""
    d = pd.to_datetime(df["date"])
    keep = pd.Series(False, index=df.index)
    for s, e in intervals:
        lo, hi = pd.Timestamp(s) - dt.timedelta(days=lookback_days), pd.Timestamp(e) + dt.timedelta(days=label_days)
        keep |= (d >= lo) & (d <= hi)
    return df[keep].reset_index(drop=True)


def usable(df: pd.DataFrame, intervals: list[tuple[str, str]] | None, min_rows: int = MIN_ROWS) -> bool:
    """成分股区间附近至少有 min_rows 行；没有区间信息的代码（SPY、试跑）不检查。"""
    return intervals is None or len(restrict_to_intervals(df, intervals)) >= min_rows


def tidy(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """yfinance 单只的 OHLCV 表 -> 规范列；去掉全空行，日期升序。"""
    df = df.copy()
    df.columns = [c if isinstance(c, str) else c[-1] for c in df.columns]
    df = df[FIELDS].dropna(how="all")
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume", "Adj Close": "adj_close"})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.insert(0, "date", df.index.strftime("%Y-%m-%d"))
    df.insert(1, "symbol", symbol)
    df["factor"] = df["adj_close"] / df["close"]
    return df.reset_index(drop=True)


def fetch_batch(yf_syms: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download(yf_syms, start=start, end=end, auto_adjust=False, actions=False, group_by="ticker",
                      threads=False, progress=False)
    out = {}
    if raw is None or raw.empty:
        return out
    for s in yf_syms:
        try:
            sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        if isinstance(sub, pd.DataFrame) and not sub.dropna(how="all").empty:
            out[s] = sub
    return out


def download(tickers: list[str], out_dir: Path, start: str, end: str, batch: int = BATCH, sleep: float = SLEEP,
             retries: int = RETRIES, intervals: Intervals | None = None, own_codes: bool = False) -> dict:
    """下载缺少的 CSV。intervals 给出时，残片按失败处理。
    own_codes：代码都是 SEC 现用代码（第二轮的中小盘），不套用标普 500 历史代码的别名和起始日，否则会取到别家公司。"""
    aliases, valid_from, intervals = ({}, {}, intervals or {}) if own_codes else (load_aliases(), load_valid_from(), intervals or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tickers if not ((out_dir / f"{t}.csv").exists() and (out_dir / f"{t}.csv").stat().st_size > 100)]
    print(f"{len(tickers)} tickers, {len(tickers) - len(todo)} cached, {len(todo)} to download", flush=True)
    yf_to_tickers: dict[str, list[str]] = {}
    for t in todo:
        yf_to_tickers.setdefault(to_yf(t, aliases), []).append(t)
    syms = sorted(yf_to_tickers)
    rows: dict[str, dict] = {}

    rejected: dict[str, int] = {}

    def save(s: str, raw: pd.DataFrame) -> None:
        for t in yf_to_tickers[s]:
            df = tidy(raw, t)
            if t in valid_from:
                df = df[df["date"] >= valid_from[t]].reset_index(drop=True)
            if df.empty or not usable(df, intervals.get(t)):
                rejected[t] = len(df); continue
            df.to_csv(out_dir / f"{t}.csv", index=False)
            rows[t] = {"yf": s, "rows": len(df), "first": df["date"].iloc[0], "last": df["date"].iloc[-1]}

    got: set[str] = set()
    for i in range(0, len(syms), batch):
        chunk = syms[i:i + batch]
        try:
            for s, raw in fetch_batch(chunk, start, end).items():
                save(s, raw); got.add(s)          # 每批立刻落盘，中断不丢
        except Exception as e:  # 整批失败也不中断，留给单只重试
            print(f"batch {i // batch + 1} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
        print(f"batch {i // batch + 1}/{(len(syms) + batch - 1) // batch}: {len(got)} symbols so far", flush=True)
        time.sleep(sleep)
    missing = [s for s in syms if s not in got]
    print(f"{len(missing)} symbols missing after batches; retrying {retries}x each", flush=True)
    for s in missing:
        for k in range(retries):
            time.sleep(sleep * (2 ** k))
            try:
                r = fetch_batch([s], start, end)
            except Exception as e:
                print(f"retry {k + 1} {s}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                continue
            if s in r:
                save(s, r[s]); got.add(s)
                break
    failed = [(t, s) for s, ts in yf_to_tickers.items() if s not in got for t in ts] + [(t, to_yf(t, aliases)) for t in sorted(rejected)]
    manifest = {"start": start, "end": end, "n_tickers": len(tickers), "n_cached": len(tickers) - len(todo),
                "n_downloaded": len(rows), "n_failed": len(failed), "failed": [t for t, _ in failed], "rejected_fragments": rejected,
                "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "per_ticker": rows}
    meta_dir = out_dir / "_meta"; meta_dir.mkdir(exist_ok=True)   # 元数据不放在 CSV 同级：Qlib dump_bin 会把 *.csv 都当成股票
    (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pd.DataFrame(failed, columns=["ticker", "yf_symbol"]).to_csv(meta_dir / "failed.csv", index=False)
    print(f"downloaded {len(rows)}, failed {len(failed)}: {[t for t, _ in failed][:40]}", flush=True)
    return manifest


def refresh_problem(old: pd.DataFrame, new: pd.DataFrame, valid_from: str | None = None, slack_days: int = 7,
                    ret_tol: float = 0.005, min_agree: float = 0.95) -> str | None:
    """新序列能不能替换旧文件；能则返回 None，否则返回原因。old、new：升序，含 date、adj_close。"""
    if valid_from:
        old = old[old["date"] >= valid_from]
    if old.empty:
        return None
    slack = dt.timedelta(days=slack_days)
    if pd.Timestamp(new["date"].iloc[0]) > pd.Timestamp(old["date"].iloc[0]) + slack:
        return f"starts later: {new['date'].iloc[0]} vs {old['date'].iloc[0]}"
    if pd.Timestamp(new["date"].iloc[-1]) < pd.Timestamp(old["date"].iloc[-1]) - slack:
        return f"ends earlier: {new['date'].iloc[-1]} vs {old['date'].iloc[-1]}"
    both = old[["date", "adj_close"]].merge(new[["date", "adj_close"]], on="date", suffixes=("_old", "_new")).dropna()
    if len(both) < MIN_ROWS:
        return f"only {len(both)} overlapping days"
    diff = (both["adj_close_old"].pct_change() - both["adj_close_new"].pct_change()).abs().iloc[1:]
    agree = float((diff <= ret_tol).mean())
    return None if agree >= min_agree else f"returns differ: only {agree:.1%} of overlapping days agree"


def swap_in(staging: Path, out_dir: Path, valid_from: dict[str, str], wrong_owner: Iterable[str] = ()) -> dict:
    """暂存目录里核对通过的 CSV 替换正式文件；没通过的旧文件保留。wrong_owner：旧文件已查明属于别的公司，不与它比较。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "_meta"; meta.mkdir(exist_ok=True)
    src_file = meta / "sources.json"
    sources = json.loads(src_file.read_text()) if src_file.exists() else {}
    replaced, new, kept = [], [], {}
    for f in sorted(staging.glob("*.csv")):
        t, dst = f.stem, out_dir / f.name
        if dst.exists():
            why = None if t in wrong_owner else refresh_problem(pd.read_csv(dst), pd.read_csv(f), valid_from.get(t))
            if why:
                kept[t] = why; continue
            replaced.append(t)
        else:
            new.append(t)
        os.replace(f, dst)
        sources.pop(t, None)                      # 现在来自 yfinance，不再是价格包
    for t, day in valid_from.items():             # 没换成的旧文件也不能留着别家公司的行
        dst = out_dir / f"{t}.csv"
        if t in kept or (dst.exists() and t not in replaced + new):
            old = pd.read_csv(dst); cut = old[old["date"] >= day]
            if len(cut) < len(old):
                cut.to_csv(dst, index=False)
    if src_file.exists():
        src_file.write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")
    return {"replaced": replaced, "new": new, "kept_old": kept}


def refresh(tickers: list[str], out_dir: Path, start: str, end: str, intervals: Intervals | None = None, wrong_owner: Iterable[str] = (),
            tag: str = "", **kw) -> dict:
    staging = out_dir / "_refresh" / end
    download(tickers, staging, start, end, intervals=intervals, **kw)
    res = swap_in(staging, out_dir, load_valid_from(), wrong_owner)
    staged = {t for k in ("replaced", "new", "kept_old") for t in res[k]}
    res["not_on_yahoo"] = [t for t in tickers if t not in staged]
    res["not_on_yahoo_old_file_kept"] = [t for t in res["not_on_yahoo"] if (out_dir / f"{t}.csv").exists()]
    (out_dir / "_meta" / f"refresh_{end}{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"refresh to {end}: replaced {len(res['replaced'])}, new {len(res['new'])}, kept old {len(res['kept_old'])}: {res['kept_old']}; "
          f"not on Yahoo {len(res['not_on_yahoo'])} (old file kept for {len(res['not_on_yahoo_old_file_kept'])})", flush=True)
    return res


def price_spans(prices: Path) -> dict[str, tuple[dt.date, dt.date]]:
    """代码 -> 价格 CSV 的首末日期。"""
    import polars as pl
    out = {}
    for p in prices.glob("*.csv"):
        d = pl.read_csv(p, columns=["date"], schema_overrides={"date": pl.Utf8})["date"]
        if len(d):
            out[p.stem] = (dt.date.fromisoformat(d.min()), dt.date.fromisoformat(d.max()))
    return out


def thin_trading(out_dir: Path, intervals: Intervals, floor: float = MIN_DOLLAR_VOLUME) -> list[tuple[str, float]]:
    """在池期间日成交额（未复权价 × 成交量）中位数低于 floor 的股票：(代码, 中位数)。"""
    out = []
    for t, iv in sorted(intervals.items()):
        if not (f := out_dir / f"{t}.csv").exists():
            continue
        d = restrict_to_intervals(pd.read_csv(f, usecols=["date", "close", "volume"]).dropna(), iv, 0, 0)
        if len(d) and (m := float((d["close"] * d["volume"]).median())) < floor:
            out.append((t, m))
    return out


def coverage_report(out_dir: Path, membership_parquet: Path, res: Path, as_of: dt.date | None = None) -> dict:
    """按成分股区间统计价格覆盖：每只是否有 CSV、CSV 是否覆盖其在池区间；按区间结束年份分布。
    as_of：价格应当到达的日期，默认取 SPY 的最后一个交易日；晚于它的区间末日按它算。"""
    import polars as pl
    as_of = as_of or price_spans(out_dir).get("SPY", (None, None))[1] or dt.datetime.now(dt.timezone.utc).date()
    mem = pl.read_parquet(membership_parquet).filter(pl.col("start") <= as_of).with_columns(pl.min_horizontal("end", pl.lit(as_of)).alias("end"))
    have = {p.stem for p in out_dir.glob("*.csv")}
    spans = []
    for t in sorted(set(mem["ticker"])):
        if t in have:
            d = pl.read_csv(out_dir / f"{t}.csv", columns=["date"], schema_overrides={"date": pl.Utf8})["date"]
            spans.append({"ticker": t, "has_csv": True, "first": d.min(), "last": d.max(), "rows": len(d)})
        else:
            spans.append({"ticker": t, "has_csv": False, "first": None, "last": None, "rows": 0})
    sp = pl.DataFrame(spans)
    iv = mem.join(sp, on="ticker", how="left").with_columns(
        (pl.col("has_csv") & (pl.col("first").str.to_date() <= pl.col("start") + pl.duration(days=7))
         & (pl.col("last").str.to_date() >= pl.col("end") - pl.duration(days=7))).fill_null(False).alias("covers_interval"))
    by_year = (iv.with_columns(pl.col("end").dt.year().alias("end_year")).group_by("end_year")
                 .agg(pl.len().alias("intervals"), pl.col("has_csv").sum().alias("has_csv"), pl.col("covers_interval").sum().alias("covers"))
                 .sort("end_year"))
    n_t, n_have = sp.height, int(sp["has_csv"].sum())
    md = [f"# 价格数据覆盖（截至 {as_of}）", "",
          f"- 成分股全集 {n_t} 只，有 CSV {n_have} 只（{n_have / n_t:.1%}）；SPY {'有' if (out_dir / 'SPY.csv').exists() else '无'}",
          f"- 成分股区间 {iv.height} 个，其中价格完整覆盖区间（首末各留 7 天余量）{int(iv['covers_interval'].sum())} 个",
          f"- 缺价格的基本是被收购 / 私有化 / 改名、Yahoo 已不提供历史的公司；用历史价格包补（`data/fill_prices_archive.py`，数据止于 2023 年末）", "",
          "| 区间结束年 | 区间数 | 有 CSV | 完整覆盖 |", "| --- | ---: | ---: | ---: |"]
    md += [f"| {r['end_year']} | {r['intervals']} | {r['has_csv']} | {r['covers']} |" for r in by_year.to_dicts()]
    missing = sorted(set(iv.filter(~pl.col("has_csv"))["ticker"]))
    active = sorted(set(iv.filter(~pl.col("covers_interval") & (pl.col("end") == as_of))["ticker"]))
    md += ["", f"完全没有价格的 {len(missing)} 只：{', '.join(missing)}", "",
           f"{as_of} 仍在池、但价格没有覆盖整个区间的 {len(active)} 只：{', '.join(active)}"]
    thin = thin_trading(out_dir, load_intervals(membership_parquet))
    md += ["", f"在池期间日成交额中位数低于 {MIN_DOLLAR_VOLUME / 1e6:.0f} 百万美元、价格归属可疑的 {len(thin)} 只：{', '.join(f'{t}（{m / 1e6:.1f}）' for t, m in thin)}"]
    res.mkdir(parents=True, exist_ok=True)
    (res / "price_coverage.md").write_text("\n".join(md) + "\n")
    iv.select("ticker", "start", "end", "has_csv", "first", "last", "rows", "covers_interval").write_csv(res / "price_coverage.csv")
    print("\n".join(md))
    return {"n_tickers": n_t, "n_have": n_have, "n_intervals": iv.height, "n_covered": int(iv["covers_interval"].sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=None, help="逗号分隔；默认成分股全集 + SPY")
    ap.add_argument("--out", default=None, help="默认 paths.raw.prices_csv")
    ap.add_argument("--start", default=None, help="默认 paths.sample.prices_start")
    ap.add_argument("--end", default=None, help="不含；默认 paths.sample.prices_end，未设时为当天")
    ap.add_argument("--refresh", action="store_true", help="整段重下并替换已有文件（卷上使用前先问用户）")
    ap.add_argument("--replace", action="store_true", help="与 --refresh --tickers 同用：这些旧文件已查明属于别的公司，不做新旧比较")
    ap.add_argument("--report-only", action="store_true", help="不下载，只按已有 CSV 写覆盖率报告")
    args = ap.parse_args()
    if args.replace and not (args.refresh and args.tickers):
        raise SystemExit("--replace needs --refresh and an explicit --tickers list")
    paths = load_paths()
    out_dir = Path(args.out or paths["raw"]["prices_csv"])
    membership, res = Path(paths["raw"]["membership"]), ROOT / paths["results"] / "prices"
    if args.report_only:
        coverage_report(out_dir, membership, res)
        return
    start, end = price_range(paths)
    start, end = args.start or start, args.end or end
    if args.tickers:                              # 试跑或单独补几只：不查区间、不写报告
        tickers, intervals = args.tickers.split(","), None
    else:
        intervals = load_intervals(membership)
        tickers = [*sorted(intervals), "SPY"]
    if args.refresh:
        refresh(tickers, out_dir, start, end, intervals=intervals, wrong_owner=tickers if args.replace else (), tag="_" + "_".join(tickers) if args.tickers else "")
    else:
        download(tickers, out_dir, start, end, intervals=intervals)
    if not args.tickers:
        coverage_report(out_dir, membership, res)


if __name__ == "__main__":
    main()
