"""第二轮的标签与事件特征（docs/plan.md 16.1、16.3 节）→ paths.round2.labels，每个主样本事件一行。

收益相对事件日 d0，用含分红的复权价：
  ret_d0      d0−1 收盘 → d0 收盘，减 SPY       文本价值的训练目标
  overnight   d0−1 收盘 → d0 开盘，减 SPY       稳健性目标
  pre_20_2    同第一轮，减 SPY                   只作控制变量
  drift_1_k   d0 收盘 → d0+k 收盘（k = 1、5、20、60），减“同市值三分位 × 同行业”在池股票的等权平均，不含本公司；raw_ 是没减基准的值
基准组其他公司不足 MIN_PEERS 家时退到同市值三分位，再不足或没有市值时用整个股票池，级别记在 bench_level。
退市：持有期内没有价格了，按最后价格（价格源给了退市收益就再乘上）计，之后按现金处理，不剔除。
ended_early：主窗口（5 天）内价格就中断的事件。
其余列：tradable（15:30 前已受理，来得及在 d0 收盘建仓）、分组、控制变量，以及公告前一日的市值、成交额比例、波动率和它们在上一季度末
截面里的分位（消化速度模型的变量）。

**价格只含存活公司的数据集（paths.survivor_only）拒绝计算任何公告后收益**：表里没有 drift 列，直接调用 forward_returns 也报错。
运行：make labels-r2；独立重算核对：python -m models.labels_r2 --verify
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from common import ROOT, load_paths
from common import round2 as r2c
from data.panel import Panel, align, load_panel, rolling_vol
from data.quarters import quarter_expr, write
from filings.schema import check_schema

REACTIONS = {"ret_d0": (-1, 0), "pre_20_2": (-21, -2)}                          # (买入收盘, 卖出收盘)，相对 d0 的交易日
DRIFTS = {"drift_1_1": (0, 1), "drift_1_5": (0, 5), "drift_1_20": (0, 20), "drift_1_60": (0, 60)}
MIN_PEERS, VERIFY_N = 5, 200
KEYS = {"event_id": pl.Utf8, "doc_id": pl.Utf8, "datetime": pl.Date, "instrument": pl.Utf8, "cik": pl.Int64, "ts_et": pl.Datetime("us"), "timing": pl.Utf8, "tradable": pl.Boolean, "quarter": pl.Date,
        "size_tercile": pl.Int8, "larger_half": pl.Boolean, "industry": pl.Utf8, "biotech": pl.Boolean}
STATE = {k: pl.Float64 for k in ("mcap", "turnover", "vol63", "size_rank", "turnover_rank", "vol_rank", "mom_12_1", "ret_d0", "overnight", "pre_20_2")}
FORWARD = {**{k: pl.Float64 for k in DRIFTS}, **{f"raw_{k}": pl.Float64 for k in DRIFTS}, "bench_level": pl.Utf8, "ended_early": pl.Boolean}


def require_full_history(survivor_only: bool, what: str = "post-announcement returns") -> None:
    if survivor_only:
        raise PermissionError(f"prices in this dataset only cover companies that still exist; {what} must not be computed on them (docs/plan.md 16.9)")


def schema(survivor_only: bool) -> dict:
    return KEYS | STATE | ({} if survivor_only else FORWARD)


# ---------------------------------------------------------------- 收益
def held_value(adj: np.ndarray, days: np.ndarray, tickers: tuple[str, ...], delistings: pd.DataFrame | None = None) -> np.ndarray:
    """复权价向后填充：停牌和退市之后按最后价格。delistings：symbol、date、ret，退市收益乘在最后价格之后的那些天上。"""
    v = pd.DataFrame(adj).ffill().to_numpy(copy=True)
    if delistings is not None and len(delistings):
        col = {t: j for j, t in enumerate(tickers)}
        for t, ret in delistings.dropna(subset=["ret"])[["symbol", "ret"]].itertuples(index=False):
            if t in col and np.isfinite(adj[:, col[t]]).any():
                last = np.flatnonzero(np.isfinite(adj[:, col[t]]))[-1]
                v[last + 1:, col[t]] *= 1 + ret
    return v


def window_return(price: np.ndarray, i: np.ndarray, j: np.ndarray, a: int, b: int) -> np.ndarray:
    """两端都要有价格；越出日历的为 NaN。"""
    n = len(price); ok = (i + a >= 0) & (i + b < n) & (i + b >= 0)
    out = np.full(len(i), np.nan)
    out[ok] = price[i[ok] + b, j[ok]] / price[i[ok] + a, j[ok]] - 1
    return out


def groups(quarters: pl.DataFrame, panel: Panel) -> dict[dt.date, dict]:
    """每个季度的基准成员（at_start）：列号、市值三分位（未知为 −1）、行业。"""
    col, out = panel.index, {}
    for (q,), g in quarters.filter("at_start").group_by("quarter"):
        g = g.filter(pl.col("ticker").is_in(list(panel.tickers)))
        out[q] = {"j": np.array([col[t] for t in g["ticker"]], dtype=int), "size": g["size_tercile"].fill_null(-1).to_numpy(), "industry": g["industry"].to_numpy()}
    return out


def forward_returns(ev: pl.DataFrame, panel: Panel, quarters: pl.DataFrame, survivor_only: bool, delistings: pd.DataFrame | None = None) -> pl.DataFrame:
    """ev：datetime、instrument、quarter、size_tercile、industry。返回 FORWARD 各列，与 ev 同序。"""
    require_full_history(survivor_only)
    adj, days, col, g = panel["adj_close"], panel.days, panel.index, groups(quarters, panel)
    v = held_value(adj, days, panel.tickers, delistings)
    ok = np.isfinite(adj); last = np.where(ok.any(0), len(days) - 1 - ok[::-1].argmax(0), -1)          # 每只股票最后一个有价格的交易日
    out = {k: np.full(len(ev), np.nan) for k in (*DRIFTS, *(f"raw_{k}" for k in DRIFTS))}
    level, early = [None] * len(ev), [None] * len(ev)
    pos = np.searchsorted(days, ev["datetime"].to_numpy().astype("datetime64[D]"))
    none = {"j": np.empty(0, int), "size": np.empty(0, int), "industry": np.empty(0, object)}
    for n, (t, q, size, ind) in enumerate(ev.select("instrument", "quarter", "size_tercile", "industry").iter_rows()):
        i, j = int(pos[n]), col.get(t)
        if j is None or not np.isfinite(adj[i, j]):                        # d0 没有成交，建不了仓
            continue
        m = g.get(q, none)
        alive = (m["j"] != j) & np.isfinite(adj[i, m["j"]])
        choices = [("industry", alive & (m["size"] == size) & (m["industry"] == ind)), ("size", alive & (m["size"] == size))] if size is not None else []
        name, peers = next(((k, x) for k, x in (*choices, ("pool", alive)) if x.sum() >= MIN_PEERS), (None, None))
        level[n], early[n] = name, bool(last[j] < min(i + DRIFTS[r2c.MAIN_DRIFT][1], len(days) - 1))
        for k, (_, b) in DRIFTS.items():
            if i + b >= len(days):
                continue
            own = v[i + b, j] / v[i, j] - 1
            out[f"raw_{k}"][n] = own
            if peers is not None:
                pj = m["j"][peers]
                out[k][n] = own - float(np.mean(v[i + b, pj] / v[i, pj] - 1))
    return pl.DataFrame({**out, "bench_level": pl.Series(level, dtype=pl.Utf8), "ended_early": pl.Series(early, dtype=pl.Boolean)}).with_columns(pl.col(pl.Float64).fill_nan(None)).select(list(FORWARD))


# ---------------------------------------------------------------- 事件特征
def percentile(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """x 在参照截面 ref 里的分位（0 到 1）；缺值为 NaN。"""
    ref = np.sort(ref[np.isfinite(ref)])
    return np.where(np.isfinite(x) & (len(ref) > 0), np.searchsorted(ref, x, side="right") / max(len(ref), 1), np.nan)


def ranks(quarter: np.ndarray, values: dict[str, np.ndarray], quarters: pl.DataFrame) -> dict[str, np.ndarray]:
    """公告前一日的值在本季度初（即上一季度末）截面里的分位。values：mcap、turnover、vol63。"""
    out = {k: np.full(len(quarter), np.nan) for k in values}
    for (q,), g in quarters.filter("at_start").group_by("quarter"):
        at = quarter == np.datetime64(q, "D")
        for k, x in values.items():
            out[k][at] = percentile(g[k].cast(pl.Float64).fill_null(np.nan).to_numpy(), x[at])
    return out


def tradable(ts_et: pl.Expr, day0: pl.Expr) -> pl.Expr:
    h, m = r2c.LAST_ENTRY
    return ts_et < day0.cast(pl.Datetime("us")) + pl.duration(hours=h, minutes=m)


def build(events: pl.DataFrame, panel: Panel, quarters: pl.DataFrame, market_cap: pl.DataFrame, survivor_only: bool, delistings: pd.DataFrame | None = None) -> pl.DataFrame:
    """events：主样本。panel 第一列必须是 SPY，要有 open、close、adj_close。"""
    if panel.tickers[0] != "SPY":
        raise ValueError("SPY must be the first column of the panel")
    ev = (events.rename({"day0": "datetime", "ticker": "instrument"}).with_columns(quarter_expr("datetime").alias("quarter"), tradable(pl.col("ts_et"), pl.col("datetime")).alias("tradable"))
                .join(quarters.select("quarter", pl.col("ticker").alias("instrument"), "size_tercile", "larger_half", "industry", "sic"), on=["quarter", "instrument"], how="left")
                .with_columns(pl.col("sic").is_in(r2c.BIOTECH_SIC).fill_null(False).alias("biotech")).sort("datetime", "instrument"))
    days, col, adj = panel.days, panel.index, panel["adj_close"]
    i = np.searchsorted(days, ev["datetime"].to_numpy().astype("datetime64[D]"))
    j = np.array([col.get(t, -1) for t in ev["instrument"]]); known, zero = j >= 0, np.zeros(len(ev), dtype=int)
    j = np.where(known, j, 0)
    own = lambda x: np.where(known, x, np.nan)
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (a, b) in REACTIONS.items():
            out[k] = own(window_return(adj, i, j, a, b) - window_return(adj, i, zero, a, b))
        gap = lambda jj: panel["open"][i, jj] * adj[i, jj] / panel["close"][i, jj] / np.where(i > 0, adj[i - 1, jj], np.nan) - 1        # 开盘价用当天的复权因子
        out["overnight"] = own(gap(j) - gap(zero))
        out["mom_12_1"] = own(window_return(adj, i, j, -252, -21))
        mcap, adv = (align(market_cap, c, days, panel.tickers) for c in ("mcap", "adv20"))
        prev = np.maximum(i - 1, 0); at = lambda x: own(np.where(i > 0, x[prev, j], np.nan))
        out["mcap"], out["turnover"], out["vol63"] = at(mcap), at(adv / mcap), at(rolling_vol(adj))
    r = ranks(ev["quarter"].to_numpy().astype("datetime64[D]"), {k: out[k] for k in ("mcap", "turnover", "vol63")}, quarters)
    out |= {"size_rank": r["mcap"], "turnover_rank": r["turnover"], "vol_rank": r["vol63"]}
    df = ev.with_columns([pl.Series(k, v, dtype=pl.Float64) for k, v in out.items()]).with_columns(pl.col(list(STATE)).fill_nan(None))
    if not survivor_only:
        df = pl.concat([df, forward_returns(df, panel, quarters, survivor_only, delistings)], how="horizontal")
    df = df.select(list(schema(survivor_only)))
    check_schema(df, schema(survivor_only), "labels_r2")
    return df


def load_labels(paths: dict) -> pl.DataFrame:
    return pl.read_parquet(paths["round2"]["labels"])


def load_drift(paths: dict) -> pl.DataFrame:
    """要用公告后收益的地方都从这里读：只含存活公司的数据集在这里被拒绝。"""
    require_full_history(paths["survivor_only"])
    df = load_labels(paths); check_schema(df, schema(False), "labels_r2")
    return df


# ---------------------------------------------------------------- 独立重算
@lru_cache(maxsize=4096)
def read_prices(f: Path) -> pd.DataFrame:
    return pd.read_csv(f, parse_dates=["date"], usecols=["date", "open", "close", "adj_close"]).set_index("date")


def recompute(row: dict, prices: Path, quarters: pl.DataFrame) -> dict[str, float]:
    """不用矩阵，直接从 CSV 按定义重算一个事件；与 build 没有共用代码。"""
    def series(t: str, c: str = "adj_close") -> pd.Series:
        d = read_prices(prices / f"{t}.csv")
        return d["open"] * d["adj_close"] / d["close"] if c == "open" else d[c]
    spy, spy_open, d0 = series("SPY"), series("SPY", "open"), pd.Timestamp(row["datetime"])
    p = series(row["instrument"]).reindex(spy.index); o = series(row["instrument"], "open").reindex(spy.index)
    k = spy.index.get_loc(d0)
    out = {"ret_d0": p.iloc[k] / p.iloc[k - 1] - spy.iloc[k] / spy.iloc[k - 1], "overnight": o.iloc[k] / p.iloc[k - 1] - spy_open.iloc[k] / spy.iloc[k - 1]}
    if "drift_1_5" in row and k + 5 < len(spy):
        q = quarters.filter((pl.col("quarter") == row["quarter"]) & pl.col("at_start") & (pl.col("ticker") != row["instrument"]))
        tiers = [("industry", q.filter((pl.col("size_tercile") == row["size_tercile"]) & (pl.col("industry") == row["industry"]))), ("size", q.filter(pl.col("size_tercile") == row["size_tercile"])), ("pool", q)]
        held = lambda s: s.ffill().iloc[k + 5] / s.iloc[k] - 1
        for _, g in tiers:
            peers = [x for t in g["ticker"] if (prices / f"{t}.csv").exists() and np.isfinite((x := series(t).reindex(spy.index)).iloc[k])]
            if len(peers) >= MIN_PEERS:
                out["drift_1_5"] = held(p) - float(np.mean([held(x) for x in peers])); break
    return out


def verify(df: pl.DataFrame, prices: Path, quarters: pl.DataFrame, n: int = VERIFY_N, seed: int = 0, tol: float = 1e-9) -> dict:
    """随机抽 n 个事件重算；只报不一致的个数，不打印收益。有退市收益的价格源不适用。"""
    s = df.filter(pl.col("ret_d0").is_not_null()).sample(min(n, len(df)), seed=seed)
    bad, checked = [], 0
    for r in s.iter_rows(named=True):
        for k, v in recompute(r, prices, quarters).items():
            checked += 1
            if (r[k] is None) != (not np.isfinite(v)) or (r[k] is not None and abs(r[k] - v) > tol):
                bad.append(f"{r['event_id']} {k}")
    return {"events": len(s), "values": checked, "mismatched": bad}


def main() -> None:
    from filings.events import main_sample
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true", help="从 CSV 独立重算 200 个事件，与已有的标签比较")
    args = ap.parse_args()
    paths = load_paths()
    prices, quarters, out = Path(paths["raw"]["prices_csv"]), pl.read_parquet(paths["round2"]["quarters"]), Path(paths["round2"]["labels"])
    if args.verify:
        v = verify(load_labels(paths), prices, quarters)
        res = ROOT / paths["round2"]["results"]; res.mkdir(parents=True, exist_ok=True)
        (res / f"labels_check_{paths['dataset']}.json").write_text(json.dumps(v, indent=1) + "\n")
        print(v)
        raise SystemExit(f"{len(v['mismatched'])} values differ" if v["mismatched"] else 0)
    events = main_sample(pl.read_parquet(paths["filings"]["events"]))
    tickers = ["SPY", *sorted((set(quarters["ticker"]) | set(events["ticker"])) - {"SPY"})]
    f = prices / "_meta" / "delistings.csv"
    df = build(events, load_panel(prices, tickers, ("open", "close", "adj_close")), quarters, pl.read_parquet(paths["market_cap"]), paths["survivor_only"], pd.read_csv(f) if f.exists() else None)
    write(df, schema(paths["survivor_only"]), out)
    print(f"{out}: {len(df):,} events, ret_d0 for {df['ret_d0'].is_not_null().mean():.1%}, tradable {df['tradable'].mean():.1%}" + ("; no post-announcement returns (survivors only)" if paths["survivor_only"] else ""))


if __name__ == "__main__":
    main()
