"""事件研究：一个信号能否预测公告后的漂移（docs/plan.md C4）。样本是事件表的主样本，一个事件一行。

- 五分组：断点用上一日历季度全部事件的分位数，公告当时就能算出；季度内分组只作稳健性。
  文本信号每年换模型，量级会跳，所以第一季度的断点用当年模型给上年第四季度事件打的分（<signal>__prev_q4.parquet）。
- Fama–MacBeth：每个日历季度一次截面回归，系数取均值，Newey–West t 值滞后 1 期。
- 混合回归：季度固定效应，标准误按事件日聚类；按月聚类作稳健性。
- 回归里信号和控制变量都换成季度内分位排名（−0.5 到 0.5），系数读作"从最低到最高排名，漂移差多少"。
  另一行稳健性改用上一季度的均值和标准差做标准化。
- 拆分：年份、盘前 / 盘中 / 盘后、市值三分位（公告前一交易日的市值，季度内分组）。
- 时期限制：文本信号只能看选择期；确认期要有确认期锁发的通行证（analysis/prereg.py），只从 make confirm 进；全样本只对不含文本的基线信号开放。
  限制在组表时执行：不在时期内的事件，漂移标签根本不读进来。
运行：make baselines；文本信号：python -m analysis.event_study --signal finbert__head --period selection
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from analysis.dm_test import nw_tstat
from analysis.prereg import Access, refusal_as_message
from common import ROOT, load_paths
from common.periods import CONFIRMATION_START, SELECTION
from data.sue import attach
from filings.events import main_sample
from models.labels import DRIFTS

BASELINES = ("car01", "sue", "pre_20_2")            # 不含文本的信号
PERIODS = ("selection", "confirmation", "full")
NW_LAG = 1                                          # 用户确认：季度序列滞后 1 期，不用 nw_tstat 的日频默认值
N_GROUPS, MIN_QUARTER, MIN_CLUSTERS = 5, 30, 10     # 一个季度少于 MIN_QUARTER 个事件时不估计、不当断点
PATH = (-5, 60)


# ---------------------------------------------------------------- 时期限制与组表
def check_period(signal: str, period: str, access: Access | None = None) -> None:
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}")
    if period == "confirmation" and not isinstance(access, Access):
        raise PermissionError("the confirmation period is locked: it can only be opened by `make confirm` (analysis/prereg.py)")
    if period == "full" and signal not in BASELINES:
        raise PermissionError(f"{signal}: text signals may only be evaluated on the selection period; 'full' is for {', '.join(BASELINES)}")


def in_period(day: pl.Expr, period: str) -> pl.Expr:
    return {"selection": day.is_between(*SELECTION), "confirmation": day >= CONFIRMATION_START, "full": day.is_not_null()}[period]


def previous_quarter(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """每个季度一行：上一日历季度各列的五分位断点、均值与标准差。上一季度事件不足 MIN_QUARTER 时为空。"""
    enough = lambda c, e: pl.when(pl.col(c).count() >= MIN_QUARTER).then(e)
    return (df.group_by("quarter").agg(*[enough(c, pl.col(c).quantile(i / N_GROUPS, "linear")).alias(f"_{c}_q{i}") for c in cols for i in range(1, N_GROUPS)],
                                       *[enough(c, pl.col(c).mean()).alias(f"_{c}_mean") for c in cols], *[enough(c, pl.col(c).std()).alias(f"_{c}_sd") for c in cols])
              .with_columns(pl.col("quarter") + 1))


def quarter_index(day: pl.Expr) -> pl.Expr:
    return (day.dt.year() * 4 + day.dt.quarter()).cast(pl.Int32)


def add_groups(df: pl.DataFrame, cols: list[str], prev_q4: pl.DataFrame | None = None) -> pl.DataFrame:
    """加 group（上一季度断点）、group_within（季度内）和各列的 <列>_pit（上一季度均值、标准差标准化）。
    prev_q4（quarter, signal）：给出时，第一季度的信号断点只取自它；缺了就没有分组，不退回旧模型的分数。"""
    prev = previous_quarter(df, cols)
    if prev_q4 is not None:
        own = ["quarter", *(c for c in prev.columns if c.startswith("_signal_"))]
        first = pl.col("quarter") % 4 == 1
        signal = pl.concat([prev.filter(~first).select(own), previous_quarter(prev_q4, ["signal"]).filter(first).select(own)])
        prev = prev.drop(own[1:]).join(signal, on="quarter", how="full", coalesce=True)
    df = df.join(prev, on="quarter", how="left", maintain_order="left")
    known = pl.col("signal").is_not_null() & pl.col("_signal_q1").is_not_null()
    rank = pl.col("signal").rank("ordinal").over("quarter")
    n = pl.col("signal").count().over("quarter")
    return df.with_columns(
        pl.when(known).then(1 + pl.sum_horizontal((pl.col("signal") > pl.col(f"_signal_q{i}")).cast(pl.Int32) for i in range(1, N_GROUPS))).alias("group"),
        pl.when(n >= MIN_QUARTER).then(((rank - 1) * N_GROUPS // n + 1).cast(pl.Int32)).alias("group_within"),
        *[((pl.col(c) - pl.col(f"_{c}_mean")) / pl.col(f"_{c}_sd")).alias(f"{c}_pit") for c in cols]).drop(pl.selectors.starts_with("_"))


def add_size(df: pl.DataFrame, mcap: pl.DataFrame | None) -> pl.DataFrame:
    """size：公告前最近一个交易日（10 天内）的市值，季度内三分位 1 小 2 中 3 大。"""
    if mcap is None:
        return df.with_columns(pl.lit(None, dtype=pl.Int32).alias("size"))
    m = mcap.select(pl.col("instrument").alias("ticker"), pl.col("datetime").alias("_d"), "mcap").drop_nulls().sort("_d")
    df = (df.with_row_index("_i").with_columns((pl.col("day0") - pl.duration(days=1)).alias("_d")).sort("_d")
            .join_asof(m, on="_d", by="ticker", strategy="backward", tolerance="10d", check_sortedness=False).sort("_i"))
    n = pl.col("mcap").count().over("quarter")
    return df.with_columns(((pl.col("mcap").rank("ordinal").over("quarter") - 1) * 3 // n + 1).cast(pl.Int32).alias("size")).drop("_i", "_d", "mcap")


def build_table(signal: str, period: str, events: pl.DataFrame, labels: pl.DataFrame, sue: pl.DataFrame, pred: pl.DataFrame | None = None, prev_q4: pl.DataFrame | None = None, mcap: pl.DataFrame | None = None, access: Access | None = None) -> pl.DataFrame:
    """主样本事件 + signal + 控制变量 + 分组 + 漂移标签。断点用时期之外的上一季度信号，但漂移只读时期之内的。"""
    check_period(signal, period, access)
    ev = main_sample(events).select("event_id", "cik", "ticker", "day0", "timing", "fiscal_period_end", "late_filing").sort("day0", "ticker")
    known = labels.select(pl.col("datetime").alias("day0"), pl.col("instrument").alias("ticker"), "car01", "pre_20_2")
    ev = attach(ev, sue).join(known, on=["day0", "ticker"], how="left", maintain_order="left")
    if signal in BASELINES:
        ev = ev.with_columns(pl.col(signal).alias("signal"))
    else:
        if pred is None or prev_q4 is None:
            raise ValueError(f"{signal}: a text signal needs its predictions and the previous fourth quarter scored by each year's model")
        prev_q4 = prev_q4.select(quarter_index(pl.col("datetime")).alias("quarter"), pl.col("score").alias("signal"))
        ev = ev.join(pred.select(pl.col("datetime").alias("day0"), pl.col("instrument").alias("ticker"), pl.col("score").alias("signal")), on=["day0", "ticker"], how="left", maintain_order="left")
    ev = ev.with_columns(quarter_index(pl.col("day0")).alias("quarter"))
    ev = add_size(add_groups(ev, ["signal", "car01", "sue"], None if signal in BASELINES else prev_q4), mcap).filter(in_period(pl.col("day0"), period) & pl.col("signal").is_not_null())
    drift = labels.filter(in_period(pl.col("datetime"), period)).select(pl.col("datetime").alias("day0"), pl.col("instrument").alias("ticker"), *DRIFTS)
    return ev.join(drift, on=["day0", "ticker"], how="left", maintain_order="left")


# ---------------------------------------------------------------- 估计
def design(df: pl.DataFrame, y: str, xs: list[str], scale: str) -> pl.DataFrame:
    """y、各 x（已变换）、quarter、day0。rank：季度内分位排名；pit：上一季度标准化。缺任何一项的事件不用；事件太少的季度不用。"""
    cols = xs if scale == "rank" else [f"{x}_pit" for x in xs]
    d = df.select("day0", "quarter", pl.col(y).alias("_y"), *(pl.col(c).alias(x) for c, x in zip(cols, xs))).drop_nulls().filter(pl.len().over("quarter") >= MIN_QUARTER)
    return d.with_columns(((pl.col(x).rank("average").over("quarter") - 0.5) / pl.len().over("quarter") - 0.5).alias(x) for x in xs) if scale == "rank" else d


def fama_macbeth(df: pl.DataFrame, y: str, xs: list[str], scale: str = "rank") -> dict:
    d = design(df, y, xs, scale)
    b = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(g)), g.select(xs).to_numpy()]), g["_y"].to_numpy(), rcond=None)[0][1:] for _, g in d.group_by("quarter", maintain_order=True)])
    if len(b) <= NW_LAG + 1:
        return {"coef": None, "t": None, "n": len(d), "quarters": len(b)}
    coef, t = nw_tstat(b[:, 0], lag=NW_LAG)
    return {"coef": coef, "t": t, "n": len(d), "quarters": len(b)}


def pooled(df: pl.DataFrame, y: str, xs: list[str], scale: str = "rank", cluster: str = "day") -> dict:
    """季度固定效应 + 聚类标准误；返回第一个 x（信号）的系数。"""
    import statsmodels.api as sm
    d = design(df, y, xs, scale)
    group = d["day0"] if cluster == "day" else d["day0"].dt.truncate("1mo")
    out = {"coef": None, "t": None, "n": len(d), "quarters": d["quarter"].n_unique()}
    if group.n_unique() < MIN_CLUSTERS:
        return out
    X = np.column_stack([d.select(xs).to_numpy(), d.select("quarter").to_dummies("quarter").to_numpy().astype(float)])
    r = sm.OLS(d["_y"].to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": group.rank("dense").to_numpy().astype(int)})
    return out | {"coef": float(r.params[0]), "t": float(r.tvalues[0])}


def spread(df: pl.DataFrame, y: str, group: str = "group") -> dict:
    """各组的平均漂移、最高组减最低组的价差及按事件日聚类的 t 值。"""
    import statsmodels.api as sm
    d = df.select("day0", pl.col(group).alias("g"), pl.col(y).alias("_y")).drop_nulls()
    means = dict(d.group_by("g").agg(pl.col("_y").mean()).iter_rows())
    out = {"means": [means.get(i) for i in range(1, N_GROUPS + 1)], "spread": None, "t": None, "n": len(d)}
    e = d.filter(pl.col("g").is_in([1, N_GROUPS]))
    if e["g"].n_unique() < 2 or e["day0"].n_unique() < MIN_CLUSTERS:
        return out
    X = np.column_stack([(e["g"] == N_GROUPS).to_numpy().astype(float), np.ones(len(e))])
    r = sm.OLS(e["_y"].to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": e["day0"].rank("dense").to_numpy().astype(int)})
    return out | {"spread": float(r.params[0]), "t": float(r.tvalues[0])}


def car_paths(df: pl.DataFrame, labels: pl.DataFrame, group: str = "group", window: tuple[int, int] = PATH) -> dict:
    """各组的平均累计超额收益。full：从 d0−6 收盘起算到 d0+60；drift：从 d0+1 收盘起算。只用整段每天都有收益的事件。"""
    days = labels.select("datetime").unique().sort("datetime")["datetime"]
    names = labels["instrument"].unique().sort()
    at = {d: i for i, d in enumerate(days)}; col = {t: i for i, t in enumerate(names)}
    R = np.full((len(days), len(names)), np.nan); M = np.full(len(days), np.nan)
    keys = labels.select(pl.col("datetime").replace_strict(at, return_dtype=pl.Int64).alias("i"), pl.col("instrument").replace_strict(col, return_dtype=pl.Int64).alias("j"), "ret", "mkt")
    i, j = keys["i"].to_numpy(), keys["j"].to_numpy()
    R[i, j] = keys["ret"].to_numpy(); M[i] = keys["mkt"].to_numpy()
    k = np.arange(window[0], window[1] + 1)
    d = df.select("day0", "ticker", pl.col(group).alias("g")).drop_nulls().filter(pl.col("ticker").is_in(names.to_list()))
    pos = np.array([at[x] for x in d["day0"]], dtype=int)
    ok = (pos + k[0] >= 0) & (pos + k[-1] < len(days))
    rows = pos[ok][:, None] + k; r = R[rows, np.array([col[t] for t in d["ticker"]], dtype=int)[ok][:, None]]; m = M[rows]; g = d["g"].to_numpy()[ok]
    whole = np.isfinite(r).all(1) & np.isfinite(m).all(1); r, m, g = r[whole], m[whole], g[whole]
    cum = lambda a, b: np.cumprod(1 + a, 1) - np.cumprod(1 + b, 1)
    late = k >= 2
    mean = lambda x: {int(q): x[g == q].mean(0).tolist() for q in range(1, N_GROUPS + 1) if (g == q).any()}
    return {"days": k.tolist(), "full": mean(cum(r, m)), "drift_days": k[late].tolist(), "drift": mean(cum(r[:, late], m[:, late])), "events": int(len(g))}


# ---------------------------------------------------------------- 汇总与报告
METHODS = {"季度 Fama–MacBeth": lambda d, y, x: fama_macbeth(d, y, x), "混合回归，按日聚类": lambda d, y, x: pooled(d, y, x), "混合回归，按月聚类": lambda d, y, x: pooled(d, y, x, cluster="month"),
           "Fama–MacBeth，上季标准化": lambda d, y, x: fama_macbeth(d, y, x, "pit"), "混合回归，上季标准化": lambda d, y, x: pooled(d, y, x, "pit")}
TIMING = {"pre_market": "盘前", "intraday": "盘中", "after_hours": "盘后"}
SIZE = {1: "小市值", 2: "中市值", 3: "大市值"}


def control_sets(signal: str) -> list[list[str]]:
    return {"car01": [[], ["sue"]], "sue": [[], ["car01"]]}.get(signal, [[], ["car01"], ["car01", "sue"]])


def subsets(df: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    years = [(str(y), df.filter(pl.col("day0").dt.year() == y)) for y in sorted(df["day0"].dt.year().unique())]
    return years + [(n, df.filter(pl.col("timing") == t)) for t, n in TIMING.items()] + [(n, df.filter(pl.col("size") == s)) for s, n in SIZE.items()]


def evaluate(df: pl.DataFrame, signal: str) -> dict:
    xs = lambda c: ["signal", *c]
    main = ["car01"] if signal != "car01" else []
    return {"signal": signal, "events": len(df), "first": str(df["day0"].min()), "last": str(df["day0"].max()),
            "regressions": [{"drift": y, "controls": c, "method": m, **f(df, y, xs(c))} for y in DRIFTS for c in control_sets(signal) for m, f in METHODS.items()],
            "groups": [{"drift": y, "breaks": b, **spread(df, y, g)} for y in DRIFTS for b, g in (("上一季度", "group"), ("季度内", "group_within"))],
            "splits": [{"subset": n, "drift": y, "controls": main, **pooled(s, y, xs(main)), "spread": spread(s, y)["spread"]} for n, s in subsets(df) for y in ("drift_2_20", "drift_2_60")]}


def f(x: float | None, kind: str = "pct") -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.2%}" if kind == "pct" else f"{x:+.2f}"


def report(r: dict, paths: dict, period: str, image: str) -> str:
    line = lambda *c: "| " + " | ".join(str(x) for x in c) + " |"
    L = [f"# 事件研究：{r['signal']}（{period}）", "", f"{r['events']:,} 个事件，{r['first']} 至 {r['last']}。漂移从公告后次日收盘起算，减 SPY 同期收益。", "",
         f"![cumulative excess return]({image})", "", "## 五分组平均漂移", "", line("漂移", "断点", *(f"第 {i} 组" for i in range(1, N_GROUPS + 1)), "高 − 低", "t"), line(*["---"] * (N_GROUPS + 4))]
    L += [line(g["drift"], g["breaks"], *(f(x) for x in g["means"]), f(g["spread"]), f(g["t"], "t")) for g in r["groups"]]
    L += ["", "## 回归", "", "系数：信号从季度内最低排名到最高排名对应的漂移差；上季标准化的行是信号每变动一个标准差。", "", line("漂移", "控制", "方法", "系数", "t", "事件", "季度"), line(*["---"] * 7)]
    L += [line(x["drift"], " + ".join(x["controls"]) or "无", x["method"], f(x["coef"]), f(x["t"], "t"), f"{x['n']:,}", x["quarters"]) for x in r["regressions"]]
    L += ["", "## 拆分", "", f"混合回归，按日聚类，控制：{' + '.join(r['splits'][0]['controls']) or '无'}。价差用上一季度的断点。", "", line("子样本", "漂移", "系数", "t", "高 − 低", "事件"), line(*["---"] * 6)]
    L += [line(x["subset"], x["drift"], f(x["coef"]), f(x["t"], "t"), f(x["spread"]), f"{x['n']:,}") for x in r["splits"]]
    return "\n".join(L) + f"\n\n累计收益路径用了 {paths['events']:,} 个整段都有价格的事件。\n"


COLORS = {1: "#dc3c3d", 2: "#ee9a98", 3: "#8c8c8c", 4: "#84b9f3", 5: "#1757ac"}        # 有正负的五档：红 — 灰 — 蓝


def plot(paths: dict, title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor="white")
    for ax, days, key, name in ((axes[0], paths["days"], "full", "From 6 trading days before the announcement"), (axes[1], paths["drift_days"], "drift", "Drift only: from the close of day +1")):
        ends = sorted(((v[-1], q) for q, v in paths[key].items()))
        lo, hi = min(min(v) for v in paths[key].values()), max(max(v) for v in paths[key].values())
        gap, y = (max(hi, 0) - min(lo, 0)) * 0.055, -np.inf
        for q, v in sorted(paths[key].items()):
            ax.plot(days, v, color=COLORS[q], lw=2, solid_capstyle="round", solid_joinstyle="round", label=f"Q{q}" + {1: " (lowest signal)", N_GROUPS: " (highest)"}.get(q, ""))
        for v, q in ends:                                                                  # 末端标注从下往上错开，避免重叠
            y = max(v, y + gap)
            ax.annotate(f"Q{q}  {v:+.1%}", (days[-1], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color="#191919", annotation_clip=False)
        ax.axhline(0, color="#666666", lw=1); ax.grid(axis="y", color="#e6e6e6", lw=1); ax.set_axisbelow(True)
        ax.set_title(name, fontsize=10, loc="left", color="#191919"); ax.set_xlabel("Trading days after the announcement", fontsize=9, color="#666666")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1)); ax.tick_params(length=0, labelsize=8, colors="#666666")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Mean cumulative return minus SPY", fontsize=9, color="#666666")
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color="#191919"); fig.tight_layout(w_pad=6, rect=(0, 0.05, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=N_GROUPS, frameon=False, fontsize=8)
    fig.savefig(out, dpi=130); plt.close(fig)


def study(signal: str, period: str, table: pl.DataFrame, labels: pl.DataFrame, res: Path) -> dict:
    r, paths = evaluate(table, signal), car_paths(table, labels)
    if not paths["full"]:
        raise ValueError(f"{signal}: no event has a quintile group and a full return path (a quarter needs {MIN_QUARTER} events to set the next quarter's breakpoints)")
    res.mkdir(parents=True, exist_ok=True)
    name = f"{signal}__{period}"
    plot(paths, f"{signal}: mean cumulative excess return by signal quintile ({r['first']} to {r['last']}, {paths['events']:,} events)", res / f"{name}.png")
    (res / f"{name}.md").write_text(report(r, paths, period, f"{name}.png"), encoding="utf-8")
    (res / f"{name}.json").write_text(json.dumps(r | {"period": period, "paths": paths, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=1, default=float), encoding="utf-8")
    return r


def load_inputs(paths: dict) -> dict:
    """build_table 的公共输入：事件、标签、SUE、市值（没有市值文件时为 None，市值拆分为空）。"""
    mcap = Path(paths["market_cap"])
    return {"events": pl.read_parquet(paths["filings"]["events"]), "labels": pl.read_parquet(paths["labels"]), "sue": pl.read_parquet(paths["sue"]), "mcap": pl.read_parquet(mcap) if mcap.exists() else None}


def load_pred(paths: dict, name: str, column: str = "score") -> dict:
    """文本信号的预测，以及当年模型给上年第四季度打的分。column 换成 score_fixed 等就是稳健性版本。"""
    read = lambda f: pl.read_parquet(Path(paths["pred_dir"]) / f).select("datetime", "instrument", pl.col(column).alias("score"))
    return {"pred": read(f"{name}.parquet"), "prev_q4": read(f"{name}__prev_q4.parquet")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--signal", nargs="+", required=True, help=f"基线信号 {', '.join(BASELINES)}，或 pred_dir 里的文件名（不带后缀）")
    ap.add_argument("--period", choices=PERIODS, default="selection")
    args = ap.parse_args()
    with refusal_as_message():
        for s in args.signal:
            check_period(s, args.period)
    paths = load_paths()
    inputs = load_inputs(paths)
    for s in args.signal:
        base = s in BASELINES
        res = ROOT / paths["results"] / "edgar" / ("baselines" if base else "signals")
        r = study(s, args.period, build_table(s, args.period, **inputs, **({} if base else load_pred(paths, s))), inputs["labels"], res)
        head = next(x for x in r["regressions"] if x["drift"] == "drift_2_60" and x["method"].startswith("季度"))
        print(f"{s} {args.period}: {r['events']:,} events; drift_2_60 Fama–MacBeth {f(head['coef'])} (t {f(head['t'], 't')}) -> {res / f'{s}__{args.period}.md'}", flush=True)


if __name__ == "__main__":
    main()
