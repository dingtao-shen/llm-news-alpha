"""第二轮的漂移评估（docs/plan.md R5、R6）：信号能否预测公告后 5 天的收益，扣成本后还剩多少，文本比当天涨跌和 SUE 多带来多少。

  design       R5.1  2018–2019 年逐年向前，比较两步版本与简单版本的净价差，选一个 → results/round2/<数据集>/speed_design.json
  draft        R5.2  写 docs/prereg_round2.md 草稿；用户确认后 make prereg-r2-freeze，再提交
  selection    R5.3  2020–2023 年，只评估冻结的主规格，一次出齐主结果、对照、安慰剂与次要结果，判定门 2D
  confirm      R6    2024 年起，过锁，主规格评估一次，判定门 2E
  secondary    R6    主结果提交之后的次要结果；预注册里写了 LLaMA3 时一并给出
口径
  - 样本：中小盘数据集（含退市股）的主样本里，15:30 前受理、有分组、有漂移标签的事件。
  - 五分组：断点用上一日历季度全部事件的信号分位数；第一季度的断点用当年模型给上年第四季度事件打的分。
  - 毛价差 = 最高组平均 − 最低组平均；标准误按事件日、按月各聚类一次，取较大的。
  - 净价差 = 毛价差 − 两边各一次建仓、一次平仓的平均成本 − 融券费（年化 × 持有天数 ÷ 252）。
  - 对照：ret_d0、SUE、两者的排名平均，以及再加上文本的排名平均。排名是相对上一季度分布的分位。SUE 来自更晚的 10-Q，只作对照。
公告后收益只从 models.labels_r2.load_drift 读：只含存活公司的数据集在那里被拒绝；2023 年以后的只有拿到确认期通行证才读。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from analysis import prereg
from analysis.dm_test import nw_tstat
from analysis.event_study import N_GROUPS, add_groups, pooled, quarter_index
from analysis.reaction import fmt, pred_file, row, write_result
from common import ROOT, guard, load_paths
from common import round2 as r2c
from common.limits import MIN_CLUSTERS, MIN_QUARTER, MIN_SIDE
from data.sue import attach
from filings.align import load_calendar_from_prices
from models import speed as sp
from models import value as mv
from models.labels_r2 import DRIFTS, load_drift, percentile, ranks
from models.text_config import KEYS as CONFIG_KEYS
from models.text_config import load_text_config

LLAMA, CONTROLS = "llama3_base", ["ret_d0", "pre_20_2", "mom_12_1", "mcap", "vol63"]
COST_MULTIPLES = (0.5, 1.0, 1.5, 2.0)
CONFIRM_YEARS = tuple(y for y in r2c.VALUE_YEARS if y > mv.LAST_OPEN_YEAR)
SIGNALS = {"signal": "主规格", "ret_d0": "只用当天涨跌", "sue": "只用 SUE", "ret_sue": "当天涨跌 + SUE", "ret_sue_text": "当天涨跌 + SUE + 文本"}


# ---------------------------------------------------------------- 读数据
def read_events(dataset: str, last_year: int, access: prereg.Access | None = None) -> pl.DataFrame:
    """标签、成本、SUE 拼成一张表，只含 last_year 年及以前的事件。"""
    if last_year > mv.LAST_OPEN_YEAR and not isinstance(access, prereg.Access):
        raise PermissionError("the confirmation period is locked: it can only be opened by `make confirm-r2` (analysis/prereg.py)")
    paths = load_paths(dataset)
    ev = mv.in_years(load_drift(paths), last_year)
    own = pl.read_parquet(paths["filings"]["events"], columns=["event_id", "cik", "fiscal_period_end", "late_filing"])
    ev = ev.join(attach(own, pl.read_parquet(paths["sue"])).select("event_id", "sue", "late_filing"), on="event_id", how="left", maintain_order="left")
    costs = pl.read_parquet(paths["round2"]["costs"]).select("event_id", "cost_bp")
    out = ev.join(costs, on="event_id", how="left", maintain_order="left")
    if out["cost_bp"].null_count():
        raise ValueError(f"{dataset}: {out['cost_bp'].null_count()} events have no trading cost; rerun `make spread-cost`")
    return out


def calendar(dataset: str) -> np.ndarray:
    return load_calendar_from_prices(Path(load_paths(dataset)["raw"]["prices_csv"]) / "SPY.csv")


def reference_ranks(ev: pl.DataFrame, quarters: pl.DataFrame) -> pl.DataFrame:
    """标普 500 对照组：市值、成交额比例、波动率的分位改为在中小盘截面里取，消化速度模型才能外推过来。"""
    r = ranks(ev["quarter"].to_numpy().astype("datetime64[D]"), {k: ev[k].cast(pl.Float64).fill_null(np.nan).to_numpy() for k in ("mcap", "turnover", "vol63")}, quarters)
    return ev.with_columns(pl.Series("size_rank", r["mcap"]), pl.Series("turnover_rank", r["turnover"]), pl.Series("vol_rank", r["vol63"])).with_columns(pl.col("size_rank", "turnover_rank", "vol_rank").fill_nan(None))


def load_values(dataset: str, score: str, cfg: dict, train: list[str]) -> pl.DataFrame:
    """R3 / R4 存下的样本外文本价值；配置或训练集与现在的不同时拒绝。"""
    f = pred_file(dataset, score); rep = json.loads(f.with_suffix(".json").read_text())
    keys = [k for k in CONFIG_KEYS if k != "llama3_secondary"]                          # 这一项不影响文本价值
    if any(rep["config"][k] != cfg[k] for k in keys) or rep["train"] != list(train):
        raise SystemExit(f"{f} was made with another text configuration or training set; rerun `make reaction-smid`")
    sp.check_out_of_sample(rep)
    return pl.read_parquet(f)


# ---------------------------------------------------------------- 信号与分组
def join_values(ev: pl.DataFrame, preds: pl.DataFrame, col: str = "v") -> tuple[pl.DataFrame, pl.DataFrame]:
    """(测试年的事件, 上年第四季度由当年模型打分的事件)，都带 v 和 test_year。"""
    p = preds.select("event_id", "test_year", "lead", pl.col(col).alias("v"))
    one = lambda lead: ev.join(p.filter(pl.col("lead") == lead).drop("lead"), on="event_id", how="inner", maintain_order="left").sort("datetime", "instrument")
    return one(False), one(True)


def fit_speeds(main: pl.DataFrame, counts: pl.DataFrame, days: np.ndarray, years) -> dict[int, sp.Speed]:
    y = main[r2c.MAIN_DRIFT].cast(pl.Float64).fill_null(np.nan).to_numpy()
    return sp.walk_forward(main, main["v"].to_numpy(), sp.z_matrix(main, counts), y, days, years)


def with_signal(d: pl.DataFrame, counts: pl.DataFrame, speeds: dict[int, sp.Speed] | None) -> pl.DataFrame:
    """speeds 为 None 是简单版本。两步版本里没有速度模型的测试年（2017）信号为空。"""
    v = d["v"].to_numpy()
    if speeds is None:
        return d.with_columns(pl.Series("signal", v))
    z, ty, s = sp.z_matrix(d, counts), d["test_year"].to_numpy(), np.full(len(d), np.nan)
    for y, m in speeds.items():
        s[ty == y] = sp.signal(v[ty == y], z[ty == y], m)
    return d.with_columns(pl.Series("signal", s).fill_nan(None))


def group(d: pl.DataFrame, col: str, lead: pl.DataFrame | None = None) -> pl.Series:
    """按上一季度的五分位断点分成 1 到 5 组。lead：给出时，第一季度的断点取自它。"""
    t = d.select(pl.col(col).cast(pl.Float64).alias("signal"), quarter_index(pl.col("datetime")).alias("quarter"))
    q4 = None if lead is None else lead.select(quarter_index(pl.col("datetime")).alias("quarter"), "signal")
    return add_groups(t, ["signal"], q4)["group"]


def prior_rank(d: pl.DataFrame, col: str, lead: pl.DataFrame | None = None) -> pl.Series:
    """相对上一季度分布的分位（0 到 1）；上一季度不足 MIN_QUARTER 个时为空。"""
    q, x = d.select(quarter_index(pl.col("datetime")).alias("q"))["q"].to_numpy(), d[col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    lq = None if lead is None else lead.select(quarter_index(pl.col("datetime")).alias("q"))["q"].to_numpy()
    out = np.full(len(d), np.nan)
    for k in np.unique(q):
        ref = x[q == k - 1] if lead is None or k % 4 != 1 else lead["signal"].cast(pl.Float64).fill_null(np.nan).to_numpy()[lq == k - 1]
        if np.isfinite(ref).sum() >= MIN_QUARTER:
            out[q == k] = percentile(ref, x[q == k])
    return pl.Series(out).fill_nan(None)


def table(ev: pl.DataFrame, preds: pl.DataFrame, counts: pl.DataFrame, speeds: dict[int, sp.Speed] | None, col: str = "v") -> pl.DataFrame:
    """每个事件一行：signal、各对照信号，以及它们的分组 g_<名字>。"""
    main, lead = join_values(ev, preds, col)
    main, lead = with_signal(main, counts, speeds), with_signal(lead, counts, speeds)
    r = main.with_columns(prior_rank(main, "signal", lead).alias("_t"), prior_rank(main, "ret_d0").alias("_r"), prior_rank(main, "sue").alias("_s"))
    r = r.with_columns(pl.when(pl.col("_r").is_not_null()).then(pl.mean_horizontal("_r", "_s")).alias("ret_sue"), pl.when(pl.col("_r").is_not_null() & pl.col("_t").is_not_null()).then(pl.mean_horizontal("_r", "_s", "_t")).alias("ret_sue_text"))
    return r.with_columns(group(r, "signal", lead).alias("g_signal"), *(group(r, c).alias(f"g_{c}") for c in SIGNALS if c != "signal")).drop("_t", "_r", "_s")


# ---------------------------------------------------------------- 估计
def clustered_se(y: np.ndarray, top: np.ndarray, cluster: np.ndarray) -> float | None:
    import statsmodels.api as sm
    codes = np.unique(cluster, return_inverse=True)[1]
    if codes.max() + 1 < MIN_CLUSTERS:
        return None
    return float(sm.OLS(y, np.column_stack([top.astype(float), np.ones(len(y))])).fit(cov_type="cluster", cov_kwds={"groups": codes}).bse[0])


def spread(d: pl.DataFrame, by: str = "g_signal", y: str = r2c.MAIN_DRIFT) -> dict:
    """毛价差、两种聚类的标准误、95% 区间、净价差、两边各自的收益。收益单位是小数，不是基点。"""
    e = d.filter(pl.col("tradable") & pl.col(by).is_in([1, N_GROUPS]) & pl.col(y).is_not_null())
    means = dict(d.filter(pl.col("tradable") & pl.col(y).is_not_null() & pl.col(by).is_not_null()).group_by(by).agg(pl.col(y).mean()).iter_rows())
    top = (e[by] == N_GROUPS).to_numpy(); r, c, day = e[y].to_numpy(), e["cost_bp"].to_numpy() / 1e4, e["datetime"].to_numpy().astype("datetime64[D]")
    out = {"n_long": int(top.sum()), "n_short": int((~top).sum()), "groups": [means.get(g) for g in range(1, N_GROUPS + 1)]}
    if min(out["n_long"], out["n_short"]) < MIN_SIDE:
        return out | {k: None for k in ("gross", "se_day", "se_month", "t", "ci95", "net", "cost", "borrow", "long", "short", "net_by_cost")}
    gross, cost = float(r[top].mean() - r[~top].mean()), float(2 * c[top].mean() + 2 * c[~top].mean())
    borrow = r2c.BORROW * (DRIFTS[y.removeprefix("raw_")][1]) / 252
    se = {"se_day": clustered_se(r, top, day), "se_month": clustered_se(r, top, day.astype("datetime64[M]"))}
    known = [x for x in se.values() if x]; worst = max(known) if len(known) == 2 else None
    return out | {"gross": gross, **se, "t": gross / worst if worst else None, "ci95": [gross - 1.96 * worst, gross + 1.96 * worst] if worst else None, "cost": cost, "borrow": borrow, "net": gross - cost - borrow,
                  "net_by_cost": {str(k): gross - k * cost - borrow for k in COST_MULTIPLES}, "long": float(r[top].mean()), "short": float(-r[~top].mean())}


def increment(d: pl.DataFrame, y: str = r2c.MAIN_DRIFT) -> dict:
    """加上文本之后，净价差比只用当天涨跌和 SUE 高多少；t 值来自按月的配对差。两个组合用同一批事件。"""
    d = d.filter(pl.col("g_ret_sue").is_not_null() & pl.col("g_ret_sue_text").is_not_null())
    a, b = spread(d, "g_ret_sue", y), spread(d, "g_ret_sue_text", y)
    if a["net"] is None or b["net"] is None:
        return {"increment": None, "t": None, "months": 0, "without_text": a, "with_text": b}
    diffs = []
    for _, m in d.group_by(pl.col("datetime").dt.truncate("1mo"), maintain_order=True):
        nets = []
        for g in ("g_ret_sue", "g_ret_sue_text"):
            e = m.filter(pl.col("tradable") & pl.col(y).is_not_null()); legs = [e.filter(pl.col(g) == k) for k in (N_GROUPS, 1)]
            nets.append(None if min(map(len, legs)) < MIN_SIDE else legs[0][y].mean() - legs[1][y].mean() - 2 * (legs[0]["cost_bp"].mean() + legs[1]["cost_bp"].mean()) / 1e4)
        if None not in nets:
            diffs.append(nets[1] - nets[0])
    t = nw_tstat(np.array(diffs), lag=0)[1] if len(diffs) >= MIN_CLUSTERS else None
    return {"increment": b["net"] - a["net"], "t": t, "months": len(diffs), "without_text": a, "with_text": b}


def regression(d: pl.DataFrame, y: str = r2c.MAIN_DRIFT) -> dict:
    """季度固定效应，季度内分位排名；系数读作信号从最低到最高排名对应的漂移差。两种聚类取绝对值较小的 t。"""
    t = d.filter("tradable").with_columns(pl.col("datetime").alias("day0"), quarter_index(pl.col("datetime")).alias("quarter"))
    out = {}
    for name, xs in (("无控制", []), ("全部控制，不含 SUE", CONTROLS), ("全部控制，含 SUE", [*CONTROLS, "sue"])):
        a, b = (pooled(t, y, ["signal", *xs], cluster=c) for c in ("day", "month"))
        out[name] = {"coef": a["coef"], "t": None if a["t"] is None or b["t"] is None else min(a["t"], b["t"], key=abs), "n": a["n"]}
    return out


def recompute(d: pd.DataFrame, lead: pd.DataFrame, y: str = r2c.MAIN_DRIFT) -> dict:
    """主结果的独立重算：从 signal 起，断点、分组、价差、按日聚类的标准误都用 pandas / numpy 重写，不调用上面的函数。
    d、lead：datetime、signal；d 另有 tradable、cost_bp、y。应传入没有时期截断的全部事件，用 eval 列标出参加评估的行。"""
    key = lambda s: pd.to_datetime(s).dt.year * 4 + pd.to_datetime(s).dt.quarter
    d, lead = d.assign(q=key(d["datetime"])), lead.assign(q=key(lead["datetime"]))
    parts = []
    for q, g in d.groupby("q"):
        ref = (lead if q % 4 == 1 else d).query("q == @q - 1")["signal"].dropna()
        if len(ref) >= MIN_QUARTER:
            lo, hi = np.percentile(ref, [20, 80])
            parts.append(g.assign(side=np.select([g["signal"] > hi, g["signal"] <= lo], [1, -1], 0)))
    e = pd.concat(parts); e = e[e["eval"] & e["tradable"] & e[y].notna() & (e["side"] != 0) & e["signal"].notna()]
    long, short = e[e["side"] == 1], e[e["side"] == -1]
    gross = long[y].mean() - short[y].mean()
    w = np.where(e["side"] == 1, (e[y] - long[y].mean()) / len(long), -(e[y] - short[y].mean()) / len(short))
    n = len(e); scores = pd.Series(w, index=pd.to_datetime(e["datetime"])).groupby(level=0).sum(); G = len(scores)
    se = float(np.sqrt((scores ** 2).sum() * G / (G - 1) * (n - 1) / (n - 2)))
    hold = int(y.rsplit("_", 1)[1])
    return {"gross": float(gross), "se_day": se, "net": float(gross - 2 * (long["cost_bp"].mean() + short["cost_bp"].mean()) / 1e4 - r2c.BORROW * hold / 252), "n": n}


# ---------------------------------------------------------------- 一套完整的结果
def in_eval(d: pl.DataFrame, years) -> pl.DataFrame:
    return d.filter(pl.col("datetime").dt.year().is_in(list(years)))


def main_result(ev: pl.DataFrame, preds: pl.DataFrame, counts: pl.DataFrame, speeds, years, y: str = r2c.MAIN_DRIFT) -> tuple[dict, pl.DataFrame]:
    """主结果，以及全部事件的表。附独立重算；对不上就报错。"""
    full = table(ev, preds, counts, speeds); d = in_eval(full, years); m = spread(d, y=y)
    _, lead = join_values(ev, preds); lead = with_signal(lead, counts, speeds)
    if m["gross"] is not None and m["se_day"]:
        r = recompute(full.select("datetime", "signal", "tradable", "cost_bp", y, pl.col("datetime").dt.year().is_in(list(years)).alias("eval")).to_pandas(), lead.select("datetime", "signal").to_pandas(), y)
        gap = max(abs(r[k] - m[k]) for k in ("gross", "se_day", "net"))
        if gap > 1e-9 or r["n"] != m["n_long"] + m["n_short"]:
            raise ValueError(f"the independent recomputation differs: {r} against {m}")
        m["recomputed"] = r
    return m, full


def secondary(d: pl.DataFrame) -> dict:
    """次要结果。每一项都不影响判定门。"""
    size, timing = {0: "小", 1: "中", 2: "大"}, {"pre_market": "盘前", "intraday": "盘中", "after_hours": "盘后"}
    parts = {f"市值{n}": pl.col("size_tercile") == s for s, n in size.items()} | {n: pl.col("timing") == t for t, n in timing.items()} | {"生物医药": pl.col("biotech"), "非生物医药": ~pl.col("biotech"), "晚交的申报": pl.col("late_filing").fill_null(False)}
    parts |= {str(y): pl.col("datetime").dt.year() == y for y in sorted(d["datetime"].dt.year().unique())}
    return {"windows": {y: spread(d, y=y) for y in DRIFTS if y != r2c.MAIN_DRIFT}, "no_benchmark": spread(d, y=f"raw_{r2c.MAIN_DRIFT}"), "subsets": {n: spread(d.filter(e)) for n, e in parts.items()}}


def coverage(d: pl.DataFrame) -> dict:
    t = d.filter("tradable")
    return {"events": len(d), "tradable": len(t), "with_drift": int(t[r2c.MAIN_DRIFT].is_not_null().sum()), "ended_early": int(t["ended_early"].fill_null(False).sum()), "first": str(d["datetime"].min()), "last": str(d["datetime"].max())}


def gate_2d(m: dict, inc: dict, placebo: list[float]) -> dict:
    hits = sum(x >= m["gross"] for x in placebo) if m["gross"] is not None else None
    g = {"t": m["t"], "t_ok": m["t"] is not None and m["t"] >= r2c.GATE_2D_T, "net": m["net"], "net_ok": m["net"] is not None and m["net"] > 0, "increment": inc["increment"], "increment_ok": inc["increment"] is not None and inc["increment"] > 0,
         "placebo_hits": hits, "placebo_ok": hits is not None and len(placebo) == r2c.PLACEBO_RUNS and hits <= r2c.PLACEBO_MAX}
    return g | {"passed": all(g[k] for k in g if k.endswith("_ok"))}


def gate_2e(m: dict) -> dict:
    if m["gross"] is None or m["t"] is None:
        raise ValueError("gate 2E needs a spread and a standard error; the confirmation sample is too small")
    ok = {"gross_ok": m["gross"] > 0, "t_ok": m["t"] >= r2c.GATE_2E_T, "net_ok": m["net"] > 0}
    done = all(ok.values())
    return ok | {"passed": done, "outcome": "通过" if done else "未通过：毛价差不为正" if not ok["gross_ok"] else "未定：毛价差为正但不显著" if not ok["t_ok"] else "未通过：扣成本后不为正"}


# ---------------------------------------------------------------- R5
def crowding_counts(*tables: pl.DataFrame) -> pl.DataFrame:
    return sp.crowding(pl.concat([t.select("datetime", "doc_id", "tradable") for t in tables]))


def design(ev: pl.DataFrame, preds: pl.DataFrame, counts: pl.DataFrame, days: np.ndarray) -> dict:
    main, _ = join_values(ev, preds)
    speeds = fit_speeds(main, counts, days, r2c.DESIGN_YEARS)
    r = {name: spread(in_eval(table(ev, preds, counts, s), r2c.DESIGN_YEARS)) for name, s in (("two_step", speeds), ("simple", None))}
    if any(x["net"] is None for x in r.values()):
        raise ValueError("too few events in the design years")
    return {"signal": "two_step" if r["two_step"]["net"] > r["simple"]["net"] else "simple", "years": list(r2c.DESIGN_YEARS), "results": r, "speeds": {y: m.as_dict() for y, m in speeds.items()}}


def selection(ev: pl.DataFrame, preds: pl.DataFrame, shuffled: pl.DataFrame, sp500: pl.DataFrame, sp500_preds: pl.DataFrame, counts: pl.DataFrame, days: np.ndarray, version: str) -> dict:
    """ev、sp500：两个数据集到 2023 年底的事件表（sp500 的分位已换成中小盘截面）。shuffled：打乱文本后的预测，列 p00、p01…"""
    years = tuple(y for y in r2c.EVAL_YEARS)                                          # 2018 年起都算信号；评估只用 2020–2023 年
    main, _ = join_values(ev, preds)
    fitted = fit_speeds(main, counts, days, years); speeds = fitted if version == "two_step" else None
    m, full = main_result(ev, preds, counts, speeds, r2c.SELECTION_YEARS)
    d = in_eval(full, r2c.SELECTION_YEARS); inc = increment(d); fake = []
    for c in [c for c in shuffled.columns if c.startswith("p") and c[1:].isdigit()]:
        s = fit_speeds(join_values(ev, shuffled, c)[0], counts, days, years) if speeds else None
        fake.append(spread(in_eval(table(ev, shuffled, counts, s, c), r2c.SELECTION_YEARS))["gross"] or 0.0)          # 打乱后速度常被截断到 0，信号全相同、分不出组：等于不交易，记 0
    other = spread(in_eval(table(ev, preds, counts, None if speeds else fitted), r2c.SELECTION_YEARS))
    return {"version": version, "coverage": coverage(d), "main": m, "increment": inc, "placebo": fake, "gate_2d": gate_2d(m, inc, fake),
            "signals": {k: spread(d, f"g_{k}") for k in SIGNALS}, "regression": regression(d), "secondary": secondary(d) | {"simple" if speeds else "two_step": other},
            "sp500": spread(in_eval(table(sp500, sp500_preds, counts, speeds), r2c.SELECTION_YEARS)), "speeds": {y: s.as_dict() for y, s in fitted.items()}}


# ---------------------------------------------------------------- 报告
bp = lambda x: "—" if x is None else f"{x * 1e4:+.1f}"
tv = lambda x: "—" if x is None else f"{x:+.2f}"
HEAD = [row("", "毛价差", "t", "95% 区间", "成本", "净价差", "多头", "空头", "事件（多/空）"), row("---", *["---:"] * 8)]


def line(name: str, m: dict) -> str:
    ci = "—" if not m.get("ci95") else f"{bp(m['ci95'][0])} 至 {bp(m['ci95'][1])}"
    return row(name, bp(m["gross"]), tv(m["t"]), ci, bp(m["cost"]).lstrip("+"), bp(m["net"]), bp(m["long"]), bp(m["short"]), f"{m['n_long']}/{m['n_short']}")


def common_md(r: dict) -> list[str]:
    s, c = r["secondary"], r["coverage"]
    L = [f"样本：{c['events']:,} 个事件，{c['first']} 至 {c['last']}；15:30 前受理的 {c['tradable']:,} 个，其中有漂移标签的 {c['with_drift']:,} 个，持有期内价格中断的 {c['ended_early']} 个。单位：基点。多头、空头是各自相对基准的收益，空头已取反。", "",
         "## 与不含文本的信号比较", "", *HEAD, *(line(SIGNALS[k], m) for k, m in r["signals"].items()), ""]
    i = r["increment"]
    L += [f"**文本的增量**：净价差从 {bp(i['without_text']['net'])} 变为 {bp(i['with_text']['net'])}，增加 {bp(i['increment'])}，按月配对的 t = {tv(i['t'])}（{i['months']} 个月）。", "",
          "## 对照回归", "", "系数：信号从季度内最低排名到最高排名对应的漂移差。", "", row("控制变量", "系数", "t", "事件"), row("---", "---:", "---:", "---:"), *(row(k, bp(x["coef"]), tv(x["t"]), f"{x['n']:,}") for k, x in r["regression"].items()), "",
          "## 次要结果（不影响判定）", "", *HEAD, *(line(f"`{k}`", m) for k, m in s["windows"].items()), line("主窗口，不减基准", s["no_benchmark"]), *(line({"simple": "简单版本", "two_step": "两步版本"}[k], s[k]) for k in ("simple", "two_step") if k in s), *(line(k, m) for k, m in s["subsets"].items()), "",
          "主规格在不同成本下的净价差：" + "，".join(f"{k} 倍 {bp(x)}" for k, x in (r["signals"]["signal"]["net_by_cost"] or {}).items()) + "。"]
    return L


def selection_md(r: dict) -> str:
    g, m = r["gate_2d"], r["main"]; ok = lambda x: "满足" if x else "不满足"
    n = len(r["signals"]) - 1 + len(r["regression"]) + len(r["secondary"]["windows"]) + len(r["secondary"]["subsets"]) + 3          # 另加：不减基准、另一个信号版本、标普 500
    return "\n".join([f"# R5：选择期漂移（{r['dataset']}）", "", f"主规格：{'两步版本 δ(z)·v' if r['version'] == 'two_step' else '简单版本 v'}，`{r2c.MAIN_DRIFT}`，2020–2023 年。预注册冻结于 `{r['freeze_commit'][:10]}`，代码 `{r['code_commit'][:10]}`。", "",
                      f"**判定门 2D：{'通过' if g['passed'] else '不通过'}**", "", f"- 毛价差 t ≥ {r2c.GATE_2D_T:g}：{tv(g['t'])}，{ok(g['t_ok'])}", f"- 净价差大于 0：{bp(g['net'])}，{ok(g['net_ok'])}", f"- 文本的增量大于 0：{bp(g['increment'])}，{ok(g['increment_ok'])}",
                      f"- 打乱文本 {len(r['placebo'])} 次，价差达到真实值的不超过 {r2c.PLACEBO_MAX} 次：{g['placebo_hits']} 次，{ok(g['placebo_ok'])}", "", "## 主结果", "", *HEAD, line("主规格", m), "", f"独立重算与主结果一致（{m['recomputed']['n']:,} 个事件）。", "",
                      *common_md(r), "", "## 标普 500 对照组", "", "同一套模型用在标普 500 上，预期接近 0。", "", *HEAD, line("标普 500", r["sp500"]), "", f"试验台账：主规格 1 个；这份报告另有 {n} 个次要规格读过公告后收益。"]) + "\n"


def confirm_md(r: dict) -> str:
    g = r["gate_2e"]
    return "\n".join([f"# R6：确认期主结果（{r['dataset']}）", "", f"预注册提交 `{r['prereg_commit'][:10]}`（冻结于 `{r['freeze_commit'][:10]}`），代码 `{r['code_commit'][:10]}`。只评估这一次。", "", f"**判定门 2E：{g['outcome']}**", "", *HEAD, line("确认期", r["main"]), line("选择期", r["selection_main"]), "",
                      f"样本：{r['coverage']['events']:,} 个事件，{r['coverage']['first']} 至 {r['coverage']['last']}；有漂移标签的 {r['coverage']['with_drift']:,} 个。单位：基点。"]) + "\n"


# ---------------------------------------------------------------- 预注册
def primary_spec(cfg: dict, train: list[str], signal: str, dataset: str = r2c.SMID) -> dict:
    return {"dataset": dataset, "train": list(train), **{k: cfg[k] for k in CONFIG_KEYS}, "signal": signal, "drift": r2c.MAIN_DRIFT, "costs_bp": [r2c.FLOOR_SP500, r2c.FLOOR_LARGER, r2c.FLOOR_SMALLER], "borrow": r2c.BORROW,
            "gate_2d": {"t": r2c.GATE_2D_T, "placebo_runs": r2c.PLACEBO_RUNS, "placebo_max": r2c.PLACEBO_MAX}, "gate_2e": {"t": r2c.GATE_2E_T}}


def draft_text(spec: dict, res: dict) -> str:
    yes = lambda x: "是" if x else "否"
    a, b = (res["results"][k] for k in ("two_step", "simple"))
    body = ["", "# 第二轮预注册", "", "由 `make prereg-r2-draft` 生成。用户确认后运行 `make prereg-r2-freeze` 并提交，之后文件头里的内容不再改。", "", "## 1. 主规格", "",
            f"- 数据集：`{spec['dataset']}`，含退市股；文本价值的训练集：{'、'.join(f'`{x}`' for x in spec['train'])}。",
            f"- 文本：`{spec['text_type']}`，2017–2019 年的测试年用 `{spec['encoder']}`，2020 年起用 `{spec['encoder_from_2020']}`；减公司历史：{yes(spec['history'])}；减同季同业：{yes(spec['peers'])}；分组缩放：{yes(spec['scales'])}。",
            "- 文本价值 v：对 `ret_d0` 的滚动 Ridge，上一年选 λ，再并入上一年重新拟合。",
            f"- 信号：{'两步版本 δ(z)·v，z 为市值、盘后、拥挤度、成交额比例、波动率' if spec['signal'] == 'two_step' else '简单版本，只用 v'}。",
            f"- 建仓：d0 收盘，只含 15:30 前受理的申报；持有 5 个交易日（`{spec['drift']}`），减同市值三分位 × 同行业的等权平均。",
            "- 分组：五分位，断点用上一日历季度；第一季度用当年模型给上年第四季度事件打的分。",
            f"- 成本：单边 max(下限, 估计价差 ÷ 2)，下限依次为标普 500、中小盘较大一半、较小一半 {spec['costs_bp']} 个基点；融券费年化 {spec['borrow']:.1%}。", "- 标准误：按事件日和按月各聚类一次，取较大的。",
            f"- LLaMA3 次要规格：{yes(spec['llama3_secondary'])}。它不影响判定门 2E。", "", "## 2. 选定信号版本的依据", "", "2018–2019 年逐年向前，净价差更高者。单位：基点。", "", *HEAD, line("两步版本", a), line("简单版本", b), "", "## 3. 判定门", "",
            f"- 2D（2020–2023 年）：毛价差 t ≥ {spec['gate_2d']['t']:g}；净价差大于 0；文本的增量大于 0；打乱文本 {spec['gate_2d']['placebo_runs']} 次，价差达到真实值的不超过 {spec['gate_2d']['placebo_max']} 次。四条同时满足。",
            f"- 2E（2024 年起，只评估一次）：毛价差为正且 t ≥ {spec['gate_2e']['t']:g}；净价差大于 0。", "- 2D 不通过时不动用确认期。", "", prereg.LOG_HEADING, "", "| 序号 | 时间 | 规格 | 目的 | 结果文件 | 预注册提交 |", "| --- | --- | --- | --- | --- | --- |", ""]
    return prereg.join(prereg.draft_meta(spec, None, prereg.ROUND2), "\n".join(body))


def check_spec(spec: dict, cfg: dict, train: list[str], dataset: str = r2c.SMID) -> None:
    """冻结的主规格必须与现在的配置文件、代码里的常数一致。"""
    now = primary_spec(cfg, train, spec["signal"], dataset)
    diff = [k for k in now if now[k] != spec[k]]
    if diff:
        raise SystemExit(f"{prereg.ROUND2.file} was frozen with different values for {diff}; the registered specification is what must be run")


# ---------------------------------------------------------------- 步骤
def results_dir(dataset: str, root: Path = ROOT) -> Path:
    return root / load_paths(dataset)["results"]


def inputs(dataset: str, last_year: int, access: prereg.Access | None = None) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, np.ndarray]:
    """(中小盘事件, 标普 500 事件, 每日公告数, 交易日历)。"""
    ev, big = read_events(dataset, last_year, access), read_events(r2c.SP500, last_year, access)
    return ev, reference_ranks(big, pl.read_parquet(load_paths(dataset)["round2"]["quarters"])), crowding_counts(ev, big), calendar(dataset)


def reaction_result(dataset: str) -> dict:
    return json.loads((results_dir(dataset) / "reaction.json").read_text(encoding="utf-8"))


def frozen_spec(dataset: str) -> prereg.Access:
    access = prereg.check_lock(ROOT, prereg.ROUND2)
    check_spec(access.primary, load_text_config(), reaction_result(dataset)["train"], dataset)
    return access


def require_gate_2d(dataset: str, root: Path = ROOT) -> dict:
    """确认期之前：选择期结果已提交、没有改动，并且判定门 2D 通过。"""
    f = results_dir(dataset, root) / "selection.json"
    rel = str(f.relative_to(root))
    if not f.exists() or not prereg.git(root, "ls-files", "--", rel).strip() or prereg.git(root, "status", "--porcelain", "--", rel).strip():
        raise prereg.locked(f"{rel} must exist and be committed first")
    r = json.loads(f.read_text(encoding="utf-8"))
    if not r["gate_2d"]["passed"]:
        raise prereg.locked("gate 2D did not pass; the confirmation period stays closed (docs/plan.md, section 17)")
    return r


def run_design(dataset: str, commit: str) -> None:
    out = results_dir(dataset) / "speed_design.json"; guard(out)
    r = reaction_result(dataset); ev, _, counts, days = inputs(dataset, max(r2c.DESIGN_YEARS))
    res = design(ev, load_values(dataset, dataset, load_text_config(), r["train"]), counts, days)
    out.write_text(json.dumps(res | {"code_commit": commit}, indent=1) + "\n")
    print("\n".join([*HEAD, *(line(k, x) for k, x in res["results"].items()), f"\nchosen: {res['signal']}"]))


def run_draft(dataset: str, commit: str) -> None:
    f = ROOT / prereg.ROUND2.file; guard(f)
    res = json.loads((results_dir(dataset) / "speed_design.json").read_text())
    f.write_text(draft_text(primary_spec(load_text_config(), reaction_result(dataset)["train"], res["signal"], dataset), res), encoding="utf-8")
    print(f"{f} written; after the user confirms it: make prereg-r2-freeze, then commit it")


def run_selection(dataset: str, commit: str) -> None:
    out = results_dir(dataset) / "selection.json"; guard(out)
    access = frozen_spec(dataset); spec = access.primary
    ev, big, counts, days = inputs(dataset, mv.LAST_OPEN_YEAR)
    train, cfg = tuple(spec["train"]), {k: spec[k] for k in CONFIG_KEYS}
    base = mv.in_years(mv.load_events((r2c.SP500, dataset)), mv.LAST_OPEN_YEAR)
    years = tuple(y for y in r2c.VALUE_YEARS if y <= mv.LAST_OPEN_YEAR)
    fake, _ = mv.run(base, cfg, train, dataset, years, mv.embedding_roots((r2c.SP500, dataset)), n_shuffles=r2c.PLACEBO_RUNS)
    res = selection(ev, load_values(dataset, dataset, cfg, train), fake, big, load_values(dataset, r2c.SP500, cfg, train), counts, days, spec["signal"])
    res |= {"dataset": dataset, "code_commit": commit, "freeze_commit": access.freeze_commit, "primary": spec}
    write_result(res, selection_md(res), out); print(selection_md(res))


def confirmation_values(dataset: str, spec: dict, llama: bool = False) -> pl.DataFrame:
    """2017–2026 年的文本价值；到 2023 年为止必须与选择期用过的逐个相同。llama：2024 年起换成 LLaMA3，其他不变。"""
    cfg, train = {k: spec[k] for k in CONFIG_KEYS}, tuple(spec["train"])
    blocks = [(cfg["encoder"], tuple(y for y in r2c.VALUE_YEARS if y < 2020)), (cfg["encoder_from_2020"], tuple(y for y in r2c.VALUE_YEARS if 2020 <= y <= mv.LAST_OPEN_YEAR)), (LLAMA, CONFIRM_YEARS)] if llama else None
    if llama:
        from common.encoders import check_cutoff
        check_cutoff(LLAMA, CONFIRM_YEARS)                                             # 2024 年起的文本它没见过
    p, rep = mv.run(mv.load_events((r2c.SP500, dataset)), cfg, train, dataset, r2c.VALUE_YEARS, mv.embedding_roots((r2c.SP500, dataset)), blocks=blocks, control=llama)
    sp.check_out_of_sample(rep)
    old = load_values(dataset, dataset, cfg, train)
    j = old.join(p, on=["event_id", "test_year", "lead"], how="left", suffix="_new")
    if j["v_new"].null_count() or float((j["v"] - j["v_new"]).abs().max()) > 1e-6:
        raise ValueError("the text values up to 2023 differ from those used in the selection period; find out why before opening the confirmation period")
    return p


def run_confirm(dataset: str, commit: str) -> None:
    out = results_dir(dataset) / "confirmation" / "primary.json"; guard(out)
    prereg.check_lock(ROOT, prereg.ROUND2)                                              # 先过锁，再做别的
    before = require_gate_2d(dataset); spec = frozen_spec(dataset).primary
    preds = confirmation_values(dataset, spec)                                         # 文本价值只用公告日反应，不读漂移；先确认能算完，再动用
    access = prereg.open_confirmation(f"{spec['signal']} × {spec['drift']}", "主规格，判定门 2E", str(out.relative_to(ROOT)), ROOT, prereg.ROUND2)
    ev, _, counts, days = inputs(dataset, max(r2c.VALUE_YEARS), access)
    speeds = fit_speeds(join_values(ev, preds)[0], counts, days, r2c.VALUE_YEARS[1:]) if spec["signal"] == "two_step" else None
    m, full = main_result(ev, preds, counts, speeds, CONFIRM_YEARS)
    res = {"dataset": dataset, "main": m, "gate_2e": gate_2e(m), "selection_main": before["main"], "coverage": coverage(in_eval(full, CONFIRM_YEARS)), "primary": spec, "code_commit": commit, "prereg_commit": access.prereg_commit, "freeze_commit": access.freeze_commit}
    write_result(res, confirm_md(res), out); print(confirm_md(res))
    print(f"this use is logged in {prereg.ROUND2.file}; commit it together with {out.parent.relative_to(ROOT)} before anything else")


def run_secondary(dataset: str, commit: str) -> None:
    out = results_dir(dataset) / "confirmation" / "secondary.json"; guard(out)
    if not out.with_name("primary.json").exists():
        raise SystemExit("evaluate the primary specification first (`make confirm-r2`)")
    prereg.check_lock(ROOT, prereg.ROUND2); require_gate_2d(dataset); spec = frozen_spec(dataset).primary
    sets = {"PIT-4B": confirmation_values(dataset, spec)} | ({"LLaMA3-8B": confirmation_values(dataset, spec, llama=True)} if spec["llama3_secondary"] else {})
    access = prereg.open_confirmation("次要结果" + ("，含 LLaMA3" if spec["llama3_secondary"] else ""), "次要结果，不影响判定", str(out.relative_to(ROOT)), ROOT, prereg.ROUND2)
    ev, _, counts, days = inputs(dataset, max(r2c.VALUE_YEARS), access)
    speeds = fit_speeds(join_values(ev, sets["PIT-4B"])[0], counts, days, r2c.VALUE_YEARS[1:]); used = speeds if spec["signal"] == "two_step" else None
    d = in_eval(table(ev, sets["PIT-4B"], counts, used), CONFIRM_YEARS)
    res = {"dataset": dataset, "coverage": coverage(d), "signals": {k: spread(d, f"g_{k}") for k in SIGNALS}, "increment": increment(d), "regression": regression(d),
           "secondary": secondary(d) | {"simple" if used else "two_step": spread(in_eval(table(ev, sets["PIT-4B"], counts, None if used else speeds), CONFIRM_YEARS))}, "code_commit": commit, "prereg_commit": access.prereg_commit, "freeze_commit": access.freeze_commit}
    md = [f"# R6：确认期次要结果（{dataset}）", "", "**次要结果，不影响判定门 2E。**", "", *common_md(res)]
    if "LLaMA3-8B" in sets:
        res["llama3"] = spread(in_eval(table(ev, sets["LLaMA3-8B"], counts, used), CONFIRM_YEARS))
        md += ["", "## 换成 LLaMA3-8B", "", "只换 2024 年起的编码器，其他相同。它的回归用 2023 年 3 月之前的向量训练，可能低估它。", "", *HEAD, line("PIT-4B", res["signals"]["signal"]), line("LLaMA3-8B", res["llama3"])]
    write_result(res, "\n".join(md) + "\n", out); print("\n".join(md))


STEPS = {"design": run_design, "draft": run_draft, "selection": run_selection, "confirm": run_confirm, "secondary": run_secondary}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=list(STEPS))
    step = ap.parse_args().step
    with prereg.refusal_as_message():
        STEPS[step](r2c.SMID, prereg.clean_code_commit())


if __name__ == "__main__":
    main()
