"""组合回测（docs/plan.md C6、E7）：按文本意外分组、事件持有的多空组合，与同构的 car01、SUE 组合对照，判定门 C。

- 分组与事件研究相同（analysis/event_study.py 的 group）：断点用上一日历季度的分位数，第一季度用当年模型重新打分。
- 事件要在 d0+1 有价格才进组合。持有期 5、20、60；等权与市值加权（前一日收盘的市值）；成本每 100% 换手 0、5、10、20 bps。
- 对照组合：同样的事件、分组、持有和加权规则，只把信号换成 car01 或 SUE。SUE 的 EPS 来自更晚的 10-Q，只作对照，不可交易。
- alpha：文本组合对市场、car01 组合、SUE 组合的日频回归，两边都扣 10 bps，Newey–West 滞后 5 天。
- 时期按收益日划分。--period selection 只用 2023 年底之前的事件和收益，不需要过锁；full 是 2020 年起全部，
  要过确认期锁，并且判定门 B2 已通过，只评估冻结的主规格。
运行：make backtest；选择期内试别的信号：python -m analysis.backtest --period selection --signal minilm__head
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from analysis import prereg
from analysis.confirm import once, stamp
from analysis.event_study import N_GROUPS, build_table, f, load_inputs, load_pred
from analysis.longshort import BASE_COST, COSTS_BPS, MIN_SIDE, active_event, alpha, net_return, portfolio_series, quintile_weights, side_weights, summarize
from analysis.selection import line, signal_name
from common import ROOT, load_paths
from common.periods import CONFIRMATION_START, SELECTION

HORIZONS = (5, 20, 60)
WEIGHTINGS = {"ew": "等权", "vw": "市值加权"}
CONTROLS = {"car01": "`car01` 组合", "sue": "SUE 组合"}
C_HORIZONS, C_SHARPE, C_T = (20, 60), 0.5, 2.0                  # 判定门 C
FACTORS = {"市场": ["mkt"], "`car01` 组合 + 市场": ["car01", "mkt"], "`car01`、SUE 组合 + 市场": ["car01", "sue", "mkt"]}
GATE_FACTORS = "`car01` 组合 + 市场"


# ---------------------------------------------------------------- 收益与组合
@dataclass
class Market:
    days: np.ndarray                     # 收益日
    R: pd.DataFrame                      # 收益日 × 股票的日收益
    mkt: pd.Series
    size: np.ndarray | None              # 前一日收盘的市值，与 R 同形状


def load_market(labels: pl.DataFrame, mcap: pl.DataFrame | None, period: str) -> Market:
    """选择期只读到 2023 年底的收益。"""
    last = SELECTION[1] if period == "selection" else labels["datetime"].max()
    lab = labels.filter(pl.col("datetime").is_between(SELECTION[0], last))
    R = lab.select("datetime", "instrument", "ret").to_pandas().pivot(index="datetime", columns="instrument", values="ret").sort_index()
    mkt = lab.group_by("datetime").agg(pl.col("mkt").first()).sort("datetime").to_pandas().set_index("datetime")["mkt"].reindex(R.index)
    size = None
    if mcap is not None:
        m = mcap.filter(pl.col("datetime").is_between(SELECTION[0], last)).select("datetime", "instrument", "mcap").to_pandas().pivot(index="datetime", columns="instrument", values="mcap")
        size = m.reindex(index=R.index, columns=R.columns).shift(1).to_numpy(dtype=float)
    return Market(np.array(R.index, dtype="datetime64[D]"), R, mkt, size)


def event_table(signal: str, period: str, inputs: dict, pred: dict | None = None, access: prereg.Access | None = None) -> pl.DataFrame:
    return pl.concat([build_table(signal, x, **inputs, **(pred or {}), access=access) for x in (("selection",) if period == "selection" else ("selection", "confirmation"))])


def positions(table: pl.DataFrame, m: Market) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """能建仓的事件（d0+1 在日历里并且有价格），以及它们的行号和列号。"""
    cols = {t: j for j, t in enumerate(m.R.columns)}
    t = table.filter(pl.col("ticker").is_in(list(cols)))
    pos = np.searchsorted(m.days, t["day0"].to_numpy().astype("datetime64[D]")); col = np.array([cols[x] for x in t["ticker"]], dtype=int)
    entry = np.minimum(pos + 1, len(m.days) - 1)
    ok = (pos + 1 < len(m.days)) & np.isfinite(m.R.to_numpy()[entry, col])
    return t.filter(pl.Series(ok)), pos[ok], col[ok]


def weights(table: pl.DataFrame, m: Market, horizon: int, weighting: str = "ew", ranking: str = "breaks") -> pd.DataFrame:
    """ranking：breaks 用事件表里的分组；daily 每天在可持有集合内按信号重新排五分位（稳健性）。"""
    t, pos, col = positions(table, m)
    held = active_event(pos, col, m.R.shape, horizon)
    size = m.size if weighting == "vw" else None
    pick = lambda values, empty: np.where(held >= 0, values[held], empty) if len(values) else np.full(held.shape, empty)
    if ranking == "daily":
        S = pd.DataFrame(pick(t["signal"].cast(pl.Float64).to_numpy(), np.nan), index=m.R.index, columns=m.R.columns)
        return quintile_weights(S, min_names=N_GROUPS * MIN_SIDE, size=None if size is None else pd.DataFrame(size, index=m.R.index, columns=m.R.columns))
    side = t["group"].replace_strict({N_GROUPS: 1, 1: -1}, default=0, return_dtype=pl.Int64).to_numpy()
    return pd.DataFrame(side_weights(pick(side, 0), size), index=m.R.index, columns=m.R.columns)


def portfolio(table: pl.DataFrame, m: Market, horizon: int, weighting: str = "ew", ranking: str = "breaks") -> pd.DataFrame:
    W = weights(table, m, horizon, weighting, ranking)
    return portfolio_series(W, m.R).assign(names=(W != 0).sum(axis=1))


# ---------------------------------------------------------------- 指标
def spans(index: pd.Index) -> dict[str, np.ndarray]:
    late = np.array(index, dtype="datetime64[D]") >= np.datetime64(CONFIRMATION_START)
    return {"全期": np.ones(len(late), dtype=bool), "选择期": ~late, "确认期": late} if late.any() else {"选择期": ~late}


def measure(ps: pd.DataFrame) -> dict:
    years = pd.DatetimeIndex(ps.index).year
    return {"spans": {n: {str(c): summarize(ps[k], c) for c in COSTS_BPS} | {"names": float(ps.loc[k, "names"].mean())} for n, k in spans(ps.index).items()},
            "years": {int(y): {k: summarize(g, BASE_COST)[k] for k in ("ann_return_net", "sharpe_net")} for y, g in ps.groupby(years)}}


def alphas(text: pd.DataFrame, controls: dict[str, pd.DataFrame], mkt: pd.Series) -> dict:
    y = net_return(text)
    X = pd.DataFrame({k: net_return(c) for k, c in controls.items()} | {"mkt": mkt})
    return {n: {s: alpha(y[k], X.loc[k, cols]) for s, k in spans(y.index).items()} for n, cols in FACTORS.items()}


def gate_c(res: dict) -> dict:
    """持有期 20 或 60 的等权组合，三条同时满足才算通过；只有全期回测才能判定。"""
    out = {}
    for h in C_HORIZONS:
        p = res["portfolios"]["text"][f"{h}_ew"]["spans"]; a = res["alpha"][f"{h}_ew"][GATE_FACTORS]["全期"]["t"]; c = str(BASE_COST)
        s, late = p["全期"][c]["sharpe_net"], p["确认期"][c]["ann_return_net"]
        ok = {"sharpe_ok": s > C_SHARPE, "late_ok": late > 0, "alpha_ok": a is not None and a > C_T}
        out[h] = {"sharpe": s, "late_return": late, "alpha_t": a, **ok, "passed": all(ok.values())}
    return {"horizons": out, "passed": any(x["passed"] for x in out.values())}


def run(tables: dict[str, pl.DataFrame], m: Market) -> tuple[dict, dict]:
    """tables：text、car01、sue 三张事件表。返回 (结果, 各组合的逐日序列)。"""
    series = {(k, h, w): portfolio(t, m, h, w) for k, t in tables.items() for h in HORIZONS for w in WEIGHTINGS if w == "ew" or m.size is not None}
    keys = [(h, w) for k, h, w in series if k == "text"]
    res = {"events": {k: len(t) for k, t in tables.items()}, "first": str(m.days[0]), "last": str(m.days[-1]),
           "portfolios": {k: {f"{h}_{w}": measure(series[k, h, w]) for h, w in keys} for k in tables},
           "alpha": {f"{h}_{w}": alphas(series["text", h, w], {c: series[c, h, w] for c in CONTROLS}, m.mkt) for h, w in keys}}
    return res, series


# ---------------------------------------------------------------- 报告
def name_of(key: str) -> str:
    h, w = key.split("_")
    return f"持有 {h} 天，{WEIGHTINGS[w]}"


def table_rows(p: dict, costs=COSTS_BPS) -> list[str]:
    L = [line("组合", "时期", "年化毛收益", "波动", "毛夏普", *(f"净夏普 @{c} bps" for c in costs if c), f"年化净收益 @{BASE_COST} bps", "最大回撤", "日均换手", "平均持仓数", "有仓位天数"), line(*["---"] * (10 + len([c for c in costs if c])))]
    for key, r in p.items():
        for n, s in r["spans"].items():
            g = s[str(BASE_COST)]
            L.append(line(name_of(key), n, f"{g['ann_return_gross']:+.1%}", f"{g['ann_vol']:.1%}", f(g["sharpe_gross"], "t"), *(f(s[str(c)]["sharpe_net"], "t") for c in costs if c), f"{g['ann_return_net']:+.1%}",
                          f"{g['max_drawdown_net']:.1%}", f"{g['turnover_daily']:.2f}", f"{s['names']:.0f}", f"{g['active_days']}/{g['days']}"))
    return L


def report(res: dict, signal: str, figure: str, head: str) -> str:
    years = sorted(next(iter(res["portfolios"]["text"].values()))["years"])
    L = [f"# 组合回测：{signal}", "", head, "", f"收益日 {res['first']} 至 {res['last']}，按收益日划分时期。做多最高组、做空最低组，d0+1 收盘建仓、d0+H 收盘离场；任何一边不足 {MIN_SIDE} 只时空仓。回撤和分年都扣 {BASE_COST} bps。没有价格的事件不进组合；持有期内退市的股票之后收益记 0，退市当天的损失可能没有算进来。", ""]
    if "gate_c" in res:
        mark = lambda ok: "满足" if ok else "不满足"
        L += ["## 判定门 C", "", line("持有期（等权）", f"全期净夏普 > {C_SHARPE}", "2024 年起净收益为正", f"对 {GATE_FACTORS} 的 alpha t > {C_T:g}", "结果"), line(*["---"] * 5)]
        L += [line(f"{h} 天", f"{f(g['sharpe'], 't')}，{mark(g['sharpe_ok'])}", f"{g['late_return']:+.1%}，{mark(g['late_ok'])}", f"{f(g['alpha_t'], 't')}，{mark(g['alpha_ok'])}", "通过" if g["passed"] else "不通过") for h, g in res["gate_c"]["horizons"].items()]
        L += ["", f"**判定门 C：{'通过' if res['gate_c']['passed'] else '不通过'}**", ""]
    L += [f"![cumulative net return]({figure})", "", "## 文本组合", "", *table_rows(res["portfolios"]["text"]), "", "## 对照组合", "", "SUE 用的 EPS 来自公告之后提交的 10-Q，只作对照，不可交易。", ""]
    for c, n in CONTROLS.items():
        L += [f"### {n}", "", *table_rows(res["portfolios"][c]), ""]
    L += ["## 文本组合的 alpha", "", f"两边都扣 {BASE_COST} bps；年化 alpha，括号里是 Newey–West t 值（滞后 5 天）。", "", line("组合", "时期", *FACTORS), line(*["---"] * (2 + len(FACTORS)))]
    for key, a in res["alpha"].items():
        L += [line(name_of(key), s, *(f"{f(a[n][s]['alpha_ann'])} ({f(a[n][s]['t'], 't')})" for n in FACTORS)) for s in a[GATE_FACTORS]]
    L += ["", "## 分年净夏普", "", line("信号", "组合", *years), line(*["---"] * (2 + len(years)))]
    L += [line({"text": "文本"}.get(k, CONTROLS.get(k)), name_of(key), *(f(r["years"][y]["sharpe_net"], "t") for y in years)) for k, p in res["portfolios"].items() for key, r in p.items()]
    return "\n".join(L) + "\n"


COLORS = {"text": ("Text surprise", "#257de0"), "car01": ("Announcement return", "#f47230"), "sue": ("SUE", "#00b894")}


def plot(series: dict, title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(13, 4.4), facecolor="white", sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for k, (label, color) in COLORS.items():
            y = net_return(series[k, h, "ew"]).cumsum()
            ax.plot(pd.DatetimeIndex(y.index), y.to_numpy(), color=color, lw=2, label=label, solid_joinstyle="round")
        if spans(y.index).get("确认期") is not None:
            ax.axvline(pd.Timestamp(CONFIRMATION_START), color="#666666", lw=1, ls=(0, (3, 3)))
        ax.axhline(0, color="#666666", lw=1); ax.grid(axis="y", color="#e6e6e6", lw=1); ax.set_axisbelow(True)
        ax.set_title(f"Hold to day +{h}", fontsize=10, loc="left", color="#191919"); ax.tick_params(length=0, labelsize=8, colors="#666666", labelleft=True); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(f"Cumulative net return ({BASE_COST} bps, not compounded)", fontsize=9, color="#666666")
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color="#191919"); fig.tight_layout(w_pad=3, rect=(0, 0.06, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(COLORS), frameon=False, fontsize=9)
    fig.savefig(out, dpi=130); plt.close(fig)


# ---------------------------------------------------------------- 入口
@dataclass
class Run:
    signal: str
    model: str
    period: str
    inputs: dict
    access: prereg.Access | None
    out: Path
    meta: dict


def start(paths: dict, code_commit: str, period: str, signal: str | None, kind: str, purpose: str, root: Path = ROOT) -> Run:
    """回测和稳健性共用的开头。full：过锁、确认判定门 B2 已通过、记录动用；selection：不碰 2024 年起的数据。"""
    res = root / paths["results"] / "edgar"
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if period == "selection":
        if not signal:
            raise SystemExit("--period selection needs --signal")
        model = signal.rsplit("__", 1)[0]
        return Run(signal, model, period, load_inputs(paths), None, res / kind / f"{signal}__selection.json", {"created": now, "code_commit": code_commit})
    if signal:
        raise SystemExit("--period full always evaluates the preregistered primary specification; drop --signal")
    primary = prereg.check_lock(root).primary
    b2 = res / "confirmation" / "primary.json"
    if not b2.exists() or not json.loads(b2.read_text(encoding="utf-8"))["gate_b2"]["passed"]:
        raise SystemExit("gate B2 has not been passed: the full backtest comes after it (docs/plan.md, section 6)")
    name = signal_name(primary["model"]); out = res / kind / f"{name}__full.json"
    once(out)
    inputs = load_inputs(paths); load_pred(paths, name)                                       # 先确认输入都在，再记录动用
    access = prereg.open_confirmation(name, purpose, str(out.relative_to(root)), root)
    return Run(name, primary["model"], period, inputs, access, out, stamp(access, code_commit))


def head_of(r: Run) -> str:
    code = f"代码提交 {r.meta['code_commit'] if r.access is None else r.meta['code_commit'][:10]}。"
    return f"预注册提交 `{r.access.prereg_commit[:10]}`，{code}" if r.access else f"只用选择期的事件和收益，{code}"


def backtest(r: Run, paths: dict) -> dict:
    tables = {"text": event_table(r.signal, r.period, r.inputs, load_pred(paths, r.signal), r.access)} | {c: event_table(c, r.period, r.inputs, access=r.access) for c in CONTROLS}
    res, series = run(tables, load_market(r.inputs["labels"], r.inputs["mcap"], r.period))
    res = r.meta | {"signal": r.signal, "period": r.period} | res
    if r.period == "full":
        res["gate_c"] = gate_c(res)
    r.out.parent.mkdir(parents=True, exist_ok=True)
    figure = r.out.with_suffix(".png")
    plot(series, f"{r.signal}: long-short portfolios, equal weight, {res['first']} to {res['last']}", figure)
    r.out.with_suffix(".md").write_text(report(res, r.signal, figure.name, head_of(r)), encoding="utf-8")
    r.out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    return res


def arguments(doc: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("--period", choices=("selection", "full"), default="full")
    ap.add_argument("--signal", default=None, help="只用于 --period selection：pred_dir 里的文件名（不带后缀）")
    return ap.parse_args()


def main() -> None:
    args = arguments(__doc__)
    paths, commit = load_paths(), prereg.clean_code_commit() if args.period == "full" else prereg.code_state()
    with prereg.refusal_as_message():
        r = start(paths, commit, args.period, args.signal, "backtest", "组合回测，判定门 C")
    res = backtest(r, paths)
    for key in ("20_ew", "60_ew"):
        s = res["portfolios"]["text"][key]["spans"]
        print(f"{r.signal} {key}: " + ", ".join(f"{n} net Sharpe {v[str(BASE_COST)]['sharpe_net']:+.2f}" for n, v in s.items()))
    if "gate_c" in res:
        print(f"gate C: {'passed' if res['gate_c']['passed'] else 'not passed'}\nthis use is logged in {prereg.PREREG}; commit it together with {r.out.parent} before anything else")
    print(f"-> {r.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
