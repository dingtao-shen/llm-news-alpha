"""组合回测的稳健性（docs/plan.md C6 第 4 步、E7）：每次只改一处，其余与主组合相同（等权，三个持有期）。

- 样本：剔除 late_filing；只用盘前、只用盘后公告；市值三分位。断点仍来自上一季度的全部事件。
- 信号：训练目标换成 car_m1_p1；固定相对 λ = 10；ChronoBERT 与 LLaMA3 PCA-256。
- 分组：每天在可持有集合内按信号重新排五分位，不用上一季度的断点。
- 安慰剂：在季度内打乱事件的分组再回测，重复 N_SHUFFLES 次；没有泄漏的话毛夏普应当围绕零分布。
alpha 都是对主设定的 car01 组合与市场回归。时期与确认期锁的规则和 make backtest 相同。
运行：make robustness；选择期内：python -m analysis.robustness --period selection --signal minilm__head
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from analysis import prereg
from analysis.backtest import GATE_FACTORS, HORIZONS, Market, Run, alphas, arguments, event_table, head_of, load_market, portfolio, positions, spans, start
from analysis.event_study import N_GROUPS, f, load_pred
from analysis.longshort import ANN, BASE_COST, active_event, side_weights, summarize
from analysis.selection import MODELS, line, signal_name
from common import load_paths

N_SHUFFLES, SEED = 200, 0
SUBSETS = {"剔除晚交的申报": ~pl.col("late_filing"), "只用盘前公告": pl.col("timing") == "pre_market", "只用盘后公告": pl.col("timing") == "after_hours",
           "小市值": pl.col("size") == 1, "中市值": pl.col("size") == 2, "大市值": pl.col("size") == 3}
COLUMNS = {"训练目标换成 `car_m1_p1`": "score_car_m1_p1", "固定相对 λ = 10": "score_fixed"}
COMPARE = ("chronobert", "llama3_base-pca256")


def variants(r: Run, paths: dict) -> dict[str, tuple[pl.DataFrame, str]]:
    """名字 → (事件表, 分组方式)。第一行是主设定。"""
    table = lambda name, column="score": event_table(name, r.period, r.inputs, load_pred(paths, name, column), r.access)
    main = table(r.signal)
    out = {"主设定": (main, "breaks")} | {n: (main.filter(k), "breaks") for n, k in SUBSETS.items() if main.filter(k).height}
    have = pl.read_parquet_schema(Path(paths["pred_dir"]) / f"{r.signal}.parquet")
    out |= {n: (table(r.signal, c), "breaks") for n, c in COLUMNS.items() if c in have}
    out |= {f"模型换成 {MODELS[m]}": (table(signal_name(m)), "breaks") for m in COMPARE if m != r.model}
    return out | {"按当日可持有集合排名": (main, "daily")}


def shuffled_sharpes(table: pl.DataFrame, m: Market, horizon: int, n: int = N_SHUFFLES, seed: int = SEED) -> dict:
    """季度内打乱分组后的毛夏普分布。第 0 次不打乱，就是主组合本身。"""
    t, pos, col = positions(table, m)
    held, R = active_event(pos, col, m.R.shape, horizon), np.nan_to_num(m.R.to_numpy())
    side, quarter = t["group"].replace_strict({N_GROUPS: 1, 1: -1}, default=0, return_dtype=pl.Int64).to_numpy(), t["quarter"].to_numpy()
    rng, out = np.random.default_rng(seed), []
    for i in range(n + 1):
        order = np.lexsort((rng.random(len(side)), quarter)) if i else np.arange(len(side))
        s = np.empty_like(side); s[np.argsort(quarter, kind="stable") if i else order] = side[order]
        g = (side_weights(np.where(held >= 0, s[held], 0)) * R).sum(1)
        out.append(g.mean() / g.std(ddof=1) * np.sqrt(ANN) if g.std() > 0 else np.nan)
    actual, x = out[0], np.array(out[1:])
    return {"actual": float(actual), "mean": float(pd.Series(x).mean()), "p05": float(pd.Series(x).quantile(0.05)), "p95": float(pd.Series(x).quantile(0.95)), "share_above": float(np.mean(x >= actual)) if np.isfinite(actual) else float("nan"), "shuffles": n, "seed": seed}


def run(r: Run, paths: dict, n_shuffles: int = N_SHUFFLES) -> dict:
    m = load_market(r.inputs["labels"], r.inputs["mcap"], r.period)
    control = event_table("car01", r.period, r.inputs, access=r.access)
    base = {h: portfolio(control, m, h) for h in HORIZONS}
    rows, main = {}, None
    for name, (t, ranking) in variants(r, paths).items():
        main = t if main is None else main
        rows[name] = {"events": len(t), "horizons": {}}
        for h in HORIZONS:
            ps = portfolio(t, m, h, ranking=ranking)
            a = alphas(ps, {"car01": base[h], "sue": base[h] * 0}, m.mkt)[GATE_FACTORS]
            rows[name]["horizons"][h] = {s: {k: summarize(ps[x], BASE_COST)[k] for k in ("sharpe_gross", "sharpe_net", "turnover_daily", "active_days", "days")} | {"alpha": a[s]} for s, x in spans(ps.index).items()}
    return r.meta | {"signal": r.signal, "period": r.period, "variants": rows, "placebo": {h: shuffled_sharpes(main, m, h, n_shuffles) for h in HORIZONS}}


def report(res: dict, head: str) -> str:
    names = list(next(iter(res["variants"].values()))["horizons"][HORIZONS[0]])
    L = [f"# 组合稳健性：{res['signal']}", "", head, "", f"等权组合。每格是扣 {BASE_COST} bps 的净夏普；alpha t 是全部收益日上对 {GATE_FACTORS} 回归的 t 值。每次只改一处。", ""]
    for h in HORIZONS:
        L += [f"## 持有 {h} 天", "", line("设定", "事件", "毛夏普", *(f"净夏普，{n}" for n in names), "alpha t", "日均换手", "有仓位天数"), line(*["---"] * (6 + len(names)))]
        for n, v in res["variants"].items():
            x = v["horizons"][h]; a = x[names[0]]
            L.append(line(n, f"{v['events']:,}", f(a["sharpe_gross"], "t"), *(f(x[s]["sharpe_net"], "t") for s in names), f(a["alpha"]["t"], "t"), f"{a['turnover_daily']:.2f}", f"{a['active_days']}/{a['days']}"))
        L.append("")
    p0 = res["placebo"][HORIZONS[0]]
    L += ["## 安慰剂：季度内打乱分组", "", f"打乱 {p0['shuffles']} 次，随机种子 {p0['seed']}，看毛夏普。均值应接近零；最后一列是打乱后不低于实际值的比例。", "", line("持有期", "实际", "打乱后均值", "5%–95% 区间", "不低于实际的比例"), line(*["---"] * 5)]
    L += [line(f"{h} 天", f(p["actual"], "t"), f(p["mean"], "t"), f"{f(p['p05'], 't')} 至 {f(p['p95'], 't')}", f"{p['share_above']:.1%}" if np.isfinite(p["share_above"]) else "—") for h, p in res["placebo"].items()]
    return "\n".join(L) + "\n"


def main() -> None:
    args = arguments(__doc__)
    paths, commit = load_paths(), prereg.clean_code_commit() if args.period == "full" else prereg.code_state()
    with prereg.refusal_as_message():
        r = start(paths, commit, args.period, args.signal, "robustness", "组合稳健性与安慰剂")
    res = run(r, paths)
    r.out.parent.mkdir(parents=True, exist_ok=True)
    r.out.with_suffix(".md").write_text(report(res, head_of(r)), encoding="utf-8")
    r.out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"{len(res['variants'])} variants -> {r.out.with_suffix('.md')}")
    if r.access:
        print(f"this use is logged in {prereg.PREREG}; commit it together with {r.out.parent} before anything else")


if __name__ == "__main__":
    main()
