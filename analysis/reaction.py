"""公告日反应的评估（docs/plan.md R1、R3）：各文本配置的样本外文本价值与 ret_d0 的月均 Rank IC。**本模块不读任何公告后收益**。

  （默认）  R1，标普 500：逐项比较 T0–T9，按事先写定的规则定下文本配置 → configs/text_r2.yaml、results/round2/reaction_sp500.{md,json}，判定门 2A
  --smid    R3 / R4，DATASET 指定的中小盘数据集：比较训练集 U1–U3，出学习曲线和安慰剂 → results/round2/<数据集>/reaction.{md,json}，判定门 2C；
            选定训练集的样本外预测写到 pred_dir/<数据集>/value_<打分数据集>.parquet，供后面的步骤使用
评价口径：测试年 2018–2023，每月一个截面相关，跨月平均；一年里提高与否看该年各月的平均。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, guard, load_paths
from common import round2 as r2c
from common.encoders import encoders
from common.limits import MIN_MONTH
from models import value as mv
from models.text_config import load_text_config, save_text_config

OPEN_YEARS = tuple(y for y in r2c.VALUE_YEARS if y <= mv.LAST_OPEN_YEAR)          # 2017–2023：2017 年只给 2018 年的分组缩放当历史
MAIN, LATE, LLAMA = "pit4b_201312", "pit4b_201912", "llama3_base"
PLACEBO_NEAR_ZERO = 0.01                       # “接近 0”的操作定义：20 次打乱的平均 IC 绝对值不超过这个数，且没有一次达到真实值
REPRO_TOL = 0.002                              # T0 用 car01 重跑时，各年与第一轮记录的差
CURVE = (10_000, 20_000, 40_000)
SIZE, TIMING = {0: "小", 1: "中", 2: "大"}, {"pre_market": "盘前", "intraday": "盘中", "after_hours": "盘后"}


# ---------------------------------------------------------------- 评价
def monthly(ev: pl.DataFrame, preds: pl.DataFrame, col: str = "v", y: str | np.ndarray = "ret_d0", keep: pl.Expr | None = None, min_month: int = MIN_MONTH) -> pl.DataFrame:
    """每月的 Rank IC：year、month、ic。"""
    t = ev if isinstance(y, str) else ev.with_columns(pl.Series("_y", y).fill_nan(None))
    target = y if isinstance(y, str) else "_y"
    d = preds.filter(~pl.col("lead")).select("event_id", pl.col(col).alias("_s")).join(t, on="event_id").filter(pl.lit(True) if keep is None else keep)
    m, ic = mv.rank_ic(d["datetime"].to_numpy().astype("datetime64[M]"), d[["_s"]].to_numpy(), d[target].cast(pl.Float64).fill_null(np.nan).to_numpy(), min_month)
    return pl.DataFrame({"month": m.astype("datetime64[D]"), "ic": ic[:, 0]}, schema={"month": pl.Date, "ic": pl.Float64}).with_columns(pl.col("month").dt.year().alias("year")).filter(pl.col("ic").is_finite())


def summary(m: pl.DataFrame, years) -> dict:
    """月均 IC、按月的标准误，以及分年的平均。"""
    d = m.filter(pl.col("year").is_in(list(years)))
    ic = d["ic"].to_numpy()
    return {"ic": float(ic.mean()) if len(ic) else None, "se": float(ic.std(ddof=1) / np.sqrt(len(ic))) if len(ic) > 1 else None, "months": len(ic),
            "years": {int(y): float(x) for y, x in d.group_by("year").agg(pl.col("ic").mean()).sort("year").iter_rows()}}


def better(new: pl.DataFrame, old: pl.DataFrame, years, keep: float, min_years: int) -> dict:
    """取舍规则：月均 IC 至少提高 keep，并且至少 min_years 年提高。两者用同样的事件和月份。"""
    a, b = summary(new, years), summary(old, years)
    if a["months"] != b["months"] or not a["months"]:
        raise ValueError(f"cannot compare: {a['months']} and {b['months']} months")
    up = sum(a["years"][y] > b["years"][y] for y in b["years"])
    gain = a["ic"] - b["ic"]
    return {"gain": gain, "years_better": up, "years": len(b["years"]), "kept": bool(gain >= keep - 1e-12 and up >= min_years)}


def splits(ev: pl.DataFrame, preds: pl.DataFrame, years, min_month: int) -> dict:
    parts = {f"市值{n}": pl.col("size_tercile") == s for s, n in SIZE.items()} | {n: pl.col("timing") == t for t, n in TIMING.items()} | {"生物医药": pl.col("biotech"), "非生物医药": ~pl.col("biotech")}
    return {n: summary(monthly(ev, preds, keep=e, min_month=min_month), years) for n, e in parts.items()}


def placebo(ev: pl.DataFrame, preds: pl.DataFrame, years, min_month: int) -> list[float]:
    return [summary(monthly(ev, preds, col=c, min_month=min_month), years)["ic"] for c in preds.columns if c.startswith("p") and c[1:].isdigit()]


def near_zero(real: float, shuffled: list[float]) -> bool:
    return bool(abs(np.mean(shuffled)) <= PLACEBO_NEAR_ZERO and max(shuffled) < real)


# ---------------------------------------------------------------- R1：标普 500 上定文本配置
def ablation(ev: pl.DataFrame, roots: dict, n_shuffles: int = r2c.PLACEBO_RUNS, min_month: int = MIN_MONTH) -> dict:
    """返回 {"config", "steps", "decisions", …}。steps 的每一行都与当时保留下来的配置比较。"""
    ds, all_years, late_years = (r2c.SP500,), r2c.EVAL_YEARS, r2c.SELECTION_YEARS
    run = lambda cfg, **kw: mv.run(ev, cfg, ds, r2c.SP500, kw.pop("years", OPEN_YEARS), roots, min_month=min_month, **kw)[0]
    ic = lambda p, **kw: monthly(ev, p, min_month=min_month, **kw)
    plain = {"text_type": "head", "history": False, "peers": False, "scales": False}
    llama, main = {"encoder": LLAMA, "encoder_from_2020": LLAMA}, {"encoder": MAIN, "encoder_from_2020": MAIN}
    llama_all = {"blocks": [(LLAMA, OPEN_YEARS)], "control": True}
    steps, decisions, curves = [], {}, {}

    def record(name: str, what: str, m: pl.DataFrame, old: pl.DataFrame | None = None, rule: tuple | None = None, years=all_years) -> bool:
        row = {"step": name, "what": what, "eval": [min(years), max(years)], **summary(m, years)}
        if old is not None:
            row["versus"] = better(m, old, years, *(rule or (0.0, 0)))
            row["rule_applies"] = rule is not None
        steps.append(row); curves[name] = m
        return bool(rule and row["versus"]["kept"])

    t0 = ic(run(llama | plain, refit=False, **llama_all)); record("T0", "LLaMA3，512 token，第一轮的训练窗口", t0)
    t1 = ic(run(llama | plain, **llama_all)); record("T1", "T0 + 选完 λ 重新拟合（固定采用）", t1, t0)
    cfg = main | plain; best = ic(run(cfg)); record("T2", "编码器换成 PIT-4B 2013 年版（固定采用）", best, t1)
    rule = (r2c.KEEP, r2c.KEEP_YEARS)
    for name, what, change in (("T3", "读 2,048 token", {"text_type": "head2048"}), ("T4", "减公司历史", {"history": True}), ("T5", "减同季同业", {"peers": True}), ("T6", "分组缩放", {"scales": True})):
        if name == "T5" and not cfg["history"]:                                        # T5 定义在 T4 之上：减的是同业“减历史之后”的平均偏离
            steps.append({"step": name, "what": what, "skipped": "T4 没有保留"}); decisions[name] = False; continue
        new = ic(run(cfg | change)); decisions[name] = record(name, what, new, best, rule)
        if decisions[name]:
            cfg, best = cfg | change, new
    late = cfg | {"encoder_from_2020": LATE}
    m = ic(run(late)); decisions["T7"] = record("T7", "2020 年起换成 2019 年版", m, best, (r2c.LATE_KEEP, r2c.LATE_YEARS), late_years)
    if decisions["T7"]:
        cfg, best = late, m
    m = ic(run(cfg, blocks=[(cfg["encoder"], tuple(y for y in OPEN_YEARS if y < min(late_years))), (LLAMA, late_years)], control=True))
    decisions["T8"] = record("T8", "对照：2020 年起换成 LLaMA3-8B", m, best, (r2c.LLAMA_KEEP, r2c.LLAMA_YEARS), late_years)
    cut = encoders()[LLAMA].cutoff
    gap = m.join(best, on="month", suffix="_best").filter(pl.col("year").is_in(late_years)).with_columns((pl.col("ic") - pl.col("ic_best")).alias("gap"), (pl.col("month") <= cut).alias("seen"))
    llama_gap = {("before_cutoff" if s else "after_cutoff"): {"months": n, "gap": g} for s, n, g in gap.group_by("seen").agg(pl.len(), pl.col("gap").mean()).iter_rows()}
    cfg = cfg | {"llama3_secondary": decisions["T8"]}
    final = run(cfg); shuffled = placebo(ev, run(cfg, n_shuffles=n_shuffles), late_years, min_month)
    sel = summary(best, late_years)
    steps.append({"step": "T9", "what": f"最终配置，季度内打乱文本 {n_shuffles} 次", "eval": [min(late_years), max(late_years)], "ic": float(np.mean(shuffled)), "max": max(shuffled)})
    over = run(cfg, target="overnight")
    return {"config": cfg, "steps": steps, "decisions": decisions, "llama3_gap": llama_gap, "placebo": shuffled,
            "final": {"all": summary(best, all_years), "selection": sel, "fixed_lambda": summary(ic(final, col="v_fixed"), all_years), "splits": splits(ev, final, all_years, min_month),
                      "overnight_target": {"against_ret_d0": summary(ic(over), all_years), "against_overnight": summary(ic(over, y="overnight"), all_years)}},
            "gate_2a": {"ic": sel["ic"], "threshold": r2c.GATE_2A_IC, "ic_ok": bool(sel["ic"] >= r2c.GATE_2A_IC), "placebo_mean": float(np.mean(shuffled)), "placebo_ok": near_zero(sel["ic"], shuffled)}}


def reproduce_round1(ev: pl.DataFrame, paths: dict, roots: dict, recorded: dict, min_month: int = MIN_MONTH) -> dict:
    """T0 的训练目标换成第一轮的 car01，应重现第一轮记录的各年 IC。跨年的事件不参加训练，但参加评价，与第一轮相同。"""
    from models.ridge_suffstats import crosses_year
    lab = pl.read_parquet(paths["labels"], columns=["datetime", "instrument", "car01"]).filter(pl.col("datetime").dt.year() <= mv.LAST_OPEN_YEAR)
    days = pl.read_parquet(paths["labels"], columns=["datetime"])["datetime"].unique().sort().to_numpy().astype("datetime64[D]")
    y = ev.join(lab, on=["datetime", "instrument"], how="left", maintain_order="left")["car01"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    use = np.where(crosses_year(ev["datetime"].to_numpy().astype("datetime64[D]"), days, "car01"), np.nan, y)
    cfg = {"encoder": LLAMA, "encoder_from_2020": LLAMA, "text_type": "head", "history": False, "peers": False, "scales": False}
    p, _ = mv.run(ev, cfg, (r2c.SP500,), r2c.SP500, r2c.SELECTION_YEARS, roots, y=use, refit=False, blocks=[(LLAMA, r2c.SELECTION_YEARS)], control=True, min_month=min_month)
    now = summary(monthly(ev, p, y=y, min_month=min_month), r2c.SELECTION_YEARS)
    then = {w["test_year"]: w["targets"]["car01"]["test"]["rank_ic"]["mean"] for w in recorded["windows"] if w["test_year"] in r2c.SELECTION_YEARS}
    return {"now": now, "round1": then, "same": bool(then) and bool(all(abs(now["years"][y] - x) <= REPRO_TOL for y, x in then.items()))}


# ---------------------------------------------------------------- R3：中小盘
def subsample(ev: pl.DataFrame, n: int, seed: int = 0) -> np.ndarray:
    """训练目标：只保留随机的 n 个事件，其余为 NaN。同一个种子下小样本包含在大样本里。"""
    y = ev["ret_d0"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    can = np.flatnonzero(np.isfinite(y) & ~ev["duplicate"].to_numpy())
    drop = np.random.default_rng(seed).permutation(can)[n:]
    y[drop] = np.nan; y[ev["duplicate"].to_numpy()] = np.nan
    return y


def smid(ev: pl.DataFrame, cfg: dict, dataset: str, roots: dict, n_shuffles: int = r2c.PLACEBO_RUNS, curve=CURVE, min_month: int = MIN_MONTH) -> tuple[dict, dict[str, tuple[pl.DataFrame, dict]]]:
    """返回 (结果, {打分数据集: (预测, 报告)})。"""
    both = (r2c.SP500, dataset)
    run = lambda train, score=dataset, **kw: mv.run(ev, cfg, train, score, OPEN_YEARS, roots, min_month=min_month, **kw)
    ic = lambda p, **kw: monthly(ev, p, min_month=min_month, **kw)
    trains = {"U1": (r2c.SP500,), "U2": (dataset,), "U3": both}
    preds = {k: run(t) for k, t in trains.items()}
    m = {k: ic(p) for k, (p, _) in preds.items()}
    decision = better(m["U2"], m["U3"], r2c.EVAL_YEARS, r2c.KEEP, r2c.KEEP_YEARS)
    chosen = "U2" if decision["kept"] else "U3"; train = trains[chosen]
    sel = summary(m[chosen], r2c.SELECTION_YEARS)
    shuffled = placebo(ev, run(train, n_shuffles=n_shuffles)[0], r2c.SELECTION_YEARS, min_month)
    total = int((ev["ret_d0"].is_not_null() & ~ev["duplicate"]).sum())
    sizes = [n for n in curve if n < total]
    learning = [{"events": n, **{k: v for k, v in summary(ic(run(both, y=subsample(ev, n))[0]), r2c.EVAL_YEARS).items() if k != "years"}} for n in sizes]
    learning.append({"events": total, **{k: v for k, v in summary(m["U3"], r2c.EVAL_YEARS).items() if k != "years"}})
    res = {"dataset": dataset, "config": cfg, "train_sets": {k: {"train": list(trains[k]), "all": summary(x, r2c.EVAL_YEARS), "selection": summary(x, r2c.SELECTION_YEARS)} for k, x in m.items()},
           "u2_versus_u3": decision, "chosen": chosen, "train": list(train), "placebo": shuffled, "learning_curve": learning, "splits": splits(ev, preds[chosen][0], r2c.EVAL_YEARS, min_month),
           "fixed_lambda": summary(ic(preds[chosen][0], col="v_fixed"), r2c.EVAL_YEARS),
           "gate_2c": {"ic": sel["ic"], "threshold": r2c.GATE_2C_IC, "ic_ok": bool(sel["ic"] >= r2c.GATE_2C_IC), "years": sel["years"], "years_ok": bool(len(sel["years"]) == len(r2c.SELECTION_YEARS) and min(sel["years"].values()) > 0),
                       "placebo_mean": float(np.mean(shuffled)), "placebo_ok": near_zero(sel["ic"], shuffled)}}
    return res, {dataset: preds[chosen], r2c.SP500: run(train, r2c.SP500)}


def passed(gate: dict) -> bool:
    return all(v for k, v in gate.items() if k.endswith("_ok") and k != "placebo_ok") and gate["placebo_ok"]


# ---------------------------------------------------------------- 报告
fmt = lambda x: "—" if x is None else f"{x:+.3f}"
row = lambda *c: "| " + " | ".join(str(x) for x in c) + " |"


def years_table(rows: dict[str, dict]) -> list[str]:
    ys = sorted({y for r in rows.values() for y in r["years"]})
    return [row("", "月均 IC", "标准误", *ys), row("---", *["---:"] * (2 + len(ys))), *(row(n, fmt(r["ic"]), fmt(r["se"]).lstrip("+"), *(fmt(r["years"].get(y)) for y in ys)) for n, r in rows.items())]


def ablation_md(r: dict) -> str:
    g, c = r["gate_2a"], r["config"]
    L = ["# R1：标普 500 上定文本配置", "", "指标是样本外文本价值与 `ret_d0` 的月均 Rank IC。没有读任何公告后收益。", "",
         f"**判定门 2A：{'通过' if passed(g) else '不通过'}**。2020–2023 年月均 IC {fmt(g['ic'])}，门槛 {g['threshold']}；打乱文本后平均 {fmt(g['placebo_mean'])}。", "",
         "## 逐项比较", "", row("编号", "配置", "评价年份", "月均 IC", "与保留配置之差", "提高的年数", "取舍"), row("---", "---", "---", "---:", "---:", "---:", "---")]
    for s in r["steps"]:
        if "skipped" in s:
            L.append(row(s["step"], s["what"], "", "", "", "", f"跳过：{s['skipped']}")); continue
        v = s.get("versus")
        verdict = "" if not v else ("保留" if v["kept"] else "不保留") if s["rule_applies"] else "固定采用"
        verdict = verdict if s["step"] != "T8" or not v else ("列为确认期次要规格" if v["kept"] else "只作对照")
        L.append(row(s["step"], s["what"], "–".join(map(str, s["eval"])), fmt(s["ic"]), fmt(v["gain"]) if v else "", f"{v['years_better']}/{v['years']}" if v else "", verdict))
    f = r["final"]
    L += ["", f"选定的配置：`{json.dumps(c)}`", "", "## 最终配置", "", *years_table({"最终配置": f["all"], "固定 λ": f["fixed_lambda"], "改用 overnight 训练，对 ret_d0": f["overnight_target"]["against_ret_d0"], "改用 overnight 训练，对 overnight": f["overnight_target"]["against_overnight"], **f["splits"]}),
          "", "## LLaMA3 的优势在语料截止前后", "", "只作提示：截止之后只有几个月。", ""]
    L += [f"- {'截止之前' if k == 'before_cutoff' else '截止之后'}：{x['months']} 个月，平均差 {fmt(x['gap'])}" for k, x in sorted(r["llama3_gap"].items(), reverse=True)]
    if "round1" in r:
        q = r["round1"]
        L += ["", "## 与第一轮的核对", "", f"T0 改用 `car01`：{'与第一轮记录一致' if q['same'] else '**与第一轮记录不一致，先查明原因**' if q['round1'] else '没有第一轮的记录可比'}。", "", row("年", *q["round1"]), row("---", *["---:"] * len(q["round1"])), row("第一轮", *(fmt(x) for x in q["round1"].values())), row("现在", *(fmt(q["now"]["years"].get(int(y))) for y in q["round1"]))]
    return "\n".join(L) + "\n"


def smid_md(r: dict) -> str:
    g = r["gate_2c"]
    return "\n".join([f"# 中小盘的公告日反应：{r['dataset']}", "", "指标是样本外文本价值与 `ret_d0` 的月均 Rank IC。没有读任何公告后收益。", "",
                      f"**判定门 2C：{'通过' if passed(g) else '不通过'}**。2020–2023 年月均 IC {fmt(g['ic'])}，门槛 {g['threshold']}，每年为正：{'是' if g['years_ok'] else '否'}；打乱文本后平均 {fmt(g['placebo_mean'])}。", "",
                      "## 训练集", "", *years_table({f"{k}：{' + '.join(x['train'])}": x["all"] for k, x in r["train_sets"].items()}), "", f"采用 {r['chosen']}。U2 比 U3 高 {fmt(r['u2_versus_u3']['gain'])}，{r['u2_versus_u3']['years_better']}/{r['u2_versus_u3']['years']} 年更高。", "",
                      "## 学习曲线（合并训练）", "", row("训练事件", "月均 IC", "标准误"), row("---:", "---:", "---:"), *(row(f"{x['events']:,}", fmt(x["ic"]), fmt(x["se"]).lstrip("+")) for x in r["learning_curve"]), "",
                      "## 拆分", "", *years_table({"固定 λ": r["fixed_lambda"], **r["splits"]})]) + "\n"


def write_result(res: dict, md: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res | {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def pred_file(dataset: str, score: str) -> Path:
    return Path(load_paths(dataset)["round2"]["pred_dir"]) / dataset / f"value_{score}.parquet"


def main() -> None:
    from analysis.prereg import clean_code_commit
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smid", action="store_true"); ap.add_argument("--overwrite", action="store_true", help="重算已有的结果（先问用户）")
    args = ap.parse_args()
    commit, paths = clean_code_commit(), load_paths()
    if not args.smid:
        if paths["dataset"] != r2c.SP500:
            raise SystemExit(f"the text configuration is chosen on {r2c.SP500}; unset DATASET")
        out = ROOT / paths["round2"]["results"] / "reaction_sp500.json"; guard(out, args.overwrite)
        ev, roots = mv.in_years(mv.load_events((r2c.SP500,)), mv.LAST_OPEN_YEAR), mv.embedding_roots((r2c.SP500,))
        res = ablation(ev, roots)
        res["round1"] = reproduce_round1(ev, paths, roots, json.loads((ROOT / paths["results"] / "edgar" / "ridge" / "llama3_base__head.json").read_text()))
        write_result(res | {"code_commit": commit}, ablation_md(res), out)
        print(ablation_md(res))
        save_text_config(res["config"])                                               # 已有配置时拒绝：只定一次
        return
    d = paths["dataset"]
    if d == r2c.SP500:
        raise SystemExit("--smid needs DATASET set to a small-cap dataset")
    out = ROOT / paths["results"] / "reaction.json"; guard(out, args.overwrite)
    ev = mv.in_years(mv.load_events((r2c.SP500, d)), mv.LAST_OPEN_YEAR)
    res, preds = smid(ev, load_text_config(), d, mv.embedding_roots((r2c.SP500, d)))
    for score, (p, rep) in preds.items():
        f = pred_file(d, score); f.parent.mkdir(parents=True, exist_ok=True)
        p.write_parquet(f); f.with_suffix(".json").write_text(json.dumps(rep | {"code_commit": commit}, indent=1) + "\n")
    write_result(res | {"code_commit": commit}, smid_md(res), out)
    print(smid_md(res))


if __name__ == "__main__":
    main()
