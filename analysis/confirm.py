"""确认期评估（docs/plan.md E6）：过确认期锁，先记录动用再计算。

- make confirm：只评估主规格，一次；给出判定门 B2 的三项指标，并与选择期并列。结果文件已存在时拒绝再跑。
- make confirm-secondary：主规格评估过之后，其余候选出一张次要结果表，不影响判定。
每次运行都会在 docs/prereg.md 追加一行动用记录，提交之后才能做下一次。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import polars as pl

from analysis import prereg
from analysis.event_study import build_table, f, fama_macbeth, load_inputs, load_pred, pooled, spread, study
from analysis.selection import MODELS, WINDOWS, line, pred_hashes, signal_name, spec_text, tables_for
from common import ROOT, load_paths
from models.labels import WINDOWS as LABEL_WINDOWS

B2_T, B2_SPREAD = 1.65, 0.005


def measure(table: pl.DataFrame, drift: str, labels: pl.DataFrame) -> dict:
    """判定门 B2 用的混合回归与五分位价差；Fama–MacBeth 只作参考。没有漂移标签的事件分成两类：窗口还没走完、缺价格。"""
    s = spread(table, drift)
    days = labels["datetime"].unique().sort()
    unfinished = table.filter(pl.col("day0") > days[-1 - LABEL_WINDOWS[drift][1]])
    if len(unfinished.drop_nulls(drift)):
        raise ValueError(f"{drift}: events have a label before their window ends")
    with_drift = len(table.drop_nulls(drift))
    return {"events": len(table), "with_drift": with_drift, "unfinished": len(unfinished), "no_price": len(table) - with_drift - len(unfinished), "first": str(table["day0"].min()), "last": str(table["day0"].max()), "pooled": pooled(table, drift, ["signal", "car01"]),
            "fama_macbeth": fama_macbeth(table, drift, ["signal", "car01"]), "spread": s}


def gate_b2(m: dict) -> dict:
    coef, t, s = m["pooled"]["coef"], m["pooled"]["t"], m["spread"]["spread"]
    if coef is None or s is None:
        raise ValueError("gate B2 needs a pooled coefficient and a quintile spread; the confirmation sample is too small")
    ok = {"coef_positive": coef > 0, "t_ok": t >= B2_T, "spread_ok": s >= B2_SPREAD}
    passed = all(ok.values())
    outcome = "通过" if passed else "不通过：系数不为正" if coef <= 0 else "未定：系数为正但不显著" if t < B2_T else "不通过：显著为正，但五分位价差不到 0.5 个百分点（第 6 节的去向表没有这种情形，由用户决定）"
    return ok | {"passed": passed, "outcome": outcome}


HEAD = ("事件", "有漂移标签", "窗口未走完", "缺价格", "混合回归系数", "t（按日聚类）", "五分位高 − 低", "t", "Fama–MacBeth 系数", "t")


def cells(m: dict) -> list[str]:
    p, b, s = m["pooled"], m["fama_macbeth"], m["spread"]
    return [f"{m['events']:,}", f"{m['with_drift'] / m['events']:.1%}", f"{m['unfinished']:,}", f"{m['no_price']:,}", f(p["coef"]), f(p["t"], "t"), f(s["spread"]), f(s["t"], "t"), f(b["coef"]), f(b["t"], "t")]


def stamp(access: prereg.Access, code_commit: str) -> dict:
    return {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "prereg_commit": access.prereg_commit, "freeze_commit": access.freeze_commit, "code_commit": code_commit, "primary": access.primary}


def header(res: dict) -> str:
    return f"预注册提交 `{res['prereg_commit'][:10]}`（冻结于 `{res['freeze_commit'][:10]}`），代码提交 `{res['code_commit'][:10]}`。回归控制 `car01`，漂移减 SPY 同期收益。"


def primary_report(res: dict, figure: str) -> str:
    p, g = res["primary"], res["gate_b2"]; mark = lambda ok: "满足" if ok else "不满足"
    c = res["confirmation"]
    return "\n".join([f"# 确认期主结果：{spec_text(p['model'], p['drift'])}", "", header(res), "", "## 判定门 B2", "", f"- 系数为正：{f(c['pooled']['coef'])}，{mark(g['coef_positive'])}。",
                      f"- 混合回归 t 值不低于 {B2_T}：{f(c['pooled']['t'], 't')}，{mark(g['t_ok'])}。", f"- 五分位价差不低于 0.5 个百分点：{f(c['spread']['spread'])}，{mark(g['spread_ok'])}。", f"- **{g['outcome']}**", "",
                      "## 选择期与确认期", "", line("时期", *HEAD), line(*["---"] * (1 + len(HEAD))), line("选择期", *cells(res["selection"])), line("确认期", *cells(c)), "",
                      f"缺价格的多是已退市的公司，所以结果带有幸存者偏差。确认期事件从 {c['first']} 到 {c['last']}。",
                      f"预测文件与选择期评估时{'相同' if res['same_predictions'] else '**不同**，要先查明原因'}。", f"分年、分时段、分市值的结果和累计收益路径见 [{figure}]({figure})。"]) + "\n"


def secondary_report(res: dict) -> str:
    return "\n".join(["# 确认期次要结果：其余候选", "", "**次要结果，不影响判定门 B2。** " + header(res), "", line("模型", "漂移窗口", *HEAD), line(*["---"] * (2 + len(HEAD))),
                      *(line(MODELS[r["model"]], f"`{r['drift']}`", *cells(r)) for r in res["results"])]) + "\n"


def save(out: Path, res: dict, text: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")


def once(out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} already exists: each confirmation result is computed once")


def run_primary(paths: dict, code_commit: str, root: Path = ROOT) -> dict:
    res_dir = root / paths["results"] / "edgar"; out = res_dir / "confirmation" / "primary.json"
    once(out)
    p = prereg.check_lock(root).primary
    name = signal_name(p["model"])
    inputs, pred = load_inputs(paths), load_pred(paths, name)                                  # 先确认输入都在，再记录动用
    before = json.loads((res_dir / "selection.json").read_text(encoding="utf-8"))["pred_sha256"][p["model"]]
    access = prereg.open_confirmation(f"{name} × {p['drift']}", "主规格，判定门 B2", str(out.relative_to(root)), root)
    table = build_table(name, "confirmation", **inputs, **pred, access=access)
    m = measure(table, p["drift"], inputs["labels"])
    res = stamp(access, code_commit) | {"confirmation": m, "selection": measure(build_table(name, "selection", **inputs, **pred), p["drift"], inputs["labels"]), "gate_b2": gate_b2(m), "same_predictions": before == pred_hashes(paths, p["model"])}
    study(name, "confirmation", table, inputs["labels"], out.parent)
    save(out, res, primary_report(res, f"{name}__confirmation.md"))
    return res


def run_secondary(paths: dict, code_commit: str, root: Path = ROOT) -> dict:
    out = root / paths["results"] / "edgar" / "confirmation" / "secondary.json"
    once(out)
    if not out.with_name("primary.json").exists():
        raise SystemExit("evaluate the primary specification first (`make confirm`)")
    p = prereg.check_lock(root).primary
    inputs = load_inputs(paths)
    for m in MODELS:
        load_pred(paths, signal_name(m))
    access = prereg.open_confirmation("其余 13 个候选", "次要结果，不影响判定", str(out.relative_to(root)), root)
    tables = tables_for(paths, inputs, "confirmation", access)
    res = stamp(access, code_commit) | {"results": [{"model": m, "drift": y, **measure(tables[m], y, inputs["labels"])} for y in WINDOWS for m in MODELS if (m, y) != (p["model"], p["drift"])]}
    save(out, res, secondary_report(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--secondary", action="store_true", help="其余候选的次要结果表")
    args = ap.parse_args()
    paths, commit = load_paths(), prereg.clean_code_commit()
    with prereg.refusal_as_message():
        res = (run_secondary if args.secondary else run_primary)(paths, commit)
    print(f"{len(res['results'])} secondary specifications evaluated" if args.secondary else f"gate B2: {res['gate_b2']['outcome']}")
    print(f"this use is logged in {prereg.PREREG}; commit it together with results/edgar/confirmation before anything else")


if __name__ == "__main__":
    main()
