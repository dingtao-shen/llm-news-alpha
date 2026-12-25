"""选择期评估（docs/plan.md C5 第 6 项、E5）：在 2020–2023 年评估全部候选，按写定的规则选主规格，判断判定门 B1，写预注册草稿。

- 候选：七个文本信号 × 两个漂移窗口，都用验证年选的 λ。固定 λ 只作敏感性，不算候选。
- 每个候选算四样（季度 Fama–MacBeth，滞后 1 期）：对已实现 car01 的解释力（链路检查）；单独对漂移；控制 car01 后对漂移（判定用，
  另列加控 SUE 的结果）；对公告前收益 pre_20_2 的安慰剂检验。
- 主规格：默认 FinBERT × drift_2_60；所有候选里判定用 t 值最高的那个，比默认高出 0.5 以上才替换。
- 判定门 B1：主规格的漂移窗口上，至少两个嵌入模型的系数为正（LLaMA3 只算 PCA-256），并且主规格的 t 值不低于 2。
- 输出：results/edgar/selection.{json,md} 和 docs/prereg.md 草稿。草稿不会打开确认期：还要用户确认、冻结并提交。
运行：make selection
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import polars as pl

from analysis import prereg
from analysis.event_study import build_table, f, fama_macbeth, load_inputs, load_pred
from common import ROOT, guard, load_paths

TEXT_TYPE = "head"
EMBEDDINGS = {"finbert": "FinBERT", "minilm": "MiniLM", "chronobert": "ChronoBERT", "llama3_base-pca256": "LLaMA3 PCA-256"}      # B1 数的四个嵌入模型
MODELS = EMBEDDINGS | {"llama3_base": "LLaMA3 全维", "tfidf": "TF-IDF", "lm_dict": "LM 词典"}
WINDOWS = ("drift_2_60", "drift_2_20")
DEFAULT = ("finbert", "drift_2_60")
SWITCH_T = 0.5
B1_MODELS, B1_T = 2, 2.0
FLAG_T = 2.0                                      # 链路检查低于它、安慰剂绝对值高于它时提示先查错；只是提示，不是判定门
B2_TEXT = ("系数为正；", "带季度固定效应、按事件日聚类的混合回归 t 值不低于 1.65（单侧 5%）；", "五分位高低组的漂移价差不低于 0.5 个百分点。",
           "口径：回归只控制 `car01`；五分位断点用上一日历季度全部事件的分位数，第一季度按第 4 节第 11 项重新打分。")       # 与 docs/plan.md 第 6 节逐字一致（有测试）


def signal_name(model: str) -> str:
    return f"{model}__{TEXT_TYPE}"


# ---------------------------------------------------------------- 评估
def evaluate(table: pl.DataFrame) -> dict:
    fm = lambda y, *controls: fama_macbeth(table, y, ["signal", *controls])
    return {"events": len(table), "first": str(table["day0"].min()), "last": str(table["day0"].max()), "link": fm("car01"), "placebo": fm("pre_20_2"),
            "drift": {y: {"alone": fm(y), "car01": fm(y, "car01"), "car01_sue": fm(y, "car01", "sue")} for y in WINDOWS}}


def same_events(tables: dict[str, pl.DataFrame]) -> None:
    """候选之间比 t 值，前提是样本相同。"""
    first, ref = next(iter(tables.items()))
    for m, t in tables.items():
        if t["event_id"].to_list() != ref["event_id"].to_list():
            raise ValueError(f"{m} covers {len(t)} events and {first} covers {len(ref)}: candidates must be compared on the same events")


def tables_for(paths: dict, inputs: dict, period: str, access: prereg.Access | None = None, column: str = "score", models=tuple(MODELS)) -> dict[str, pl.DataFrame]:
    out = {m: build_table(signal_name(m), period, **inputs, **load_pred(paths, signal_name(m), column), access=access) for m in models}
    same_events(out)
    return out


def t_of(r: dict) -> float:
    return -math.inf if r["t"] is None or not math.isfinite(r["t"]) else r["t"]


def choose(results: dict) -> dict:
    """主规格选择规则。并列时保留默认。"""
    t = {(m, y): t_of(results[m]["drift"][y]["car01"]) for m in results for y in WINDOWS}
    if t[DEFAULT] == -math.inf:
        raise ValueError("the default specification has no t value")
    best = max(t, key=lambda k: (t[k], k == DEFAULT))
    lead = t[best] - t[DEFAULT]
    model, drift = best if lead >= SWITCH_T else DEFAULT
    return {"model": model, "drift": drift, "t": t[model, drift], "default_t": t[DEFAULT], "best": list(best), "best_t": t[best], "lead": lead, "switched": (model, drift) != DEFAULT}


def gate_b1(results: dict, choice: dict) -> dict:
    coef = {m: results[m]["drift"][choice["drift"]]["car01"]["coef"] for m in EMBEDDINGS}
    positive = [m for m, c in coef.items() if c is not None and c > 0]
    return {"positive": positive, "models_ok": len(positive) >= B1_MODELS, "t": choice["t"], "t_ok": choice["t"] >= B1_T, "passed": len(positive) >= B1_MODELS and choice["t"] >= B1_T}


def flags(results: dict) -> list[str]:
    out = [f"{MODELS[m]}：对已实现 `car01` 的解释力不明显（t {f(r['link']['t'], 't')}），先查对齐、键和聚合" for m, r in results.items() if t_of(r["link"]) < FLAG_T]
    return out + [f"{MODELS[m]}：对公告前收益的安慰剂检验不接近零（t {f(r['placebo']['t'], 't')}），先查有没有泄漏" for m, r in results.items() if abs(r["placebo"]["t"] or 0) >= FLAG_T]


# ---------------------------------------------------------------- 报告与草稿
def line(*c) -> str:
    return "| " + " | ".join(str(x) for x in c) + " |"


def pair(r: dict) -> str:
    return f"{f(r['coef'])} ({f(r['t'], 't')})"


def candidate_table(results: dict) -> list[str]:
    L = [line("模型", "漂移窗口", "控制 `car01`：系数", "t", "单独", "加控 SUE", "链路检查", "安慰剂", "事件", "季度"), line(*["---"] * 10)]
    for y in WINDOWS:
        for m, r in results.items():
            d = r["drift"][y]; c = d["car01"]
            L.append(line(MODELS[m], f"`{y}`", f(c["coef"]), f(c["t"], "t"), pair(d["alone"]), pair(d["car01_sue"]), pair(r["link"]), pair(r["placebo"]), f"{c['n']:,}", c["quarters"]))
    return L


NOTE = "系数是信号从季度内最低排名到最高排名对应的收益差，括号里是 t 值；季度 Fama–MacBeth，Newey–West 滞后 1 期。链路检查的被解释变量是 `car01`，安慰剂是 `pre_20_2`。"


def spec_text(model: str, drift: str) -> str:
    return f"{MODELS[model]} × `{drift}`，控制 `car01`"


def choice_text(c: dict) -> list[str]:
    best = spec_text(*c["best"])
    why = f"比默认高出 {c['lead']:.2f}，达到 {SWITCH_T} 的替换门槛，所以替换默认规格" if c["switched"] else "就是默认规格" if tuple(c["best"]) == DEFAULT else f"只比默认高出 {c['lead']:.2f}，没有达到 {SWITCH_T} 的替换门槛，所以保留默认规格"
    L = [f"- 默认规格：{spec_text(*DEFAULT)}，t = {f(c['default_t'], 't')}。", f"- t 值最高的候选：{best}，t = {f(c['best_t'], 't')}；{why}。", f"- **主规格：{spec_text(c['model'], c['drift'])}**，t = {f(c['t'], 't')}。"]
    return L + (["- 这个 t 值是从 14 个候选里挑出的最大值，会偏高；要以确认期的结果为准。"] if c["switched"] else [])


def b1_text(g: dict, drift: str) -> list[str]:
    mark = lambda ok: "满足" if ok else "不满足"
    return [f"- 至少 {B1_MODELS} 个嵌入模型在控制 `car01` 后对 `{drift}` 的系数为正：{len(g['positive'])} 个（{'、'.join(MODELS[m] for m in g['positive']) or '无'}），{mark(g['models_ok'])}。",
            f"- 主规格的 t 值不低于 {B1_T:g}：{f(g['t'], 't')}，{mark(g['t_ok'])}。", f"- **判定门 B1：{'通过' if g['passed'] else '不通过'}**"]


def report(res: dict) -> str:
    r = res["results"]; one = next(iter(r.values()))
    L = ["# 选择期评估", "", f"{one['events']:,} 个事件，{one['first']} 至 {one['last']}；代码提交 `{res['code_commit'][:10]}`。没有读取 2024 年起事件的漂移。", "", "## 全部候选", "", NOTE, "", *candidate_table(r),
         "", "## 主规格", "", *choice_text(res["choice"]), "", "## 判定门 B1", "", *b1_text(res["gate_b1"], res["choice"]["drift"]), "", "## 自查", ""]
    L += [f"- {x}" for x in res["flags"]] or [f"- 全部候选的链路检查 t 不低于 {FLAG_T:g}，安慰剂 t 的绝对值低于 {FLAG_T:g}。"]
    L += ["", "## 敏感性：固定相对 λ = 10", "", "不算候选，不参与选择和判定。LM 词典没有 λ。", "", line("模型", *(f"`{y}`" for y in WINDOWS)), line(*["---"] * (1 + len(WINDOWS)))]
    L += [line(MODELS[m], *(pair(x[y]) for y in WINDOWS)) for m, x in res["fixed_lambda"].items()]
    return "\n".join(L) + "\n"


def prereg_text(res: dict) -> str:
    c, g = res["choice"], res["gate_b1"]
    meta = prereg.draft_meta({"model": c["model"], "text_type": TEXT_TYPE, "target": "car01", "drift": c["drift"], "controls": ["car01"], "lambda_mode": "validation"}, g["passed"])
    L = ["", "# 预注册", "", "`frozen_at` 为空时是草稿。冻结并提交之后，文件头里的规格、时期和判定门结果不能再改。", "", "## 1. 选择期结果（全部候选）", "", NOTE, "", *candidate_table(res["results"]), "",
         "## 2. 主规格的确定", "", *choice_text(c), *b1_text(g, c["drift"]), "", "## 3. 判定门 B2 的判定方式", "", "确认期，只看主规格。以下照抄 `docs/plan.md` 第 6 节，其中的章节号都指那份文件：", "", *(f"- {x}" for x in B2_TEXT), "",
         prereg.LOG_HEADING, "", line("序号", "日期", "规格", "目的", "结果文件", "提交"), line(*["---"] * 6)]
    return prereg.join(meta, "\n".join(L) + "\n")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pred_hashes(paths: dict, model: str) -> dict:
    return {x: sha256(Path(paths["pred_dir"]) / f"{signal_name(model)}{x}.parquet") for x in ("", "__prev_q4")}


def run(paths: dict, code_commit: str) -> dict:
    inputs = load_inputs(paths)
    results = {m: evaluate(t) for m, t in tables_for(paths, inputs, "selection").items()}
    fixed = tables_for(paths, inputs, "selection", column="score_fixed", models=[m for m in MODELS if m != "lm_dict"])
    choice = choose(results)
    return {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_commit": code_commit, "results": results, "choice": choice, "gate_b1": gate_b1(results, choice), "flags": flags(results),
            "fixed_lambda": {m: {y: fama_macbeth(t, y, ["signal", "car01"]) for y in WINDOWS} for m, t in fixed.items()}, "pred_sha256": {m: pred_hashes(paths, m) for m in MODELS}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true", help="重写还没有冻结的草稿（先问用户）")
    args = ap.parse_args()
    draft = ROOT / prereg.PREREG
    guard(draft, args.overwrite)
    if draft.exists() and prereg.is_frozen(prereg.split(draft.read_text(encoding="utf-8"))[0]):
        raise SystemExit(f"{prereg.PREREG} is frozen and cannot be rewritten")
    paths = load_paths()
    res = run(paths, prereg.clean_code_commit())
    out = ROOT / paths["results"] / "edgar"; out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "selection.md").write_text(report(res), encoding="utf-8")
    draft.write_text(prereg_text(res), encoding="utf-8")
    print("\n".join([*choice_text(res["choice"]), *b1_text(res["gate_b1"], res["choice"]["drift"]), *(f"- 先查错：{x}" for x in res["flags"])]))
    print(f"-> {out / 'selection.md'}, {draft}\nstop here: the user decides whether to freeze the primary specification")


if __name__ == "__main__":
    main()
