"""选择期评估与确认期评估：选择规则、判定门 B1 / B2、预注册草稿，以及在合成数据上从草稿走到确认期。"""
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from analysis import confirm, prereg, selection as sel
from data.sue import SUE
from tests.synthetic import world

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 规则
def results(**t):
    """每个候选判定用的 t 值；键如 finbert_60、minilm_20，没写的为 0。系数与 t 同号。"""
    fm = lambda x: {"coef": None if x is None else x / 100, "t": x, "n": 100, "quarters": 16}
    return {m: {"events": 100, "first": "2020-01-02", "last": "2023-12-20", "link": fm(5.0), "placebo": fm(0.5),
                "drift": {y: {k: fm(t.get(f"{m.replace('-', '_')}_{y[-2:]}", 0.0)) for k in ("alone", "car01", "car01_sue")} for y in sel.WINDOWS}} for m in sel.MODELS}


@pytest.mark.parametrize("t, want, switched", [
    ({"finbert_60": 1.0}, ("finbert", "drift_2_60"), False),                                       # 默认最好
    ({"finbert_60": 1.0, "minilm_60": 1.49}, ("finbert", "drift_2_60"), False),                    # 高出不到 0.5：保留默认
    ({"finbert_60": 1.0, "minilm_60": 1.5}, ("minilm", "drift_2_60"), True),                       # 达到 0.5：替换
    ({"finbert_60": 1.0, "finbert_20": 1.4}, ("finbert", "drift_2_60"), False),                    # 漂移窗口同一条规则
    ({"finbert_60": 1.0, "finbert_20": 2.5}, ("finbert", "drift_2_20"), True),
    ({"finbert_60": 1.0, "tfidf_60": 1.6, "chronobert_20": 1.9}, ("chronobert", "drift_2_20"), True),       # 取最高的
    ({"finbert_60": -1.0, "minilm_60": None}, ("tfidf", "drift_2_60"), True)])                     # 没有 t 值的候选不会被选中
def test_primary_specification_rule(t, want, switched):
    c = sel.choose(results(**{"lm_dict_60": -9.0} | ({"finbert_20": -9.0, "chronobert_60": -9.0, "chronobert_20": -9.0, "minilm_20": -9.0, "llama3_base_60": -9.0, "llama3_base_20": -9.0,
                                                    "llama3_base_pca256_60": -9.0, "llama3_base_pca256_20": -9.0, "tfidf_20": -9.0, "lm_dict_20": -9.0} if t.get("finbert_60") == -1.0 else {}) | t))
    assert (c["model"], c["drift"]) == want and c["switched"] is switched


def test_the_default_needs_a_t_value():
    with pytest.raises(ValueError, match="default"):
        sel.choose(results(finbert_60=None))


def test_gate_b1_counts_four_embedding_models_on_the_primary_window():
    def gate(**t):
        r = results(**t)
        return sel.gate_b1(r, sel.choose(r))
    assert gate(finbert_60=2.0, minilm_60=0.1)["passed"]
    assert not gate(finbert_60=1.99, minilm_60=0.1)["passed"]                                       # t 不到 2
    g = gate(finbert_60=3.0, llama3_base_60=2.0, tfidf_60=2.0, lm_dict_60=2.0, minilm_20=2.0)       # 全维 LLaMA3、词袋、别的窗口都不算
    assert g["positive"] == ["finbert"] and g["t_ok"] and not g["models_ok"] and not g["passed"]
    assert gate(finbert_60=3.0, llama3_base_pca256_60=0.2)["positive"] == ["finbert", "llama3_base-pca256"]


def test_flags_point_to_a_broken_link_or_a_leak():
    r = results()
    assert sel.flags(r) == []
    r["minilm"]["link"]["t"], r["tfidf"]["placebo"]["t"] = 0.3, -2.4
    a, b = sel.flags(r)
    assert "MiniLM" in a and "car01" in a and "TF-IDF" in b and "安慰剂" in b


def test_events_without_a_label_are_split_into_unfinished_and_missing_prices(data):
    labels = pl.read_parquet(data[1]["labels"])
    days = labels["datetime"].unique().sort()
    t = pl.DataFrame({"day0": [days[-61], days[-60], days[-1], days[300]], "drift_2_60": [0.1, None, None, None], "group": [1, 1, 5, 5], "signal": 0.0, "car01": 0.0, "quarter": 1})
    m = confirm.measure(t, "drift_2_60", labels)
    assert (m["with_drift"], m["unfinished"], m["no_price"]) == (1, 2, 1)
    with pytest.raises(ValueError, match="before their window ends"):
        confirm.measure(t.with_columns(pl.lit(0.1).alias("drift_2_60")), "drift_2_60", labels)


@pytest.mark.parametrize("coef, t, s, passed, word", [(0.01, 1.65, 0.005, True, "通过"), (0.01, 1.64, 0.02, False, "未定"), (-0.01, -2.0, 0.02, False, "不为正"), (0.01, 3.0, 0.0049, False, "价差")])
def test_gate_b2(coef, t, s, passed, word):
    g = confirm.gate_b2({"pooled": {"coef": coef, "t": t}, "spread": {"spread": s}})
    assert g["passed"] is passed and word in g["outcome"]


def test_b2_wording_and_thresholds_are_those_of_the_plan():
    plan = (REPO / "docs/plan.md").read_text(encoding="utf-8")
    b2 = plan[plan.index("- **B2，确认期，只看主规格**"):plan.index("确认期只有约 11 个季度")]
    assert all(x in b2 for x in sel.B2_TEXT) and str(confirm.B2_T) in b2 and f"{confirm.B2_SPREAD:.1%}".rstrip("%") in b2
    assert (sel.SWITCH_T, sel.B1_T, sel.B1_MODELS, sel.DEFAULT) == (0.5, 2.0, 2, ("finbert", "drift_2_60"))


# ---------------------------------------------------------------- 合成数据：草稿 → 冻结 → 确认期
@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """一个临时仓库和一套合成数据。FinBERT 就是真信号，其余模型是它加噪声，LM 词典是纯噪声。"""
    root = tmp_path_factory.mktemp("repo")
    events, labels, pred, _ = world(end="2025-09-30", noise=0.01, react=0.02)          # 公告反应小一些，免得信号与 car01 几乎共线
    sue = pl.DataFrame({"cik": events["cik"], "period_end": events["fiscal_period_end"], "sue": np.random.default_rng(1).normal(size=len(events))}).with_columns(eps=0.0, eps_change=0.0, element=pl.lit("diluted"), filed=pl.col("period_end")).select(list(SUE))
    d = root / "data"; d.mkdir()
    for n, df in (("events", events), ("labels", labels), ("sue", sue)):
        df.write_parquet(d / f"{n}.parquet")
    for k, m in enumerate(sel.MODELS):
        e = np.random.default_rng(10 + k).normal(size=len(pred))
        s = {"finbert": 0 * e, "lm_dict": 1e6 * e}.get(m, 1.5 * e)
        p = pred.with_columns((pl.col("score") + pl.Series(s)).alias("score")).with_columns((pl.col("score") * 0.5).alias("score_fixed"))
        p.write_parquet(d / f"{m}__head.parquet"); p.filter(pl.col("datetime").dt.quarter() == 4).write_parquet(d / f"{m}__head__prev_q4.parquet")
    paths = {"filings": {"events": str(d / "events.parquet")}, "labels": str(d / "labels.parquet"), "sue": str(d / "sue.parquet"), "market_cap": str(d / "none.parquet"), "pred_dir": str(d), "results": "results"}
    (root / "docs").mkdir(); (root / "code.py").write_text("x = 1\n"); (root / ".gitignore").write_text("data/\n")
    def commit():
        for a in (["add", "-A"], ["commit", "-qm", "x"]):
            subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True); commit()
    return root, paths, commit


@pytest.fixture(scope="module")
def selected(data):
    return sel.run(data[1], "c" * 40)


def test_selection_on_synthetic_data(selected):
    r = selected["results"]
    assert set(r) == set(sel.MODELS) and all(x["first"] >= "2020-01-01" and x["last"] <= "2023-12-31" for x in r.values())
    assert r["finbert"]["drift"]["drift_2_60"]["car01"]["t"] > 5 and r["finbert"]["drift"]["drift_2_60"]["car01"]["quarters"] == 16
    assert r["finbert"]["link"]["t"] > 10 and abs(r["finbert"]["placebo"]["t"]) < 4 and abs(r["lm_dict"]["link"]["t"]) < 3
    assert selected["gate_b1"]["passed"] and any("LM 词典" in x and "car01" in x for x in selected["flags"])
    assert set(selected["fixed_lambda"]) == set(sel.MODELS) - {"lm_dict"}
    a, b = selected["fixed_lambda"]["finbert"]["drift_2_60"], r["finbert"]["drift"]["drift_2_60"]["car01"]
    assert a["t"] == pytest.approx(b["t"])                                                          # 只差一个倍数，季度内排名不变
    text = sel.report(selected)
    assert text.count("| FinBERT |") == 3 and "判定门 B1：通过" in text


def test_selection_ignores_everything_after_2023(data, selected, tmp_path):
    """把 2024 年起的漂移换成 inf：选择期的结果一个数都不变。"""
    paths = data[1]
    lab = pl.read_parquet(paths["labels"]).with_columns(pl.when(pl.col("datetime").dt.year() >= 2024).then(float("inf")).otherwise(pl.col(c)).alias(c) for c in ("drift_2_5", "drift_2_20", "drift_2_60"))
    lab.write_parquet(tmp_path / "labels.parquet")
    again = sel.run(paths | {"labels": str(tmp_path / "labels.parquet")}, "c" * 40)
    assert again["results"] == selected["results"] and again["choice"] == selected["choice"]


def test_candidates_must_cover_the_same_events(data, tmp_path):
    root, paths, _ = data
    for f in Path(paths["pred_dir"]).glob("*__head*.parquet"):
        df = pl.read_parquet(f); (df.filter(pl.col("datetime").dt.year() != 2022) if f.name == "tfidf__head.parquet" else df).write_parquet(tmp_path / f.name)
    with pytest.raises(ValueError, match="same events"):
        sel.run(paths | {"pred_dir": str(tmp_path)}, "c" * 40)


def test_from_draft_to_confirmation(data, selected):
    root, paths, commit = data
    draft, res = root / prereg.PREREG, root / "results/edgar"
    res.mkdir(parents=True); (res / "selection.json").write_text(sel.json.dumps(selected, default=float))
    draft.write_text(sel.prereg_text(selected), encoding="utf-8")
    meta, body = prereg.split(draft.read_text())
    assert meta["primary"]["model"] == selected["choice"]["model"] and meta["gate_b1"] == "passed" and meta["frozen_at"] is None and all(x in body for x in sel.B2_TEXT)
    commit()
    with pytest.raises(PermissionError, match="still a draft"):                                      # 草稿即使提交了也不放行
        confirm.run_primary(paths, "c" * 40, root)
    prereg.freeze(root); commit()
    with pytest.raises(SystemExit, match="primary specification first"):
        confirm.run_secondary(paths, "c" * 40, root)
    before = draft.read_text()
    with pytest.raises(FileNotFoundError):                                                           # 输入不全：不算动用
        confirm.run_primary(paths | {"labels": str(root / "data/none.parquet")}, "c" * 40, root)
    assert draft.read_text() == before
    r = confirm.run_primary(paths, "c" * 40, root)
    c = r["confirmation"]
    assert c["first"] >= "2024-01-01" and r["selection"]["last"] <= "2023-12-31" and r["gate_b2"]["passed"] and r["same_predictions"]
    assert c["unfinished"] > 0 and c["no_price"] == 0 and c["with_drift"] + c["unfinished"] == c["events"] and r["selection"]["with_drift"] == r["selection"]["events"]
    assert r["selection"]["fama_macbeth"]["t"] == pytest.approx(selected["choice"]["t"])
    md = (res / "confirmation/primary.md").read_text()
    assert r["prereg_commit"][:10] in md and "| 选择期 |" in md and "| 确认期 |" in md and (res / "confirmation" / f"{r['primary']['model']}__head__confirmation.png").exists()
    with pytest.raises(SystemExit, match="computed once"):                                          # 主规格只评估一次
        confirm.run_primary(paths, "c" * 40, root)
    with pytest.raises(PermissionError, match="uncommitted changes"):                                # 动用记录没提交，不能做下一次
        confirm.run_secondary(paths, "c" * 40, root)
    commit()
    s = confirm.run_secondary(paths, "c" * 40, root)
    assert len(s["results"]) == 13 and s["prereg_commit"] != r["prereg_commit"] and "不影响判定门" in (res / "confirmation/secondary.md").read_text()
    assert [x[:5] for x in draft.read_text().splitlines() if x.startswith(("| 1 |", "| 2 |", "| 3 |"))] == ["| 1 |", "| 2 |"]
