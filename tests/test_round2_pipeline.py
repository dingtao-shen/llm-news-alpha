"""第二轮从标签到选择期评估：在合成数据上用真实入口走一遍（infra/e2e_small_r2.py，不含 GPU），再逐项检查漂移评估的规则。"""
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

import common
from analysis import drift_r2 as dr
from analysis import prereg, reaction
from common import load_paths
from common import round2 as r2c
from infra import e2e_small_r2 as e2e
from models import value as mv


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """整条流程只跑一次，后面的测试只读它的产物。"""
    run = tmp_path_factory.mktemp("r2"); mp = pytest.MonkeyPatch()
    mp.setenv("PATHS_FILE", str(e2e.make_config(run))); mp.delenv("DATASET", raising=False); load_paths.cache_clear()
    e2e.build_world(load_paths)
    for _, module, argv, dataset in e2e.steps(run, gpu=False):
        mp.setenv("DATASET", dataset) if dataset else mp.delenv("DATASET", raising=False)
        load_paths.cache_clear()
        try:
            e2e.run_step(run, module, argv, mp.setattr)
        except SystemExit as e:
            assert not e.code, f"{module} {argv}: {e}"
    mp.delenv("DATASET", raising=False); load_paths.cache_clear()
    yield run
    mp.undo(); load_paths.cache_clear()


@pytest.fixture
def result(world):
    return lambda name: json.loads((world / "results/round2" / name).read_text(encoding="utf-8"))


def test_planted_effects_are_found_and_nothing_else(world):
    assert e2e.problems(world) == []


def test_nothing_is_written_outside_the_run(world):
    assert not (common.ROOT / "configs/text_r2.yaml").exists() and not (common.ROOT / prereg.ROUND2.file).is_relative_to(common.ROOT)
    assert (world / "text_r2.yaml").exists() and (world / "prereg_round2.md").exists()


def test_reports_are_complete(world, result):
    a, s = result("reaction_sp500.json"), result("edgar8k_smid_full/selection.json")
    assert [x["step"] for x in a["steps"]] == [f"T{i}" for i in range(10)] and len(a["placebo"]) == len(s["placebo"]) == r2c.PLACEBO_RUNS
    assert set(a["final"]["all"]["years"]) == {str(y) for y in r2c.EVAL_YEARS} and s["main"]["recomputed"]["gross"] == pytest.approx(s["main"]["gross"])
    assert set(s["secondary"]["windows"]) == {"drift_1_1", "drift_1_20", "drift_1_60"} and set(s["signals"]) == set(dr.SIGNALS)
    assert s["coverage"]["last"] < "2024-01-01" and s["coverage"]["tradable"] < s["coverage"]["events"]
    for f in ("reaction_sp500.md", "edgar8k_smid_full/reaction.md", "edgar8k_smid_full/selection.md"):
        text = (world / "results/round2" / f).read_text(encoding="utf-8")
        assert "判定门 2" in text and "nan" not in text.lower() and "None" not in text


def test_the_confirmation_period_stays_closed(world):
    with pytest.raises(PermissionError, match="locked"):
        dr.read_events(r2c.SMID, 2024)
    (world / "results/round2/edgar8k_smid_full/confirmation").mkdir(exist_ok=True); (world / "results/round2/edgar8k_smid_full/confirmation/primary.json").touch()
    with pytest.raises(PermissionError, match="PATHS_FILE is set"):
        dr.run_secondary(r2c.SMID, "x")
    (world / "results/round2/edgar8k_smid_full/confirmation/primary.json").unlink()
    with pytest.raises(PermissionError, match="PATHS_FILE is set"):
        dr.run_confirm(r2c.SMID, "x")


def test_values_from_another_configuration_are_refused(world):
    from models.text_config import load_text_config
    c, train = load_text_config(), json.loads((world / "results/round2/edgar8k_smid_full/reaction.json").read_text())["train"]
    assert len(dr.load_values(r2c.SMID, r2c.SMID, c, train))
    for cfg, t in ((c | {"peers": not c["peers"]}, train), (c, ["edgar8k"])):
        with pytest.raises(SystemExit, match="another text configuration"):
            dr.load_values(r2c.SMID, r2c.SMID, cfg, t)
    spec = dr.primary_spec(c, train, "simple")
    dr.check_spec(spec, c, train)
    with pytest.raises(SystemExit, match="history"):
        dr.check_spec(spec, c | {"history": not c["history"]}, train)


def state(last_year, access=None):
    ev, big, counts, days = dr.inputs(r2c.SMID, last_year, access)
    from models.text_config import load_text_config
    train = json.loads((dr.results_dir(r2c.SMID) / "reaction.json").read_text())["train"]
    return ev, big, counts, days, load_text_config(), train


def test_two_step_version_runs_end_to_end(world, result):
    ev, big, counts, days, cfg, train = state(2023)
    v, w = dr.load_values(r2c.SMID, r2c.SMID, cfg, train), dr.load_values(r2c.SMID, r2c.SP500, cfg, train)
    rng = np.random.default_rng(0); fake = v.drop("v", "v_fixed").with_columns(pl.Series(f"p{k:02d}", rng.permutation(v["v"].to_numpy())) for k in range(3))
    r, one = (dr.selection(ev, v, fake, big, w, counts, days, k) for k in ("two_step", "simple"))
    assert r["main"]["gross"] == pytest.approx(one["secondary"]["two_step"]["gross"]) and r["secondary"]["simple"]["gross"] == pytest.approx(one["main"]["gross"]) != r["main"]["gross"]
    done = result("edgar8k_smid_full/selection.json"); assert done["main"]["gross"] == pytest.approx({"two_step": r, "simple": one}[done["version"]]["main"]["gross"])
    assert max(r["placebo"]) < r["main"]["gross"] and not r["gate_2d"]["passed"] and r["speeds"][2023]["theta"]["after_hours"] > 0       # 只打乱了 3 次，不算数
    late = {y: m for y, m in r["speeds"].items() if y >= 2020}
    assert all(abs(m["theta0"] - e2e.SPEED) < 0.08 for m in late.values())


def test_selection_does_not_depend_on_confirmation_data(world):
    a = dr.read_events(r2c.SMID, 2023); assert a["datetime"].max().year == 2023
    access = prereg.Access({}, "x", "x"); b = dr.read_events(r2c.SMID, 2024, access)
    assert b["datetime"].max().year == 2024 and b.filter(pl.col("datetime").dt.year() <= 2023).equals(a)
    assert mv.in_years(mv.load_events((r2c.SP500, r2c.SMID)), mv.LAST_OPEN_YEAR)["datetime"].max().year == 2023


def test_confirmation_entries_compute_once_with_the_registered_specification(world, monkeypatch, result):
    """锁换成放行的替身，只检查过锁之后的计算：主规格、次要结果、LLaMA3。"""
    spec = prereg.split((world / "prereg_round2.md").read_text(encoding="utf-8"))[0]["primary"]; used = []
    access = prereg.Access(spec, "p" * 40, "f" * 40)
    monkeypatch.setattr(r2c, "VALUE_YEARS", tuple(range(2017, 2025))); monkeypatch.setattr(dr, "CONFIRM_YEARS", (2024,)); monkeypatch.setattr(dr, "ROOT", world)
    monkeypatch.setattr(prereg, "check_lock", lambda *a: access); monkeypatch.setattr(prereg, "open_confirmation", lambda *a: used.append(a[:3]) or access)
    monkeypatch.setattr(dr, "require_gate_2d", lambda d: result("edgar8k_smid_full/selection.json")); monkeypatch.setattr(dr, "frozen_spec", lambda d: access)
    dr.run_confirm(r2c.SMID, "c" * 40); r = result("edgar8k_smid_full/confirmation/primary.json")
    assert r["coverage"]["first"] >= "2024-01-01" and r["gate_2e"]["passed"] and r["main"]["recomputed"]["n"] == r["main"]["n_long"] + r["main"]["n_short"] and len(used) == 1
    with pytest.raises(SystemExit, match="already exists"):
        dr.run_confirm(r2c.SMID, "c" * 40)
    monkeypatch.setitem(spec, "llama3_secondary", True)
    dr.run_secondary(r2c.SMID, "c" * 40); s = result("edgar8k_smid_full/confirmation/secondary.json")
    assert s["signals"]["signal"]["gross"] == pytest.approx(r["main"]["gross"]) and s["llama3"]["gross"] > 0 and s["llama3"]["gross"] != s["signals"]["signal"]["gross"] and len(used) == 2
    v = dr.confirmation_values(r2c.SMID, spec); monkeypatch.setattr(dr, "load_values", lambda *a: v.with_columns(pl.col("v") + 1e-3))
    with pytest.raises(ValueError, match="differ from those used in the selection"):
        dr.confirmation_values(r2c.SMID, spec)


# ---------------------------------------------------------------- 规则与估计
def test_keep_rule_needs_both_size_and_years():
    m = lambda xs: pl.DataFrame({"month": [dt.date(2018 + i, 1, 1) for i in range(6)], "ic": xs, "year": range(2018, 2024)}, schema_overrides={"ic": pl.Float64})
    old = m([0.1] * 6); b = lambda xs: reaction.better(m(xs), old, r2c.EVAL_YEARS, 0.005, 4)
    assert b([0.105] * 6)["kept"] and not b([0.104] * 6)["kept"]
    assert not b([0.2, 0.2, 0.2, 0.09, 0.09, 0.09])["kept"] and b([0.2, 0.2, 0.2, 0.11, 0.09, 0.09])["years_better"] == 4
    with pytest.raises(ValueError, match="cannot compare"):
        reaction.better(m([0.1] * 6).head(5), old, r2c.EVAL_YEARS, 0.005, 4)


def test_placebo_near_zero_rule():
    assert reaction.near_zero(0.1, [0.01, -0.01, 0.005]) and not reaction.near_zero(0.1, [0.03, 0.02]) and not reaction.near_zero(0.01, [0.012, -0.012])


def test_learning_curve_samples_are_nested():
    ev = pl.DataFrame({"ret_d0": [0.01 * i if i % 7 else None for i in range(100)], "duplicate": [i % 10 == 0 for i in range(100)]})
    a, b = reaction.subsample(ev, 20), reaction.subsample(ev, 50)
    ia, ib = set(np.flatnonzero(np.isfinite(a))), set(np.flatnonzero(np.isfinite(b)))
    assert len(ia) == 20 and len(ib) == 50 and ia < ib and not any(i % 10 == 0 for i in ib)


def frame(n=4000, seed=0, effect=0.01, cost=10.0):
    rng = np.random.default_rng(seed); s = rng.normal(size=n)
    day = [dt.date(2020, 1, 1) + dt.timedelta(days=int(x)) for x in np.sort(rng.integers(0, 1400, n))]
    g = np.clip((np.argsort(np.argsort(s)) * 5 // n) + 1, 1, 5)
    return pl.DataFrame({"datetime": day, "g_signal": g, "drift_1_5": effect * (g - 3) / 4 + rng.normal(0, 0.03, n), "tradable": True, "cost_bp": cost})


def test_net_spread_arithmetic():
    d = frame(); m = dr.spread(d)
    top, bot = (d.filter(pl.col("g_signal") == g)["drift_1_5"].mean() for g in (5, 1))
    assert m["gross"] == pytest.approx(top - bot) and m["long"] == pytest.approx(top) and m["short"] == pytest.approx(-bot)
    assert m["cost"] == pytest.approx(4 * 10 / 1e4) and m["borrow"] == pytest.approx(0.003 * 5 / 252) and m["net"] == pytest.approx(m["gross"] - 0.004 - 0.003 * 5 / 252)
    assert m["net_by_cost"]["2.0"] == pytest.approx(m["gross"] - 0.008 - m["borrow"]) and m["t"] == pytest.approx(m["gross"] / max(m["se_day"], m["se_month"]))
    late = d.with_columns(pl.when(pl.int_range(pl.len()) < 2000).then(False).otherwise(True).alias("tradable"))
    assert dr.spread(late)["n_long"] == late.filter(pl.col("tradable") & (pl.col("g_signal") == 5)).height                    # 来不及建仓的不进组合
    assert dr.spread(d.head(8))["gross"] is None


@pytest.mark.parametrize("change, ok", [({}, True), ({"t": 1.99}, False), ({"net": -0.0001}, False)])
def test_gate_2d_needs_every_condition(change, ok):
    m = {"gross": 0.006, "t": 2.0, "net": 0.002} | change; inc = {"increment": 0.0001}
    assert dr.gate_2d(m, inc, [0.0] * 19 + [0.006])["passed"] is ok
    assert not dr.gate_2d(m, {"increment": -0.0001}, [0.0] * 20)["passed"] and not dr.gate_2d(m, inc, [0.0] * 18 + [0.007] * 2)["passed"] and not dr.gate_2d(m, inc, [0.0] * 19)["passed"]


def test_gate_2e_outcomes():
    g = lambda **k: dr.gate_2e({"gross": 0.004, "t": 1.7, "net": 0.001} | k)
    assert g()["passed"] and "未定" in g(t=1.6)["outcome"] and "不为正" in g(gross=-0.001, t=-0.5)["outcome"] and "扣成本" in g(net=-0.001)["outcome"]


def test_prior_rank_uses_only_the_previous_quarter():
    d = pl.DataFrame({"datetime": [dt.date(2020, 2, 1)] * 40 + [dt.date(2020, 5, 1)] * 40, "x": [float(i) for i in range(40)] + [39.5] * 39 + [None]})
    r = dr.prior_rank(d, "x")
    assert r[:40].null_count() == 40 and r[40] == 1.0 and r[79] is None
    lead = pl.DataFrame({"datetime": [dt.date(2019, 11, 1)] * 40, "signal": [float(i) for i in range(40)]})
    assert dr.prior_rank(d, "x", lead)[19] == pytest.approx(0.5)                                            # 第一季度用当年模型打分的上年第四季度


# ---------------------------------------------------------------- 第二轮的锁
ROUND2_KEYS = prereg.ROUND2.spec_keys


def test_round_two_lock_and_gate(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.delenv("PATHS_FILE", raising=False); monkeypatch.delenv("DATASET", raising=False); load_paths.cache_clear()
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)
    git("init", "-q"); (tmp_path / "docs").mkdir(); (tmp_path / "code.py").write_text("x = 1\n"); git("add", "-A"); git("commit", "-qm", "code")
    cfg = {"encoder": "pit4b_201312", "encoder_from_2020": "pit4b_201312", "text_type": "head2048", "history": True, "peers": False, "scales": True, "llama3_secondary": False}
    m = dr.spread(frame()); spec = dr.primary_spec(cfg, ["edgar8k", "edgar8k_smid_full"], "simple"); reg = prereg.Registry("docs/prereg_round2.md", tuple(spec), None)
    assert set(spec) == set(ROUND2_KEYS)
    f = tmp_path / reg.file; f.write_text(dr.draft_text(spec, {"results": {"two_step": m, "simple": m}}), encoding="utf-8")
    git("add", "-A"); git("commit", "-qm", "draft")
    with pytest.raises(PermissionError, match="still a draft"):
        prereg.check_lock(tmp_path, reg)
    prereg.freeze(tmp_path, reg); git("add", "-A"); git("commit", "-qm", "freeze")
    assert prereg.check_lock(tmp_path, reg).primary == spec
    out = dr.results_dir(r2c.SMID, tmp_path) / "selection.json"; out.parent.mkdir(parents=True)
    with pytest.raises(PermissionError, match="must exist and be committed"):
        dr.require_gate_2d(r2c.SMID, tmp_path)
    out.write_text(json.dumps({"gate_2d": {"passed": False}})); git("add", "-A"); git("commit", "-qm", "r")
    with pytest.raises(PermissionError, match="gate 2D did not pass"):
        dr.require_gate_2d(r2c.SMID, tmp_path)
    out.write_text(json.dumps({"gate_2d": {"passed": True}}))
    with pytest.raises(PermissionError, match="must exist and be committed"):
        dr.require_gate_2d(r2c.SMID, tmp_path)
    git("add", "-A"); git("commit", "-qm", "r2")
    assert dr.require_gate_2d(r2c.SMID, tmp_path)["gate_2d"]["passed"]
    prereg.open_confirmation("s", "p", "o", tmp_path, reg)
    assert "| 1 |" in f.read_text(encoding="utf-8")
    with pytest.raises(PermissionError, match="uncommitted"):
        prereg.check_lock(tmp_path, reg)
    load_paths.cache_clear()
