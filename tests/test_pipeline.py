"""编排：Makefile 与 docs/plan.md 第 8 节对得上；分段脚本的顺序、跳过和停下；备份清单；v1 复制；小样本端到端的辅助函数。"""
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import polars as pl
import pytest
import yaml

from common import ROOT, load_paths
from data import seed_v2
from infra import e2e_small as e2e, run_manifest

MAKE = (ROOT / "Makefile").read_text(encoding="utf-8")
HELP = dict(re.findall(r"^([a-z0-9-]+):.*?## (.*)$", MAKE, re.M))
PLAN = (ROOT / "docs/plan.md").read_text(encoding="utf-8")
SECTION8, SECTION19 = (re.search(rf"^## {a}\..*?(?=^## {b}\.)", PLAN, re.M | re.S)[0] for a, b in ((8, 9), (19, 20)))


# ---------------------------------------------------------------- Makefile 与计划
def test_every_command_in_section_8_is_a_make_target_of_that_step():
    steps = {m[1]: m[0] for m in re.finditer(r"^### (E\d)：.*?(?=^### |\Z)", SECTION8, re.M | re.S)}
    assert set(steps) == {f"E{i}" for i in range(9)}
    general = {"test", "check-env", "events", "cik-map", "stage"}                                        # 通用的，或在后面的步骤里重跑
    for step, text in steps.items():
        for t in set(re.findall(r"`make ([a-z0-9-]+)", text)):
            assert t in HELP, f"{step}: make {t} does not exist"
            assert t in general or f"{step} · " in HELP[t], f"{step}: make {t} is labelled {HELP[t][:12]}"


def test_every_labelled_target_is_mentioned_in_its_step():
    for target, text in HELP.items():
        m = re.search(r"\b(E\d) · ", text)
        if m:
            body = re.search(rf"^### {m[1]}：.*?(?=^### |\Z)", SECTION8, re.M | re.S)[0]
            assert f"make {target}" in body, f"{target} is labelled {m[1]} but the plan does not mention it there"
    assert set(HELP) == set(re.search(r"^\.PHONY:(.*?)\n\n", MAKE, re.M | re.S)[1].replace("\\", " ").split())


def test_round_two_steps_match_section_19():
    steps = {m[1]: m[0] for m in re.finditer(r"^### (R\d)：.*?(?=^### |\Z)", SECTION19, re.M | re.S)}
    assert set(steps) == {f"R{i}" for i in range(9)}
    for step, text in steps.items():
        for t in set(re.findall(r"`make ([a-z0-9-]+)", text)):
            assert t in HELP, f"{step}: make {t} does not exist"
    for target, text in HELP.items():
        m = re.search(r"\b(R\d) · ", text)
        if m:
            assert f"make {target}`" in steps[m[1]], f"{target} is labelled {m[1]} but the plan does not mention it there"


# ---------------------------------------------------------------- 分段脚本
@pytest.fixture
def repo(tmp_path):
    """一个小仓库：真的分段脚本与 common/，假的 make 只记下目标，名字在 fail 里的目标失败。"""
    r = tmp_path / "repo"
    (r / "models").mkdir(parents=True); (r / "bin").mkdir()
    shutil.copy(ROOT / "models/run_downstream.sh", r / "models"); shutil.copytree(ROOT / "common", r / "common", ignore=shutil.ignore_patterns("__pycache__"))
    cfg = yaml.safe_load((ROOT / "paths.yaml").read_text(encoding="utf-8").replace("/workspace/", f"{tmp_path}/ws/"))
    (r / "paths.yaml").write_text(yaml.safe_dump(cfg))
    (r / ".gitignore").write_text("__pycache__/\n")
    (r / "bin/make").write_text('#!/bin/bash\nt="${!#}"; echo "$t FOREGROUND=$FOREGROUND" >> "$CALLS"\n[ "$t" != "${SLOW:-}" ] || sleep 60\n'
                                '[ "$t" != reaction-ablation ] || [ -z "${GATE_2A:-}" ] || { mkdir -p results/round2; echo "$GATE_2A" > results/round2/reaction_sp500.json; }\n[ "$t" != "$FAIL" ]\n')
    (r / "bin/make").chmod(0o755)
    git = lambda *a: subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.com", *a], check=True, capture_output=True)
    git("init", "-q"); git("add", "-A"); git("commit", "-qm", "x")

    def start(name, calls, **extra):
        env = {k: v for k, v in os.environ.items() if k not in ("DATASET", "PATHS_FILE", "DRY_RUN")} | {"PATH": f"{r / 'bin'}:{os.environ['PATH']}", "PY": sys.executable, "CALLS": str(calls), "FAIL": ""} | extra
        return subprocess.Popen(["bash", "models/run_downstream.sh", name], cwd=r, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)      # 与 run_bg.sh 的 setsid 相同

    def stage(name, fail="", **extra):
        calls = tmp_path / "calls"; calls.unlink(missing_ok=True)
        p = start(name, calls, FAIL=fail, **extra); out, err = p.communicate(timeout=60)
        return subprocess.CompletedProcess(p.args, p.returncode, out, err), [x.split()[0] for x in calls.read_text().splitlines()] if calls.exists() else []
    stage.start = start
    stage.commit = lambda: (git("add", "-A"), git("commit", "-qm", "g"))
    return r, tmp_path / "ws", stage


def gate_2a(ok: bool) -> str:
    return json.dumps({"gate_2a": {"ic": 0.13, "threshold": 0.12, "ic_ok": True, "placebo_mean": 0.0, "placebo_ok": ok}})


def test_a_stage_runs_its_targets_in_order_and_stops_at_a_failure(repo):
    _, _, stage = repo
    p, calls = stage("e5")
    assert p.returncode == 0 and calls == ["bow", "aggregate", "ridge-all", "leak-check", "selection"]
    p, calls = stage("e5", fail="leak-check")
    assert p.returncode != 0 and calls[-1] == "leak-check"                                              # 泄漏检查不过，就不做选择期评估
    assert stage("e6")[0].returncode == 2 and stage("e6")[1] == []                                      # 确认期的命令不串


def test_round_two_stages_choose_their_data_set(repo):
    r, ws, stage = repo
    assert stage("r1")[1] == ["embed-pit-sp500", "reaction-ablation"] and stage("r5")[1] == ["speed-design", "prereg-r2-draft"]
    assert stage("r2a")[1] == ["universe-smid-free", "prices-smid-free", "pool-smid"] and stage("r2b")[1] == ["edgar-index", "edgar-download", "edgar-parse"]
    f = ws / "data/round2/edgar8k_smid/quarters.parquet"; f.parent.mkdir(parents=True); f.touch()
    assert stage("r2a")[1] == ["universe-smid-free", "prices-smid-free"] and stage("r4a")[1][0] == "pool-smid"               # 免费版的股票池不会让付费版跳过
    assert stage("r6")[0].returncode == 2


@pytest.mark.parametrize("a, b, said", [(None, True, "gate 2A"), (False, True, "gate 2A"), (True, None, "gate 2B"), (True, False, "gate 2B"), (True, True, "")])
def test_r3_waits_for_both_gates(repo, a, b, said):
    r, _, stage = repo
    fa, fb = r / "results/round2/reaction_sp500.json", r / "results/round2/edgar8k_smid/gate_2b.json"; fb.parent.mkdir(parents=True)
    if a is not None:
        fa.write_text(gate_2a(a))
    if b is not None:
        fb.write_text(json.dumps({"passed": {"coverage": True, "parsed": b}}))
    stage.commit(); p, calls = stage("r3")
    assert calls == ([] if said else ["embed-pit-smid", "reaction-smid"]) and (p.returncode == 0) is (not said) and said in p.stderr


def wait_for(calls, target):
    for _ in range(200):
        if calls.exists() and target in calls.read_text():
            return
        time.sleep(0.05)
    raise AssertionError(f"{target} was never started")


@pytest.mark.parametrize("ok", [True, False])
def test_r1_stops_a_running_r2_stage_only_when_gate_2a_fails(repo, tmp_path, ok):
    r, ws, stage = repo
    other = tmp_path / "calls_r2"; r2 = stage.start("r2b", other, SLOW="edgar-download")
    try:
        wait_for(other, "edgar-download"); assert int((ws / "logs/stage-r2.pid").read_text()) == r2.pid
        p, calls = stage("r2c"); assert p.returncode == 1 and calls == [] and "still running" in p.stderr            # 同时只跑一段 R2
        assert stage("r1", fail="reaction-ablation")[0].returncode != 0 and r2.poll() is None                         # R1 出错不算没过
        p, calls = stage("r1", GATE_2A=gate_2a(ok)); assert calls == ["embed-pit-sp500", "reaction-ablation"]
        if ok:
            assert p.returncode == 0 and r2.poll() is None
            return
        assert p.returncode == 1 and "stopped the R2 stage" in p.stdout and r2.wait(timeout=10) != 0
        assert "edgar-parse" not in other.read_text()
        with pytest.raises((ProcessLookupError, PermissionError)):                                                    # 子进程也没了
            os.killpg(r2.pid, 0)
        stage.commit(); p, calls = stage("r2c"); assert p.returncode == 1 and calls == [] and "gate 2A has failed" in p.stderr
    finally:
        if r2.poll() is None:
            os.killpg(r2.pid, 15); r2.wait(timeout=10)


def test_a_stale_r2_process_number_is_never_killed(repo):
    r, ws, stage = repo
    f = ws / "logs/stage-r2.pid"; f.parent.mkdir(parents=True)
    bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        f.write_text(f"{bystander.pid}\n"); p, _ = stage("r1", GATE_2A=gate_2a(False))
        assert p.returncode == 1 and "no R2 stage is running" in p.stdout and bystander.poll() is None
    finally:
        bystander.kill(); bystander.wait()


def test_finished_steps_are_skipped(repo):
    _, ws, stage = repo
    f = ws / "data/labels_v2/labels_events_sp500.parquet"; f.parent.mkdir(parents=True); f.touch()
    p, calls = stage("e3")
    assert calls == ["sue", "baselines"] and "skip labels" in p.stdout


def test_a_stage_needs_a_clean_working_tree(repo):
    r, _, stage = repo
    (r / "new.txt").write_text("x")
    p, calls = stage("e3")
    assert p.returncode == 1 and "working tree" in p.stderr and calls == []


@pytest.mark.parametrize("passed, ok", [(None, False), (False, False), (True, True)])
def test_embeddings_wait_for_gate_a(repo, passed, ok):
    r, _, stage = repo
    if passed is not None:
        g = r / "results/edgar/gate_a.json"; g.parent.mkdir(parents=True); g.write_text(json.dumps({"passed": {"coverage": True, "ar_peak": passed}}))
        subprocess.run(["git", "-C", str(r), "add", "-A"], check=True); subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "g"], check=True)
    p, calls = stage("e4")
    assert (p.returncode == 0) is ok and calls == (["embed-all"] if ok else []) and (ok or "gate A" in p.stderr)


def test_run_bg_can_stay_in_the_foreground():
    p = subprocess.run(["bash", str(ROOT / "infra/run_bg.sh"), "job", "bash", "-c", "echo hi; exit 3"], env=os.environ | {"FOREGROUND": "1"}, capture_output=True, text=True)
    assert p.stdout == "hi\n" and p.returncode == 3


# ---------------------------------------------------------------- 备份
def test_backup_packs_v2_products_and_refuses_when_something_is_missing(tmp_path):
    cfg = tmp_path / "paths.yaml"
    cfg.write_text((ROOT / "paths.yaml").read_text(encoding="utf-8").replace("/workspace/", f"{tmp_path}/ws/"), encoding="utf-8")
    d = tmp_path / "ws/data"
    small = ["edgar8k/filings_index.parquet", "edgar8k/fiscal_periods.parquet", "edgar8k/filings_headers.parquet", "edgar8k/parse_quality.parquet", "edgar8k/events.parquet", "edgar8k/filings_index_stats.json",
             "edgar8k/events_stats.json", "edgar8k/preds/finbert__head.parquet", "edgar8k/pca/llama3_base/head/pca_model.npz", "edgar8k/emb/finbert/head/_meta.json", "edgar8k/agg/finbert/head/_meta.json",
             "labels_v2/labels_events_sp500.parquet", "labels_v2/sue.parquet", "market_cap_v2/market_cap.parquet", "raw/universe_v2/cik_map.parquet", "raw/universe_v2/sp500_membership.parquet"]
    for x in [*small, "edgar8k/docs.parquet", "prices_v2/SPY.csv", "raw/sec_v2/splits_yfinance_2026-12-25.csv", "edgar8k/emb/finbert/head/part-00000.parquet", "raw/edgar/submissions.zip"]:
        (d / x).parent.mkdir(parents=True, exist_ok=True); (d / x).write_text(x)
    env = {k: v for k, v in os.environ.items() if k != "DATASET"} | {"PATHS_FILE": str(cfg), "BACKUP_DIR": str(tmp_path / "out"), "PY": sys.executable}
    go = lambda: subprocess.run(["bash", str(ROOT / "infra/backup.sh")], env=env, capture_output=True, text=True)
    (d / "labels_v2/sue.parquet").rename(tmp_path / "sue")
    p = go()
    assert p.returncode == 1 and "sue.parquet" in p.stderr and not (tmp_path / "out").exists()
    (tmp_path / "sue").rename(d / "labels_v2/sue.parquet")
    p = go()
    assert p.returncode == 0, p.stderr
    packs = {f.name.split("_")[1]: {str(Path("/" + m.name).relative_to(d)) for m in tarfile.open(f) if m.isfile()} for f in (tmp_path / "out").glob("*.tgz")}
    assert packs == {"small": set(small), "docs": {"edgar8k/docs.parquet"}, "prices": {"prices_v2/SPY.csv", "raw/sec_v2/splits_yfinance_2026-12-25.csv"}}
    assert len(next((tmp_path / "out").glob("SHA256SUMS_*")).read_text().splitlines()) == 3
    p = go()
    assert p.returncode == 1 and "not overwriting" in p.stderr


# ---------------------------------------------------------------- E0、E1 的小工具
def test_seed_copies_everything_but_archive_prices(tmp_path, monkeypatch):
    src, dst = tmp_path / "old", tmp_path / "new"
    (src / "p/_meta").mkdir(parents=True)
    for t in ("AAA", "BBB", "SPY"):
        (src / f"p/{t}.csv").write_text(t)
    (src / "p/_meta/sources.json").write_text(json.dumps({"BBB": seed_v2.SOURCE_TAG})); (src / "a.zip").write_bytes(b"zip"); (src / "LM.csv").write_text("lm")
    monkeypatch.setattr(seed_v2, "load_paths", lambda: {"raw": {"price_archive": str(dst / "archive/full.zip"), "lm_dictionary": str(dst / "lm/LM.csv"), "prices_csv": str(dst / "prices")}})
    monkeypatch.setattr(sys, "argv", ["x", "--archive", str(src / "a.zip"), "--lm", str(src / "LM.csv"), "--prices", str(src / "p")])
    seed_v2.main()
    assert sorted(p.name for p in (dst / "prices").iterdir()) == ["AAA.csv", "SPY.csv"] and (dst / "archive/full.zip").read_bytes() == b"zip" and len(list((src / "p").glob("*.csv"))) == 3
    with pytest.raises(SystemExit, match="already exists"):
        seed_v2.main()


def test_manifest_reads_the_cached_commit_and_reports_missing_weights(tmp_path):
    ids = run_manifest.model_ids(load_paths()["models"])
    assert len(ids) == 9 and ids["chronobert-20241231"].endswith("20241231")
    root = tmp_path / "models--a--b"; snap = root / "snapshots/abc"; snap.mkdir(parents=True); (root / "refs").mkdir(); (root / "refs/main").write_text("abc\n")
    assert run_manifest.cached("a/b", tmp_path) is None and run_manifest.cached("a/c", tmp_path) is None            # 只有配置、没有权重，也算缺
    (snap / "model.safetensors").write_bytes(b"0" * 10)
    assert run_manifest.cached("a/b", tmp_path)["commit"] == "abc"


# ---------------------------------------------------------------- 小样本端到端的辅助函数
def test_prices_are_mismatched_for_every_company(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    for t in (*e2e.TICKERS, "SPY"):
        (src / f"{t}.csv").write_text(f"symbol,date,adj_close\n{t},2020-01-02,1.10\n{t},2020-01-03,{len(t)}.5\n")
    plan = e2e.mismatch_prices(src, tmp_path / "dst")
    assert sorted(plan.values()) == sorted(e2e.TICKERS) and all(a != b for a, b in plan.items()) and {plan["GOOG"], plan["GOOGL"]}.isdisjoint({"GOOG", "GOOGL"})
    got = (tmp_path / "dst/AAPL.csv").read_text().splitlines()
    assert got[1] == "AAPL,2020-01-02,1.10" and got[2].endswith(f"{len(plan['AAPL'])}.5") and (tmp_path / "dst/SPY.csv").read_text() == (src / "SPY.csv").read_text()


def test_e2e_window_stays_out_of_the_confirmation_period():
    from common.periods import CONFIRMATION_START
    assert dt.date.fromisoformat(e2e.PRICES[1]) < CONFIRMATION_START and max(e2e.PERIODS["TEST_YEARS"]) < CONFIRMATION_START.year


def test_e2e_paths_stay_inside_the_run_and_the_cache(monkeypatch):
    monkeypatch.setenv("DATASET", e2e.DATASET); load_paths.cache_clear()
    root = Path("/workspace/data/edgar8k_e2e")
    p = e2e.make_paths(load_paths(), root, root / "run_x"); load_paths.cache_clear()

    def leaves(x):
        return [y for v in x.values() for y in leaves(v)] if isinstance(x, dict) else [x]
    data = leaves({k: v for k, v in p.items() if k not in ("workspace", "logs", "mlruns", "models", "sample", "dataset", "survivor_only")})
    assert len(data) > 20 and all(x.startswith((f"{root}/run_x/", f"{root}/cache/")) for x in data)


def test_step_process_lowers_the_minimums_without_touching_the_repo():
    code = ("import sys; sys.path.insert(0, '.'); from infra import e2e_small as e; import analysis.robustness as r; r.main = lambda: print(r.COMPARE, sys.argv[1:])\n"
            "import common.limits as l; import importlib; e.run_module('analysis.robustness', ['--x']); print(l.MIN_QUARTER)")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.stdout.splitlines() == ["('tfidf',) ['--x']", str(e2e.LIMITS["MIN_QUARTER"])], p.stderr[-500:]
    from common import limits
    assert (limits.MIN_MONTH, limits.MIN_QUARTER, limits.MIN_CLUSTERS, limits.MIN_SIDE, limits.MIN_DF) == (20, 30, 10, 5, 20)
