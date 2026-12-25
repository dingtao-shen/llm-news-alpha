"""确认期锁：在临时 git 仓库里逐个检查拒绝的情形、冻结和动用记录。"""
import subprocess

import pytest

from analysis import prereg as pr

PRIMARY = {"model": "finbert", "text_type": "head", "target": "car01", "drift": "drift_2_60", "controls": ["car01"], "lambda_mode": "validation"}
BODY = f"\n# 预注册\n\n{pr.LOG_HEADING}\n\n| 序号 | 日期 | 规格 | 目的 | 结果文件 | 提交 |\n| --- | --- | --- | --- | --- | --- |\n"


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "docs").mkdir(); (tmp_path / "code.py").write_text("x = 1\n")
    git("add", "-A"); git("commit", "-qm", "code")
    def commit(msg="prereg"):
        git("add", "-A"); git("commit", "-qm", msg)
    return tmp_path, commit


def draft(root, passed=True, body=BODY, **change):
    (root / pr.PREREG).write_text(pr.join(pr.draft_meta(PRIMARY | change, passed), body), encoding="utf-8")


def refuse(root, why):
    before = (root / pr.PREREG).read_bytes() if (root / pr.PREREG).exists() else None
    for f in (pr.check_lock, lambda r: pr.open_confirmation("s", "p", "o", r)):
        with pytest.raises(PermissionError, match=why):
            f(root)
    assert before == ((root / pr.PREREG).read_bytes() if before is not None else None)              # 被拒绝时不留动用记录


def test_the_lock_opens_only_for_a_frozen_committed_file(repo):
    root, commit = repo
    refuse(root, "does not exist")
    draft(root); refuse(root, "never been committed")
    commit(); refuse(root, "still a draft")
    m = pr.freeze(root); refuse(root, "uncommitted changes")
    commit()
    a = pr.check_lock(root)
    head = pr.git(root, "rev-parse", "HEAD").strip()
    assert a.primary == PRIMARY and a.prereg_commit == a.freeze_commit == head and m["frozen_commit"] == pr.git(root, "rev-parse", "HEAD~1").strip()


@pytest.mark.parametrize("name", ["PATHS_FILE", "DATASET"])
def test_other_data_paths_keep_it_locked(repo, monkeypatch, name):
    root, commit = repo
    draft(root); pr.freeze(root); commit()
    pr.check_lock(root)
    monkeypatch.setenv(name, "edgar8k_e2e")
    refuse(root, name)


def test_every_use_is_logged_and_must_be_committed_before_the_next(repo):
    root, commit = repo
    draft(root); pr.freeze(root); commit()
    a = pr.open_confirmation("finbert__head · drift_2_60", "主规格", "results/x.json", root)
    refuse(root, "uncommitted changes")
    commit()
    b = pr.open_confirmation("其余候选", "次要结果", "results/y.json", root)
    rows = [x for x in (root / pr.PREREG).read_text().splitlines() if x.startswith(("| 1 |", "| 2 |"))]
    assert len(rows) == 2 and a.prereg_commit[:10] in rows[0] and "results/x.json" in rows[0] and b.prereg_commit[:10] in rows[1]
    assert a.freeze_commit == b.freeze_commit != b.prereg_commit


def test_staged_changes_also_lock(repo):
    root, commit = repo
    draft(root); pr.freeze(root); commit()
    (root / pr.PREREG).write_text((root / pr.PREREG).read_text() + "x\n"); pr.git(root, "add", pr.PREREG)
    refuse(root, "uncommitted changes")


@pytest.mark.parametrize("old, new", [("model: finbert", "model: minilm"), ("drift: drift_2_60", "drift: drift_2_20")])
def test_the_specification_cannot_change_after_freezing(repo, old, new):
    root, commit = repo
    draft(root); pr.freeze(root); commit()
    p = root / pr.PREREG
    assert old in p.read_text()
    p.write_text(p.read_text().replace(old, new)); commit()
    refuse(root, "changed after it was frozen")


def test_periods_must_match_the_code(repo):
    root, commit = repo
    draft(root); pr.freeze(root)
    p = root / pr.PREREG
    p.write_text(p.read_text().replace("confirmation_period_start: 2024-01-01", "confirmation_period_start: 2025-01-01")); commit()
    refuse(root, "differ from common/periods.py")


def test_gate_b1_must_pass(repo):
    root, commit = repo
    draft(root, passed=False)
    with pytest.raises(SystemExit, match="gate B1"):
        pr.freeze(root)
    meta, body = pr.split((root / pr.PREREG).read_text())
    (root / pr.PREREG).write_text(pr.join(meta | {"frozen_at": "2026-12-26", "frozen_commit": "abc"}, body)); commit()          # 手工填上冻结时间也没用
    refuse(root, "gate B1")


def test_freezing_needs_committed_code_and_happens_once(repo):
    root, commit = repo
    draft(root)
    (root / "code.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="code.py"):
        pr.freeze(root)
    commit("code"); pr.freeze(root)
    with pytest.raises(SystemExit, match="already frozen"):
        pr.freeze(root)


def test_the_command_line_prints_one_line():
    with pytest.raises(SystemExit, match="^refused: the confirmation period is locked: x$"):
        with pr.refusal_as_message():
            raise pr.locked("x")


def test_a_file_without_front_matter_or_log_stays_locked(repo):
    root, commit = repo
    (root / pr.PREREG).write_text("# 预注册\n"); commit()
    refuse(root, "no front matter")
    draft(root, body="\n# 预注册\n"); pr.freeze(root); commit()
    pr.check_lock(root)
    with pytest.raises(PermissionError, match="no usage log"):
        pr.open_confirmation("s", "p", "o", root)
