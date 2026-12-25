"""预注册文件 docs/prereg.md 与确认期锁（docs/plan.md C5 第 6 项、附录 D）。

顺序：make selection 写草稿 → 用户确认 → make prereg-freeze 填上冻结时间与代码提交 → 提交 → make confirm。
确认期锁：下面任何一条不满足，确认期入口都拒绝运行。
- docs/prereg.md 存在、已提交、工作区和暂存区没有改动；
- 已冻结，判定门 B1 通过；
- 没有用环境变量 PATHS_FILE、DATASET 换掉数据路径；
- 主规格与时期划分从第一次冻结的那个提交起没有改过，并且与代码里的分段一致。
每次动用确认期，先在“确认期动用记录”里追加一行再算。文件因此有了改动，提交之后才能做下一次。
运行：python -m analysis.prereg check | freeze
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import yaml

from common import ROOT
from common.periods import CONFIRMATION_START, SELECTION

PREREG = "docs/prereg.md"
LOG_HEADING = "## 4. 确认期动用记录"
SPEC_KEYS = ("model", "text_type", "target", "drift", "controls", "lambda_mode")
CODE = ("*.py", "*.yaml", "Makefile")


@dataclass(frozen=True)
class Access:
    """确认期通行证，只由 open_confirmation 发出；组表函数见到它才读确认期的漂移。"""
    primary: dict
    prereg_commit: str
    freeze_commit: str


# ---------------------------------------------------------------- git 与文件头
def git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def clean_code_commit(root: Path = ROOT) -> str:
    """代码和配置没有未提交的改动时返回 HEAD；否则结果对不上任何一个提交，拒绝运行。"""
    dirty = git(root, "status", "--porcelain", "--", *CODE).splitlines()
    if dirty:
        raise SystemExit(f"commit the code before this step; uncommitted: {', '.join(x[3:] for x in dirty[:5])}")
    return git(root, "rev-parse", "HEAD").strip()


def code_state(root: Path = ROOT) -> str:
    """只在选择期内试跑时用：允许代码没提交，但输出里要写明。"""
    head = git(root, "rev-parse", "HEAD").strip()[:10]
    return f"{head}（有未提交的改动）" if git(root, "status", "--porcelain", "--", *CODE).strip() else head


def split(text: str) -> tuple[dict, str]:
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    meta = yaml.safe_load(m[1]) if m else None
    if not isinstance(meta, dict):
        raise ValueError(f"{PREREG} has no front matter")
    return meta, text[m.end():]


def join(meta: dict, body: str) -> str:
    return f"---\n{yaml.safe_dump(meta, sort_keys=False, default_flow_style=None, allow_unicode=True)}---\n{body}"


def draft_meta(primary: dict, b1_passed: bool) -> dict:
    return {"primary": {k: primary[k] for k in SPEC_KEYS}, "selection_period": list(SELECTION), "confirmation_period_start": CONFIRMATION_START,
            "gate_b1": "passed" if b1_passed else "failed", "frozen_at": None, "frozen_commit": None}


def registered(meta: dict) -> dict:
    """冻结之后不许再变的部分。"""
    return {k: meta.get(k) for k in ("primary", "selection_period", "confirmation_period_start", "gate_b1")}


def is_frozen(meta: dict) -> bool:
    return bool(meta.get("frozen_at") and meta.get("frozen_commit"))


# ---------------------------------------------------------------- 冻结与锁
def freeze(root: Path = ROOT) -> dict:
    """把草稿标成已冻结。只在用户确认主规格之后运行；之后还要提交，锁才会打开。"""
    p = root / PREREG
    meta, body = split(p.read_text(encoding="utf-8"))
    if is_frozen(meta):
        raise SystemExit(f"{PREREG} was already frozen at {meta['frozen_at']}")
    if meta.get("gate_b1") != "passed":
        raise SystemExit("gate B1 did not pass: the preregistration must not be frozen (docs/plan.md, section 6)")
    commit = clean_code_commit(root)
    meta |= {"frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "frozen_commit": commit}
    p.write_text(join(meta, body), encoding="utf-8")
    return meta


@contextmanager
def refusal_as_message():
    """命令行入口用：被锁拒绝时只打印一行原因，不打印调用栈。"""
    try:
        yield
    except PermissionError as e:
        raise SystemExit(f"refused: {e}") from None


def locked(why: str) -> PermissionError:
    return PermissionError(f"the confirmation period is locked: {why}")


def check_lock(root: Path = ROOT) -> Access:
    for v in ("PATHS_FILE", "DATASET"):
        if os.environ.get(v):
            raise locked(f"{v} is set; the confirmation period is only evaluated on the paths in paths.yaml")
    p = root / PREREG
    if not p.exists():
        raise locked(f"{PREREG} does not exist")
    commits = git(root, "log", "--format=%H", "--", PREREG).split()
    if not commits:
        raise locked(f"{PREREG} has never been committed")
    if git(root, "status", "--porcelain", "--", PREREG).strip():
        raise locked(f"{PREREG} has uncommitted changes")
    try:
        meta, _ = split(p.read_text(encoding="utf-8"))
    except (ValueError, yaml.YAMLError) as e:
        raise locked(str(e)) from e
    if not is_frozen(meta):
        raise locked(f"{PREREG} is still a draft")
    if meta.get("gate_b1") != "passed":
        raise locked("gate B1 did not pass")
    if meta.get("selection_period") != list(SELECTION) or meta.get("confirmation_period_start") != CONFIRMATION_START:
        raise locked(f"the periods in {PREREG} differ from common/periods.py")
    for c in reversed(commits):                                              # 从最早的提交找起
        try:
            old, _ = split(git(root, "show", f"{c}:{PREREG}"))
        except (RuntimeError, ValueError, yaml.YAMLError):                    # 那个提交删掉了文件，或还没有文件头
            continue
        if is_frozen(old):
            if registered(old) != registered(meta):
                raise locked(f"the registered specification changed after it was frozen in {c[:10]}")
            return Access(meta["primary"], commits[0], c)
    raise locked(f"no commit of {PREREG} is frozen")


def open_confirmation(spec: str, purpose: str, output: str, root: Path = ROOT) -> Access:
    """过锁，并在动用记录里追加一行。先记录后计算：算到一半失败，也留下了动用过的痕迹。"""
    access = check_lock(root)
    p = root / PREREG
    text = p.read_text(encoding="utf-8")
    if LOG_HEADING not in text:
        raise locked(f"{PREREG} has no usage log")
    n = len(re.findall(r"^\| \d+ \|", text.split(LOG_HEADING)[1], re.M)) + 1
    when = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    p.write_text(f"{text.rstrip()}\n| {n} | {when} | {spec} | {purpose} | {output} | {access.prereg_commit[:10]} |\n", encoding="utf-8")
    return access


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("check", "freeze"))
    if ap.parse_args().action == "freeze":
        m = freeze()
        print(f"frozen at {m['frozen_at']} on code {m['frozen_commit'][:10]}: {m['primary']}\ncommit {PREREG} to open the confirmation period")
    else:
        with refusal_as_message():
            a = check_lock()
        print(f"open: {a.primary}; frozen in {a.freeze_commit[:10]}, last commit {a.prereg_commit[:10]}")


if __name__ == "__main__":
    main()
