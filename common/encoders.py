"""第二轮编码器的登记表（configs/encoders.yaml）与三项检查：语料截止早于测试年、版本固定、自带代码的哈希相符。"""
from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from common import ROOT


@dataclass(frozen=True)
class Encoder:
    key: str
    id: str
    revision: str
    cutoff: dt.date
    role: str
    max_len: int
    code: tuple[tuple[str, str], ...]          # (文件名, SHA-256)


@lru_cache(maxsize=None)
def encoders() -> dict[str, Encoder]:
    raw = yaml.safe_load((ROOT / "configs" / "encoders.yaml").read_text(encoding="utf-8"))
    return {k: Encoder(k, v["id"], v["revision"], v["cutoff"], v["role"], v["max_len"], tuple(sorted(v["code"].items()))) for k, v in raw.items()}


def check_cutoff(key: str, test_years, control: bool = False) -> None:
    """语料截止必须早于每个测试年的 1 月 1 日。control=True 只给 R1 的对照用：那里不看任何公告后收益。"""
    e = encoders()[key]
    late = [y for y in test_years if e.cutoff >= dt.date(y, 1, 1)]
    if late and not control:
        raise PermissionError(f"{e.id} was trained on text up to {e.cutoff}; it must not be tested on {late} (docs/plan.md 16.4)")


def snapshot_dir(e: Encoder, hub: Path) -> Path:
    return hub / f"models--{e.id.replace('/', '--')}" / "snapshots" / e.revision


def check_snapshot(e: Encoder, hub: Path) -> Path:
    """固定版本已在本地、有权重、自带代码的哈希相符；返回快照目录。快照里多出登记表之外的 .py 也拒绝。"""
    d = snapshot_dir(e, hub)
    if not any(p.suffix in (".safetensors", ".bin") for p in d.glob("*")):
        raise SystemExit(f"{e.id}@{e.revision[:7]} is not in the local cache; run `make fetch-models-r2`")
    found = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob("*.py")}
    if found != dict(e.code):
        raise SystemExit(f"{e.id}@{e.revision[:7]}: the model code differs from configs/encoders.yaml: {sorted(set(found.items()) ^ set(e.code))}")
    return d
