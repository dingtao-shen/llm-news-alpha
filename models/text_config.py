"""R1 选定的文本配置 configs/text_r2.yaml：由 analysis/reaction.py 写一次并提交，R3 起只读。

  encoder            2017–2019 年的测试年用的编码器（主模型）
  encoder_from_2020  2020 年起用的编码器：默认同上；达到换用规则时是 2019 年版
  text_type          head（512 token）或 head2048
  history, peers     减公司历史、减同季同业
  scales             市值三分位 × 盘前 / 盘后的缩放
  llama3_secondary   LLaMA3 是否列为确认期的次要规格
"""
from __future__ import annotations

from pathlib import Path

import yaml

from common import ROOT
from common.encoders import check_cutoff, encoders

FILE = ROOT / "configs" / "text_r2.yaml"
KEYS = {"encoder": str, "encoder_from_2020": str, "text_type": str, "history": bool, "peers": bool, "scales": bool, "llama3_secondary": bool}
SWITCH_YEAR = 2020


def check(c: dict) -> dict:
    if set(c) != set(KEYS) or any(type(c[k]) is not t for k, t in KEYS.items()):
        raise ValueError(f"text_r2.yaml must have exactly {KEYS}, got {c}")
    if c["text_type"] not in ("head", "head2048"):
        raise ValueError(f"unknown text type {c['text_type']}")
    roles = {k: encoders()[c[k]].role for k in ("encoder", "encoder_from_2020")}
    if roles["encoder"] != "main" or roles["encoder_from_2020"] not in ("main", "late"):
        raise ValueError(f"the main signal cannot use these encoders: {roles}")
    return c


def load_text_config(path: Path | None = None) -> dict:
    path = path or FILE
    if not path.exists():
        raise SystemExit(f"{path.name} is missing; it is written by `make reaction-ablation` in R1")
    return check(yaml.safe_load(path.read_text(encoding="utf-8")))


def save_text_config(c: dict, path: Path | None = None) -> None:
    path = path or FILE
    if path.exists():
        raise SystemExit(f"{path.name} already exists; the text configuration is chosen once")
    path.write_text("# 由 analysis/reaction.py 按 R1 的取舍规则写出（docs/plan.md 第 19 节），之后不改。各键的含义见 models/text_config.py\n"
                    + yaml.safe_dump(check(c), sort_keys=False, allow_unicode=True), encoding="utf-8")


def encoder_blocks(c: dict, years) -> list[tuple[str, tuple[int, ...]]]:
    """测试年按编码器分段；同时检查语料截止早于测试年。"""
    out = []
    for key, ys in ((c["encoder"], [y for y in years if y < SWITCH_YEAR]), (c["encoder_from_2020"], [y for y in years if y >= SWITCH_YEAR])):
        if ys and out and out[-1][0] == key:
            out[-1] = (key, (*out[-1][1], *ys))
        elif ys:
            out.append((key, tuple(ys)))
    for key, ys in out:
        check_cutoff(key, ys)
    return out
