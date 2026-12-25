"""样本分段（docs/plan.md 5.4 节，用户已确认，不要改）。事件日 day0 决定一个事件属于哪一段。"""
from __future__ import annotations

import datetime as dt

SELECTION = (dt.date(2020, 1, 1), dt.date(2023, 12, 31))     # 选择期：所有模型和规格都可以测
CONFIRMATION_START = dt.date(2024, 1, 1)                     # 确认期：主规格冻结后只评估一次
TEST_YEARS = tuple(range(2020, 2027))                        # 滚动窗口的测试年


FIRST_YEAR = 2015                                            # 训练从这一年的事件开始
FIT_YEARS = (2015, 2018)                                     # PCA 与 TF-IDF 词表只在这几年拟合：早于所有验证年和测试年
CHRONOBERT_LAST = 2024                                       # ChronoBERT 最新一版的知识截止年


def in_confirmation(year: int) -> bool:
    return year >= CONFIRMATION_START.year


def chronobert_version(test_year: int) -> str:
    """测试年 Y 用知识截止到 Y−1 年底的版本；最新只有 20241231 版，测试年 2026 沿用它。"""
    if test_year not in TEST_YEARS:
        raise ValueError(f"{test_year} is not a test year")
    return f"{min(test_year - 1, CHRONOBERT_LAST)}1231"


CHRONOBERT_VERSIONS = tuple(dict.fromkeys(chronobert_version(y) for y in TEST_YEARS))


def chronobert_years(version: str) -> tuple[int, int]:
    """这一版要嵌入的文档年份：FIRST_YEAR 到用它的最后一个测试年。"""
    return FIRST_YEAR, max(y for y in TEST_YEARS if chronobert_version(y) == version)


def agg_name(model: str, test_year: int) -> str:
    """测试年 test_year 用哪个目录的嵌入；只有 chronobert 随年份变。"""
    return f"chronobert-{chronobert_version(test_year)}" if model == "chronobert" else model
