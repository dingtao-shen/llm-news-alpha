"""样本分段（docs/plan.md 5.4 节，用户已确认，不要改）。事件日 day0 决定一个事件属于哪一段。"""
from __future__ import annotations

import datetime as dt

SELECTION = (dt.date(2020, 1, 1), dt.date(2023, 12, 31))     # 选择期：所有模型和规格都可以测
CONFIRMATION_START = dt.date(2024, 1, 1)                     # 确认期：主规格冻结后只评估一次
TEST_YEARS = tuple(range(2020, 2027))                        # 滚动窗口的测试年


def in_confirmation(year: int) -> bool:
    return year >= CONFIRMATION_START.year
