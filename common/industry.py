"""SIC 前两位 → 12 个行业组（docs/plan.md 16.3 节的基准、16.4 节的同业文本用）。SIC 取自 EDGAR 的公司信息，是现值，不是当时的值。"""
from __future__ import annotations

_RANGES = {"food_agriculture": [(1, 9), (20, 21)], "energy_mining": [(10, 14), (29, 29)], "materials_construction": [(15, 17), (24, 24), (26, 27), (30, 30), (32, 33)],
           "chemicals_pharma": [(28, 28)], "machinery_vehicles": [(34, 35), (37, 37)], "electronics_instruments": [(36, 36), (38, 38)], "transport_utilities": [(40, 49)],
           "consumer_retail": [(22, 23), (25, 25), (31, 31), (39, 39), (50, 59)], "banks": [(60, 61)], "other_finance": [(62, 67)], "business_services": [(73, 73)],
           "other_services": [(70, 72), (74, 99)]}
_BY_SIC2 = {k: name for name, rs in _RANGES.items() for a, b in rs for k in range(a, b + 1)}
GROUPS = tuple(_RANGES)


def industry(sic: int | None) -> str:
    """没有 SIC 的归 other_services。"""
    return _BY_SIC2.get((sic or 0) // 100, "other_services")
