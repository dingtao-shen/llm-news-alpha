"""SEC 请求的共享接口：data/cik_map.py、data/market_cap.py 和 C3 的 EDGAR 接入都只通过它访问 SEC。

C2 只定下接口；限速（每秒不超过 8 次）、重试退避和从 SEC_USER_AGENT 读取 User-Agent 的实现在 C3（docs/plan.md 第 7 节）。
约定：
- cache 给出且文件已存在时直接读文件，不发请求（refresh=True 除外）；成功的响应写到 cache。
- 只有 404 返回 None（SEC 没有这份资料）。其他失败一律抛异常：403 或 429 不能当成"没有数据"悄悄跳过。
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

DATA = "https://data.sec.gov"
COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = DATA + "/submissions/CIK{cik:010d}.json"
COMPANY_FACTS = DATA + "/api/xbrl/companyfacts/CIK{cik:010d}.json"


class SecClient(Protocol):
    def get(self, url: str, cache: Path | None = None, refresh: bool = False) -> bytes | None: ...


def default_client() -> SecClient:
    raise NotImplementedError("the SEC client is implemented in step C3 (docs/plan.md)")
