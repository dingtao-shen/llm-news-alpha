"""访问 SEC 的唯一入口：data/cik_map.py、data/market_cap.py 和 EDGAR 接入都用它。

- 身份：User-Agent 取自环境变量 SEC_USER_AGENT（格式"名称 联系邮箱"），没有默认值，缺失就报错；不写进日志、缓存或异常信息。
- 限速：所有线程合计每秒不超过 MAX_PER_SECOND 次（SEC 的上限是 10）。
- 重试：网络错误、403、429 和 5xx 按指数退避重试，Retry-After 优先；仍失败则抛 SecError。
  SEC 超速时返回 403，所以 403 也要退避重试；只有 404 返回 None，表示 SEC 没有这份资料。
- 缓存：cache 给出且文件已存在时直接读文件（refresh=True 除外）；成功的响应先写临时文件再改名，中断不会留下半个文件。
  逐份申报的附件有几万个，不用这里的单文件缓存，由 filings/sources/edgar8k.py 打包成分片。
- download：大文件（submissions.zip）流式下载，断线后从已下载处续传；远端文件换过版本时从头再来。
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

import requests

DATA = "https://data.sec.gov"
WWW = "https://www.sec.gov"
COMPANY_TICKERS = WWW + "/files/company_tickers.json"
SUBMISSIONS = DATA + "/submissions/CIK{cik:010d}.json"
SUBMISSIONS_FILE = DATA + "/submissions/{name}"                 # filings.files 里的附加分段
SUBMISSIONS_ZIP = WWW + "/Archives/edgar/daily-index/bulkdata/submissions.zip"
COMPANY_FACTS = DATA + "/api/xbrl/companyfacts/CIK{cik:010d}.json"

MAX_PER_SECOND = 8.0
RETRIES = 6
RETRY_STATUS = {403, 429, 500, 502, 503, 504}
_UA_FORMAT = re.compile(r"\S.*\s\S+@\S+\.\S+")


class SecClient(Protocol):
    def get(self, url: str, cache: Path | None = None, refresh: bool = False) -> bytes | None: ...


class SecError(RuntimeError):
    pass


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not _UA_FORMAT.fullmatch(ua):
        raise SecError('SEC_USER_AGENT is missing or malformed: put SEC_USER_AGENT="<name> <contact email>" in /workspace/.secrets/env')
    return ua


class RateLimiter:
    """线程间共享：相邻两次请求至少隔 1 / per_second 秒。"""

    def __init__(self, per_second: float, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.gap, self.clock, self.sleep = 1.0 / per_second, clock, sleep
        self.lock, self.next_at = threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = self.clock()
            at = max(now, self.next_at)
            self.next_at = at + self.gap
        if at > now:
            self.sleep(at - now)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class EdgarClient:
    def __init__(self, session=None, per_second: float = MAX_PER_SECOND, retries: int = RETRIES, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.session = session or requests.Session()
        if session is None:
            self.session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
        self.session.headers.update({"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"})
        self.limiter, self.retries, self.sleep = RateLimiter(per_second, clock, sleep), retries, sleep
        self.n_requests = 0

    def _request(self, url: str, **kw):
        """返回 200/206 或 404 的响应；其余重试，用尽后抛异常。"""
        last = ""
        for k in range(self.retries):
            self.limiter.wait()
            self.n_requests += 1
            wait = float(2 ** k)
            try:
                r = self.session.get(url, timeout=60, **kw)
            except requests.RequestException as e:
                last = type(e).__name__
            else:
                if r.status_code in (200, 206, 404, 416):
                    return r
                last = f"HTTP {r.status_code}"
                after = r.headers.get("Retry-After", "")
                r.close()
                if r.status_code not in RETRY_STATUS:
                    break
                wait = max(wait, float(after)) if after.isdigit() else wait
            if k + 1 < self.retries:
                self.sleep(wait)
        raise SecError(f"{url}: {last} after {k + 1} attempts")

    def get(self, url: str, cache: Path | None = None, refresh: bool = False) -> bytes | None:
        if cache is not None and cache.exists() and not refresh:
            return cache.read_bytes()
        r = self._request(url)
        if r.status_code == 404:
            return None
        body = r.content
        if cache is not None:
            write_atomic(cache, body)
        return body

    def download(self, url: str, dst: Path, refresh: bool = False, chunk: int = 1 << 22) -> Path:
        """流式下载到 dst，支持续传。已有完整文件时跳过。"""
        if dst.exists() and not refresh:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        part, tag_file = dst.with_name(dst.name + ".part"), dst.with_name(dst.name + ".etag")
        for k in range(self.retries):
            have = part.stat().st_size if part.exists() else 0
            tag = tag_file.read_text() if tag_file.exists() else ""
            if have and not tag:
                part.unlink(); have = 0
            headers = {"Accept-Encoding": "identity"} | ({"Range": f"bytes={have}-", "If-Range": tag} if have else {})
            r = self._request(url, headers=headers, stream=True)
            if r.status_code == 404:
                raise SecError(f"{url}: 404")
            if r.status_code == 416:                       # 已下载的部分比远端还长：版本不同，从头再来
                r.close(); part.unlink(); continue
            if r.status_code == 200:                       # 全新下载，或远端换了版本
                have = 0
                tag_file.write_text(r.headers.get("ETag") or r.headers.get("Last-Modified") or "")
            total = have + int(r.headers["Content-Length"])
            try:
                with open(part, "ab" if have else "wb") as fh:
                    for b in r.iter_content(chunk):
                        fh.write(b)
            except requests.RequestException:
                pass
            finally:
                r.close()
            if part.stat().st_size == total:
                os.replace(part, dst); tag_file.unlink(missing_ok=True)
                return dst
            self.sleep(float(2 ** k))
        raise SecError(f"{url}: incomplete after {self.retries} attempts")


def default_client() -> EdgarClient:
    return EdgarClient()
