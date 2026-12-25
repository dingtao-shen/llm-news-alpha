"""SEC 客户端：身份、限速、重试、缓存、续传。用假的 session，不联网。"""
import threading

import pytest
import requests

from filings.edgar_client import EdgarClient, RateLimiter, SecError, user_agent

UA = "Example Research contact@example.invalid"


class Resp:
    def __init__(self, status=200, body=b"", headers=None, fail_after=None):
        self.status_code, self.content, self.headers, self.fail_after = status, body, {"Content-Length": str(len(body))} | (headers or {}), fail_after

    def iter_content(self, n):
        cut = len(self.content) if self.fail_after is None else self.fail_after
        yield self.content[:cut]
        if self.fail_after is not None:
            raise requests.ConnectionError("dropped")

    def close(self):
        pass


class Session:
    """按顺序吐出预先写好的响应（异常实例则抛出），记录每次请求。"""

    def __init__(self, *script):
        self.script, self.calls, self.headers = list(script), [], {}

    def get(self, url, timeout=None, headers=None, stream=False):
        self.calls.append((url, headers or {}))
        r = self.script.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def ua(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", UA)


def client(*script, **kw):
    slept = []
    c = EdgarClient(session=Session(*script), sleep=slept.append, clock=lambda: 0.0, **kw)
    c.limiter.sleep = lambda s: None
    return c, slept


def test_user_agent_is_required_and_not_leaked(monkeypatch):
    assert user_agent() == UA
    for bad in ("", "name only", "contact@example.invalid"):
        monkeypatch.setenv("SEC_USER_AGENT", bad)
        with pytest.raises(SecError, match="SEC_USER_AGENT") as e:
            EdgarClient(session=Session())
        assert not bad or bad not in str(e.value)
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(SecError):
        user_agent()


def test_rate_limit_is_shared_between_threads():
    now, slept, lock = [0.0], [], threading.Lock()
    lim = RateLimiter(8, clock=lambda: now[0], sleep=lambda s: (lock.acquire(), slept.append(s), lock.release()))
    ts = [threading.Thread(target=lim.wait) for _ in range(17)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(slept) == pytest.approx([i / 8 for i in range(1, 17)])          # 17 次请求至少摊到 2 秒


def test_404_is_none_but_other_failures_raise():
    c, _ = client(Resp(404))
    assert c.get("u") is None
    c, slept = client(*[Resp(403)] * 3, retries=3)
    with pytest.raises(SecError, match="HTTP 403 after 3 attempts"):
        c.get("u")
    assert slept == [1.0, 2.0]
    c, slept = client(Resp(400), retries=3)
    with pytest.raises(SecError, match="HTTP 400 after 1 attempts"):              # 重试无用的错误不重试
        c.get("u")


def test_retries_then_succeeds_and_honours_retry_after():
    c, slept = client(requests.ConnectionError("x"), Resp(429, headers={"Retry-After": "30"}), Resp(503), Resp(200, b"ok"))
    assert c.get("u") == b"ok" and slept == [1.0, 30.0, 4.0] and c.n_requests == 4


def test_cache_hit_makes_no_request(tmp_path):
    c, _ = client(Resp(200, b"one"), Resp(200, b"two"), Resp(404))
    f = tmp_path / "a" / "x.json"
    assert c.get("u", f) == b"one" and c.get("u", f) == b"one" and len(c.session.calls) == 1
    assert c.get("u", f, refresh=True) == b"two" and f.read_bytes() == b"two"
    assert c.get("v", tmp_path / "missing") is None and not (tmp_path / "missing").exists()      # 404 不留空文件
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["x.json"]                            # 没有残留的临时文件


def test_download_resumes_where_it_stopped(tmp_path):
    body = bytes(range(256)) * 4
    tag = {"ETag": '"v1"'}
    c, _ = client(Resp(200, body, tag, fail_after=300), Resp(206, body[300:], tag))
    out = c.download("u", tmp_path / "big.zip")
    assert out.read_bytes() == body
    assert c.session.calls[1][1]["Range"] == "bytes=300-" and c.session.calls[1][1]["If-Range"] == '"v1"'
    assert [p.name for p in tmp_path.iterdir()] == ["big.zip"]
    assert c.download("u", out) == out and len(c.session.calls) == 2               # 已完整则跳过


def test_download_restarts_when_the_remote_file_changed(tmp_path):
    old, new = b"a" * 500, b"b" * 400
    c, _ = client(Resp(200, old, {"ETag": '"v1"'}, fail_after=200), Resp(200, new, {"ETag": '"v2"'}))      # If-Range 不匹配时服务器返回 200 与全文
    assert c.download("u", tmp_path / "f").read_bytes() == new


def test_download_gives_up_with_an_error(tmp_path):
    c, _ = client(*[Resp(200, b"x" * 100, {"ETag": '"v"'}, fail_after=10)] * 2, retries=2)
    with pytest.raises(SecError, match="incomplete"):
        c.download("u", tmp_path / "f")
    assert not (tmp_path / "f").exists()
