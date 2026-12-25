"""8-K 接入：索引筛选、附件清单与主文档选择、分片下载与续跑。SEC 用假的客户端。"""
import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from filings.edgar_client import SecError
from filings.schema import DOCS
from filings.sources.edgar8k import (INDEX, assign_tickers, build_docs, build_index, choose_main, doc_ids, download, earnings_8k, exhibit_rank, header_url,
                                     html_exhibits, near_membership, parse_header, shards)

D, T = dt.date, dt.datetime


def header(accept="20261102163023", docs=(("8-K", 1, "a.htm"), ("EX-99.1", 2, "ex991.htm"))):
    body = "".join(f"&lt;DOCUMENT&gt;\n&lt;TYPE&gt;{t}\n&lt;SEQUENCE&gt;{s}\n&lt;FILENAME&gt;{f}\n&lt;DESCRIPTION&gt;PRESS &amp;amp; RELEASE\n&lt;TEXT&gt;\n<a href=\"{f}\">x</a>\n&lt;/TEXT&gt;\n&lt;/DOCUMENT&gt;\n" for t, s, f in docs)
    return f"<HTML><HEAD><!--\n<SEC-HEADER>x\n<ACCEPTANCE-DATETIME>{accept}\n<TYPE>8-K\n</SEC-HEADER>\n--></HEAD><BODY><PRE>&lt;SEC-HEADER&gt;\n&lt;ACCEPTANCE-DATETIME&gt;{accept}\n&lt;/SEC-HEADER&gt;\n{body}</PRE></BODY></HTML>".encode()


def test_parse_header():
    ts, docs = parse_header(header())
    assert ts == T(2026, 11, 2, 16, 30, 23)
    assert [(d["type"], d["sequence"], d["filename"]) for d in docs] == [("8-K", 1, "a.htm"), ("EX-99.1", 2, "ex991.htm")]
    assert parse_header(b"<html>nothing</html>") == (None, [])


@pytest.mark.parametrize("docs, want", [
    ([("EX-99.2", 3, "b.htm"), ("EX-99.1", 2, "a.htm")], ["a.htm", "b.htm"]),
    ([("EX-99.2", 2, "b.htm"), ("EX-99", 3, "a.htm")], ["a.htm", "b.htm"]),                       # 没有 EX-99.1 时 EX-99 优先
    ([("EX-99.3", 4, "c.htm"), ("EX-99.2", 5, "b.htm")], ["b.htm", "c.htm"]),                     # 都没有时取编号最小的
    ([("EX-99.10", 4, "c.htm"), ("EX-99.2", 5, "b.htm")], ["b.htm", "c.htm"]),                    # 按数值比较，不按字符串
    ([("EX-99.1", 3, "second.htm"), ("EX-99.1", 2, "first.htm")], ["first.htm", "second.htm"]),   # 同类型按序号
    ([("EX-99.1", 2, "a.pdf"), ("EX-10.1", 3, "k.htm"), ("EX-99.1", 4, "logo.jpg")], []),         # 只有 PDF
])
def test_html_exhibits_main_first(docs, want):
    ds = [{"type": t, "sequence": s, "filename": f, "description": ""} for t, s, f in docs]
    assert [d["filename"] for d in html_exhibits(ds)] == want


def test_exhibit_rank_order():
    types = ["EX-99.(A)", "EX-99.3", "EX-99.01", "EX-99", "EX-99.1", "EX-99.2"]
    assert sorted(types, key=exhibit_rank) == ["EX-99.1", "EX-99", "EX-99.01", "EX-99.2", "EX-99.3", "EX-99.(A)"]


def test_doc_ids_number_duplicates():
    ds = [{"type": "EX-99.1"}, {"type": "EX-99.1"}, {"type": "EX-99.2"}, {"type": "EX-99.1"}]
    assert doc_ids("0001-26-000001", ds) == ["0001-26-000001:EX-99.1", "0001-26-000001:EX-99.1:2", "0001-26-000001:EX-99.2", "0001-26-000001:EX-99.1:3"]


def submissions(rows):
    """rows: (accession, form, items, acceptance)"""
    return {"name": "X", "filings": {"files": [], "recent": {
        "accessionNumber": [r[0] for r in rows], "form": [r[1] for r in rows], "items": [r[2] for r in rows], "acceptanceDateTime": [r[3] for r in rows],
        "filingDate": [r[3][:10] for r in rows], "reportDate": [r[3][:10] for r in rows], "primaryDocument": ["x.htm"] * len(rows)}}}


def test_build_index_filters_items_forms_and_membership():
    subs = {1: submissions([("a1", "8-K", "2.02,9.01", "2020-02-03T21:05:00.000Z"), ("a2", "8-K", "5.02", "2020-02-04T21:05:00.000Z"), ("a3", "8-K/A", "2.02", "2020-02-05T21:05:00.000Z"),
                            ("a4", "10-Q", "", "2020-02-06T21:05:00.000Z"), ("a5", "8-K", "12.02", "2020-02-06T21:05:00.000Z"),
                            ("a6", "8-K", "2.02", "2014-12-30T21:05:00.000Z"), ("a7", "8-K", "2.02", "2021-06-01T12:00:00.000Z"), ("a8", "8-K", "2.02", "2021-01-05T12:00:00.000Z")]),
            2: submissions([("a1", "8-K", "2.02,9.01", "2020-02-03T21:05:00.000Z")])}                 # 联合申报：同一受理号挂在两家名下
    cm = pl.DataFrame({"ticker": ["A", "B", "C", "GONE"], "start": [D(2015, 1, 1)] * 4, "end": [D(2020, 12, 31)] * 4, "cik": [1, 2, 3, None]})
    ix, periods, st = build_index(lambda n: json.dumps(subs[int(n[3:13])]).encode() if int(n[3:13]) in subs else None, cm)
    assert ix["accession"].to_list() == ["a1", "a3", "a8"] and dict(ix.schema) == INDEX                # a8 在出池后 5 天，先收下；a6 早于 2015，a7 离池太远
    assert ix["ts_utc"][0] == T(2020, 2, 3, 21, 5)
    assert periods.select("cik", "period_end").rows() == [(1, D(2020, 2, 6))]                          # 只有 a4 是 10-Q
    assert st["joint_filings_dropped"] == 1 and st["ciks_without_submissions"] == [3] and st["item_202_filings"] == 6


def test_near_membership_uses_eastern_date():
    ix = pl.DataFrame({"accession": ["x"], "cik": [1], "form": ["8-K"], "items": ["2.02"], "ts_utc": [T(2015, 1, 1, 2, 0)], "filing_date": [None], "report_date": [None]}, schema=INDEX)
    cm = pl.DataFrame({"ticker": ["A"], "start": [D(2014, 1, 1)], "end": [D(2020, 1, 1)], "cik": [1]})
    assert near_membership(ix, cm).is_empty()                                                            # UTC 是 2015-01-01，美东还是 2014-12-31


class FakeSec:
    def __init__(self, book):
        self.book, self.asked = book, []

    def get(self, url, cache=None, refresh=False):
        self.asked.append(url)
        return self.book.get(url)


def test_download_shards_and_resume(tmp_path):
    ix = pl.DataFrame({"accession": [f"000{i}-20-00000{i}" for i in range(5)], "cik": [7] * 5, "form": ["8-K"] * 5, "items": ["2.02"] * 5,
                       "ts_utc": [T(2020, 1, 1 + i) if i < 3 else T(2021, 1, 1 + i) for i in range(5)], "filing_date": [None] * 5, "report_date": [None] * 5}, schema=INDEX)
    book = {}
    for a in ix["accession"][:4]:                                                                        # 第 5 份的清单是 404
        book[header_url(7, a)] = header(docs=(("8-K", 1, "a.htm"), ("EX-99.1", 2, "ex991.htm"), ("EX-99.2", 3, "ex992.htm"), ("EX-99.1", 4, "x.pdf")))
        for f in ("ex991.htm", "ex992.htm"):
            book[header_url(7, a).rsplit("/", 1)[0] + "/" + f] = f"<p>{a} {f}</p>".encode()
    c = FakeSec(book)
    assert download(c, ix[:4], tmp_path, per_shard=2, workers=3) == (4, [])
    assert [str(p.relative_to(tmp_path)) for p in shards(tmp_path)] == ["year=2020/part-00000.parquet", "year=2020/part-00001.parquet", "year=2021/part-00000.parquet"]
    assert not any(u.endswith(".pdf") for u in c.asked) and len(c.asked) == 4 * 3
    n = len(c.asked)
    assert download(c, ix, tmp_path, per_shard=2, workers=3) == (1, []) and len(c.asked) == n + 2              # 只补新的一份，追加新分片
    assert download(c, ix, tmp_path, per_shard=2, workers=3) == (0, []) and len(c.asked) == n + 2              # 404 也已记录，不再请求
    df = pl.concat([pl.read_parquet(p) for p in shards(tmp_path)])
    assert df.filter(pl.col("kind") == "exhibit").height == 8 and df.filter((pl.col("kind") == "header") & pl.col("content").is_null())["accession"].to_list() == [ix["accession"][4]]
    assert not list(tmp_path.rglob("tmp-*"))


def test_one_failing_filing_does_not_stop_the_download(tmp_path):
    ix = index_rows(*[(f"0001-20-00000{i}", 7, T(2020, 1, 1 + i)) for i in range(3)])
    A, B, C = ix["accession"]
    book = {header_url(7, a): header(docs=(("8-K", 1, "a.htm"),)) for a in (A, B, C)}

    class Flaky(FakeSec):
        def get(self, url, cache=None, refresh=False):
            if url in self.broken:
                raise SecError(url)
            return super().get(url)
    c = Flaky(book)
    c.broken = {header_url(7, B), header_url(7, C), header_url(7, C).replace("-index-headers.html", ".txt")}
    full = b"<SEC-HEADER>\n<ACCEPTANCE-DATETIME>20200102070000\n</SEC-HEADER>\n<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<FILENAME>n.htm\n<TEXT>\n<p>long body</p>\n</TEXT>\n</DOCUMENT>"
    book[header_url(7, B).replace("-index-headers.html", ".txt")] = full                     # 清单页面 502，全文可用
    book[header_url(7, B).rsplit("/", 1)[0] + "/n.htm"] = b"<p>news</p>"
    assert download(c, ix, tmp_path) == (2, [C])
    df = pl.read_parquet(shards(tmp_path)[0])
    assert df.filter(pl.col("accession") == B)["filename"].to_list() == [None, "n.htm"] and b"long body" not in df.filter(pl.col("accession") == B)["content"][0]
    c.broken = set()
    assert download(c, ix, tmp_path) == (1, []) and len(shards(tmp_path)) == 2               # 只补失败的那份
    c.broken = {u for a in ("0001-20-000007",) for u in (header_url(7, a), header_url(7, a).replace("-index-headers.html", ".txt"))}
    with pytest.raises(SecError, match="all 1 filings"):
        download(c, index_rows(("0001-20-000007", 7, T(2020, 2, 1))), tmp_path)


def test_earnings_8k_needs_the_exact_item():
    h = pl.DataFrame({"accession": ["a", "b", "c"], "cik": [1] * 3, "form": ["8-K", "8-K", "8-K12B"], "items": ["1.01, 2.02", "12.02", "2.02"], "ts_utc": [None] * 3,
                      "filing_date": [None] * 3, "report_date": [None] * 3}, schema=INDEX)
    assert earnings_8k(h)["accession"].to_list() == ["a"]


CAL = np.arange("2019-12-30", "2022-03-01", dtype="datetime64[D]")
CAL = CAL[np.is_busday(CAL)]
NEWS = "Example Inc. Reports First Quarter Results"
LONG = "Revenue grew on strong demand in every region of the world. " * 12


def test_choose_main_prefers_the_exhibit_with_a_headline():
    appendix, release = ("Example Supplemental Information First Quarter 2020", LONG), (NEWS, LONG)
    assert choose_main([appendix, release]) == 1                       # Prologis：财务附录在 EX-99.1，新闻稿在 EX-99.2
    assert choose_main([release, appendix]) == 0 and choose_main([release, release]) == 0
    assert choose_main([appendix, (NEWS, "too short")]) == 0           # 正文太短的不换
    assert choose_main([("", LONG), ("Slides", LONG)]) == 0            # 都没有新闻标题时按编号
    assert choose_main([("Example Declares Quarterly Dividend", LONG), release]) == 1                    # 股息公告排在前面
    assert choose_main([("", "Example Inc. today reported financial results. " + LONG), release]) == 0   # 没抓到标题，但导语说明是业绩稿


def cikmap(*rows):
    return pl.DataFrame([dict(zip(("ticker", "start", "end", "cik"), r)) for r in rows], schema={"ticker": pl.Utf8, "start": pl.Date, "end": pl.Date, "cik": pl.Int64})


def index_rows(*rows):
    return pl.DataFrame([{"accession": a, "cik": c, "form": "8-K", "items": "2.02", "ts_utc": ts, "filing_date": ts.date(), "report_date": None} for a, c, ts in rows], schema=INDEX)


def test_assign_tickers_uses_the_event_day():
    cm = cikmap(("FB", D(2015, 1, 1), D(2020, 6, 8), 1), ("META", D(2020, 6, 9), D(2026, 12, 31), 1),
                ("GOOG", D(2015, 1, 1), D(2026, 12, 31), 2), ("GOOGL", D(2015, 1, 1), D(2026, 12, 31), 2), ("OLD", D(2015, 1, 1), D(2020, 3, 31), 3))
    ix = index_rows(("a", 1, T(2020, 6, 8, 12, 0)), ("b", 1, T(2020, 6, 8, 21, 0)), ("c", 2, T(2020, 6, 8, 12, 0)), ("d", 3, T(2020, 4, 3, 12, 0)))
    got = dict(assign_tickers(ix, cm, CAL, {"GOOG": "GOOGL"}).iter_rows())
    assert got == {"a": "FB", "b": "META", "c": "GOOGL", "d": "OLD"}    # b 在 6-08 盘后，day0 是 6-09，已换代码


def test_build_docs(tmp_path):
    ix = index_rows(("0001-20-000001", 1, T(2020, 4, 1, 12, 0)), ("0001-20-000002", 1, T(2020, 7, 1, 12, 0)), ("0001-20-000003", 1, T(2020, 10, 1, 12, 0)), ("0001-20-000009", 1, T(2020, 12, 1, 12, 0)))
    page = lambda title: f"<p><b>{title}</b></p><p>{LONG}</p>".encode()
    u = lambda a, f: header_url(1, a).rsplit("/", 1)[0] + "/" + f
    A, B, C = ix["accession"][:3]
    book = {header_url(1, A): header(docs=(("8-K", 1, "a.htm"), ("EX-99.1", 2, "app.htm"), ("EX-99.2", 3, "news.htm"), ("EX-99.2", 4, "more.htm"))),
            u(A, "app.htm"): page("Example Supplemental Information"), u(A, "news.htm"): page(NEWS), u(A, "more.htm"): page("Slides"),
            header_url(1, B): header(docs=(("8-K", 1, "a.htm"), ("EX-99.1", 2, "x.pdf")))}                # B 只有 PDF；C 的清单是 404
    download(FakeSec(book), ix[:3], tmp_path)
    docs, heads, quality = build_docs(ix, tmp_path, cikmap(("EX", D(2015, 1, 1), D(2026, 12, 31), 1)), CAL, {})
    assert dict(docs.schema) == DOCS and docs["doc_id"].to_list() == [f"{A}:EX-99.1", f"{A}:EX-99.2", f"{A}:EX-99.2:2"]
    assert docs.filter("is_main")["title"].to_list() == [NEWS] and quality.filter("main_switched")["doc_id"].to_list() == [f"{A}:EX-99.2"]
    assert docs["body_chars"][1] == len(docs["body"][1]) and docs["ticker"].unique().to_list() == ["EX"]
    assert dict(heads.select("accession", "status").iter_rows()) == {A: "ok", B: "not_html", C: "no_header"}      # 第 4 份还没下载，不出现
    assert heads["ts_header_et"][0] == T(2026, 11, 2, 16, 30, 23)
