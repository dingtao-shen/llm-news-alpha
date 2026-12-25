"""8-K 接入：索引筛选、附件清单与主文档选择、分片下载与续跑。SEC 用假的客户端。"""
import datetime as dt
import json

import polars as pl
import pytest

from filings.sources.edgar8k import (INDEX, build_index, doc_ids, download, earnings_8k, exhibit_rank, header_url, html_exhibits, near_membership,
                                     parse_header, shards)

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
    ix, st = build_index(lambda n: json.dumps(subs[int(n[3:13])]).encode() if int(n[3:13]) in subs else None, cm)
    assert ix["accession"].to_list() == ["a1", "a3", "a8"] and dict(ix.schema) == INDEX                # a8 在出池后 5 天，先收下；a6 早于 2015，a7 离池太远
    assert ix["ts_utc"][0] == T(2020, 2, 3, 21, 5)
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
    assert download(c, ix[:4], tmp_path, per_shard=2, workers=3) == 4
    assert [str(p.relative_to(tmp_path)) for p in shards(tmp_path)] == ["year=2020/part-00000.parquet", "year=2020/part-00001.parquet", "year=2021/part-00000.parquet"]
    assert not any(u.endswith(".pdf") for u in c.asked) and len(c.asked) == 4 * 3
    n = len(c.asked)
    assert download(c, ix, tmp_path, per_shard=2, workers=3) == 1 and len(c.asked) == n + 1              # 只补新的一份，追加新分片
    assert download(c, ix, tmp_path, per_shard=2, workers=3) == 0 and len(c.asked) == n + 1              # 404 也已记录，不再请求
    df = pl.concat([pl.read_parquet(p) for p in shards(tmp_path)])
    assert df.filter(pl.col("kind") == "exhibit").height == 8 and df.filter((pl.col("kind") == "header") & pl.col("content").is_null())["accession"].to_list() == [ix["accession"][4]]
    assert not list(tmp_path.rglob("tmp-*"))


def test_earnings_8k_needs_the_exact_item():
    h = pl.DataFrame({"accession": ["a", "b", "c"], "cik": [1] * 3, "form": ["8-K", "8-K", "8-K12B"], "items": ["1.01, 2.02", "12.02", "2.02"], "ts_utc": [None] * 3,
                      "filing_date": [None] * 3, "report_date": [None] * 3}, schema=INDEX)
    assert earnings_8k(h)["accession"].to_list() == ["a"]
