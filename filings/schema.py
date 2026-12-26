"""接口文件的表结构（docs/plan.md 5.2 节）。模块之间只通过这些文件交互；改结构要同步更新本文件、tests/test_interfaces.py、
CLAUDE.md 的接口一节和所有读写方。

DOCS（docs.parquet，接口文件 0，键 doc_id，按 doc_id 排序，行组大小 = 嵌入分片大小）：
  doc_id          str   `<受理号>:<附件类型>`；同一申报内同类型附件重复时末尾加序号
  ticker          str   day0 当天的成分股代码（BRK.B 写法）；双重股权公司填代表股票，所以一份申报只对应一个 ticker
  cik             int
  accession       str   受理号，带连字符
  form            str   8-K / 8-K/A
  items           str   申报的 Item 列表，如 "2.02,9.01"
  exhibit_type    str   EX-99.1 / EX-99 / …
  ts_utc          datetime  EDGAR 受理时间（acceptanceDateTime，UTC）
  title, body     str   新闻稿标题；去掉数字表格、前瞻性声明与公司简介之后的叙述正文
  body_chars      int   叙述正文字符数
  table_chars     int   被去掉的表格字符数
  url             str
  is_main         bool  主文档：每份申报恰好一份，事件表和嵌入只用它（选法见 filings/sources/edgar8k.py）

EVENTS（events.parquet，接口文件 1，键 event_id）：
  event_id        str   `<ticker>:<day0>`
  doc_id          str   主文档
  ticker          str
  ts_et           datetime  受理时间的美东本地时间（naive）
  day0            date  事件日：美东 16:00 前且为交易日归当日，否则归下一交易日（filings/align.py）
  timing          str   TIMINGS 之一：盘前 / 盘中 / 盘后
  fiscal_period_end date 对应财季的期末日，对不上时为空
  is_amendment, is_prelim, late_filing, in_sp500  bool；in_sp500 按 paths.raw.membership 判断，第二轮中小盘数据集里表示“在那个股票池里”

PRED（pred.parquet，接口文件 3，键 (datetime = day0, instrument)）：score = 文本意外。
接口文件 2 是嵌入分片：doc_id + fixed_size_list<float16, H>，由 text/embed.py 写出。
"""
import polars as pl

DOCS = {"doc_id": pl.Utf8, "ticker": pl.Utf8, "cik": pl.Int64, "accession": pl.Utf8, "form": pl.Utf8, "items": pl.Utf8, "exhibit_type": pl.Utf8,
        "ts_utc": pl.Datetime("us"), "title": pl.Utf8, "body": pl.Utf8, "body_chars": pl.Int32, "table_chars": pl.Int32, "url": pl.Utf8,
        "is_main": pl.Boolean}

TIMINGS = ("pre_market", "intraday", "after_hours")
EVENTS = {"event_id": pl.Utf8, "doc_id": pl.Utf8, "ticker": pl.Utf8, "ts_et": pl.Datetime("us"), "day0": pl.Date, "timing": pl.Utf8,
          "fiscal_period_end": pl.Date, "is_amendment": pl.Boolean, "is_prelim": pl.Boolean, "late_filing": pl.Boolean, "in_sp500": pl.Boolean}

PRED = {"datetime": pl.Date, "instrument": pl.Utf8, "score": pl.Float64}


def check_schema(df: pl.DataFrame, expected: dict, name: str) -> None:
    """列名与类型必须完全匹配 expected 的前缀顺序（允许额外列在后面）。"""
    cols = list(expected)
    assert df.columns[: len(cols)] == cols, f"{name}: columns {df.columns[: len(cols)]} != {cols}"
    for c, t in expected.items():
        assert df.schema[c] == t, f"{name}: {c} is {df.schema[c]}, expected {t}"
