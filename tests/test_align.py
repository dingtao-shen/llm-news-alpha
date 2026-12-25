"""事件日对齐：16:00 边界、盘前、周末、节假日、冬夏令时、越界。日历手写，含 2024-01-15 MLK 休市。"""
import numpy as np
import polars as pl

from filings.align import event_days, next_trading_days, to_et

CAL = np.array(["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17", "2024-01-18"], dtype="datetime64[D]")
D = np.datetime64


def day0(ts: str):
    return event_days(np.array([ts], dtype="datetime64[s]"), CAL)[0]


def test_close_boundary():
    assert day0("2024-01-11T15:59:59") == D("2024-01-11")
    assert day0("2024-01-11T16:00:00") == D("2024-01-12")


def test_pre_market_and_after_hours():
    assert day0("2024-01-11T06:30:00") == D("2024-01-11")
    assert day0("2024-01-11T00:00:00") == D("2024-01-11")
    assert day0("2024-01-11T21:45:00") == D("2024-01-12")


def test_weekend_and_holiday():
    assert day0("2024-01-12T17:00:00") == D("2024-01-16")     # 周五盘后 → 周二（周一 MLK 休市）
    assert day0("2024-01-13T10:00:00") == D("2024-01-16")     # 周六
    assert day0("2024-01-15T10:00:00") == D("2024-01-16")     # 休市的周一，16:00 前也不归当日
    assert day0("2024-01-15T18:00:00") == D("2024-01-16")


def test_out_of_calendar_is_nat():
    assert np.isnat(day0("2024-01-09T10:00:00"))              # 早于日历首日
    assert np.isnat(day0("2024-01-18T16:00:00"))              # day0 晚于日历末日
    assert day0("2024-01-10T09:00:00") == D("2024-01-10") and day0("2024-01-18T15:59:59") == D("2024-01-18")


def test_vectorised_order_is_kept():
    ts = np.array(["2024-01-17T17:00:00", "2024-01-11T08:00:00", "2024-01-12T16:00:00"], dtype="datetime64[s]")
    assert event_days(ts, CAL).tolist() == [D(x).item() for x in ("2024-01-18", "2024-01-11", "2024-01-16")]


def test_next_trading_days():
    t = np.array(["2024-01-12"], dtype="datetime64[D]")
    assert next_trading_days(CAL, t, 1)[0] == D("2024-01-16") and next_trading_days(CAL, t, 2)[0] == D("2024-01-17")
    assert np.isnat(next_trading_days(CAL, t, 4)[0])


def test_dst_switch_moves_the_utc_cutoff():
    """同一个 UTC 时刻 20:30，冬令时是 15:30（归当日），夏令时是 16:30（归次日）。2024-03-10 切换到夏令时。"""
    cal = np.array(["2024-03-08", "2024-03-11", "2024-03-12"], dtype="datetime64[D]")
    df = pl.DataFrame({"ts": ["2024-03-08 20:30:00", "2024-03-11 20:30:00"]}).with_columns(pl.col("ts").str.to_datetime())
    et = df.select(to_et(pl.col("ts")).alias("et"))["et"]
    assert et.dt.strftime("%Y-%m-%d %H:%M").to_list() == ["2024-03-08 15:30", "2024-03-11 16:30"]
    assert event_days(et.to_numpy(), cal).tolist() == [D("2024-03-08").item(), D("2024-03-12").item()]
