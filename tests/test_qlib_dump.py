import pytest

from data.qlib_dump import check_dump

DAYS = ["2026-12-22", "2026-12-23", "2026-12-24"]


def make(tmp_path, cal=DAYS, features=("spy", "aapl")):
    src, q = tmp_path / "csv", tmp_path / "qlib"
    for d in (src / "_meta", q / "calendars", q / "instruments", *(q / "features" / f for f in features)):
        d.mkdir(parents=True)
    for t in ("SPY", "AAPL"):
        (src / f"{t}.csv").write_text("date,close\n" + "".join(f"{d},1\n" for d in DAYS))
    (src / "_meta" / "failed.csv").write_text("ticker\n")                      # 子目录里的 CSV 不算股票
    (q / "calendars" / "day.txt").write_text("\n".join(cal) + "\n")
    (q / "instruments" / "sp500.txt").write_text("AAPL\t2015-01-01\t2026-12-31\nGONE\t2015-01-01\t2016-01-01\n")
    return src, q


def test_check_dump_ok(tmp_path):
    assert check_dump(*make(tmp_path)) == {"calendar": (DAYS[0], DAYS[-1], 3), "instruments": 2, "members": 2, "members_without_price": ["GONE"]}


def test_calendar_must_equal_spy(tmp_path):
    with pytest.raises(ValueError, match="calendar differs.*2026-12-25"):
        check_dump(*make(tmp_path, cal=[*DAYS, "2026-12-25"]))


def test_instrument_count_must_match(tmp_path):
    with pytest.raises(ValueError, match="2 price CSVs but 1"):
        check_dump(*make(tmp_path, features=("spy",)))
