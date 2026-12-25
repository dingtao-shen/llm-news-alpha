"""data/build_universe.py：区间回放、代码变更保留、多次进出、钳位；再用仓库内真实 YAML 做健全性检查。"""
import datetime as dt
from pathlib import Path

import pytest

from data.build_universe import SRC_DIR, Interval, build_intervals, continuity_report, load_years, members_on

D = dt.date
Y2015 = {"year": 2015, "tickers_on_Jan_1": ["AAA", "FB", "OLD"], "changes": {
    "2015-03-02": {"difference": ["OLD"], "union": ["NEW"], "confidence_score": 0.9},
}}
Y2016 = {"year": 2016, "tickers_on_Jan_1": ["AAA", "FB", "NEW"], "changes": {
    "2016-06-09": {"difference": ["FB"], "union": ["META"]},   # 同日改代码
    "2016-09-01": {"difference": ["NEW"], "union": []},
    "2016-11-15": {"difference": [], "union": ["NEW"]},       # 退出后再加入
}}


def test_replay_intervals():
    iv = build_intervals([Y2016, Y2015], start=D(2015, 1, 1), end=D(2016, 12, 31))
    assert Interval("AAA", D(2015, 1, 1), D(2016, 12, 31)) in iv
    # 旧代码与新代码都保留，区间相接
    assert Interval("FB", D(2015, 1, 1), D(2016, 6, 8)) in iv
    assert Interval("META", D(2016, 6, 9), D(2016, 12, 31)) in iv
    assert Interval("OLD", D(2015, 1, 1), D(2015, 3, 1)) in iv
    # 两次进出 → 两个区间
    assert [x for x in iv if x.ticker == "NEW"] == [
        Interval("NEW", D(2015, 3, 2), D(2016, 8, 31)), Interval("NEW", D(2016, 11, 15), D(2016, 12, 31))]
    assert members_on(iv, D(2016, 6, 9)) == {"AAA", "META", "NEW"}
    assert members_on(iv, D(2016, 10, 1)) == {"AAA", "META"}
    assert continuity_report([Y2015, Y2016], iv) == []


def test_continuity_detects_mismatch():
    bad = dict(Y2016, tickers_on_Jan_1=["AAA", "FB"])  # 漏了 NEW
    iv = build_intervals([Y2015, bad], start=D(2015, 1, 1), end=D(2016, 12, 31))
    assert continuity_report([Y2015, bad], iv) and "NEW" in continuity_report([Y2015, bad], iv)[0]


START, END = D(2015, 1, 1), D(2026, 12, 31)


def test_real_yaml_2015_2026():
    years = load_years(Path(SRC_DIR), START, END)
    assert [y["year"] for y in years] == list(range(2015, 2027))
    iv = build_intervals(years, START, END)
    assert continuity_report(years, iv) == []                      # 每年年末回放的名单与下一年年初名单一致
    for y in range(2015, 2027):
        for day in (D(y, 1, 2), D(y, 6, 30), D(y, 12, 31)):
            assert 495 <= len(members_on(iv, day)) <= 510, day
    assert all(START <= x.start <= x.end <= END for x in iv)
    by = lambda t: [(x.start, x.end) for x in iv if x.ticker == t]
    assert by("FB")[0][1] + dt.timedelta(days=1) == by("META")[0][0] == D(2022, 6, 9)
    assert by("MMC")[0][1] + dt.timedelta(days=1) == by("MRSH")[0][0] == D(2026, 1, 14)
    assert by("FISV") == [(START, D(2023, 6, 6)), (D(2025, 11, 11), END)] and by("FI") == [(D(2023, 6, 7), D(2025, 11, 10))]


def test_extension_keeps_2015_2023_membership():
    """延长样本不改变 v1 时期的名单（v1：716 只、723 个区间）。"""
    old_end = D(2023, 12, 31)
    old = build_intervals(load_years(Path(SRC_DIR), START, old_end), START, old_end)
    assert (len({x.ticker for x in old}), len(old)) == (716, 723)
    new = build_intervals(load_years(Path(SRC_DIR), START, END), START, END)
    clipped = {Interval(x.ticker, x.start, min(x.end, old_end)) for x in new if x.start <= old_end}
    assert clipped == set(old)


def test_missing_year_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_years(tmp_path, START, END)
