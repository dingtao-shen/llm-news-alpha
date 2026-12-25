"""标签的窗口端点。手写价格逐个核对；装了 Qlib 时再用真正的 Qlib 引擎算一遍，确认 Ref 的正负方向。"""
import datetime as dt
import re

import numpy as np
import pandas as pd
import polars as pl
import pytest

from models.labels import DAILY, LABELS, WINDOWS, build_labels, excess

PLAN = {"car01": "Ref($adj_close,-1)/Ref($adj_close,1)-1", "drift_2_5": "Ref($adj_close,-5)/Ref($adj_close,-1)-1", "drift_2_20": "Ref($adj_close,-20)/Ref($adj_close,-1)-1",
        "drift_2_60": "Ref($adj_close,-60)/Ref($adj_close,-1)-1", "car_m1_p1": "Ref($adj_close,-1)/Ref($adj_close,2)-1", "pre_20_2": "Ref($adj_close,2)/Ref($adj_close,21)-1"}
N, D0 = 100, 30
DAYS = [d.date() for d in pd.bdate_range("2020-01-02", periods=N)]
STOCK = [100.0 + i * i / 7 for i in range(N)]           # 每天的价格都不同，端点错一天就对不上
SPY = [300.0 + 2 * i for i in range(N)]


def by_hand(p, i):
    """docs/plan.md 5.3 节的窗口，逐个写出端点。"""
    return {"car01": p[i + 1] / p[i - 1] - 1, "drift_2_5": p[i + 5] / p[i + 1] - 1, "drift_2_20": p[i + 20] / p[i + 1] - 1, "drift_2_60": p[i + 60] / p[i + 1] - 1,
            "car_m1_p1": p[i + 1] / p[i - 2] - 1, "pre_20_2": p[i - 2] / p[i - 21] - 1}


def with_pandas(p):
    s = pd.Series(p)
    ev = lambda e: eval(re.sub(r"Ref\(\$adj_close,(-?\d+)\)", r"s.shift(\1)", e).replace("$adj_close", "s"), {"s": s})
    return pl.DataFrame({"datetime": DAYS, **{k: ev(e).to_numpy() for k, e in LABELS.items()}, "ret": ev(DAILY).to_numpy()}).fill_nan(None)


def test_expressions_are_those_in_the_plan():
    assert LABELS == PLAN and set(WINDOWS) == set(PLAN)


def test_window_endpoints_on_hand_written_prices():
    raw = pl.concat([with_pandas(p).with_columns(pl.lit(t).alias("instrument")) for t, p in (("AAA", STOCK), ("SPY", SPY))])
    out = excess(raw)
    r = out.filter(pl.col("datetime") == DAYS[D0]).row(0, named=True)
    a, m = by_hand(STOCK, D0), by_hand(SPY, D0)
    for k in LABELS:
        assert r[f"raw_{k}"] == pytest.approx(a[k]) and r[k] == pytest.approx(a[k] - m[k]), k
    assert r["ret"] == pytest.approx(STOCK[D0] / STOCK[D0 - 1] - 1) and r["mkt"] == pytest.approx(SPY[D0] / SPY[D0 - 1] - 1)
    assert set(out["instrument"]) == {"AAA"}
    last = out.filter(pl.col("datetime") == DAYS[N - 60]).row(0, named=True)
    assert last["drift_2_60"] is None and last["drift_2_20"] is not None                                    # 窗口超出最后一天就为空


def write_qlib(root, prices):
    """手写 Qlib 的二进制格式：第一个 float32 是起始序号，后面是逐日的值。"""
    for d in ("calendars", "instruments"):
        (root / d).mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(map(str, DAYS)) + "\n")
    (root / "instruments" / "all.txt").write_text("".join(f"{t}\t{DAYS[a]}\t{DAYS[a + len(p) - 1]}\n" for t, (a, p) in prices.items()))
    for t, (a, p) in prices.items():
        f = root / "features" / t.lower(); f.mkdir(parents=True)
        np.array([a, *p], dtype="<f4").tofile(f / "adj_close.day.bin")


def test_real_qlib_engine_agrees(tmp_path):
    pytest.importorskip("qlib")
    write_qlib(tmp_path, {"SPY": (0, SPY), "AAA": (0, STOCK), "GONE": (0, STOCK[:50]), "NEW": (25, STOCK[25:])})
    out = build_labels(str(tmp_path), "2020-01-01")
    row = lambda t, i: out.filter((pl.col("instrument") == t) & (pl.col("datetime") == DAYS[i])).row(0, named=True)
    a, m = by_hand(STOCK, D0), by_hand(SPY, D0)
    for k in LABELS:
        assert row("AAA", D0)[k] == pytest.approx(a[k] - m[k], abs=1e-6), k
    gone, new = row("GONE", D0), row("NEW", D0)
    assert gone["drift_2_60"] is None and gone["drift_2_5"] == pytest.approx(row("AAA", D0)["drift_2_5"])     # 退市后没有价格：空，不截断
    assert new["pre_20_2"] is None and new["car01"] == pytest.approx(row("AAA", D0)["car01"])
    assert isinstance(out["datetime"][0], dt.date) and len(out.filter(pl.col("instrument") == "GONE")) == 50
