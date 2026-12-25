"""滚动 Ridge：求解器、窗口、跨年事件、缺标签、按月选 λ、确认期保护、无前视。"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest

from models import ridge_suffstats as rs
from models.aggregate import write_year
from models.ridge_suffstats import add_stats, crosses_year, monthly_ic, predict, ridge_path, run, suffstats

D = dt.date
DAYS = np.array(pd.bdate_range("2015-01-01", "2026-12-24"), dtype="datetime64[D]")
P, N = 6, 240                                                                                           # 每年 240 个事件


def test_ridge_path_matches_direct_solution_and_additivity():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 7)) * np.array([1, 2, 3, 1, 1, 0.5, 2]) + 5
    B = rng.standard_normal((7, 2))
    Y = X @ B + rng.standard_normal((300, 2)) * 0.1 + np.array([1.0, -2.0])
    st = add_stats([suffstats(X[:120], Y[:120]), suffstats(X[120:], Y[120:])])    # 分块累加 = 整体
    lambdas = [0.1, 10.0, 1000.0]
    betas, intercepts, w = ridge_path(st["XtX"], st["Xsum"], st["Xty"], st["ysum"], int(st["n"]), lambdas)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    for k, lam in enumerate(lambdas):
        direct = np.linalg.solve(Xc.T @ Xc + lam * np.eye(7), Xc.T @ Yc)
        assert np.allclose(betas[k], direct, atol=1e-8)
        assert np.allclose(intercepts[k], Y.mean(0) - X.mean(0) @ direct, atol=1e-8)
    assert np.all(w >= 0) and betas.shape == (3, 7, 2)
    assert np.allclose(betas[0], B, atol=0.05) and np.corrcoef(predict(X, betas[0, :, 0], intercepts[0, 0]), Y[:, 0])[0, 1] > 0.99


def test_events_whose_window_crosses_the_year_end():
    d = lambda *x: np.array(x, dtype="datetime64[D]")
    # 2019 年最后两个工作日是 12-30、12-31；2020 年头两个是 01-01、01-02（这里的日历不含节假日）
    ev = d("2019-12-30", "2019-12-31", "2020-01-01", "2020-01-02")
    assert crosses_year(ev, DAYS, "car01").tolist() == [False, True, False, False]                         # 收益日是 d0、d0+1
    assert crosses_year(ev, DAYS, "car_m1_p1").tolist() == [False, True, True, False]                      # 收益日从 d0−1 起


def test_monthly_ic_groups_by_month_and_skips_thin_months():
    k = pl.DataFrame({"datetime": [D(2020, 1, 2 + i % 20) for i in range(30)] + [D(2020, 2, 3)] * 30 + [D(2020, 3, 2)] * 5, "instrument": [str(i) for i in range(65)]})
    up = np.r_[np.arange(30), np.arange(30), np.arange(5)].astype(float)
    y = np.r_[np.arange(30), -np.arange(30), np.arange(5)].astype(float)
    ic = monthly_ic(k, up, y)
    assert ic["ic"].round(6).to_list() == [1.0, -1.0] and rs.ic_summary(ic)["mean"] == pytest.approx(0) and rs.ic_summary(ic)["months"] == 2


def make(root, model_dirs, seed=0, scale=1.0):
    """每年 N 个事件，car01 = 0.03·x0 + 噪声，写成事件嵌入。返回 labels（全部股票-日里只有事件那天有值）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(2015, 2027):
        cal = DAYS[DAYS.astype("datetime64[Y]").astype(int) + 1970 == y]
        d = np.sort(np.r_[cal[-1:], cal[:1], rng.choice(cal[1:-1], N - 2)])                                # 每年都放一个最后一天、一个第一天
        X = rng.standard_normal((N, P)); car = 0.03 * X[:, 0] + rng.normal(0, 0.02, N)
        keys = pl.DataFrame({"datetime": d, "instrument": [f"T{i:03d}" for i in range(N)], "doc_id": [f"{y}-{i}" for i in range(N)]}).with_columns(pl.col("datetime").cast(pl.Date))
        for m in model_dirs:
            write_year(root / m / "head" / f"year={y}.parquet", keys, (X * scale).astype(np.float32))
        rows.append(keys.select("datetime", "instrument").with_columns(pl.Series("car01", car), pl.Series("car_m1_p1", car + rng.normal(0, 0.01, N))))
    lab = pl.concat(rows)
    full = pl.DataFrame({"datetime": DAYS}).with_columns(pl.col("datetime").cast(pl.Date), pl.lit("CAL").alias("instrument"), pl.lit(None, dtype=pl.Float64).alias("car01"), pl.lit(None, dtype=pl.Float64).alias("car_m1_p1"))
    return pl.concat([lab, full])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("agg")
    return root, make(root, ["finbert"])


@pytest.fixture(scope="module")
def result(world):
    return run("finbert", "head", *world, min_month=15)


def test_windows_expand_and_never_overlap(result):
    pred, _, r = result
    assert [w["test_year"] for w in r["windows"]] == list(range(2020, 2027))
    for w in r["windows"]:
        assert w["train_years"] == [2015, w["test_year"] - 2] and w["val_year"] == w["test_year"] - 1
        n = w["test_year"] - 1 - 2015
        m, s = w["targets"]["car01"], w["targets"]["car_m1_p1"]
        assert m["n_train"] == n * (N - 1) and m["n_val"] == N - 1 and m["dropped_crossing_year"] == n + 1                # 每年最后一天那个事件剔除
        assert s["n_train"] == n * (N - 2) and s["n_val"] == N - 2                                                        # 另剔除每年第一天
    assert len(pred) == 7 * N and pred["score"].null_count() == 0                                                         # 测试年不剔除


def test_prediction_explains_the_announcement_return(result):
    _, _, r = result
    for w in r["windows"][:4]:
        assert w["targets"]["car01"]["test"]["rank_ic"]["mean"] > 0.6 and w["targets"]["car01"]["test_fixed"]["rank_ic"]["mean"] > 0.6


def test_confirmation_years_are_predicted_but_not_evaluated(result):
    pred, _, r = result
    by = {w["test_year"]: w["targets"]["car01"] for w in r["windows"]}
    assert all("test" in by[y] and "val_rank_ic_curve" in by[y] for y in range(2020, 2024))
    assert "val_rank_ic_curve" in by[2024] and not {"test", "test_fixed"} & set(by[2024])                                 # 2024 的验证年是 2023
    for y in (2025, 2026):
        assert not {"test", "test_fixed", "val_rank_ic_curve"} & set(by[y]) and "lambda_rel" in by[y]
    assert pred["datetime"].max().year == 2026


def test_columns_and_fixed_lambda(result):
    pred, _, r = result
    assert pred.columns == ["datetime", "instrument", "score", "score_fixed", "score_car_m1_p1", "score_car_m1_p1_fixed"]
    assert r["fixed_lambda_rel"] == 10 and min(abs(x - 10) for x in r["lambda_rel_grid"]) < 1e-9
    for y in range(2020, 2027):                                                                                           # 同一年内只差收缩程度
        g = pred.filter(pl.col("datetime").dt.year() == y)
        assert np.corrcoef(g["score"], g["score_fixed"])[0, 1] > 0.99


def test_fourth_quarter_scored_by_the_next_years_model(result):
    """prev_q4：键是上一年第四季度的全部事件，分数由当年模型给出，与当年分数同一量级。"""
    pred, lead, r = result
    assert lead["datetime"].dt.quarter().unique().to_list() == [4] and sorted(lead["datetime"].dt.year().unique()) == list(range(2019, 2026)) and lead.columns == pred.columns
    assert len(lead.filter(pl.col("datetime").dt.year() == 2022)) == len(pred.filter((pl.col("datetime").dt.year() == 2022) & (pl.col("datetime").dt.quarter() == 4)))
    for w in r["windows"]:
        y = w["test_year"]
        now, before = pred.filter(pl.col("datetime").dt.year() == y)["score"].std(), lead.filter(pl.col("datetime").dt.year() == y - 1)["score"].std()
        assert 0.7 < now / before < 1.4, y


def test_labels_from_the_test_year_on_do_not_matter(world, result):
    """测试年 2022：把 2022 年起的标签、以及跨年那几个事件的标签全改掉，预测不变。"""
    root, labels = world
    last = pl.col("datetime").is_in([DAYS[DAYS.astype("datetime64[Y]").astype(int) + 1970 == y][-1].astype(dt.date) for y in range(2015, 2022)])
    bad = labels.with_columns(pl.when((pl.col("datetime") >= D(2022, 1, 1)) | last).then(pl.col(c) * -50 + 7).otherwise(pl.col(c)).alias(c) for c in ("car01", "car_m1_p1"))
    a = result[0].filter(pl.col("datetime").dt.year() == 2022)
    b, bl, _ = run("finbert", "head", root, bad, test_years=[2022], min_month=15)
    assert a.equals(b) and result[1].filter(pl.col("datetime").dt.year() == 2021).equals(bl)
    val = labels.with_columns(pl.when(pl.col("datetime").dt.year() == 2020).then(-pl.col("car01")).otherwise(pl.col("car01")).alias("car01"))
    c, *_ = run("finbert", "head", root, val, test_years=[2022], min_month=15)
    assert not np.allclose(a["score"], c["score"])                                                                        # 训练年的标签当然有影响


def test_missing_labels_are_dropped_per_target_not_set_to_zero(world):
    root, labels = world
    gone = (pl.col("datetime").dt.year() == 2016) & (pl.col("instrument") < "T100")
    a, _, r = run("finbert", "head", root, labels.with_columns(pl.when(gone).then(None).otherwise(pl.col("car_m1_p1")).alias("car_m1_p1")), test_years=[2020], min_month=15)
    b, _, q = run("finbert", "head", root, labels, test_years=[2020], min_month=15)
    assert a["score"].equals(b["score"]) and not a["score_car_m1_p1"].equals(b["score_car_m1_p1"])
    assert r["windows"][0]["targets"]["car01"]["n_train"] == q["windows"][0]["targets"]["car01"]["n_train"]
    assert 90 < q["windows"][0]["targets"]["car_m1_p1"]["n_train"] - r["windows"][0]["targets"]["car_m1_p1"]["n_train"] <= 100


def test_chronobert_reads_the_version_of_each_test_year(tmp_path):
    labels = make(tmp_path, ["chronobert-20191231"]); make(tmp_path, ["chronobert-20201231"], scale=3.0)
    *_, r = run("chronobert", "head", tmp_path, labels, test_years=[2020, 2021], min_month=15)
    assert [w["embedding"] for w in r["windows"]] == ["chronobert-20191231", "chronobert-20201231"]
    with pytest.raises(FileNotFoundError, match="chronobert-20211231"):
        run("chronobert", "head", tmp_path, labels, test_years=[2022], min_month=15)


def test_too_few_events_to_choose_lambda_is_an_error(world):
    with pytest.raises(ValueError, match="no month has 500 events"):
        run("finbert", "head", *world, test_years=[2020], min_month=500)


def test_save(result, tmp_path):
    rs.save(*result, "finbert__head", tmp_path / "p", tmp_path / "r")
    assert pl.read_parquet(tmp_path / "p" / "finbert__head.parquet").equals(result[0]) and pl.read_parquet(tmp_path / "p" / "finbert__head__prev_q4.parquet").equals(result[1]) and json.loads((tmp_path / "r" / "finbert__head.json").read_text())["n_pred"] == 7 * N
