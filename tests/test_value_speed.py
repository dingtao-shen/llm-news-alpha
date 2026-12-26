"""第二轮的两步模型：重新拟合、合并训练、打乱文本、分组缩放、消化速度。全部用合成数据。"""
import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import Ridge

from data.quarters import quarter_of
from models import speed as sp
from models import value as mv
from models.ridge_suffstats import FIXED_LAMBDA_REL, LAMBDA_REL
from models.text_config import KEYS as CONFIG_KEYS
from tests.test_text_r2 import GOOD
from text.embed import write_shard

D = dt.date


def sample(per_month=40, first=2015, last=2020, P=6, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    date = np.array([np.datetime64(D(y, m, int(rng.integers(1, 28)))) for y in range(first, last + 1) for m in range(1, 13) for _ in range(per_month)])
    X = rng.normal(size=(len(date), P)).astype(np.float32) * np.linspace(1, 3, P); b = np.linspace(-0.02, 0.03, P)
    return X, date, X @ b + noise * 0.05 * rng.normal(size=len(date)), b


YEAR = lambda d: d.astype("datetime64[Y]").astype(int) + 1970


# ---------------------------------------------------------------- 滚动 Ridge
def test_refit_matches_sklearn_on_the_longer_window():
    X, date, y, _ = sample(); y[::17] = np.nan; every = np.ones(len(y), bool)
    f, = mv.rolling(X, date, y, every, every, (2019,)); yr, ok = YEAR(date), np.isfinite(y)
    unit = lambda rows: ((X[rows] - X[rows].astype(float).mean(0)) ** 2).sum() / X.shape[1]
    short, long = (ok & (yr <= 2017)), (ok & (yr <= 2018))
    lam = f.info["lambda_rel"] * unit(short)                                                # 选定的 λ 原样用于重新拟合
    sk = Ridge(alpha=lam).fit(X[long].astype(float), y[long])
    assert np.allclose(f.v[:, 0], sk.predict(X[yr == 2019].astype(float)), atol=1e-7) and (f.rows == np.flatnonzero(yr == 2019)).all()
    fixed = Ridge(alpha=FIXED_LAMBDA_REL * unit(long)).fit(X[long].astype(float), y[long])
    assert np.allclose(f.fixed[:, 0], fixed.predict(X[yr == 2019].astype(float)), atol=1e-7)
    before = Ridge(alpha=lam).fit(X[short].astype(float), y[short])
    q4 = np.flatnonzero((yr == 2018) & (date >= np.datetime64("2018-10-01")))
    assert (f.lead_rows == q4).all() and np.allclose(f.lead[:, 0], before.predict(X[q4].astype(float)), atol=1e-7)          # 断点用的分数由重新拟合之前的模型打
    assert f.info["refit_through"] == 2018 and f.info["train_years"] == [2015, 2017]
    old, = mv.rolling(X, date, y, every, every, (2019,), refit=False)
    assert np.allclose(old.v[:, 0], before.predict(X[yr == 2019].astype(float)), atol=1e-7) and old.info["refit_through"] == 2017


def test_scores_do_not_depend_on_the_test_year_or_later():
    X, date, y, _ = sample(); every = np.ones(len(y), bool); yr = YEAR(date)
    a, = mv.rolling(X, date, y, every, every, (2018,))
    y2 = np.where(yr >= 2018, 99.0 * np.sin(np.arange(len(y))), y); X2 = X.copy(); X2[yr > 2018] = 7
    b, = mv.rolling(X2, date, y2, every, every, (2018,))
    assert np.array_equal(a.v, b.v) and np.array_equal(a.lead, b.lead)


def test_training_and_scoring_samples_are_separate():
    X, date, y, _ = sample(); other = np.arange(len(y)) % 2 == 0
    f, = mv.rolling(X, date, y, other, ~other, (2018,))
    y2 = np.where(other, y, -y)
    g, = mv.rolling(X, date, y2, other, ~other, (2018,))
    assert not other[f.rows].any() and np.array_equal(f.v, g.v)                              # 打分的样本不影响训练
    with pytest.raises(ValueError, match="no training events in 2015"):
        mv.rolling(X, date, np.where(YEAR(date) == 2015, np.nan, y), other, ~other, (2018,))


def test_shuffling_shares_one_decomposition_and_destroys_the_signal():
    X, date, y, _ = sample(); y[::13] = np.nan; every = np.ones(len(y), bool)
    q = date.astype("datetime64[M]").astype(int) // 3 * 2 + np.isfinite(y)
    p = mv.shuffles(q, 3, seed=1)
    f, = mv.rolling(X, date, y, every, every, (2019,), perms=p)
    for k in range(3):                                                                       # 与“真的把文本换位再跑一遍”相同
        g, = mv.rolling(X[p[k]], date, y, every, every, (2019,))
        assert np.allclose(f.v[:, k], g.v[:, 0], atol=1e-7) and np.allclose(f.lead[:, k], g.lead[:, 0], atol=1e-7)
    real, = mv.rolling(X, date, y, every, every, (2019,))
    m = date.astype("datetime64[M]")
    assert mv.mean_ic(m[real.rows], real.v, y[real.rows])[0] > 0.8 and np.abs(mv.mean_ic(m[f.rows], f.v, y[f.rows])).max() < 0.25
    bad = p.copy(); bad[0] = np.roll(np.arange(len(y)), 1)
    with pytest.raises(ValueError, match="only be permuted"):
        mv.rolling(X, date, y, every, every, (2019,), perms=bad)


def test_monthly_rank_ic_matches_polars():
    from models.ridge_suffstats import monthly_ic
    rng = np.random.default_rng(0); d = np.array([np.datetime64(D(2020, 1 + i % 3, 1 + i % 28)) for i in range(150)]); s, y = rng.normal(size=(150, 2)), np.round(rng.normal(size=150), 1)
    y[:5] = np.nan
    m, ic = mv.rank_ic(d.astype("datetime64[M]"), s, y); ok = np.isfinite(y)
    want = monthly_ic(pl.DataFrame({"datetime": d[ok]}), s[ok, 1], y[ok])["ic"].to_numpy()
    assert len(m) == 3 and np.allclose(ic[:, 1], want) and np.isnan(mv.mean_ic(d.astype("datetime64[M]"), s, y, min_month=99)).all()


# ---------------------------------------------------------------- 分组缩放
def test_scales_use_only_earlier_test_years():
    n = 2400; rng = np.random.default_rng(0); v = rng.normal(size=(n, 1)); g = np.tile(np.arange(6), n // 6); g[:5] = -1
    slope = np.array([0.5, 1, 2, 5, -1, 1.5, 1.0])[g]                                         # 组 3 截到 3，组 4 截到 0
    y = slope * v[:, 0] + 2.0
    fold = lambda yr, rows: mv.Fold(yr, rows, v[rows], v[rows], rows[:3], v[rows[:3]], v[rows[:3]], {})
    a, b = np.arange(n // 2), np.arange(n // 2, n)
    first, second = mv.apply_scales([fold(2017, a), fold(2018, b)], y, g)
    assert np.array_equal(first.v, v[a]) and first.info["scale_years"] == [] and second.info["scale_years"] == [2017]
    assert [second.info["scales"][str(k)] for k in range(6)] == pytest.approx([0.5, 1, 2, 3, 0, 1.5]) and np.allclose(second.v[:, 0], v[b, 0] * np.array([0.5, 1, 2, 3, 0, 1.5])[g[b]])
    y2 = y.copy(); y2[b] = 0
    assert np.array_equal(mv.apply_scales([fold(2017, a), fold(2018, b)], y2, g)[1].v, second.v)
    assert mv.scale_groups(np.array([0, 2, None], dtype=object), np.array(["after_hours", "intraday", "pre_market"])).tolist() == [1, 4, -1]


# ---------------------------------------------------------------- 整条流程
def world(tmp_path, seed=0):
    """两个数据集，向量里有公司固有的部分和这一次的新内容；只有新内容影响收益。最后两家公司同时在两个数据集里。"""
    rng = np.random.default_rng(seed); rows, vecs = [], {}
    b = np.array([0.03, -0.02, 0.01, 0.0])
    for ds, firms in (("edgar8k", range(0, 30)), ("edgar8k_smid", range(28, 70))):
        for c in firms:
            base = np.random.default_rng(1000 + c).normal(0, 3, 4)
            for y in range(2015, 2022):
                for q in range(4):
                    day = D(y, 3 * q + 1, 1 + (c * 7 + q) % 27); doc = f"{c}-{y}{q}:EX-99.1"
                    r = np.random.default_rng(hash((c, y, q)) % 2 ** 32); new = r.normal(0, 1, 4)
                    vecs[doc] = (base + new).astype(np.float16)
                    rows.append({"event_id": f"{ds}{c}:{day}", "doc_id": doc, "datetime": day, "instrument": f"T{c}", "cik": c, "ts_et": dt.datetime.combine(day, dt.time(8)), "timing": "pre_market" if c % 2 else "after_hours",
                                 "tradable": True, "quarter": quarter_of(day), "size_tercile": c % 3, "industry": "banks" if c % 2 else "energy_mining", "dataset": ds, "ret_d0": float(new @ b + r.normal(0, 0.02)), "duplicate": ds == "edgar8k_smid" and c < 30})
    ev = pl.DataFrame(rows).sort("dataset", "datetime", "instrument")
    for ds in ("edgar8k", "edgar8k_smid"):
        docs = sorted(ev.filter(pl.col("dataset") == ds)["doc_id"])
        for enc, k in (("pit4b_201312", 1.0), ("pit4b_201912", 2.0), ("llama3_base", 3.0)):
            d = tmp_path / ds / enc / "head2048"; d.mkdir(parents=True)
            write_shard(d / "part-00000.parquet", docs, np.stack([vecs[x] * np.float16(k) for x in docs]).astype(np.float16))
    return ev, {ds: tmp_path / ds for ds in ("edgar8k", "edgar8k_smid")}


def test_pipeline_end_to_end(tmp_path):
    ev, roots = world(tmp_path); both = ("edgar8k", "edgar8k_smid")
    cfg = GOOD | {"scales": True}
    p, rep = mv.run(ev, cfg, both, "edgar8k_smid", range(2017, 2022), roots, min_month=5)
    sp.check_out_of_sample(rep)
    assert set(CONFIG_KEYS) == set(rep["config"]) and p["instrument"].n_unique() == 42 and set(p.filter(~pl.col("lead"))["test_year"]) == set(range(2017, 2022))
    lead = p.filter("lead"); assert (lead["datetime"].dt.year() + 1 == lead["test_year"]).all() and (lead["datetime"].dt.quarter() == 4).all()
    j = p.filter(~pl.col("lead")).join(ev.filter(pl.col("dataset") == "edgar8k_smid").select("event_id", "ret_d0"), on="event_id")
    ic = lambda x: mv.mean_ic(x["datetime"].to_numpy().astype("datetime64[M]"), x[["v"]].to_numpy(), x["ret_d0"].to_numpy(), 5)[0]
    raw, _ = mv.run(ev, cfg | {"history": False, "scales": False}, both, "edgar8k_smid", range(2017, 2022), roots, min_month=5)
    j0 = raw.filter(~pl.col("lead")).join(ev.filter(pl.col("dataset") == "edgar8k_smid").select("event_id", "ret_d0"), on="event_id")
    assert ic(j) > 0.6 and ic(j) > ic(j0)                                                    # 减历史去掉公司固有的部分
    n = lambda train: mv.run(ev, cfg, train, "edgar8k_smid", (2018,), roots, min_month=5)[1]["windows"][0]["n_train"]
    assert n(both) == 70 * 8 and n(("edgar8k",)) == 30 * 8 and n(("edgar8k_smid",)) == 42 * 8          # 两边都有的公司合并时只算一次
    s, _ = mv.run(ev, cfg, both, "edgar8k_smid", range(2017, 2022), roots, n_shuffles=2, min_month=5)
    assert s.columns[-2:] == ["p00", "p01"] and len(s) == len(p)
    js = s.filter(~pl.col("lead")).rename({"p00": "v"}).join(ev.filter(pl.col("dataset") == "edgar8k_smid").select("event_id", "ret_d0"), on="event_id")
    assert abs(ic(js)) < 0.2


def test_encoder_rules_apply_inside_the_pipeline(tmp_path):
    ev, roots = world(tmp_path)
    late = GOOD | {"encoder_from_2020": "pit4b_201912", "scales": False}
    _, rep = mv.run(ev, late, ("edgar8k",), "edgar8k", range(2018, 2022), roots, min_month=5)
    assert rep["encoders"] == {"pit4b_201312": [2018, 2019], "pit4b_201912": [2020, 2021]}
    with pytest.raises(PermissionError):
        mv.run(ev, GOOD, ("edgar8k",), "edgar8k", (2021,), roots, blocks=[("llama3_base", (2021,))], min_month=5)
    mv.run(ev, GOOD, ("edgar8k",), "edgar8k", (2021,), roots, blocks=[("llama3_base", (2021,))], control=True, min_month=5)
    lost = ev.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(pl.lit("zzz")).otherwise("doc_id").alias("doc_id"))
    with pytest.raises(ValueError, match="have no embedding"):
        mv.run(lost, GOOD, ("edgar8k",), "edgar8k", (2021,), roots, min_month=5)


# ---------------------------------------------------------------- 消化速度
def speed_world(theta, n=60_000, noise=0.01, seed=0, first="2017-01-02", last="2020-12-31"):
    rng = np.random.default_rng(seed); days = np.array([d.date() for d in pd.bdate_range("2016-12-01", "2021-03-31")], dtype="datetime64[D]")
    pool = days[(days >= np.datetime64(first)) & (days <= np.datetime64(last))]; d = np.sort(rng.choice(pool, n))
    z = np.column_stack([rng.random(n), rng.integers(0, 2, n), rng.normal(3, 0.5, n), rng.random(n), rng.random(n)])
    v = rng.normal(0, 0.03, n)
    true = np.clip(theta[0] + (z - z.mean(0)) / z.std(0) @ np.array(theta[1:]), 0, 0.5)
    y = 0.002 + true * v + rng.normal(0, noise, n)
    ev = pl.DataFrame({"datetime": d, "tradable": rng.random(n) < 0.95}).with_columns(pl.col("datetime").cast(pl.Date)).with_columns(pl.col("datetime").dt.truncate("1q").alias("quarter"))
    return ev, v, z, y, days, true


def test_speed_model_recovers_a_known_delta():
    ev, v, z, y, days, true = speed_world([0.2, -0.06, 0.03, 0.0, 0.0, 0.0])
    m = sp.walk_forward(ev, v, z, y, days, (2021,))[2021]
    assert m.theta0 == pytest.approx(0.2, abs=0.01) and m.theta[:2] == pytest.approx([-0.06, 0.03], abs=0.01) and np.abs(m.theta[2:]).max() < 0.01
    assert np.abs(m.delta(z) - true).mean() < 0.01 and np.allclose(sp.signal(v, z, m), v * m.delta(z)) and sp.signal(v, z, None) is v


def test_noise_shrinks_towards_one_common_speed():
    chosen, free = [], []                                                                    # 真实的 θ 全为 0：看多个样本的平均误差，不看单个样本
    for seed in range(12):
        ev, v, z, y, days, _ = speed_world([0.15, 0, 0, 0, 0, 0], n=4000, noise=0.08, seed=seed)
        m = sp.walk_forward(ev, v, z, y, days, (2021,))[2021]; A = np.column_stack([np.ones(len(v)), v, v[:, None] * (z - z.mean(0)) / z.std(0)])
        chosen.append((m.theta ** 2).mean()); free.append((sp._solve(A, y, 0.0)[2:] ** 2).mean())
    assert np.mean(chosen) < 0.6 * np.mean(free) and (sp._solve(A, y, np.inf)[2:] == 0).all()


def test_delta_is_clipped_and_missing_state_gets_the_common_speed():
    m = sp.Speed(0.2, np.array([1.0, 0, 0, 0, 0]), np.zeros(5), np.ones(5), 1.0, 10)
    z = np.array([[-9.0, 0, 0, 0, 0], [9, 0, 0, 0, 0], [np.nan] * 5])
    assert sp.signal(np.ones(3), z, m).tolist() == pytest.approx([0.0, 0.5, 0.2])


def test_training_windows_end_before_the_test_year():
    ev, v, z, y, days, _ = speed_world([0.2, 0, 0, 0, 0, 0], n=3000)
    at = sp.training_rows(ev, days, 2019); d = ev["datetime"].to_numpy().astype("datetime64[D]")
    end = days[np.searchsorted(days, d[at]) + 5]
    assert end.max() < np.datetime64("2019-01-01") and d[at].min() >= np.datetime64("2017-01-01") and ev["tradable"].to_numpy()[at].all()
    assert (d[at] >= np.datetime64("2017-12-22")).any()                                      # 跨进 2018 年的事件对 2019 年可用
    y2 = np.where(at, y, 1e6)
    a, b = (sp.walk_forward(ev, v, z, t, days, (2019,))[2019] for t in (y, y2))
    assert a.theta0 == b.theta0 and np.array_equal(a.theta, b.theta)


def test_crowding_counts_each_filing_once_and_only_before_the_cutoff():
    ev = pl.DataFrame({"doc_id": ["a", "a", "b", "c"], "datetime": [D(2020, 1, 2)] * 4, "tradable": [True, True, True, False], "timing": ["after_hours", "after_hours", "pre_market", "intraday"], "size_rank": [0.1, 0.1, None, 0.3], "turnover_rank": [0.1] * 4, "vol_rank": [0.1] * 4})
    c = sp.crowding(ev); z = sp.z_matrix(ev, c)
    assert c["announcements"].to_list() == [2] and z[0].tolist() == pytest.approx([0.1, 1, np.log(2), 0.1, 0.1]) and np.isnan(z[2]).all() and z[3, 1] == 0


def test_in_sample_values_are_refused():
    w = {"test_year": 2019, "train_years": [2015, 2017], "val_year": 2018, "refit_through": 2018}
    sp.check_out_of_sample({"windows": [w]})
    with pytest.raises(ValueError, match="not out of sample"):
        sp.check_out_of_sample({"windows": [w | {"refit_through": 2019}]})


def test_a_document_in_two_data_sets_counts_once_in_the_history():
    ev = pl.DataFrame({"doc_id": ["a", "a", "b"], "cik": [1, 1, 1], "ts_et": [dt.datetime(2015, 1, 5, 8), dt.datetime(2015, 1, 5, 8), dt.datetime(2015, 4, 6, 8)], "datetime": [D(2015, 1, 5), D(2015, 1, 5), D(2015, 4, 6)], "industry": ["banks"] * 3})
    X = np.array([[2.0], [2.0], [6.0]], dtype=np.float32); one = ev[[0, 2]]
    twice, _ = mv.features(X, ev, True, False); once, _ = mv.features(X[[0, 2]], one, True, False)
    assert np.allclose(twice[[0, 2]], once) and twice[0] == twice[1]
