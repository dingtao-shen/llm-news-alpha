"""第二轮第一步：文本价值 v = 新闻稿向量对公告日反应 ret_d0 的样本外预测（docs/plan.md 16.4、16.5 节）。

滚动窗口，测试年 Y：2015 至 Y−2 年训练，Y−1 年选 λ（月均 Rank IC 最高），再并入 Y−1 年、用选定的 λ 重新拟合，预测 Y 年。
  - 训练集、验证集都只含 train 指定的数据集；score 指定给哪个数据集打分。
  - lead：上年第四季度事件的分数，只用来算 Y 年第一季度的分组断点。它由重新拟合之前的模型（训练到 Y−2 年）打，否则这些事件自己就在训练集里。
  - 固定 λ（trace(S)/P 的 10 倍）的结果同时给出。
  - 本模块不计算任何测试年的评价，也不读公告后收益。
分组缩放：v 乘以“市值三分位 × 盘前 / 盘后”的系数。系数 = 过去各测试年的样本外 v 对 ret_d0 的回归斜率，截断在 0 到 3；第一个测试年系数为 1。
安慰剂：同一数据集、同一季度内打乱“文本属于哪个事件”，标签不动。X'X 不变，所以许多次打乱共用一次特征分解。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from common import load_paths
from common import round2 as r2c
from common.encoders import check_cutoff
from common.limits import MIN_MONTH
from common.periods import FIRST_YEAR
from models.aggregate import load_embeddings
from models.labels_r2 import KEYS, STATE, load_labels
from models.ridge_suffstats import FIXED_LAMBDA_REL, LAMBDA_REL, add_stats, centred_trace, ridge_path, solve, suffstats
from models.text_config import encoder_blocks
from text.novelty import reference_mean, subtract_history, subtract_peers

SCALE_CLIP, MIN_GROUP = (0.0, 3.0), 100
KEEP = [*KEYS, *STATE]


# ---------------------------------------------------------------- 评价用的截面相关
def rank_ic(month: np.ndarray, s: np.ndarray, y: np.ndarray, min_month: int = MIN_MONTH) -> tuple[np.ndarray, np.ndarray]:
    """每月的 Rank IC。s：n×M。返回 (月份, 月×M)；事件少于 min_month 的月份跳过，分数全相同时为 NaN。"""
    ok = np.isfinite(y); months, rows = [], []
    for m in np.unique(month[ok]):
        at = ok & (month == m)
        if at.sum() < min_month:
            continue
        a, b = rankdata(s[at], axis=0), rankdata(y[at])
        a, b = a - a.mean(0), b - b.mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            rows.append((a * b[:, None]).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum()))
        months.append(m)
    return np.array(months), np.array(rows).reshape(len(rows), s.shape[1])


def mean_ic(month: np.ndarray, s: np.ndarray, y: np.ndarray, min_month: int = MIN_MONTH) -> np.ndarray:
    """各月平均；没有可用月份时为 NaN。"""
    _, ic = rank_ic(month, s, y, min_month)
    good = np.isfinite(ic); n = good.sum(0)
    return np.where(n > 0, np.where(good, ic, 0).sum(0) / np.maximum(n, 1), np.nan)


# ---------------------------------------------------------------- 滚动 Ridge
@dataclass
class Fold:
    """一个测试年的分数：行号与 行×L 的矩阵。"""
    year: int
    rows: np.ndarray
    v: np.ndarray
    fixed: np.ndarray
    lead_rows: np.ndarray
    lead: np.ndarray
    lead_fixed: np.ndarray
    info: dict


def shuffles(group: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n×N：第 l 行第 i 个 = 第 l 次打乱里，事件 i 用的是哪个事件的文本。只在 group 相同的事件之间打乱。"""
    rng, out = np.random.default_rng(seed), np.tile(np.arange(len(group)), (n, 1))
    for g in np.unique(group):
        at = np.flatnonzero(group == g)
        for row in out:
            row[at] = rng.permutation(at)
    return out


def rolling(X: np.ndarray, date: np.ndarray, y: np.ndarray, train: np.ndarray, score: np.ndarray, test_years, perms: np.ndarray | None = None, refit: bool = True, min_month: int = MIN_MONTH) -> list[Fold]:
    """X：N×P。date：事件日。y：目标，NaN 表示不能用来训练。train、score：布尔。perms：L×N，默认只有原样一列。
    perms 只能在 train、score、y 是否有值、季度都相同的事件之间打乱，否则 X'X 会变。"""
    date = date.astype("datetime64[D]"); year = date.astype("datetime64[Y]").astype(int) + 1970; month = date.astype("datetime64[M]")
    perms = np.arange(len(X))[None, :] if perms is None else perms
    use = train & np.isfinite(y)
    if not (np.array_equal(np.sort(perms, axis=1), np.tile(np.arange(len(X)), (len(perms), 1))) and (use[perms] == use).all() and (year[perms] == year).all()):
        raise ValueError("texts may only be permuted within the same year and sample")
    L, cache = len(perms), {}

    def stats(yr: int) -> dict:
        if yr not in cache:
            rows = np.flatnonzero(use & (year == yr))
            if not len(rows):
                raise ValueError(f"no training events in {yr}")
            Y = np.empty((len(X), L)) if L > 1 else y[:, None]
            if L > 1:
                for k, p in enumerate(perms):
                    Y[p, k] = y                                   # 事件 i 的标签配上文本 p[i]
            cache[yr] = suffstats(X[rows].astype(np.float64), Y[rows])
        return cache[yr]

    def scored(rows: np.ndarray, beta: np.ndarray, a: np.ndarray) -> np.ndarray:
        base = X[rows].astype(np.float64) @ beta + a
        if L == 1:
            return base
        own = np.full((len(X), L), np.nan); own[rows] = base
        return np.stack([own[p[rows], k] for k, p in enumerate(perms)], axis=1)

    out = []
    for ty in test_years:
        t0 = time.time()
        tr, va = add_stats([stats(y0) for y0 in range(FIRST_YEAR, ty - 1)]), np.flatnonzero(use & (year == ty - 1))
        unit = centred_trace(tr); lambdas = LAMBDA_REL * unit
        betas, inter, _ = ridge_path(tr["XtX"], tr["Xsum"], tr["Xty"], tr["ysum"], int(tr["n"]), lambdas)
        curve = np.array([mean_ic(month[va], scored(va, betas[k], inter[k]), y[va], min_month) for k in range(len(lambdas))])          # K×L
        if not np.isfinite(curve).any(0).all():
            raise ValueError(f"validation year {ty - 1}: no month has {min_month} events")
        best = np.where(np.isfinite(curve), curve, -np.inf).argmax(0)
        beta0, a0 = np.stack([betas[k, :, c] for c, k in enumerate(best)], axis=1), inter[best, np.arange(L)]
        f0, g0 = solve(tr, np.full(L, FIXED_LAMBDA_REL * unit))
        beta, a, f, g = beta0, a0, f0, g0
        if refit:
            full = add_stats([tr, stats(ty - 1)])
            beta, a = solve(full, lambdas[best]); f, g = solve(full, np.full(L, FIXED_LAMBDA_REL * centred_trace(full)))
        rows = np.flatnonzero(score & (year == ty)); quarter4 = month >= np.datetime64(f"{ty - 1}-10", "M")
        lead_rows = np.flatnonzero(score & (year == ty - 1) & quarter4)
        info = {"test_year": int(ty), "train_years": [FIRST_YEAR, int(ty - 2)], "val_year": int(ty - 1), "refit_through": int(ty - 1) if refit else int(ty - 2), "n_train": int(tr["n"]), "n_val": len(va),
                "n_test": len(rows), "lambda_rel": float(LAMBDA_REL[best[0]]), "lambda_at_edge": bool(best[0] in (0, len(lambdas) - 1)), "secs": round(time.time() - t0, 1)}
        out.append(Fold(int(ty), rows, scored(rows, beta, a), scored(rows, f, g), lead_rows, scored(lead_rows, beta0, a0), scored(lead_rows, f0, g0), info))
    return out


# ---------------------------------------------------------------- 分组缩放
def scale_groups(size_tercile: np.ndarray, timing: np.ndarray) -> np.ndarray:
    """市值三分位 × 盘后与否，0 到 5；没有市值的为 −1。盘中发布的很少，与盘前一组：都在当天收盘前反应。"""
    t = np.array([-1 if s is None or s != s else int(s) for s in size_tercile])
    return np.where(t < 0, -1, 2 * t + (timing == "after_hours"))


def fit_scales(v: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict[int, float]:
    """各组 y 对 v 的回归斜率，截断在 0 到 3；事件太少的组为 1。"""
    out = {}
    for g in range(6):
        at = (group == g) & np.isfinite(y) & np.isfinite(v)
        x = v[at] - v[at].mean() if at.sum() >= MIN_GROUP else np.zeros(1)
        out[g] = float(np.clip(x @ y[at] / (x @ x), *SCALE_CLIP)) if (x @ x) > 0 else 1.0
    return out


def apply_scales(folds: list[Fold], y: np.ndarray, group: np.ndarray) -> list[Fold]:
    """测试年 Y 的系数只用更早测试年的样本外分数。lead 用同一年的系数。逐列（含安慰剂）各自估计。"""
    done, out = [], []
    for f in sorted(folds, key=lambda f: f.year):
        v, lead, first = f.v.copy(), f.lead.copy(), None
        for k in range(f.v.shape[1]):
            sc = fit_scales(np.concatenate([d.v[:, k] for d in done]), y[np.concatenate([d.rows for d in done])], group[np.concatenate([d.rows for d in done])]) if done else dict.fromkeys(range(6), 1.0)
            by = np.array([sc[g] for g in range(6)] + [1.0])                       # 组号 −1 取最后一个：系数 1
            v[:, k] *= by[group[f.rows]]; lead[:, k] *= by[group[f.lead_rows]]
            first = sc if k == 0 else first
        out.append(Fold(f.year, f.rows, v, f.fixed, f.lead_rows, lead, f.lead_fixed, f.info | {"scales": {str(g): round(s, 4) for g, s in first.items()}, "scale_years": [d.year for d in done]}))
        done.append(f)
    return out


# ---------------------------------------------------------------- 数据
def load_events(datasets: tuple[str, ...]) -> pl.DataFrame:
    """各数据集的主样本事件，加 dataset 与 duplicate（季度中途进标普 500 的公司会在两个数据集里各有一行，合并训练时只用标普 500 那行）。不读任何公告后收益。"""
    parts = [load_labels(load_paths(d)).select(KEEP).with_columns(pl.lit(d).alias("dataset")) for d in datasets]
    ev = pl.concat(parts)
    return ev.with_columns((pl.col("doc_id").cum_count().over("doc_id") > 1).alias("duplicate"))


def load_vectors(ev: pl.DataFrame, encoder: str, text_type: str, roots: dict) -> np.ndarray:
    """与 ev 同序的向量矩阵（float32）。缺任何一个事件都报错。roots：数据集 → 嵌入根目录；(数据集, 编码器, 文本类型) 单独指定时优先。"""
    out = None
    for (d,), g in ev.with_row_index("_i").group_by("dataset", maintain_order=True):
        rows, emb = load_embeddings(roots.get((d, encoder, text_type)) or roots[d] / encoder / text_type, set(g["doc_id"]))
        j = g.select("_i", "doc_id").join(rows, on="doc_id", how="left", maintain_order="left")
        if j["row"].null_count():
            raise ValueError(f"{d} {encoder}/{text_type}: {j['row'].null_count()} events have no embedding, e.g. {j.filter(pl.col('row').is_null())['doc_id'].head(3).to_list()}")
        out = np.empty((len(ev), emb.shape[1]), dtype=np.float32) if out is None else out
        out[j["_i"].to_numpy()] = emb[j["row"].to_numpy()]
    return out


def features(X: np.ndarray, ev: pl.DataFrame, history: bool, peers: bool) -> tuple[np.ndarray, dict]:
    """同一份文档在两个数据集里各有一行时只算一次，免得它在公司历史和同业平均里占双份权重。"""
    info: dict = {}
    if peers and not history:
        raise ValueError("peer subtraction works on deviations from the firm's own history")
    if history:
        _, first, back = np.unique(ev["doc_id"].to_numpy().astype(str), return_index=True, return_inverse=True)
        d = ev[first]; X = X[first]
        firm, ts = d["cik"].to_numpy(), d["ts_et"].to_numpy()
        X = subtract_history(X, firm, ts, reference_mean(X, d["datetime"].dt.year().to_numpy()))
        if peers:
            X, used = subtract_peers(X, firm, d["industry"].fill_null("unknown").to_numpy().astype(str), ts)
            info["with_peers"] = round(float((used > 0).mean()), 4)
        X = X[back]
    return X, info


def run(ev: pl.DataFrame, config: dict, train: tuple[str, ...], score: str, years, roots: dict, target: str = "ret_d0", y: np.ndarray | None = None, n_shuffles: int = 0, seed: int = 0,
        refit: bool = True, blocks: list[tuple[str, tuple[int, ...]]] | None = None, control: bool = False, min_month: int = MIN_MONTH) -> tuple[pl.DataFrame, dict]:
    """返回 (分数表, 报告)。n_shuffles > 0 时只出打乱后的分数，不出真实的。y：另外给目标值（训练时不能用的行为 NaN）。
    分数表：event_id、datetime、instrument、test_year、lead，以及 v、v_fixed（安慰剂为 p00、p01、…）。
    blocks：测试年按编码器分段，默认由 config 决定；control=True 只给 R1 的对照，跳过语料截止检查。"""
    blocks = blocks or encoder_blocks(config, years)
    for key, ys in blocks:
        check_cutoff(key, ys, control)
    y = ev[target].cast(pl.Float64).fill_null(np.nan).to_numpy() if y is None else y
    date, ds = ev["datetime"].to_numpy(), ev["dataset"].to_numpy().astype(str)
    is_train = np.isin(ds, train) & ~(ev["duplicate"].to_numpy() & (ds != train[0]) if len(train) > 1 else np.zeros(len(ev), dtype=bool))
    is_score, perms = ds == score, None
    if n_shuffles:
        key = np.array([f"{d}|{q}|{t}|{ok}" for d, q, t, ok in zip(ds, ev["quarter"], is_train, np.isfinite(y))])
        perms = shuffles(np.unique(key, return_inverse=True)[1], n_shuffles, seed)
    folds, report = [], {"config": config, "train": list(train), "score": score, "target": target, "encoders": {k: list(ys) for k, ys in blocks}, "events": len(ev), "shuffles": n_shuffles, "seed": seed}
    for key, ys in blocks:
        X, info = features(load_vectors(ev, key, config["text_type"], roots), ev, config["history"], config["peers"])
        report[f"features_{key}"] = info
        folds += rolling(X, date, y, is_train, is_score, ys, perms, refit, min_month)
        del X
    if config["scales"]:
        folds = apply_scales(folds, y, scale_groups(np.array(ev["size_tercile"].to_list(), dtype=object), ev["timing"].to_numpy()))
    report["windows"] = [f.info for f in folds]
    names = [f"p{k:02d}" for k in range(n_shuffles)] or ["v"]
    keys, frames = ev.select("event_id", "datetime", "instrument"), []
    for f in folds:
        for rows, v, fixed, lead in ((f.rows, f.v, f.fixed, False), (f.lead_rows, f.lead, f.lead_fixed, True)):
            d = keys[rows].with_columns(pl.lit(f.year).alias("test_year"), pl.lit(lead).alias("lead"), *(pl.Series(n, v[:, k]) for k, n in enumerate(names)))
            frames.append(d if n_shuffles else d.with_columns(pl.Series("v_fixed", fixed[:, 0])))
    return pl.concat(frames), report


def embedding_roots(datasets: tuple[str, ...]) -> dict:
    """第二轮的嵌入目录；LLaMA3 的 512 token 向量用第一轮的，不重复嵌入。"""
    return {d: Path(load_paths(d)["round2"]["emb_dir"]) for d in datasets} | {(r2c.SP500, "llama3_base", "head"): Path(load_paths(r2c.SP500)["emb_dir"]) / "llama3_base" / "head"}


def in_years(ev: pl.DataFrame, last: int) -> pl.DataFrame:
    """确认期之前的步骤只读 last 年及以前的事件。"""
    return ev.filter(pl.col("datetime").dt.year() <= last)


LAST_OPEN_YEAR = max(r2c.EVAL_YEARS)
