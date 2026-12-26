"""文本意外：用新闻稿嵌入预测公告窗口收益的滚动 Ridge，样本外预测值就是文本意外（docs/plan.md C5）。

- 目标：主目标 car01；另出 car_m1_p1 作稳健性。各目标缺标签的事件各自剔除，不填 0。
- 扩展窗口：测试年 Y 用 2015 至 Y−2 年训练、Y−1 年选 λ，测试年 2020–2026，每年只预测一次。
- 训练和验证事件里，标签窗口的收益日跨过年份边界的剔除；测试年的事件全部给出预测，不要求有标签。
- 充分统计量按年累加，每个窗口一次特征分解得到整条 λ 路径；λ 网格是 trace(S)/P 的倍数。
- 选 λ：验证年里按日历月分组算 Rank IC，取各月平均最高的；事件少于 MIN_MONTH 的月份跳过。固定相对 λ = 10 的结果总是一起产出。
- 确认期保护：2024 年起的事件只产出预测，不计算也不打印任何评价；用 2024、2025 年选 λ 时只记下选中的 λ，不记 IC。
- 每年换一次模型和 λ，分数的量级会跳。五分位断点取自上一季度，所以每年第一季度的断点不能用旧模型的分数：另外用测试年 Y 的模型给 Y−1 年
  第四季度的事件打分，存成 <key>__prev_q4.parquet（同样的列），只用来算断点。这个模型在 Y 年开始前就已确定，没有前视。
- 输出：pred_dir/<model>__<text_type>.parquet（接口文件 3：score = 主目标、验证年选 λ；另有 score_fixed、score_car_m1_p1、score_car_m1_p1_fixed），
  results/edgar/ridge/<key>.json。
运行：make ridge-all；单个模型：python -m models.ridge_suffstats --model finbert
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from common import ROOT, guard, load_paths
from common.limits import MIN_MONTH
from common.periods import FIRST_YEAR, TEST_YEARS, agg_name, in_confirmation
from filings.schema import PRED, check_schema
from models.aggregate import read_year
from models.labels import MAIN_LABEL, TARGETS, WINDOWS

MODELS = ("minilm", "finbert", "chronobert", "llama3_base-pca256", "llama3_base", "tfidf")
LAMBDA_REL = np.logspace(-3, 4, 15)      # × trace(S)/P
FIXED_LAMBDA_REL = 10.0


# ------------------------------------------------------------------ 样本
def crosses_year(day0: np.ndarray, days: np.ndarray, target: str) -> np.ndarray:
    """标签窗口的收益日（买入收盘的次日到卖出收盘当日）是否落在 day0 以外的年份；超出日历的也算。days：升序的交易日历。"""
    a, b = WINDOWS[target]
    pos = np.searchsorted(days, day0)
    year = lambda d: d.astype("datetime64[Y]")
    at = lambda k: days[np.clip(pos + k, 0, len(days) - 1)]
    outside = (pos + a + 1 < 0) | (pos + b >= len(days))
    return outside | (year(at(a + 1)) != year(day0)) | (year(at(b)) != year(day0))


def load_year(path: Path, labels: pl.DataFrame, days: np.ndarray) -> dict:
    """X（全部事件）、keys，以及每个目标的 y 和可用于训练 / 验证的行 use（有标签且不跨年）。"""
    keys, emb = read_year(path)
    y = keys.join(labels.select("datetime", "instrument", *TARGETS), on=["datetime", "instrument"], how="left", maintain_order="left")
    d0 = keys["datetime"].to_numpy().astype("datetime64[D]")
    out = {"X": emb.astype(np.float64), "keys": keys.select("datetime", "instrument"), "y": {}, "use": {}, "stats": {}, "crossing": {}}
    for t in TARGETS:
        v, cross = y[t].cast(pl.Float64).fill_null(np.nan).to_numpy(), crosses_year(d0, days, t)
        out["y"][t], out["use"][t], out["crossing"][t] = v, np.isfinite(v) & ~cross, int((np.isfinite(v) & cross).sum())
        out["stats"][t] = suffstats(out["X"][out["use"][t]], v[out["use"][t]][:, None])
    return out


# ------------------------------------------------------------------ 统计量与求解
def suffstats(X: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    return {"n": np.array(len(X)), "Xsum": X.sum(0), "XtX": X.T @ X, "Xty": X.T @ Y, "ysum": Y.sum(0)}


def add_stats(stats: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: sum(s[k] for s in stats) for k in stats[0]}


def ridge_path(XtX, Xsum, Xty, ysum, n, lambdas):
    """由累加统计量求中心化 Ridge 的整条 λ 路径（plan.md 第 6 节）。Xty: P×L。返回 betas (K×P×L)、intercepts (K×L)、特征值 w。"""
    mu, ybar = Xsum / n, ysum / n
    S = XtX - n * np.outer(mu, mu)
    s = Xty - n * np.outer(mu, ybar)
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 0.0, None)
    z = V.T @ s                                     # P×L
    betas = np.stack([V @ (z / (w + lam)[:, None]) for lam in lambdas])     # K×P×L
    intercepts = ybar[None, :] - np.einsum("kpl,p->kl", betas, mu)
    return betas, intercepts, w


def centred_trace(st: dict[str, np.ndarray]) -> float:
    """trace(S)/P：λ 网格的单位。"""
    n, mu = int(st["n"]), st["Xsum"] / st["n"]
    return float((np.trace(st["XtX"]) - n * mu @ mu) / len(mu))


def solve(st: dict[str, np.ndarray], lambdas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个目标列各用一个 λ 的中心化 Ridge（第二轮选完 λ 之后的重新拟合）。lambdas：L。返回 beta（P×L）、截距（L）。"""
    from scipy.linalg import cho_factor, cho_solve
    n = int(st["n"]); mu, ybar = st["Xsum"] / n, st["ysum"] / n
    S, s = st["XtX"] - n * np.outer(mu, mu), st["Xty"] - n * np.outer(mu, ybar)
    beta, diag = np.empty_like(s), np.diag_indices_from(S)
    for lam in np.unique(lambdas):
        A = S.copy(); A[diag] += lam
        at = lambdas == lam
        beta[:, at] = cho_solve(cho_factor(A, lower=True, overwrite_a=True), s[:, at])
    return beta, ybar - mu @ beta


def predict(X: np.ndarray, beta: np.ndarray, intercept: float) -> np.ndarray:
    return X @ beta + intercept


# ------------------------------------------------------------------ 评价
def monthly_ic(keys: pl.DataFrame, score: np.ndarray, y: np.ndarray, method: str = "spearman", min_month: int = MIN_MONTH) -> pl.DataFrame:
    """按日历月分组的截面相关。财报季一天可能只有几家公司，按日分组太碎。"""
    df = keys.with_columns(pl.Series("s", score), pl.Series("y", y)).with_columns(pl.col("datetime").dt.truncate("1mo").alias("month"))
    corr = pl.corr(pl.col("s").rank(), pl.col("y").rank()) if method == "spearman" else pl.corr(pl.col("s"), pl.col("y"))
    return df.group_by("month").agg(corr.alias("ic"), pl.len().alias("n")).filter((pl.col("n") >= min_month) & pl.col("ic").is_finite()).sort("month")


def ic_summary(ic: pl.DataFrame) -> dict:
    v = ic["ic"]
    return {"mean": float(v.mean()) if len(v) else None, "icir": float(v.mean() / v.std()) if len(v) > 1 and v.std() else None, "months": len(v)}


def link_check(keys: pl.DataFrame, score: np.ndarray, y: np.ndarray, min_month: int = MIN_MONTH) -> dict:
    """预测值对已实现公告窗口收益的解释力。"""
    ok = np.isfinite(y)
    k = keys.filter(pl.Series(ok))
    return {"rank_ic": ic_summary(monthly_ic(k, score[ok], y[ok], min_month=min_month)), "ic": ic_summary(monthly_ic(k, score[ok], y[ok], "pearson", min_month))}


# ------------------------------------------------------------------ 主流程
def run(model: str, text_type: str, agg_root: Path, labels: pl.DataFrame, test_years=TEST_YEARS, min_month: int = MIN_MONTH) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """返回 (测试年的预测, 上一年第四季度事件由当年模型打的分, 报告)。"""
    days = labels["datetime"].unique().sort().to_numpy().astype("datetime64[D]")
    cache: dict[Path, dict] = {}

    def get(test_year: int, year: int) -> dict:
        p = agg_root / agg_name(model, test_year) / text_type / f"year={year}.parquet"
        if p not in cache:
            if not p.exists():
                raise FileNotFoundError(f"{p} is missing (run `make aggregate` / `make bow` first)")
            cache[p] = load_year(p, labels, days)
        return cache[p]

    fixed = int(np.argmin(np.abs(LAMBDA_REL - FIXED_LAMBDA_REL)))
    preds, leads, windows = [], [], []
    for ty in test_years:
        t0, train = time.time(), list(range(FIRST_YEAR, ty - 1))
        tr, va, te = [get(ty, y) for y in train], get(ty, ty - 1), get(ty, ty)
        win, scores = {"test_year": ty, "train_years": [train[0], train[-1]], "val_year": ty - 1, "embedding": agg_name(model, ty), "n_test": len(te["keys"]), "targets": {}}, {}
        q4 = (va["keys"]["datetime"].dt.quarter() == 4).to_numpy()
        for t in TARGETS:
            st = add_stats([x["stats"][t] for x in tr])
            n, P = int(st["n"]), len(st["Xsum"])
            mu = st["Xsum"] / n
            unit = (np.trace(st["XtX"]) - n * mu @ mu) / P
            betas, intercepts, _ = ridge_path(st["XtX"], st["Xsum"], st["Xty"], st["ysum"], n, LAMBDA_REL * unit)
            use = va["use"][t]
            Xv, yv, kv = va["X"][use], va["y"][t][use], va["keys"].filter(pl.Series(use))
            curve = [ic_summary(monthly_ic(kv, predict(Xv, betas[k, :, 0], intercepts[k, 0]), yv, min_month=min_month))["mean"] for k in range(len(LAMBDA_REL))]
            if all(c is None for c in curve):
                raise ValueError(f"{model}, validation year {ty - 1}: no month has {min_month} events")
            best = int(np.argmax([-np.inf if c is None else c for c in curve]))
            col = "score" if t == MAIN_LABEL else f"score_{t}"
            scores[col], scores[f"{col}_fixed"] = ([predict(x, betas[k, :, 0], intercepts[k, 0]) for x in (te["X"], va["X"][q4])] for k in (best, fixed))
            rec = {"lambda_rel": float(LAMBDA_REL[best]), "lambda": float(LAMBDA_REL[best] * unit), "n_train": n, "n_val": int(use.sum()),
                   "dropped_crossing_year": sum(x["crossing"][t] for x in tr) + va["crossing"][t]}
            if not in_confirmation(ty - 1):
                rec["val_rank_ic_curve"] = [None if c is None else round(c, 5) for c in curve]
            if not in_confirmation(ty):
                rec["test"], rec["test_fixed"] = (link_check(te["keys"], scores[c][0], te["y"][t], min_month) for c in (col, f"{col}_fixed"))
            win["targets"][t] = rec
        win["secs"] = round(time.time() - t0, 1); windows.append(win)
        preds.append(te["keys"].with_columns(pl.Series(c, s[0]) for c, s in scores.items()))
        leads.append(va["keys"].filter(pl.Series(q4)).with_columns(pl.Series(c, s[1]) for c, s in scores.items()))
        m = win["targets"][MAIN_LABEL]
        shown = f"Rank IC with {MAIN_LABEL}: chosen λ {m['test']['rank_ic']['mean']}, fixed λ {m['test_fixed']['rank_ic']['mean']}" if "test" in m else "confirmation period: predictions only"
        print(f"{model} {ty}: train {train[0]}–{train[-1]} n={m['n_train']:,}, val n={m['n_val']:,}, λ_rel {m['lambda_rel']:.3g}; {shown} ({win['secs']}s)", flush=True)
        last_use = {agg_root / agg_name(model, y2) / text_type for y2 in test_years if y2 > ty}
        cache = {p: v for p, v in cache.items() if p.parent in last_use}                      # ChronoBERT 换版后释放旧版
    pred, lead = (pl.concat(x).sort("datetime", "instrument") for x in (preds, leads))
    check_schema(pred, PRED, "pred"); check_schema(lead, PRED, "prev_q4")
    return pred, lead, {"model": model, "text_type": text_type, "lambda_rel_grid": LAMBDA_REL.tolist(), "fixed_lambda_rel": FIXED_LAMBDA_REL, "windows": windows}


def save(pred: pl.DataFrame, lead: pl.DataFrame, report: dict, key: str, pred_dir: Path, res: Path) -> None:
    for d in (pred_dir, res):
        d.mkdir(parents=True, exist_ok=True)
    for df, name in ((lead, f"{key}__prev_q4"), (pred, key)):
        out = pred_dir / f"{name}.parquet"
        tmp = out.with_suffix(".tmp"); df.write_parquet(tmp, compression="zstd"); tmp.replace(out)
    (res / f"{key}.json").write_text(json.dumps(report | {"n_pred": len(pred)}, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", nargs="+", default=list(MODELS)); ap.add_argument("--text-type", default="head")
    ap.add_argument("--overwrite", action="store_true", help="重算已有的预测（先问用户）")
    ap.add_argument("--resume", action="store_true", help="跳过已有预测的模型，用于中断后续跑；上游变了要重算时不能用")
    args = ap.parse_args()
    paths = load_paths()
    pred_dir, labels = Path(paths["pred_dir"]), pl.read_parquet(paths["labels"], columns=["datetime", "instrument", *TARGETS])
    done = [m for m in args.model if args.resume and (pred_dir / f"{m}__{args.text_type}.parquet").exists()]
    todo = [m for m in args.model if m not in done]
    for m in done:
        print(f"{m}: predictions already there, skipped", flush=True)
    for m in todo:
        guard(pred_dir / f"{m}__{args.text_type}.parquet", args.overwrite)
    for m in todo:
        pred, lead, report = run(m, args.text_type, Path(paths["agg_dir"]), labels)
        save(pred, lead, report, f"{m}__{args.text_type}", pred_dir, ROOT / paths["results"] / "edgar" / "ridge")


if __name__ == "__main__":
    main()
