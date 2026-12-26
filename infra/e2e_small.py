"""小样本端到端（docs/plan.md C7 第 2、3 步）：20 只股票、2 年，用真实命令从成分股走到组合回测。它验证链路，不是结果。

- 样本：2019-10-01 至 2021-09-30。Ridge 用 2019 年第四季度训练、2020 年验证、2021 年测试，全部在确认期之前。
- **价格错位**：每只股票用的是名单里另一家公司的价格（SPY 不变）。事件规则在 E2 定稿之前不能看真实收益（docs/plan.md E2），
  错位之后格式和流程都是真的，数字里没有真实效应，报告里的判定门 A 事件日指标因此应当接近随机的 1/3。
- 样本量下限（common/limits.py）和滚动窗口的年份只在各步骤自己的进程里调低，仓库里的常数不变。
- 产出不进 results/：缓存（EDGAR、SEC、yfinance 的下载）在 /workspace/data/edgar8k_e2e/cache，每次运行写一个新目录 run_<时间>，不删也不覆盖旧的。
- 最后重做一遍解析和事件表，核对 docs.parquet、events.parquet 逐字节相同，再跑一遍泄漏检查。
- 没有覆盖的：历史价格包补价、批量包 submissions.zip、LM 主词典（用一个小词表代替）、其他嵌入模型与 PCA、选择期选规格与确认期锁。
运行：make e2e-small（要 GPU 和 SEC_USER_AGENT）
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASET = "edgar8k_e2e"
TICKERS = ("AAPL", "CAT", "COST", "F", "GOOG", "GOOGL", "HD", "HRB", "INTC", "JNJ", "JPM", "KO", "KSS", "MSFT", "NFLX", "PG", "PLD", "TSLA", "UAL", "UNH")
WINDOW = (dt.date(2019, 10, 1), dt.date(2021, 9, 30))
PRICES = ("2019-06-03", "2022-01-01")
SHIFT = 7                                   # 价格错位多少个名次；GOOG 与 GOOGL 相邻，不会互换
LIMITS = {"MIN_MONTH": 5, "MIN_QUARTER": 10, "MIN_CLUSTERS": 5, "MIN_SIDE": 2, "MIN_DF": 2}
PERIODS = {"FIRST_YEAR": 2019, "TEST_YEARS": (2021,), "FIT_YEARS": (2019, 2019)}
PATCH = {"analysis.robustness": {"COMPARE": ("tfidf",)}}
MODELS, SIGNAL = ("minilm", "tfidf"), "minilm__head"
LEXICON = {"GAIN": 1, "GAINS": 1, "GROWTH": 0, "IMPROVED": 1, "STRONG": 1, "RECORD": 0, "SUCCESS": 1, "LOSS": -1, "LOSSES": -1, "DECLINE": -1, "DECLINED": -1, "WEAK": -1, "ADVERSE": -1, "IMPAIRMENT": -1}
BUDGET_MIN = 10


# ---------------------------------------------------------------- 一个步骤的进程：调低下限，再跑模块的 main()
def run_module(module: str, argv: list[str]) -> None:
    import common.limits
    import common.periods
    for target, values in ((common.limits, LIMITS), (common.periods, PERIODS)):         # 必须早于其他模块的导入：它们在导入时读这些常数
        for k, v in values.items():
            getattr(target, k); setattr(target, k, v)
    mod = importlib.import_module(module)
    for k, v in PATCH.get(module, {}).items():
        getattr(mod, k); setattr(mod, k, v)
    sys.argv = [module, *argv]
    mod.main()


# ---------------------------------------------------------------- 路径
def make_paths(base: dict, root: Path, run: Path) -> dict:
    """把 paths.yaml 里的全部产物改到 run 下，下载缓存改到 root/cache 下。"""
    def move(x):
        if isinstance(x, dict):
            return {k: move(v) for k, v in x.items()}
        return str(run / Path(x).relative_to("/workspace")) if isinstance(x, str) and x.startswith("/workspace/") else x
    p = move({k: v for k, v in base.items() if k not in ("workspace", "logs", "mlruns", "models", "sample", "survivor_only")})
    cache = root / "cache"
    p["raw"] |= {"edgar": str(cache / "edgar"), "lm_dictionary": str(run / "lexicon.csv")}
    p["round2"]["results"] = str(run / "results" / "round2")
    return p | {"dataset": DATASET, "sec_dir": str(cache / "sec"), "results": str(run / "results"), "sample": base["sample"] | {"prices_start": PRICES[0], "prices_end": PRICES[1]},
                **{k: base[k] for k in ("workspace", "logs", "mlruns", "models", "survivor_only")}}


def write_yaml(path: Path, cfg: dict) -> Path:
    import yaml
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 驱动自己做的两步
def pick(membership: Path, instruments: Path, tickers=TICKERS, window=WINDOW) -> int:
    """成分股表只留名单里的股票，区间截到窗口内；Qlib 的 instruments 同步改。"""
    import polars as pl
    from data.build_universe import Interval, write_instruments
    a, b = window
    m = (pl.read_parquet(membership).filter(pl.col("ticker").is_in(tickers) & (pl.col("start") <= b) & (pl.col("end") >= a))
           .with_columns(pl.max_horizontal("start", pl.lit(a)).alias("start"), pl.min_horizontal("end", pl.lit(b)).alias("end")))
    missing = set(tickers) - set(m["ticker"])
    if missing:
        raise SystemExit(f"not in the index during the window: {sorted(missing)}")
    m.write_parquet(membership)
    write_instruments([Interval(r["ticker"], r["start"], r["end"]) for r in m.iter_rows(named=True)], instruments)
    return len(m)


def rotate(tickers: list[str], shift: int = SHIFT) -> dict[str, str]:
    t = sorted(tickers)
    return {x: t[(i + shift) % len(t)] for i, x in enumerate(t)}


def mismatch_prices(src: Path, dst: Path, tickers=TICKERS) -> dict[str, str]:
    """dst/<A>.csv 的内容是 src 里另一家公司的价格，代码列改成 A；SPY 原样复制。"""
    import polars as pl
    dst.mkdir(parents=True)
    absent = [t for t in (*tickers, "SPY") if not (src / f"{t}.csv").exists()]
    if absent:
        raise SystemExit(f"no prices for {absent}; run again to retry the download")
    plan = rotate(list(tickers))
    for t, other in (plan | {"SPY": "SPY"}).items():
        pl.read_csv(src / f"{other}.csv", infer_schema_length=0).with_columns(pl.lit(t).alias("symbol")).write_csv(dst / f"{t}.csv")
    return plan


def sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 主流程
def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--step":
        return run_module(sys.argv[2], sys.argv[3:])
    for v in ("PATHS_FILE", "DATASET"):
        os.environ.pop(v, None)
    from common import load_paths
    os.environ["DATASET"] = DATASET
    base = load_paths()
    root = Path(base["filings"]["docs"]).parent
    runs = Path(sys.argv[2]) if sys.argv[1:2] == ["--runs"] else root                      # 调试时把产出写到别处，缓存不变
    run = runs / f"run_{dt.datetime.now(dt.timezone.utc):%Y%m%d_%H%M%S}"
    run.mkdir(parents=True); (root / "cache").mkdir(exist_ok=True)
    cfg = make_paths(base, root, run)
    again = cfg | {"filings": cfg["filings"] | {k: str(run / "again" / Path(cfg["filings"][k]).name) for k in ("docs", "events", "headers", "parse_quality")}}
    files = {"main": write_yaml(run / "paths.yaml", cfg), "again": write_yaml(run / "paths_again.yaml", again)}
    (run / "lexicon.csv").write_text("Word,Negative,Positive\n" + "".join(f"{w},{2009 if s < 0 else 0},{2009 if s > 0 else 0}\n" for w, s in LEXICON.items()))
    secs, t00 = {}, time.time()

    def step(name: str, module: str, *argv: str, paths: str = "main") -> None:
        t0 = time.time(); log = run / "logs" / f"{len(secs):02d}_{name}.log"; log.parent.mkdir(exist_ok=True)
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", module, *argv], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=os.environ | {"PATHS_FILE": str(files[paths])})
        secs[name] = round(time.time() - t0, 1)
        print(f"{name:<14} {secs[name]:6.1f}s  {'ok' if r.returncode == 0 else 'FAILED'}", flush=True)
        if r.returncode:
            raise SystemExit("\n".join(log.read_text().splitlines()[-25:]) + f"\n{name} failed; full log: {log}")

    raw_prices, prices = root / "cache" / "prices", Path(cfg["raw"]["prices_csv"])
    step("universe", "data.build_universe")
    print(f"               {pick(Path(cfg['raw']['membership']), Path(cfg['qlib_dir']) / 'instruments' / 'sp500.txt')} membership intervals for {len(TICKERS)} tickers", flush=True)
    step("prices", "data.download_prices", "--out", str(raw_prices))
    mismatch_prices(raw_prices, prices)
    step("qlib-dump", "data.qlib_dump")
    step("cik-map", "data.cik_map", "--api")
    step("market-cap", "data.market_cap")
    step("edgar-index", "filings.sources.edgar8k", "index", "--api")
    step("edgar-download", "filings.sources.edgar8k", "download")
    step("edgar-parse", "filings.sources.edgar8k", "parse")
    step("events", "filings.events")
    step("ts-check", "filings.validate_timestamps")
    step("events-again", "filings.events", "--overwrite")                    # 与 E2 一样：晚交名单出来之后重做一次
    step("ingest-report", "filings.ingest_report")
    step("labels", "models.labels")
    step("sue", "data.sue")
    step("baselines", "analysis.event_study", "--signal", "car01", "sue", "pre_20_2", "--period", "selection")
    step("embed", "text.embed", "--model", "minilm", "--text-type", "head")
    step("bow", "text.bow_baseline")
    step("aggregate", "models.aggregate", "--model", "minilm")
    step("ridge", "models.ridge_suffstats", "--model", *MODELS)
    step("leak-check", "models.leak_check")
    step("event-study", "analysis.event_study", "--signal", SIGNAL, "--period", "selection")
    step("backtest", "analysis.backtest", "--period", "selection", "--signal", SIGNAL)
    step("robustness", "analysis.robustness", "--period", "selection", "--signal", SIGNAL)
    step("parse-repeat", "filings.sources.edgar8k", "parse", paths="again")
    step("events-repeat", "filings.events", paths="again")

    import polars as pl
    from text.embed import existing_ids
    same = {k: sha(cfg["filings"][k]) == sha(again["filings"][k]) for k in ("docs", "events")}
    docs, events = pl.read_parquet(cfg["filings"]["docs"]), pl.read_parquet(cfg["filings"]["events"])
    embedded = existing_ids(Path(cfg["emb_dir"]) / "minilm" / "head")
    minutes = round((time.time() - t00) / 60, 1)
    out = {"minutes": minutes, "seconds": secs, "filings": docs["accession"].n_unique(), "docs": len(docs), "embedded": len(embedded), "events": len(events), "identical_on_rerun": same,
           "sha256": {k: sha(cfg["filings"][k]) for k in same}, "leak_check": json.loads((run / "results" / "edgar" / "leak_check.json").read_text())}
    (run / "e2e.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "seconds"}, indent=1))
    problems = [f"{k}.parquet differs on the second run" for k, ok in same.items() if not ok] + (["embeddings do not match the documents"] if embedded != set(docs["doc_id"]) else [])
    if problems:
        raise SystemExit("; ".join(problems))
    print(f"end-to-end run passed in {minutes} min" + (f", over the {BUDGET_MIN}-minute budget" if minutes > BUDGET_MIN else "") + f" -> {run}")


if __name__ == "__main__":
    main()
