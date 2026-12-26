"""第二轮的小样本端到端（docs/plan.md R0）：合成的公司、价格和新闻稿，用真实命令从标签走到选择期评估。它验证链路，不是结果。

- 两个数据集：66 只“标普 500”、90 只“中小盘”，2015–2024 年每只每季一份新闻稿。文本里埋了已知的公告日反应；只有中小盘有后续漂移。
  所以除了跑得通，还核对几件事：标签与独立重算一致、判定门认得出埋进去的效应、标普 500 对照组没有漂移、确认期入口拒绝。
- 全部是合成数据：不下载，不读真实收益，也不动用确认期。接入（EDGAR 下载、解析）由第一轮的 make e2e-small 覆盖，第二轮没有改那部分代码。
- 要 GPU 的只有一步：三个编码器各嵌入 64 份合成新闻稿，核对能加载、能写出、能读回。后面的步骤用 12 维的合成向量，几分钟内跑完。
- 产出写到一个新目录 e2e_r2/run_<时间>，paths.yaml 里的路径全部改到那下面；configs/text_r2.yaml 和 docs/prereg_round2.md 也写在那里，不碰仓库。
运行：make e2e-small-r2；没有 GPU 时：python infra/e2e_small_r2.py --no-gpu --runs <目录>
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

FIRMS = {"edgar8k": ("A", 66), "edgar8k_smid_full": ("B", 90)}
START, END, FIRST, LAST = "2014-01-02", "2025-03-28", 2015, 2024        # 2024 年的合成事件只用来核对选择期不读它
REACT, NOISE, SPEED = 0.03, 0.02, 0.35                # 一个标准差的新内容对应的公告日收益；公告日噪声；中小盘 5 天内继续走的比例
DIM, GPU_DOCS = 12, 64


# ---------------------------------------------------------------- 路径与每一步的进程
def make_config(run: Path) -> Path:
    """paths.yaml 的副本：/workspace/ 下的路径和 results 都改到 run 下。"""
    import yaml

    def move(x):
        if isinstance(x, dict):
            return {k: move(v) for k, v in x.items()}
        if isinstance(x, str) and x.startswith("/workspace/"):
            return f"{run}/ws/{x.removeprefix('/workspace/')}"
        return f"{run}/{x}" if isinstance(x, str) and x.split("/")[0] == "results" else x
    f = run / "paths.yaml"
    f.write_text(yaml.safe_dump(move(yaml.safe_load((ROOT / "paths.yaml").read_text(encoding="utf-8"))), allow_unicode=True), encoding="utf-8")
    return f


def patches(run: Path) -> list[tuple[str, str, object]]:
    """只在步骤自己的进程里改：文本配置和预注册写到 run 下；选择期不过锁（锁本身在 tests/test_prereg.py 和最后一步里检查）。"""
    from analysis import prereg
    reg = prereg.Registry(str(run / "prereg_round2.md"), prereg.ROUND2.spec_keys, None)
    spec = lambda dataset: prereg.Access(prereg.split((run / "prereg_round2.md").read_text(encoding="utf-8"))[0]["primary"], "e2e", "e2e")
    return [("models.text_config", "FILE", run / "text_r2.yaml"), ("analysis.prereg", "ROUND2", reg), ("analysis.prereg", "clean_code_commit", prereg.code_state), ("analysis.drift_r2", "frozen_spec", spec), ("text.embed_r2", "PILOT_DOCS", GPU_DOCS)]


def run_step(run: Path, module: str, argv: list[str], patch=setattr) -> None:
    for name, attr, value in patches(run):
        m = importlib.import_module(name); getattr(m, attr); patch(m, attr, value)
    patch(sys, "argv", [module, *argv])
    importlib.import_module(module).main()


# ---------------------------------------------------------------- 合成的世界
WORDS = {1: ("record revenue growth", "strong demand", "raised its outlook"), 0: ("results in line with plans", "stable margins", "reaffirmed its outlook"), -1: ("a wider net loss", "weak demand", "lowered its outlook")}


def body(x: float, firm: str) -> str:
    a = WORDS[int(np.sign(x)) if abs(x) > 0.5 else 0]
    return " ".join(f"{firm} reported {a[k % 3]} in segment {k}, with revenue of ${100 + 7 * k} million." for k in range(12))


def build_world(cfg_for, seed: int = 0) -> None:
    """cfg_for(dataset) → 该数据集的路径表。写出真实流水线在 R4 结束时会有的全部文件，嵌入除外。"""
    from data.quarters import QUARTERS
    from filings.schema import DOCS, EVENTS
    rng = np.random.default_rng(seed)
    days = np.array([d.date() for d in pd.bdate_range(START, END)]); market = rng.normal(0.0003, 0.008, len(days))
    w = np.array([0.6, -0.64, 0.48])                                                    # 新内容的哪个方向值钱，单位长度
    for ds, (letter, n) in FIRMS.items():
        cfg = cfg_for(ds); names = [f"{letter}{k:03d}" for k in range(n)]
        cik = {t: 1000 * (letter == "B") + k + 1 for k, t in enumerate(names)}
        size, industry = {t: k % 3 for k, t in enumerate(names)}, {t: ("banks", "software_services", "retail")[k // 3 % 3] for k, t in enumerate(names)}
        ret = market[:, None] + rng.normal(0, 0.011, (len(days), n)); events, docs, sue, latent = [], [], [], {}
        for y in range(FIRST, LAST + 1):
            for q in range(4):
                for k, t in enumerate(names):
                    month = 3 * q + 1 + k % 3; inside = np.flatnonzero([d.year == y and d.month == month and 3 <= d.day <= 24 for d in days]) if (y, month) not in latent else latent[y, month]
                    latent[y, month] = inside; i = int(rng.choice(inside)); d = days[i]
                    late, after = rng.random() < 0.04, rng.random() < 0.5
                    ts = dt.datetime.combine(days[i - 1], dt.time(16, 30)) if after else dt.datetime.combine(d, dt.time(15, 45) if late else dt.time(7, 30))
                    new = rng.normal(size=3); x = float(new @ w); doc = f"{cik[t]:010d}-{y % 100:02d}-{q:06d}:EX-99.1"
                    ret[i, k] += REACT * x + rng.normal(0, NOISE)
                    if letter == "B":
                        ret[i + 1:i + 6, k] += SPEED * (1.3 if after else 0.7) * REACT * x / 5
                    latent[doc] = new
                    end = dt.date(y, 3 * q + 1, 1) - dt.timedelta(days=1)
                    events.append({"event_id": f"{t}:{d}", "doc_id": doc, "ticker": t, "ts_et": ts, "day0": d, "timing": "after_hours" if after else "intraday" if late else "pre_market", "fiscal_period_end": end,
                                   "is_amendment": False, "is_prelim": False, "late_filing": False, "in_sp500": True, "cik": cik[t]})
                    docs.append({"doc_id": doc, "ticker": t, "cik": cik[t], "accession": doc.split(":")[0], "form": "8-K", "items": "2.02,9.01", "exhibit_type": "EX-99.1", "ts_utc": ts + dt.timedelta(hours=5), "title": f"{t} reports results", "body": body(x, t),
                                 "body_chars": 900, "table_chars": 0, "url": "https://example.com", "is_main": True})
                    sue.append({"cik": cik[t], "period_end": end, "sue": 0.3 * x + rng.normal()})
        out = lambda key, sub=None: (lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p)[1])(Path(cfg[sub][key] if sub else cfg[key]))
        pl.DataFrame(events).cast({k: v for k, v in EVENTS.items()} | {"cik": pl.Int64}).sort("day0", "ticker").write_parquet(out("events", "filings"))
        pl.DataFrame(docs).cast(DOCS).sort("doc_id").write_parquet(out("docs", "filings"), row_group_size=1000)
        pl.DataFrame(sue).write_parquet(out("sue"))
        price, folder = 40 * np.cumprod(1 + ret, axis=0), Path(cfg["raw"]["prices_csv"]); folder.mkdir(parents=True, exist_ok=True)
        gap = rng.normal(0, 0.003, price.shape); opening = np.vstack([price[:1], price[:-1]]) * (1 + gap)
        for t, p, o in [(names[k], price[:, k], opening[:, k]) for k in range(n)] + [("SPY", 200 * np.cumprod(1 + market), 200 * np.cumprod(1 + market))]:
            pd.DataFrame({"date": days.astype(str), "symbol": t, "open": o, "high": np.maximum(o, p) * 1.004, "low": np.minimum(o, p) * 0.996, "close": p, "volume": 1e6, "adj_close": p, "factor": 1.0}).to_csv(folder / f"{t}.csv", index=False)
        cap = {t: (1 + size[t]) * 1e9 * (1 + 0.01 * k) for k, t in enumerate(names)}
        pl.DataFrame({"datetime": list(np.tile(days, n)), "instrument": np.repeat(names, len(days)), "mcap": np.repeat([cap[t] for t in names], len(days)), "adv20": np.repeat([cap[t] * (0.004 + 0.0001 * k) for k, t in enumerate(names)], len(days))}).write_parquet(out("market_cap"))
        rows = [{"quarter": dt.date(y, 3 * q + 1, 1), "end": dt.date(y + (q == 3), (3 * q + 3) % 12 + 1, 1) - dt.timedelta(days=1), "ticker": t, "cik": cik[t], "as_of": dt.date(y, 3 * q + 1, 1), "at_start": True, "price": 40.0, "mcap": cap[t], "adv20": 5e6, "turnover": 0.004 + 0.0001 * k,
                 "vol63": 0.01 + 0.0001 * k, "size_tercile": size[t], "larger_half": k % 2 == 0, "industry": industry[t], "sic": 6020} for y in range(FIRST, LAST + 1) for q in range(4) for k, t in enumerate(names)]
        pl.DataFrame(rows).select([pl.col(c).cast(v) for c, v in QUARTERS.items()]).write_parquet(out("quarters", "round2"))
        fake_vectors(cfg, sorted(d["doc_id"] for d in docs), {d["doc_id"]: (latent[d["doc_id"]], d["cik"]) for d in docs}, ds)
        if ds == "edgar8k":                                                              # 第一轮的标签与 Ridge 记录：T0 核对那一步要读；没有可比的年份，所以记录为空
            pl.DataFrame({"datetime": list(np.repeat(days, n)), "instrument": np.tile(names, len(days)), "car01": ret.ravel()}).write_parquet(out("labels"))
            f = Path(cfg["results"]) / "edgar" / "ridge" / "llama3_base__head.json"; f.parent.mkdir(parents=True); f.write_text('{"windows": []}')


def fake_vectors(cfg: dict, ids: list[str], latent: dict, dataset: str) -> None:
    """公司固有的部分 + 新内容 + 噪声，换到 DIM 维。512 token 的版本噪声更大；LLaMA3 不比 PIT-4B 好。"""
    from text.embed import write_shard
    from text.embed_r2 import JOBS_SP500
    new, firm = np.array([latent[i][0] for i in ids]), np.array([latent[i][1] for i in ids])
    base = np.stack([np.random.default_rng(int(c)).normal(0, 0.7, 3) for c in firm])
    jobs = [(m, t, Path(cfg["round2"]["emb_dir"]) / m / t) for m, t in JOBS_SP500] + ([("llama3_base", "head", Path(cfg["emb_dir"]) / "llama3_base" / "head")] if dataset == "edgar8k" else [])
    for k, (m, t, folder) in enumerate(jobs):
        turn = np.random.default_rng(100 + sum(map(ord, m))).normal(size=(3, DIM))
        x = (new + base) @ turn + np.random.default_rng(k).normal(0, {"head": 2.0, "head2048": 0.8}[t], (len(ids), DIM))
        folder.mkdir(parents=True, exist_ok=True); write_shard(folder / "part-00000.parquet", ids, x.astype(np.float16))


# ---------------------------------------------------------------- 步骤与核对
def steps(run: Path, gpu: bool) -> list[tuple[str, str, list[str], str | None]]:
    """(名字, 模块, 参数, DATASET)。"""
    small = "edgar8k_smid_full"
    return ([("embed-pilot", "text.embed_r2", ["--pilot", str(run / "pilot")], None)] if gpu else []) + [
        ("labels", "models.labels_r2", [], None), ("labels-smid", "models.labels_r2", [], small), ("labels-check", "models.labels_r2", ["--verify"], None), ("labels-check-smid", "models.labels_r2", ["--verify"], small),
        ("cost", "data.spread_cost", [], None), ("cost-smid", "data.spread_cost", [], small),
        ("reaction-ablation", "analysis.reaction", [], None), ("reaction-smid", "analysis.reaction", ["--smid"], small),
        ("speed-design", "analysis.drift_r2", ["design"], None), ("prereg-draft", "analysis.drift_r2", ["draft"], None), ("drift-selection", "analysis.drift_r2", ["selection"], None)]


def problems(run: Path) -> list[str]:
    """埋进去的效应应当被认出来，没有埋的应当看不到。"""
    small = run / "results/round2/edgar8k_smid_full"; read = lambda f: json.loads(f.read_text(encoding="utf-8"))
    a, b, s = read(run / "results/round2/reaction_sp500.json"), read(small / "reaction.json"), read(small / "selection.json")
    checks = {"history subtraction was not kept": a["config"]["history"], "the longer text was not kept": a["config"]["text_type"] == "head2048", "gate 2A did not find the planted reaction": a["gate_2a"]["ic_ok"] and a["gate_2a"]["placebo_ok"],
              "gate 2C did not find the planted reaction": b["gate_2c"]["ic_ok"] and b["gate_2c"]["years_ok"], "gate 2D did not find the planted drift": s["gate_2d"]["passed"], "the S&P 500 control shows a drift that was not planted": abs(s["sp500"]["t"]) < 3,
              "LLaMA3 was registered although it is not better": not a["config"]["llama3_secondary"]}
    return [k for k, ok in checks.items() if not ok]


def main() -> None:
    if sys.argv[1:2] == ["--step"]:
        return run_step(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-gpu", action="store_true"); ap.add_argument("--runs", default="/workspace/data/round2/e2e_r2")
    args = ap.parse_args()
    run = Path(args.runs).resolve() / f"run_{dt.datetime.now(dt.timezone.utc):%Y%m%d_%H%M%S}"; run.mkdir(parents=True); (run / "logs").mkdir()
    env = {k: v for k, v in os.environ.items() if k != "DATASET"} | {"PATHS_FILE": str(make_config(run))}
    os.environ["PATHS_FILE"] = env["PATHS_FILE"]; os.environ.pop("DATASET", None)
    from common import load_paths
    t0, secs = time.time(), {}
    build_world(load_paths); print(f"{'world':<18} {time.time() - t0:6.1f}s", flush=True)

    def call(name: str, module: str, argv: list[str], dataset: str | None) -> tuple[int, str]:
        t1, log = time.time(), run / "logs" / f"{len(secs):02d}_{name}.log"
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--step", str(run), module, *argv], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env | ({"DATASET": dataset} if dataset else {}))
        secs[name] = round(time.time() - t1, 1)
        return r.returncode, log.read_text()
    for name, *what in steps(run, not args.no_gpu):
        code, log = call(name, *what)
        print(f"{name:<18} {secs[name]:6.1f}s  {'ok' if code == 0 else 'FAILED'}", flush=True)
        if code:
            raise SystemExit("\n".join(log.splitlines()[-25:]) + f"\n{name} failed")
    code, log = call("confirm-refused", "analysis.drift_r2", ["confirm"], None)
    bad = problems(run) + ([] if code and "locked" in log else ["the confirmation period was not refused"])
    (run / "e2e.json").write_text(json.dumps({"minutes": round((time.time() - t0) / 60, 1), "seconds": secs, "problems": bad}, indent=1) + "\n")
    if bad:
        raise SystemExit("; ".join(bad))
    print(f"round-2 end-to-end run passed in {(time.time() - t0) / 60:.1f} min -> {run}")


if __name__ == "__main__":
    main()
