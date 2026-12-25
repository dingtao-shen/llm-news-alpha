"""事件窗口标签（docs/plan.md 5.3 节）：用 Qlib 对所有股票-日一次算好，写 paths.labels。

每个标签是一段收盘到收盘的持有收益，端点相对事件日 d0，用含分红的 $adj_close；减 SPY 同期收益后以标签名存，原始值以 raw_<标签名> 存。
另存每日收益 ret 与 SPY 的每日收益 mkt，供累计收益路径和组合回测用。
行覆盖每只股票有价格的全部交易日，不只是成分股区间：事件之后离开指数的股票，后面的每日收益仍要用到。
窗口里缺任何一端的价格（停牌、退市、样本末端）标签就为空，不填补。
运行：make labels（先跑 make qlib-dump）。输出已存在时退出。
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from common import load_paths, ncpu

BENCHMARK = "SPY"
WINDOWS = {                    # 标签 → (买入收盘, 卖出收盘)，单位是相对 d0 的交易日
    "car01": (-1, 1),          # 公告窗口；文本意外的训练目标
    "drift_2_5": (1, 5), "drift_2_20": (1, 20), "drift_2_60": (1, 60),     # 公告后漂移；检验目标
    "car_m1_p1": (-2, 1),      # 稳健性：8-K 晚于新闻稿提交
    "pre_20_2": (-21, -2),     # 安慰剂：公告前收益
}
MAIN_LABEL = "car01"
TARGETS = ("car01", "car_m1_p1")                  # Ridge 的训练目标：主目标与稳健性
DRIFTS = ("drift_2_5", "drift_2_20", "drift_2_60")


def close_at(k: int) -> str:
    """d0+k 的收盘价。Qlib 的 Ref(x, N)：N 为正取过去，为负取未来。"""
    return f"Ref($adj_close,{-k})"


LABELS = {name: f"{close_at(b)}/{close_at(a)}-1" for name, (a, b) in WINDOWS.items()}
DAILY = "$adj_close/Ref($adj_close,1)-1"
COLUMNS = ["datetime", "instrument", *LABELS, *(f"raw_{k}" for k in LABELS), "ret", "mkt"]


def excess(raw: pl.DataFrame, benchmark: str = BENCHMARK) -> pl.DataFrame:
    """raw：datetime、instrument、各标签的原始值与 ret。减去基准同一天的同一标签；基准缺值时结果为空。"""
    m = raw.filter(pl.col("instrument") == benchmark).select("datetime", *(pl.col(k).alias(f"_{k}") for k in LABELS), pl.col("ret").alias("mkt"))
    if m.is_empty():
        raise ValueError(f"{benchmark} has no rows")
    return (raw.filter(pl.col("instrument") != benchmark).join(m, on="datetime", how="left").rename({k: f"raw_{k}" for k in LABELS})
               .with_columns((pl.col(f"raw_{k}") - pl.col(f"_{k}")).alias(k) for k in LABELS).select(COLUMNS).sort("datetime", "instrument"))


def build_labels(qlib_dir: str, start: str) -> pl.DataFrame:
    import qlib
    from qlib.constant import REG_US
    from qlib.data import D
    qlib.init(provider_uri=qlib_dir, region=REG_US, kernels=ncpu())
    df = D.features(D.instruments("all"), [*LABELS.values(), DAILY], start_time=start, freq="day")
    df.columns = [*LABELS, "ret"]
    raw = pl.from_pandas(df.reset_index()).with_columns(pl.col("datetime").cast(pl.Date), pl.col([*LABELS, "ret"]).cast(pl.Float64))
    return excess(raw)


def main() -> None:
    paths = load_paths()
    out = Path(paths["labels"])
    if out.exists():
        raise SystemExit(f"{out} already exists; delete it first (ask the user before deleting anything under /workspace/data)")
    df = build_labels(paths["qlib_dir"], paths["sample"]["universe_start"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); df.write_parquet(tmp, compression="zstd"); tmp.replace(out)
    print(f"{out}: {len(df):,} stock-days, {df['instrument'].n_unique()} stocks, {df['datetime'].min()} to {df['datetime'].max()}")
    print("missing: " + ", ".join(f"{k} {df[k].null_count() / len(df):.2%}" for k in LABELS))


if __name__ == "__main__":
    main()
