#!/usr/bin/env bash
# 备份 v2 里删卷后无法重建、或重建代价高的产物：打包到 /workspace/backup/，给了 rclone remote 就再传一份到卷外。
#   <数据集>_small    申报索引、事件表、标签、SUE、市值、成分股与 CIK 映射、预测、PCA、各目录的元数据
#   <数据集>_docs     解析后的新闻稿 docs.parquet（重新下载约 2 小时）
#   <数据集>_prices   价格 CSV 与拆股表（yfinance 会随时间改历史复权价，重下的结果不会完全相同）
# 不备份：EDGAR 原始响应、嵌入、事件嵌入、Qlib 目录——都能由脚本重算。
# 缺任何一项都报错退出；同一天的包已存在时不覆盖。
# 用法：make backup，或 make backup BACKUP_REMOTE=r2:llm-news-alpha
set -euo pipefail
export COPYFILE_DISABLE=1          # macOS 的 tar 不要把扩展属性打成 ._ 文件（单元测试在 Mac 上跑）
cd "$(dirname "$0")/.."
REMOTE=${1:-}
PY=${PY:-/workspace/venv-main/bin/python}
OUT=${BACKUP_DIR:-/workspace/backup}
STAMP=$(date -u +%Y%m%d)

LIST=$(mktemp); trap 'rm -f "$LIST"' EXIT
"$PY" - > "$LIST" <<'P'
"""每行：包名<TAB>绝对路径。"""
from pathlib import Path
from common import load_paths
p, f = load_paths(), load_paths()["filings"]
beside = lambda key, name: str(Path(f[key]).with_name(name))
small = [f[k] for k in ("index", "periods", "headers", "parse_quality", "events")] + [beside("index", "filings_index_stats.json"), beside("events", "events_stats.json")]
small += [p["labels"], p["sue"], p["market_cap"], p["cik_map"], p["raw"]["membership"], p["pred_dir"], p["pca_dir"]]
small += sorted(str(x) for k in ("emb_dir", "agg_dir") for x in Path(p[k]).glob("*/*/_meta*.json"))
prices = [p["raw"]["prices_csv"], *sorted(str(x) for x in Path(p["sec_dir"]).glob("splits_yfinance_*.csv"))]
print(p["dataset"])
for name, items in (("small", small), ("docs", [f["docs"]]), ("prices", prices)):
    for x in items:
        print(f"{name}\t{x}")
P
DS=$(head -n 1 "$LIST")
missing=$(tail -n +2 "$LIST" | cut -f2 | while read -r x; do [ -e "$x" ] || echo "$x"; done)
[ -z "$missing" ] || { echo "nothing was backed up; these are missing:" >&2; echo "$missing" >&2; exit 1; }

mkdir -p "$OUT"
for name in small docs prices; do
  f="$OUT/${DS}_${name}_${STAMP}.tgz"
  [ ! -e "$f" ] || { echo "$f already exists; not overwriting it" >&2; exit 1; }
done
for name in small docs prices; do
  tail -n +2 "$LIST" | awk -F'\t' -v n="$name" '$1 == n {print substr($2, 2)}' | tar czf "$OUT/${DS}_${name}_${STAMP}.tgz.tmp" -C / -T -
  mv "$OUT/${DS}_${name}_${STAMP}.tgz.tmp" "$OUT/${DS}_${name}_${STAMP}.tgz"
done
(cd "$OUT" && sha256sum "${DS}"_*_"${STAMP}".tgz | tee "SHA256SUMS_${DS}_${STAMP}.txt")
if [ -n "$REMOTE" ]; then
  rclone copy "$OUT" "$REMOTE/llm-news-alpha-backup/" --include "${DS}_*_${STAMP}.tgz" --include "SHA256SUMS_${DS}_${STAMP}.txt" --progress
  echo "copied to $REMOTE/llm-news-alpha-backup/"
else
  echo "no remote given: the archives are on the network volume only (BACKUP_REMOTE=<rclone remote:bucket> uploads them)"
fi
