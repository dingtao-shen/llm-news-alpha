#!/usr/bin/env bash
# 实验阶段的编排：把 docs/plan.md 第 8 节里中间不需要人判断的几步串起来，依次执行，任何一步失败就停。
# 命令只在 Makefile 里写一份，这里只决定顺序；要人确认、要提交记录才能继续的地方就是一段的结尾。
# 用法：make stage STAGE=e3（后台，日志在 /workspace/logs/）；只看会跑什么：DRY_RUN=1 bash models/run_downstream.sh e3
#
#   e1a  补价 → Qlib → CIK 映射                之后：查未映射的代码，补 cik_overrides.yaml，重跑 make cik-map
#   e1b  市值 → Alpha158 基线                  之后：汇报覆盖率
#   e2a  申报索引 → 下载 → 解析                之后：人工核对 100 份解析结果，定稿事件规则并提交
#   e2b  事件表 → 时间戳校验 → 接入报告        之后：判定门 A，停下
#   e3   标签 → SUE → 无文本基线               之后：汇报基线
#   e4   全部嵌入（要 GPU；判定门 A 通过后）
#   e5   词袋 → 聚合 → Ridge → 泄漏检查 → 选择期评估     之后：判定门 B1，停下
#
# 不在这里的：make seed-v2、make universe、make prices（会覆盖 prices_v2 的文件，先问用户）；
# E6、E7 每个命令都会动用确认期，跑完要先提交 docs/prereg.md，所以只能逐个运行。
# 续跑：产物已经在的步骤跳过，不覆盖；上游改了要重做时，先问用户再删旧产物。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/workspace/venv-main/bin/python}
export FOREGROUND=1
stage=${1:-}

say() { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
at() { "$PY" -c 'import sys; from common import load_paths
x = load_paths()
for k in sys.argv[1].split("."): x = x[k]
print(x)' "$1"; }                                                    # paths.yaml 里的键 → 路径
run() { say "make $1"; [ -n "${DRY_RUN:-}" ] || make -s PY="$PY" "$1"; }
once() { if [ -e "$1" ]; then say "skip $2: $1 already exists"; else run "$2"; fi; }      # once <产物> <目标>

case "$stage" in e1a|e1b|e2a|e2b|e3|e4|e5) ;; *) sed -n '2,18p' "$0"; exit 2 ;; esac
if [ -z "${DRY_RUN:-}" ] && [ -n "$(git status --porcelain)" ]; then
  echo "commit or discard the changes in the working tree before a stage (docs/plan.md 8.1)" >&2; git status --short >&2; exit 1
fi
say "stage $stage on $(git rev-parse HEAD)"

case "$stage" in
  e1a) run prices-fill; once "$(at qlib_dir)/features" qlib-dump; run cik-map ;;
  e1b) once "$(at market_cap)" market-cap; run data-coverage; run qlib-baseline ;;
  e2a) once "$(at filings.index)" edgar-index; run edgar-download; once "$(at filings.docs)" edgar-parse ;;
  e2b) once "$(at filings.events)" events; run ts-check; run ingest-report ;;
  e3)  once "$(at labels)" labels; once "$(at sue)" sue; run baselines ;;
  e4)
    if [ -z "${DRY_RUN:-}" ] && ! "$PY" -c 'import json; from common import ROOT, load_paths
raise SystemExit(not all(json.loads((ROOT / load_paths()["results"] / "edgar" / "gate_a.json").read_text())["passed"].values()))'; then
      echo "gate A has not been passed: embeddings come after it (docs/plan.md, E4)" >&2; exit 1
    fi
    run embed-all ;;
  e5)  once "$(at agg_dir)/tfidf/head/_meta.json" bow; run aggregate; run ridge-all; run leak-check; run selection ;;
esac
say "stage $stage finished; see docs/plan.md section 8 for what to check before going on"
