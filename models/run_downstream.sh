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
# 第二轮（第 19 节；每段开头写明数据集，不用自己设 DATASET）。r1 与 r2a–r2c 同时跑（19.2 节）：
#   判定门 2A 没过时，r1 会停掉正在跑的 R2 分段，之后 R2 的分段也拒绝启动。手动停：kill -- -$(cat /workspace/logs/stage-r2.pid)
#   r1   标普 500 嵌入（要 GPU）→ 逐项比较     之后：提交 configs/text_r2.yaml；判定门 2A，停下
#   r2a  中小盘候选 → 价格 → 股票池            之后：看 universe.md 的家数，与估算差得远就停下查
#   r2b  申报索引 → 下载 → 解析                之后：人工核对 100 份解析结果
#   r2c  事件表 → 时间戳校验 → 接入报告 → 标签     之后：判定门 2B，停下
#   r3   中小盘嵌入（要 GPU；2A、2B 都通过后）→ 公告日反应     之后：判定门 2C，停下
#   r4a  含退市股：股票池 → 申报索引 → 下载 → 解析     之前：make vendor-trial 核对后 make prices-vendor
#   r4b  事件表 → 校验 → 接入报告 → 标签 → SUE → 补嵌入（要 GPU）→ 公告日反应 → 成本     之后：汇报覆盖率与 IC
#   r5   选信号版本 → 预注册草稿               之后：用户确认，冻结并提交，再 make drift-selection
#
# 不在这里的：make seed-v2、make universe、make prices（会覆盖 prices_v2 的文件，先问用户）；
# E6、E7、R6 每个命令都会动用确认期，跑完要先提交预注册文件，所以只能逐个运行。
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

case "$stage" in e1a|e1b|e2a|e2b|e3|e4|e5) ;; r1|r5) unset DATASET ;; r2a|r2b|r2c|r3) export DATASET=edgar8k_smid ;; r4a|r4b) export DATASET=edgar8k_smid_full ;; *) sed -n '2,27p' "$0"; exit 2 ;; esac
gate() { [ -n "${DRY_RUN:-}" ] || "$PY" -c 'import json, sys; from pathlib import Path
f = Path(sys.argv[1])
raise SystemExit(not (f.exists() and all(json.loads(f.read_text())["passed"].values())))' "$1" || { echo "$2 has not been passed (docs/plan.md, $3)" >&2; exit 1; }; }      # gate <结果文件> <名字> <出处>

gate_2a() { "$PY" -c 'import json; from common import ROOT, load_paths
f = ROOT / load_paths()["round2"]["results"] / "reaction_sp500.json"
g = json.loads(f.read_text())["gate_2a"] if f.exists() else None
print("none" if g is None else "passed" if g["ic_ok"] and g["placebo_ok"] else "failed")'; }      # none = R1 还没有结果

# R2 的分段把自己的进程号记在这里；run_bg.sh 用 setsid 启动，进程号就是进程组号，停的时候连同下载、解析的子进程一起停
r2_running() {                                                       # 只认还活着、并且确实是 R2 分段的进程
  local p args; p=$(cat "$r2_pid" 2>/dev/null) && [ -n "$p" ] || return 1
  if [ -r "/proc/$p/cmdline" ]; then args=$(tr '\0' ' ' < "/proc/$p/cmdline"); else args=$(ps -o args= -p "$p") || return 1; fi
  case "$args" in *run_downstream.sh\ r2*) echo "$p" ;; *) return 1 ;; esac
}
stop_r2() {
  local p; p=$(r2_running) || { say "no R2 stage is running"; return 0; }
  kill -TERM -- "-$p" 2>/dev/null || { echo "R2 (pid $p) was not started with make stage; stop it by hand" >&2; return 0; }
  for _ in $(seq 20); do r2_running > /dev/null || { say "stopped the R2 stage (pid $p); its downloads stay on the volume"; return 0; }; sleep 0.5; done
  echo "the R2 stage (pid $p) is still running; stop it by hand" >&2
}

if [ -z "${DRY_RUN:-}" ] && [ -n "$(git status --porcelain)" ]; then
  echo "commit or discard the changes in the working tree before a stage (docs/plan.md 8.1)" >&2; git status --short >&2; exit 1
fi
if [ -z "${DRY_RUN:-}" ]; then
  r2_pid="$(at logs)/stage-r2.pid"
  case "$stage" in
    r2?)
      [ "$(gate_2a)" != failed ] || { echo "gate 2A has failed: the small-cap data are not needed (docs/plan.md, 19.2)" >&2; exit 1; }
      if p=$(r2_running); then echo "another R2 stage is still running (pid $p)" >&2; exit 1; fi
      mkdir -p "$(dirname "$r2_pid")"; echo $$ > "$r2_pid"; trap 'rm -f "$r2_pid"' EXIT ;;
    r3) [ "$(gate_2a)" = passed ] || { echo "gate 2A has not been passed (docs/plan.md, R1)" >&2; exit 1; } ;;
  esac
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
  r1)
    run embed-pit-sp500; run reaction-ablation
    if [ -z "${DRY_RUN:-}" ] && [ "$(gate_2a)" = failed ]; then echo "gate 2A has not been passed" >&2; stop_r2; exit 1; fi ;;
  r2a) once "$(at round2.candidates)" universe-smid-free; run prices-smid-free; once "$(at round2.quarters)" pool-smid ;;
  r2b|r4a)
    [ "$stage" = r2b ] || once "$(at round2.quarters)" pool-smid
    once "$(at filings.index)" edgar-index; run edgar-download; once "$(at filings.docs)" edgar-parse ;;
  r2c) once "$(at filings.events)" events; run ts-check; run ingest-report-r2; once "$(at round2.labels)" labels-r2 ;;
  r3)  gate "$(at results)/gate_2b.json" "gate 2B" "R2"; run embed-pit-smid; run reaction-smid ;;
  r4b)
    once "$(at filings.events)" events; run ts-check; run ingest-report-r2; gate "$(at results)/gate_2b.json" "gate 2B" "R4"
    once "$(at round2.labels)" labels-r2; once "$(at sue)" sue; run embed-pit-smid-full; run reaction-smid; once "$(at round2.costs)" spread-cost ;;
  r5)  run speed-design; run prereg-r2-draft ;;
esac
say "stage $stage finished; see docs/plan.md section 8 (round 1) or 19 (round 2) for what to check before going on"
