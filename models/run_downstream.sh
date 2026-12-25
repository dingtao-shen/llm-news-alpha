#!/usr/bin/env bash
# 新流水线的编排脚本在 C7 重写（docs/plan.md 第 7 节）。旧版本会先清空 agg/ 与 preds/，这里先停用；旧内容见标签 v1-fnspid。
echo "models/run_downstream.sh: disabled until it is rewritten in C7 (docs/plan.md)" >&2
exit 1
