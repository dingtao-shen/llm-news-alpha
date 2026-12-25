SHELL := /bin/bash
.DEFAULT_GOAL := help

PY      ?= /workspace/venv-main/bin/python
VLLM_PY ?= /workspace/venv-vllm/bin/python

# 长任务一律用 $(BG) 启动：脱离会话后台运行，日志写到 /workspace/logs/
BG := bash infra/run_bg.sh

.PHONY: help bootstrap check-env verify-llama smoke-embed smoke-vllm smoke lock test \
        universe prices prices-fill qlib-dump cik-map market-cap qlib-baseline

help:  ## 列出所有目标
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-16s %s\n", $$1, $$2}'

# ---------------------------------------------------------------- 模块 0：环境（Pod）
bootstrap:  ## [Pod] 重新执行 bootstrap（拉代码、更新 venv）
	bash /workspace/bootstrap.sh

check-env:  ## [Pod] 配额、GPU、import 耗时体检
	bash infra/check_env.sh

verify-llama:  ## [Pod] 核对卷上 LLaMA 3 权重的 commit 与 SHA-256
	$(PY) infra/verify_llama.py

smoke-embed:  ## [Pod] LLaMA3-8B 10 条文本嵌入 + 吞吐
	$(PY) infra/smoke_embed.py

smoke-vllm:  ## [Pod] LLaMA3-8B-Instruct + vLLM 10 条摘要
	$(VLLM_PY) infra/smoke_vllm.py

smoke: smoke-embed smoke-vllm  ## [Pod] 模块 0 最终验收

lock:  ## [Pod] 把两个 venv 的实际版本写入 *.lock（随后提交）
	/workspace/venv-main/bin/pip freeze --local --exclude-editable > requirements-main.lock
	$(VLLM_PY) -m pip freeze > requirements-vllm.lock
	@echo "wrote requirements-main.lock, requirements-vllm.lock"

# ---------------------------------------------------------------- 数据底座（E1，按此顺序）
universe:  ## [Pod] 时点成分股 2015–2026 → 区间表、Qlib instruments/sp500.txt、results/universe/
	$(PY) -m data.build_universe

prices:  ## [Pod] 后台：yfinance 整段重下成分股全集 + SPY，核对后替换 prices_v2，写覆盖率报告
	$(BG) prices $(PY) -m data.download_prices --refresh

prices-fill:  ## [Pod] 用历史价格包补 yfinance 拿不到的股票，写 2024 年以后的缺口名单
	$(PY) -m data.fill_prices_archive

qlib-dump:  ## [Pod] 价格 CSV → Qlib 二进制，并核对日历（已有产物时退出）
	$(PY) -m data.qlib_dump

cik-map:  ## [Pod] 后台：成分股区间 → CIK，校验并写覆盖率报告（要 C3 的 SEC 客户端）
	$(BG) cik-map $(PY) -m data.cik_map

market-cap:  ## [Pod] 后台：SEC 股数 × 价格 → 市值与成交额代理（先跑 cik-map；要 C3 的 SEC 客户端）
	$(BG) market-cap $(PY) -m data.market_cap

qlib-baseline:  ## [Pod] 后台：qrun Alpha158（无 VWAP）+ LightGBM 基线，结果在 mlruns
	$(BG) qlib-baseline /workspace/venv-main/bin/qrun configs/baseline_alpha158.yaml

# ---------------------------------------------------------------- 通用
test:  ## [Mac/Pod] 单元测试
	python -m pytest -q
