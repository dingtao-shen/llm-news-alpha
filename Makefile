SHELL := /bin/bash
.DEFAULT_GOAL := help

PY      ?= /workspace/venv-main/bin/python
VLLM_PY ?= /workspace/venv-vllm/bin/python

# 长任务一律用 $(BG) 启动：脱离会话后台运行，日志写到 /workspace/logs/
BG := bash infra/run_bg.sh

.PHONY: help bootstrap check-env verify-llama smoke-embed smoke-vllm smoke lock test \
        universe prices prices-fill qlib-dump cik-map market-cap qlib-baseline \
        edgar-index edgar-download edgar-parse events ts-check ingest-report dev-sample \
        labels sue baselines \
        embed-all bow aggregate ridge-all \
        selection prereg-freeze confirm confirm-secondary backtest robustness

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

cik-map:  ## [Pod] 后台：成分股区间 → CIK，校验并写覆盖率报告（首次会下载 1.6 GB 的申报历史）
	$(BG) cik-map $(PY) -m data.cik_map

market-cap:  ## [Pod] 后台：SEC 股数 × 价格 → 市值与成交额代理（先跑 cik-map）
	$(BG) market-cap $(PY) -m data.market_cap

qlib-baseline:  ## [Pod] 后台：qrun Alpha158（无 VWAP）+ LightGBM 基线，结果在 mlruns
	$(BG) qlib-baseline /workspace/venv-main/bin/qrun configs/baseline_alpha158.yaml

# ---------------------------------------------------------------- EDGAR 接入（E2，按此顺序；都要环境变量 SEC_USER_AGENT）
edgar-index:  ## [Pod] 后台：申报历史 → Item 2.02 的 8-K 索引与各公司财季期末日
	$(BG) edgar-index $(PY) -m filings.sources.edgar8k index

edgar-download:  ## [Pod] 后台：下载附件清单与 EX-99 类 HTML，约 2 小时，可断点续跑
	$(BG) edgar-download $(PY) -m filings.sources.edgar8k download

edgar-parse:  ## [Pod] 后台：附件 → docs.parquet（已有产物时退出）
	$(BG) edgar-parse $(PY) -m filings.sources.edgar8k parse

events:  ## [Pod] docs.parquet → events.parquet（已有产物时退出）
	$(PY) -m filings.events

ts-check:  ## [Pod] 受理时间与索引页核对、事件日校验 → results/edgar/
	$(PY) -m filings.validate_timestamps

ingest-report:  ## [Pod] 接入报告与判定门 A → results/edgar/ingest_report.md
	$(PY) -m filings.ingest_report

dev-sample:  ## [Pod] 约 300 份分层开发样本 → dev_sample_edgar（已有时退出）
	$(PY) infra/make_dev_sample.py

# ---------------------------------------------------------------- 标签与无文本基线（E3，按此顺序）
labels:  ## [Pod] Qlib → 事件窗口标签与每日收益（已有产物时退出）
	$(PY) -m models.labels

sue:  ## [Pod] companyfacts 的 EPS → 时间序列 SUE（在 market-cap 之后；已有产物时退出）
	$(PY) -m data.sue

baselines:  ## [Pod] car01、SUE、公告前收益的事件研究，全样本 → results/edgar/baselines/
	$(PY) -m analysis.event_study --signal car01 sue pre_20_2 --period full

# ---------------------------------------------------------------- 文本意外（E4、E5，按此顺序）
embed-all:  ## [Pod] 后台：全部模型的新闻稿嵌入，由小到大；可断点续跑，最后核对条数
	$(BG) embed-all $(PY) -m text.embed_all

bow:  ## [Pod] 词袋基线：LM 词典分数与 TF-IDF 向量（已有产物时退出）
	$(PY) -m text.bow_baseline

aggregate:  ## [Pod] 每个事件取主文档的嵌入，另做 LLaMA3 的 PCA-256（已有产物时退出）
	$(PY) -m models.aggregate --all

ridge-all:  ## [Pod] 后台：全部模型的滚动 Ridge → 文本意外（要 labels、aggregate、bow；已有产物时退出）
	$(BG) ridge-all $(PY) -m models.ridge_suffstats

# ---------------------------------------------------------------- 选择期与确认期（E5、E6）
selection:  ## [Pod] 选择期评估全部候选、选主规格、判定门 B1，写 docs/prereg.md 草稿；跑完停下汇报
	$(PY) -m analysis.selection

prereg-freeze:  ## 用户确认主规格之后：冻结 docs/prereg.md（之后还要提交）
	$(PY) -m analysis.prereg freeze

confirm:  ## [Pod] 确认期只评估主规格一次，判定门 B2；要求 docs/prereg.md 已冻结并提交
	$(PY) -m analysis.confirm

confirm-secondary:  ## [Pod] 其余候选在确认期的次要结果；要先跑完 confirm 并提交动用记录
	$(PY) -m analysis.confirm --secondary

# ---------------------------------------------------------------- 组合回测（E7，判定门 B 通过后）
backtest:  ## [Pod] 主规格的多空组合：三个持有期、四档成本、对照组合、alpha、判定门 C
	$(PY) -m analysis.backtest

robustness:  ## [Pod] 组合稳健性与季度内打乱的安慰剂；要先提交 backtest 的动用记录
	$(PY) -m analysis.robustness

# ---------------------------------------------------------------- 通用
test:  ## [Mac/Pod] 单元测试
	python -m pytest -q
