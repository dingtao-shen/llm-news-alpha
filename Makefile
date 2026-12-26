SHELL := /bin/bash
.DEFAULT_GOAL := help

PY      ?= /workspace/venv-main/bin/python
VLLM_PY ?= /workspace/venv-vllm/bin/python

# 长任务一律用 $(BG) 启动：脱离会话后台运行，日志写到 /workspace/logs/
BG := bash infra/run_bg.sh

.PHONY: help bootstrap check-env verify-llama smoke-embed smoke-vllm smoke lock test \
        universe prices prices-fill qlib-dump cik-map market-cap data-coverage qlib-baseline \
        edgar-index edgar-download edgar-parse events ts-check ingest-report dev-sample \
        labels sue baselines \
        embed-all bow aggregate ridge-all \
        selection prereg-freeze confirm confirm-secondary backtest robustness \
        run-manifest fetch-models seed-v2 leak-check stage backup e2e-small \
        fetch-models-r2 run-manifest-r2 e2e-small-r2 quarters-sp500 labels-r2 \
        embed-pit-sp500 reaction-ablation \
        universe-smid-free prices-smid-free pool-smid ingest-report-r2 embed-pit-smid reaction-smid \
        vendor-trial prices-vendor embed-pit-smid-full spread-cost \
        speed-design prereg-r2-draft prereg-r2-freeze drift-selection \
        embed-llama-smid confirm-r2 confirm-r2-secondary

help:  ## 列出所有目标
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-21s %s\n", $$1, $$2}'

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

# ---------------------------------------------------------------- 编排与实验前检查（E0）
run-manifest:  ## [Pod] E0 · 记录代码提交、依赖版本、各模型权重的版本号 → results/edgar/run_manifest.json
	$(PY) infra/run_manifest.py

fetch-models:  ## [Pod] E4 · 后台：下载还缺的模型权重（在 embed-all 之前）
	$(BG) fetch-models $(PY) infra/run_manifest.py --fetch

stage:  ## [Pod] 后台：依次跑一段不需要人判断的步骤，如 make stage STAGE=e3；各段的内容见 models/run_downstream.sh
	$(BG) stage-$(STAGE) bash models/run_downstream.sh $(STAGE)

# ---------------------------------------------------------------- 数据底座（E1，按此顺序）
seed-v2:  ## [Pod] E1 · 从 v1 复制历史价格包、LM 词典和价格 CSV：要给 ARCHIVE= LM= PRICES=，完整命令见 docs/plan.md E1
	$(PY) -m data.seed_v2 --archive $(ARCHIVE) --lm $(LM) --prices $(PRICES)

universe:  ## [Pod] E1 · 时点成分股 2015–2026 → 区间表、Qlib instruments/sp500.txt、results/universe/
	$(PY) -m data.build_universe

prices:  ## [Pod] E1 · 后台：yfinance 整段重下成分股全集 + SPY，核对后替换 prices_v2，写覆盖率报告
	$(BG) prices $(PY) -m data.download_prices --refresh

prices-fill:  ## [Pod] E1 · 用历史价格包补 yfinance 拿不到的股票，写 2024 年以后的缺口名单
	$(PY) -m data.fill_prices_archive

qlib-dump:  ## [Pod] E1 · 价格 CSV → Qlib 二进制，并核对日历（已有产物时退出）
	$(PY) -m data.qlib_dump

cik-map:  ## [Pod] E1 · 后台：成分股区间 → CIK，校验并写覆盖率报告（首次会下载 1.6 GB 的申报历史）
	$(BG) cik-map $(PY) -m data.cik_map

market-cap:  ## [Pod] E1 · 后台：SEC 股数 × 价格 → 市值与成交额代理（先跑 cik-map）
	$(BG) market-cap $(PY) -m data.market_cap

data-coverage:  ## [Pod] E1 · 价格与市值的逐年覆盖率（成分股-日），在 market-cap 之后
	$(PY) -m data.coverage

qlib-baseline:  ## [Pod] E1 · 后台：qrun Alpha158（无 VWAP）+ LightGBM 基线，结果在 mlruns
	$(BG) qlib-baseline /workspace/venv-main/bin/qrun configs/baseline_alpha158.yaml

# ---------------------------------------------------------------- EDGAR 接入（E2，按此顺序；都要环境变量 SEC_USER_AGENT）
edgar-index:  ## [Pod] E2 · 后台：申报历史 → Item 2.02 的 8-K 索引与各公司财季期末日
	$(BG) edgar-index $(PY) -m filings.sources.edgar8k index

edgar-download:  ## [Pod] E2 · 后台：下载附件清单与 EX-99 类 HTML，约 2 小时，可断点续跑
	$(BG) edgar-download $(PY) -m filings.sources.edgar8k download

edgar-parse:  ## [Pod] E2 · 后台：附件 → docs.parquet（已有产物时退出）
	$(BG) edgar-parse $(PY) -m filings.sources.edgar8k parse

events:  ## [Pod] E2 · docs.parquet → events.parquet（已有产物时退出）
	$(PY) -m filings.events

ts-check:  ## [Pod] E2 · 受理时间与索引页核对、事件日校验 → results/edgar/
	$(PY) -m filings.validate_timestamps

ingest-report:  ## [Pod] E2 · 接入报告与判定门 A → results/edgar/ingest_report.md
	$(PY) -m filings.ingest_report

dev-sample:  ## [Pod] 约 300 份分层开发样本 → dev_sample_edgar（已有时退出）
	$(PY) infra/make_dev_sample.py

# ---------------------------------------------------------------- 标签与无文本基线（E3，按此顺序）
labels:  ## [Pod] E3 · Qlib → 事件窗口标签与每日收益（已有产物时退出）
	$(PY) -m models.labels

sue:  ## [Pod] E3 · companyfacts 的 EPS → 时间序列 SUE（在 market-cap 之后；已有产物时退出）
	$(PY) -m data.sue

baselines:  ## [Pod] E3 · car01、SUE、公告前收益的事件研究，全样本 → results/edgar/baselines/
	$(PY) -m analysis.event_study --signal car01 sue pre_20_2 --period full

# ---------------------------------------------------------------- 文本意外（E4、E5，按此顺序）
embed-all:  ## [Pod] E4 · 后台：全部模型的新闻稿嵌入，由小到大；可断点续跑，最后核对条数
	$(BG) embed-all $(PY) -m text.embed_all

bow:  ## [Pod] E5 · 词袋基线：LM 词典分数与 TF-IDF 向量（已有产物时退出）
	$(PY) -m text.bow_baseline

aggregate:  ## [Pod] E5 · 每个事件取主文档的嵌入，另做 LLaMA3 的 PCA-256（已完成的模型跳过）
	$(PY) -m models.aggregate --all --resume

ridge-all:  ## [Pod] E5 · 后台：全部模型的滚动 Ridge → 文本意外（要 labels、aggregate、bow；已完成的模型跳过）
	$(BG) ridge-all $(PY) -m models.ridge_suffstats --resume

leak-check:  ## [Pod] E5 · 泄漏断言：特征只来自 day0 16:00 之前受理的文档、窗口不重叠（在 selection 之前）
	$(PY) -m models.leak_check

# ---------------------------------------------------------------- 选择期与确认期（E5、E6）
selection:  ## [Pod] E5 · 选择期评估全部候选、选主规格、判定门 B1，写 docs/prereg.md 草稿；跑完停下汇报
	$(PY) -m analysis.selection

prereg-freeze:  ## E5 · 用户确认主规格之后：冻结 docs/prereg.md（之后还要提交）
	$(PY) -m analysis.prereg freeze

confirm:  ## [Pod] E6 · 确认期只评估主规格一次，判定门 B2；要求 docs/prereg.md 已冻结并提交
	$(PY) -m analysis.confirm

confirm-secondary:  ## [Pod] E6 · 其余候选在确认期的次要结果；要先跑完 confirm 并提交动用记录
	$(PY) -m analysis.confirm --secondary

# ---------------------------------------------------------------- 组合回测（E7，判定门 B 通过后）
backtest:  ## [Pod] E7 · 主规格的多空组合：三个持有期、四档成本、对照组合、alpha、判定门 C
	$(PY) -m analysis.backtest

robustness:  ## [Pod] E7 · 组合稳健性与季度内打乱的安慰剂；要先提交 backtest 的动用记录
	$(PY) -m analysis.robustness

# ---------------------------------------------------------------- 收尾（E8）
backup:  ## [Pod] E8 · 打包 v2 的小产物、docs.parquet 和价格到 /workspace/backup（BACKUP_REMOTE=<rclone remote> 时另传到卷外）
	bash infra/backup.sh $(BACKUP_REMOTE)

# ---------------------------------------------------------------- 通用
e2e-small:  ## [Pod] 小样本端到端：20 只股票、2 年，真实命令走完全流程（价格错位，数字没有含义）；要 GPU
	$(PY) infra/e2e_small.py

test:  ## [Mac/Pod] 单元测试
	python -m pytest -q

# ================================================================ 第二轮（docs/plan.md 第 19 节）
# 数据集：默认是标普 500；中小盘免费阶段加 DATASET=edgar8k_smid，含退市股的加 DATASET=edgar8k_smid_full。
# 第一轮的 edgar-index、edgar-download、edgar-parse、events、ts-check、sue 换 DATASET 就能用在中小盘上。
SMID_FREE := edgar8k_smid
SMID_FULL := edgar8k_smid_full

fetch-models-r2:  ## [Pod] R0 · 后台：按固定版本下载 PIT-4B 两版与 LLaMA3，核对模型自带代码的哈希（在 e2e-small-r2 之前）
	$(BG) fetch-models-r2 $(PY) infra/run_manifest.py --fetch --round2

run-manifest-r2:  ## [Pod] R0 · 代码提交、依赖版本、三个编码器的版本与代码哈希 → results/round2/run_manifest.json
	$(PY) infra/run_manifest.py --round2

e2e-small-r2:  ## [Pod] R0 · 第二轮小样本端到端：合成数据，几分钟；要 GPU（只用来试嵌入）
	$(PY) infra/e2e_small_r2.py

quarters-sp500:  ## [Pod] R0 · 标普 500 的公司信息、行业和逐季度分组
	$(PY) -m data.quarters

labels-r2:  ## [Pod] R0 · 第二轮标签，并从 CSV 独立重算 200 个事件核对；中小盘用 DATASET 指定
	$(PY) -m models.labels_r2
	$(PY) -m models.labels_r2 --verify

embed-pit-sp500:  ## [Pod] R1 · 后台：标普 500 主文档，PIT-4B 两版与 LLaMA3；可断点续跑
	$(BG) embed-pit-sp500 $(PY) -m text.embed_r2

reaction-ablation:  ## [Pod] R1 · 后台：T0–T9 逐项比较公告日反应，写 configs/text_r2.yaml，判定门 2A；跑完停下汇报
	$(BG) reaction-ablation $(PY) -m analysis.reaction

universe-smid-free:  ## [Pod] R2 · 中小盘候选公司：SEC 现用代码表 + 申报历史
	DATASET=$(SMID_FREE) $(PY) -m data.universe_smid candidates

prices-smid-free:  ## [Pod] R2 · 后台：yfinance 下载候选公司的价格，可断点续跑
	DATASET=$(SMID_FREE) $(BG) prices-smid-free $(PY) -m data.universe_smid prices

pool-smid:  ## [Pod] R2 · 后台：市值，再按季度初的信息生成股票池；R4 用 DATASET=edgar8k_smid_full
	DATASET=$(or $(DATASET),$(SMID_FREE)) $(BG) pool-smid $(PY) -m data.universe_smid market-cap pool

ingest-report-r2:  ## [Pod] R2 · 中小盘接入报告与判定门 2B；R4 用 DATASET=edgar8k_smid_full
	DATASET=$(or $(DATASET),$(SMID_FREE)) $(PY) -m filings.ingest_report

embed-pit-smid:  ## [Pod] R3 · 后台：中小盘主文档，按 configs/text_r2.yaml 选定的编码器
	DATASET=$(SMID_FREE) $(BG) embed-pit-smid $(PY) -m text.embed_r2

reaction-smid:  ## [Pod] R3 · 后台：中小盘公告日反应、训练集 U1–U4，判定门 2C；跑完停下汇报。R4 用 DATASET=edgar8k_smid_full
	DATASET=$(or $(DATASET),$(SMID_FREE)) $(BG) reaction-smid $(PY) -m analysis.reaction --smid

vendor-trial:  ## [Pod] R4 · 付费价格：代码表，再取 50 只退市股和 50 只在市股核对（要用户放好的密钥）
	DATASET=$(SMID_FULL) $(PY) -m data.prices_vendor tickers
	DATASET=$(SMID_FULL) $(PY) -m data.prices_vendor trial

prices-vendor:  ## [Pod] R4 · 后台：付费价格全量，并与 yfinance 比较（vendor-trial 核对过之后）
	DATASET=$(SMID_FULL) $(BG) prices-vendor $(PY) -m data.prices_vendor prices

embed-pit-smid-full:  ## [Pod] R4 · 后台：只补还没有嵌入的新闻稿（主要是退市公司）
	DATASET=$(SMID_FULL) $(BG) embed-pit-smid-full $(PY) -m text.embed_r2 --delta vendor

spread-cost:  ## [Pod] R4 · 每个事件的单边成本，标普 500 和含退市股的中小盘各一份
	DATASET=edgar8k $(PY) -m data.spread_cost
	DATASET=$(SMID_FULL) $(PY) -m data.spread_cost

speed-design:  ## [Pod] R5 · 用 2018–2019 年选两步版本或简单版本
	$(PY) -m analysis.drift_r2 design

prereg-r2-draft:  ## [Pod] R5 · 写 docs/prereg_round2.md 草稿；跑完停下，交用户确认
	$(PY) -m analysis.drift_r2 draft

prereg-r2-freeze:  ## R5 · 用户确认主规格之后：冻结 docs/prereg_round2.md（之后还要提交）
	$(PY) -m analysis.prereg freeze --round2

drift-selection:  ## [Pod] R5 · 选择期漂移，一次出齐，判定门 2D；要求预注册已冻结并提交；跑完停下汇报
	$(PY) -m analysis.drift_r2 selection

confirm-r2:  ## [Pod] R6 · 确认期只评估主规格一次，判定门 2E；要求 2D 通过
	$(PY) -m analysis.drift_r2 confirm

embed-llama-smid:  ## [Pod] R6 · 后台：中小盘的 LLaMA3 嵌入；只在 R1 把它列为次要规格时才能跑
	DATASET=$(SMID_FULL) $(BG) embed-llama-smid $(PY) -m text.embed_r2 --llama3

confirm-r2-secondary:  ## [Pod] R6 · 确认期次要结果；要先跑完 confirm-r2 并提交动用记录
	$(PY) -m analysis.drift_r2 secondary
