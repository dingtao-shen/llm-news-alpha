# CLAUDE.md · llm-news-alpha（分支 `edgar-pead`）

**项目已于 2026-12-27 由用户决定停止**，见 `docs/final_summary.md`。不要启动任何实验、下载或购买数据，不动用确认期（2024-01-01 起），除非用户明确要求重新开始。下面的约定保留作参考。

EDGAR 财报新闻稿（8-K Item 2.02 的 Exhibit 99.1）→ 文本嵌入 → 年度滚动 Ridge 预测公告窗口收益，得到"文本意外" → 检验它能否预测公告后第 2–60 个交易日的漂移。样本是 S&P 500 时点成分股，2015–2026。
完整计划见 `docs/plan.md`：研究设计、判定门、每一步的任务与验收标准都在那里，开始任何步骤前先读对应的小节和 `docs/worklog.md` 最上面几条。本文件只写工作约定。
**第二轮**（计划第 14–24 节，附录 G）：把财报事件扩到中小盘，用两步模型“文本价值 × 消化速度”预测公告后 5 天的收益。与第一轮不同的规则见下面“第二轮的规则”一节；没有写到的沿用第一轮。
v1（FNSPID 新闻 → 次日收益的复现）在标签 `v1-fnspid` 里，这个分支上没有它的代码。

## 两个环境

两边都可以开发代码，按工作性质分工：

| | Mac（本地会话） | RunPod Pod（SSH 会话） |
| --- | --- | --- |
| 适合的工作 | 纯逻辑、单元测试、文档、规划 | 需要真实数据、GPU 或 Qlib 才能验证的代码（解析、对齐、嵌入、Handler、回测）优先在这里写和调试 |
| 仓库 | 本地克隆 | `/workspace/repo` |
| Python | 轻量 env（`requirements-dev.txt`），没有 torch / Qlib | `venv-main`（默认激活）、`venv-vllm`（只用于 vLLM 摘要） |
| 数据 | 只有 `dev_data/` 小样本 | `/workspace/data` 等，路径一律从 `paths.yaml` 读 |

判断当前环境：`test -d /workspace && echo pod || echo mac`。在 Mac 上不要尝试直接跑需要 GPU、全量数据或 Qlib 的命令；需要时可以用 `ssh runpod '...'` 在 Pod 上执行。

代码的唯一真相源是 GitHub 仓库；数据的唯一真相源是网络卷 `/workspace`；Pod 是一次性的。两边会话历史不共享，交接靠 git 提交和 `docs/worklog.md`。

### 协作规则

1. 同一时间只在一边改代码。
2. 开始工作前先 `git pull`；告一段落就 commit 并 push，WIP 提交也可以。
3. `tests/` 下的单元测试必须能在 Mac 上用 `dev_data/` 样本或手写小例子跑通，不能依赖 `/workspace`。
4. Terminate Pod 之前确认 `git status` 干净并且已经 push。

## Pod 上的资源约束

- GPU：L40S，可用显存约 45 GB；LLaMA3-8B bf16 权重约 16 GB。
- CPU：线程数用环境变量 `$NCPU`（由 `/workspace/env.sh` 按 cgroup 配额计算，约 16–17）。不要用 `os.cpu_count()` 或 `nproc`（它们返回宿主机的 128 核）。joblib / LightGBM / DataLoader 的并行度都取 `int(os.environ["NCPU"])`。
- 内存：按 94 GB 预算写代码（不同宿主机配额不同），超出会被直接 OOM kill，没有 Python 报错。大表用 polars lazy / DuckDB 流式处理。
- 网络卷是网络文件系统：适合大文件顺序读写，不适合海量小文件。分片文件保持在 100 MB–2 GB；计算密集的随机读先把分片拷到容器盘（`/root` 或 `/tmp`，100 GB）。
- vLLM 脚本（venv-vllm）在 `import vllm` 之前必须设 `VLLM_USE_FLASHINFER_SAMPLER=0`（本机没有 nvcc，FlashInfer 采样算子无法 JIT 编译）和 `OMP_NUM_THREADS=4`；参考 `infra/smoke_vllm.py` 开头。

## 必须遵守的规则

1. **长任务（> 5 分钟）一律用 `bash infra/run_bg.sh <job> <cmd...>` 启动**，不要在前台跑，也不要依赖会话保持连接。启动后只用 `tail` 看日志。长任务的脚本必须按 doc_id / 年份分片写出，支持断点续跑（已存在的分片跳过）。
2. **删除或覆盖 `/workspace/data`、`/workspace/hf_cache`、`/workspace/qlib_data` 下的任何文件前，先向用户确认。**
3. 大文件不进 git（见 `.gitignore`）。只有 `results/` 下的小表格与图，以及 `tests/fixtures/edgar/` 下的少量真实申报样本提交。
4. 绝不打印、记录或提交密钥。`/workspace/.secrets/env` 里的 `HF_TOKEN`、`GH_TOKEN` 只通过环境变量使用；检查是否存在用 `test -n "$HF_TOKEN"`，不要 `echo` 它。
5. 新依赖：Pod 上加到 `requirements-main.txt` 或 `requirements-vllm.txt` 后跑 `make bootstrap`，再 `make lock` 并提交 lock 文件；单元测试用得到的同时加到 `requirements-dev.txt`；不要临时 `pip install` 了事。不要在 venv-main 里安装或升级 torch。
6. 每次会话结束前，在 `docs/worklog.md` 顶部追加一条：做了什么、产出在哪、下一步、遗留问题。

## v2 的附加规则（完整列表见 `docs/plan.md` 2.2、2.3 节）

- 卷上的 v1 目录只读，任何产物都写 v2 的新目录（对照表在 `docs/plan.md` 5.6 节）；`tests/test_paths.py` 检查配置、脚本和代码里没有 v1 路径。
- 只向 `edgar-pead` 推送；不向 `main` 推送，不移动或删除标签 `v1-fnspid`，不强制推送。
- 主规格写入 `docs/prereg.md` 并提交之前，不得在确认期（事件日 2024-01-01 起）计算任何文本信号对漂移的结果。确认期只从 `make confirm`、`make confirm-secondary` 进；`make prereg-freeze` 只在用户确认主规格之后运行。
- 判定门阈值、主规格选择规则、样本分段（`common/periods.py`）、样本量下限（`common/limits.py`）、标签定义不要自行修改；到了 `docs/plan.md` 2.3 节列出的情形就停下汇报。
- 仓库是公开的：不提交密钥和邮箱。SEC 请求的 User-Agent 从环境变量 `SEC_USER_AGENT` 读取。

## 第二轮的规则（2026-12-26 用户确认，常数在 `common/round2.py`，不要自行修改）

- 数据集：`edgar8k`（标普 500）、`edgar8k_smid`（中小盘免费阶段）、`edgar8k_smid_full`（含退市股）。路径在 `paths.yaml` 的 `round2` 与 `datasets` 两节；结果写 `results/round2/`，第一轮的 `results/edgar/` 和卷上的第一轮产物只读。
- **`survivor_only` 的数据集只有存活公司，不得计算任何公告后收益**。公告后收益只从 `models.labels_r2.load_drift` 读，那里会拒绝。
- 建仓在 d0 收盘，主标签 `drift_1_5`（d0 收盘 → d0+5 收盘，减同市值三分位 × 同行业的等权平均）；15:30 起受理的申报不进可交易样本。这一条只适用于第二轮，第一轮的标签不变。
- 文本价值：选完 λ 后把验证年并入重新拟合，测试年仍在训练之外。第一季度断点用的上年第四季度分数由重新拟合之前的模型打。
- 编码器只从 `configs/encoders.yaml` 登记的版本加载，版本号和代码哈希不符就拒绝；语料截止必须早于测试年。LLaMA3 只能进 R1 的对照和 R6 的次要结果。
- 股票池：市值 ≥ 3 亿美元、股价 ≥ 5 美元、20 日日均成交额 ≥ 200 万美元，不在标普 500 里，每季度初按当时已知的信息确定。
- 减历史、减同业只用受理时间更早的文本；成本估计只用公告前的价格；消化速度模型只用持有期在测试年开始前结束的事件，且 v 必须是样本外预测。
- R1 与 R2 同时跑（计划 19.2 节），都用 `make stage` 启动；判定门 2A 没过就停掉 R2，R3 要等 2A 和 2B 都通过。两边在跑时不 `git pull`，不改分段脚本。
- `configs/text_r2.yaml` 由 `make reaction-ablation` 写一次并提交，之后不改。选择期漂移检验之前先冻结 `docs/prereg_round2.md`；确认期只从 `make confirm-r2`、`make confirm-r2-secondary` 进。
- 付费价格的原始文件和密钥（`NASDAQ_DATA_LINK_API_KEY`，只从环境变量读）不进仓库。

## 前视偏差红线（改动相关代码时逐条自查）

- 事件日只由受理时间决定：美东 16:00 前且为交易日归当日，否则归下一交易日。不用价格反应反推更早的事件日。
- 时点断言在 `filings/events.py` 的 `check_point_in_time` 和 `models/leak_check.py`（`make leak-check`，选择期评估之前必跑）。
- 用 `acceptanceDateTime`，不用 `filingDate`；17:30 之后提交的申报，申报日会记到下一个工作日。
- 第一轮：建仓最早在 d0+1 收盘，漂移从 d0+2 起算。第二轮：见上一节。
- 训练只用标签窗口在验证期开始之前结束的事件（第二轮选完 λ 后并入验证年）；跨年边界的事件剔除。
- PCA、TF-IDF 词表、标准化只在训练期拟合；λ 只在验证年选；测试年只评估一次。
- 文本解析只用该申报自身的内容，不引用之后的修订稿（8-K/A）。
- 数值 SUE 的 EPS 取自之后提交的 10-Q，来源晚于公告；它只作对照，不进入可交易信号。
- 组合回测和五分位分组的断点必须点时可得：用上一日历季度的分位数。
- 嵌入缓存以 `doc_id` 为键，不以 (ticker, date) 为键。

## 接口文件

| # | 文件 | 键 | 说明 |
| --- | --- | --- | --- |
| 0 | `docs.parquet` | `doc_id` = `<受理号>:<附件类型>` | ticker、cik、accession、form、items、exhibit_type、`ts_utc`（受理时间）、title、body、body_chars、table_chars、url、is_main（主文档）。按 `doc_id` 排序，行组大小等于嵌入分片大小 |
| 1 | `events.parquet` | `event_id` = `<ticker>:<day0>` | doc_id、ticker、`ts_et`、`day0`、timing、fiscal_period_end、is_amendment、is_prelim、late_filing、in_sp500 |
| 2 | 嵌入分片 `emb_dir/<model>/<text_type>/*part-*.parquet` | `doc_id` | float16 `fixed_size_list` |
| 3 | `pred_dir/<model>__<text_type>.parquet` | `(datetime = day0, instrument)` | `score`（文本意外）及固定 λ、稳健性目标的列。`<key>__prev_q4.parquet` 是当年模型给上年第四季度事件打的分，只用来算第一季度的分组断点 |

第二轮另有（都在 `paths.round2` 下，按数据集分目录；schema 在写出它的模块里）：

| 文件 | 键 | 写出它的模块 |
| --- | --- | --- |
| `quarters.parquet`、`companies.parquet` | `(quarter, ticker)`、`cik` | `data/quarters.py`、`data/universe_smid.py` |
| `labels.parquet` | `event_id` | `models/labels_r2.py`；免费阶段没有 drift 列 |
| `costs.parquet` | `event_id` | `data/spread_cost.py` |
| `preds/<数据集>/value_<打分数据集>.parquet` | `(event_id, test_year, lead)` | `analysis/reaction.py`；`lead` 是当年模型给上年第四季度事件打的分 |

模块之间只通过这些文件交互；改 schema 要同步更新 `filings/schema.py`、`tests/test_interfaces.py`、本节和所有读写方。
双重股权公司只留一只代表股票（GOOGL、FOXA、NWSA、UAA、DISCA、CMCSA），所以一份申报只对应一个 ticker。
带 `{dataset}` 的路径按数据集分目录（`paths.yaml` 的 `dataset`，可用环境变量 `DATASET` 覆盖，名字必须以 `edgar` 开头）。

## 代码约定

- Python 3.12，类型注解，函数小而纯；路径从 `paths.yaml` 读。
- 表格处理优先 polars / DuckDB；与 Qlib 交接处用 pandas。
- 解析、过滤、对齐等逻辑必须有 `tests/` 下的 pytest，用 `dev_data/` 样本或手写小例子，Mac 上能跑。
- 随机种子固定并写进输出元数据。
- 提交信息：`<模块>: <做了什么>`，例如 `filings: event day from acceptance time with 16:00 ET cutoff`。

## 常用命令

```bash
make help          # 所有目标
make check-env     # [Pod] 配额、GPU、import 耗时
make smoke         # [Pod] 模块 0 验收
make test          # 单元测试
make e2e-small     # [Pod] 小样本端到端，几分钟；改了流水线代码后跑一次
make e2e-small-r2  # [Pod] 第二轮的小样本端到端，合成数据
make stage STAGE=e3   # [Pod] 后台依次跑一段实验步骤，分段见 models/run_downstream.sh
bash infra/run_bg.sh <job> <cmd...>   # [Pod] 后台长任务

# 从 Mac 在 Pod 上后台启动任务，以及查看日志
ssh runpod 'cd /workspace/repo && make embed-all'
ssh runpod 'tail -n 50 $(ls -t /workspace/logs/embed-all_*.log | head -n 1)'   # 日志名带时间戳，取最新一个
```
