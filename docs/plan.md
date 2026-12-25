# 交接文档：EDGAR 财报新闻稿文本意外（分支 `edgar-pead`）

2026-12-25 定稿 · 基于计划 v2.1（2026-12-17 确认）· 读者：接手开发的 Claude Code

这是用户确认后的定稿。相对交接原稿的全部改动列在附录 F，正文里已经改好，以正文为准。

## 0. 怎么用这份文档

你接手的是 `dingtao-shen/llm-news-alpha` 仓库的第二阶段工作。你没有看过产生这份文档的对话，所以需要的背景、已做的决定和理由都写在这里。你能访问代码仓库，并已连接到 RunPod 的 Pod（仓库工作副本在 `/workspace/repo`）。

要做的事按顺序分两大部分，中间有一个必须停下的交接点：

1. **代码阶段（第 7 节，C0–C7）**：建分支，清理 FNSPID 相关代码，把整条 EDGAR 流水线的代码和测试写完。这一阶段不跑全量任务，不需要 GPU。
2. **实验阶段（第 8 节，E0–E8）**：代码阶段验收并经用户确认后，按固定顺序集中运行数据构建、嵌入、建模和评估。只有 E4 需要 GPU。

各节的作用：

| 节 | 内容 |
| --- | --- |
| 1 | 仓库和数据的当前状态，哪些已核实、哪些要你开工时确认 |
| 2 | 工作规则与必须停下来问用户的情形 |
| 3–6 | 研究设计：背景、已确认的决定、目标架构、判定门 |
| 7 | 代码阶段的逐步任务 |
| 8 | 实验阶段的运行编排 |
| 9 | 本轮不做的后续阶段 |
| 10–13 | 测试方案、风险、费用估算、产出清单 |
| 附录 | 清理清单、阶段对应表、EDGAR 接口要点、模板、定稿改动记录 |

本文件就是新分支上的 `docs/plan.md`，取代 v1 的计划；v1 的计划保留在标签里。之后每次会话开始先读本文件对应的小节和 `docs/worklog.md` 最上面的几条。

文中标"估算"的数字没有实测依据，以你跑出来的为准。

## 1. 当前状态（2026-12-25 核对）

**仓库**

- `main` 在提交 `dbef1f2`（2026-10-24）。仓库是公开可读的，不要提交密钥、邮箱或任何不该公开的内容。
- v1 已全部完成：FNSPID 新闻 → 嵌入 → 年度滚动 Ridge → 次日收益 → 五分位多空 → Qlib 融合，README 是成稿的研究报告。
- 标签 `v1-fnspid`（指向 `dbef1f2`）和分支 `edgar-pead` 已在 2026-12-25 建好并推送。

**v1 的结论（换方向的原因）**

- 嵌入里有信息，但在新闻日收盘到次日开盘之间兑现；到可交易的次日开盘，日均 Rank IC 只剩 0.000–0.010。
- 99.5% 的 FNSPID 记录只有日期，必须按 23:59 对齐，等于放弃了信号兑现的窗口。
- 日均换手约 3.5，扣 5 bps 后所有组合为负。
- 模型之间、文本形式之间没有可分辨的差异：16 个组合两两比较 120 对，只有 1 对显著。

**开工核实的结果（C0，2026-12-25）**

| 事项 | 结果 |
| --- | --- |
| 网络卷上 v1 的数据 | 都在；主要目录合计约 132 GB（准确用量以 RunPod 控制台为准） |
| 历史价格包 | `/workspace/data/raw/fnspid/Stock_price/full_history.zip`，590 MB，数据止于 2023-12-28 |
| 模型权重 | LLaMA3 两个模型的 SHA-256 全部一致；FinBERT、MiniLM、ChronoBERT 20191231–20221231 在 `hf_cache` |
| ChronoBERT 20231231、20241231 | Hugging Face 上都有，不需要授权；E4 之前下载 |
| FinBERT 预训练语料的截止年份 | 2019 年（论文 arXiv 2006.08097：10-K/10-Q 1994–2019，电话会 2004–2019，分析师报告 1995–2008）；早于选择期，所以 FinBERT 在选择期的结果不含记忆 |
| 环境变量 `SEC_USER_AGENT` | 没有配置；C3 之前需要用户加到 `/workspace/.secrets/env` |
| 2024–2026 年成分股 | 上游仓库已有这三年的文件，回放后各年衔接一致，2015–2026 共 782 只 |

## 2. 工作规则

### 2.1 仓库 `CLAUDE.md` 的规则继续有效

开工先读 `CLAUDE.md`。其中这些规则不变：

- 长任务（超过 5 分钟）一律用 `bash infra/run_bg.sh <job> <cmd...>` 启动，脚本分片写出并支持断点续跑，之后只用 `tail` 看日志。
- 删除或覆盖 `/workspace/data`、`/workspace/hf_cache`、`/workspace/qlib_data` 下的任何文件前，先向用户确认。
- 大文件不进 git；只有 `results/` 下的小表格与图，以及 `tests/fixtures/edgar/` 下的少量真实申报样本可以提交。
- 不打印、不记录、不提交密钥；检查是否存在用 `test -n "$VAR"`。
- 新依赖加到 `requirements-main.txt` 后跑 `make bootstrap`、`make lock` 并提交 lock 文件；单元测试用得到的同时加到 `requirements-dev.txt`；不在 venv-main 里安装或升级 torch。
- 每次会话结束前在 `docs/worklog.md` 顶部追加一条。
- 并行度用 `$NCPU`，内存按 94 GB 预算，网络卷不适合海量小文件。
- `tests/` 下的单元测试必须不依赖 `/workspace` 就能跑通。
- 提交信息格式 `<模块>: <做了什么>`。

`CLAUDE.md` 里的项目描述、前视偏差红线、接口文件三节是 v1 的内容，在 C1 按本文件第 5 节重写。

### 2.2 本轮新增的硬性规则

1. 不删除、不覆盖、不写入卷上任何 v1 目录。v2 的所有产物写第 5.6 节的新目录。读 v1 目录只允许两种情况：C0 的只读盘点，以及 E1 里把 v1 的价格 CSV、历史价格包和 LM 词典复制到 v2 目录。
2. 只向 `edgar-pead` 推送。不向 `main` 推送，不移动或删除标签 `v1-fnspid`，不强制推送。
3. 先代码后实验：代码阶段不启动全量下载、全量嵌入或任何正式评估；实验阶段发现问题按 8.1 节的回退规则处理。
4. 确认期（事件日在 2024-01-01 及以后）受保护：主规格写入 `docs/prereg.md` 并提交之前，不得在确认期上计算任何文本信号对漂移的结果，包括"随手看一眼"。
5. 判定门的阈值、主规格的选择规则、样本分段、标签定义都已由用户确认，不要自行修改。你认为需要改时，停下来说明理由。
6. 不做实盘下单，也不写会自动下单的代码。
7. 结果如实报告。零结果、反向结果、未通过判定门都是合格的产出；不要为了通过判定门而调整口径。

### 2.3 必须停下来问用户的情形

- C0 发现仓库或卷的状态与第 1 节不符（例如 `main` 有新提交、标签或分支已存在、v1 数据不在了）。
- 代码阶段结束（C7 验收后），进入实验阶段之前。
- 每个判定门出结果时：A、B1、B2、C。
- 冻结主规格之前（E5 末尾）。
- 任何会删除或覆盖卷上已有文件的操作，包括 v2 目录里已存在的非空产物。
- 需要付费数据、新的外部服务、修改 Pod 配置，或需要新的凭据。
- 你想偏离本文件的研究设计（不是指文件名这类实现细节）。

### 2.4 停下时怎么汇报

每次停下给出四样东西：做了什么；证据（测试结果、日志路径、关键数字和它们所在的文件）；与预期不符或你拿不准的地方；需要用户决定的具体问题。先写结论，不要让用户从过程里找结果。

### 2.5 文档与实际不符时

- 文件名、函数名、参数这类实现细节以仓库实际情况为准，在 worklog 里记一句偏差即可。
- 涉及研究设计的不符（样本、标签、对齐规则、评估方法）停下来问。
- 本文件的清单可能有遗漏。清理时以"分支上不再有只为 FNSPID 新闻服务的代码"为目标，清单是起点不是上限。

## 3. 背景与研究设计

### 3.1 要做什么

把数据源从 FNSPID 第三方新闻换成公司自己提交给 SEC 的财报新闻稿（8-K Item 2.02 的 Exhibit 99.1），研究"文本意外 → 公告后漂移"：用新闻稿文本预测公告窗口的超额收益，把样本外预测值当作"文本意外"，再检验它能否预测公告后第 2–60 个交易日的超额收益。

**三条设计原则**

1. 文本来自一手披露，归属唯一，不依赖第三方转载。
2. 时间戳由监管系统生成，并且可以交叉核对。
3. 持有期从 1 天拉长到数日至数十日，一天的对齐误差和交易成本不再决定结论。

**目标**

- 研究问题：在 S&P 500 内，财报新闻稿的文本是否含有公告后第 2–60 个交易日尚未反映的信息；控制公告窗口收益和数值盈余意外后是否仍成立；在 2024–2026 年（LLaMA3 语料截止之后）是否成立。
- 工程目标：一条只针对 EDGAR 的干净流水线，点时可复现，后续能每日增量运行。
- 不承诺收益。S&P 500 内得到零结果是现实的可能，零结果同样写成报告。

**范围**

| 做 | 不做 |
| --- | --- |
| S&P 500 时点成分股，2015–2026 | 第一轮扩大到全市场（需要新的价格源，列为后续选项） |
| 8-K Item 2.02 的财报新闻稿 | 第三方新闻、电话会纪要 |
| 公告后 2–5、2–20、2–60 日漂移 | 次日收益、隔夜窗口、盘中交易 |
| 嵌入 + Ridge 为第一版；结构化问答特征为扩展 | 微调或训练语言模型 |
| 回测与模拟盘准备 | 实盘下单 |

### 3.2 依据

参考论文是 Chen、Kelly、Xiu《Expected Returns and Large Language Models》2026 年 12 月的版本（arXiv 2612.17923v1）。它的第 4 节做的就是财报新闻稿的文本意外，本计划是用免费数据在 S&P 500 上的对应实现。

| 项目 | 论文 | 本计划 |
| --- | --- | --- |
| 文本 | EDGAR 上随 8-K 提交的 Exhibit 99.1；保留财务表格，推断前做匿名化 | 来源相同；去掉以数字为主的表格，不做匿名化，第一版只取前 512 token |
| 样本 | 2012-04 至 2025-12，约 12.1 万次公告，需匹配 I/B/E/S 与 CRSP | S&P 500，2015–2026，约 2.4 万次（估算：500 家 × 4 季 × 12 年） |
| 公告时刻 | I/B/E/S | EDGAR 受理时间（免费，偏晚不偏早） |
| 事件日规则 | 16:00 ET 前归当日，否则归下一交易日 | 相同 |
| 文本意外 | 对 420 个问答坐标做 Ridge，目标是公告窗口收益 CAR[0,1] | 第一版用嵌入做 Ridge，目标相同；问答特征是后续扩展 |
| 检验对象 | 漂移 CAR[+2,+60] | 相同，另加 +5、+20 |
| 五分位断点 | 上一日历季度全部公告的分位数 | 相同 |
| 数值意外 | 基于分析师预测的 SUE | 时间序列 SUE（companyfacts）与公告窗口收益 |
| 收益基准 | 5×5 规模–账面市值比匹配组合 | 减 SPY 同期收益；规模三分位为稳健性 |
| 按市值拆分、成本分析 | 没有 | 都做，这是本计划能补的空白 |

论文报告：到第 60 天，文本意外的高低组价差 1.84 个百分点，SUE 为 1.06；2024–2025 年文本信号仍能区分漂移。

**两条要正视的证据**

- Martineau（2022）认为大盘股的公告后漂移自 2006 年起已不存在。S&P 500 正是这个子样本。
- Wu 等（2025）用 13.8 万份新闻稿发现文本与盈余意外信息量相当、FinBERT 预测力最高，但他们预测的是公告日收益，不是之后的漂移。

**预期**：S&P 500 内的效应会明显弱于论文的全市场结果；样本只有论文的约五分之一，统计功效偏低。判定门因此按"是否值得扩大股票池"来设计，而不只是"是否显著"。

### 3.3 v1 留下的经验

- 数据源自己标注的时区可能是错的（FNSPID 的 Benzinga 时间戳标 UTC，实为 UTC−8）。时间戳一律交叉核对后再用。
- yfinance 拿不到很多退市股票的历史；批量下载要分批并限速。
- 验证年选 λ 的噪声很大，曾让某个模型某一年的 IC 从正变负。固定 λ 的结果要同时报告。
- 这台 L40S 有热降频，LLaMA3 的实际吞吐约每秒 6,500 token，是空载测试的 65% 左右。
- vLLM 脚本在 `import vllm` 之前要设 `VLLM_USE_FLASHINFER_SAMPLER=0`。
- 网络卷顺序读带宽有限，计算密集的随机读先把分片拷到容器盘。
- `models/labels.py` 在输出已存在时拒绝运行，这个做法好，新脚本沿用。

## 4. 已确认的决定（2026-12-17，用户确认）

| # | 事项 | 决定 |
| --- | --- | --- |
| 1 | 分支名与标签名 | 分支 `edgar-pead`，标签 `v1-fnspid` |
| 2 | 包名与键 | `news/` 改为 `filings/`，`news_id` 改为 `doc_id` |
| 3 | 历史价格补缺模块 | 按新方向改造后保留，改名为 `data/fill_prices_archive.py` |
| 4 | 卷上 FNSPID 数据 | 暂不删除；v2 写新目录，不覆盖 v1 |
| 5 | 判定门阈值 | 按第 6 节的值确定，不再调整 |
| 6 | 主规格 | 默认 FinBERT；全部候选在选择期测试后按事先写定的规则确定，冻结后再看确认期 |

第 7–10 项是 2026-12-25 核对文档时补定的口径，第 11 项是同日 C5 过程中补定的，同样由用户确认：

| # | 事项 | 决定 |
| --- | --- | --- |
| 7 | 双重股权公司 | 同一公司同时有多只成分股时，只留一只代表股票：GOOGL、FOXA、NWSA、UAA、DISCA、CMCSA。对应的 GOOG、FOX、NWS、UA、DISCK、CMCSK 不生成事件 |
| 8 | 季度序列的 t 值 | Fama–MacBeth 的 Newey–West 滞后取 1 期，不用 `nw_tstat` 的日频默认值 5；B1 的阈值 2 不变 |
| 9 | 判定门的口径 | 判定只控制 `car01`；B1 的"至少两个嵌入模型"与主规格用同一个漂移窗口，LLaMA3 只算一个；B2 的五分位价差用上一季度的断点（见第 6 节） |
| 10 | 确认期的价格缺口 | 接受缺口，不买数据；接入报告单列有价格的事件占比，并注明幸存者偏差 |
| 11 | 文本信号在每年第一季度的五分位断点 | 用当年模型给上年第四季度的事件重新打分，再取分位数（`<key>__prev_q4.parquet`）。其余季度直接用上一季度的分数 |

第 8 项的理由：选择期只有 16 个季度。用独立正态数据模拟，没有真实效应时 t 值超过 2 的概率，滞后 5 期是 8.3%，滞后 1 期是 4.6%。

第 10 项的背景：v1 靠历史价格包补价的股票加上 WBD，有 26 只在 2024 年后仍是成分股，约占成员日的 2.6%；其中约 7 只看起来只是改名，可能用新代码补上。

第 11 项的理由：每年换模型和 λ，分数的量级会跳，用旧模型的分数定断点会让第一季度的分组失真。当年模型只用到上一年年底之前的数据，在年初就已确定，所以没有前视。

第 6 项的理由：v1 已经表明模型之间的差异主要是噪声，在全部样本上挑"最好的"多半挑中运气。所以测试和挑选都限制在 2020–2023 年，2024 年起的样本留作一次性确认。

## 5. 目标架构

### 5.1 目录

```text
common/    __init__.py（路径、线程数）  periods.py（样本分段、ChronoBERT 版本对应，新）  limits.py（样本量下限，新）
filings/                      # 原 news/
  edgar_client.py             # 限速、User-Agent、磁盘缓存、重试
  submissions.py              # 申报历史：批量包或逐家公司接口，两种来源同一套读法
  sources/edgar8k.py          # 索引 → 下载 → 解析 → docs.parquet
  parse_exhibit.py            # HTML → 标题、叙述正文、表格字符数
  events.py                   # docs → events.parquet（事件日、合并、标记）
  align.py  filters.py  schema.py
  validate_timestamps.py      # UTC 与美东时间交叉核对、事件日校验
  ingest_report.py            # 接入报告与判定门 A
configs/   event_rules.yaml（预告与正式稿的规则，E2 定稿）
data/      seed_v2.py（新，E1 复制 v1 的三样东西）  cik_map.py + cik_overrides.yaml（新）  sue.py（新）  fill_prices_archive.py（改名）  其余保留
text/      embed.py  embed_all.py（新）  pooling.py  batching.py  bow_baseline.py
models/    labels.py  aggregate.py  ridge_suffstats.py  pca_export.py  leak_check.py（新，泄漏断言）  run_downstream.sh（实验阶段的分段编排）
analysis/  event_study.py（新）  selection.py（新，选择期与 B1）  prereg.py（新，预注册与确认期锁）  confirm.py（新，确认期与 B2）
           backtest.py（新，组合回测与判定门 C）  robustness.py（新）  longshort.py  dm_test.py  baseline_report.py  incremental_test.py
qlib_ext/  本轮不改
infra/     e2e_small.py（新，小样本端到端）  run_manifest.py（新，E0 的运行清单）  backup.sh  run_bg.sh  make_dev_sample.py 等
docs/      plan.md（本文件）  worklog.md  prereg.md（E5 生成）
tests/synthetic.py            # 测试共用的合成收益与事件（新）
tests/fixtures/edgar/         # 提交进仓库的真实申报样本
```

### 5.2 接口文件

| # | 文件 | 键 | 主要列 |
| --- | --- | --- | --- |
| 0 | `docs.parquet` | `doc_id` = `<受理号>:<附件类型>` | ticker、cik、accession、form、items、exhibit_type、`ts_utc`（受理时间）、title、body、body_chars、table_chars、url、is_main |
| 1 | `events.parquet` | `event_id` = `<ticker>:<day0>` | doc_id、`ts_et`、`day0`、timing（盘前 / 盘中 / 盘后）、fiscal_period_end、is_amendment、is_prelim、late_filing、in_sp500 |
| 2 | 嵌入分片 | `doc_id` | float16 定长列表，沿用 v1 的分片格式 |
| 3 | `pred_dir/<model>__<text_type>.parquet` | `(datetime = day0, instrument)` | score（文本意外：主目标、验证年选 λ）；另有 score_fixed、score_car_m1_p1、score_car_m1_p1_fixed |

- `ticker` 是 `day0` 当天的成分股代码。同一公司同时有多只成分股时填代表股票（第 4 节第 7 项），所以一份申报只对应一个 ticker，`doc_id` 不会重复。
- 每个预测文件旁边有 `<key>__prev_q4.parquet`（同样的列）：用测试年 Y 的模型给 Y−1 年第四季度事件打的分，只用来算 Y 年第一季度的分组断点（原因见附录 F）。
- `docs.parquet` 按 `doc_id` 排序，行组大小等于嵌入分片大小。v1 的 `text/embed.py` 按行号切片，依赖这一点。
- `paths.yaml` 仍按 `{dataset}` 分目录，`dataset: edgar8k`。
- 改表结构要同步更新 `filings/schema.py`、`tests/test_interfaces.py`、`CLAUDE.md` 的接口一节和所有读写方。

### 5.3 标签

相对事件日 d0，收盘到收盘，用含分红的 `$adj_close`，减 SPY 同期收益。

| 标签 | 窗口 | Qlib 表达式（未减 SPY） | 用途 |
| --- | --- | --- | --- |
| `car01` | d0−1 收盘 → d0+1 收盘 | `Ref($adj_close,-1)/Ref($adj_close,1)-1` | 文本意外的训练目标；动量基线 |
| `drift_2_H`，H = 5、20、60 | d0+1 收盘 → d0+H 收盘 | `Ref($adj_close,-H)/Ref($adj_close,-1)-1` | 检验目标 |
| `car_m1_p1` | d0−2 收盘 → d0+1 收盘 | `Ref($adj_close,-1)/Ref($adj_close,2)-1` | 稳健性：8-K 晚于新闻稿提交的情形 |
| `pre_20_2` | d0−21 收盘 → d0−2 收盘 | `Ref($adj_close,2)/Ref($adj_close,21)-1` | 安慰剂：文本意外不应预测公告前收益 |

Qlib 里 `Ref(x, N)` 的 N 为正表示过去、为负表示未来。表达式写完后用手写价格序列的单元测试逐个核对窗口端点，不要只凭这张表。SPY 不在成分股里，要单独取它的同一表达式再按日期相减。

### 5.4 样本分段

| 分段 | 事件日范围 | 用途 |
| --- | --- | --- |
| 训练与验证 | 2015 年起，逐年扩展 | 拟合 Ridge、选 λ |
| 选择期 | 2020-01-01 至 2023-12-31 | 所有模型和规格都可以测，用来确定主规格 |
| 确认期 | 2024-01-01 起 | 主规格冻结后只评估一次；约 5,500 个事件、11 个季度（估算） |

样本末端按价格下载日截断：`drift_2_60` 需要公告后 61 个交易日的价格。

### 5.5 前视偏差红线（写入新的 `CLAUDE.md`，改动相关代码时逐条自查）

- 事件日只由受理时间决定：美东 16:00 前且为交易日归当日，否则归下一交易日。不用价格反应反推更早的事件日。
- 用 `acceptanceDateTime`，不用 `filingDate`；17:30 之后提交的申报，申报日会记到下一个工作日。
- 建仓最早在 d0+1 收盘，漂移从 d0+2 起算。
- 训练只用标签窗口在验证期开始之前结束的事件；跨年边界的事件剔除。
- PCA、TF-IDF 词表、标准化只在训练期拟合；λ 只在验证年选；测试年只评估一次。
- 文本解析只用该申报自身的内容，不引用之后的修订稿（8-K/A）。
- 数值 SUE 的 EPS 取自之后提交的 10-Q，数值在新闻稿里已公开，但来源晚于公告；它只作对照，不进入可交易信号。
- 组合回测的分组断点必须点时可得（见 C6）。
- 主规格写入 `docs/prereg.md` 并提交之前，不得在确认期上计算任何文本信号对漂移的结果。
- 嵌入缓存以 `doc_id` 为键，不以 (ticker, date) 为键。
- 不覆盖、不删除卷上的 v1 目录。

### 5.6 卷上路径：v1 保持原样，v2 写新目录

"暂不删除"同时意味着不覆盖。v1 的价格、Qlib、标签、市值如果在原地延长到 2026 年，v1 的结果就无法在卷上重现。

| 用途 | v1 路径（不要碰） | v2 路径 |
| --- | --- | --- |
| 文档与中间产物 | `/workspace/data/fnspid/` | `/workspace/data/edgar8k/` |
| EDGAR 原始缓存 | 无 | `/workspace/data/raw/edgar/` |
| 价格 CSV | `/workspace/data/prices` | `/workspace/data/prices_v2` |
| Qlib 数据 | `/workspace/qlib_data/us_sp500` | `/workspace/qlib_data/us_sp500_v2` |
| 标签 | `/workspace/data/labels/labels_sp500.parquet` | `/workspace/data/labels_v2/labels_events_sp500.parquet` |
| 数值 SUE | 无 | `/workspace/data/labels_v2/sue.parquet` |
| 市值 | `/workspace/data/market_cap/` | `/workspace/data/market_cap_v2/` |
| companyfacts 缓存 | `/workspace/data/raw/sec` | `/workspace/data/raw/sec_v2` |
| 成分股表 | `/workspace/data/raw/universe` | `/workspace/data/raw/universe_v2` |
| 历史价格包 | FNSPID 原始目录内（C0 定位） | 复制到 `/workspace/data/raw/price_archive/` |
| LM 词典 | `/workspace/data/raw/lm/` | `/workspace/data/raw/lm_v2/` |
| 开发样本 | `/workspace/data/dev_sample*` | `/workspace/data/dev_sample_edgar*` |
| 小样本端到端测试 | 无 | `/workspace/data/edgar8k_e2e/` |

- 新分支的 `paths.yaml`、`Makefile`、`configs/`、`infra/` 和代码里都不出现 v1 路径，并有一个测试保证这一点。
- 环境变量 `DATASET` 只接受以 `edgar` 开头的名字，不能用它指回 v1 目录。
- v2 新增约 15–20 GB（估算，主要是 EDGAR 原始缓存）。卷是 250 GB。
- v1 数据的删除留到全部工作结束后由用户决定。前提是 `/workspace/backup/` 的三个压缩包已拷到卷外并通过 SHA256 校验（卷上的三个包 2026-12-25 校验通过；v1 的 worklog 提到 Mac 的 `~/llm-news-alpha-backup/` 有一份，删除前要再核对），并且历史价格包已在独立目录里。

## 6. 判定门（阈值已确认，不要调整）

### 判定门 A：数据质量（E2 之后）

- 事件数达到应有公司-季度数的 90% 以上（双重股权公司按一家算）；
- 时间交叉核对的 200 份申报全部一致；
- 在 [−1, +1] 三天里，绝对超额收益的峰值落在 d0 的比例不低于 65%（随机为 33%）；
- 97% 以上的事件有不少于 500 字符的叙述正文和标题。

任一条不过，先查原因并修复，不进入 E4。

另外报告一项不设阈值的数字：选择期和确认期各有多少比例的事件有完整价格，缺价格的公司列名单。

### 判定门 B：信号（E5、E6）

- **B1，选择期，全部候选**：
  - 至少两个嵌入模型在控制 `car01` 后对漂移的 Fama–MacBeth 系数为正；
  - 主规格的 t 值不低于 2。
  - 不满足则判定门 B 不通过，并且不动用确认期，把它留给之后的新想法。
  - 口径：系数来自只控制 `car01` 的回归，加 SUE 的结果另列、不参与判定；t 值用滞后 1 期的 Newey–West；"至少两个嵌入模型"看主规格所用的漂移窗口，嵌入模型指 FinBERT、MiniLM、ChronoBERT、LLaMA3 四个，LLaMA3 以 PCA-256 版本为准。
- **B2，确认期，只看主规格**：
  - 系数为正；
  - 带季度固定效应、按事件日聚类的混合回归 t 值不低于 1.65（单侧 5%）；
  - 五分位高低组的漂移价差不低于 0.5 个百分点。
  - 口径：回归只控制 `car01`；五分位断点用上一日历季度全部事件的分位数，第一季度按第 4 节第 11 项重新打分。

确认期只有约 11 个季度，按季度的 Fama–MacBeth 功效太低，所以 B2 用事件层面的混合回归。

| 结果 | 去向 |
| --- | --- |
| B1、B2 都通过 | E7 组合回测 |
| B2 符号为正但不显著 | 记为"未定"；由用户决定是否扩大样本（9.1 节的 6e、6f）后重新确认 |
| B1 不通过或 B2 为负，但文本意外能解释 `car01`，且漂移只在较小市值组出现 | 由用户决定是否投入价格数据扩大股票池（6e） |
| 各处都平 | 写零结果报告；由用户决定是否做 6d 或转向 10-K/10-Q 文本变化 |

### 判定门 C：组合（E7 之后）

持有期 H 为 20 或 60 的等权组合在 2020–2026 年扣 10 bps 后夏普高于 0.5，2024–2026 年为正，并且对 `car01` 组合的 alpha 的 t 值高于 2。通过才考虑 Qlib 融合与模拟盘（9.2 节）。

## 7. 第一部分：代码阶段（C0–C7）

**这一阶段允许做的**：改代码、写测试、跑单元测试；从 EDGAR 抓取少量申报做测试夹具和开发样本（合计不超过约 300 份）；用 `--tickers`、`--limit` 这类参数做几分钟内的试跑，输出到 `/tmp` 或 `edgar8k_e2e`。

**这一阶段不做的**：全量下载价格或申报；全量嵌入；任何正式的评估或回测；读写 v1 目录（C0 的只读盘点除外）。

每个步骤结束：测试通过，提交并推送，worklog 记一条。步骤之间入口脚本可以暂时不可用，但每次提交都要保证 `import` 成功、`make test` 通过、`make help` 里没有失效的目标。

### C0：开工盘点与建分支

1. 仓库状态：`cd /workspace/repo && git fetch --all --tags && git status && git log -1 --oneline`。预期在 `main`、工作区干净、提交为 `dbef1f2`。不符就停下汇报。
2. 环境：`make check-env`；在 `main` 上跑一次 `make test` 记下基线（v1 记录是 55 个测试通过）。
3. 卷的只读盘点，结果写进 worklog：
   - v1 目录是否存在及体积（`du -sh` 只到一两层，目录大时用 `run_bg.sh`）；
   - 历史价格包的位置；
   - `hf_cache` 里有哪些模型；
   - 卷的已用量（`df` 显示的是整个集群，以 RunPod 控制台为准，请用户看一眼）。
4. 核对第 1 节表里其余几项：`SEC_USER_AGENT`、ChronoBERT 各年度版本、FinBERT 语料截止年份。
5. 盘点结果的处理：

   | 情况 | 处理 |
   | --- | --- |
   | v1 数据、价格包、模型权重都在 | 继续 |
   | 卷是空的或 v1 数据不在 | 停下汇报。E1 需要改成从头下载价格，价格包要从 Hugging Face 的 FNSPID 数据集重新取，模型权重要重新下载 |
   | 只缺个别模型权重 | 继续，记入 E4 的准备事项 |

6. 建标签和分支：

   ```bash
   git checkout main && git pull
   git tag -a v1-fnspid -m "v1: FNSPID 新闻复现的最终状态" && git push origin v1-fnspid
   git checkout -b edgar-pead && git push -u origin edgar-pead
   git ls-remote --heads --tags origin    # 核对
   ```

7. 把本文件提交为 `docs/plan.md`。

- 验收：远端有标签和分支；worklog 里有盘点记录；`main` 未改动。

### C1：清理、改名、配置

按附录 A 的清单做。建议顺序：

1. 删除 FNSPID 专用和 v1 专用的模块、脚本、测试、结果。
2. `git mv news filings`，修正所有 import。
3. 重写 `filings/schema.py`：`DOCS`、`EVENTS`、`PRED` 三张表（5.2 节），保留 `check_schema`。
4. `filings/align.py` 精简到 16:00 规则、`to_et`、`next_trading_days`。
5. `paths.yaml` 与 `common/__init__.py`：`dataset: edgar8k`，全部换成 5.6 节的 v2 路径，新增 `raw.price_archive`、`raw.edgar`。
6. `data/fill_prices_fnspid.py` 改名为 `data/fill_prices_archive.py`，测试同步改名：
   - 价格包路径读 `raw.price_archive`；
   - 成分股全集文件名和日期范围读配置；
   - 数据来源在文档字符串和 `_meta/sources.json` 里照实写明是 FNSPID 附带的历史价格包；
   - 价格包止于 2023-12-28，2024–2026 年退市而 yfinance 拿不到的股票单独列入缺口名单。
7. `Makefile` 删除 FNSPID 与 v1 的目标，以及所有写死 v1 路径或依赖待重写模块的目标（含 `universe`、`prices`、`qlib-dump`、`labels`、`backup` 等）。新目标在对应步骤里加，不提前占位。
   - `infra/make_dev_sample.py`、`infra/backup.sh`、`models/run_downstream.sh` 在重写之前直接退出，防止误删或误读 v1 数据。
8. `CLAUDE.md`：项目描述、前视偏差红线（5.5 节）、接口文件（5.2 节）三节重写；环境、资源约束、规则 1–6 保留，规则 1 里的 `news_id` 改成 `doc_id`，规则 3 允许提交 `tests/fixtures/edgar/`。
9. `README.md` 换成分支说明：这是 v2 开发分支，v1 的研究报告见标签 `v1-fnspid`。
10. `docs/worklog.md` 新开，第一条说明 v1 的记录在标签里。

将在后续步骤重写的模块（`labels`、`aggregate`、`ridge_suffstats`、`embed`、`bow_baseline`、`pca_export`、`longshort`、`dm_test`），这一步只做保持 import 和测试通过所必需的机械改动，不要改一半。

- 验收：
  - `grep -ri fnspid` 在分支上只剩这些：`data/fill_prices_archive.py` 及其测试里对数据来源的说明；指向标签 `v1-fnspid` 的文字（README、`CLAUDE.md`、worklog）；检查 v1 路径的测试；`docs/plan.md`；`infra/make_dev_sample.py`（C3 重写）；`results/prices/` 的旧报告（E1 重新生成）；
  - `make test` 通过；`make help` 里没有失效目标；`import filings, text, models, analysis, data` 成功；
  - 新增测试：`paths.yaml`、`Makefile`、`configs/`、`infra/` 和代码里没有任何 v1 目录；测试不读 v1 的 `dev_sample`；
  - `main`、标签和卷上的 v1 目录未被改动。
- 清理单独成一组提交，不与新功能混在一起。

### C2：数据底座的代码

1. `data/build_universe.py`：
   - 从同一来源（`data/universe_src/SOURCE.md` 记录的仓库）补 2024–2026 年的文件，重新固定一个覆盖到 2026 年底的提交，更新 `SOURCE.md`；
   - `START/END` 改为 2015–2026 并可配置；输出文件名去掉年份后缀。
2. `data/download_prices.py`：`END` 改为下载日；增加"整段重下在市股票"的选项，保证复权基准一致；输出到 `prices_v2`。
3. `data/market_cap.py`：路径改为 v2；companyfacts 缓存目录改为 `sec_v2`；SEC 请求改用 C3 的共享客户端（先留接口，C3 完成后接上）。
4. `data/cik_map.py` 与 `data/cik_overrides.yaml`：
   - 映射顺序：SEC 现用代码表 → `data/ticker_aliases.yaml` → 手工维护的 `cik_overrides.yaml`；
   - 每条手工映射记录 ticker、CIK、公司名、依据、日期；
   - 校验函数：该 CIK 的申报日期覆盖成分股区间，公司名称相符；
   - 输出覆盖率报告，列出未映射名单；
   - 代表股票的清单（第 4 节第 7 项）写成配置，并检查没有遗漏其他同一 CIK 同时在池的股票。
   - 背景：v1 的 716 只成分股里 631 只有价格、555 只有 CIK，约 76 只有价格却没有 CIK，多为退市或改名的公司。实际的手工查找放在 E1。
5. `configs/baseline_alpha158.yaml`：数据目录改为 v2，测试期延到 2026 年。
6. `Makefile` 加 `universe`、`prices`、`prices-fill`、`qlib-dump`、`market-cap`、`cik-map`、`qlib-baseline`。

- 测试：成分股连续性测试延到 2026；CIK 映射（别名、覆盖、冲突、校验）；价格补缺模块改名后的原有测试；价格下载的整理函数。
- 试跑：`--tickers AAPL,BRK.B,SPY --out /tmp/...` 这种小范围。

### C3：EDGAR 接入的代码

接口细节见附录 C。

1. `filings/edgar_client.py`：User-Agent 从 `SEC_USER_AGENT` 读取，缺失时报错并说明格式，不设默认值；不超过每秒 8 次请求；原始响应落盘缓存到 `raw.edgar`；失败重试带退避；断点续跑。
2. 索引：读 `submissions.zip`（不解压到卷上，直接从压缩包读），筛出映射内的 CIK，取 2015 年至今、`items` 含 2.02 的 8-K，写 `filings_index.parquet`（accession、form、items、受理时间 UTC、filing_date、report_date）。
3. 下载：每份申报取目录的 `index.json` 和 EX-99 类附件，只要 HTML。
4. 附件选择：优先 EX-99.1，其次 EX-99、EX-99.01；同一申报有多个 EX-99 时取序号最小的为主文档，其余保留并标记。同一申报内同类型附件重复时，`doc_id` 末尾加序号。
5. `filings/parse_exhibit.py`：
   - 提取标题；
   - 去掉以数字为主的表格，保留排版用的表格；
   - 按小标题切掉前瞻性声明与公司简介；
   - 输出叙述正文、正文字符数、被去掉的表格字符数。
   - HTML 解析库是新依赖，按 `CLAUDE.md` 的规则加入并锁版本，同时加到 `requirements-dev.txt`（venv-main 里已有 lxml 和 beautifulsoup4，但只是间接依赖，没有声明）。
6. `filings/sources/edgar8k.py`：把 2–5 串起来产出 `docs.parquet`。
7. `filings/events.py`：
   - 事件日规则（5.5 节）；盘前 / 盘中 / 盘后分类；
   - 同一公司 3 个交易日内的多份 2.02 合并取最早；正式业绩稿不并进更早的非正式稿（E2 定稿，附录 F）；
   - 8-K/A 只标记，不入主样本；
   - 用 companyfacts 的财期把事件对到财季；同一财季多份时区分业绩预告与正式稿。先实现一个可配置的基线规则，在开发样本上抽查后定稿。这条规则必须在看任何收益之前定下来。
   - `in_sp500` 按 `day0` 判断。
8. `filings/validate_timestamps.py`：
   - 抽 200 份申报（按年份和冬夏令时分层），比较 JSON 的 UTC 受理时间与申报索引页的美东时间，差值必须恰好等于时区偏移；
   - 事件日校验：[−1, +1] 三天里绝对超额收益和成交量的峰值落在 d0 的比例；峰值系统性落在 −1 的公司标记 `late_filing`。
9. 接入报告生成器，写 `results/edgar/ingest_report.md`：过滤漏斗、按年覆盖率（事件数 ÷ 成分股公司-季度数）、有价格的事件占比与缺价格名单（注明幸存者偏差）、时刻分布、解析质量、校验结果。
10. 夹具与开发样本：
    - 挑 8–10 份真实申报提交到 `tests/fixtures/edgar/`，覆盖多附件、表格密集、盘前、盘后、修订稿、只有 PDF 这些情形。EDGAR 的公开申报内容可以自由再利用。
    - 另取一份分层的开发样本（不超过约 300 份）写到 `dev_sample_edgar`，用来打磨解析规则。`infra/make_dev_sample.py` 改为产出它。
11. `Makefile` 加 `edgar-index`、`edgar-download`、`edgar-parse`、`events`、`ts-check`、`ingest-report`。

- 测试：解析（标题、数字表格剔除、前瞻性声明切除、空正文）；附件选择（EX-99.1 缺失、多个 EX-99、只有 PDF）；事件日（15:59 与 16:00 的边界、盘前、周末、节假日、冬夏令时切换日）；事件合并（3 日内多份、8-K/A、预告与正式稿）；客户端的限速与缓存（用假的传输层，不联网）。

### C4：标签与事件研究的代码

1. `models/labels.py` 按 5.3 节重写：对所有股票-日算出各标签，原始值与减 SPY 后的值都保留；输出到 v2 的标签路径；沿用"输出已存在就拒绝运行"。
2. `data/sue.py`：时间序列 SUE。
   - 用 companyfacts 的稀释 EPS，缺失时退到基本 EPS；
   - 每个财期取最早申报的值，尽量接近当时公布的数字；
   - 第四季度用全年减前三季得到；
   - SUE = 同比 EPS 变化 ÷ 过去 8 期同比变化的标准差；
   - 拆股用已有的拆股事件表处理；缺失不强行补。
3. `analysis/event_study.py`：
   - 按信号分五组，断点用上一日历季度全部事件的分位数（文本信号的第一季度按第 4 节第 11 项重新打分），画 −5 到 +60 日的累计超额收益路径；季度内分组作为稳健性；
   - 按季度的 Fama–MacBeth 回归，t 值用仓库已有的 `nw_tstat`，滞后显式传 1；
   - 带季度固定效应、按事件日聚类的混合回归（`statsmodels` 已在 `requirements-main.txt`，还要加到 `requirements-dev.txt`）；按月聚类作为稳健性；
   - 信号在季度内转成分位排名后进回归；另加一行稳健性：用上一季度的均值和标准差做标准化；
   - 拆分：按年份、按盘前 / 盘后、按 S&P 500 内市值三分位；
   - `--period selection|confirmation|full`：文本信号默认且只能用 `selection`；`confirmation` 需要通过确认期锁（C5）；`full` 只对不含文本的基线信号开放。
4. `Makefile` 加 `labels`、`sue`、`baselines`。

- 测试：标签在手写价格序列上逐个核对窗口端点；SUE 的季度推导和拆股；事件研究在合成数据上能还原已知系数；`--period` 的三种限制。

### C5：文本意外的代码

1. `text/embed.py`：
   - 键改为 `doc_id`，输入读 `docs.parquet`；
   - 文本类型改为 `head`（标题 + 换行 + 叙述正文，截到 512 token；MiniLM 为 256）和 `full`（完整叙述正文分块取均值，本轮只实现不必运行）；删除 `title`、`summary`；
   - ChronoBERT 按年滚动：测试年 Y 用知识截止 (Y−1) 年底的版本，嵌入 2015 至 Y 年的全部文档；测试年 2026 沿用 20241231 版。把这个对应关系写成一个函数并加测试。
2. `text/bow_baseline.py`：键和文本类型同步；TF-IDF 的词表与 idf 只在 2015–2018 年的文本上拟合。
3. `models/aggregate.py`：事件的嵌入取其主文档的嵌入；输出按年分片，`datetime` 为 `day0`；去掉 `--cutoff`。
4. `models/ridge_suffstats.py`（求解器 `suffstats`、`ridge_path` 不动）：
   - 训练目标 `car01`，另出 `car_m1_p1` 作稳健性；目标缺失的行按目标各自剔除，不要沿用 v1 把缺失标签置 0 的做法；
   - 扩展窗口：测试年 Y 用 2015 至 Y−2 年训练、Y−1 年验证，测试年 2020–2026；
   - 剔除标签窗口跨过年份边界的训练和验证事件；
   - 选 λ 的 IC 改为按月分组，事件太少的月份跳过；
   - 固定相对 λ（v1 用的是 10）的结果总是同时产出；
   - 输出 `pred_dir/<model>__<text_type>.parquet` 与 `results/edgar/ridge/<key>.json`。
5. `models/pca_export.py`：LLaMA3 用 2015–2018 年事件拟合的 PCA-256；全维作敏感性。768 维以内的模型用全维。
6. 选择期评估与预注册工具（放在 `analysis/` 下）：
   - 候选：模型 {FinBERT、MiniLM、ChronoBERT、LLaMA3 PCA-256、LLaMA3 全维、TF-IDF、LM 词典} × 漂移窗口 {20、60}；所有候选都用验证年选的 λ，固定 λ 只作敏感性，不算候选；
   - 每个候选在选择期算四样：对已实现 `car01` 的解释力（链路检查，应明显为正）；单独对漂移；控制 `car01` 后对漂移（判定用，另列加控 SUE 的结果作参考）；对 `pre_20_2` 的安慰剂检验；
   - 主规格选择规则写成代码：默认是 FinBERT、`head`、`drift_2_60`、控制 `car01`；只有另一个候选在选择期控制 `car01` 后的 Fama–MacBeth t 值比默认高出 0.5 以上才替换，漂移窗口同理；
   - 生成 `docs/prereg.md` 草稿（附录 D 的模板）；
   - 确认期锁：`docs/prereg.md` 不存在、未提交或工作区有改动时，确认期入口拒绝运行；运行时把 `docs/prereg.md` 的提交哈希写进输出，并在它的"确认期动用记录"追加一行。追加之后文件处于未提交状态，锁会拒绝下一次运行，所以每次动用后先提交记录，再做下一次。
7. `Makefile` 加 `embed-all`、`bow`、`aggregate`、`ridge-all`、`selection`、`confirm`。

- 测试：窗口划分不重叠、跨边界事件被剔除；按月分组选 λ；ChronoBERT 版本对应；主规格选择规则（默认保留、达到阈值才替换）；确认期锁（无文件、未提交、有改动三种情况都拒绝）。

### C6：组合回测的代码

1. `analysis/longshort.py` 保留 `quintile_weights`、`ewct`、`portfolio_series`、`summarize`，删除 v1 的报表函数，新增事件持有：
   - 每天的可持有集合是 d0+2 到 d0+H 之间的事件，H 取 5、20、60；
   - **分组断点必须点时可得**：用上一个日历季度全部事件的文本意外分位数做断点，第一季度按第 4 节第 11 项重新打分；稳健性用当日可持有集合内的排名。计划 v2.1 原文写的是"同一季度内排名"，那样早公告的公司会用到晚公告公司的信息，回测里不能这样做；
   - 做多最高组、做空最低组；等权与市值加权；
   - 收益按收盘到收盘的日收益结算，在 d0+1 收盘建仓。
2. 成本：每 100% 换手 10 bps，另报 0、5、20 bps；报告换手、毛夏普、净夏普、分年表现、最大回撤；选择期与确认期分开列。
3. 对照组合：按 `car01` 排序、按 SUE 排序的同构组合；文本组合对它们和市场的回归 alpha。
4. 稳健性运行器：剔除 `late_filing`；盘前与盘后分开；市值三分位；目标换成 `car_m1_p1`；固定 λ；ChronoBERT 对 LLaMA3；季度内打乱文本意外的安慰剂。
5. 回测入口同样受确认期锁约束。
6. `Makefile` 加 `backtest`、`robustness`。

- 测试：建仓滞后两天、持有 H 天后退出；断点只用上一季度的数据；换手与成本的计算；对照组合与主组合同构。

### C7：编排、小样本端到端与代码阶段验收

1. `models/run_downstream.sh` 重写为新流水线的编排脚本；每个实验步骤（第 8 节的 E1–E7）对应一个或一组 `make` 目标，长任务走 `run_bg.sh`。
2. `make e2e-small`：20 只股票、2 年，数据集名 `edgar8k_e2e`，从索引到事件研究和回测全流程，10 分钟内跑完，嵌入用 MiniLM 即可。它验证的是链路，不是结果，产出不进 `results/`。
3. 重跑一致性：同一缓存上两次运行产出逐字节相同的 `docs.parquet` 与 `events.parquet`。
4. 泄漏检查做成断言：任何事件的特征只来自受理时间不晚于其事件日 16:00 的文档。
5. `infra/backup.sh` 的备份清单改为 v2 产物。
6. 更新 `README.md` 的复现命令序列。

- 代码阶段的验收：
  - `make test` 全部通过；
  - `make e2e-small` 通过，重跑一致；
  - `make help` 的目标与第 8 节的步骤一一对应；
  - worklog 写明各模块的状态和已知问题。
- **停下来向用户汇报，得到确认后再进入实验阶段。**

## 8. 第二部分：实验阶段（E0–E8）

### 8.1 总览与规则

| 步骤 | 内容 | GPU | 时长（估算） | 结束时 |
| --- | --- | --- | --- | --- |
| E0 | 实验前检查与运行清单 | 否 | 10 分钟 | 继续 |
| E1 | 数据底座：成分股、价格、Qlib、市值、CIK、Alpha158 基线 | 否 | 2–4 小时 | 汇报覆盖率与手工映射清单，继续 |
| E2 | EDGAR 全量接入、事件表、时间戳校验 | 否 | 3–4 小时 | **判定门 A，停下** |
| E3 | 标签、SUE、无文本基线 | 否 | 1 小时以内 | 汇报基线结果，继续 |
| E4 | 全部嵌入 | **是** | 1–3 小时 | 继续 |
| E5 | 词袋基线、聚合、Ridge、选择期评估 | 否 | 约 1 小时 | **判定门 B1 与主规格冻结，停下** |
| E6 | 确认期评估 | 否 | 几分钟 | **判定门 B2，停下** |
| E7 | 组合回测与稳健性 | 否 | 1–2 小时 | **判定门 C，停下** |
| E8 | 收尾 | 否 | 30 分钟 | 结束汇报 |

- GPU 只在 E4 使用。E4 必须排在判定门 A 之后：解析规则如果在 E2 被修改，文档会变，之前的嵌入就作废了。
- 每一步开始前确认工作区干净并记录提交哈希；产出的元数据里写入提交哈希和随机种子。
- 每一步的小表格与图进 `results/edgar/` 并提交；大文件留在卷上。
- 命令：每一步的 `make` 目标在 `make help` 里都标了步骤编号。中间不需要人判断的几个目标可以用 `make stage STAGE=<段>` 在后台依次跑，各段的内容和停下的位置写在 `models/run_downstream.sh` 开头。E6、E7 每个命令都动用确认期，只能逐个运行。
- **回退规则**：实验中发现代码问题，回到代码修复并补一个能复现该问题的测试，提交后从受影响的最早一步重跑，worklog 里写明重跑了哪些步骤和原因。在看到结果之后改动评估代码要格外谨慎：只修错误，不改口径；拿不准就停下来问。
- 已经存在的 v2 产物不要直接覆盖。脚本应当拒绝或断点续跑；确实需要重建时先问用户。

### E0：实验前检查

- 在 `edgar-pead` 上，工作区干净，`make test` 通过，`make check-env` 正常。
- 卷的剩余空间足够（新增约 15–20 GB，估算）。
- `make run-manifest` 写 `results/edgar/run_manifest.json`：提交哈希、开始时间、依赖版本、各模型的版本号。

### E1：数据底座（不需要 GPU）

1. `make seed-v2`：把历史价格包复制到 `/workspace/data/raw/price_archive/`，把 LM 词典复制到 `/workspace/data/raw/lm_v2/`，并完成第 3 步的第一项。它只读 v1 目录，目标已存在时退出：

   ```bash
   make seed-v2 ARCHIVE=/workspace/data/raw/fnspid/Stock_price/full_history.zip LM=/workspace/data/raw/lm/LM.csv PRICES=/workspace/data/prices
   ```

2. `make universe`：生成 2015–2026 的时点成分股与 Qlib 的 instruments 文件。
3. 价格：
   - （已由 `make seed-v2` 完成）把 v1 的价格 CSV 复制到 `prices_v2` 作为起点（v1 目录只读）；来源是历史价格包的 79 只不复制，由 `make prices-fill` 重新生成：v1 只保留离开成分股后 10 天的价格，`drift_2_60` 需要 61 个交易日；
   - `make prices`：在市股票整段重下，逐只核对后替换（会覆盖 `prices_v2` 里的已有文件，运行前先问用户）；
   - 用 `_meta/failed.csv` 找出其实只是改名的代码（例如 UTX → RTX），逐条查证后补进 `ticker_aliases.yaml`，再跑一次；
   - 核对价格归属：与历史价格包比日收益，看价格的起点，看覆盖率报告里“日成交额过低”的名单。查明旧文件属于别的公司时，写对别名后用 `python -m data.download_prices --refresh --tickers <代码> --replace` 替换；
   - `make prices-fill`：yfinance 拿不到的用历史价格包补。
4. `make qlib-dump`：重建 Qlib 数据与交易日历，含 SPY。
5. `make cik-map`：生成映射与覆盖率报告；对未映射且有价格的成分股逐个查 EDGAR 补进 `cik_overrides.yaml`，每条通过校验函数。报告列出的"CIK 在区间内变化过的代码"逐只核对价格归属，补进 `price_valid_from.yaml`。
6. `make market-cap`：companyfacts 重新拉取到 `sec_v2`，重算市值（读第 5 步的映射）。然后 `make data-coverage`：逐年的价格与市值覆盖率，分母是成分股-交易日。
7. `make qlib-baseline`：Alpha158 + LightGBM 基线在延长后的样本上重跑并冻结；`python -m analysis.baseline_report` 写报告和分年 IC。

- 验收：
  - 2015–2026 的价格与市值覆盖率报告，含 2024–2026 年退市股票的缺口名单；
  - 有价格的成分股区间 98% 以上有 CIK，未映射的列名单；
  - 基线在 2020–2023 年的 IC 与 v1 的差异有记录（价格重新下载后复权基准不同，小差异是正常的）。
- 汇报：覆盖率数字、新增的手工映射清单（请用户过目，不阻塞后续步骤）。

### E2：EDGAR 全量接入（不需要 GPU）

1. `make edgar-index`：下载 `submissions.zip`，生成申报索引。
2. `make edgar-download`：约 2.4 万份申报、5 万次请求、2 小时左右（估算），后台运行。
3. `make edgar-parse`：生成 `docs.parquet`。
4. 抽 100 份解析结果人工核对（标题是否正确、正文是否混入表格、前瞻性声明是否切掉），问题比例写进报告。
5. `make events`：生成 `events.parquet`。业绩预告与正式稿的区分规则在这一步定稿并提交，之后不再改。
6. `make ts-check`：两项时间戳校验。它产出的 `late_filers.csv` 有变化时，重跑一次 `make events`（会覆盖本步刚生成的 `events.parquet`，先问用户）。
7. `make ingest-report`。

- **判定门 A**（第 6 节）。把四项指标和接入报告交给用户，停下。
- 不通过时：定位原因（映射缺口、附件选择、解析、时区），按回退规则修复后重跑，再次汇报。

### E3：标签与无文本基线（不需要 GPU）

1. `make labels`、`make sue`。
2. `make baselines`：`car01`、SUE、公告前收益三个信号的事件研究，全样本（这些信号不涉及模型选择，可以包含确认期）。
3. 拆分：按年份、按盘前 / 盘后、按市值三分位。

- 产出：基线表与累计超额收益路径图，进 `results/edgar/baselines/`。
- 这一步不设通过门槛。它回答"S&P 500 内，公告窗口收益或 SUE 之后还有没有漂移"，并决定 E5 的对照组。
- 汇报基线结果后继续。

### E4：全部嵌入（需要 GPU，集中一次跑完）

1. 准备：`make fetch-models` 下载 `hf_cache` 里还缺的模型权重（已知缺 ChronoBERT 20231231、20241231）；用 1,000 篇试跑一次，记录吞吐和显存。
2. `make embed-all`，后台运行，顺序是由小到大：
   - MiniLM、FinBERT；
   - ChronoBERT 六个年度版本（20191231 至 20241231），每个版本嵌入 2015 年至其对应测试年的文档；
   - LLaMA3-8B。
   - 文本类型都是 `head`。
3. 时长估算：约 2.4 万篇、每篇前 512 token，LLaMA3 按每秒约 6,500 token 计算不到 1 小时，其余模型更快。
4. 检查：每个模型的嵌入条数等于文档数；分片的 `_meta.json` 记录模型提交号；抽几篇看最近邻是否语义相近。

- 可选：GPU 空闲时顺带产出 `full` 文本类型的嵌入（LLaMA3 约 3 小时，估算）。只产出不评估，评估属于后续的 6c。默认不做，除非用户要求。
- 嵌入不涉及收益，这一步没有停止点。

### E5：Ridge 与选择期评估（不需要 GPU）

1. `make bow`、`make aggregate`、`make ridge-all`：全部模型的样本外文本意外，验证选 λ 与固定 λ 两套。然后 `make leak-check`：在实际产物上核对泄漏断言，不过就先查错，不做选择期评估。
2. `make selection`：在选择期（2020–2023）评估全部候选，产出候选结果表，按写定的规则给出主规格，生成 `docs/prereg.md` 草稿。
3. 自查：
   - 文本意外对已实现 `car01` 的解释力是否明显为正。不为正说明链路有问题（对齐、键、聚合），先查错；
   - 对 `pre_20_2` 的安慰剂检验是否接近零。明显不为零说明有泄漏，先查错；
   - 确认期的数据没有被任何评估读到。

- **判定门 B1 与主规格冻结**。向用户汇报：候选结果表、B1 两项指标、按规则选出的主规格及其与默认规格的差距、链路检查与安慰剂结果。停下。
- 用户确认后：`make prereg-freeze` 填上冻结时间与代码提交，再提交 `docs/prereg.md`，记录冻结的提交哈希。B1 不通过时不提交预注册、不进入 E6，按第 6 节的去向表等用户决定。

### E6：确认期评估（不需要 GPU）

1. `make confirm`：只对主规格在确认期评估一次，输出带预注册的提交哈希。
2. 主规格评估完成并提交动用记录后，`make confirm-secondary` 对其余候选在确认期出一张次要结果表，明确标注为次要结果，不影响判定。
3. 确认期每动用一次都在 `docs/prereg.md` 追加记录并提交，提交后才能做下一次。

- **判定门 B2**。汇报三项指标、选择期与确认期并列的主结果表、次要结果表。停下。

### E7：组合回测与稳健性（不需要 GPU，判定门 B 通过后做）

1. `make backtest`：持有期 5、20、60，等权与市值加权，四档成本，选择期与确认期分列。
2. 对照组合与 alpha 回归。
3. `make robustness`：C6 列出的全部稳健性项。
4. 泄漏检查：季度内打乱标签后结果回到零附近。

- **判定门 C**。汇报组合表、对照、稳健性、安慰剂。停下。

### E8：收尾

- `results/edgar/summary.md`：一页汇总，按"数据实况 → 校验 → 基线 → 选择期 → 确认期 → 组合 → 稳健性 → 结论与局限"排列，每个数字注明来源文件。
- 核对第 13 节的产出清单，没完成的写明原因。
- `make backup`（只打包 v2 的小产物）。
- worklog 写总结条目；确认 `git status` 干净并已推送。
- 结束汇报。之后做什么由用户决定，见第 9 节。

## 9. 之后的阶段（本轮不做，等用户决定）

### 9.1 扩展探索（计划的阶段 6）

- 6a 结构化问答特征：30–50 个针对财报的问题（业绩指引上调或下调、利润率方向、一次性项目、回购与分红等），用 LLaMA3-8B-Instruct 经 vLLM 取各选项的概率。问题库在看任何收益之前定稿并提交。论文的财报问题库是 100 题、20 个模块。vLLM 的引擎加载代码可以从标签 `v1-fnspid` 的 `text/summarize_vllm.py` 取回。
- 6b 变化量：本季新闻稿的嵌入减同一公司上一季的嵌入。
- 6c 长文本：对完整叙述正文分块取均值（`full` 文本类型）。
- 6d 非财报 8-K：同一套抓取与解析，换数据集名。
- 6e 扩大股票池：需要含退市股的价格源，可能要付费，价格未核实。
- 6f 样本前延到 2010 年：取决于早年价格的可得性。

新特征同样先在选择期比较，再按预注册的规则动用确认期，每次动用都记录。

### 9.2 Qlib 融合与模拟盘准备（计划的阶段 7，判定门 C 通过后）

1. `qlib_ext/dump_news_features.py` 改为写入"最近一次文本意外、距公告的交易日数、`car01`"，前向填充到下一次公告；Handler 增加多日标签；重跑 {Alpha158、文本、融合} 的增量检验。
2. 每日增量：按 CIK 拉取当日新增的 2.02 申报，走同一套解析、嵌入、打分；所有抓取结果只追加并记录抓取时间。
3. 模拟盘：至少覆盖一个完整财报季；每日记录信号、目标持仓、成交假设，与回测逐日对账。不做实盘下单。新增的季度同时是确认期之外的全新样本。

### 9.3 报告、合并与数据清理（计划的阶段 8）

- README 写成 v2 研究报告。
- 决定 `edgar-pead` 是否合并回 `main` 或改为默认分支。
- 再议卷上 v1 数据的删除，前提见 5.6 节。

## 10. 测试方案

**单元测试（不依赖 `/workspace`，用 `tests/fixtures/edgar/` 的真实申报或手写小例子）**

- 解析：标题提取、数字表格剔除、前瞻性声明切除、空正文的处理。
- 附件选择：EX-99.1 缺失、多个 EX-99、只有 PDF。
- 事件日：15:59 与 16:00 的边界、盘前、周末、节假日、冬夏令时切换日。
- 事件合并：3 日内多份申报、8-K/A、业绩预告与正式稿。
- 标签：在手写价格序列上逐个核对窗口端点。
- 窗口划分：训练、验证、测试不重叠；跨边界事件被剔除。
- 确认期锁：没有 `docs/prereg.md`、未提交或有改动时，确认期入口拒绝运行。
- 主规格选择规则：默认保留、达到阈值才替换。
- 事件持有：建仓滞后两天、持有 H 天后退出、断点只用上一季度的数据。
- 路径：`paths.yaml`、`Makefile`、`configs/`、`infra/` 和代码里没有任何 v1 目录。
- 保留并更新：对齐、过滤、聚合、Ridge 充分统计量、多空基础函数、市值、成分股、价格补缺、嵌入分批的现有测试。

**集成测试（Pod）**

- `make e2e-small`：20 只股票、2 年，全流程 10 分钟内跑完。
- 重跑一致性：同一缓存上两次运行产出逐字节相同的 `docs.parquet` 与 `events.parquet`。

**泄漏检查（写成断言或报告项）**

- 任何事件的特征只来自受理时间不晚于其事件日 16:00 的文档。
- 文本意外对公告前收益的安慰剂检验。
- 季度内打乱标签后，样本外结果回到零附近。

## 11. 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| S&P 500 内没有漂移 | 判定门 B 不通过 | E3 先看基线；按第 6 节的去向表由用户决定 |
| 确认期样本少 | 真实效应也可能不显著 | 设"未定"一档；用事件层面的混合回归；之后的新季度继续累积 |
| 在选择期挑出偶然最好的规格 | 确认期落空 | 替换默认规格要高出 0.5 个 t 值；确认期只评估一次并记录次数 |
| 8-K 晚于新闻稿提交 | 事件日错后，训练目标被稀释 | 事件日校验；`late_filing` 标记；`car_m1_p1` 稳健性 |
| 退市公司缺 CIK 或价格 | 事件样本偏向幸存者 | 手工映射并校验；报告未覆盖名单与占比；2024–2026 年的缺口单列 |
| 新闻稿格式不统一 | 解析错误，正文混入表格 | 夹具测试；解析质量指标进报告；抽 100 份人工核对 |
| 样本少、维度高 | 过拟合，选 λ 不稳 | 小模型与 PCA 为主；固定 λ 对照；扩展窗口 |
| LLaMA3 语料覆盖 2023 年 3 月以前 | 选择期的结果可能含记忆 | 确认期在截止之后；ChronoBERT 对照 |
| 漂移窗口在相邻事件间重叠 | 标准误偏小 | 按季度的 Fama–MacBeth；按事件日和按月聚类都报告 |
| 时间序列 SUE 的取数晚于公告 | 对照变量不严格点时 | 只作对照；可交易的对照用 `car01` |
| v1 与 v2 数据共存于同一卷 | 误写、误读或占满空间 | v2 全部写新目录；`paths.yaml` 不含 v1 路径并有测试；C0 先查容量 |
| 实验中反复修改评估代码 | 结论被口径调整污染 | 回退规则；只修错误不改口径；改动记入 worklog |

## 12. 算力、时间与费用（估算）

- 工作量：代码阶段约 10–13 个有效工作日，实验阶段约 3–5 个。
- GPU：只有 E4。约 2.4 万篇、每篇前 512 token，LLaMA3 不到 1 小时；`full` 文本约 3 小时；问答特征（6a）另算。
- Pod：L40S 每小时 1.09 美元，实验阶段合计约 10–15 小时；代码阶段的开机时间取决于在 Pod 上开发多久。250 GB 卷每月约 17.5 美元，保留 v1 数据不改变这笔费用。
- 代码阶段不需要 GPU。除 C0 的盘点、C3 的夹具抓取和 C7 的小样本端到端外，其余工作不依赖 Pod。
- 空闲时提醒用户可以 Terminate Pod；Terminate 之前确认 `git status` 干净并已推送。

## 13. 产出清单

2026-12-25 核对。B1 不通过，按第 6 节不进入 E6、E7，所以有四项没有做。

- [x] 标签 `v1-fnspid` 与分支 `edgar-pead`；清理提交
- [x] 2015–2026 的成分股、价格、市值、CIK 映射与覆盖率报告（v2 目录）
- [x] `docs.parquet`、`events.parquet` 与接入报告（含两项时间戳校验）
- [x] 基线事件研究：`car01`、SUE 的漂移表与累计收益路径图
- [x] 选择期全部候选的结果表
- [ ] 预注册文件 `docs/prereg.md`（主规格、选择期结果、确认期动用记录）——没有提交：B1 不通过。程序写出的草稿已删，内容都在 `results/edgar/selection.md`
- [ ] 确认期主结果，以及其余候选的次要结果——没有做：B1 不通过，确认期没有动用
- [ ] 组合回测表：持有期 × 成本，选择期与确认期分列，对照组合与 alpha——没有做：要 B1、B2 都通过；代码已写好并用合成数据测过
- [ ] 稳健性表与安慰剂检验——没有做：同上。选择期内对公告前收益的检验已做，见 worklog E5 条目
- [x] `results/edgar/summary.md` 汇总；v2 研究报告（README）留到 9.3

## 附录 A：代码清理清单（C1 使用）

**删除（FNSPID 专用或 v1 专用；标签里保留全部历史）**

| 路径 | 原因 |
| --- | --- |
| `news/download_fnspid.py`、`parse_fnspid.py`、`source_stats.py`、`candidates.py`、`sources/fnspid.py` | FNSPID 的下载、解析、统计、候选集 |
| `news/validate_timezone.py` | 用 Wayback 校验 Benzinga / nasdaq 时间戳；EDGAR 的校验另写 |
| `news/ticker_map.py` | FNSPID 代码写法的映射；EDGAR 用 CIK |
| `news/news_id.py` | URL + 标题的哈希；EDGAR 用受理号做键 |
| `text/summarize_vllm.py`、`models/run_summary.sh` | AI 摘要在 v1 无增量；以后需要 vLLM 时从标签取回 |
| `models/run_table_a.sh`、`run_cutoff_1600.sh`、`run_lambda_sensitivity.sh`、`run_delta_embed.sh`、`run_external_backtests.sh` | v1 的批处理；新流水线只保留重写的 `run_downstream.sh` |
| `analysis/table_a.py`、`signal_decomposition.py`、`freshness.py`、`sanity_contemporaneous.py`、`lambda_sensitivity.py`、`fig_time_consistency.py` | v1 的表格与诊断，由 `event_study.py` 取代 |
| `configs/external_ridge.yaml`，以及 `configs/` 里其他指向 v1 新闻数据的配置 | 指向 FNSPID 的产物；以后重写 |
| `tests/test_fnspid_parse.py`、`test_candidates.py`、`test_ticker_map.py`、`test_summarize.py`、`test_build_clean.py` | 对应模块已删除或重写 |
| `results/news/`、`results/ridge/`、`results/longshort/`、`results/qlib/`、`results/baseline/external_*` | v1 结果，保留在标签里 |

**改名与改造**

| 现在 | 之后 | 改动 | 在哪一步完成 |
| --- | --- | --- | --- |
| `news/`（包） | `filings/` | 包名与所有 import | C1 |
| `news/schema.py` | `filings/schema.py` | `DOCS`、`EVENTS`、`PRED`；去掉 `has_time`、`time_precision`、`date_fix`、`source_file` 和 9:00 口径的特征日 | C1 |
| `news/align.py` | `filings/align.py` | 只保留 16:00 规则、`to_et`、`next_trading_days` | C1 |
| `news/build_clean.py` | `filings/events.py` | 删除 `apply_date_fixes`；改为产出事件表 | C3 |
| `news/filters.py` | `filings/filters.py` | 保留；长度上限按解析后的叙述正文重新设定 | C3 |
| `data/fill_prices_fnspid.py` 及其测试 | `data/fill_prices_archive.py` | 见 C1 第 6 条 | C1 |
| `data/build_universe.py`、`download_prices.py`、`market_cap.py` | 同名 | 日期范围与 v2 路径 | C2 |
| `text/embed.py`、`text/bow_baseline.py` | 同名 | 键 `doc_id`；文本类型 `head`、`full` | C5 |
| `models/labels.py` | 同名 | 事件窗口标签 | C4 |
| `models/aggregate.py`、`models/pca_export.py` | 同名 | 键同步；只有一种对齐口径 | C5 |
| `models/ridge_suffstats.py` | 同名 | 求解器不动；窗口、目标、选 λ 的分组 | C5 |
| `analysis/longshort.py`、`analysis/dm_test.py` | 同名 | 保留基础函数；加事件持有 | C6 |
| `models/run_downstream.sh` | 同名 | 重写为新流水线的编排 | C7 |
| `infra/make_dev_sample.py`、`infra/backup.sh` | 同名 | 改为 EDGAR 产物与 v2 路径；重写之前直接退出 | C3、C7 |
| `paths.yaml`、`common/__init__.py` | 同名 | `dataset: edgar8k`；v2 路径 | C1 |
| `Makefile` | 同名 | 删除旧目标，逐步加新目标 | C1 起 |
| `CLAUDE.md`、`README.md`、`docs/plan.md`、`docs/worklog.md` | 同名 | 见 C0、C1 | C0、C1 |
| `tests/test_interfaces.py`、`test_align.py`、`test_repo.py`、`test_aggregate.py` 等 | 同名 | 随接口同步 | 各步 |

**保留不动**：`infra/` 其余文件、`text/pooling.py`、`text/batching.py`、`analysis/baseline_report.py`、`analysis/incremental_test.py`、`qlib_ext/`。

## 附录 B：计划 v2.1 的阶段与本文步骤的对应

| 计划阶段 | 代码步骤 | 实验步骤 |
| --- | --- | --- |
| 0 分支与清理 | C0、C1 | 无 |
| 1 数据底座延长与 CIK 映射 | C2 | E1 |
| 2 EDGAR 接入 | C3 | E2（判定门 A） |
| 3 标签、事件研究、无文本基线 | C4 | E3 |
| 4 文本意外第一版 | C5 | E4、E5（B1）、E6（B2） |
| 5 组合回测与稳健性 | C6 | E7（判定门 C） |
| 集成与编排（计划第 6 节的集成测试） | C7 | E0、E8 |
| 6 扩展探索 | 本轮不做 | 本轮不做 |
| 7 Qlib 融合与模拟盘准备 | 本轮不做 | 本轮不做 |
| 8 报告、合并与数据清理 | 本轮不做 | 本轮不做 |

相对计划 v2.1 只有一处实质修正：组合回测的分组断点改为点时可得（C6 第 1 条）。事件研究的回归仍按计划用季度内排名，并加一行点时标准化的稳健性。

## 附录 C：EDGAR 接口要点

**已在 SEC 官方页面核实（2026-12）**

- 申报历史：`https://data.sec.gov/submissions/CIK##########.json`，CIK 为含前导零的 10 位。
- companyfacts：`https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`。
- 批量包：`https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip`，每晚约美东 3:00 重新发布；`https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip`。
- 这些接口不需要认证或 API key。
- 申报历史里最近的申报是列式数组，至少覆盖一年或 1,000 条（取多者）；更早的申报在 `files` 指向的附加 JSON 里。用批量包可以避开逐个翻页。
- 公平访问：最高每秒 10 次请求；User-Agent 要声明身份和联系方式，官方示例格式是 `Sample Company Name AdminContact@<sample company domain>.com`。
- 申报目录：`/Archives/edgar/data/<CIK>/<去掉连字符的受理号>/`，目录里有 `index.json`；申报索引页是 `<受理号>-index.html`；完整提交文本是 `<受理号>.txt`。
- EDGAR 工作日 6:00 至 22:00（美东）运行；17:30 之后提交的申报在下一个工作日发布，并出现在下一个工作日的索引里。

**用一条真实记录核实过（苹果 2026-11-02 的 8-K，受理号 0000320193-26-000024）**

- 申报历史的 `filings.recent` 含 `accessionNumber`、`filingDate`、`reportDate`、`acceptanceDateTime`、`form`、`items` 等字段；`items` 为 `2.02,9.01`。
- JSON 的受理时间是 `2026-11-02T21:30:23.000Z`，申报索引页显示 `2026-11-02 16:30:23`，正好差 5 小时：JSON 是 UTC，索引页是美东时间。
- 附件 EX-99.1 的文件是 `a8-kex991q4202609262026.htm`，约 172 KB。

**没有核实，实现时要验证**

- 只核对了这一条记录的时区口径。E2 的 200 份抽样就是为了确认它在各年份、冬夏令时都成立。
- 附件编号不完全统一（EX-99、EX-99.01、把补充材料放在 EX-99.2）是经验判断，分布以实际数据为准。
- 受理时间不等于新闻稿首发时间：公司可能先在通讯社发稿、稍后才提交 8-K。它只会偏晚不会偏早，所以不引入前视偏差，但可能把事件日错后一天。论文自己用的是 I/B/E/S 的公告时刻。

## 附录 D：`docs/prereg.md` 模板

```markdown
---
primary:
  model: finbert            # 按规则确定后填写
  text_type: head
  target: car01
  drift: drift_2_60
  controls: [car01]
  lambda_mode: validation
selection_period: [2020-01-01, 2023-12-31]
confirmation_period_start: 2024-01-01
gate_b1: passed           # make selection 写入；不是 passed 就不能冻结，锁也不放行
frozen_at: <UTC 时间，make prereg-freeze 填写；草稿为空>
frozen_commit: <冻结前最后一次代码提交的哈希；文件不可能包含自己的提交哈希>
---

# 预注册

## 1. 选择期结果（全部候选）
<候选 × 漂移窗口的表：系数、t 值、链路检查、安慰剂>

## 2. 主规格的确定
<默认规格的结果；是否有候选高出 0.5 个 t 值；最终选择与理由>

## 3. 判定门 B2 的判定方式
<照抄第 6 节 B2 的三条>

## 4. 确认期动用记录
| 序号 | 日期 | 规格 | 目的 | 结果文件 | 提交 |
| --- | --- | --- | --- | --- | --- |
```

## 附录 E：worklog 条目与停止点汇报的格式

worklog 条目（新条目写在最上面）：

```markdown
## <日期>（<步骤，如 C3 或 E2>）· <一句话标题>

- 做了什么：
- 产出在哪：
- 下一步：
- 遗留问题：
```

停止点汇报：

```markdown
**结论**：<一句话，例如"判定门 A 通过"或"C7 验收完成，可以进入实验阶段">
**证据**：<关键数字，各自所在的文件；测试结果；日志路径>
**与预期不符或拿不准的地方**：<没有就写"无">
**需要你决定**：<具体的问题和可选项>
```

## 附录 F：定稿相对交接原稿的改动（2026-12-25，用户确认）

| 位置 | 改动 | 原因 |
| --- | --- | --- |
| 第 4 节第 7 项、5.2、C2 | 双重股权公司只留一只代表股票 | 一份申报对应两只股票时 `doc_id` 会重复，同一事件会被算两次 |
| 第 4 节第 8 项、第 6 节、C4 | 季度序列的 t 值用滞后 1 期 | 日频默认的滞后 5 期在 16 个季度上偏松 |
| 第 4 节第 9 项、第 6 节、C4、C5 | 写明判定门的控制变量、窗口、LLaMA3 的算法和五分位断点 | 原稿各处说法不一或没有定义 |
| 第 4 节第 10 项、第 6 节、C3 | 报告有价格的事件占比，注明幸存者偏差 | 历史价格包止于 2023-12-28，确认期有缺口 |
| 第 1 节 | 待核实事项换成核实结果 | C0 已完成 |
| 2.1、2.2、5.6、E1 | LM 词典列入 v2 路径与允许的 v1 读取；允许提交测试夹具；测试依赖同时进 `requirements-dev.txt` | 原稿遗漏 |
| 5.6 | 标签改放 `labels_v2/`；`DATASET` 只接受 `edgar` 开头的名字 | 原路径在 v1 目录里；原来可以用环境变量指回 v1 目录 |
| 5.6、C1、第 10 节 | v1 路径测试扩大到 `Makefile`、`configs/`、`infra/` 和代码；C1 删掉所有写死 v1 路径的目标，三个待重写的脚本先直接退出 | 原来的 `make qlib-dump` 会写进 v1 的 Qlib 目录，`make_dev_sample.py` 会删掉 v1 的开发样本 |
| C1 验收 | 列明 `fnspid` 允许出现的位置 | 原条件与 C3 才改的脚本、标签名和路径测试冲突 |
| C5、E6、附录 D | `frozen_commit` 记冻结前的代码提交；每次动用确认期后先提交记录 | 文件不能包含自己的提交哈希；追加记录会触发锁 |
| E1 | 价格包来源的 79 只重新生成，离开成分股后保留 100 天价格 | v1 只留 10 天，不够算 `drift_2_60`（C1 改代码时发现） |
| E1 | `cik-map` 改到 `market-cap` 之前；补充改名代码与价格归属的核对 | 市值改为读按区间给出的 CIK 映射；C2 发现 Yahoo 的 IR、DD 早期历史属于另一家公司 |
| 3.2 | 对照表写明论文保留财务表格、做匿名化、用上一季度断点 | 原稿写成"文本相同" |

### C3 实现时与正文不同的地方（2026-12-25）

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C3 第 3 步 | 附件清单取 `<受理号>-index-headers.html`，不取 `index.json`；取不到时改读 `<受理号>.txt` | `index.json` 没有附件类型；清单页同时有美东受理时间，所以全部申报都能做时间核对，不只抽 200 份 |
| C3 第 4 步 | 按编号选出的主文档没有新闻标题、而同一申报的另一附件有时，改选后者，并在 `parse_quality` 里标记 | Prologis 等公司把财务附录放在 EX-99.1、新闻稿放在 EX-99.2，只按编号会每季选错；抽样 300 份里有 6 份改选，逐份看过都对 |
| C3 第 7 步 | 财季期末日取 10-Q/10-K 申报的 `reportDate`，不取 companyfacts | 同一份申报历史里就有，不用再下载；只用来给事件归季，不进入信号 |
| 5.2 | `docs.parquet` 加 `is_main` 列；另有 `fiscal_periods`、`filings_headers`、`parse_quality` 三个辅助文件 | 一份申报的全部 EX-99 附件都保留，需要标出主文档；辅助文件供报告和校验用 |
| C2、E1 | `make cik-map` 也读申报历史批量包，首次运行会下载约 1.6 GB | CIK 校验要看公司申报历史，和索引用同一份来源 |
| `filings/filters.py` | 正文长度范围改为 500–200,000 字符，只用于报告计数，不剔除事件 | 下限是判定门 A 的要求；样本里主文档最长约 7.8 万字符 |

### C4 与 C5 前五项实现时与正文不同的地方（2026-12-25）

C5 分两次交付：前五项（嵌入、词袋、聚合、Ridge、PCA）和 C4 一起完成；第 6 项（选择期评估、预注册草稿、确认期锁）随后单独完成，见下一节。

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C4 第 3 步、第 6 节 B2 | 文本信号在每年第一季度的五分位断点：用当年模型给上年第四季度事件重新打分，再取分位数 | 每年换模型和 λ，分数的量级会跳。合成数据上，直接用旧模型的分数时，有一年第一季度没有一个事件进得了最高或最低组。当年模型在年初之前就已确定，没有前视。季度内排名（判定门 B1）不受影响。用户已确认，见第 4 节第 11 项 |
| C4 第 3 步 | 控制变量 `car01`、SUE 在回归里也换成季度内分位排名 | 与信号同一尺度，不受极端值影响 |
| C4 第 1 步 | 标签覆盖全部有价格的股票-日，并保留逐日收益 `ret` 与 `mkt` | 画累计收益路径要用；同时提供完整的交易日历 |
| C4 第 2 步 | 第四季度 EPS：10-K 当时单列了季度值就用它，否则用全年减前三季 | 单列值就是当时公布的数字 |
| C4 第 2 步 | 拆股只认简单分数比例，1.046 之类的分拆上市调整不当作拆股 | 分拆上市不改变股数，用它调整 EPS 会出错 |
| C5 第 1 步 | 嵌入 `docs.parquet` 的全部附件，不只主文档 | E4 要求条数等于文档数；E2 若调整主文档的选法，不用重新嵌入 |
| C5 第 1 步 | 输入表记下 `docs.parquet` 的大小和修改时间，不一致就拒绝续跑 | 防止新旧两份文本混在同一个嵌入目录 |
| C5 第 2 步 | 词袋用标题加正文前 8,000 字符，不截到 512 token | 词袋没有长度限制；与嵌入比较时要说明它看到的内容更多 |
| C5 第 4 步 | 一个月少于 20 个事件就不算该月的 IC | 正文只写“太少的月份跳过” |
| C5 第 4 步 | 2024 年起的事件只产出预测，不计算也不打印任何评价；用 2024、2025 年选 λ 时只记选中的 λ | 保护确认期 |

### C5 第 6 项实现时与正文不同的地方（2026-12-25）

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C5 第 6 步、E5 | 多一步 `make prereg-freeze`：草稿的 `frozen_at` 为空，用户确认后才填上。锁只认已冻结的文件 | 草稿被顺手提交时，锁不会因此打开 |
| C5 第 6 步 | 锁另外要求：B1 通过；冻结之后主规格、时期和 B1 结果没有改过（与第一次冻结的提交比较） | 正文只要求文件已提交、没有改动，防不住冻结后改规格再提交 |
| C5 第 6 步 | 先写动用记录再计算；输入文件缺失时在记录之前就报错 | 算到一半失败也算动用过；缺文件则没有动用 |
| C4 第 3 步、E6 | 确认期只从 `make confirm` 和 `make confirm-secondary` 进；`event_study --period confirmation` 直接拒绝 | 入口越少越不容易误看；`make confirm` 会产出同样的事件研究报告和图 |
| 主规格选择规则 | 14 个候选（7 个模型 × 2 个窗口）里取判定用 t 值最高的，高出默认 0.5（含）以上才替换；模型和窗口一起比 | 正文写“漂移窗口同理”，按同一条规则处理 |
| E5 自查 | 链路检查 t 低于 2、安慰剂 t 的绝对值不低于 2 时，报告里提示先查错；不是判定门，不影响 B1 | 正文只写“明显为正”“接近零” |
| 判定门 B2 | 系数显著为正但五分位价差不到 0.5 个百分点时，标为不通过，由用户决定去向 | 第 6 节的去向表没有这种情形 |
| 8.1 | 选择期评估、冻结和确认期评估都要求代码已提交，并把提交哈希写进输出 | 结果要能对上一个提交 |

### C6 实现时与正文不同的地方（2026-12-25）

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C6 第 1 步 | 同一只股票的新事件从它自己的 d0+2 起取代旧事件，即使新事件不在最高或最低组 | 持有 60 天时，下一次财报常落在持有期内；旧信号应让位给新信息 |
| C6 第 1 步 | 任何一边不足 5 只时当天空仓；空仓的日子收益记 0，仍计入夏普 | 正文没有规定最少只数；报告同时列出有仓位天数 |
| C6 第 1 步 | d0+1 没有价格的事件不进组合；持有期内退市的，之后收益记 0 | 建不了仓；第二条会漏掉退市当天的损失，报告里要注明 |
| C6 第 1 步 | 市值加权用前一日收盘的市值 | 点时可得 |
| C6 第 2 步 | 时期按收益日划分：2024-01-01 起的收益日算确认期。`--period selection` 只读 2023 年底之前的事件和收益，不用过锁 | 2023 年末的事件会持有到 2024 年；选择期内试其他信号不应动用确认期 |
| C6 第 3 步、判定门 C | alpha 用日频回归，两边都扣 10 bps，Newey–West 滞后 5 天；判定用对 `car01` 组合加市场的回归，另列只对市场、再加 SUE 组合两种 | 正文没有写明扣费口径和因子组合 |
| 判定门 C | 三条要在同一个持有期（20 或 60）上同时满足；“2024–2026 年为正”按扣 10 bps 后的年化收益判断 | 正文没有写明 |
| C6 第 5 步、E7 | 全期回测和稳健性各算一次动用，都要过锁、先提交上一次的记录；另外要求判定门 B2 已通过 | E7 写明“判定门 B 通过后做” |
| C6 第 4 步 | 安慰剂打乱 200 次，看毛夏普的分布 | 一次打乱说明不了问题 |

### C7 实现时与正文不同的地方（2026-12-25）

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C7 第 2 步 | 端到端用的是真实申报和真实价格，但每家公司配的是另一家公司的价格（SPY 不变） | E2 要求事件规则在看任何收益之前定稿。错位后流程和格式都是真的，数字没有含义 |
| C7 第 2 步 | “2 年”取 2019-10-01 至 2021-09-30：2019 年第四季度训练、2020 年验证、2021 年测试；样本量下限在端到端自己的进程里调低 | 滚动窗口至少要三个日历年；20 只股票达不到正式的下限。仓库里的常数不变 |
| C7 第 2 步 | 端到端没有覆盖：历史价格包补价、批量包 `submissions.zip`、LM 主词典（用小词表代替）、MiniLM 以外的嵌入模型与 PCA、选规格和确认期锁 | 前三项的输入要到 E1、E2 才复制或下载；锁和选规格会写 `docs/prereg.md`，另在临时克隆里用合成数据走通 |
| C7 第 2 步 | 下载缓存在 `edgar8k_e2e/cache`，每次运行写新目录 `run_<时间>`，不删旧的 | 卷上的文件不自动删除或覆盖 |
| C7 第 1 步 | 编排按“中间不需要人判断”分成 7 段；E6、E7 不串 | E6、E7 每次动用确认期后都要先提交记录 |
| C7 第 1 步 | 分段脚本要求工作区干净；E4 要求判定门 A 的四项都通过 | 对应 8.1 节和第 6 节 |
| C7 第 1 步 | 新增 `make run-manifest`、`fetch-models`、`seed-v2`、`leak-check` | E0、E1、E4 的步骤原来没有命令；泄漏断言需要入口 |
| C7 第 4 步 | 断言分两处：写事件表时必查时点；`make leak-check` 另查嵌入与主文档逐位一致、拟合年份、训练验证测试年份、预测的键 | 只查事件表，发现不了后面几步用错文档 |
| C7 第 5 步 | 备份分三个包：小产物、`docs.parquet`、价格 CSV 与拆股表 | yfinance 会改历史复权价，重下的结果不会完全相同 |
| C5 第 6 步 | 设了环境变量 `PATHS_FILE` 或 `DATASET` 时，确认期锁拒绝运行 | 端到端要能换数据路径，但不能借此绕开确认期的正式数据 |
| C6 第 2 步 | `--period selection` 的回测与稳健性允许代码未提交，报告里写明；全期仍要求已提交 | 选择期内的试跑不进结论 |

## 来源

- 论文最新版：<https://arxiv.org/html/2612.17923v1>（第 4 节与附录 H）
- SEC：[Accessing EDGAR Data](https://www.sec.gov/os/accessing-edgar-data)、[EDGAR APIs](https://www.sec.gov/page/sec-api-documentation)、[Webmaster FAQ（内容可自由再利用）](https://www.sec.gov/files/about/webmaster-faq.htm)、[申报日规则](https://www.sec.gov/page/edgar-how-do-i-determine-status-my-filing)
- Martineau (2022), [Rest in Peace Post-Earnings Announcement Drift](https://nowpublishers.com/article/Details/CFR-0122)
- Wu, Akin, Martineau, Grégoire, Veneris (2025), <https://arxiv.org/pdf/2509.24254v2>
- ChronoBERT 模型卡：<https://huggingface.co/manelalab/chrono-bert-v1-20221231/raw/main/README.md>
- 仓库 `dingtao-shen/llm-news-alpha`（`main`，提交 `dbef1f2`）：`README.md`、`CLAUDE.md`、`Makefile`、`paths.yaml`、`docs/worklog.md` 及各模块源码；`results/prices/` 的覆盖率报告

### E1 执行时与正文不同的地方（2026-12-25）

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| E1 第 3 步 | 重下时的新旧比对之外，加做归属审查；`download_prices` 加 `--replace`，覆盖率报告加成交额下限的提示 | Yahoo 的 PARA 现在是 Parabolic Technologies、BBT 是 Beacon Financial。v1 的旧文件本身就是错的，新旧自然一致，比对拦不住 |
| E1 第 3 步 | 别名除了改名，也收控股公司重组和 1 换 1 换股（PX → LIN、HFC → DINO、MYL → VTRS、CBS/VIAC/PARA → SKYD、CCE → CCEP） | Yahoo 的历史是连续的；当年的 CIK 另写在 `cik_overrides.yaml` |
| E1 第 5 步 | `share_classes.yaml` 加 KORS → CPRI | 上游成分股表把 Michael Kors 改名前后的两个代码在 2016-01 至 2018-09 重复列出，不处理会把一份财报算成两个事件 |
| E1 验收 | 新增 `make data-coverage` | 原有报告的分母是股票数或有价格的股票-日，看不出每年缺多少成分股-日 |
| E1 验收 | 基线与 v1 的差异用教科书因子核对，见 `results/baseline/baseline_vs_v1.md` | LightGBM 在第 1 轮（v1 是第 5 轮）就早停，它的 IC 是噪声，不能用来检验数据 |

### E2 定稿的事件规则和解析改动（2026-12-25）

规则定稿时只看文本、受理时间和财季，没有读任何收益。定稿后不再改；两次例外见下表最后两行。

| 位置 | 实现 | 原因 |
| --- | --- | --- |
| C3 事件规则 | 正式稿的判据加上“附有财务报表”（解析时去掉的财务表格的字符数）：标题写着 preliminary / estimated 的，表格不少于 4,000 字符才算正式稿；没有常规标题的（致股东信、“Q1 2021 Update”、直接列要点）要有报表并写明财季 | Juniper、Hess、Murphy Oil 的正式稿就叫 preliminary 或 estimated；Netflix、Tesla 从不写常规标题。只看标题会整家公司漏掉 |
| C3 事件规则 | 3 个交易日内的合并：正式稿不并进更早的非正式稿。同一事件日时取代它，否则另立事件 | 业绩发布前一两天换 CEO、卖业务也用 2.02 申报，按“取最早”会把业绩稿吞掉 |
| C3 事件规则 | “好于预期”“高于指引”先从标题里去掉再判断；会议通知、月度数据、产量快报、巨灾损失、同店销售归入预告或其他 | 避免把正式稿当预告，或把快报当正式稿 |
| C3 主文档 | 第一份附件不是业绩稿（财务附录、股息公告）而后面有业绩稿时，用后面那份；全量切换 223 份 | C3 时只处理“没有新闻标题”的情形 |
| C3 解析 | 去掉附件开头的 XML 编码声明；支持超过 200 字符的加粗标题、整页一行的附件、夹在补充材料里的新闻稿 | 35 份附件会让解析报错；其余三种会漏标题 |
| E2 第 6 步 | 接口的受理时间与索引页的美东时间逐秒相同时（接口把美东时间标成了 UTC），按索引页改正；事件表用的时间再与索引页核对一次。其他不一致仍算不通过 | 贝莱德 2024-10-11、2025-01-15 两份。索引页写 06:24、06:44，按接口换算是凌晨 2 点前后，EDGAR 那时不收件。事件日不受影响 |
| E2 定稿后补一次 | 业绩导语加上 “announced today financial results for the … quarter”；附件首页是 “4Q21 Financial Highlights”，或目录里有 “Financial Summary 04 … Financial Statements 23” 的，算正式稿。多出 85 个事件（DLR 42、BAC 27、TSLA 16），其他事件不变 | 三家公司系统性漏判，定稿后才发现。用户同意后才改；依据只有文本。改之前已跑过一次读收益的校验，看到的只有全样本的峰值比例和 SCHW 的峰值分布，与这三家无关 |
| E2 定稿后补第二次 | 没有财务表格、正文不足 4,000 字符、又写着 “will post / report … results” 的，不算正式稿，归为预告。11 个财季的正式稿换成后来的季报（TSLA 8、GPS 3），总数和其他事件不变 | 交付量快报和季度销售快报占了正式稿的位置，事件日早了约十天到四周。用户同意后才改；依据只有文本 |
| E3 SUE 的 EPS | 绝对值达到 10,000 的 EPS 不用，取下一次申报的值 | 申报方把单位标成百万（HIG 的 0.86 写成 860,000）。SUE 只作对照，公式没有变 |
