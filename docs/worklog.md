# Worklog

新条目写在最上面。每条：做了什么 / 产出在哪 / 下一步 / 遗留问题。

这是分支 `edgar-pead` 的记录，从 2026-12-25 开始。v1（FNSPID 新闻复现）的全部记录在标签 `v1-fnspid` 的 `docs/worklog.md` 里：`git show v1-fnspid:docs/worklog.md`。

## 2026-12-25（E2）· EDGAR 全量接入，停在判定门 A

- 做了什么：
  - 索引、下载、解析全部完成：759 家公司、25,584 份申报（下载 0 失败）、25,223 份有新闻稿附件。
  - 只看文本定稿事件规则（提交 `c6f265b`），之后才第一次运行读收益的校验（三天内的绝对超额收益和成交量，没有文本信号和漂移）。
  - 抽 100 份核对解析，见 `results/edgar/parse_check.md`。
- 产出：`/workspace/data/edgar8k/{docs,events,filings_headers,parse_quality}.parquet`；`results/edgar/{ingest_report.md,gate_a.json,ts_check.json,late_filers.csv,parse_check.md}`。
- 判定门 A：

| 指标 | 结果 | 要求 |
| --- | --- | --- |
| 事件数 ÷ 应有公司-季度 | 23,514 ÷ 23,951 = 98.2% | 90% |
| 受理时间核对 | 抽样 200 份全部一致；全量 25,584 份有 2 份不一致（贝莱德，SEC 接口标错时区） | 抽样 200 份全部一致 |
| 绝对超额收益峰值落在 d0 | 69.0%（成交量 82.1%） | 65% |
| 有标题且正文 ≥ 500 字符 | 99.0% | 97% |

- `gate_a.json` 里时间一项目前是“不通过”：代码要求全量一致，比计划严。改正代码已提交，在草稿目录重算后四项都通过、事件不变；正式的 `docs.parquet` 和 `events.parquet` 要重生成，等用户同意覆盖。
- 价格完整的事件：选择期 97.0%，确认期 89.1%（另有 8.2% 窗口未满、2.7% 缺价格）；名单在接入报告。
- `late_filers.csv` 只有 SCHW：早上发新闻稿、收盘后才交 8-K，47 个事件里 30 个的收益峰值在前一天。事件表里的 late_filing 标记要重跑 `make events` 才生效。
- **遗留：规则定稿后发现三家公司系统性漏判**，定稿前的缺口清单里已有 DLR 和 TSLA，当时没有跟进，是疏漏：DLR 42 个季度（全部）、BAC 27 个、TSLA 16 个。
  原因：DLR 写 “announced today” 而不是 “today announced”；BAC、TSLA 的附件是整页图片加隐藏文字，没有常规标题。
  草稿里试修（只看文本）多出 85 个事件，没有丢失或换错的。规则已定稿，改不改由用户决定。
- 数据源缺口，规则补不了：HAL 33 个季度、DISH 25、TROW 24、EOG 14、FLS 12、BRK.B 11、DRE 11、AES 10 等，多为没有用 Item 2.02 申报或没有 EX-99。
- 下一步：用户确认后重生成两个文件、重跑判定门 A；然后 E3（标签、SUE、无文本基线）。E4 前要下载两个 ChronoBERT 权重。

## 2026-12-25（E0、E1）· 运行清单与数据底座

- 做了什么：
  - E0：测试与环境检查通过，写 `results/edgar/run_manifest.json`。还缺两个 ChronoBERT 权重（20231231、20241231），E4 前用 `make fetch-models` 下载。
  - 成分股 782 只、792 个区间（2015–2026）。
  - 价格整段重下到 2026-12-24（用户已同意覆盖 `prices_v2`）：替换 542 只、新增 73 只；27 个改名或换股的代码用新代码取到全部历史；60 只用历史价格包补。
  - 手工 CIK 映射 171 条（`data/cik_overrides.yaml`），全部通过申报历史校验。
  - Qlib 数据 711 只，日历 2014-06-02 至 2026-12-24；市值；Alpha158 基线重跑。
  - 新增 `make data-coverage`、`download_prices --replace`、覆盖率报告里的成交额下限提示、基线报告的分年 IC。
- 产出：`results/universe/`、`results/prices/`、`results/baseline/`。
- 验收：

| 项目 | 结果 | 要求 |
| --- | --- | --- |
| 有价格的区间里有 CIK 的 | 99.9%（710 / 711，缺 FRC） | 98% |
| 有价格的成分股-日 | 2015 年 86.8%，2019–2023 年 95.9%–98.9%，2024–2026 年 95.9%、97.2%、98.9% | 出报告 |
| 有市值的成分股-日 | 2015 年 85.5%，2024–2026 年 95.2%–98.1% | 出报告 |
| 2024 年后价格有缺口的 | 24 个区间，`price_gaps_since_2024.csv` | 列名单 |
| 基线与 v1 | 四个教科书因子的 Rank IC 相差不超过 0.0002；LightGBM 的 IC 是噪声 | 有记录 |

- **发现 v1 的错误**：v1 的 PARA 和 BBT 价格属于别的公司（Parabolic Technologies、Beacon Financial），区间分别是 2022-02 之后和 2015–2019。v2 已改正；v1 的结果没有重算。
  查法：与历史价格包逐日比收益（482 只可比的全部一致）、看价格起点、看成交额。
- 没有 CIK 的 2 只：FRC、SBNY。两家银行向 FDIC 申报，EDGAR 上没有财报，不会有事件。
- 下一步：E2。先 `make stage STAGE=e2a`（索引、下载、解析，约 2 小时），再在看任何收益之前定稿 `configs/event_rules.yaml`（NFLX、TSLA、Ford 的漏判）。
- 遗留问题：
  - 72 只股票完全没有价格，多在 2015–2018 年被收购；缺失不是随机的，结果会带幸存者偏差。
  - E. I. du Pont（2017-09 之前的 DD）、Ingersoll-Rand（2020-03 之前的 IR）、旧 Dow、二十一世纪福克斯有 CIK 但没有价格。
  - `prices_v2` 里 ADT、EMC、NE、SE、STI、TE 是从 v1 复制来的别家公司价格，日期都不在成分股区间内，不影响结果。其中 NE 挡住了价格包补价，少 2 个 2015 年的事件；删除或覆盖要用户同意。
  - TECH（2021-08 至 2023-02）和 HBI（2015-03 至 04）的市值少算到四分之一：退市后取不到拆股记录。只影响市值加权。
  - ARNC 的价格从 2016-11 开始；DD 在 2019-06-03 的 +17.8% 仍没有核实。

## 2026-12-25（C7）· 编排、小样本端到端、泄漏断言；代码阶段完成

- 做了什么：
  - `infra/e2e_small.py`（`make e2e-small`）：20 只股票、2019-10 至 2021-09 的真实申报，用真实命令走完成分股到组合稳健性共 25 步。价格在公司之间错位，所以没有看到任何真实的事件收益；产出的数字没有含义。
  - `filings/events.py` 的 `check_point_in_time`（写事件表时必查）和 `models/leak_check.py`（`make leak-check`）：泄漏断言。
  - `models/run_downstream.sh`（`make stage STAGE=…`）：实验阶段分 7 段编排，产物已在的步骤跳过；E6、E7 不串。
  - `infra/backup.sh`（`make backup`）改为 v2 的三个包；新增 `make run-manifest`、`fetch-models`、`seed-v2`。
  - 样本量下限集中到 `common/limits.py`；`make aggregate`、`make ridge-all` 中断后可以续跑。
  - `make help` 标了步骤编号，与 `docs/plan.md` 第 8 节的对应由 `tests/test_pipeline.py` 检查；README 补了复现命令。
  - 与计划正文不同的地方记在附录 F。
- 验收：
  - 346 个单元测试通过、1 个跳过（只在 Mac 上有 `dev_data/` 时运行）；除 `infra/` 外的 44 个模块都能导入；43 个 make 目标都有效。
  - `make e2e-small` 2.2 分钟通过（下载已在缓存里；第一次从零下载时，约多 1 分多钟）。重做解析和事件表，`docs.parquet`、`events.parquet` 逐字节相同；两次独立运行的哈希也相同。泄漏检查通过。
  - 临时克隆里用合成数据重走 选择期 → 冻结 → 确认期 → 回测 → 稳健性，拒绝的情形与 C6 时一致。
  - `main` 和标签仍在 `dbef1f2`；v1 目录没有变动。
- 各模块状态：

| 模块 | 状态 | 已知问题 |
| --- | --- | --- |
| 成分股、价格、Qlib | 端到端走通 | 历史价格包补价只有单元测试；DD 在 2019-06-03 的 +17.8% 没有核实 |
| CIK 映射 | 端到端 20/20 对上 | 151 个区间的试跑只自动对上 85%，E1 要手工补到 98% |
| 市值、SUE | 端到端走通 | 退市股拆股记录取不到；TAP、ATO、GEN 的 EPS 有缺口 |
| 申报索引、下载、解析 | 端到端走通，重跑逐字节一致 | 批量包 `submissions.zip` 没有真正下载过 |
| 事件表 | 端到端走通 | **NFLX 和 TSLA 的业绩稿全部判成“其他”，见下** |
| 标签、事件研究 | 端到端走通 | 无 |
| 嵌入、聚合、PCA | MiniLM 端到端；7 个模型版本在开发样本上跑过 | PCA-256 没有在正式规模上跑过；ChronoBERT 20231231、20241231 没有下载 |
| Ridge、词袋 | 端到端走通 | 无 |
| 选择期、预注册、确认期锁 | 合成数据走通 | 冻结后若因代码错误要重跑选择期，程序拒绝改写已冻结的文件，要用户决定 |
| 组合、稳健性 | 端到端（选择期模式）与合成数据走通 | 5 天持有期可能经常空仓；换手不含价格漂移；退市当天的损失可能漏算 |
| Qlib 扩展 | 本轮不改 | 无 |

- **E2 要先处理的问题**：事件规则漏判正式稿。端到端 19 家公司 139 个应有公司-季度，主样本 124 个，覆盖率 89.2%，低于判定门 A 的 90%。
  - NFLX 8 份（股东信，没有新闻标题）和 TSLA 3 份（“Q1 2021 Update”）全部漏掉，属于整家公司系统性缺失；另有 Ford 4 份、JPM 1 份。
  - 规则按计划在 E2 抽查全量数据后定稿，这次没有改。
- 没有验证的：单元测试没有在 Mac 上跑过；`make seed-v2`、`make backup` 只有单元测试，没有对真实目录运行。
- 下一步：代码阶段到此结束，等用户确认后从 E0 进入实验阶段。
- 遗留问题：
  - `/workspace/data/edgar8k_e2e/` 里 有两次运行的产出，各约 40–60 MB，缓存在 `cache/`。确认不需要后可以删。
  - 其中 `run_20261225_133732` 是没跑完的调试目录。

## 2026-12-25（C6）· 组合回测、对照组合、判定门 C、稳健性的代码

- 做了什么：
  - `analysis/longshort.py`：保留四个基础函数，删掉 v1 的报表；新增事件持有、两边归一的权重、最大回撤、alpha 回归。`analysis/dm_test.py` 只留 `nw_tstat`。
  - `analysis/backtest.py`（`make backtest`）：持有期 5、20、60 × 等权 / 市值加权 × 四档成本；`car01`、SUE 同构对照组合；alpha；判定门 C；选择期与确认期分列。
  - `analysis/robustness.py`（`make robustness`）：样本 6 种、训练目标、固定 λ、换模型 2 种、按当日集合排名，加季度内打乱 200 次的安慰剂。
  - 与计划正文不同的地方记在 `docs/plan.md` 附录 F。
- 验证（全部用合成数据，没有看真实收益）：
  - 三个持有期的逐日收益，与用 SQL 从事件表和收益表重算的结果一致，最大差 1e-17 量级。
  - 埋入的漂移能赚到；打乱后毛夏普均值在零附近。把 2024 年起的收益和预测换掉，选择期回测的结果一个数都不变。
  - 在临时克隆里用真实的 `make` 命令走完 选择期 → 冻结 → 确认期 → 回测 → 稳健性；没冻结、B2 没评估、动用记录没提交时都被拒绝。
- 验收：313 个测试通过、1 个跳过（只在 Mac 上有 `dev_data/` 时运行）；除 `infra/` 外的 41 个模块都能导入；`main` 和标签仍在 `dbef1f2`；v1 目录没有变动。单元测试没有在 Mac 上跑过。
- 没有验证的：
  - 真实数据上的结果要等 E7。
  - 5 天持有期在合成数据（100 只股票、公告日均匀分布）里几乎没有仓位；真实财报季公告更集中，但淡季仍会空仓，有仓位的天数要到 E7 才知道。
- 下一步：C7 编排、小样本端到端、代码阶段验收，然后停下。
- 遗留问题：
  - 换手按目标权重计算，不含价格漂移引起的再平衡交易，成本会略微低估。
  - C5、C4、C3 条目里的遗留问题都还在。

## 2026-12-25（C5 第 6 项）· 选择期评估、预注册草稿、确认期锁

- 做了什么：
  - `analysis/selection.py`（`make selection`）：14 个候选的选择期结果、主规格选择规则、判定门 B1、固定 λ 敏感性，写 `docs/prereg.md` 草稿。
  - `analysis/prereg.py`（`make prereg-freeze`）：冻结、确认期锁、动用记录。
  - `analysis/confirm.py`（`make confirm`、`make confirm-secondary`）：主规格只评估一次，给出判定门 B2；其余 13 个候选出次要结果表。
  - 事件研究的确认期入口改为要有锁发的通行证。
  - 第一季度断点“用当年模型重新打分”已由用户确认，写进 `docs/plan.md` 第 4 节第 11 项、第 6 节和 C6。
  - 与计划正文不同的地方记在附录 F。
- 验证（全部用合成数据，没有看真实收益；仓库里没有生成 `docs/prereg.md`）：
  - 在临时克隆里用真实的 `make` 命令走完：选择期评估 → 草稿 → 冻结 → 提交 → 确认期主结果 → 提交记录 → 次要结果。未提交、草稿、动用后未提交、重复评估都会被拒绝；冻结后改规格的情形由单元测试覆盖。
  - 把 2024 年起的漂移换成无穷大，选择期的结果一个数都不变。
  - 八个随机种子、两种设定下，确认期与选择期的系数均值一致（0.135 对 0.126，0.154 对 0.142），没有系统性偏差。
- 验收：292 个测试通过、1 个跳过（只在 Mac 上有 `dev_data/` 时运行）；除 `infra/` 外的 39 个模块都能导入；`main` 和标签仍在 `dbef1f2`；v1 目录没有变动。单元测试没有在 Mac 上跑过。
- 没有验证的：真实数据上的候选结果要等 E5。
- 下一步：C6 组合回测的代码。
- 遗留问题：
  - 冻结之后如果因为代码错误要重跑选择期，`make selection` 会拒绝改写已冻结的文件，要由用户决定怎么处理。
  - C4、C3 条目里的遗留问题都还在。

## 2026-12-25（C4 与 C5 前五项）· 标签、SUE、事件研究、嵌入、文本意外的代码

- 范围：用户要求“写嵌入、标签和文本意外的代码”。对应计划的 C4 全部和 C5 前五项。C5 第 6 项（选择期评估、预注册草稿、确认期锁）没有做，确认期入口目前一律拒绝。
- 做了什么：
  - 标签 `models/labels.py`、数值 SUE `data/sue.py`、事件研究 `analysis/event_study.py`（三种时期限制）、样本分段 `common/periods.py`。
  - 嵌入 `text/embed.py`（键为 `doc_id`，`head` / `full` 两种文本）和 `text/embed_all.py`（由小到大跑九个作业，最后核对条数）。
  - 词袋 `text/bow_baseline.py`、事件嵌入 `models/aggregate.py`、`models/pca_export.py`、滚动 Ridge `models/ridge_suffstats.py`（求解器没动）。
  - `Makefile` 加了 `labels`、`sue`、`baselines`、`embed-all`、`bow`、`aggregate`、`ridge-all`。
  - 与计划正文不同的地方记在 `docs/plan.md` 附录 F。
- 发现并处理的问题：
  - 每年换模型和 λ，分数的量级会跳，用上一季度旧模型的分数当断点会让第一季度的五分组失真。改为用当年模型给上年第四季度事件重新打分再取断点；C6 的组合回测也要用同一个文件（`<key>__prev_q4.parquet`）。
- 试跑（开发样本 383 个附件、261 个主样本事件，产物只写草稿区；收益是合成的，没有看真实收益）：
  - 嵌入：MiniLM、FinBERT、ChronoBERT 20191231 / 20201231 / 20211231 / 20221231、LLaMA3 条数全部对上；MiniLM、FinBERT、ChronoBERT 20191231、LLaMA3 另做了读回核对，一致；重跑会跳过已有分片。LLaMA3 约每秒 1.06 万 token，显存峰值 23.5 GB。`full` 只用 MiniLM 试了 60 篇。
  - 聚合 → PCA → 词袋 → Ridge → 事件研究整条链走通。样本太小，试跑时放宽了三个参数：PCA 取 32 维、每月 3 个事件算 IC、每季 3 个事件分组。ChronoBERT 20231231、20241231 还没下载，用 FinBERT 的嵌入顶替。
  - SUE：60 家公司的真实 EPS，2,781 个季度里 98.8% 算得出。
- 验收：262 个测试通过、1 个跳过（只在 Mac 上有 `dev_data/` 时运行）；模块都能导入；`main` 和标签仍在 `dbef1f2`；v1 目录没有变动。单元测试没有在 Mac 上跑过。
- 没有验证的：真实标签没有生成（要等 E1 的 v2 Qlib 数据）；PCA-256、`make embed-all` 的整套后台流程、ChronoBERT 最后两版没有真的跑过。
- 下一步：C5 第 6 项。
- 遗留问题：
  - E4 前下载 ChronoBERT 20231231、20241231。
  - SUE：TAP、ATO、GEN 的 EPS 历史有缺口；Yahoo 取不到拆股的退市股，EPS 无法按拆股修正。
  - C3 条目里的遗留问题都还在。

## 2026-12-25（C3）· EDGAR 接入的代码

- 做了什么：
  - 客户端 `filings/edgar_client.py`：全进程共用限速（每秒 8 次）、退避重试、原子写缓存、大文件续传；404 之外的失败一律报错。
  - 申报历史 `filings/submissions.py`；索引、下载、解析 `filings/sources/edgar8k.py`；解析器 `filings/parse_exhibit.py`；事件表 `filings/events.py`，预告与正式稿的规则在 `configs/event_rules.yaml`（只看文本和时间，E2 定稿）。
  - 时间核对与事件日校验 `filings/validate_timestamps.py`；接入报告与判定门 A `filings/ingest_report.py`。
  - `make cik-map` 接上真实客户端，另加两类提示：定期报告份数不够、代码后来归了另一家公司。
  - 9 份真实申报夹具（联系人邮箱已替换）；`infra/make_dev_sample.py` 重写并生成了开发样本；`Makefile` 加了 7 个目标；声明依赖 `lxml`，lock 文件没有变化。
  - 与计划正文不同的 6 处记在 `docs/plan.md` 附录 F。
- 真实数据上的结果（小样本，不是判定门 A 的结论）：
  - 开发样本：96 家公司的 300 份申报，2015–2026，含 12 份 8-K/A；下载全部成功，298 份有 HTML 附件，298 个事件，主样本 261。
  - 受理时间：两批样本共 459 份，UTC 与美东时间的差值全部等于时区偏移。
  - 解析：主样本 261 个事件里 256 个（98.1%）有标题且正文不少于 500 字符；不达标的是 Berkshire 4 个（新闻稿本来没有标题）和 Dentsply 1 个。
  - 覆盖率：13 家公司 2018–2020 年的连续样本，150 个主样本事件 ÷ 156 个应有公司-季度 = 96%。漏判的正式稿约 5 份（Ford 4 份、United 1 份）。
  - 市值：6 只股票连真实接口跑通，数值量级合理。
- 发现并处理的问题：
  - Prologis 等把财务附录放 EX-99.1、新闻稿放 EX-99.2，只按编号会选错主文档，已加改选规则。
  - Ford 2018–2019 年的附件是整页图片，隐藏文字是字形编码，已还原。
  - SEC 对个别清单页持续返回 502（Costco 0001193125-19-261698），改读完整提交文本；单份失败不再中断整批。
  - polars 线程池与 fork 会死锁，解析的多进程改用 spawn。
- 验收：`make test` 的全部测试 201 个通过、1 个跳过（只在 Mac 上有 `dev_data/` 时运行；在 Pod 上直接用开发样本跑过，通过）；35 个模块能导入；`main` 和标签仍在 `dbef1f2`；v1 目录没有变动。单元测试没有在 Mac 上跑过。
- 没有验证的：
  - 1.6 GB 的申报历史批量包没有真的下载过，只确认能访问；小样本走的是逐家公司接口。
  - 事件日校验只用合成数据测过。真实数据的收益要等 E2 规则定稿之后再看。
- 产出在哪：分支 `edgar-pead`；卷上新增 `/workspace/data/dev_sample_edgar`（约 7 MB）和 `/workspace/data/raw/edgar/submissions`（约 44 MB 的接口缓存）。
- 下一步：C4 嵌入、标签、文本意外的代码。
- 遗留问题：
  - 约 150 个代码的试跑里，151 个区间有 129 个（85%）自动对上 CIK。E1 要求 98%，差的要手工补进 `cik_overrides.yaml`：一类是已退市的代码（如 TWX、CTRA、SIVB），一类是重组后换了 CIK 的公司（如 XOM、BLK、DD、DOW）的早期区间。
  - E2 抽查时重点看 Ford 和 United 的漏判；样板文字切到上限的约 11% 只误切文末脚注，不影响标题和开头正文。
  - `DD` 2019-06-03 的 +17.8% 仍未核实。

## 2026-12-25（C2）· 成分股、价格、市值、CIK 映射的代码

- 做了什么：
  - 成分股：上游固定到提交 `3dfc5fb`（2026-12-24），范围 2015–2026，共 782 只、792 个区间，逐年名单连续；2015–2023 年的 723 个区间与 v1 完全一致。
  - 价格：默认下到运行当天之前；`--refresh` 整段重下，先放暂存目录，起止和收益都核对过才替换；退市后的残片按失败处理。
  - CIK：`data/cik_map.py` 按成分股区间给出映射，三层来源，后一层优先，冲突写进报告；双重股权清单在 `data/share_classes.yaml`。
  - 市值：改读 CIK 映射和共享客户端接口；同一代码换过公司时分段取股数。写死的邮箱已从代码中删除。
  - `data/qlib_dump.py`：转储后核对日历与 SPY 一致，已有产物时拒绝覆盖。基线测试期延到 2026-11-30。
  - `Makefile` 加了 7 个目标。
- 发现并处理的问题：
  - Yahoo 的 `IR`（2020-03-02 之前）和 `DD`（2017-09-01 之前）是另一家公司的历史，v1 也受影响。这些行现在会被删掉，规则在 `data/price_valid_from.yaml`；代价是这两只在那之前没有价格。
  - 别名 `FISV → FI` 已失效，改为 `FI → FISV`；新增 PEAK、FLT、SATS、PSKY、DWDP。
  - v1 的市值代码把 SEC 的任何失败都当成"没有数据"，拆股某一批取不到也只打印一行。现在都会报错。
- 验收：`make test` 89 个通过。小范围试跑只写草稿目录：`AAPL,BRK.B,SPY` 下载与整段重下；17 只股票走通"成分股 → Qlib 转储 → 基线配置"，回测到 2026-11-30。
- 没有验证的：`cik_map` 和 `market_cap` 没有连过真实的 SEC 接口（客户端在 C3 实现，`SEC_USER_AGENT` 也没有配置），只用假客户端测试过。
- 产出在哪：分支 `edgar-pead`。卷上没有写任何东西。
- 下一步：C3 EDGAR 接入的代码。
- 遗留问题：
  - `SEC_USER_AGENT` 需要用户加到 `/workspace/.secrets/env`，C3 的联网验证要用。
  - Yahoo 的 `DD` 在 2019-06-03 有一个 +17.8% 的单日变动，分拆复权未核实，影响 DWDP 2019-05-02 财报的漂移窗口。
  - v1 有 85 只完全没有价格，其中一部分只是改名（如 UTX → RTX），E1 查证后可以补回来。

## 2026-12-25（C1）· 清理、改名、配置

- 做了什么：
  - 删除 FNSPID 和 v1 专用的模块、脚本、测试与结果（清单见 `docs/plan.md` 附录 A）；删除前核对过，每个文件都与标签 `v1-fnspid` 里的一致。
  - `news/` 改名为 `filings/`；重写 `schema.py`（DOCS、EVENTS、PRED）和 `align.py`（16:00 规则 `event_days`）；`events.py` 目前只有成分股判断，其余在 C3 做。
  - `paths.yaml` 全部换成 v2 目录；`DATASET` 只接受 `edgar` 开头的名字。
  - `data/fill_prices_archive.py`：路径和日期范围读配置，新增 2024 年以后的价格缺口名单 `results/prices/price_gaps_since_2024.csv`（E1 运行时生成）。
  - `Makefile` 只留环境与测试目标；`CLAUDE.md`、`README.md` 重写。
- 发现并处理的问题：
  - `infra/make_dev_sample.py` 一运行就会删掉 v1 的开发样本，`models/run_downstream.sh` 会先清空 `agg/` 与 `preds/`，`infra/backup.sh` 读 v1 目录。三个脚本在重写（C3、C7、C7）之前直接退出。
  - v1 从价格包补价时，离开成分股后只保留 10 天，不够算 `drift_2_60`（需要 61 个交易日），改为 100 天。因此 E1 复制 v1 价格时，来源是价格包的 79 只要重新生成，已写进 `docs/plan.md`。
  - 路径测试查出 `qlib_ext/dump_news_features.py` 的说明文字里有一处 v1 路径，已改。`qlib_ext/` 的代码没有动。
- 验收：`make test` 55 个通过；32 个模块全部能导入；`make help` 的 9 个目标都有效；`main` 和标签仍指向 `dbef1f2`；12 个 v1 目录在建标签之后没有文件变动。单元测试只在 Pod 上跑过，没有在 Mac 上跑。
- 产出在哪：分支 `edgar-pead`。没有往 `/workspace/data`、`/workspace/qlib_data` 写任何东西。
- 下一步：C2 成分股、价格、行情、市值、CIK 映射的代码。
- 遗留问题：
  - `text/embed.py`、`models/`、`analysis/` 里的模块还读 v1 的列名（`news_id`、`feature_day` 等），现在能导入但不能用于新数据，按计划在 C4–C6 重写。
  - `SEC_USER_AGENT` 没有配置，C3 之前需要用户加到 `/workspace/.secrets/env`。

## 2026-12-25（C0）· 开工盘点，建标签与分支，计划定稿

- 做了什么：
  - 核对交接文档与仓库、卷的现状。`main` 在 `dbef1f2`、工作区干净、远端原来没有其他分支和标签；`make test` 基线 55 个通过；`make check-env` 正常（NCPU 17，内存上限 125 GB，L40S）。
  - 建标签 `v1-fnspid`（指向 `dbef1f2`）和分支 `edgar-pead` 并推送，`main` 未改动。
  - 用户确认四项研究口径和若干文档修正后定稿 `docs/plan.md`，改动列在它的附录 F。
- 卷的只读盘点（`du`，日志 `/workspace/logs/c0-du_20261225_112521.log`）：

  | 目录 | 体积 |
  | --- | ---: |
  | `/workspace/data/fnspid` | 32 GB |
  | `/workspace/data/raw`（含历史价格包 590 MB） | 30 GB |
  | `/workspace/data/news` | 6.7 GB |
  | `/workspace/data/prices`、`labels`、`market_cap` | 175、22、21 MB |
  | `/workspace/qlib_data/us_sp500`、`us_sp500_news_fnspid` | 0.7、1.9 GB |
  | `/workspace/hf_cache` | 34 GB |
  | `/workspace/venv-main`、`venv-vllm` | 5.8、19 GB |
  | `/workspace/backup`（三个包的 SHA-256 校验通过） | 1.6 GB |

  合计约 132 GB，没有包括 `.pip_cache`、`.cache`、`src`；卷的配额用量以 RunPod 控制台为准。
- 其他核实结果（历史价格包位置、模型权重、ChronoBERT 新版本、FinBERT 语料年份）写在 `docs/plan.md` 第 1 节。
- 产出在哪：标签 `v1-fnspid`、分支 `edgar-pead`、`docs/plan.md`。
- 下一步：C1 清理、改名、配置。
- 遗留问题：
  - `SEC_USER_AGENT` 没有配置，C3 之前需要用户加到 `/workspace/.secrets/env`。
  - 确认期的价格有缺口：靠历史价格包补价的股票加 WBD 共 26 只在 2024 年后仍是成分股，约占成员日的 2.6%。
