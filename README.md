# llm-news-alpha · 分支 `edgar-pead`

**项目已于 2026-12-27 停止。** 全部尝试、停止的理由、已知的错误和可以复用的部分，见 [收尾总结](docs/final_summary.md)。

**第一轮的结论：零结果。** 在选择期（2020–2023 年），财报新闻稿的文本能解释公告当天的价格反应，但看不出它能预测之后的漂移。判定门 B1 不通过，确认期（2024 年起）没有动用。一页总结见 [results/edgar/summary.md](results/edgar/summary.md)。

**研究问题**：在 S&P 500 内，公司提交给 SEC 的财报新闻稿（8-K Item 2.02 的 Exhibit 99.1）里，是否有公告后第 2–60 个交易日尚未反映到价格的信息。做法是用新闻稿文本预测公告窗口的超额收益，把样本外预测值当作"文本意外"，再检验它能否预测之后的漂移。

- 计划、判定门与每一步的验收标准：[docs/plan.md](docs/plan.md)
- 进度记录：[docs/worklog.md](docs/worklog.md)
- 工作约定：[CLAUDE.md](CLAUDE.md)

第二轮（把股票池换成中小盘，计划第 14–24 节）只写了代码和单元测试，没有跑过实验，没有结果；其中的成本公式有已知错误，使用前先看收尾总结第 4 节。

v1（用 FNSPID 新闻复现 Chen, Kelly & Xiu《Expected Returns and Large Language Models》）已经完成，代码、结果和研究报告都在标签 [`v1-fnspid`](https://github.com/dingtao-shen/llm-news-alpha/tree/v1-fnspid)。

## 目录

```text
filings/    EDGAR 申报：表结构、事件日对齐、过滤、事件表
data/       时点成分股、价格、市值、CIK 映射、数值 SUE
text/       嵌入与词袋基线
models/     标签、聚合、滚动 Ridge、PCA
analysis/   事件研究、组合与检验
qlib_ext/   Qlib 扩展（本轮不改）
infra/      Pod 环境、后台任务、备份、小样本端到端
tests/      单元测试，不依赖 /workspace
results/    小表格与图
```

## 复现

环境：RunPod Pod（L40S，网络卷挂在 `/workspace`），`make bootstrap` 装好依赖。SEC 要求程序说明身份，把 `SEC_USER_AGENT="名称 联系邮箱"` 写进 `/workspace/.secrets/env`；LLaMA 3 权重需要 `HF_TOKEN`。所有路径在 [paths.yaml](paths.yaml)。

先检查链路：`make test` 跑单元测试（不需要 `/workspace`）；`make e2e-small` 用 20 只股票、2 年的真实申报走完全流程，几分钟，价格故意在公司之间错位，数字没有含义。

正式运行按下面的顺序。标“后台”的命令立即返回，日志在 `/workspace/logs/`，要等它结束再做下一步。**停**表示到这里要看过结果才能继续，标准在 [docs/plan.md](docs/plan.md) 第 6、8 节。

| 步骤 | 命令 |
| --- | --- |
| E0 运行清单 | `make check-env`，`make run-manifest` |
| E1 数据底座 | `make seed-v2 ARCHIVE=… LM=… PRICES=…`（完整命令见计划 E1）→ `make universe` → `make prices`（后台）→ 查证改名的代码，补 `data/ticker_aliases.yaml` |
| | `make stage STAGE=e1a`（后台）：补价、Qlib、CIK 映射 → 补 `data/cik_overrides.yaml`，重跑 `make cik-map`（后台） |
| | `make stage STAGE=e1b`（后台）：市值、逐年覆盖率、Alpha158 基线 |
| E2 EDGAR 接入 | `make stage STAGE=e2a`（后台，约 2–3 小时）：索引、下载、解析 → 人工核对 100 份，定稿 `configs/event_rules.yaml` |
| | `make stage STAGE=e2b`（后台）：事件表、时间戳校验、接入报告 → **停：判定门 A** |
| E3 无文本基线 | `make stage STAGE=e3`（后台）：标签、SUE、基线事件研究 |
| E4 嵌入（GPU） | `make fetch-models`（后台）→ `make stage STAGE=e4`（后台） |
| E5 选择期 | `make stage STAGE=e5`（后台）：词袋、聚合、Ridge、泄漏检查、选择期评估 → **停：判定门 B1** → `make prereg-freeze`，提交 |
| E6 确认期 | `make confirm`，提交 → `make confirm-secondary`，提交 → **停：判定门 B2** |
| E7 组合 | `make backtest`，提交 → `make robustness`，提交 → **停：判定门 C** |
| E8 收尾 | `make backup` |

每一段开始前工作区必须干净，所以每步的 `results/` 要先提交。已经存在的产物会跳过或拒绝覆盖。`make help` 列出全部目标和所属步骤。
