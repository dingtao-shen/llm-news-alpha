# Worklog

新条目写在最上面。每条：做了什么 / 产出在哪 / 下一步 / 遗留问题。

这是分支 `edgar-pead` 的记录，从 2026-12-25 开始。v1（FNSPID 新闻复现）的全部记录在标签 `v1-fnspid` 的 `docs/worklog.md` 里：`git show v1-fnspid:docs/worklog.md`。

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
