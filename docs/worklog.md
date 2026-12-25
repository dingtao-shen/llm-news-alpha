# Worklog

新条目写在最上面。每条：做了什么 / 产出在哪 / 下一步 / 遗留问题。

这是分支 `edgar-pead` 的记录，从 2026-12-25 开始。v1（FNSPID 新闻复现）的全部记录在标签 `v1-fnspid` 的 `docs/worklog.md` 里：`git show v1-fnspid:docs/worklog.md`。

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
