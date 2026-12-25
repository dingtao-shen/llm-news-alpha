# llm-news-alpha · 分支 `edgar-pead`

这是 v2 的开发分支，工作进行中，还没有研究结论。

**研究问题**：在 S&P 500 内，公司提交给 SEC 的财报新闻稿（8-K Item 2.02 的 Exhibit 99.1）里，是否有公告后第 2–60 个交易日尚未反映到价格的信息。做法是用新闻稿文本预测公告窗口的超额收益，把样本外预测值当作"文本意外"，再检验它能否预测之后的漂移。零结果同样会如实报告。

- 计划、判定门与每一步的验收标准：[docs/plan.md](docs/plan.md)
- 进度记录：[docs/worklog.md](docs/worklog.md)
- 工作约定：[CLAUDE.md](CLAUDE.md)

v1（用 FNSPID 新闻复现 Chen, Kelly & Xiu《Expected Returns and Large Language Models》）已经完成，代码、结果和研究报告都在标签 [`v1-fnspid`](https://github.com/dingtao-shen/llm-news-alpha/tree/v1-fnspid)。

## 目录

```text
filings/    EDGAR 申报：表结构、事件日对齐、过滤、事件表
data/       时点成分股、价格、市值、CIK 映射、数值 SUE
text/       嵌入与词袋基线
models/     标签、聚合、滚动 Ridge、PCA
analysis/   事件研究、组合与检验
qlib_ext/   Qlib 扩展（本轮不改）
infra/      Pod 环境与后台任务脚本
tests/      单元测试，不依赖 /workspace
results/    小表格与图
```

`make help` 列出目前可用的目标，`make test` 跑单元测试。流水线的目标随各步骤逐个加回，完整的复现命令在代码阶段结束时补上。
