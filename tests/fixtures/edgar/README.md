# EDGAR 真实申报样本

从 SEC EDGAR 下载的公开申报，供解析和事件规则的测试用（`tests/test_edgar_fixtures.py`）。每份申报一个目录：
`header.html` 是 `<受理号>-index-headers.html`，其余是 EX-99 类附件原文；`filings.json` 列出每份的来由。
唯一的改动：附件里的联系人邮箱都换成了 `contact@example.com`（仓库是公开的，不提交邮箱）。

没有"只有 PDF 附件"的真实例子：抽查的约 460 份申报里没有出现，这种情形用手写的附件清单测试（`tests/test_edgar8k.py`）。
