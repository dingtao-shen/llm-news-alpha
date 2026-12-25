"""申报来源适配器：每个来源一个模块，唯一职责是产出 docs.parquet（filings/schema.py 的 DOCS）。
edgar8k.py（C3）：EDGAR 索引 → 下载 → 附件选择 → 解析。下游（事件表、嵌入、聚合、Ridge、回测）不读任何来源特定的东西。
"""
