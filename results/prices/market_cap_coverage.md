# 近似历史市值覆盖

- 有价格的股票 710 只：有 CIK 709，有股数披露 704，有市值的股票-日 96.7%（其余用 adv20 代理）
- 拆股事件 692 个（yfinance），用于把披露股数换算到今日口径
- 输出 `/workspace/data/market_cap_v2/market_cap.parquet`

| 年 | 股票-日 | 有市值 | 比例 |
| --- | ---: | ---: | ---: |
| 2014 | 89,169 | 84,833 | 95.1% |
| 2015 | 158,282 | 150,801 | 95.3% |
| 2016 | 161,107 | 153,652 | 95.4% |
| 2017 | 162,629 | 154,842 | 95.2% |
| 2018 | 163,500 | 156,198 | 95.5% |
| 2019 | 165,711 | 158,524 | 95.7% |
| 2020 | 164,286 | 158,011 | 96.2% |
| 2021 | 163,342 | 157,679 | 96.5% |
| 2022 | 163,454 | 159,047 | 97.3% |
| 2023 | 163,661 | 159,561 | 97.5% |
| 2024 | 159,381 | 156,756 | 98.4% |
| 2025 | 158,569 | 156,961 | 99.0% |
| 2026 | 157,435 | 156,451 | 99.4% |

股数来源元素分布：{"dei:EntityCommonStockSharesOutstanding": 646, "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding": 45, "us-gaap:CommonStockSharesOutstanding": 7, "none": 6, "dei:EntityCommonStockSharesOutstanding | us-gaap:CommonStockSharesOutstanding": 3, "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding | us-gaap:CommonStockSharesOutstanding": 2, "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic": 1}

缺市值的股票（无 CIK，多为退市公司）：FRC

有 CIK 但没有可用股数披露：ERIE, HONA, STZ, V, VYLR

SEC 没有 companyfacts 的 CIK：无
