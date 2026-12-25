# baseline_alpha158_lgb（qrun 基线）

- recorder 22ea5e5450b14fe68e3faa11f615d212，实验 baseline_alpha158_lgb；测试期 2020-01-02 至 2026-11-30，1737 个交易日
- 信号：IC -0.0011、ICIR -0.0111、Rank IC -0.0002、Rank ICIR -0.0026（日均截面相关，标签为开盘到开盘）

## 回测（TopkDropout 50/5，deal_price open，单边 5 bps，基准 SPY）

| 指标 | 值 |
| --- | ---: |
| excess_return_without_cost/mean | -0.0 |
| excess_return_without_cost/std | 0.0078 |
| excess_return_without_cost/annualized_return | -0.0041 |
| excess_return_without_cost/information_ratio | -0.0343 |
| excess_return_without_cost/max_drawdown | -0.324 |
| excess_return_with_cost/mean | -0.0 |
| excess_return_with_cost/std | 0.0078 |
| excess_return_with_cost/annualized_return | -0.01 |
| excess_return_with_cost/information_ratio | -0.0831 |
| excess_return_with_cost/max_drawdown | -0.3375 |

## 按年（收益为日收益简单求和）

| 年 | 组合 | SPY | 超额（扣费） | 日均换手 |
| --- | ---: | ---: | ---: | ---: |
| 2020 | 24.23% | 20.66% | 2.16% | 0.112 |
| 2021 | 26.66% | 24.80% | 1.37% | 0.038 |
| 2022 | -10.17% | -18.74% | 8.08% | 0.038 |
| 2023 | 22.01% | 22.61% | -1.07% | 0.038 |
| 2024 | 9.36% | 21.75% | -12.88% | 0.039 |
| 2025 | 5.47% | 17.00% | -12.04% | 0.040 |
| 2026 | 15.81% | 8.30% | 7.05% | 0.040 |

## 分年 IC（日均）

| 年 | IC | Rank IC | 天数 |
| --- | ---: | ---: | ---: |
| 2020 | +0.0029 | +0.0045 | 253 |
| 2021 | -0.0047 | +0.0035 | 252 |
| 2022 | +0.0025 | +0.0059 | 251 |
| 2023 | -0.0048 | -0.0087 | 250 |
| 2024 | +0.0005 | -0.0001 | 252 |
| 2025 | -0.0035 | -0.0040 | 250 |
| 2026 | -0.0003 | -0.0032 | 229 |
| 2020-2023 | -0.0010 | +0.0013 | 1006 |

![cum](baseline_alpha158_lgb_cum_return.png)
