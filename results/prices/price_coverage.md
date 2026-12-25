# 价格数据覆盖（截至 2026-12-24）

- 成分股全集 782 只，有 CSV 710 只（90.8%）；SPY 有
- 成分股区间 792 个，其中价格完整覆盖区间（首末各留 7 天余量）662 个
- 缺价格的基本是被收购 / 私有化 / 改名、Yahoo 已不提供历史的公司；用历史价格包补（`data/fill_prices_archive.py`，数据止于 2023 年末）

| 区间结束年 | 区间数 | 有 CSV | 完整覆盖 |
| --- | ---: | ---: | ---: |
| 2015 | 27 | 8 | 7 |
| 2016 | 27 | 13 | 9 |
| 2017 | 28 | 17 | 14 |
| 2018 | 24 | 12 | 12 |
| 2019 | 29 | 21 | 20 |
| 2020 | 20 | 18 | 14 |
| 2021 | 21 | 21 | 13 |
| 2022 | 25 | 24 | 14 |
| 2023 | 19 | 16 | 14 |
| 2024 | 20 | 20 | 13 |
| 2025 | 21 | 21 | 13 |
| 2026 | 531 | 529 | 519 |

完全没有价格的 72 只：AABA, AET, ALTR, ANDV, APC, ARG, AVP, BCR, BRCM, BXLT, CA, CAM, CELG, CFN, CMCSK, COL, COV, CPGX, CSRA, CVC, DAY, DNB, DTV, ESRX, ESV, EVHC, FDO, GAS, GGP, GMCR, HAR, HCBK, HOT, HSP, JOY, KRFT, LLL, LLTC, LO, LVLT, MJN, MON, MWV, NFX, NLSN, PCL, PCP, PETM, PLL, POM, RAI, RHT, RTN, SBNY, SCG, SEE, SIAL, SIVB, SNI, SPLS, STJ, SWY, TEG, TSS, TWC, TWX, VIAB, WBD, WCG, WFM, WIN, XL

2026-12-24 仍在池、但价格没有覆盖整个区间的 3 只：FOX, FOXA, IR

在池期间日成交额中位数低于 10 百万美元、价格归属可疑的 0 只：
