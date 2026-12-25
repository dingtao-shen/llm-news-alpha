# 成分股代码 → CIK 覆盖（截至 2026-12-25）

- 成分股区间 792 个，有 CIK 的 790 个（99.7%）
- 有价格的区间 711 个，其中有 CIK 的比例：99.9%（要求 98% 以上）
- 分段来源：alias 33，override 171，sec_table 605，unmapped 2
- 名称只对手工映射做了核对；来自 SEC 代码表和别名的名称没有独立来源，请过目 `cik_map_review.csv`。

## 没有通过校验或有冲突的 66 段

| 代码 | 起 | 止 | CIK | 名称 | 来源 | 问题 |
| --- | --- | --- | ---: | --- | --- | --- |
| ADT | 2015-01-01 | 2016-05-01 | 1546640 | ADT Corp | override | conflict: sec_table has 1703056 ADT Inc. |
| APA | 2015-01-01 | 2021-02-28 | 6769 | APACHE CORP | override | conflict: sec_table has 1841666 APA Corp |
| APC | 2015-01-01 | 2019-08-08 | 773910 | ANADARKO PETROLEUM CORP | override | conflict: sec_table has 2080921 ARKO Petroleum Corp. |
| ARE | 2017-03-20 | 2026-12-20 | 1035443 | ALEXANDRIA REAL ESTATE EQUITIES, INC. | sec_table | check: company was renamed on 2026-12-21, after the interval ended |
| ATI | 2015-01-01 | 2015-07-01 | 1018963 | ATI INC | sec_table | check: company was renamed on 2022-06-22, after the interval ended |
| AVGO | 2015-01-01 | 2016-01-31 | 1441634 | Avago Technologies LTD | override | conflict: sec_table has 1730168 Broadcom Inc. |
| AVGO | 2016-02-01 | 2018-04-03 | 1649338 | Broadcom Ltd | override | conflict: sec_table has 1730168 Broadcom Inc. |
| AYI | 2016-05-03 | 2018-06-17 | 1144215 | ACUITY INC. (DE) | sec_table | check: company was renamed on 2025-04-17, after the interval ended |
| BBT | 2015-01-01 | 2019-12-08 | 92230 | TRUIST FINANCIAL CORP | alias | conflict: sec_table has BBT = 1108134 Beacon Financial Corp |
| BG | 2023-03-15 | 2023-10-31 | 1144519 | BUNGELTD | override | conflict: sec_table has 1996862 Bunge Global SA |
| BHGE | 2015-01-01 | 2017-07-02 | 808362 | BAKER HUGHES a GE Co LLC | override | conflict: alias has 1701605 Baker Hughes Co |
| BLK | 2015-01-01 | 2024-09-30 | 1364742 | BlackRock Finance, Inc. | override | conflict: sec_table has 2012383 BlackRock, Inc. |
| BNY | 2026-05-21 | 2026-12-31 | 1390777 | Bank of New York Mellon Corp | sec_table | check: reports in this period are named bk-* |
| CBS | 2015-01-01 | 2019-12-04 | 813828 | ViacomCBS Inc. | override | conflict: alias has 2041610 Skydance Corp |
| CCE | 2015-01-01 | 2016-05-30 | 1491675 | COCA-COLA EUROPEAN PARTNERS US, LLC | override | conflict: alias has 1650107 COCA-COLA EUROPACIFIC PARTNERS plc |
| CCEP | 2016-01-04 | 2016-05-30 | 1650107 | COCA-COLA EUROPACIFIC PARTNERS plc | sec_table | only 0 of about 3 periodic reports while in the index；check: company was renamed on 2021-05-10, after the interval ended |
| CI | 2015-01-01 | 2018-12-19 | 701221 | CIGNA CORP | override | conflict: sec_table has 1739940 Cigna Group |
| CNX | 2015-01-01 | 2016-03-03 | 1070412 | CNX Resources Corp | sec_table | check: company was renamed on 2017-11-17, after the interval ended |
| COHR | 2026-03-23 | 2026-12-31 | 820318 | COHERENT CORP. | sec_table | check: reports in this period are named iivi-* |
| DD | 2015-01-01 | 2017-08-31 | 30554 | DUPONT E I DE NEMOURS & CO | override | conflict: sec_table has 1666700 DuPont de Nemours, Inc. |
| DIS | 2015-01-01 | 2019-03-19 | 1001039 | TWDC Enterprises 18 Corp. | override | conflict: sec_table has 1744489 Walt Disney Co |
| DOC | 2024-03-04 | 2026-12-31 | 765880 | HEALTHPEAK PROPERTIES, INC. | sec_table | check: reports in this period are named peak-* |
| DOW | 2015-01-01 | 2017-08-31 | 29915 | DOW CHEMICAL CO /DE/ | override | conflict: sec_table has 1751788 DOW INC. |
| DXC | 2015-01-01 | 2015-11-30 | 23082 | COMPUTER SCIENCES CORP | override | conflict: sec_table has 1688568 DXC Technology Co |
| ECHO | 2026-06-24 | 2026-12-31 | 1415404 | EchoStar CORP | sec_table | check: reports in this period are named sats-* |
| FCPT | 2015-11-10 | 2015-11-16 | 1650132 | Four Corners Property Trust, Inc. | sec_table | only 1 of about 2 periodic reports while in the index |
| FOX | 2015-09-21 | 2019-03-18 | 1308161 | TWENTY-FIRST CENTURY FOX, INC. | override | conflict: sec_table has 1754301 Fox Corp |
| FOXA | 2015-01-01 | 2019-03-18 | 1308161 | TWENTY-FIRST CENTURY FOX, INC. | override | conflict: sec_table has 1754301 Fox Corp |
| FTI | 2015-01-01 | 2017-01-16 | 1135152 | FMC TECHNOLOGIES INC | override | conflict: sec_table has 1681459 TechnipFMC plc |
| GOOG | 2015-01-01 | 2015-10-01 | 1288776 | GOOGLE INC. | override | conflict: sec_table has 1652044 Alphabet Inc. |
| GOOGL | 2015-01-01 | 2015-10-01 | 1288776 | GOOGLE INC. | override | conflict: sec_table has 1652044 Alphabet Inc. |
| HFC | 2018-06-18 | 2021-06-03 | 48039 | HollyFrontier Corp | override | conflict: alias has 1915657 HF Sinclair Corp |
| IR | 2015-01-01 | 2020-03-01 | 1466258 | Trane Technologies plc | override | conflict: sec_table has 1699150 Ingersoll Rand Inc. |
| JEF | 2015-01-01 | 2019-09-25 | 96223 | Jefferies Financial Group Inc. | sec_table | check: company was renamed on 2026-12-23, after the interval ended |
| KDP | 2015-01-01 | 2018-07-01 | 1418135 | Keurig Dr Pepper Inc. | sec_table | check: company was renamed on 2018-07-02, after the interval ended |
| LB | 2015-01-01 | 2021-08-02 | 701985 | Bath & Body Works, Inc. | alias | conflict: sec_table has LB = 1995807 LandBridge Corp |
| LHX | 2019-06-01 | 2026-12-31 | 202058 | L3HARRIS TECHNOLOGIES, INC. /DE/ | sec_table | check: reports in this period are named hrs-* |
| LKQ | 2016-05-23 | 2025-12-21 | 1065696 | LKQ CORP | sec_table | check: company was renamed on 2026-12-17, after the interval ended |
| MBC | 2022-12-15 | 2022-12-18 | 1941365 | MasterBrand, Inc. | sec_table | only 1 of about 2 periodic reports while in the index |
| MKTX | 2019-07-01 | 2025-09-21 | 1278021 | MARKETAXESS HOLDINGS INC | sec_table | check: company was renamed on 2026-12-22, after the interval ended |
| MUR | 2015-01-01 | 2017-07-25 | 717423 | MURPHY OIL CORP | sec_table | check: company was renamed on 2019-07-12, after the interval ended |
| MYL | 2015-01-01 | 2015-02-26 | 69499 | MYLAN INC. | override | conflict: alias has 1792044 Viatris Inc |
| MYL | 2015-02-27 | 2020-11-16 | 1623613 | Mylan II B.V. | override | conflict: alias has 1792044 Viatris Inc |
| NAVI | 2015-01-01 | 2018-06-04 | 1593538 | NAVIENT CORP | override | conflict: sec_table has 2152623 Navient Holdings, Inc. |
| NE | 2015-01-01 | 2015-07-19 | 1458891 | Noble Corp plc | override | conflict: sec_table has 1895262 Noble Corp plc |
| OI | 2015-01-01 | 2016-12-01 | 812074 | O-I Glass, Inc. /DE/ | sec_table | check: company was renamed on 2019-12-19, after the interval ended |
| PARA | 2022-02-17 | 2025-08-07 | 813828 | Paramount Global | override | conflict: alias has 2041610 Skydance Corp |
| PCG | 2015-01-01 | 2019-01-17 | 1004980 | PG&E Corp | sec_table | check: company was renamed on 2026-11-25, after the interval ended |
| PEG | 2015-01-01 | 2026-12-31 | 788784 | PUBLIC SERVICE ENTERPRISE GROUP INC | sec_table | check: reports in this period are named pseg-* |
| PETM | 2015-01-01 | 2015-03-11 | 863157 | PETSMART INC | override | only 1 of about 2 periodic reports while in the index |
| POM | 2015-01-01 | 2016-03-23 | 1135971 | PEPCO HOLDINGS INC | override | conflict: sec_table has 1877971 POMDOCTOR Ltd |
| PX | 2015-01-01 | 2018-10-30 | 884905 | PRAXAIR INC | override | conflict: alias has 1707925 LINDE PLC |
| RVTY | 2023-05-16 | 2026-12-31 | 31791 | REVVITY, INC. | sec_table | check: reports in this period are named revv-* |
| SATS | 2026-03-23 | 2026-06-23 | 1415404 | EchoStar CORP | alias | conflict: sec_table has SATS = 1920406 Strive, Inc. |
| SE | 2015-01-01 | 2017-02-26 | 1373835 | Spectra Energy Corp. | override | conflict: sec_table has 1703399 Sea Ltd |
| SKYD | 2026-10-06 | 2026-12-31 | 2041610 | Skydance Corp | sec_table | check: reports in this period are named psky-* |
| SNDK | 2015-01-01 | 2016-05-11 | 1000180 | SANDISK CORP | override | conflict: sec_table has 2023554 Sandisk Corp |
| STI | 2015-01-01 | 2019-12-08 | 750556 | SUNTRUST BANKS INC | override | conflict: sec_table has 1881551 Solidion Technology Inc. |
| SW | 2024-07-08 | 2026-12-31 | 2005951 | Smurfit Westrock plc | sec_table | check: reports in this period are named smur-* |
| SYY | 2015-01-01 | 2026-12-31 | 96021 | SYSCO CORP | override | conflict: sec_table has 2134688 Sysco Holdings Corp |
| TDC | 2015-01-01 | 2017-06-18 | 816761 | TERADATA CORP /DE/ | sec_table | check: company was renamed on 2026-12-02, after the interval ended |
| TE | 2015-01-01 | 2016-06-30 | 350563 | TECO ENERGY INC | override | conflict: sec_table has 1992243 T1 Energy Inc. |
| VIAC | 2019-12-05 | 2022-02-16 | 813828 | Paramount Global | override | conflict: alias has 2041610 Skydance Corp |
| VYLR | 2026-10-01 | 2026-12-31 | 2128626 | Vylor Inc. | sec_table | only 1 of about 2 periodic reports while in the index |
| XOM | 2015-01-01 | 2026-06-30 | 34088 | EXXON MOBIL CORP | override | conflict: sec_table has 2115436 ExxonMobil Holdings Corp |
| XRX | 2015-01-01 | 2019-07-30 | 108772 | XEROX CORP | override | conflict: sec_table has 1770450 Xerox Holdings Corp |

## 同一 CIK 同时在池、但没有写进 share_classes.yaml 的股票

无。

## CIK 在区间内变化过的代码（要核对价格归属）

- APA：6769 → 1841666；price_valid_from.yaml 里没有这一只
- AVGO：1441634 → 1649338 → 1730168；price_valid_from.yaml 里没有这一只
- BG：1144519 → 1996862；price_valid_from.yaml 里没有这一只
- BHGE：808362 → 1701605；price_valid_from.yaml 里没有这一只
- BLK：1364742 → 2012383；price_valid_from.yaml 里没有这一只
- CI：701221 → 1739940；price_valid_from.yaml 里没有这一只
- DD：30554 → 1666700；价格从 2017-09-01 起有效
- DIS：1001039 → 1744489；price_valid_from.yaml 里没有这一只
- DOW：29915 → 1751788；price_valid_from.yaml 里没有这一只
- DXC：23082 → 1688568；price_valid_from.yaml 里没有这一只
- FOX：1308161 → 1754301；price_valid_from.yaml 里没有这一只
- FOXA：1308161 → 1754301；price_valid_from.yaml 里没有这一只
- FTI：1135152 → 1681459；price_valid_from.yaml 里没有这一只
- GOOG：1288776 → 1652044；price_valid_from.yaml 里没有这一只
- GOOGL：1288776 → 1652044；price_valid_from.yaml 里没有这一只
- IR：1466258 → 1699150；价格从 2020-03-02 起有效
- LLL：1056239 → 1039101；price_valid_from.yaml 里没有这一只
- MYL：69499 → 1623613；price_valid_from.yaml 里没有这一只
- SNDK：1000180 → 2023554；price_valid_from.yaml 里没有这一只
- WRK：1636023 → 1732845；price_valid_from.yaml 里没有这一只
- XOM：34088 → 2115436；price_valid_from.yaml 里没有这一只
- XRX：108772 → 1770450；price_valid_from.yaml 里没有这一只

## 没有 CIK 的 2 只

有价格：FRC

没有价格：SBNY
