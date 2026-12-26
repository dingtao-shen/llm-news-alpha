"""第二轮的常数（docs/plan.md 第三部分，2026-12-26 用户确认，不要改）。样本分段沿用 common/periods.py。"""
from __future__ import annotations

SP500, SMID_FREE, SMID = "edgar8k", "edgar8k_smid", "edgar8k_smid_full"      # 数据集：S&P 500、中小盘免费阶段、中小盘含退市股

# 16.1、16.5：文本价值从 2017 年开始有样本外预测；2018–2019 年选消化速度模型的版本
VALUE_YEARS = tuple(range(2017, 2027))
EVAL_YEARS = tuple(range(2018, 2024))
SELECTION_YEARS = (2020, 2021, 2022, 2023)
DESIGN_YEARS = (2018, 2019)

# 16.2：股票池，季度初按当时已知的信息判断
MIN_MCAP, MIN_PRICE, MIN_ADV = 3e8, 5.0, 2e6
SHELL_SIC, BIOTECH_SIC = 6770, (2834, 2836)

# 16.1、16.3：这个时刻起受理的申报来不及在当天收盘建仓
LAST_ENTRY = (15, 30)
MAIN_DRIFT = "drift_1_5"

# 16.6：单边成本下限（基点）与年化融券费
FLOOR_SP500, FLOOR_LARGER, FLOOR_SMALLER = 3.0, 5.0, 10.0
BORROW, SPREAD_DAYS = 0.003, 63

# R1、R3：取舍规则，(月均 Rank IC 至少提高多少, 至少几年提高)
KEEP, KEEP_YEARS = 0.005, 4                    # T3–T6、U2 换 U3：六年里至少四年
LATE_KEEP, LATE_YEARS = 0.005, 3               # 2019 年版换 2013 年版：四年里至少三年
LLAMA_KEEP, LLAMA_YEARS = 0.01, 3              # LLaMA3 列为确认期次要规格

# 第 17 节：判定门
GATE_2A_IC, GATE_2C_IC = 0.12, 0.15
GATE_2B = {"coverage": 0.85, "ar_peak": 0.60, "parsed": 0.97}
GATE_2D_T, GATE_2E_T = 2.0, 1.65
PLACEBO_RUNS, PLACEBO_MAX = 20, 1
