"""样本量下限：少于这些就不估计、不当断点、不建仓。集中在这里，只有小样本端到端（infra/e2e_small.py）在自己的进程里临时调低。"""
MIN_MONTH = 20          # Ridge 选 λ、报 Rank IC：一个月至少这么多事件（models/ridge_suffstats.py）
MIN_QUARTER = 30        # 事件研究：一个季度至少这么多事件才估计、才给下一季度当断点（analysis/event_study.py）
MIN_CLUSTERS = 10       # 事件研究：聚类标准误至少这么多类
MIN_SIDE = 5            # 组合：多空每边至少这么多只，否则当天空仓（analysis/longshort.py）
MIN_DF = 20             # TF-IDF：一个词至少出现在这么多篇里（text/bow_baseline.py）
