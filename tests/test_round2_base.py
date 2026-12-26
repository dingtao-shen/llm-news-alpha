"""第二轮的路径、常数、编码器登记表与行业分组。"""
import datetime as dt
import hashlib
import re

import pytest

from common import ROOT, _merge, load_paths
from common import round2 as r2
from common.encoders import Encoder, check_cutoff, check_snapshot, encoders
from common.industry import GROUPS, industry
from common.periods import CONFIRMATION_START, SELECTION


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.delenv("DATASET", raising=False)
    load_paths.cache_clear()
    yield
    load_paths.cache_clear()


def leaves(x):
    return [y for v in x.values() for y in leaves(v)] if isinstance(x, dict) else [x]


def products(p):
    """步骤会写的全部路径。"""
    return [*leaves(p["filings"]), *leaves(p["round2"]), *(p[k] for k in ("cik_map", "qlib_dir", "qlib_news_dir", "qlib_news_csv", "emb_dir", "agg_dir", "labels", "sue", "market_cap", "sec_dir", "pred_dir", "pca_dir", "results")),
            *(p["raw"][k] for k in ("edgar", "prices_csv", "universe", "membership"))]


@pytest.mark.parametrize("name", [r2.SMID_FREE, r2.SMID])
def test_small_cap_datasets_never_write_to_round_one(name):
    first, own = load_paths(), load_paths(name)
    round1 = [*leaves(first["filings"]), *(first[k] for k in ("cik_map", "qlib_dir", "qlib_news_dir", "qlib_news_csv", "emb_dir", "agg_dir", "labels", "sue", "market_cap", "sec_dir", "pred_dir", "pca_dir")),
              *(first["raw"][k] for k in ("edgar", "prices_csv", "universe", "membership")), "results/edgar"]
    clash = [(a, b) for a in products(own) for b in round1 if a == b or a.startswith(b + "/")]
    assert not clash and own["results"].startswith("results/round2/")
    assert own["survivor_only"] is (name == r2.SMID_FREE) and first["survivor_only"] is False


def test_round_two_outputs_for_the_sp500_are_new_directories():
    p = load_paths()
    assert all(x.startswith("/workspace/data/round2/") for x in leaves({k: v for k, v in p["round2"].items() if k != "results"})) and p["round2"]["results"] == "results/round2"
    free, full = load_paths(r2.SMID_FREE), load_paths(r2.SMID)
    assert free["round2"]["emb_dir"] == full["round2"]["emb_dir"] and free["round2"]["labels"] != full["round2"]["labels"] and "datasets" not in full


def test_a_misspelt_override_is_refused():
    with pytest.raises(KeyError, match="price_csv"):
        _merge({"raw": {"prices_csv": "a"}}, {"raw": {"price_csv": "b"}})


def test_constants_are_those_in_the_plan():
    plan = (ROOT / "docs/plan.md").read_text(encoding="utf-8")
    part = plan[plan.index("# 第三部分"):]
    for text in ("市值不低于 3 亿美元、股价不低于 5 美元、20 日平均成交额不低于 200 万美元", "S&P 500 为 3 个基点，中小盘较大一半 5 个，较小一半 10 个", "融券费按年化 0.3% 计", "月均 Rank IC 不低于 0.12", "月均 Rank IC 不低于 0.15",
                 "不低于应有公司-季度的 85%", "落在 d0 的比例不低于 60%", "① 毛价差 t ≥ 2", "t ≥ 1.65", "价差达到真实值的不超过 1 次", "月均 IC 至少提高 0.005，且六年里至少四年提高", "至少高 0.005，且四年里至少三年更高", "高 0.01 以上，且四年里至少三年更高"):
        assert text in part, text
    assert (r2.MIN_MCAP, r2.MIN_PRICE, r2.MIN_ADV) == (3e8, 5, 2e6) and (r2.FLOOR_SP500, r2.FLOOR_LARGER, r2.FLOOR_SMALLER, r2.BORROW) == (3, 5, 10, 0.003)
    assert (r2.GATE_2A_IC, r2.GATE_2C_IC, r2.GATE_2D_T, r2.GATE_2E_T, r2.PLACEBO_RUNS, r2.PLACEBO_MAX) == (0.12, 0.15, 2, 1.65, 20, 1) and r2.GATE_2B == {"coverage": 0.85, "ar_peak": 0.6, "parsed": 0.97}
    assert (r2.KEEP, r2.KEEP_YEARS, r2.LATE_KEEP, r2.LATE_YEARS, r2.LLAMA_KEEP, r2.LLAMA_YEARS) == (0.005, 4, 0.005, 3, 0.01, 3)
    assert r2.SELECTION_YEARS == tuple(range(SELECTION[0].year, SELECTION[1].year + 1)) and max(r2.EVAL_YEARS) < CONFIRMATION_START.year and max(r2.DESIGN_YEARS) < SELECTION[0].year


def test_encoders_match_the_plan_and_know_their_cutoff():
    e = encoders()
    plan = (ROOT / "docs/plan.md").read_text(encoding="utf-8")
    assert {k: v.role for k, v in e.items()} == {"pit4b_201312": "main", "pit4b_201912": "late", "llama3_base": "control"}
    for k in ("pit4b_201312", "pit4b_201912"):
        assert f"`{e[k].id}`，版本 `{e[k].revision[:7]}`" in plan
    assert all(h.startswith(("c9f44711", "b10a78f6")) for k in ("pit4b_201312", "pit4b_201912") for _, h in e[k].code) and all(re.fullmatch(r"[0-9a-f]{40}", v.revision) for v in e.values())
    check_cutoff("pit4b_201312", r2.VALUE_YEARS); check_cutoff("pit4b_201912", range(2020, 2027)); check_cutoff("llama3_base", (2024, 2025, 2026))
    for k, years in (("pit4b_201912", (2019, 2020)), ("llama3_base", r2.SELECTION_YEARS)):
        with pytest.raises(PermissionError, match="must not be tested"):
            check_cutoff(k, years)
        check_cutoff(k, years, control=True)


def test_snapshot_needs_weights_and_the_reviewed_code(tmp_path):
    e = Encoder("m", "a/b", "f" * 40, dt.date(2013, 12, 31), "main", 8, (("modeling.py", hashlib.sha256(b"x = 1").hexdigest()),))
    d = tmp_path / "models--a--b/snapshots" / e.revision; d.mkdir(parents=True)
    with pytest.raises(SystemExit, match="not in the local cache"):
        check_snapshot(e, tmp_path)
    (d / "model.safetensors").write_bytes(b"0"); (d / "modeling.py").write_bytes(b"x = 1")
    assert check_snapshot(e, tmp_path) == d
    (d / "extra.py").write_bytes(b"")
    with pytest.raises(SystemExit, match="extra.py"):
        check_snapshot(e, tmp_path)
    (d / "extra.py").unlink(); (d / "modeling.py").write_bytes(b"x = 2")
    with pytest.raises(SystemExit, match="differs"):
        check_snapshot(e, tmp_path)


def test_industry_groups():
    assert len(GROUPS) == 12 and industry(2834) == "chemicals_pharma" and industry(6021) == "banks" and industry(7372) == "business_services" and industry(None) == "other_services"
    assert {industry(s * 100) for s in range(1, 100)} == set(GROUPS)
