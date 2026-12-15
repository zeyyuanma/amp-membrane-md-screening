#!/usr/bin/env python3
"""test_stats_core.py — 统计核心回归测试(手算样例优先, v4 执行令 §2.4)"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stats_core as sc  # noqa: E402


# ── #2 Holm ────────────────────────────────────────────────────────
def test_holm_audit_golden():
    """审计合成测试 T12 金标准: p=[.01,.02,.30,.31]。
    旧版(无单调化)返回 [.04,.06,.60,.31] 非法; 正确=[.04,.06,.60,.60]。"""
    assert sc.holm([0.01, 0.02, 0.30, 0.31]) == pytest.approx([0.04, 0.06, 0.60, 0.60])


def test_holm_monotone_and_capped():
    rng = np.random.default_rng(7)
    for _ in range(50):
        p = rng.random(20)
        adj = np.array(sc.holm(p))
        sp = np.sort(adj)
        assert np.all(np.diff(sp) >= -1e-12), "Holm 校正值必须单调不降"
        assert np.all(adj <= 1.0 + 1e-12)
        assert np.all(adj >= p - 1e-12), "校正不得小于该元素自身的原始 p"


def test_holm_single_and_empty():
    assert sc.holm([0.3]) == [0.3]
    assert sc.holm([]) == []


def test_bh():
    q = sc.bh([0.01, 0.02, 0.30, 0.31])
    assert q == pytest.approx([0.04, 0.04, 0.31, 0.31])


# ── #1 ddof ───────────────────────────────────────────────────────
def test_sem_ddof1_ratio_n4():
    """v4 执行令 §2.4 手算校验点: n=4 时 SEM(ddof=1)/SEM(ddof=0)=sqrt(4/3)≈1.1547
    (SEM 增 15.5%, 不是 7%)。"""
    x = np.array([1.0, 2.0, 3.5, 4.0])
    s1 = sc.sem(x)
    s0 = float(np.std(x, ddof=0) / 2.0)
    assert s1 / s0 == pytest.approx(math.sqrt(4 / 3), rel=1e-12)
    assert s1 / s0 == pytest.approx(1.1547, abs=1e-4)


def test_sem_small_n():
    assert math.isnan(sc.sem([1.0]))
    assert sc.sem([1.0, 2.0, 3.0, 4.0, 100.0]) > 0


# ── #3 置换检验 ────────────────────────────────────────────────────
def test_perm_exact_small_bruteforce():
    """4 vs 4: C(8,4)=70 精确枚举, 与独立暴力实现对拍。"""
    a = [4.05, 4.06, 4.07, 4.04]
    b = [4.11, 4.10, 4.12, 4.10]
    p, method, nperm = sc.perm_p_two_sided(a, b)
    assert method == "exact" and nperm == 70
    # 独立暴力(不共享代码路径)
    import itertools
    pool = np.array(a + b)
    obs = abs(np.mean(a) - np.mean(b))
    cnt = 0
    for idx in itertools.combinations(range(8), 4):
        m = np.zeros(8, bool)
        m[list(idx)] = True
        if abs(pool[m].mean() - pool[~m].mean()) >= obs - 1e-12:
            cnt += 1
    assert p == pytest.approx(cnt / 70)


def test_perm_min_p_floor_n4v8():
    """n=4 vs 8: 完全分离时精确最小 p = 1/C(12,4) = 1/495 ≈ 0.00202。"""
    a = [10.0, 10.1, 10.2, 10.3]
    b = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    p, method, nperm = sc.perm_p_two_sided(a, b)
    assert method == "exact" and nperm == 495
    assert p == pytest.approx(1 / 495)


def test_perm_identical_groups_p_large():
    a = [1.0, 1.1, 0.9, 1.05]
    b = [1.0, 1.1, 0.9, 1.05, 0.95, 1.02, 1.08, 0.98]
    p, method, _ = sc.perm_p_two_sided(a, b)
    assert method == "exact"
    assert p > 0.5


def test_perm_paired_min_p_n4():
    """v4 §2.4: 4 对配对精确最小 p=0.125(2/16)——出现更小 p=帧/肽被当独立重复。"""
    d = [0.5, 0.7, 0.6, 0.8]  # 全同号, 置换翻转到全反号才达 |obs|
    p, method, nperm = sc.perm_p_paired_two_sided(d)
    assert method == "exact" and nperm == 16
    assert p == pytest.approx(2 / 16)
    assert p == pytest.approx(0.125)


def test_perm_paired_zero_diff_p1():
    p, _m, _n = sc.perm_p_paired_two_sided([0.0, 0.0, 0.0, 0.0])
    assert p == 1.0


# ── bootstrap CI ──────────────────────────────────────────────────
def test_boot_ci_known_shift():
    """手算样例: a=恒 10, b=恒 9 → 差恒 1, CI=[1,1](退化)。"""
    lo, hi = sc.boot_ci_diff([10, 10, 10, 10], [9, 9, 9, 9], nboot=100)
    assert lo == hi == pytest.approx(1.0)


def test_boot_ci_seeded_reproducible():
    a = list(np.random.default_rng(1).normal(0, 1, 8))
    b = list(np.random.default_rng(2).normal(1, 1, 8))
    r1 = sc.boot_ci_diff(a, b, seed=42)
    r2 = sc.boot_ci_diff(a, b, seed=42)
    assert r1 == r2


# ── #5 TOST ───────────────────────────────────────────────────────
def test_tost_pass_fail_hand_example():
    """手算: 差恒 +0.001, 界 0.01 → 90%CI=[.001,.001] 落界内=等效;
    差恒 +0.02 → 落界外=不等效。"""
    ok, lo, hi = sc.tost_bootstrap([5.001] * 4, [5.0] * 8, 0.01)
    assert ok and lo == pytest.approx(0.001) and hi == pytest.approx(0.001)
    bad, _lo, _hi = sc.tost_bootstrap([5.02] * 4, [5.0] * 8, 0.01)
    assert not bad


def test_tost_invalid_bound():
    ok, lo, hi = sc.tost_bootstrap([1, 2], [1.5, 2.5], 0.0)
    assert not ok and math.isnan(lo)


def test_equivalence_bound_rule():
    """冻结规则: 界=25%×|melittin效应|。"""
    assert sc.equivalence_bound(-0.052) == pytest.approx(0.013)
    assert sc.equivalence_bound(0.0074) == pytest.approx(0.00185, rel=1e-3)
    assert sc.equivalence_bound(0.0) == 0.0


# ── #4 副本 ID 配对 ────────────────────────────────────────────────
def test_replica_id():
    assert sc.replica_id("PT23_plant_r03") == 3
    assert sc.replica_id("r12_xtc") == 12
    assert sc.replica_id("no_replica_here") is None


def test_pair_by_replica_shuffled_orders():
    """审计: 旧版按 glob 顺序对位, PT23=[r02,r01,r03,r04] vs tag=[r01,r02,r04,r03]
    副本号对上 0/4。按 ID 配对必须 4/4 且与插入顺序无关。"""
    a = {f"PT23_plant_{r}": r for r in ["r02", "r01", "r03", "r04"]}
    b = {f"PT23-tag_plant_{r}": r for r in ["r01", "r02", "r04", "r03"]}
    pairs, ua, ub = sc.pair_by_replica(a, b)
    got_a = [x for x, _ in pairs]
    got_b = [y for _, y in pairs]
    assert [sc.replica_id(x) for x in got_a] == [1, 2, 3, 4]
    assert [sc.replica_id(y) for y in got_b] == [1, 2, 3, 4]
    assert not ua and not ub


def test_pair_by_replica_missing():
    a = {"c_r01": 1, "c_r02": 2, "c_r03": 3}
    b = {"t_r01": 1, "t_r03": 3, "t_r04": 4}
    pairs, ua, ub = sc.pair_by_replica(a, b)
    assert len(pairs) == 2
    assert ua == ["c_r02"]
    assert ub == ["t_r04"]


def test_pair_by_replica_no_id_never_positional():
    """无副本号条目绝不按位置对位。"""
    a = {"alpha": 1}
    b = {"beta": 9}
    pairs, ua, ub = sc.pair_by_replica(a, b)
    assert pairs == [] and "alpha" in ua and "beta" in ub


# ── 轨迹重复检测(测试类7支撑) ─────────────────────────────────────
def test_dup_detect():
    rec1 = {"thickness": [4.0, 0.1, 10], "APL": [0.6, 0.01, 10]}
    rec_dup = {"thickness": [4.0, 0.1, 10], "APL": [0.6, 0.01, 10]}
    rec_other = {"thickness": [4.1, 0.1, 10], "APL": [0.6, 0.01, 10]}
    dups = sc.dup_detect({"a_r01": rec1, "a_r02": rec_dup, "a_r03": rec_other})
    assert dups == [("a_r01", "a_r02")]


# ── 收敛(§2.3 新口径) ─────────────────────────────────────────────
def test_converged_flat_vs_step():
    flat = np.full(100, 4.0) + np.random.default_rng(3).normal(0, 0.01, 100)
    assert sc.converged_halfwindow(flat) is True
    step = np.concatenate([np.full(50, 4.0), np.full(50, 5.0)])  # 半窗差 1.0
    assert sc.converged_halfwindow(step) is False
    assert sc.converged_halfwindow([1.0, 2.0]) is None  # 太短


# ── #6 充分性 ─────────────────────────────────────────────────────
def test_sufficiency_no_hardcoded_true():
    """旧版第三条件是字面量 True; 新版必须真的检查收敛与域。"""
    assert sc.sufficiency(True, 1.0, True) is True
    assert sc.sufficiency(True, 0.5, True) is False   # 收敛不足
    assert sc.sufficiency(True, 1.0, False) is False  # 域外
    assert sc.sufficiency(False, 1.0, True) is False  # 未检出/未等效
    assert sc.sufficiency(True, None, True) is False  # 无收敛信息


# ── 方向表 ────────────────────────────────────────────────────────
def test_stronger_side():
    assert sc.stronger_side(-0.05, "thickness", "cand", "bare") == "cand"  # 越薄越强
    assert sc.stronger_side(+0.10, "contacts_PO4", "cand", "bare") == "cand"
    assert sc.stronger_side(+0.02, "P2_DLPC", "cand", "bare") == "bare"
    assert sc.stronger_side(0.0, "APL", "a", "b") == "不分"


def test_mval_tuple_or_float():
    assert sc.mval({"x": [1.5, 0.1, 8]}, "x") == 1.5
    assert sc.mval({"x": 2.5}, "x") == 2.5
    assert math.isnan(sc.mval({"x": None}, "x"))
    assert math.isnan(sc.mval({}, "x"))
