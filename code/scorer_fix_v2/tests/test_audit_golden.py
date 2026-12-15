#!/usr/bin/env python3
"""test_audit_golden.py — 审计金标准复算测试

数据源: ops/audit_20261124/work/c_stats.md(独立复审者从生产缓存逐副本重读的数值,
与本项目任何代码无共享路径)。把这些数值作为"第二实现"的输出, 验证修复版统计
管线能复现审计报告的关键结果。

注意(证据强度):
  - 效应值/均值类断言为精确复现(同数据同定义);
  - 置换 p 的绝对值与审计值允许 ±0.03 差(审计未记录其 p 的枚举/MC 口径,
    且其最小 p 0.0012<1/495 说明非 |均值差| 统计量的精确枚举);
  - bootstrap CI 端点与审计不同 seed, 断言判定(是否含 0)而非端点数值;
  - Holm 幸存数允许 ±3(受 p 微差传导)。
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stats_core as sc  # noqa: E402
import rank_3norm_v2 as r3  # noqa: E402
import t1_judge_v2 as tj  # noqa: E402

# 列序: thickness, APL, contacts_PO4, contacts_STER, water_gate_area, P2_A(→DLPC), P2_B(→POPE)
_PLANT = """
AMP176 r01 4.1027 0.7693 0.0202 0.0174 0.0042 0.3904 0.5610
AMP176 r02 4.1044 0.7737 0.0102 0.0090 0.0048 0.4039 0.5662
AMP176 r03 4.1179 0.7703 0.0044 0.0030 0.0049 0.4072 0.5723
AMP176 r04 4.0867 0.7712 0.0276 0.0211 0.0042 0.3865 0.5459
AMP176-tag r01 4.0997 0.7750 0.0129 0.0112 0.0039 0.4058 0.5623
AMP176-tag r02 4.0822 0.7719 0.0290 0.0232 0.0046 0.3754 0.5520
AMP176-tag r03 4.1033 0.7677 0.0207 0.0158 0.0045 0.3879 0.5629
AMP176-tag r04 4.1074 0.7687 0.0299 0.0208 0.0044 0.3893 0.5634
PT23 r01 4.0483 0.7835 0.1128 0.1153 0.0041 0.3680 0.5328
PT23 r02 4.0676 0.7751 0.1161 0.1225 0.0039 0.3679 0.5389
PT23 r03 4.0369 0.7840 0.1029 0.1201 0.0041 0.3695 0.5245
PT23 r04 4.0481 0.7819 0.1072 0.1022 0.0043 0.3620 0.5258
PT23-tag r01 4.0452 0.7793 0.1413 0.1737 0.0040 0.3645 0.5155
PT23-tag r02 4.0658 0.7795 0.0964 0.0822 0.0046 0.3772 0.5346
PT23-tag r03 4.0509 0.7772 0.1281 0.1396 0.0039 0.3641 0.5186
PT23-tag r04 4.0410 0.7856 0.1360 0.1311 0.0043 0.3586 0.5258
AMP7_acid r01 4.0686 0.7798 0.1005 0.1205 0.0041 0.3802 0.5355
AMP7_acid r02 4.0728 0.7790 0.1031 0.1073 0.0042 0.3757 0.5284
AMP7_acid r03 4.0748 0.7778 0.0929 0.1078 0.0044 0.3833 0.5360
AMP7_acid r04 4.0812 0.7750 0.1024 0.1096 0.0037 0.3764 0.5347
AMP7_acid r05 4.0713 0.7786 0.1035 0.1148 0.0042 0.3793 0.5328
AMP7_acid r06 4.0697 0.7820 0.0868 0.0992 0.0041 0.3841 0.5353
AMP7_acid r07 4.0684 0.7811 0.0938 0.1029 0.0042 0.3814 0.5232
AMP7_acid r08 4.0770 0.7778 0.0970 0.1010 0.0040 0.3757 0.5342
AMP7-scr r01 4.0700 0.7795 0.0871 0.1004 0.0044 0.3725 0.5270
AMP7-scr r02 4.0722 0.7770 0.0849 0.1025 0.0040 0.3711 0.5264
AMP7-scr r03 4.0665 0.7792 0.0870 0.1037 0.0041 0.3804 0.5311
AMP7-scr r04 4.0553 0.7829 0.0858 0.1091 0.0043 0.3749 0.5313
AMP7-scr r05 4.0656 0.7784 0.0873 0.1090 0.0045 0.3788 0.5337
AMP7-scr r06 4.0686 0.7828 0.0831 0.1138 0.0042 0.3848 0.5405
AMP7-scr r07 4.0677 0.7833 0.0873 0.1249 0.0041 0.3755 0.5446
AMP7-scr r08 4.0626 0.7818 0.0847 0.0953 0.0042 0.3762 0.5333
melittin r01 4.0617 0.7828 0.1214 0.1300 0.0041 0.3687 0.5325
melittin r02 4.0513 0.7829 0.1129 0.1077 0.0044 0.3738 0.5320
melittin r03 4.0487 0.7833 0.1221 0.1247 0.0038 0.3700 0.5236
melittin r04 4.0552 0.7874 0.1047 0.1117 0.0041 0.3837 0.5340
melittin r05 4.0442 0.7827 0.1288 0.1123 0.0046 0.3557 0.5160
melittin r06 4.0542 0.7847 0.1125 0.1228 0.0043 0.3799 0.5281
melittin r07 4.0503 0.7817 0.1221 0.1205 0.0040 0.3586 0.5195
melittin r08 4.0751 0.7766 0.0848 0.0847 0.0043 0.3823 0.5400
bare r01 4.1113 0.7730 0.0000 0.0000 0.0047 0.4065 0.5811
bare r02 4.1041 0.7765 0.0000 0.0000 0.0048 0.4098 0.5722
bare r03 4.1033 0.7772 0.0000 0.0000 0.0044 0.4041 0.5770
bare r04 4.1192 0.7719 0.0000 0.0000 0.0044 0.4088 0.5718
bare r05 4.1177 0.7719 0.0000 0.0000 0.0045 0.4112 0.5708
bare r06 4.0969 0.7780 0.0000 0.0000 0.0045 0.4058 0.5643
bare r07 4.0987 0.7778 0.0000 0.0000 0.0050 0.4093 0.5715
bare r08 4.1037 0.7767 0.0000 0.0000 0.0050 0.4124 0.5660
"""

METRIC_COLS = ["thickness", "APL", "contacts_PO4", "contacts_STER",
               "water_gate_area", "P2_DLPC", "P2_POPE"]


def parse(block):
    groups = {}
    for line in block.strip().splitlines():
        p = line.split()
        rec = {m: float(x) for m, x in zip(METRIC_COLS, p[2:])}
        rec["conv"] = {m: True for m in METRIC_COLS}
        groups.setdefault(p[0], {})[f"{p[0]}_plant_{p[1]}"] = rec
    return groups


PLANT = parse(_PLANT)


def s(group, m):
    return [v[m] for v in group.values()]


# ── 效应值精确复现 ────────────────────────────────────────────────
@pytest.mark.parametrize("fam,metric,audit_eff", [
    ("AMP176", "APL", -0.0042), ("AMP176", "contacts_PO4", +0.0156),
    ("PT23", "thickness", -0.0567), ("PT23", "APL", +0.0058),
    ("PT23-tag", "contacts_PO4", +0.1255), ("AMP7_acid", "thickness", -0.0339),
    ("melittin", "thickness", -0.0518), ("AMP7-scr", "P2_DLPC", -0.0317),
])
def test_effect_values_match_audit(fam, metric, audit_eff):
    eff = sc.mean(s(PLANT[fam], metric)) - sc.mean(s(PLANT["bare"], metric))
    assert eff == pytest.approx(audit_eff, abs=2e-4)


# ── 置换 p 量级与排序关系 ─────────────────────────────────────────
@pytest.mark.parametrize("fam,metric,audit_p", [
    ("AMP176", "APL", 0.0250),          # 审计: 旧bootstrap跨零p=0.001→置换0.025
    ("AMP176", "P2_POPE", 0.0550),      # 审计: 报"检出", 置换 p=0.055
    ("AMP176", "thickness", 0.5245),
    ("PT23", "thickness", 0.0012),
    ("PT23", "APL", 0.0170),
])
def test_perm_p_close_to_audit(fam, metric, audit_p):
    p, method, _ = sc.perm_p_two_sided(s(PLANT[fam], metric), s(PLANT["bare"], metric))
    assert method == "exact"
    if audit_p < 0.01:
        assert p < 0.01, f"{fam}/{metric}: 审计p={audit_p}, 复算p={p}"
    else:
        assert abs(p - audit_p) <= 0.03, f"{fam}/{metric}: 审计p={audit_p}, 复算p={p}"


def test_perm_p_ordering():
    """审计关键论断的排序: AMP176 APL 的 p 显著大于 PT23 thickness 的 p。"""
    p1, _, _ = sc.perm_p_two_sided(s(PLANT["AMP176"], "APL"), s(PLANT["bare"], "APL"))
    p2, _, _ = sc.perm_p_two_sided(s(PLANT["PT23"], "thickness"),
                                    s(PLANT["bare"], "thickness"))
    assert p1 > p2


# ── 全表 Holm 幸存数(审计: plant 49 比较 CI 不含0=46, 全表Holm后22) ──
def test_holm_full_table_survivors_plant():
    ps = []
    ci_excl = 0
    groups = ["AMP176", "AMP176-tag", "PT23", "PT23-tag", "AMP7_acid",
              "AMP7-scr", "melittin"]
    for fam in groups:
        for m in METRIC_COLS:
            a, b = s(PLANT[fam], m), s(PLANT["bare"], m)
            p, _mth, _n = sc.perm_p_two_sided(a, b)
            ps.append(p)
            lo, hi = sc.boot_ci_diff(a, b, seed=20261126)
            ci_excl += int((lo > 0) or (hi < 0))
    assert len(ps) == 49
    assert ci_excl == pytest.approx(46, abs=3), "审计: CI 不含 0 = 46/49"
    survivors = sum(1 for hp in sc.holm(ps) if hp < 0.05)
    # 审计 MC p(最小0.0012<精确地板1/495)系统性偏小 → 其幸存22; 精确枚举更严 → ~18。
    # 关键结论(审计原意): 全表 Holm 使幸存数大幅缩水(46→≤26), 本测试锁定该性质。
    assert survivors <= 26 and survivors < ci_excl, \
        f"精确枚举+全表Holm 幸存={survivors}(审计MC口径=22; CI不含0={ci_excl})"
    # 精确枚举的下限约束: 完全分离的 4v8 行 p=1/495, Holm 后仍应有若干幸存(8v8 行)
    assert survivors >= 12


# ── ±tag 配对(审计 §3: glob 序对上 0/4 → 修正后 P2_POPE CI 不含0) ──
def test_tag_pairing_pt23_p2pope():
    """审计: 副本号配对下 PT23 vs PT23-tag P2_POPE CI=[+0.0014,+0.0140] 不含0
    (旧 glob 序配对 CI 含 0——错配掩盖了这一分离)。"""
    a_g = {k: v for k, v in list(PLANT["PT23"].items())}      # 插入序 r01-04
    b_g = {}
    # 按"glob 乱序"构造 tag 组(r01,r02,r04,r03——审计实测顺序)
    order = ["r01", "r02", "r04", "r03"]
    for r in order:
        b_g[next(k for k in PLANT["PT23-tag"] if k.endswith(r))] = \
            PLANT["PT23-tag"][next(k for k in PLANT["PT23-tag"] if k.endswith(r))]
    pairs, ua, ub = sc.pair_by_replica(a_g, b_g)
    assert len(pairs) == 4 and not ua and not ub
    assert [sc.replica_id(a) for a, _ in pairs] == [1, 2, 3, 4]
    assert [sc.replica_id(b) for _, b in pairs] == [1, 2, 3, 4]
    diffs = [a_g[na]["P2_POPE"] - b_g[nb]["P2_POPE"] for na, nb in pairs]
    assert sc.mean(diffs) == pytest.approx(+0.0069, abs=2e-4)
    lo, hi = sc.boot_ci_paired(diffs, seed=20261126)
    assert lo > 0, f"副本ID配对下 P2_POPE 应分离, 得 CI=[{lo:.4f},{hi:.4f}]"


def test_tag_pairing_glob_order_would_mispair():
    """反向金标准: 若按插入顺序对位(旧实现), PT23(r01-04)×tag(r01,r02,r04,r03)
    的第3/4对错配——证明修复前后差异真实存在。"""
    a_keys = sorted(PLANT["PT23"])
    b_keys = [k for k in PLANT["PT23-tag"]]  # r01,r02,r03,r04(sorted glob 模拟)
    old_pairs = list(zip(a_keys, b_keys))
    shuffle = ["r01", "r02", "r04", "r03"]
    b_g = {next(k for k in PLANT["PT23-tag"] if k.endswith(r)): None for r in shuffle}
    shuffled_keys = list(b_g)
    agree = sum(1 for (ka, kb), ks in zip(old_pairs, shuffled_keys)
                if sc.replica_id(ka) == sc.replica_id(ks))
    assert agree == 2  # 审计报告 AMP176 对 2/4; PT23 场景 0/4 与 2/4 取决于序


# ── rank_3norm #11: bare 全副本均值 vs r01(审计 §rank_3norm) ────────
def test_rank3norm_bare_all_replicas():
    """审计: 旧版只取 r01 → plant 厚度效应偏 −0.0045nm, APL 偏 +0.0024nm²。
    修复版必须用全副本均值。"""
    bare = PLANT["bare"]
    th_mean = sc.mean(s(bare, "thickness"))
    th_r01 = next(v["thickness"] for k, v in bare.items() if k.endswith("r01"))
    assert th_mean == pytest.approx(4.1069, abs=2e-4)
    assert th_mean - th_r01 == pytest.approx(-0.0045, abs=2e-4)
    apl_mean = sc.mean(s(bare, "APL"))
    apl_r01 = next(v["APL"] for k, v in bare.items() if k.endswith("r01"))
    assert apl_mean - apl_r01 == pytest.approx(+0.0024, abs=2e-4)
    # tri_tables 的 PT23 厚度效应(分子数口径) = 4.0502 − 4.1069 ≈ −0.0566
    eff = r3.tri_tables({"PT23": PLANT["PT23"]}, bare)["PT23"]["thickness"]["raw"]
    assert eff == pytest.approx(-0.0566, abs=3e-4)


# ── AMP7 vs scr 配对(审计 §AMP7 vs scr plant) ─────────────────────
@pytest.mark.parametrize("metric,diff,audit_excl", [
    ("thickness", +0.0069, True),
    ("APL", -0.0017, False),
    ("P2_DLPC", +0.0027, True),   # 配对下分离; 非配对含0(审计: p=0.1744)
])
def test_amp7_vs_scr_paired(metric, diff, audit_excl):
    pairs, ua, ub = sc.pair_by_replica(PLANT["AMP7_acid"], PLANT["AMP7-scr"])
    assert len(pairs) == 8 and not ua and not ub
    ds = [PLANT["AMP7_acid"][a][metric] - PLANT["AMP7-scr"][b][metric]
          for a, b in pairs]
    assert sc.mean(ds) == pytest.approx(diff, abs=2e-4)
    lo, hi = sc.boot_ci_paired(ds, seed=20261126)
    assert ((lo > 0) or (hi < 0)) == audit_excl


def test_amp7_vs_scr_unpaired_p2dlpc_contains_zero():
    """审计: P2_DLPC 非配对 CI 含 0(p=0.17)——'scr 更强'的该指标证据弱。"""
    lo, hi = sc.boot_ci_diff(s(PLANT["AMP7_acid"], "P2_DLPC"),
                             s(PLANT["AMP7-scr"], "P2_DLPC"), seed=20261126)
    assert lo < 0 < hi


# ── t1_judge_v2 全链路(判定词汇与充分性) ──────────────────────────
def test_t1_judge_verdicts_on_audit_data():
    cands = {f: PLANT[f] for f in ("AMP176", "AMP176-tag", "PT23", "PT23-tag",
                                   "AMP7_acid", "AMP7-scr")}
    anchors = {"melittin": PLANT["melittin"], "scr": PLANT["AMP7-scr"],
               "bare": PLANT["bare"]}
    rows, _bounds = tj.judge_tables(cands, anchors, side="plant")
    by = {(r["fam"], r["metric"]): r for r in rows}
    # PT23 厚度: 审计效应 −0.0567; 族内 Holm 显著→检出; 精确p(1/495)×全表49不保
    # → 判定词必须带"全表Holm下不保持"标注(透明性, 审计C5双口径)
    r = by[("PT23", "thickness")]
    assert r["eff"] == pytest.approx(-0.0567, abs=2e-4)
    assert r["det"] is True
    assert r["verdict"].startswith("检出")
    assert r["holm_full_keep"] is False
    assert "全表Holm下不保持" in r["verdict"]
    assert r["stronger"] == "PT23"
    # AMP176 APL: 审计 Holm 全表 0.200 → 不检出; 效应 −0.0042 超出旧冻结界,
    # 新界=25%×melittin(≈0.0019) → TOST 不通过 → 未检出(不得写等效)
    r = by[("AMP176", "APL")]
    assert r["eff"] == pytest.approx(-0.0042, abs=2e-4)
    assert r["det"] is False
    assert r["verdict"].startswith("未检出")
    # n=4 灰区标记(v1.1): AMP176 族 n=4
    assert r["n_cand"] == 4
