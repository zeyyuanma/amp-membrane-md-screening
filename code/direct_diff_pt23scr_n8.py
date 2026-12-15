#!/usr/bin/env python3
"""direct_diff_pt23scr_n8.py — PT23 vs PT23-scr n=8 直接差检验(正本#2 配套实算, 2026-12-15)

口径: 全部沿用 md_prep/scorer_fix_v2/stats_core.py 冻结实现——
  boot_ci_diff(percentile bootstrap, seed=20261126, 10000 次, 95%)
  perm_p_two_sided(双侧精确置换, seed=20261127; 8v8 时 C(16,8)=12870 全枚举)
数据: gpu_md/v2_cache/ 本地缓存(自 <gpu-server> rsync, md5 抽查一致)
  PT23     = C_tier1/PT23_{side}_r01-04   + GRAY_P1/PT23_{side}_r05-08
  PT23-scr = E_pt23scr/PT23-scr_v3_{side}_r01-04 + GRAY_P1/PT23-scr_{side}_r05-08
自校验: PT23 plant thickness 组均值应≈4.0509(n=8 主表效应-0.0560 vs bare 4.1069);
        scr plant ≈4.0932(效应-0.0137)。偏差>0.0002 nm 即中止。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scorer_fix_v2"))
from stats_core import (load_cache_group, group_series,  # noqa: E402
                        boot_ci_diff, perm_p_two_sided)

CACHE = os.path.join(HERE, "..", "gpu_md", "v2_cache")


def merge(patterns, side):
    g = {}
    for p in patterns:
        g.update(load_cache_group(CACHE, p.format(side=side)))
    return g


def series(group, metric):
    s = group_series(group, metric)
    return s[~__import__("numpy").isnan(s)]


METRICS = {
    "plant": ["thickness", "APL", "contacts_PO4", "contacts_STER", "P2_DLPC"],
    "fungal": ["thickness", "APL", "contacts_PO4", "contacts_STER", "P2_POPC"],
}
PT23_PAT = ["C_tier1/PT23_{side}_r0[1-4].json", "GRAY_P1/PT23_{side}_r0[5-8].json"]
SCR_PAT = ["E_pt23scr/PT23-scr_v3_{side}_r0[1-4].json", "GRAY_P1/PT23-scr_{side}_r0[5-8].json"]

rows = []
for side in ("plant", "fungal"):
    gA = merge(PT23_PAT, side)
    gS = merge(SCR_PAT, side)
    nA, nS = len(gA), len(gS)
    print(f"[{side}] PT23 n={nA}  PT23-scr n={nS}")
    assert nA == 8 and nS == 8, f"副本数非 8: {nA}/{nS}"
    # 自校验(仅 plant thickness 有主表对照)
    if side == "plant":
        mt = series(gA, "thickness").mean()
        ms = series(gS, "thickness").mean()
        assert abs(mt - 4.0509) < 2e-4, f"PT23 plant thickness 均值 {mt:.4f} != 4.0509"
        assert abs(ms - 4.0932) < 2e-4, f"scr plant thickness 均值 {ms:.4f} != 4.0932"
        print(f"  自校验通过: PT23 {mt:.4f} / scr {ms:.4f}")
    for m in METRICS[side]:
        a = series(gA, m)
        b = series(gS, m)
        diff = a.mean() - b.mean()
        lo, hi = boot_ci_diff(a, b)
        p, method, nperm = perm_p_two_sided(a, b)
        rows.append((side, m, diff, lo, hi, p, method, nperm))

print("\n| 膜 | 指标 | 差(PT23−scr) | CI95 | 置换p(法) | 判定 |")
print("|---|---|---|---|---|---|")
for side, m, diff, lo, hi, p, method, nperm in rows:
    sig = "检出(CI不含0)" if (lo > 0 or hi < 0) else "未检出"
    print(f"| {side} | {m} | {diff:+.4f} | [{lo:+.4f},{hi:+.4f}] | {p:.4f}({method},N={nperm}) | {sig} |")
