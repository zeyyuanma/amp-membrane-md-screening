#!/usr/bin/env python3
"""paired_amide_acid_n8_local.py — AMP7 amide vs acid n=8 配对(正本#2附注实算, 2026-12-15)

口径: scorer_fix_v2/stats_core.py 冻结实现——pair_by_replica(副本ID配对) +
  boot_ci_paired(seed=20261126) + perm_p_paired_two_sided(精确枚举 2^8=256)。
数据: gpu_md/v2_cache/D_amp7/(acid 与 amide 双膜各 n=8, rsync 自 <gpu-server>)。
背景: 12-05 真菌族表跑时 acid 仅 n=4(配对缺位4副本), 现缓存已齐 r05-08 → 本地补算 n=8 对。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scorer_fix_v2"))
from stats_core import (load_cache_group, mval, pair_by_replica,  # noqa: E402
                        boot_ci_paired, perm_p_paired_two_sided)

CACHE_ROOT = os.path.join(HERE, "..", "gpu_md", "v2_cache")
METRICS = {
    "plant": ["thickness", "APL", "contacts_PO4", "contacts_STER", "P2_DLPC"],
    "fungal": ["thickness", "APL", "contacts_PO4", "contacts_STER", "P2_POPC"],
}


def load_multi(sub_pattern_pairs, side):
    g = {}
    for sub, pat in sub_pattern_pairs:
        g.update(load_cache_group(os.path.join(CACHE_ROOT, sub), pat.format(side=side)))
    return g


AMIDE_LOC = [("D_amp7", "AMP7_amide_{side}_r0[1-4].json"),
             ("BATCH2", "AMP7_amide_{side}_r0[1-4].json"),
             ("GRAY_P2", "AMP7_amide_{side}_r0[5-8].json")]

print("| 膜 | 指标 | n对 | 配对差(amide−acid) | CI95 | 配对p(法) | 判定 |")
print("|---|---|---|---|---|---|---|")
for side in ("plant", "fungal"):
    acid = load_multi([("D_amp7", "AMP7_acid_{side}_r0[1-8].json")], side)
    amide = load_multi(AMIDE_LOC, side)
    print(f"<!-- {side}: acid n={len(acid)} amide n={len(amide)} -->")
    assert len(acid) == 8 and len(amide) == 8, f"{side} 副本数非8: {len(acid)}/{len(amide)}"
    for m in METRICS[side]:
        da = {k: mval(r, m) for k, r in amide.items()}
        db = {k: mval(r, m) for k, r in acid.items()}
        pairs, una, unb = pair_by_replica(da, db)
        diffs = np.array([da[a] - db[b] for a, b in pairs], dtype=float)
        diffs = diffs[~np.isnan(diffs)]
        lo, hi = boot_ci_paired(diffs)
        p, method, np_ = perm_p_paired_two_sided(diffs)
        sig = "不可分" if p >= 0.05 or (lo < 0 < hi) else "分离"
        print(f"| {side} | {m} | {len(diffs)} | {diffs.mean():+.4f} | "
              f"[{lo:+.4f},{hi:+.4f}] | {p:.4f}({method},N={np_}) | {sig} |")
