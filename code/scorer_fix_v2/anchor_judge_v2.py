#!/usr/bin/env python3
"""anchor_judge_v2.py — 锚判别力测试修复版(2026-11-26)

修复对照:
  #1 ddof: 全部 SEM/SD ddof=1(旧 anchor_judge_vF1 pack()/agg() 用默认 ddof=0)
  #2 Holm: 判定层补 Holm(旧版无多重比较处理)
  附带: 效应有符号化输出(旧 boot() 用 abs——方向信息丢失, 审计 D4.6);
        冻结 §3 幅度规则(≥2×SEM_eff / ≤1×SEM_eff)不变——幅度规则本身用 |效应|。

输入: collect_v2 产出的 JSON cache 目录(melittin/scr/bare 三组)。
输出: 锚判别力报告(测量层+机械判定层+等效界表), 不写结论叙事。
用法:
  python3 anchor_judge_v2.py --mel <dir> --scr <dir> --bare <dir> --out <md> [--label plant]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_core import (  # noqa: E402
    DOMAIN_NOTE, EVENT_NOTE, N4_CONFIDENCE_NOTE, SHARED_BASELINE_NOTE,
    equivalence_bound, holm, load_cache_group, mean, mval, sem, sem_eff,
)

SEED = 20261126
KEYS = ["APL", "thickness", "contacts_PO4", "contacts_STER",
        "water_gate_area", "ion_gate_area"]


def key_list(mel, scr, bare):
    ks = [k for k in KEYS]
    for g in (mel, scr, bare):
        for rec in g.values():
            for k in rec:
                if k.startswith("P2_") and k not in ks:
                    ks.append(k)
    return ks


def anchor_tables(mel, scr, bare):
    """返回 (rows, bounds)。rows: 每指标 melittin/scr 效应与机械判定。"""
    from stats_core import perm_p_two_sided
    rows = []
    ps = []
    for k in key_list(mel, scr, bare):
        mv = [mval(r, k) for r in mel.values()]
        sv = [mval(r, k) for r in scr.values()]
        bv = [mval(r, k) for r in bare.values()]
        mv = [x for x in mv if math.isfinite(x)]
        sv = [x for x in sv if math.isfinite(x)]
        bv = [x for x in bv if math.isfinite(x)]
        if len(mv) < 2 or len(sv) < 2 or len(bv) < 2:
            continue
        if all(x == 0 for x in mv + sv + bv):
            continue  # 无信号通道(全零)不进判定表
        eff_m = mean(mv) - mean(bv)
        eff_s = mean(sv) - mean(bv)
        se_m = sem_eff(mv, bv)
        se_s = sem_eff(sv, bv)
        p, _mth, _np = perm_p_two_sided(mv, bv)
        ps.append(p)
        rows.append({
            "metric": k, "n": (len(mv), len(sv), len(bv)),
            "mel_mean": mean(mv), "mel_sem": sem(mv),
            "scr_mean": mean(sv), "scr_sem": sem(sv),
            "bare_mean": mean(bv), "bare_sem": sem(bv),
            "eff_mel": eff_m, "eff_scr": eff_s,
            "sem_eff_mel": se_m, "sem_eff_scr": se_s,
            "mel_pass": abs(eff_m) >= 2 * se_m if math.isfinite(se_m) else None,
            "scr_pass": abs(eff_s) <= 1 * se_s if math.isfinite(se_s) else None,
        })
    # Holm(#2): melittin vs bare 全表校正(锚信号在多重比较后是否仍支持)
    for r, hp in zip(rows, holm(ps)):
        r["perm_p"] = hp
    bounds = {r["metric"]: equivalence_bound(r["eff_mel"]) for r in rows}
    return rows, bounds


def build_report(mel, scr, bare, label="plant"):
    rows, bounds = anchor_tables(mel, scr, bare)
    sidename = "植物膜" if label == "plant" else "真菌膜"
    L = [f"# 锚判别力测试(修复版 v2, {sidename}, 2026-11-26)", "",
         f"> 适用域: {DOMAIN_NOTE}",
         f"> {EVENT_NOTE}",
         f"> SEM ddof=1; {N4_CONFIDENCE_NOTE}",
         "> 冻结 §3 机械规则: melittin |效应|≥2×SEM_eff 且 scr |效应|≤1×SEM_eff "
         "(幅度规则; 有符号效应并列输出, 方向信息不再丢失)",
         f"> 基线: {SHARED_BASELINE_NOTE}", ""]
    L.append("## 测量层(组均值±SEM, ddof=1)")
    L.append("")
    L.append("| 指标 | melittin(n) | scr(n) | bare(n) | melittin效应 | scr效应 | "
             "SEM_eff(mel) | SEM_eff(scr) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['metric']} | {r['mel_mean']:.4f}±{r['mel_sem']:.4f}"
                 f"(n={r['n'][0]}) | {r['scr_mean']:.4f}±{r['scr_sem']:.4f}"
                 f"(n={r['n'][1]}) | {r['bare_mean']:.4f}±{r['bare_sem']:.4f}"
                 f"(n={r['n'][2]}) | {r['eff_mel']:+.4f} | {r['eff_scr']:+.4f} | "
                 f"{r['sem_eff_mel']:.4f} | {r['sem_eff_scr']:.4f} |")
    L.append("")
    L.append("## 判定层(冻结 §3 机械映射 + Holm)")
    L.append("")
    L.append("| 指标 | melittin≥2×SEM_eff | scr≤1×SEM_eff | 置换p(Holm校正) |")
    L.append("|---|---|---|---|")
    n_mel = 0
    for r in rows:
        if r["mel_pass"]:
            n_mel += 1
        L.append(f"| {r['metric']} | "
                 f"{'≥2×✓' if r['mel_pass'] else '未达'} "
                 f"({abs(r['eff_mel']):.4f} vs {2*r['sem_eff_mel']:.4f}) | "
                 f"{'≤1×✓' if r['scr_pass'] else '未达'} "
                 f"({abs(r['eff_scr']):.4f} vs {r['sem_eff_scr']:.4f}) | "
                 f"{r['perm_p']:.4f} |")
    L.append("")
    L.append(f"总结论(机械): melittin 达标 {n_mel}/{len(rows)} 指标; "
             f"scr '≤1×SEM_eff' 达标 {sum(1 for r in rows if r['scr_pass'])}/{len(rows)}。"
             "分向判定(melittin✓且scr✓)成立的指标数与名单见上表——"
             "不成立时**必须写出**该总结论, 不得换用其他放行条件(审计 E: 11-19 换条件未声明)。")
    L.append("")
    L.append("## 等效界表(=25%×melittin效应; 供 Tier-1 TOST 用)")
    L.append("")
    L.append("| 指标 | 界± |")
    L.append("|---|---|")
    for m, b in sorted(bounds.items()):
        L.append(f"| {m} | ±{b:.4f} |")
    L.append("")
    L.append("(结论文叙事由规范侧按预登记决策树签发; 本文件只含测量与机械判定)")
    return rows, bounds, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel", required=True)
    ap.add_argument("--scr", required=True)
    ap.add_argument("--bare", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="plant")
    args = ap.parse_args(argv)
    mel = load_cache_group(args.mel, "*r0*.json")
    scr = load_cache_group(args.scr, "*r0*.json")
    bare = load_cache_group(args.bare, "*r0*.json")
    _rows, _bounds, L = build_report(mel, scr, bare, label=args.label)
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"ANCHOR_J2_DONE -> {args.out}")


if __name__ == "__main__":
    main()
