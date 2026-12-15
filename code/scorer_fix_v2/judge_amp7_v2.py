#!/usr/bin/env python3
"""judge_amp7_v2.py — AMP7 判读环修复版(2026-11-26)

修复对照:
  #4 配对: AMP7 vs scr 按副本 ID 配对(stats_core.pair_by_replica; 旧版按 sorted
      键位置对位——副本缺失时静默错位; 审计 C5 "AMP7 对 scr 配对"行)
  附带A(审计 D4.3): P1 弱带方向反了——旧版 `av <= wmean + wsem` 在"越负越强"指标上
      越强越算落弱带。本版先把三项指标统一变换到"越大越强"尺度
      (厚度→bare−cand 即减薄量; P2→bare−cand 即降幅; 接触→cand−bare 即增量),
      再套同一带判据。
  附带B(审计 D4.3): P3 参照 25.97±2.50 ev/ns 出自 B1 输入无效体系(净电荷−100e,
      审计 03)已撤回——判分器不再依据它出判分, P3 段改为只报测量值并标注
      "参照已撤回, 待 MELHI 新阳性对照"。
  预测语义(冻结文书原文)保持: P2=附录G 真序列检验对; P1=强扰动簇带; 方向感知
  (裁定 0.2) 保留。
用法:
  python3 judge_amp7_v2.py --side plant --amp7-cache <dir> --anchor <dir> \
      --t1-cache <dir> --out <md>
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_core import (  # noqa: E402
    DOMAIN_NOTE, EVENT_NOTE, MODEL_RESPONSE_NOTE, N4_CONFIDENCE_NOTE,
    SS_BRACKET_NOTE, SHARED_BASELINE_NOTE, STRONGER_IF_LOWER,
    boot_ci_paired, load_cache_group, mean, mval, pair_by_replica,
    perm_p_paired_two_sided, sem,
)

SEED = 20261126
METRICS = ["thickness", "APL", "contacts_PO4", "P2_DLPC", "water_gate_area"]

# P1 三指标的"越大越强"变换(附带A)
def to_strength(metric, cand_vals, bare_val):
    if metric in ("thickness",) or metric.startswith("P2"):
        return bare_val - cand_vals          # 减薄量 / P2降幅
    return cand_vals - bare_val              # 接触增量等


def build_report(amp7, scr, bare, pt23, a176, side="plant"):
    sidename = "植物膜" if side == "plant" else "真菌膜"
    L = [f"# AMP7 判读输出(修复版 v2, {sidename}, 2026-11-26)", "",
         f"> 适用域: {DOMAIN_NOTE}",
         f"> {MODEL_RESPONSE_NOTE}; {SS_BRACKET_NOTE}",
         f"> {N4_CONFIDENCE_NOTE}; 事件注记: {EVENT_NOTE}",
         "> 配对=副本ID配对(#4); P1 弱带方向已修正(变换到'越大越强'尺度); "
         "P3 参照 25.97 已撤回(B1 输入无效)——只报测量。", ""]

    # 组均值
    L.append(f"## 组均值({sidename})")
    L.append("")
    L.append("| 组 | " + " | ".join(METRICS) + " |")
    L.append("|---|" + "---|" * len(METRICS))
    grp_vals = {}
    for name, g in (("AMP7", amp7), ("scr(锚)", scr), ("bare(锚)", bare),
                    ("PT23(族带)", pt23), ("AMP176(族带)", a176)):
        if not g:
            continue
        vals = {m: [x for x in (mval(r, m) for r in g.values()) if math.isfinite(x)]
                for m in METRICS}
        grp_vals[name] = vals
        L.append(f"| {name} | " + " | ".join(
            f"{mean(v):.4f}±{sem(v):.4f}" if v else "—" for v in vals.values()) + " |")
    L.append("")

    # 附录G = P2: AMP7 vs scr 副本ID配对
    L.append("## 附录G / P2: AMP7 vs scr(真序列检验对, 副本ID配对)")
    L.append("")
    pairs, uma, umb = pair_by_replica(amp7, scr)
    L.append(f"配对: 按副本号 r0i↔r0i(共 {len(pairs)} 对"
             + (f"; 未配上: {uma or umb}" if (uma or umb) else "") + ")")
    L.append("")
    L.append("| 主指标 | 差均值(AMP7−scr) | CI95(配对bootstrap) | 配对p(法) | 分离? | 方向(强者) |")
    L.append("|---|---|---|---|---|---|")
    sep_count = 0
    amp7_wins, scr_wins = [], []
    p2_rows = []
    for m in METRICS:
        diffs = [mval(amp7[na], m) - mval(scr[nb], m) for na, nb in pairs]
        diffs = [d for d in diffs if math.isfinite(d)]
        if len(diffs) < 2:
            continue
        lo, hi = boot_ci_paired(diffs, seed=SEED + 5)
        p, method, _np = perm_p_paired_two_sided(diffs)
        sep = (lo > 0) or (hi < 0)
        if sep:
            sep_count += 1
            d = mean(diffs)
            stronger = ("scr更强" if d > 0 else "AMP7更强") if m in STRONGER_IF_LOWER \
                else ("AMP7更强" if d > 0 else "scr更强")
            (amp7_wins if stronger == "AMP7更强" else scr_wins).append(m)
        else:
            stronger = "不分"
        p2_rows.append({"metric": m, "diff": mean(diffs), "ci": (lo, hi),
                        "p": p, "sep": sep})
        L.append(f"| {m} | {mean(diffs):+.4f} | [{lo:+.4f},{hi:+.4f}] | "
                 f"{p:.4f}({method}) | {'✓分离' if sep else '✗'} | {stronger} |")
    L.append("")
    L.append(f"方向分解: AMP7更强={amp7_wins or '无'} | scr更强={scr_wins or '无'}")
    if sep_count >= 2 and len(amp7_wins) >= 2:
        p2v = f"**P2 判分=中** ({sep_count}/5分离且AMP7更强≥2)"
    elif sep_count >= 2:
        p2v = (f"**P2 判分=方向混合** ({sep_count}/5分离: AMP7更强{len(amp7_wins)}项"
               f"{amp7_wins or '无'}, scr更强{len(scr_wins)}项{scr_wins or '无'})")
    else:
        p2v = f"**P2 判分=证伪** ({sep_count}/5分离<2)"
    L.append("")
    L.append(p2v)
    L.append("")

    # P1: 强扰动簇带(方向修正版)
    L.append("## P1: 强扰动簇带判分(界=PT23族带均值±1SEM; 弱带=≤176族带+1SEM; "
             "全部在'越大越强'尺度上判)")
    L.append("")
    if all(k in grp_vals for k in ("AMP7", "PT23(族带)", "AMP176(族带)", "bare(锚)")):
        bare_v = {m: mean(grp_vals["bare(锚)"][m]) for m in METRICS}
        P1M = ["thickness", "contacts_PO4", "P2_DLPC"]
        L.append("| 指标 | AMP7强度量 | PT23带[均±1SEM] | 带内? | 176弱带上界 | 落弱带? |")
        L.append("|---|---|---|---|---|---|")
        in_strong = in_weak = 0
        p1_detail = []
        for m in P1M:
            av = to_strength(m, mean(grp_vals["AMP7"][m]), bare_v[m])
            pmean = to_strength(m, mean(grp_vals["PT23(族带)"][m]), bare_v[m])
            psem = sem([to_strength(m, x, bare_v[m]) for x in grp_vals["PT23(族带)"][m]])
            wmean = to_strength(m, mean(grp_vals["AMP176(族带)"][m]), bare_v[m])
            wsem = sem([to_strength(m, x, bare_v[m]) for x in grp_vals["AMP176(族带)"][m]])
            slo, shi = pmean - psem, pmean + psem
            is_s = slo <= av <= shi
            is_w = av <= wmean + wsem          # 越大越强尺度上, 弱带=不超过176带+1SEM
            in_strong += int(is_s)
            in_weak += int(is_w)
            p1_detail.append({"metric": m, "av": av, "in_strong": is_s, "in_weak": is_w})
            L.append(f"| {m}(强度量) | {av:+.4f} | [{slo:+.4f},{shi:+.4f}] | "
                     f"{'✓' if is_s else '✗'} | {wmean + wsem:+.4f} | "
                     f"{'✓落弱带' if is_w else '✗'} |")
        L.append("")
        L.append(f"带内计数: {in_strong}/3 强带 | {in_weak}/3 落176弱带")
        L.append("")
        if in_strong == 3:
            L.append("**P1 判分=中**(3/3落PT23强扰动带)")
        elif in_weak == 3:
            L.append("**P1 判分=证伪**(3/3落176族弱带)")
        else:
            L.append(f"**P1 判分=部分触发/未定**(强带{in_strong}/3, 弱带{in_weak}/3)——"
                     "按成功标准输出中间态, 规范侧定夺")
        L.append(f"(敏感性口径: 2/3强带即视为支持强簇 = {'是' if in_strong >= 2 else '否'})")
        L.append("")
    else:
        p1_detail = []
        L.append("P1=PENDING(AMP7/PT23/176/bare 数据未齐)")
        L.append("")

    # P3: 只报测量, 参照已撤回
    L.append("## P3: 水通透(只报测量; 参照 25.97±2.50 ev/ns 已撤回)")
    L.append("")
    aw = [x for x in (mval(r, "water_gate") for r in amp7.values()) if math.isfinite(x)]
    bw = [x for x in (mval(r, "water_gate") for r in bare.values()) if math.isfinite(x)]
    if aw and bw:
        L.append(f"AMP7 {mean(aw):.2f}±{sem(aw):.2f} ev/ns (n={len(aw)}) | "
                 f"bare {mean(bw):.2f}±{sem(bw):.2f} ev/ns (n={len(bw)}) | "
                 f"增量 {mean(aw)-mean(bw):+.2f} ev/ns")
        L.append("")
        L.append("**P3 判分=挂起**——原参照 VG16@ergmixB1 25.97 出自输入无效体系"
                 "(净电荷−100e, 审计 03), 已撤回; 新参照待 MELHI 阳性对照判读后由"
                 "规范侧重新预注册。")
    else:
        L.append("P3=PENDING(水事件数据未齐)")
    L.append("")
    return {"p2_rows": p2_rows, "p1_detail": p1_detail}, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["plant", "fungal"], default="plant")
    ap.add_argument("--amp7-cache", required=True)
    ap.add_argument("--anchor", required=True, help="含 scr/bare 的 anchor cache 目录")
    ap.add_argument("--t1-cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tag = f"_{args.side}_"
    amp7 = load_cache_group(args.amp7_cache, f"AMP7_acid{tag}r0*.json")
    scr = load_cache_group(args.anchor, f"*AMP7-scr{tag}r0*.json")
    bare = load_cache_group(args.anchor, f"*plant_base_r0*.json") if args.side == "plant" \
        else load_cache_group(args.anchor, f"*fungal_base_r0*.json")
    pt23 = load_cache_group(args.t1_cache, f"PT23{tag}r0*.json")
    a176 = load_cache_group(args.t1_cache, f"AMP176{tag}r0*.json")
    _r, L = build_report(amp7, scr, bare, pt23, a176, side=args.side)
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"AMP7_J2_DONE -> {args.out}")


if __name__ == "__main__":
    main()
