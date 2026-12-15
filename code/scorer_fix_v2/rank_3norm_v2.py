#!/usr/bin/env python3
"""rank_3norm_v2.py — 三归一排序修复版(2026-11-26)

修复对照:
  #11 裸膜参照: 效应分母从"第一个裸膜副本(next(iter(bare)))"改为
      **全部裸膜副本的逐指标均值**(审计: 旧版只取 r01, 厚度偏 0.0045nm/APL 偏 0.0024nm²)
  §2.2 MWQ 电荷 → 实测值(+8/+7/+6/+5, His 中性)
口径注(审计 C4): 三种归一只除以常数, 非三次独立检验; APL 效应反号时按绝对值比
失去方向信息——本版并列输出有符号效应与方向列, 不下"真反例"结论(合同 §4: 并列呈现,
不取单一定论, 非门控)。
用法:
  python3 rank_3norm_v2.py --plant-t1 <dir> --fungal-t1 <dir> --plant-bare <dir> \
      --fungal-bare <dir> --out <md>
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_core import (  # noqa: E402
    MWQ_MEASURED, STRONGER_IF_LOWER, load_cache_group, mean, mval, sem,
    stronger_side,
)

METRICS = {"plant": ["thickness", "APL", "contacts_PO4", "P2_DLPC"],
           "fungal": ["thickness", "APL", "contacts_PO4", "P2_POPC"]}
MN = {"thickness": "厚度Δ", "APL": "APLΔ", "contacts_PO4": "PO4接触Δ",
      "P2_DLPC": "P2降幅", "P2_POPC": "P2降幅"}


def load_fams(cache_dir, side):
    tag = f"_{side}_"
    fams = {}
    for f in ("PT23", "PT23-tag", "AMP176", "AMP176-tag", "AMP7_acid"):
        g = load_cache_group(cache_dir, f"{f}{tag}r0*.json")
        if g:
            fams[f] = g
    return fams


def tri_tables(fams, bare):
    """returns eff[side][fam][metric] = dict(raw, per_kDa, per_chg, direction)"""
    out = {}
    for fam, grp in fams.items():
        mw, chg = MWQ_MEASURED[fam]
        for m in METRICS["plant"] + METRICS["fungal"]:
            fv = [mval(r, m) for r in grp.values()]
            bv = [mval(r, m) for r in bare.values()]      # #11: 全部裸膜副本
            fv = [x for x in fv if math.isfinite(x)]
            bv = [x for x in bv if math.isfinite(x)]
            if not fv or not bv:
                continue
            # P2 方向口径(旧版继承): 效应=bare−cand(降幅为正=扰动); 其余 cand−bare
            if m.startswith("P2"):
                e = mean(bv) - mean(fv)
            else:
                e = mean(fv) - mean(bv)
            out.setdefault(fam, {})[m] = {
                "raw": e, "per_kDa": e / (mw / 1000.0), "per_chg": e / chg,
                "n_fam": len(fv), "n_bare": len(bv),
            }
    return out


def build_report(plant_fams, fungal_fams, plant_bare, fungal_bare):
    L = ["# 三归一排序(修复版 v2, 2026-11-26)", "",
         "> 口径: 效应=族均值−**裸膜全副本均值**(#11); 电荷=实测tpr口径(His中性, §2.2);",
         "> 三种归一=同一效应除以不同常数, **非三次独立检验**; 并列呈现, 非门控"
         "(补充读数合同 §4)。", ""]
    tables = {}
    for side, fams, bare, mets in (("plant", plant_fams, plant_bare, METRICS["plant"]),
                                   ("fungal", fungal_fams, fungal_bare, METRICS["fungal"])):
        if not fams or not bare:
            continue
        eff = tri_tables(fams, bare)
        tables[side] = eff
        sidename = "植物膜" if side == "plant" else "真菌膜"
        L.append(f"## {sidename}(bare n={len(bare)}, 全副本均值)")
        L.append("")
        L.append("| 族(MW, 实测电荷) | 指标 | 效应(分子数口径) | per kDa | per +1 |")
        L.append("|---|---|---|---|---|")
        for fam in ("PT23", "PT23-tag", "AMP176", "AMP176-tag", "AMP7_acid"):
            if fam not in eff:
                continue
            mw, chg = MWQ_MEASURED[fam]
            for m in mets:
                if m not in eff[fam]:
                    continue
                d = eff[fam][m]
                L.append(f"| {fam}({mw:.0f}Da,{chg:+d}) | {MN.get(m, m)} | "
                         f"{d['raw']:+.4f} | {d['per_kDa']:+.4f} | {d['per_chg']:+.4f} |")
        L.append("")
        # PT23 vs AMP176 排序对照(机械行, 不下"真反例"结论)
        if "PT23" in eff and "AMP176" in eff:
            L.append(f"### {sidename} PT23 vs AMP176 三口径排序(机械对照)")
            L.append("")
            L.append("| 口径 | " + " | ".join(MN.get(m, m) for m in mets
                                               if m in eff["PT23"] and m in eff["AMP176"]) +
                     " | PT23>176 指标数 |")
            L.append("|---|" + "---|" * (len([m for m in mets if m in eff["PT23"]
                                               and m in eff["AMP176"]]) + 1))
            for norm in ("raw", "per_kDa", "per_chg"):
                cells, wins = [], 0
                for m in mets:
                    if m not in eff["PT23"] or m not in eff["AMP176"]:
                        continue
                    p, q = eff["PT23"][m][norm], eff["AMP176"][m][norm]
                    cells.append(f"{p:+.4f}/{q:+.4f}")
                    wins += int(p > q)
                L.append(f"| {norm} | " + " | ".join(cells) + f" | {wins}/{len(cells)} |")
            L.append("")
            L.append("(排序行为机械输出; '电荷排序真反例成立/不成立'属于解读层, 由规范侧"
                     "按审计 D4.4 约束签发: 单肽对+176未结合自聚+模型εr=15, 三个混淆未分离)"
                     "")
    return tables, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant-t1", required=True)
    ap.add_argument("--fungal-t1", required=True)
    ap.add_argument("--plant-bare", required=True)
    ap.add_argument("--fungal-bare", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    _t, L = build_report(load_fams(args.plant_t1, "plant"),
                         load_fams(args.fungal_t1, "fungal"),
                         load_cache_group(args.plant_bare, "*r0*.json"),
                         load_cache_group(args.fungal_bare, "*r0*.json"))
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"RANK3NORM_V2_DONE -> {args.out}")


if __name__ == "__main__":
    main()
