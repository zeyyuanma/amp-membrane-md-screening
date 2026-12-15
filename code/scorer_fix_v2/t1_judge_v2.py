#!/usr/bin/env python3
"""t1_judge_v2.py — Tier-1 判分器修复版(plant/fungal 参数化, 2026-11-26)

修复对照(GPU执行令_复审后修复_20261124.md §2.1):
  #2 holm(): 标准 Holm 步降+单调化(stats_core.holm; 旧版无 cumulative max)
  #3 p 值: 精确/MC 置换检验(stats_core.perm_p_two_sided);
     旧"Holm-p"=bootstrap 均值差跨零比例, 不是 p 值——已废
  #4 ±tag 配对: 按副本 ID 配对(stats_core.pair_by_replica);
     旧版按 glob 插入顺序对位, 副本号对上 0/4(审计 work/c_stats.md §3)
  #5 TOST: 实现(stats_core.tost_bootstrap), 界=25%×新锚 melittin 效应(现算);
     措辞改"未检出"(不含"等效")除非 TOST 通过
  #6 充分性: 按冻结核验附录 C 实现=(检出 或 TOST等效) + ≥3/4 副本收敛 + 模型域内;
     旧版 `and True` 硬编码已删
  §2.2 MWQ 电荷字典 → 实测值(+8/+7/+6/+5, His 中性)
附带闭合(审计 S3-18 报告要件):
  首页=适用域声明(合同§8)/模型响应+外部校准未通过/SS括号未闭合/n=4置信注/
  共享基线注/事件定义与单位+双向穿越≠净泄漏; 附录F 每叶结合肽数并列。
判定词汇(只允许四种): 检出 / 未检出 / 等效(TOST) / 灰区(n=4, v1.1)。

用法:
  python3 t1_judge_v2.py --side plant --t1-cache <dir> --anchor-mel <dir> \
      --anchor-scr <dir> --anchor-bare <dir> --out <md>
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_core import (  # noqa: E402
    N4_CONFIDENCE_NOTE, SHARED_BASELINE_NOTE, DOMAIN_NOTE, EVENT_NOTE,
    SS_BRACKET_NOTE, MODEL_RESPONSE_NOTE, MWQ_MEASURED, STRONGER_IF_LOWER,
    bh, boot_ci_diff, boot_ci_paired, equivalence_bound, holm, mean, mval,
    pair_by_replica, perm_p_paired_two_sided, perm_p_two_sided, replica_id,
    sem, sem_eff, stronger_side, tost_bootstrap, dup_detect,
)

SEED = 20261126
AXES = {"结构响应轴": ["thickness", "APL", "contacts_PO4", "contacts_STER"],
         "通透化响应轴": ["water_gate_area", "ion_gate_area"]}
TRI_METRICS = ["thickness", "APL", "contacts_PO4", "water_gate_area"]


def p2_keys(*groups):
    ks = set()
    for g in groups:
        for rec in g.values():
            for k in rec:
                if k.startswith("P2_"):
                    ks.add(k)
    return sorted(ks)


def conv_frac(group, metric):
    """组内该指标收敛副本占比(采集器 conv flag; None=无 flag→返回 None)。"""
    flags = [rec.get("conv", {}).get(metric) for rec in group.values()]
    flags = [f for f in flags if f is not None]
    if not flags:
        return None
    return sum(1 for f in flags if f) / len(flags)


def all_same_side(group, bare_group, metric):
    """v1.1 条件②: 全部副本效应同侧(每副本 cand−bare 均值差同号)。"""
    ds = []
    for name, rec in group.items():
        rid = replica_id(name)
        bmatch = [b for bn, b in bare_group.items() if replica_id(bn) == rid]
        if bmatch:
            ds.append(mval(rec, metric) - mval(bmatch[0], metric))
    ds = [d for d in ds if math.isfinite(d)]
    if len(ds) < 2:
        return None
    return all(d > 0 for d in ds) or all(d < 0 for d in ds)


def judge_tables(cands, anchors, side="plant"):
    """核心判分(纯函数, 供测试)。cands={fam:{name:rec}}; anchors含melittin/scr/bare。
    返回 (rows, lines)。rows 结构化结果供回归测试断言。"""
    bare = anchors["bare"]
    mel = anchors.get("melittin", {})
    metrics_struct = AXES["结构响应轴"] + [k for k in p2_keys(cands, mel, bare)
                                            if k.startswith("P2_")]
    metrics = {**{k: "结构响应轴" for k in metrics_struct},
               **{k: "通透化响应轴" for k in AXES["通透化响应轴"]}}
    _known = ("AMP176", "AMP176-tag", "PT23", "PT23-tag", "AMP7_acid", "AMP7-scr")
    fams = [f for f in _known if cands.get(f)] + \
           sorted(f for f in cands if f not in _known and cands.get(f))

    # 全表收集 → 全表 Holm(审计 c_stats §2 口径) + 每指标族 Holm(合同 A.4 口径)
    raw = []
    for fam in fams:
        g = cands[fam]
        for m in metrics:
            a_vals, b_vals = [], []
            for _n, rec in sorted(g.items()):
                if math.isfinite(mval(rec, m)):
                    a_vals.append(mval(rec, m))
            for _n, rec in sorted(bare.items()):
                if math.isfinite(mval(rec, m)):
                    b_vals.append(mval(rec, m))
            if len(a_vals) < 2 or len(b_vals) < 2:
                continue
            if all(x == 0 for x in a_vals) and all(x == 0 for x in b_vals):
                continue  # 无信号通道(全零, 如 ion_gate_area)不进判定表
            eff = mean(a_vals) - mean(b_vals)
            lo, hi = boot_ci_diff(a_vals, b_vals, seed=SEED + len(raw))
            p, method, nperm = perm_p_two_sided(a_vals, b_vals)
            raw.append({"fam": fam, "metric": m, "n_cand": len(a_vals),
                        "n_bare": len(b_vals), "eff": eff, "ci": (lo, hi),
                        "p": p, "p_method": method, "vals_cand": a_vals,
                        "vals_bare": b_vals})
    holm_full = holm([r["p"] for r in raw])
    for r, hf in zip(raw, holm_full):
        r["holm_full"] = hf
    by_metric = {}
    for r in raw:
        by_metric.setdefault(r["metric"], []).append(r)
    for m, rs in by_metric.items():
        for r, hp in zip(rs, holm([x["p"] for x in rs])):
            r["holm_family"] = hp
        # BH 并列(审计双口径)
        for r, q in zip(rs, bh([x["p"] for x in rs])):
            r["bh_full_like"] = q

    # 等效界 = 25%×新锚 melittin 效应(逐指标现算; 无锚数据→界=None)
    bounds = {}
    for m in metrics:
        if mel:
            mv = [mval(rec, m) for rec in mel.values()]
            bv = [mval(rec, m) for rec in bare.values()]
            mv = [x for x in mv if math.isfinite(x)]
            bv = [x for x in bv if math.isfinite(x)]
            if len(mv) >= 2 and len(bv) >= 2:
                bounds[m] = equivalence_bound(mean(mv) - mean(bv))

    rows = []
    for r in raw:
        m = r["metric"]
        lo, hi = r["ci"]
        ci_excl0 = (lo > 0) or (hi < 0)
        # 检出门槛=CI不含0 且 族内Holm<0.05(冻结核验附录A.4 字面口径:"族内Holm校正");
        # 全表Holm 并列输出, 不保持者标注(审计C5: 全表口径幸存数大幅缩水)。
        det = ci_excl0 and r["holm_family"] < 0.05
        tost_ok, tlo, thi = (False, float("nan"), float("nan"))
        if not det and m in bounds and math.isfinite(bounds[m]) and bounds[m] > 0:
            tost_ok, tlo, thi = tost_bootstrap(r["vals_cand"], r["vals_bare"],
                                               bounds[m], seed=SEED + 77)
        cf = conv_frac(cands[r["fam"]], m)
        same = all_same_side(cands[r["fam"]], bare, m)
        se2 = 2 * sem_eff(r["vals_cand"], r["vals_bare"])
        v11_gray = (r["n_cand"] == 4 and not (abs(r["eff"]) >= se2
                                              and same and (cf or 0) >= 0.75))
        if det:
            verdict = "检出"
            if r["holm_full"] >= 0.05:
                verdict += "(族内口径;全表Holm下不保持)"
            ok = det and (cf is not None and cf >= 0.75)
        elif tost_ok:
            verdict = f"等效(TOST, 界={bounds[m]:.4f})"
            ok = tost_ok and (cf is not None and cf >= 0.75)
        else:
            verdict = "未检出"
            ok = False
        if v11_gray and verdict != "检出":
            verdict += " [灰区:n=4三条件未满足→v1.1 应补 r05–r08]"
        missing = []
        if not (det or tost_ok):
            missing.append("显著性/等效未成立")
        if cf is None or cf < 0.75:
            missing.append(f"收敛{'' if cf is None else f'({cf:.0%})'}")
        rows.append({**r, "axis": metrics[m], "det": det, "ci_excl0": ci_excl0,
                     "holm_full_keep": r["holm_full"] < 0.05,
                     "tost": tost_ok, "tost_ci": (tlo, thi),
                     "conv_frac": cf, "same_side": same, "v11_gray": v11_gray,
                     "verdict": verdict, "sufficient": bool(ok),
                     "suff_missing": missing,
                     "stronger": stronger_side(r["eff"], m, r["fam"], "bare")})
    return rows, bounds


def build_report(cands, anchors, side="plant", extra_pairs=()):
    rows, bounds = judge_tables(cands, anchors, side=side)
    L = []
    sidename = "植物膜" if side == "plant" else "真菌膜"
    L.append(f"# {sidename} Tier-1 判分输出(修复版 v2, 2026-11-26)")
    L.append("")
    L.append(f"> 适用域声明: {DOMAIN_NOTE}")
    L.append(f"> {MODEL_RESPONSE_NOTE}; {SS_BRACKET_NOTE}")
    L.append(f"> {N4_CONFIDENCE_NOTE}")
    L.append(f"> 候选 vs 裸膜基线: {SHARED_BASELINE_NOTE}")
    L.append(f"> {EVENT_NOTE}")
    L.append("> 统计: SEM/SD ddof=1; 效应 CI=percentile bootstrap(副本重采样, "
             "seed 固定); p=双侧置换检验(小样本**精确枚举**——n=4v8 时最小 p=1/495, "
             "任何更小的 p 都属实现错误); 检出门槛=CI不含0 且 **族内Holm<0.05**"
             "(冻结核验附录A.4 字面口径); 全表 Holm 并列输出, 不保持者判定词内标注"
             "(审计C5: 全表口径幸存数大幅缩水); 等效=TOST(90% CI 落入 ±25%×新锚"
             "melittin效应)。")
    L.append("> 判定词汇仅四种: 检出/未检出/等效(TOST)/灰区(n=4, v1.1)。"
             "充分性=附录C(检出或TOST等效 + ≥3/4副本收敛 + 模型域内)。")
    L.append("")

    # 窗口异质性
    wins = {}
    for g in list(cands.values()) + list(anchors.values()):
        for rec in g.values():
            w = rec.get("_meta", {}).get("window_ns")
            if w is not None:
                wins.setdefault(round(w, 1), 0)
                wins[round(w, 1)] += 1
    if len(wins) > 1:
        L.append(f"**窗口异质性注**: 各体系分析窗(末1µs, 相对各自末端)实际时长不一: "
                 + ", ".join(f"{w}ns×{c}" for w, c in sorted(wins.items()))
                 + " —— 跨组比较含窗口差, 判读须标注。")
        L.append("")

    # 组均值
    allmetrics = AXES["结构响应轴"] + AXES["通透化响应轴"] + \
        [k for k in p2_keys(cands, *anchors.values()) if k.startswith("P2_")]
    L.append(f"## 组均值({sidename}; SEM ddof=1; n=副本数)")
    L.append("")
    L.append("| 组 | " + " | ".join(allmetrics) + " |")
    L.append("|---|" + "---|" * len(allmetrics))
    _known2 = ("AMP176", "AMP176-tag", "PT23", "PT23-tag", "AMP7_acid", "AMP7-scr")
    for gname, g in [(f, cands[f]) for f in _known2 if cands.get(f)] + \
            sorted((f, cands[f]) for f in cands if f not in _known2) + \
                    [("melittin(锚)", anchors.get("melittin", {})),
                     ("scr(锚)", anchors.get("scr", {})),
                     ("bare(共享基线)", anchors.get("bare", {}))]:
        if not g:
            continue
        cells = []
        for m in allmetrics:
            v = [mval(r, m) for r in g.values()]
            v = [x for x in v if math.isfinite(x)]
            cells.append(f"{mean(v):.4f}±{sem(v):.4f}(n={len(v)})" if v else "—")
        L.append(f"| {gname} | " + " | ".join(cells) + " |")
    L.append("")

    # 两层轴全表
    for axis in ("结构响应轴", "通透化响应轴"):
        L.append(f"## {axis}(候选 vs 共享裸膜; 全表 Holm)")
        L.append("")
        L.append("| 候选 | 指标 | 效应 | CI95 | 置换p(法) | Holm族内(判据) | "
                 "Holm全表 | 更强侧 | 判定 | TOST90%CI | 收敛占比 | 充分性 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            if r["axis"] != axis:
                continue
            tci = (f"[{r['tost_ci'][0]:+.4f},{r['tost_ci'][1]:+.4f}]"
                   if math.isfinite(r["tost_ci"][0]) else "—")
            cf = "—" if r["conv_frac"] is None else f"{r['conv_frac']:.0%}"
            suff = "充分" if r["sufficient"] else \
                "证据不足(缺:" + ";".join(r["suff_missing"]) + ")"
            L.append(f"| {r['fam']} | {r['metric']} | {r['eff']:+.4f} | "
                     f"[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] | "
                     f"{r['p']:.4f}({r['p_method']}) | {r['holm_family']:.4f} | "
                     f"{r['holm_full']:.4f} | {r['stronger']} | {r['verdict']} | "
                     f"{tci} | {cf} | {suff} |")
        L.append("")

    # 等效界表
    L.append("## 等效界(=25%×新锚 melittin 效应, 现算; 验收裁定书 §3.4)")
    L.append("")
    if bounds:
        L.append("| 指标 | melittin效应 | 等效界± |")
        L.append("|---|---|---|")
        for m, b in sorted(bounds.items()):
            mv = [mval(r, m) for r in anchors.get("melittin", {}).values()]
            bv = [mval(r, m) for r in anchors.get("bare", {}).values()]
            L.append(f"| {m} | {mean(mv)-mean(bv):+.4f} | ±{b:.4f} |")
    else:
        L.append("(锚数据缺——等效界不可算, 全部'未检出'不得写'等效')")
    L.append("")

    # ±tag 配对(#4) — 覆盖一切 (X, X-tag) 族对, 不限于固定名单
    L.append("## ±tag 配对检验(副本ID配对; 配对bootstrap CI + 配对精确置换p)")
    L.append("")
    L.append("| 对 | 指标 | n对 | 配对差均值 | CI95 | 配对p(法) | 判定 |")
    L.append("|---|---|---|---|---|---|---|")
    pair_rows = []
    mothers = [f for f in sorted(cands) if f + "-tag" in cands] + \
        [a for a, b in extra_pairs if a in cands and b in cands]
    done_pairs = set()
    for mother in mothers:
        if mother in done_pairs:
            continue
        done_pairs.add(mother)
        b_name = None
        if mother + "-tag" in cands:
            b_name = mother + "-tag"
        else:
            for a, b in extra_pairs:
                if a == mother and b in cands:
                    b_name = b
                    break
        a_g = cands.get(mother, {})
        b_g = cands.get(b_name, {}) if b_name else {}
        if not a_g or not b_g:
            continue
        pairs, uma, umb = pair_by_replica(a_g, b_g)
        if uma or umb:
            L.append(f"| {mother} vs {b_name} | (配对缺位: 未配上 {uma or umb}) | | | | | |")
        for m in allmetrics:
            diffs = []
            for na, nb in pairs:
                d = mval(a_g[na], m) - mval(b_g[nb], m)
                if math.isfinite(d):
                    diffs.append(d)
            if len(diffs) < 2:
                continue
            lo, hi = boot_ci_paired(diffs, seed=SEED + 13)
            p, method, _np = perm_p_paired_two_sided(diffs)
            det = (lo > 0) or (hi < 0)
            pair_rows.append({"pair": f"{mother}±tag", "metric": m,
                              "n": len(diffs), "mean": mean(diffs),
                              "ci": (lo, hi), "p": p, "det": det,
                              "pairs": pairs})
            L.append(f"| {mother} vs {b_name} | {m} | {len(diffs)} | "
                     f"{mean(diffs):+.4f} | [{lo:+.4f},{hi:+.4f}] | "
                     f"{p:.4f}({method}) | "
                     f"{'检出(配对)' if det else '未检出'} |")
    L.append("")
    L.append(f"(注: n=4 对的配对精确置换最小 p=0.125——出现更小 p 即实现错误; "
             f"{N4_CONFIDENCE_NOTE})")
    L.append("")

    # 直接差(附录 A.5)
    L.append("## A−B 直接差检验(检出状态不对称的候选对)")
    L.append("")
    L.append("| 对 | 指标 | 差 | CI95 | 置换p | 判定 |")
    L.append("|---|---|---|---|---|---|")
    for fa, fb in (("AMP176", "PT23"), ("AMP176", "PT23-tag"),
                   ("PT23", "PT23-tag"), ("AMP7_acid", "AMP7-scr"),
                   ("PT23", "PT23-scr"), ("PT23", "PT23_coil"),
                   ("AMP7_acid", "AMP7_acid_coil")):
        ga, gb = cands.get(fa, {}), cands.get(fb, {})
        if not ga or not gb:
            continue
        for m in allmetrics:
            a = [mval(r, m) for r in ga.values()]
            b = [mval(r, m) for r in gb.values()]
            a = [x for x in a if math.isfinite(x)]
            b = [x for x in b if math.isfinite(x)]
            if len(a) < 2 or len(b) < 2:
                continue
            lo, hi = boot_ci_diff(a, b, seed=SEED + 31)
            p, _mth, _np = perm_p_two_sided(a, b)
            det = (lo > 0) or (hi < 0)
            L.append(f"| {fa} vs {fb} | {m} | {mean(a)-mean(b):+.4f} | "
                     f"[{lo:+.4f},{hi:+.4f}] | {p:.4f} | "
                     f"{'直接差检出' if det else '直接差未检出'} |")
    L.append("")

    # 三归一(实测电荷)
    L.append("## 三归一排序(并列输出, 非门控; 电荷=实测tpr口径, His中性)")
    L.append("")
    L.append("| 族(MW Da, 实测电荷) | 指标 | 效应 | /分子数(npep) | /MW(×kDa) | /电荷 |")
    L.append("|---|---|---|---|---|---|")
    for fam, (mw, q) in MWQ_MEASURED.items():
        g = cands.get(fam, {})
        if not g:
            continue
        for m in TRI_METRICS + [k for k in allmetrics if k.startswith("P2_")][:2]:
            a = [mval(r, m) for r in g.values()]
            b = [mval(r, m) for r in anchors["bare"].values()]
            a = [x for x in a if math.isfinite(x)]
            b = [x for x in b if math.isfinite(x)]
            if not a or not b:
                continue
            eff = mean(a) - mean(b)
            L.append(f"| {fam}({mw:.0f}Da,{q:+d}) | {m} | {eff:+.4f} | "
                     f"{eff/8:+.4f} | {eff/(mw/1000.0):+.4f} | {eff/q:+.4f} |")
    L.append("")
    L.append("(三种归一只是除以常数, 非三次独立检验——并列呈现不取单一定论, 合同 §4)")
    L.append("")

    # 每叶结合肽(附录F)
    L.append("## 每叶结合残基占比(附录F; 距本叶PO4平面<1.5nm的氨基酸残基/全残基——"
             "v2.2修正: martinize每氨基酸一残基, 旧标签'结合肽数'单位错标)")
    L.append("")
    L.append("| 组 | 上叶结合(n) | 下叶结合(n) |")
    L.append("|---|---|---|")
    for gname, g in [(f, cands[f]) for f in cands] + \
                    [("melittin(锚)", anchors.get("melittin", {}))]:
        if not g:
            continue
        up = [mval(r, "bound_pep_upper") / max(mval(r, "n_pep_res"), 1)
              for r in g.values()]
        lo_ = [mval(r, "bound_pep_lower") / max(mval(r, "n_pep_res"), 1)
               for r in g.values()]
        up = [x for x in up if math.isfinite(x)]
        lo_ = [x for x in lo_ if math.isfinite(x)]
        if up or lo_:
            L.append(f"| {gname} | {mean(up):.0%}±{sem(up):.0%} | "
                     f"{mean(lo_):.0%}±{sem(lo_):.0%} |")
    L.append("")

    # 轨迹重复检测
    for fam in cands:
        dups = dup_detect(cands[fam])
        if dups:
            L.append(f"**警告: {fam} 组检出值向量完全一致的副本对(疑似轨迹重复): "
                     f"{dups}**")
    return rows, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["plant", "fungal"], default="plant")
    ap.add_argument("--t1-cache", required=True, help="候选 cache 目录")
    ap.add_argument("--anchor-mel", required=True)
    ap.add_argument("--anchor-scr", required=True)
    ap.add_argument("--anchor-bare", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default=None,
                    help="逗号分隔族名(覆盖默认; 供 PT23-scr/COIL/批2/批3 扩展)")
    ap.add_argument("--pairs", default=None,
                    help="额外配对比较, 格式 'A,B;C,D'(副本ID配对, 供 amide-acid/近孪生)")
    args = ap.parse_args(argv)
    from stats_core import load_cache_group
    tag = f"_{args.side}_"
    fams = args.families.split(",") if args.families else \
        ("AMP176", "AMP176-tag", "PT23", "PT23-tag", "AMP7_acid", "AMP7-scr")
    cands = {}
    for f in fams:
        f = f.strip()
        if not f:
            continue
        g = load_cache_group(args.t1_cache, f"{f}{tag}r0*.json")
        if not g:
            # 回退: 匹配带构建版中缀的命名(如 PT23-scr_v3_plant_r01)
            g = load_cache_group(args.t1_cache, f"{f}_*{tag}r0*.json")
        if g:
            cands[f] = g
        else:
            print(f"WARN: 族 {f} 在 cache 中无匹配文件")
    anchors = {"melittin": load_cache_group(args.anchor_mel, "*r0*.json"),
               "scr": load_cache_group(args.anchor_scr, "*r0*.json"),
               "bare": load_cache_group(args.anchor_bare, "*r0*.json")}
    extra_pairs = []
    if args.pairs:
        for chunk in args.pairs.split(";"):
            ab = [x.strip() for x in chunk.split(",") if x.strip()]
            if len(ab) == 2:
                extra_pairs.append((ab[0], ab[1]))
    rows, L = build_report(cands, anchors, side=args.side, extra_pairs=extra_pairs)
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    n_det = sum(1 for r in rows if r["det"])
    print(f"T1J2_DONE {args.side}: comparisons={len(rows)} 检出={n_det} -> {args.out}")


if __name__ == "__main__":
    main()
