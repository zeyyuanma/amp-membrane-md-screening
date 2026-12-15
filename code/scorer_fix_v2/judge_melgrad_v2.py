#!/usr/bin/env python3
"""judge_melgrad_v2.py — melittin 梯度判读环修复版(2026-11-26)

修复对照:
  #12 机械判定: 旧版文件头声称"Holm 全表"但无任何 Holm 计算, 四分支表全部
      "见数据表/见排序行"(审计 C5 末行)。本版实现:
      (a) 每肽系×每剂量点 vs bare 的双侧置换检验, 全表 Holm;
      (b) 四分支机械判定(H1 剂量地板/H2 真抗/H3 构造读数/H4 乱序), 逐分支给出
          触发布尔+依据数字, 不再"见数据表";
      (c) n=4 诊断级注记与置信说明保留。
分支规则(解释树 1ed80c3e 冻结语义的机械化):
  H1 剂量地板: 三剂量效应随剂量单调升(1:32≥1:64≥1:128, 至少一步 Holm 后显著) 且两肽同向
  H2 真抗:     三剂量全部与 bare 无显著差异(Holm 后) 且 |效应|≤2×SEM_eff
  H3 构造读数: 三剂量平坦(相邻剂量差不显著) 但绝对值显著高于 bare(Holm 后)
  H4 乱序/噪声: 以上皆不满足(排序不一致或两肽反向)
用法:
  python3 judge_melgrad_v2.py --sweep <v22_water_sweep.json> \
      --mg-cache <t1_cache_melgrad目录> --anchor <anchor cache目录(melittin/scr/bare)> \
      --out <md>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_core import (  # noqa: E402
    DOMAIN_NOTE, EVENT_NOTE, N4_CONFIDENCE_NOTE, SS_BRACKET_NOTE,
    holm, load_cache_group, mean, mval, sem, sem_eff,
)
from stats_core import perm_p_two_sided  # noqa: E402

SEED = 20261126
DOSES = [("1:128", "plant_melittin_1-128", "plant_AMP7-scr_1-128"),
         ("1:64", "melittin", "scr"),
         ("1:32", "plant_melittin_1-32", "plant_AMP7-scr_1-32")]
WATER_KEY = "water_events_per_ns"


def sweep_group(sw, prefix):
    ks = sorted(k for k in sw if prefix in k)
    return [float(sw[k].get("water_evns")) for k in ks
            if sw[k].get("water_evns") is not None], ks


def collect_rows(sw, mg_cache, anchor_dir):
    """主读数=水事件率(sweep); 结构指标从 mg_cache/anchor cache。"""
    bare_w, _ = sweep_group(sw, "plant_base")
    rows = {"bare_w": bare_w}
    for dose, melk, scrk in DOSES:
        if dose == "1:64":
            mel_w, _ = sweep_group(sw, "melittin_plant") or ([], [])
            scr_w, _ = sweep_group(sw, "AMP7-scr_plant") or ([], [])
        else:
            mel_w, _ = sweep_group(sw, melk)
            scr_w, _ = sweep_group(sw, scrk)
        rows[dose] = {"mel_w": mel_w, "scr_w": scr_w}
    # 结构指标(厚度/APL/P2_DLPC/PO4接触): mg_cache 1:128/1:32 + anchor 1:64
    for m in ("thickness", "APL", "P2_DLPC", "contacts_PO4"):
        rows[f"struct_{m}"] = {"bare": None, "mel": {}, "scr": {}}
        bare_g = load_cache_group(anchor_dir, "*plant_base_r0*.json")
        if bare_g:
            v = [mval(r, m) for r in bare_g.values()]
            rows[f"struct_{m}"]["bare"] = [x for x in v if math.isfinite(x)]
        for dose, melk, scrk in DOSES:
            for pep, key in (("mel", melk), ("scr", scrk)):
                if dose == "1:64":
                    g = load_cache_group(anchor_dir, f"*{key}_plant_r0*.json")
                else:
                    g = load_cache_group(mg_cache, f"{key}_r0*.json")
                if g:
                    v = [mval(r, m) for r in g.values()]
                    rows[f"struct_{m}"][pep][dose] = [x for x in v if math.isfinite(x)]
    return rows


def branch_logic(data, bare, sem_e_mult=2.0):
    """四分支机械判定(单肽系)。data={dose: [values]}; bare=[values]。"""
    doses = ["1:128", "1:64", "1:32"]
    eff = {d: (mean(data[d]) - mean(bare) if data.get(d) else float("nan"))
           for d in doses}
    ps = []
    for d in doses:
        if data.get(d) and len(data[d]) >= 2 and len(bare) >= 2:
            p, _m, _n = perm_p_two_sided(data[d], bare)
            ps.append((d, p))
    holmed = dict(zip([d for d, _ in ps],
                      holm([p for _, p in ps]))) if ps else {}
    sig = {d: holmed.get(d, 1.0) < 0.05 for d in doses}
    mono = all(math.isfinite(eff[a]) and math.isfinite(eff[b]) and eff[a] <= eff[b]
               for a, b in zip(doses[:-1], doses[1:]))
    any_sig_step = any(sig.values())
    se_all = sem_eff([x for d in doses for x in (data.get(d) or [])], bare) \
        if any(data.get(d) for d in doses) else float("nan")
    h1 = mono and any_sig_step
    h2 = (not any(sig.values())) and all(
        math.isfinite(eff[d]) and math.isfinite(se_all) and abs(eff[d]) <= sem_e_mult * se_all
        for d in doses)
    # H3=各剂量 vs bare 显著且同向为正, 但相邻剂量差不显著(平坦但整体抬高)
    adj_sig = []
    for a, b in zip(doses[:-1], doses[1:]):
        if data.get(a) and data.get(b):
            p, _m, _n = perm_p_two_sided(data[a], data[b])
            adj_sig.append(p < 0.05)
    h3 = any(sig.values()) and all(eff[d] > 0 for d in doses if math.isfinite(eff[d])) \
        and (not any(adj_sig) if adj_sig else False)
    h4 = not (h1 or h2 or h3)
    return {"eff": eff, "holm_p": holmed, "sig": sig, "mono": mono,
            "h1": h1, "h2": h2, "h3": h3, "h4": h4,
            "sem_eff": se_all, "adj_dose_sig": adj_sig}


def build_report(sw, mg_cache, anchor_dir):
    rows = collect_rows(sw, mg_cache, anchor_dir)
    L = ["# melittin 梯度判读输出(修复版 v2, 2026-11-26)", "",
         f"> 适用域: {DOMAIN_NOTE}",
         f"> {EVENT_NOTE}",
         f"> {SS_BRACKET_NOTE}",
         f"> {N4_CONFIDENCE_NOTE}",
         "> 判定=机械四分支(H1/H2/H3/H4, 规则见文件头), 置换 p+全表 Holm; "
         "只报支持/不支持/分不开, 不赋概率(裁定②原文)。", ""]
    L.append("## 负载-响应数据表(主读数=水事件率 ev/ns)")
    L.append("")
    L.append("| 肽系 | 指标 | 1:128 | 1:64 | 1:32 | bare地板 |")
    L.append("|---|---|---|---|---|---|")
    bare_w = rows["bare_w"]
    for pep, key in (("melittin", "mel_w"), ("scr", "scr_w")):
        cells = []
        for dose, _m, _s in DOSES:
            v = rows[dose][key]
            cells.append(f"{mean(v):.2f}±{sem(v):.2f}(n={len(v)})" if v else "缺")
        L.append(f"| {pep} | 水事件率 | " + " | ".join(cells) +
                 (f" | {mean(bare_w):.2f}±{sem(bare_w):.2f}(n={len(bare_w)}) |"
                  if bare_w else " | 缺 |"))
    for m, mn in (("thickness", "厚度nm"), ("APL", "APL nm²"),
                  ("P2_DLPC", "P2(DLPC)"), ("contacts_PO4", "PO4接触")):
        s = rows.get(f"struct_{m}")
        if not s or s["bare"] is None:
            continue
        for pep in ("mel", "scr"):
            cells = []
            for dose, _m2, _s2 in DOSES:
                v = s[pep].get(dose)
                cells.append(f"{mean(v):.4f}±{sem(v):.4f}" if v else "缺")
            L.append(f"| {pep} | {mn} | " + " | ".join(cells) +
                     f" | {mean(s['bare']):.4f} |")
    L.append("")
    L.append("## 分支判读(机械; 逐分支触发布尔+依据)")
    L.append("")
    ready = bool(bare_w)
    verdicts = {}
    for pep, key in (("melittin", "mel_w"), ("scr", "scr_w")):
        data = {dose: rows[dose][key] for dose, _m, _s in DOSES}
        if not all(data.values()):
            L.append(f"- {pep}: 数据未齐(PENDING)——需要 1:128/1:64/1:32 各≥2 副本 + bare≥2")
            verdicts[pep] = "PENDING"
            ready = False
            continue
        b = branch_logic(data, bare_w)
        verdicts[pep] = b
        L.append(f"### {pep}")
        L.append("")
        L.append(f"- 效应(vs bare): " + ", ".join(f"{d}: {b['eff'][d]:+.2f}" for d in b["eff"]))
        L.append(f"- Holm 后显著剂量: " + (", ".join(d for d, s in b["sig"].items() if s)
                                          or "无"))
        L.append(f"- 单调升(1:128≤1:64≤1:32): {'是' if b['mono'] else '否'}; "
                 f"相邻剂量差显著: {b['adj_dose_sig'] or '无'}")
        trig = [name for name in ("h1", "h2", "h3", "h4") if b[name]]
        L.append(f"- **分支触发: {'/'.join(trig)}** "
                 f"(H1剂量地板={b['h1']}, H2真抗={b['h2']}, H3构造读数={b['h3']}, "
                 f"H4乱序/噪声={b['h4']})")
        L.append("")
    if ready and len(verdicts) == 2 and all(v != "PENDING" for v in verdicts.values()):
        m_, s_ = verdicts["melittin"], verdicts["scr"]
        same_dir = all((m_["eff"][d] > 0) == (s_["eff"][d] > 0)
                       for d in m_["eff"])
        L.append(f"两肽同向: {'是' if same_dir else '否'}——同向=载荷效应支持; "
                 f"分叉=序列效应方向(解释树原文)。")
        L.append("")
    L.append("注: 判定输出为机械分支; 分支归属的规范侧终判随正本签发。")
    return verdicts, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help="v22_water_sweep.json")
    ap.add_argument("--mg-cache", required=True, help="t1_cache_melgrad 目录")
    ap.add_argument("--anchor", required=True, help="anchor cache 目录(bare/melittin/scr)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    sw = json.load(open(args.sweep)) if os.path.exists(args.sweep) else {}
    _v, L = build_report(sw, args.mg_cache, args.anchor)
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"MELGRAD_V2_DONE -> {args.out}")


if __name__ == "__main__":
    main()
