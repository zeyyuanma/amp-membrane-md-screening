#!/usr/bin/env python3
"""calc_core_water_cand.py — 通道B候选扩展: 候选肽核心区水珠占有率 (纯CPU零卡, 2026-12-15)

负责人授权(2026-12-15 会话): 通道B由标定臂扩展至候选肽。本脚本为
calc_core_water_calib.py(2026-12-02) 的衍生版, 计算口径逐条相同:
  - 轨迹窗口: 末 1µs (last_window_frames, 与 collect_v2 统一)
  - 核心薄层: z_c = 全部 PO4 珠 z 均值; PBC 最小镜像 |z_rel| < 10.0 Å; 数 resname W
  - PBC 跨界哨兵: 圆均值比对 > 2.0 Å 报警
  - 组间: perm_p_two_sided + holm + boot_ci_diff (stats_core 冻结实现)
差异仅:
  (a) SPECS = 候选×双膜 + 各膜裸膜基线 + 真菌侧 melittin 锚(真菌核心水首测, 阳性对照)
      + AMP7-scr plant 复现对照组(与 2026-12-02 per_set 结果 diff 作移植自校验);
  (b) 检验基线按膜分开(plant 候选 vs plant_base, fungal 候选 vs fungal_base);
  (c) 输出独立目录 reports/core_water_candidates_20261215/ (不动既有任何文件);
  (d) workers 4→8 (<gpu-server> 128 核 92.9% idle 实测; 外层 nice 19, 不干扰 ox_pilot)。
"""
from __future__ import annotations

import concurrent.futures
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path("<MD_RUNS_ROOT>")
CACHE = BASE / "reports/v2_cache"
OUT_DIR = BASE / "reports/core_water_candidates_20261215"
PER_SET_DIR = OUT_DIR / "per_set"

sys.path.insert(0, str(BASE / "analysis/scorer_fix_v2"))
sys.path.insert(0, str(BASE / "analysis"))

from collect_v2 import last_window_frames  # noqa: E402
from md_metrics import load_universe  # noqa: E402
from stats_core import boot_ci_diff, holm, mean, perm_p_two_sided, sem  # noqa: E402

CORE_HALF_A = 10.0  # 1.0 nm
WINDOW_NS = 1000.0
BLOCK_NS = 50.0

# (group_key, label, base_key, [glob patterns])
SPECS = [
    ("plant_base",    "plant 裸膜基线",              "plant_base",
     [f"{CACHE}/B_bare/plant_base_r0*.json"]),
    ("fungal_base",   "fungal 裸膜基线",             "fungal_base",
     [f"{CACHE}/B_bare/fungal_base_r0*.json"]),
    ("PT23_plant",    "PT23 植物",                   "plant_base",
     [f"{CACHE}/C_tier1/PT23_plant_r0[1-4].json", f"{CACHE}/GRAY_P1/PT23_plant_r0[5-8].json"]),
    ("PT23_fungal",   "PT23 真菌",                   "fungal_base",
     [f"{CACHE}/C_tier1/PT23_fungal_r0[1-4].json", f"{CACHE}/GRAY_P1/PT23_fungal_r0[5-8].json"]),
    ("PT23scr_plant", "PT23-scr 植物",               "plant_base",
     [f"{CACHE}/E_pt23scr/PT23-scr_v3_plant_r0[1-4].json", f"{CACHE}/GRAY_P1/PT23-scr_plant_r0[5-8].json"]),
    ("PT23scr_fungal", "PT23-scr 真菌",              "fungal_base",
     [f"{CACHE}/E_pt23scr/PT23-scr_v3_fungal_r0[1-4].json", f"{CACHE}/GRAY_P1/PT23-scr_fungal_r0[5-8].json"]),
    ("106_plant",     "106 植物(阴性)",              "plant_base",
     [f"{CACHE}/BATCH3/106_plant_r0*.json"]),
    ("106_fungal",    "106 真菌(阴性)",              "fungal_base",
     [f"{CACHE}/BATCH3/106_fungal_r0*.json"]),
    ("AMP1b_plant",   "AMP1b 植物(诱导防御候选)",    "plant_base",
     [f"{CACHE}/BATCH2/AMP1b_plant_r0*.json"]),
    ("AMP1b_fungal",  "AMP1b 真菌",                  "fungal_base",
     [f"{CACHE}/BATCH2/AMP1b_fungal_r0*.json"]),
    ("melittin_fungal", "melittin 真菌锚(阳性对照)", "fungal_base",
     [f"{CACHE}/A_anchor_v3/melittin_anchor_v3_fungal_r0*.json"]),
    ("scr_check_plant", "AMP7-scr 植物复现对照组",   "plant_base",
     [f"{CACHE}/D_amp7/AMP7-scr_plant_r0*.json"]),
]


def _sem_ddof1(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    return float(np.std(arr, ddof=1) / math.sqrt(len(arr)))


def process_one(task: tuple[str, str, str]) -> dict:
    grp, set_name, run_dir = task
    out_json = PER_SET_DIR / f"{set_name}.json"
    u = load_universe(run_dir, "md.tpr", "md.xtc")
    dt = float(u.trajectory.dt) if u.trajectory.dt else 100.0
    sf, nwf, w_actual = last_window_frames(u, WINDOW_NS)
    po4 = u.select_atoms("name PO4")
    water = u.select_atoms("resname W")

    counts = []
    areas = []
    pbc_max_diff = 0.0
    for ts in u.trajectory[sf:]:
        Lz = float(ts.dimensions[2])
        zp = po4.positions[:, 2]
        mid = float(zp.mean())
        ang = 2.0 * math.pi * (zp % Lz) / Lz
        mid_circ = (math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean())) % (2.0 * math.pi)) * Lz / (2.0 * math.pi)
        diff = abs(((mid - mid_circ + Lz / 2.0) % Lz) - Lz / 2.0)
        if diff > pbc_max_diff:
            pbc_max_diff = diff
        zw = water.positions[:, 2]
        zc = (zw - mid + Lz / 2.0) % Lz - Lz / 2.0
        n_core = int(np.sum(np.abs(zc) < CORE_HALF_A))
        counts.append(n_core)
        areas.append(float(ts.dimensions[0] * ts.dimensions[1] / 100.0))

    arr = np.asarray(counts, dtype=float)
    area_arr = np.asarray(areas, dtype=float)
    blk_frames = max(1, int(round(BLOCK_NS * 1000.0 / dt)))
    n_blks = len(arr) // blk_frames
    blk_means = [float(arr[i * blk_frames:(i + 1) * blk_frames].mean()) for i in range(n_blks)]
    sem_blk = _sem_ddof1(np.asarray(blk_means, dtype=float)) if n_blks >= 2 else _sem_ddof1(arr)

    mean_w = float(arr.mean())
    mean_area = float(area_arr.mean())
    rec = {
        "group": grp,
        "set": set_name,
        "dir": run_dir,
        "window_ns": float(w_actual),
        "start_frame": int(sf),
        "n_frames": int(len(arr)),
        "dt_ps": dt,
        "n_water_total": int(len(water)),
        "n_po4": int(len(po4)),
        "core_half_nm": 1.0,
        "mean_w": mean_w,
        "sem_frame": _sem_ddof1(arr),
        "sem_50ns_block": sem_blk,
        "n_blocks_50ns": int(n_blks),
        "area_nm2": mean_area,
        "mean_w_per_nm2": mean_w / mean_area if mean_area > 0 else 0.0,
        "frac_frames_ge1": float(np.mean(arr >= 1)),
        "max_w": int(arr.max()) if len(arr) else 0,
        "pbc_mid_vs_circ_max_diff_A": float(pbc_max_diff),
        "pbc_wrap_flag": bool(pbc_max_diff > 2.0),
    }
    out_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return rec


def compare_groups(by_grp: dict[str, list[dict]], treat_keys: list[str], base_key: str, metric: str) -> list[dict]:
    bare_vals = [r[metric] for r in by_grp[base_key]]
    bare_m = mean(bare_vals)
    bare_s = sem(bare_vals)
    rows = []
    for gk in treat_keys:
        vals = [r[metric] for r in by_grp[gk]]
        m = mean(vals)
        s = sem(vals)
        eff = m - bare_m
        ci_lo, ci_hi = boot_ci_diff(vals, bare_vals)
        p, method, nperm = perm_p_two_sided(vals, bare_vals)
        rows.append({
            "group": gk, "n": len(vals), "mean": m, "sem": s,
            "bare_mean": bare_m, "bare_sem": bare_s, "eff": eff,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "p": p, "method": method, "nperm": nperm,
        })
    hp = holm([r["p"] for r in rows])
    for r, h in zip(rows, hp):
        r["holm"] = h
        r["det"] = bool(h < 0.05)
    return rows


def md_table(rows: list[dict], meta_labels: dict, base_key: str, bm: float, bs: float, metric: str, fmt: str) -> list[str]:
    L = ["| 组 | n | 均值 ± SEM | 相对裸膜效应 | 95% CI | p (perm) | Holm | 检出 |",
         "|---|---:|---:|---:|---|---:|---:|---|",
         f"| `{base_key}` (裸膜) | 8 | " + (fmt % bm) + " ± " + (fmt % bs) + " | 0 | — | — | — | 基线 |"]
    for r in rows:
        L.append(
            f"| `{r['group']}` ({meta_labels[r['group']]}) | {r['n']} | " + (fmt % r["mean"]) + " ± " + (fmt % r["sem"]) +
            f" | {r['eff']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
            f"{r['p']:.4f} ({r['method']}) | {r['holm']:.4f} | {'检出' if r['det'] else '未检出'} |"
        )
    return L


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_SET_DIR.mkdir(parents=True, exist_ok=True)

    tasks = []
    meta_labels = {}
    for gk, label, base_key, pats in SPECS:
        meta_labels[gk] = label
        for pat in pats:
            for jf in sorted(glob.glob(pat)):
                d = json.load(open(jf)).get("dir", "")
                tasks.append((gk, Path(jf).stem, d))
    print(f"START core_water_candidates tasks={len(tasks)} workers=8", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, rec in enumerate(ex.map(process_one, tasks), 1):
            results.append(rec)
            if idx % 8 == 0 or idx == len(tasks):
                print(f"  done {idx}/{len(tasks)} ({time.time()-t0:.1f}s) last={rec['set']} mean_w={rec['mean_w']:.4f} pbc={rec['pbc_mid_vs_circ_max_diff_A']:.2f}A", flush=True)

    by_grp: dict[str, list[dict]] = {}
    for r in results:
        by_grp.setdefault(r["group"], []).append(r)
    for gk in by_grp:
        by_grp[gk].sort(key=lambda x: x["set"])
    pbc_flags = [r["set"] for r in results if r["pbc_wrap_flag"]]

    plant_treat = ["PT23_plant", "PT23scr_plant", "106_plant", "AMP1b_plant", "scr_check_plant"]
    fungal_treat = ["PT23_fungal", "PT23scr_fungal", "106_fungal", "AMP1b_fungal", "melittin_fungal"]
    plant_w = compare_groups(by_grp, plant_treat, "plant_base", "mean_w")
    plant_wa = compare_groups(by_grp, plant_treat, "plant_base", "mean_w_per_nm2")
    fungal_w = compare_groups(by_grp, fungal_treat, "fungal_base", "mean_w")
    fungal_wa = compare_groups(by_grp, fungal_treat, "fungal_base", "mean_w_per_nm2")

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "window_ns": WINDOW_NS, "core_half_nm": 1.0,
        "total_sets": len(results), "pbc_wrap_flags": pbc_flags,
        "plant_holm_m5_mean_w": plant_w, "plant_holm_m5_mean_w_per_nm2": plant_wa,
        "fungal_holm_m5_mean_w": fungal_w, "fungal_holm_m5_mean_w_per_nm2": fungal_wa,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    def base_ms(key):
        vals = [r["mean_w"] for r in by_grp[key]]
        return mean(vals), sem(vals)

    pbm, pbs = base_ms("plant_base")
    fbm, fbs = base_ms("fungal_base")
    L = [
        "# 通道B候选扩展：候选肽核心区水珠占有率（双膜, 2026-12-15）",
        "",
        f"> 生成时间：{summary['generated_at']} | 独立目录：`reports/core_water_candidates_20261215/`（不动既有任何文件）",
        "> 口径与 2026-12-02 标定版逐条相同（末 1µs；z_c=PO4 均值；PBC 最小镜像 |z|<1.0nm；perm+holm+bootstrap）。",
        f"> 裸膜基线: plant {pbm:.4f} ± {pbs:.4f} / fungal {fbm:.4f} ± {fbs:.4f} W/帧 (各 n=8)",
        f"> PBC 跨界哨兵: {len(pbc_flags)} 套触发 ({', '.join(pbc_flags) if pbc_flags else '未发现'})",
        "",
        "## 一、植物膜主表（m=5 Holm, vs plant_base）",
        "",
    ]
    L += md_table(plant_w, meta_labels, "plant_base", pbm, pbs, "mean_w", "%.4f")
    L += ["", "## 二、真菌膜主表（m=5 Holm, vs fungal_base；真菌侧核心水首测）", ""]
    L += md_table(fungal_w, meta_labels, "fungal_base", fbm, fbs, "mean_w", "%.4f")
    L += ["", "## 三、逐套明细（全部 " + str(len(results)) + " 套, 末 1µs）", "",
          "| 组 | 体系 | 窗(ns) | 帧数 | mean_w | SEM(50ns块) | mean_w/nm² | P(W≥1) | max_W | PBC差(Å) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for gk, _, _, _ in SPECS:
        for r in by_grp.get(gk, []):
            L.append(
                f"| `{gk}` | `{r['set']}` | {r['window_ns']:.0f} | {r['n_frames']} | "
                f"{r['mean_w']:.4f} | {r['sem_50ns_block']:.4f} | {r['mean_w_per_nm2']:.6f} | "
                f"{r['frac_frames_ge1']*100:.2f}% | {r['max_w']} | {r['pbc_mid_vs_circ_max_diff_A']:.2f} |"
            )
    (OUT_DIR / "core_water_candidates_20261215.md").write_text("\n".join(L) + "\n")
    print(f"CORE_WATER_CAND_DONE sets={len(results)} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
