#!/usr/bin/env python3
"""make_figures_paper_v4.py — 论文第四期配图(2026-12-15)
数据来源(全部为已验收 v2.1 报告实测值, 逐条标注):
  t1_judge_{plant,fungal}_v2_1.md (2026-12-02 n=8 主表) /
  t1_judge_{side}_batch{2,3}_v2_1.md (2026-12-03~05 族表 n=8 重跑) /
  core_water_occupancy_calib_20261202.md (第0.5步 56 套) /
  water_gate_ladder_v2_1.md / 任务三真菌_两族并列汇总_20261206.md /
  全部筛选序列总汇总_20261123.xlsx (IC50)
第四期相对 v3 的变化: (a) 全部灰区族以 n=8 数值入图; (b) Fig3 改为双通道
(换边计数=低于分辨率 vs 核心区水占有率=剂量单调检出); (c) 锚值统一取
batch2/3 n=8 组均值表。
图内标签用英文(投稿口径), 中文说明在论文正文图注。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.join(os.path.dirname(__file__), "figs_paper_v4")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

# ── 数据(来源: 各 v2.1 判分报告 n=8 版; charge=tpr实测口径) ──
# name: (charge, plant_thick, plant_contacts, fungal_thick, fungal_contacts, group)
D = {
 "melittin":  (+6, -0.0568, 0.1211, -0.0641, 0.0734, "anchor"),
 "scr(AMP7)": (+5, -0.0408, 0.0907, -0.0838, 0.0938, "scrambled"),
 "PT23":      (+6, -0.0560, 0.1132, -0.0731, 0.1240, "candidate"),
 "PT23-scr":  (+6, -0.0137, 0.1058, -0.0235, 0.1188, "scrambled"),
 "PT23-tag":  (+5, -0.0561, 0.1322, -0.0332, 0.0563, "tag"),
 "AMP7":      (+5, -0.0339, 0.1047, -0.0337, 0.0611, "candidate"),
 "AMP7-amide":(+6, -0.0333, 0.1205, -0.0439, 0.0855, "candidate"),
 "AMP1b":     (+4, -0.0199, 0.0496, -0.0006, 0.0038, "candidate"),
 "AMP42b":    (+7, -0.0375, 0.0653, -0.0416, 0.0477, "candidate"),
 "AMP176":    (+8, -0.0040, 0.0164, +0.0027, 0.0009, "candidate"),
 "PT105":     (+6, -0.0157, 0.0780, -0.0091, 0.0266, "mismatch"),
 "PT81":      (+6, -0.0181, 0.1044, -0.0181, 0.0480, "twin"),
 "PT2":       (+6, -0.0103, 0.0416, -0.0073, 0.0143, "negative"),
 "106":       (+7, -0.0071, 0.0159, -0.0006, 0.0021, "negative"),
 "R41":       (+7, -0.0521, 0.1156, -0.0675, 0.1162, "negative*"),
}
N8 = {"PT23", "PT23-scr", "AMP7-amide", "PT105", "R41"}  # 本期升 n=8 的族(双膜)
COLOR = {"anchor": "#8c8c8c", "scrambled": "#1f77b4", "candidate": "#2ca02c",
         "tag": "#9467bd", "mismatch": "#ff7f0e", "twin": "#17becf",
         "negative": "#d62728", "negative*": "#d62728"}

# ── Fig 1: 膜扰动全景(厚度效应, 两膜, 按幅度排序; 标电荷; n=8 族加粗标签) ──
names = [k for k in D if D[k][1] is not None]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.8), sharey=False)
for ax, side, ti in ((axes[0], 1, "Plant membrane"), (axes[1], 3, "Fungal membrane")):
    fs = [k for k in names if D[k][side] is not None]
    fs.sort(key=lambda k: D[k][side])
    y = np.arange(len(fs))[::-1]
    ax.barh(y, [D[k][side] for k in fs], color=[COLOR[D[k][5]] for k in fs],
            edgecolor="k", linewidth=0.4)
    labels = [f"{k} ({D[k][0]:+d})" + (" *" if k in N8 else "") for k in fs]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
    ax.axvline(0, c="k", lw=0.8)
    ax.set_title(f"{ti}", fontsize=10)
    ax.set_xlabel("Thickness effect vs bare (nm)")
axes[0].annotate("* upgraded to n=8 this issue\nR41: negative control (frozen,\nunder 3-line audit)", xy=(0.98, 0.02),
                 xycoords="axes fraction", ha="right", fontsize=7, color="#d62728")
fig.suptitle("Fig 1  Membrane thinning by peptide (label = net charge from tpr; * = n=8)", fontsize=10)
fig.savefig(f"{OUT}/fig1_thick_panorama.png"); plt.close(fig)

# ── Fig 2: 净电荷 vs 扰动幅度(无单调关系; 植物膜 n=8 值) ──
fig, ax = plt.subplots(figsize=(5.2, 4))
for k, v in D.items():
    if v[1] is None: continue
    ax.scatter(v[0], -v[1], c=COLOR[v[5]], s=46, edgecolor="k", linewidth=0.4, zorder=3)
    ax.annotate(k, (v[0], -v[1]), textcoords="offset points", xytext=(4, 3), fontsize=7)
ax.set_xlabel("Net charge (measured, tpr)"); ax.set_ylabel("|Thickness effect| plant (nm)")
ax.set_title("Fig 2  No monotonic charge–perturbation relationship", fontsize=10)
ax.grid(alpha=0.3, zorder=0)
fig.savefig(f"{OUT}/fig2_charge_vs_effect.png"); plt.close(fig)

# ── Fig 3: 通透化双通道(左=换边计数 v3 口径平线; 右=核心区水占有率剂量单调) ──
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
# 左: water side-switch rate (water_gate_ladder_v2_1.md)
dose_lbl = ["1:128", "1:64", "1:32", "1:16", "1:16 bilat"]
mel_ev  = [0.57, 0.53, 0.53, 0.4487, 0.4625]
scr_ev  = [0.56, 0.53, 0.50, 0.5172, 0.5250]
ax = axes[0]
ax.plot(range(5), mel_ev, "o-", c="k", label="melittin")
ax.plot(range(5), scr_ev, "s--", c="#1f77b4", label="scrambled")
ax.axhspan(0.5535-0.01, 0.5535+0.01, color="grey", alpha=0.25, label="bare floor ±SEM")
ax.set_xticks(range(5)); ax.set_xticklabels(dose_lbl, fontsize=8)
ax.set_ylabel("Water side-switch rate (events/ns)")
ax.set_xlabel("Peptide:lipid ratio (plant membrane)")
ax.set_title("Channel A: side-switch counting\n(verdict: below model resolution)", fontsize=9)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
# 右: core water occupancy (core_water_occupancy_calib_20261202.md, mean_w ± SEM)
groups = ["1:128", "1:64", "1:32", "1:16", "bilat 1:8"]
mel_w   = [1.5736, 3.3009, 3.6530, 7.9583, 8.9419]
mel_sem = [0.1457, 0.3122, 0.6909, 0.8468, 1.3554]
scr_w   = [1.1122, 2.3684, 5.9445, 12.3147, 15.9273]
scr_sem = [0.0728, 0.2743, 0.5291, 3.3296, 2.1954]
ax = axes[1]
x = np.arange(5)
ax.errorbar(x, mel_w, yerr=mel_sem, fmt="o-", c="k", capsize=3, label="melittin")
ax.errorbar(x, scr_w, yerr=scr_sem, fmt="s--", c="#1f77b4", capsize=3, label="scrambled")
ax.axhline(0.8478, c="grey", ls=":", lw=1.2)
ax.text(0.05, 1.15, "bare 0.85±0.02", fontsize=7.5, color="grey")
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8)
ax.set_ylabel("Core-zone water beads per frame (|z-z_c|<1.0 nm)")
ax.set_xlabel("Peptide:lipid ratio (plant membrane)")
ax.set_title("Channel B: core-water occupancy\n(10/10 groups detected, dose-monotonic)", fontsize=9)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.suptitle("Fig 3  Permeation axis is channel-dependent: flat in side-switch counting,\nmonotonic in core-water occupancy (plant membrane)", fontsize=9.5)
fig.savefig(f"{OUT}/fig3_water_dual_channel.png"); plt.close(fig)

# ── Fig 4: MD(真菌膜接触效应, n=8) vs 体外 IC50 对账 ──
corr = [("PT23", 9.39, 0.1240, False), ("melittin", None, 0.0734, None),
        ("AMP7", 0.35, 0.0611, False), ("AMP176", 5.50, 0.0009, False),
        ("PT105", 6.24, 0.0266, False), ("PT81", 6.21, 0.0480, False),
        ("PT2", None, 0.0143, True), ("106", None, 0.0021, True), ("R41", None, 0.1162, True)]
fig, ax = plt.subplots(figsize=(5.6, 4))
for name, ic, ct, dead in corr:
    if dead:
        ax.scatter(150, ct, marker=">", c="#d62728", s=50, zorder=3)
        ax.annotate(f"{name} (dead)", (150, ct), textcoords="offset points",
                    xytext=(-6, 5), ha="right", fontsize=7.5)
    elif ic is not None:
        ax.scatter(ic, ct, c="#2ca02c", s=50, edgecolor="k", linewidth=0.4, zorder=3)
        ax.annotate(name, (ic, ct), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
ax.axvline(150, ls=":", c="#d62728")
ax.text(148, 0.108, "no activity\n(right-censored)", fontsize=7, color="#d62728", ha="right")
ax.set_xscale("log"); ax.set_xlim(0.2, 300)
ax.set_xlabel("In vitro IC50 (uM, F. oxysporum; lower = more potent)")
ax.set_ylabel("MD fungal-membrane contact effect (n=8 where upgraded)")
ax.set_title("Fig 4  MD vs plate assay: concordant at both ends,\ndissociated at R41 (frozen, under audit)", fontsize=9.5)
ax.grid(alpha=0.3)
fig.savefig(f"{OUT}/fig4_md_vs_ic50.png"); plt.close(fig)

print("FIGS_OK ->", OUT, sorted(os.listdir(OUT)))
