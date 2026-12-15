#!/usr/bin/env python3
"""make_fig5_core_water.py — 论文终稿 Fig5: 候选肽核心区水占有率(通道B候选扩展)
数据: gpu_md/v2_reports_20261201/core_water_candidates_20261215/core_water_candidates_20261215.md
(m=5 Holm; 检出状态按该表)。图内英文, 图注中文。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.join(os.path.dirname(__file__), "figs_paper_v4")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

plant = [  # label, mean, sem, n, detected
    ("bare", 0.8478, 0.0227, 8, None),
    ("106", 0.9607, 0.0709, 4, False),
    ("PT23-scr", 0.9739, 0.0237, 8, True),
    ("AMP7-scr", 2.3684, 0.2743, 8, True),
    ("AMP1b", 2.1800, 0.1493, 4, True),
    ("PT23", 3.1866, 0.3206, 8, True),
]
fungal = [
    ("bare", 0.1939, 0.0121, 8, None),
    ("106", 0.2011, 0.0062, 4, False),
    ("PT23-scr", 0.2087, 0.0095, 8, False),
    ("AMP1b", 0.2011, 0.0179, 4, False),
    ("PT23", 0.2748, 0.0157, 8, True),
    ("melittin", 0.2765, 0.0233, 8, True),
]
COLOR = {"bare": "#8c8c8c", "PT23": "#2ca02c", "PT23-scr": "#1f77b4",
         "AMP7-scr": "#1f77b4", "106": "#d62728", "AMP1b": "#ff7f0e",
         "melittin": "#8c8c8c"}

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ax, data, ti in ((axes[0], plant, "Plant membrane"), (axes[1], fungal, "Fungal membrane")):
    labels = [d[0] for d in data]
    x = np.arange(len(data))
    bars = ax.bar(x, [d[1] for d in data], yerr=[d[2] for d in data],
                  color=[COLOR[l] for l in labels], edgecolor="k", linewidth=0.4,
                  capsize=3)
    for xi, d in zip(x, data):
        lbl, m, s, n, det = d
        star = "*" if det else ("ns" if det is False else "")
        ax.text(xi, m + s + 0.06 * max(v[1] for v in data), f"{star}\n(n={n})",
                ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d[0]}\n({d[3]:+d})" if False else d[0] for d in data], fontsize=8)
    ax.set_ylabel("Core-zone water beads / frame")
    ax.set_title(f"{ti}", fontsize=10)
    ax.grid(alpha=0.3, axis="y", zorder=0)
    ax.set_ylim(0, max(v[1] + v[2] for v in data) * 1.25)
fig.suptitle("Fig 5  Channel-B core-water occupancy across candidates "
             "(* = Holm-detected vs bare; error bars = SEM)", fontsize=9.5)
fig.savefig(f"{OUT}/fig5_core_water_candidates.png")
plt.close(fig)
print("FIG5_OK")
