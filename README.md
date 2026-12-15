# AMP Membrane MD Screening

**Pre-registered Martini 3 coarse-grained MD screening of machine-learning-designed
antifungal peptides on plant and fungal model membranes.**

> >1,400 µs of aggregate trajectory · ~250 peptide–membrane systems · 8× RTX 5090 ·
> 20+ peptide entities (6 ML-designed candidates + scrambled/tagged/amidated/negative
> controls) · fully pre-registered predictions · independently audited statistics ·
> n=8 replica closure on all primary families.

## TL;DR — five reproducible mechanistic findings

1. **Sequence organization, not net charge or composition, governs membrane
   restructuring.** A scrambled peptide with identical composition and charge (+6)
   keeps membrane binding but only 24–32% of the parent's thinning effect
   (n=8 direct difference: −0.042 / −0.050 nm, exact permutation p < 0.001,
   12,870 enumerations).
2. **Membrane perturbation is non-monotonic in net charge (+4 to +8)**, and the
   descriptor-ranked "top-3" peptide **106** is TOST-equivalent to the bare
   membrane on both membranes — MD negative predictive value beats simple
   descriptors.
3. **Binding, restructuring and killing dissociate into three independent gates**
   (binds-without-restructuring scrambled control; deepest-restructuring yet
   in vitro-inactive R41, held frozen pending purity audit).
4. **Permeabilization is channel-dependent:** water side-switch counting detects
   nothing across a 4× dose ladder (below model resolution), whereas **core-zone
   water occupancy** rises dose-monotonically in 10/10 calibration groups and
   reproduces the structural three-tier separation across candidates
   (PT23 +2.34 ≫ scr +0.13 ≈ 106 +0.11 W/bead·frame).
5. **Structure and water entry are decoupled:** the plant-protective leader
   **AMP1b** is structurally equivalent to bare membrane yet admits substantial
   core water (+1.33, diagnostic n=4) — a "structurally quiet water-gate opener".

![Key figure](figures/fig1_thick_panorama.png)

## Repository layout

```
paper/     Full project paper (bilingual abstract, 5 figures, 3 tables)
figures/   Publication-style figures (figs 1–5, reproducible via code/)
code/      scorer_fix_v2: frozen statistical scoring pipeline
           (exact permutation + family-wise Holm + TOST + bootstrap,
           69+49 unit tests, audit-gold-standard regression passed)
           plus analysis/direct-difference/paired/core-water scripts
data/      All adjudicated result tables (per-metric CI/Holm/p, both membranes)
```

## Statistical pipeline (frozen contract)

Effect = group mean − shared bare baseline; SEM ddof=1; 95% CI by replica-bootstrap
(fixed seed); significance by **two-sided exact permutation** with **family-wise
Holm** gating; equivalence by **TOST** (90% CI within ±25% of the melittin-anchor
effect); convergence = |z|<3 on 50-ns block averages of the last 1 µs. Verdict
vocabulary is closed: detected / not detected / equivalent / grey-zone. Full
contract: `code/scorer_fix_v2/stats_core.py` (single source of truth).

## Reproduction pointers

- `code/direct_diff_pt23scr_n8.py` — n=8 direct-difference test (main finding #1)
- `code/paired_amide_acid_n8_local.py` — n=8 paired amidation test
- `code/calc_core_water_cand.py` — core-water occupancy channel (channel B)
- `code/make_figures_paper_v4.py`, `code/make_fig5_core_water.py` — all figures
- `data/` — every adjudicated table behind each number in the paper

Paths inside analysis scripts are placeholders (`<PROJECT_ROOT>`, `<MD_RUNS_ROOT>`);
raw trajectories (1.7 TB) are not redistributed, all adjudicated values are
recomputable from `data/` + `code/`.

## Author

**Zeyuan Ma** — designed and operated the full pipeline: membrane/peptide system
design, pre-registered statistical contract, GPU fleet orchestration
(adaptive plateau-stop scheduling, allow-listed 2-GPU throttling), adjudication
and paper. If you use this work, please cite:

```bibtex
@misc{ma2026ampmd,
  author = {Zeyuan Ma},
  title  = {Sequence Organization, Not Net Charge, Governs the Membrane-Perturbing
            Behavior of ML-Designed Antifungal Peptides: A Pre-registered Martini 3
            Screening Campaign},
  year   = {2026},
  url    = {https://github.com/zeyyuanma/amp-membrane-md-screening}
}
```

## License

MIT (code) / CC-BY-4.0 (paper, figures, data tables).
