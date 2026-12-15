# 判分器修复包 scorer_fix_v2 测试证据 (2026-11-26 17:24:22)

## 环境: md_prep/venv (numpy 2.5.4 / scipy 1.18.1 / MDAnalysis 2.11.0 / pytest 9.2.0)

```
============================= test session starts ==============================
platform darwin -- Python 3.12.2, pytest-9.2.0, pluggy-1.7.0 -- <PROJECT_ROOT>/md_prep/venv/bin/python
rootdir: <PROJECT_ROOT>
collecting ... collected 68 items

md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[AMP176-APL--0.0042] PASSED [  1%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[AMP176-contacts_PO4-0.0156] PASSED [  2%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[PT23-thickness--0.0567] PASSED [  4%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[PT23-APL-0.0058] PASSED [  5%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[PT23-tag-contacts_PO4-0.1255] PASSED [  7%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[AMP7_acid-thickness--0.0339] PASSED [  8%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[melittin-thickness--0.0518] PASSED [ 10%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_effect_values_match_audit[AMP7-scr-P2_DLPC--0.0317] PASSED [ 11%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_close_to_audit[AMP176-APL-0.025] PASSED [ 13%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_close_to_audit[AMP176-P2_POPE-0.055] PASSED [ 14%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_close_to_audit[AMP176-thickness-0.5245] PASSED [ 16%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_close_to_audit[PT23-thickness-0.0012] PASSED [ 17%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_close_to_audit[PT23-APL-0.017] PASSED [ 19%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_perm_p_ordering PASSED [ 20%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_holm_full_table_survivors_plant PASSED [ 22%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_tag_pairing_pt23_p2pope PASSED [ 23%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_tag_pairing_glob_order_would_mispair PASSED [ 25%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_rank3norm_bare_all_replicas PASSED [ 26%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_amp7_vs_scr_paired[thickness-0.0069-True] PASSED [ 27%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_amp7_vs_scr_paired[APL--0.0017-False] PASSED [ 29%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_amp7_vs_scr_paired[P2_DLPC-0.0027-True] PASSED [ 30%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_amp7_vs_scr_unpaired_p2dlpc_contains_zero PASSED [ 32%]
md_prep/scorer_fix_v2/tests/test_audit_golden.py::test_t1_judge_verdicts_on_audit_data PASSED [ 33%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_contacts_pbc_minimum_image PASSED [ 35%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_contacts_old_implementation_misses_boundary_pair PASSED [ 36%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_contacts_sterol_roh_only PASSED [ 38%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_apl_all_lipid_denominator PASSED [ 39%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_water_events_window_only PASSED [ 41%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_structural_window_frames PASSED [ 42%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_window_short_trajectory_falls_back_to_full PASSED [ 44%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_bound_peptide_leaflet PASSED [ 45%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_conv_flag_constant_series PASSED [ 47%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_conv_flag_drifting_series PASSED [ 48%]
md_prep/scorer_fix_v2/tests/test_collector_v2.py::test_classify_peptide_not_lipid PASSED [ 50%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class1_known_zero_effect PASSED [ 51%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class2_known_direction PASSED [ 52%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class3_label_swap PASSED [ 54%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class4_shuffled_file_order PASSED [ 55%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class5_missing_replica PASSED [ 57%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class6_shared_baseline PASSED [ 58%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_class7_duplicate_trajectory PASSED [ 60%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_amp7_p1_weak_band_direction PASSED [ 61%]
md_prep/scorer_fix_v2/tests/test_seven_classes.py::test_melgrad_branch_h1_h2_h4 PASSED [ 63%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_holm_audit_golden PASSED [ 64%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_holm_monotone_and_capped PASSED [ 66%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_holm_single_and_empty PASSED [ 67%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_bh PASSED           [ 69%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_sem_ddof1_ratio_n4 PASSED [ 70%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_sem_small_n PASSED  [ 72%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_perm_exact_small_bruteforce PASSED [ 73%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_perm_min_p_floor_n4v8 PASSED [ 75%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_perm_identical_groups_p_large PASSED [ 76%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_perm_paired_min_p_n4 PASSED [ 77%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_perm_paired_zero_diff_p1 PASSED [ 79%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_boot_ci_known_shift PASSED [ 80%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_boot_ci_seeded_reproducible PASSED [ 82%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_tost_pass_fail_hand_example PASSED [ 83%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_tost_invalid_bound PASSED [ 85%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_equivalence_bound_rule PASSED [ 86%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_replica_id PASSED   [ 88%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_pair_by_replica_shuffled_orders PASSED [ 89%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_pair_by_replica_missing PASSED [ 91%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_pair_by_replica_no_id_never_positional PASSED [ 92%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_dup_detect PASSED   [ 94%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_converged_flat_vs_step PASSED [ 95%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_sufficiency_no_hardcoded_true PASSED [ 97%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_stronger_side PASSED [ 98%]
md_prep/scorer_fix_v2/tests/test_stats_core.py::test_mval_tuple_or_float PASSED [100%]

============================== 68 passed in 2.88s ==============================
```

## local_work 49 项(不得回归)
```
.................................................                        [100%]
49 passed in 3.31s
```
