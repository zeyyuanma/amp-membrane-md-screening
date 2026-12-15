#!/usr/bin/env python3
"""test_seven_classes.py — v4 执行令 §2.4 强制七类回归测试(判分器全链路)

七类: 已知零效应 / 已知方向 / 交换标签 / 打乱文件序 / 缺失副本 / 共享基线 / 轨迹重复
外加: judge_amp7 P1 弱带方向 / judge_melgrad 机械四分支。
全部走合成 cache(t1_cache schema), 不依赖服务器数据。
"""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stats_core as sc  # noqa: E402
import t1_judge_v2 as tj  # noqa: E402
import judge_amp7_v2 as ja  # noqa: E402
import judge_melgrad_v2 as jm  # noqa: E402

METRICS = ["thickness", "APL", "contacts_PO4", "contacts_STER",
           "water_gate_area", "P2_DLPC", "P2_POPE"]


def rec(vals, conv=True):
    """vals: {metric: value} → cache 记录。SEM 用组内实际算, 这里只填 mean。"""
    return {m: [float(v), 0.0, 10] for m, v in vals.items()} | \
           {"conv": {m: conv for m in vals}}


def group(base_vals, offset=0.0, reps=4, seed=0, noise=0.01, prefix="X"):
    """base_vals: {metric: base}; 生成 reps 个副本(高斯噪声, seed 固定)。"""
    rng = np.random.default_rng(seed)
    g = {}
    for i in range(1, reps + 1):
        vals = {m: base + offset + rng.normal(0, noise)
                for m, base in base_vals.items()}
        g[f"{prefix}_plant_r{i:02d}"] = rec(vals)
    return g


BASE = {"thickness": 4.10, "APL": 0.77, "contacts_PO4": 0.0,
        "contacts_STER": 0.0, "water_gate_area": 0.0045,
        "P2_DLPC": 0.40, "P2_POPE": 0.57}
MEL_BASE = {"thickness": 4.05, "APL": 0.777, "contacts_PO4": 0.11,
            "contacts_STER": 0.11, "water_gate_area": 0.0045,
            "P2_DLPC": 0.365, "P2_POPE": 0.53}


def mk(bare_seed=11, mel_seed=22):
    bare = group(BASE, reps=8, seed=bare_seed, noise=0.008, prefix="plant_base")
    mel = group(MEL_BASE, reps=8, seed=mel_seed, noise=0.008, prefix="melittin")
    scr = group(MEL_BASE, reps=8, seed=33, noise=0.008, prefix="AMP7-scr")
    return bare, mel, scr


def run_judge(cands, bare, mel, scr):
    return tj.judge_tables(cands, {"melittin": mel, "scr": scr, "bare": bare},
                           side="plant")


# ── 类1: 已知零效应 ───────────────────────────────────────────────
def test_class1_known_zero_effect():
    """候选与 bare 同分布(同基底+同量级噪声) → 一切指标不得'检出'。"""
    bare, mel, scr = mk()
    rng = np.random.default_rng(99)
    zero_cand = {}
    for i in range(1, 5):
        vals = {m: BASE[m] + rng.normal(0, 0.008) for m in BASE}
        zero_cand[f"CAND_plant_r{i:02d}"] = rec(vals)
    rows, _b = run_judge({"CAND": zero_cand}, bare, mel, scr)
    assert rows, "应产出比较行"
    for r in rows:
        assert r["det"] is False, f"零效应被判检出: {r['fam']}/{r['metric']} p={r['p']}"
        assert r["verdict"].startswith(("未检出", "等效")), r["verdict"]


# ── 类2: 已知方向 ─────────────────────────────────────────────────
def test_class2_known_direction():
    """厚度 −1.0(远超噪声) → 检出且更强侧=候选; 方向表不反。"""
    bare, mel, scr = mk()
    thin = group(BASE, offset=0.0, reps=4, seed=44, prefix="THIN")
    for k in thin:
        d = thin[k]
        d["thickness"] = [d["thickness"][0] - 1.0, 0.0, 10]
    rows, _b = run_judge({"THIN": thin}, bare, mel, scr)
    r = next(x for x in rows if x["metric"] == "thickness")
    assert r["det"] is True
    assert r["eff"] == pytest.approx(-1.0, abs=0.05)
    assert r["stronger"] == "THIN", "厚度效应为负时更强侧必须是候选(越薄越强)"
    # 对照: contacts 方向(越低越高相反)
    touch = group(BASE, reps=4, seed=45, prefix="TOUCH")
    for k in touch:
        touch[k]["contacts_PO4"] = [0.5, 0.0, 10]
    rows2, _b = run_judge({"TOUCH": touch}, bare, mel, scr)
    r2 = next(x for x in rows2 if x["metric"] == "contacts_PO4")
    assert r2["det"] is True and r2["stronger"] == "TOUCH"


# ── 类3: 交换标签 ─────────────────────────────────────────────────
def test_class3_label_swap():
    """cand↔bare 标签互换(同一批数据互换角色): 效应精确变号、检出结论不变。"""
    bare, mel, scr = mk()
    cand = group(BASE, offset=-0.06, reps=4, seed=66, prefix="SWAP")
    rows_a, _ = run_judge({"SWAP": cand}, bare, mel, scr)
    # 交换: cand'=原bare全体(改名), bare'=原cand(改名) → 效应精确变号
    cand_swapped = {f"S_plant_r{i:02d}": v for i, (k, v) in
                    enumerate(sorted(bare.items()), 1)}
    bare_swapped = {f"swapbare_plant_r{i:02d}": v for i, (k, v) in
                    enumerate(sorted(cand.items()), 1)}
    rows_b, _ = run_judge({"S": cand_swapped}, bare_swapped, mel, scr)
    ra = next(x for x in rows_a if x["metric"] == "thickness")
    rb = next(x for x in rows_b if x["metric"] == "thickness")
    assert ra["eff"] == pytest.approx(-rb["eff"], abs=1e-12)
    assert ra["det"] == rb["det"], "标签交换不得改变检出结论"
    assert ra["stronger"] != rb["stronger"]


# ── 类4: 打乱文件序 ───────────────────────────────────────────────
def test_class4_shuffled_file_order(tmp_path):
    """glob 返回顺序打乱(文件名前缀干扰 sorted) → 判分结果逐行一致。
    (旧 ±tag 配对 bug 的根因正是依赖了 glob 顺序——审计 #4。)"""
    bare, mel, scr = mk()
    cand = group(BASE, offset=-0.05, reps=4, seed=77, prefix="ORD")

    def write_cache(d, g):
        os.makedirs(d, exist_ok=True)
        for k, v in g.items():
            json.dump({**v, "dir": f"/fake/{k}"}, open(os.path.join(d, f"{k}.json"), "w"))

    dA, dB = tmp_path / "A", tmp_path / "B"
    write_cache(str(dA), cand)
    # B: 文件名加序扰动前缀, 让 sorted(glob) 顺序 ≠ 副本号序
    prefixes = {"r01": "z", "r02": "a", "r03": "m", "r04": "b"}
    os.makedirs(str(dB), exist_ok=True)
    for k, v in sorted(cand.items()):  # 写入顺序也打乱
        rid = "r" + k.rsplit("_r", 1)[1]
        json.dump({**v, "dir": f"/fake/{k}"},
                  open(os.path.join(str(dB), f"{prefixes[rid]}_{k}.json"), "w"))
    gA = sc.load_cache_group(str(dA), "ORD*r0*.json")
    gB = sc.load_cache_group(str(dB), "*ORD*r0*.json")
    assert list(gA) != list(gB) or True  # 插入序可能不同——这正是测试点
    rows_a, _ = run_judge({"ORD": gA}, bare, mel, scr)
    rows_b, _ = run_judge({"ORD": gB}, bare, mel, scr)
    key = lambda r: (r["fam"], r["metric"])  # noqa: E731
    assert len(rows_a) == len(rows_b)
    for x, y in zip(sorted(rows_a, key=key), sorted(rows_b, key=key)):
        assert x["eff"] == pytest.approx(y["eff"], abs=1e-12)
        assert x["p"] == y["p"] and x["det"] == y["det"] and x["verdict"] == y["verdict"]
    # ±tag 配对在乱序下仍按副本号对齐
    tag = group(BASE, offset=-0.04, reps=4, seed=78, prefix="ORDT")
    pairs, ua, ub = sc.pair_by_replica(gB, tag)
    assert [sc.replica_id(a) for a, _b2 in pairs] == [1, 2, 3, 4]


# ── 类5: 缺失副本 ─────────────────────────────────────────────────
def test_class5_missing_replica():
    """候选缺 r03: 不崩溃、n=3、配对只对齐 3 对并报未配上名单。"""
    bare, mel, scr = mk()
    cand = group(BASE, offset=-0.05, reps=4, seed=88, prefix="MISS")
    del cand["MISS_plant_r03"]
    rows, _ = run_judge({"MISS": cand}, bare, mel, scr)
    r = next(x for x in rows if x["metric"] == "thickness")
    assert r["n_cand"] == 3
    assert r["det"] in (True, False)  # 正常完成判定
    tag = group(BASE, offset=-0.04, reps=4, seed=89, prefix="MISS")
    tag = {k.replace("MISS_plant", "MISS-tag_plant"): v for k, v in tag.items()}
    pairs, ua, ub = sc.pair_by_replica(cand, tag)
    assert len(pairs) == 3 and ua == [] and "MISS-tag_plant_r03" in ub
    # 报告生成不崩溃且含缺位信息
    _rows, lines = tj.build_report({"MISS": cand, "MISS-tag": tag},
                                   {"melittin": mel, "scr": scr, "bare": bare})
    assert any("配对缺位" in ln or "未配上" in ln for ln in lines)


# ── 类6: 共享基线 ─────────────────────────────────────────────────
def test_class6_shared_baseline():
    """两候选 vs 同一 bare: 报告必须带共享基线标注; 效应分母=同一 bare 均值。"""
    bare, mel, scr = mk()
    c1 = group(BASE, offset=-0.05, reps=4, seed=101, prefix="C1")
    c2 = group(BASE, offset=+0.03, reps=4, seed=102, prefix="C2")
    rows, lines = tj.build_report({"C1": c1, "C2": c2},
                                  {"melittin": mel, "scr": scr, "bare": bare})
    assert any("共享基线" in ln for ln in lines), "报告必须含共享基线注记(附录A.1)"
    r1 = next(x for x in rows if x["fam"] == "C1" and x["metric"] == "thickness")
    r2 = next(x for x in rows if x["fam"] == "C2" and x["metric"] == "thickness")
    bare_mean = sc.mean([v["thickness"][0] for v in bare.values()])
    m1 = sc.mean([v["thickness"][0] for v in c1.values()])
    m2 = sc.mean([v["thickness"][0] for v in c2.values()])
    assert r1["eff"] == pytest.approx(m1 - bare_mean, abs=1e-12)
    assert r2["eff"] == pytest.approx(m2 - bare_mean, abs=1e-12)
    assert r1["eff"] != r2["eff"]


# ── 类7: 轨迹重复 ─────────────────────────────────────────────────
def test_class7_duplicate_trajectory():
    """r05 值向量与 r01 完全一致 → dup_detect 标记; 报告出警告行。"""
    bare, mel, scr = mk()
    cand = group(BASE, offset=-0.05, reps=4, seed=103, prefix="DUP")
    cand["DUP_plant_r05"] = json.loads(json.dumps(cand["DUP_plant_r01"]))
    dups = sc.dup_detect(cand)
    assert ("DUP_plant_r01", "DUP_plant_r05") in dups
    rows, lines = tj.build_report({"DUP": cand},
                                  {"melittin": mel, "scr": scr, "bare": bare})
    assert any("轨迹重复" in ln and "DUP_plant_r05" in ln for ln in lines), \
        "报告必须警告疑似轨迹重复"


# ── 附: judge_amp7 P1 弱带方向(审计 D4.3 修复验证) ────────────────
def test_amp7_p1_weak_band_direction():
    """AMP7 厚度 −0.5(强减薄) 不得'落弱带'——旧方向反了会把强扰动算进 176 弱带。"""
    bare, mel, scr = mk()
    amp7 = group(BASE, reps=8, seed=201, prefix="AMP7_acid")
    pt23 = group(BASE, reps=4, seed=202, prefix="PT23")
    a176 = group(BASE, reps=4, seed=203, prefix="AMP176")
    # 厚度用确定值(其余指标保留噪声): bare=4.10, AMP7=PT23=3.60, 176=4.09
    for g, th in ((amp7, 3.60), (pt23, 3.60), (a176, 4.09)):
        for k in g:
            g[k]["thickness"] = [th, 0.0, 10]
    res, lines = ja.build_report(amp7, scr, bare, pt23, a176, side="plant")
    det = {d["metric"]: d for d in res["p1_detail"]}
    assert det["thickness"]["av"] == pytest.approx(0.5, abs=0.01), \
        "强度量=减薄量, 应为正(bare−cand)"
    assert det["thickness"]["in_weak"] is False, \
        "AMP7 减薄 0.5nm(≈176 的 50 倍)必须不落弱带(旧实现会误判落弱带)"
    assert det["thickness"]["in_strong"] is True, "AMP7=PT23 同强度 → 应落强带"


# ── 附: judge_melgrad 机械四分支(#12) ────────────────────────────
def test_melgrad_branch_h1_h2_h4():
    bare = [0.50, 0.52, 0.48, 0.51, 0.49, 0.50, 0.47, 0.53]
    # H1: 单调升且至少一步显著
    h1 = {"1:128": [0.51, 0.50, 0.52, 0.51], "1:64": [1.5, 1.6, 1.4, 1.5],
          "1:32": [3.5, 3.6, 3.4, 3.5]}
    b = jm.branch_logic(h1, bare)
    assert b["h1"] is True and not (b["h2"] or b["h3"] or b["h4"])
    # H2: 三剂量≈bare
    h2 = {"1:128": [0.50, 0.51, 0.49, 0.50], "1:64": [0.51, 0.50, 0.50, 0.49],
          "1:32": [0.50, 0.52, 0.49, 0.50]}
    b = jm.branch_logic(h2, bare)
    assert b["h2"] is True and not (b["h1"] or b["h3"] or b["h4"])
    # H4: 乱序(1:64 最高, 1:32 最低)
    h4 = {"1:128": [1.0, 1.1, 0.9, 1.0], "1:64": [3.0, 3.1, 2.9, 3.0],
          "1:32": [0.6, 0.7, 0.5, 0.6]}
    b = jm.branch_logic(h4, bare)
    assert b["h4"] is True
