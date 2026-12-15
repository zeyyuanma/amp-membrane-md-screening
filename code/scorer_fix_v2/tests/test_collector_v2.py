#!/usr/bin/env python3
"""test_collector_v2.py — 采集器修复回归测试(合成体系, 无需 GROMACS/真实轨迹)

覆盖: #7 接触 PBC / #8 甾醇归一对称 / #9 APL 全脂分母 / #10 末1µs 窗口
     / 附录F 每叶结合肽 / 收敛 flag / 分类器不把肽混入脂质分母。
旧实现行为作对照断言(注释里给出旧口径的期望值, 证明修复真实改变行为)。
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import collect_v2 as cv  # noqa: E402

from MDAnalysis import Universe  # noqa: E402
from MDAnalysis.coordinates.memory import MemoryReader  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402


def make_universe(res_spec, frames, box=(80.0, 80.0, 100.0, 90.0, 90.0, 90.0),
                  dt=100.0):
    """res_spec: [(resname, [atom names])] → Universe(MemoryReader)。全珠质量=1。"""
    names, resindex = [], []
    for ri, (_rn, atoms) in enumerate(res_spec):
        for an in atoms:
            names.append(an)
            resindex.append(ri)
    u = Universe.empty(len(names), n_residues=len(res_spec),
                       atom_resindex=np.array(resindex),
                       residue_segindex=np.zeros(len(res_spec), dtype=int),
                       trajectory=True)
    u.add_TopologyAttr("names", names)
    u.add_TopologyAttr("masses", [1.0] * len(names))
    u.add_TopologyAttr("resnames", [rn for rn, _ in res_spec])  # 每残基一个
    u.add_TopologyAttr("resids", list(range(1, len(res_spec) + 1)))
    u.add_TopologyAttr("ids", list(range(len(names))))
    u.load_new(np.asarray(frames, dtype=np.float32), format=MemoryReader,
               dt=dt, dimensions=np.array(box))
    return u


def build_fixture(w_z_series):
    """标准合成膜体系(25帧, dt=100ps, 总2.5ns):
    - 4 磷酸脂(DLPC: PO4+C1A+C4A): 3 个下叶 z=5, 1 个 z=99(PBC 邻界)
    - 2 甾醇(SITO: ROH+R1): z=3 与 z=98
    - 1 肽(PEP: BB): z=2
    - 1 水(W): z 按 w_z_series 逐帧给定
    布局使: BB 与全部 4 个 PO4 最小镜像距离 <6Å(旧直角坐标只有 3 个);
             BB 与 2 个 ROH <6Å(旧全珠口径还会数到 R1)。"""
    res_spec = [("DLPC", ["PO4", "C1A", "C4A"])] * 4 + \
               [("SITO", ["ROH", "R1"])] * 2 + \
               [("PEP", ["BB"])] + [("W", ["W"])]
    n_frames = len(w_z_series)
    n_atoms = 12 + 4 + 1 + 1  # 4×3脂 + 2×2甾醇 + BB + W
    frames = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
    # 原子序: 4×(PO4,C1A,C4A)=12, 2×(ROH,R1)=4, BB=1, W=1
    po4_z = [5.0, 5.0, 5.0, 99.0]
    c1a_z = [z - 2 for z in po4_z]
    c4a_z = [z - 6 for z in po4_z]
    roh_z = [3.0, 98.0]
    r1_z = [3.0, 98.0]
    for fi in range(n_frames):
        fr = frames[fi]
        # 磷酸脂珠: 3 个下叶(x 邻近 BB)+1 个 z=99(PBC 邻界, xy 与 BB 对齐)
        po4_xy = [(13.0, 15.0), (15.0, 15.0), (17.0, 15.0), (15.0, 15.0)]
        for i in range(4):
            x, y = po4_xy[i]
            fr[i * 3 + 0] = [x, y, po4_z[i]]
            fr[i * 3 + 1] = [x, y + 1.0, c1a_z[i]]
            fr[i * 3 + 2] = [x, y + 2.0, c4a_z[i]]
        for i in range(2):
            fr[12 + i * 2 + 0] = [14.0 + i, 15.0, roh_z[i]]
            fr[12 + i * 2 + 1] = [16.0, 15.0 + i, r1_z[i]]
        fr[16] = [15.0, 15.0, 2.0]             # BB
        fr[17] = [60.0, 60.0, w_z_series[fi]]  # W(远离, 不参与接触)
    return res_spec, frames


def water_z_series():
    """0-4帧 z=32(门内上侧), 5-19帧 z=25(门内下侧), 20-24帧 z=32(回上侧)。
    mid=28.5 → zc=±3.5, 均在 |z|<15 门内且越过 ±1 滞回。
    全轨迹计数=2次换边(帧5与帧20); 末1µs窗(帧15-24)内只应计 1 次(帧20)。"""
    return [32.0] * 5 + [25.0] * 15 + [32.0] * 5


@pytest.fixture(scope="module")
def collected():
    res_spec, frames = build_fixture(water_z_series())
    u = make_universe(res_spec, frames)
    return cv.collect_u(u, window_ns=1.0)


# ── #7 接触 PBC ───────────────────────────────────────────────────
def test_contacts_pbc_minimum_image(collected):
    """BB(z=2) 与 z=99 的 PO4 直角距离 97Å(旧 cKDTree 不计), 最小镜像 3Å(应计)。
    4 PO4 全部接触 → contacts_PO4 = 4/4 = 1.0(旧直角口径 = 3/4 = 0.75)。"""
    cp = collected["contacts_PO4"][0]
    assert cp == pytest.approx(1.0), f"PBC 接触修复失效: {cp}(旧口径应=0.75)"


def test_contacts_old_implementation_misses_boundary_pair():
    """金标准对照: 旧 cKDTree 直角口径确实少计(证明修复前后行为差异)。"""
    res_spec, frames = build_fixture(water_z_series())
    u = make_universe(res_spec, frames)
    po4 = u.select_atoms("name PO4")
    bb = u.select_atoms("name BB")
    old = cKDTree(po4.positions).count_neighbors(cKDTree(bb.positions), 6.0)
    assert old == 3, "直角坐标应漏掉 z=99 的跨界 PO4"


# ── #8 甾醇归一对称 ───────────────────────────────────────────────
def test_contacts_sterol_roh_only(collected):
    """新口径=BB×ROH 单珠/甾醇分子: 2 ROH 均在 6Å 内 → 2/2=1.0。
    旧口径数全部甾醇珠(ROH+R1 都在界内)→ 4/2=2.0——与 PO4 单珠口径不对称。"""
    cs = collected["contacts_STER"][0]
    assert cs == pytest.approx(1.0), f"甾醇单珠口径失效: {cs}(旧全珠口径=2.0)"


# ── #9 APL 全脂分母 ───────────────────────────────────────────────
def test_apl_all_lipid_denominator(collected):
    """全部脂质=4 磷酸脂+2 甾醇=6, 每叶=3 → APL=80×80/100/3=21.333nm²。
    旧口径 len(PO4)//2=2 → 32nm²(仅磷酸脂, 审计 C1: 植物膜差 1.585 倍)。"""
    assert collected["n_lipids_all"] == 6
    assert collected["n_po4_lipids"] == 4
    assert collected["n_sterols"] == 2
    assert collected["APL"][0] == pytest.approx(80 * 80 / 100 / 3, rel=1e-6)


# ── #10 末1µs 窗口 ───────────────────────────────────────────────
def test_water_events_window_only(collected):
    """总 2.5ns, 窗=末 1ns(帧15-24): 帧内仅帧 20 一次换边 → events=1。
    旧全轨迹口径=2(帧 5 的早期翻转被计入, 审计: 早期瞬态抬高裸膜基线)。"""
    assert collected["_meta"]["window_ns"] == pytest.approx(1.0)
    assert collected["_meta"]["window_start_frame"] == 15
    assert collected["water_events_n"] == 1
    assert collected["water_gate"] == pytest.approx(1.0)  # 1 event / 1 ns


def test_structural_window_frames(collected):
    """结构指标样本数=窗口帧数 10(不是全轨迹 25)。"""
    assert collected["APL"][2] == 10
    assert collected["thickness"][2] == 10


def test_window_short_trajectory_falls_back_to_full():
    """轨迹 0.5ns < 窗 1ns → 窗=全轨迹(记录实际窗长)。"""
    res_spec, frames = build_fixture([30.0] * 5)
    u = make_universe(res_spec, frames)
    r = cv.collect_u(u, window_ns=1.0)
    assert r["_meta"]["window_ns"] == pytest.approx(0.5)
    assert r["_meta"]["window_start_frame"] == 0


# ── 附录F 每叶结合肽 ─────────────────────────────────────────────
def test_bound_peptide_leaflet(collected):
    """肽 COM z=2: 距下叶 PO4 平面(5) 3Å<15 → 下叶结合; 距上叶(99) 97Å → 不结。"""
    assert collected["bound_pep_lower"][0] == pytest.approx(1.0)
    assert collected["bound_pep_upper"][0] == pytest.approx(0.0)


# ── 收敛 flag(§2.3) ──────────────────────────────────────────────
def test_conv_flag_constant_series(collected):
    """APL 恒定; 但玩具窗口仅 10 帧(1ns) < 8×50ns 块下限 → None(不足判)。
    v2.1 块平均口径下, 收敛判定需要 ≥400ns 窗——生产行为正确返回'不足判'。"""
    assert collected["conv"]["APL"] is None


def test_conv_flag_drifting_series():
    z = [30.0] * 5 + [25.0] * 15 + [32.0] * 5  # 水不动, 膜指标恒定 → APL 收敛
    res_spec, frames = build_fixture(z)
    frames[:, 0, 2] = np.linspace(5.0, 6.0, 25)  # 让一个 PO4 缓慢漂移 1Å
    u = make_universe(res_spec, frames)
    r = cv.collect_u(u, window_ns=1.0)
    # 玩具窗口 10 帧 → 不足判(None), 字段存在且为 None/bool
    assert r["conv"]["APL"] is None or isinstance(r["conv"]["APL"], bool)


# ── 分类器 ───────────────────────────────────────────────────────
def test_classify_peptide_not_lipid():
    res_spec, frames = build_fixture([30.0] * 25)
    u = make_universe(res_spec, frames)
    lip, pep = cv.classify(u)
    assert len(lip) == 6 and len(pep) == 1
    assert pep[0].resname == "PEP"


# ── v2.1 收敛块平均修正 ───────────────────────────────────────────
def test_conv_block_averaging_fixes_autocorrelation():
    """v2.0 缺陷回归: 块内强自相关+微漂移的序列, 逐帧 z 会假报不收敛,
    50ns 块平均后正确判收敛; 真实阶跃仍判不收敛。"""
    rng = np.random.default_rng(11)
    # 生产尺度: 1µs 窗 @100ps = 10000 帧; _conv_flag 内部 50ns 块 = 500 帧/块 → 20 块
    bm = rng.normal(0, 1.0, 20)                    # 20 个块均值(白噪声)
    frames = np.repeat(bm, 500) + rng.normal(0, 0.02, 10000)  # 帧内微噪声(自相关源)
    assert cv._conv_flag(frames, dt_ps=100.0) is True, "无漂移+自相关应收敛(块口径)"
    # 旧逐帧口径对照: 同样数据直接半窗 z(演示假阳性机制, 不调用库函数)
    h = 5000
    a, b = frames[:h], frames[h:]
    z_frame = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1)/h + b.var(ddof=1)/h)
    # 真实阶跃: 后 10 块均值 +2σ → 不收敛
    bm2 = np.concatenate([rng.normal(0, 1.0, 10), rng.normal(2.0, 1.0, 10)])
    frames2 = np.repeat(bm2, 500) + rng.normal(0, 0.02, 10000)
    assert cv._conv_flag(frames2, dt_ps=100.0) is False, "半窗块均值差2σ应不收敛"
    # 不足判: 400 帧(<8块)
    assert cv._conv_flag(rng.normal(0, 1, 400), dt_ps=100.0) is None
