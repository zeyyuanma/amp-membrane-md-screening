#!/usr/bin/env python3
"""collect_v2.py — 指标采集器修复版(2026-11-26, 修复计划 §2.1 #7/#8/#9/#10)

对照旧 anchor_judge_vF1.collect / t1_collect.py 的修复:
  #7 接触 PBC: cKDTree 直角坐标 → MDAnalysis distance_array(box=)(最小镜像);
     审计 C3: 无 PBC 系统性少计 1.7–6.3%, 跨界帧占 1–93%
  #8 归一对称: contacts_PO4 = BB×PO4 对数/磷酸脂分子数;
     contacts_STER = BB×ROH 对数/甾醇分子数(旧版数甾醇全部珠——与 PO4 单珠口径不对称)
  #9 APL 分母: len(PO4)/2(仅磷酸脂) → 全部脂质(磷酸脂+甾醇+糖脂)/2
     (修复计划原文"统一为全部脂质(含甾醇糖脂)"; 与 md_metrics/l0 口径合一)
  #10 窗口统一: 结构指标与水/离子门事件一律取**各自轨迹的末 1µs**(相对末端);
     旧版结构窗=固定帧15000(3.5µs轨迹上成2µs窗)、门事件=全轨迹(含早期瞬态);
     cache 记录实际窗口 ns, 判读端可查窗口异质性(含 fungal_base_r01 窗口混装修复)
附带闭合(审计 C1/附录F/§2.3):
  - P2 双链口径(A+B 链均值, md_metrics 文档口径; 旧 anchor 版仅 A 链未写明)
  - 每叶结合肽数(附录 F: 上叶/下叶结合肽数并列输出)
  - 逐指标收敛 flag(修复计划 §2.3 新口径: 末1µs前后半窗 |z|<3; 先于判读冻结)
  - 事件定义注记(附录 D: 换边计数≠净穿越, 单位 ev/ns 与 ev/ns/nm²)
用法:
  python3 collect_v2.py <run_dir> --out <cache.json> [--window-ns 1000]
  python3 collect_v2.py --batch <glob> --out-dir <cache_dir>
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import math
import os
import sys

import numpy as np

try:
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array
except ImportError:  # pragma: no cover
    sys.exit("collect_v2 需要 MDAnalysis(pip install mdanalysis)")

HYST = 1.0     # Å, 滞回 ±0.1nm(vF1 §4 冻结)
GATE = 15.0    # Å, 邻近门 |z_rel|<1.5nm(vF1 §4 冻结)
CONTACT = 6.0  # Å, 接触截断 0.6nm(vF1 冻结)
BOUND_Z = 15.0  # Å, 肽"结合本叶"判据: 质心距本叶 PO4 平面 <1.5nm(附录F 并列输出用)

LIPID_BEAD_NAMES = {"PO4", "GL1", "GL2", "NC3", "NH3", "GL0",
                    "C1A", "C4A", "C1B", "C4B", "ROH", "R1", "COH", "GLC",
                    "C2A", "C3A", "C2B", "C3B", "D2A", "D2B", "R2", "R3",
                    "R4", "R5", "R6", "C1", "C2"}
WATER_NAMES = {"W", "PW"}
ION_NAMES = {"NA", "CL", "SOD", "CLA", "ION"}


def load_universe(run_dir, tpr="md.tpr", xtc="md.xtc"):
    """沿用 md_metrics.load_universe 的 tpr 降级防护(gro 优先, 数字名守卫)。"""
    base = os.path.basename(run_dir.rstrip("/"))
    for top in (f"{run_dir}/frame0.gro", f"{run_dir}/{base}.gro",
                f"{run_dir}/em.gro", f"{run_dir}/{tpr}"):
        if not os.path.exists(top):
            continue
        try:
            u = mda.Universe(top, f"{run_dir}/{xtc}")
        except Exception:  # noqa: BLE001
            continue
        names = [n for n in u.atoms.names[:20] if n]
        if names and all(n[0].isdigit() for n in names):
            continue
        return u
    raise RuntimeError(f"no usable topology in {run_dir}")


def classify(u):
    """按珠名白名单分类: 脂质(含甾醇糖脂)/水/离子; 其余=肽。
    (旧版 'not resname W PW NA CL ION' 会把肽混进脂质选区——len(lip) 分母被污染)"""
    lip_res, pep_res = [], []
    for r in u.residues:
        names = set(r.atoms.names)
        rn = r.resname.upper()
        if rn in WATER_NAMES or rn in ION_NAMES:
            continue
        if names & LIPID_BEAD_NAMES:
            lip_res.append(r)
        else:
            pep_res.append(r)
    return lip_res, pep_res


def last_window_frames(u, window_ns):
    """末 window_ns 的帧序号集合(相对各自轨迹末端——#10 核心)。
    返回 (start_frame, n_window_frames, window_actual_ns)。"""
    dt = u.trajectory.dt if u.trajectory.dt else 100.0
    total_ns = len(u.trajectory) * dt / 1000.0
    w = min(window_ns, total_ns)
    sf = int((total_ns - w) * 1000.0 / dt)
    return sf, len(u.trajectory) - sf, w


def gate_events_window(u, grp, po4, start_frame):
    """邻近门滞回换边计数, 仅在 [start_frame, 末帧] 窗口内(#10)。
    口径=vF1 §4 冻结(滞回±0.1nm, 出门重置); 注记: 换边计数≠完整穿越(附录D)。"""
    dt = u.trajectory.dt if u.trajectory.dt else 100.0
    st = None
    ev = 0
    area = 0.0
    nf = 0
    for ts in u.trajectory[start_frame:]:
        z = grp.positions[:, 2]
        mid = po4.positions[:, 2].mean()
        Lz = ts.dimensions[2]
        zc = (z - mid + Lz / 2) % Lz - Lz / 2
        ing = np.abs(zc) < GATE
        if st is None:
            st = np.where(ing & (zc > HYST), 1, np.where(ing & (zc < -HYST), -1, 0))
        else:
            new = np.where(ing & (zc > HYST), 1,
                           np.where(ing & (zc < -HYST), -1,
                                    np.where(ing, st, 0)))
            ev += int(np.sum((st > 0) & (new == -1))) + int(np.sum((st < 0) & (new == 1)))
            st = new
        area += ts.dimensions[0] * ts.dimensions[1] / 100.0
        nf += 1
    tns = nf * dt / 1000.0
    if tns <= 0:
        return 0.0, 0.0, 0, 0.0
    return ev / tns, ev / tns / (area / nf), ev, tns


def _sem_ddof1(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(np.std(v, ddof=1) / math.sqrt(len(v)))


def _conv_flag(series, dt_ps=100.0):
    """末1µs前后半窗 |z|<3(§2.3 新口径)——**在 50ns 块平均序列上检验**。
    v2.1 修正: v2.0 直接用逐帧序列, 帧间强自相关使 SEM 被低估、|z| 轻松破 3,
    导致收敛占比大面积假阴性(首跑实测 PT23 厚度 25%, 审计验证口径应为 3/4)。
    块长 50ns 与复审验证 §2.3 时所用块平均尺度对齐。块数<8 → None(不足判)。"""
    v = np.asarray(series, dtype=float)
    v = v[np.isfinite(v)]
    nblk = max(1, int(round(50.0 / (dt_ps / 1000.0)))) if dt_ps > 0 else 1
    if len(v) < nblk * 8:
        return None
    nb = len(v) // nblk
    blocks = v[:nb * nblk].reshape(nb, nblk).mean(axis=1)
    h = len(blocks) // 2
    a, b = blocks[:h], blocks[h:]
    sa, sb = _sem_ddof1(a), _sem_ddof1(b)
    if not (math.isfinite(sa) and math.isfinite(sb)):
        return None
    if sa == 0 and sb == 0:
        return bool(abs(a.mean() - b.mean()) < 1e-12)
    z = (a.mean() - b.mean()) / math.sqrt(sa * sa + sb * sb)
    return bool(abs(z) < 3.0)


def collect(run_dir, window_ns=1000.0, tpr="md.tpr", xtc="md.xtc"):
    """单体系采集(文件入口)→ dict(cache schema)。"""
    return collect_u(load_universe(run_dir, tpr, xtc), window_ns=window_ns,
                     run_dir=run_dir)


def collect_u(u, window_ns=1000.0, run_dir=".", conv_only=False):
    """单体系采集(Universe 入口, 供测试注入合成体系)→ dict(cache schema)。
    结构指标逐帧(末1µs); 接触 1ns 采样(v2.1 惯例); 门事件=同窗口全帧。"""
    dt = u.trajectory.dt if u.trajectory.dt else 100.0
    lip_res, pep_res = classify(u)
    po4 = u.select_atoms("name PO4")
    roh = u.select_atoms("resname SITO ERG CHOL STIG and name ROH")
    water = u.select_atoms("resname W PW")
    ions = u.select_atoms("resname NA CL SOD CLA ION")

    n_lip = len(lip_res)                 # #9: 全部脂质(磷酸脂+甾醇+糖脂)
    n_po4_res = len({r.resid for r in lip_res if "PO4" in r.atoms.names})
    n_ster = len({r.resid for r in lip_res if r.resname.upper() in
                  {"SITO", "ERG", "CHOL", "STIG"}})

    # 肽珠(排除水/离子/脂质残基的 BB)
    pep_bb_ix = sorted(a.ix for r in pep_res for a in r.atoms if a.name == "BB")
    tail_pairs = []  # (resname, beadA, beadB) 双链
    for rn in sorted({r.resname for r in lip_res}):
        for a, b in (("C1A", "C4A"), ("C1B", "C4B")):
            s1 = u.select_atoms(f"resname {rn} and name {a}")
            s2 = u.select_atoms(f"resname {rn} and name {b}")
            if len(s1) and len(s1) == len(s2):
                tail_pairs.append((rn, a, b))

    sf, nwf, w_actual = last_window_frames(u, window_ns)
    contact_stride = max(1, int(round(1000.0 / dt)))  # 1ns 采样

    apl, thick = [], []
    cp, cs = [], []
    bound_up, bound_lo = [], []
    p2_series = {}

    for fi, ts in enumerate(u.trajectory[sf:]):
        box = ts.dimensions
        z = po4.positions[:, 2]
        mid = z.mean()
        upper, lower = z[z > mid], z[z <= mid]
        apl.append(box[0] * box[1] / 100.0 / max(n_lip / 2.0, 1))   # #9
        if len(upper) and len(lower):
            thick.append((upper.mean() - lower.mean()) / 10.0)
        for rn, a, b in tail_pairs:
            s1 = u.select_atoms(f"resname {rn} and name {a}").positions
            s2 = u.select_atoms(f"resname {rn} and name {b}").positions
            v = s2 - s1
            cos2 = (v[:, 2] / np.linalg.norm(v, axis=1)) ** 2
            p2_series.setdefault(rn, []).append(float(((3 * cos2 - 1) / 2).mean()))
        # 每叶结合肽(#附录F): 质心距本叶 PO4 平面 <1.5nm 计该叶; 否则体相
        if conv_only:
            continue
        nu = nl = 0
        if pep_res:
            zu = upper.mean() if len(upper) else np.nan
            zl = lower.mean() if len(lower) else np.nan
            for r in pep_res:
                pz = r.atoms.center_of_mass()[2]
                if math.isfinite(zu) and abs(pz - zu) < BOUND_Z:
                    nu += 1
                elif math.isfinite(zl) and abs(pz - zl) < BOUND_Z:
                    nl += 1
        bound_up.append(nu)
        bound_lo.append(nl)
        if (not conv_only) and fi % contact_stride == 0:
            if len(pep_bb_ix):
                bb_pos = u.atoms[pep_bb_ix].positions
                d_p = distance_array(bb_pos, po4.positions, box=box)    # #7 PBC
                cp.append(float((d_p < CONTACT).sum()) / max(n_po4_res, 1))
                if len(roh):
                    d_s = distance_array(bb_pos, roh.positions, box=box)  # #7 + #8
                    cs.append(float((d_s < CONTACT).sum()) / max(n_ster, 1))
                else:
                    cs.append(0.0)
            else:
                cp.append(0.0)
                cs.append(0.0)

    if not conv_only:
        gw_a, gwa, gw_n, gw_tns = gate_events_window(u, water, po4, sf)   # #10
        gi_a, gia, gi_n, gi_tns = gate_events_window(u, ions, po4, sf)
    else:
        gw_a = gwa = gi_a = gia = 0.0; gw_n = gi_n = 0; gw_tns = gi_tns = 0.0

    def pack(k):
        v = np.asarray(k, dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):
            return None
        return [float(v.mean()), _sem_ddof1(v), int(len(v))]

    r = {"dir": os.path.abspath(run_dir)}
    if conv_only:
        # v2.1 收敛补丁模式: 只重算 conv 字典(50ns 块平均口径), 其余字段由调用方合并
        conv = {}
        p = pack(apl)
        if p:
            conv["APL"] = _conv_flag(apl, dt)
        p = pack(thick)
        if p:
            conv["thickness"] = _conv_flag(thick, dt)
        for rn in sorted(p2_series):
            conv[f"P2_{rn}"] = _conv_flag(p2_series[rn], dt)
        r["conv"] = conv
        r["_meta"] = {"collector": "collect_v2.1 conv-only(50ns块平均)",
                      "window_ns": w_actual}
        return r
    for key, series in (("APL", apl), ("thickness", thick)):
        p = pack(series)
        if p:
            r[key] = p
            r.setdefault("conv", {})[key] = _conv_flag(series, dt)
    for rn in sorted(p2_series):
        p = pack(p2_series[rn])
        if p:
            r[f"P2_{rn}"] = p
            r.setdefault("conv", {})[f"P2_{rn}"] = _conv_flag(p2_series[rn], dt)
    r["contacts_PO4"] = pack(cp) or [0.0, 0.0, 0]
    r["contacts_STER"] = pack(cs) or [0.0, 0.0, 0]
    r["bound_pep_upper"] = pack(bound_up) or [0.0, 0.0, 0]
    r["bound_pep_lower"] = pack(bound_lo) or [0.0, 0.0, 0]
    r["water_gate"] = gw_a
    r["water_gate_area"] = gwa
    r["water_events_n"] = gw_n
    r["ion_gate"] = gi_a
    r["ion_gate_area"] = gia
    r["n_lipids_all"] = n_lip
    r["n_po4_lipids"] = n_po4_res
    r["n_sterols"] = n_ster
    r["n_pep_res"] = len(pep_res)
    r["_meta"] = {
        "window_ns": w_actual, "window_start_frame": sf, "n_window_frames": nwf,
        "total_ns": len(u.trajectory) * dt / 1000.0, "dt_ps": dt,
        "collector": "collect_v2 (PBC接触/对称归一/APL全脂分母/末1µs窗/双链P2/附录F/收敛flag)",
        "event_note": "换边计数≠完整穿越; 单位 ev/ns 与 ev/ns/nm²",
        "p2_note": "P2=A+B双链 C1→C4 端到端口径(md_metrics 文档口径)",
    }
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="单体系目录 或 --batch glob")
    ap.add_argument("--out", help="单体系输出 json")
    ap.add_argument("--batch", action="store_true", help="target 按 glob 批量")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--window-ns", type=float, default=1000.0)
    ap.add_argument("--conv-patch", action="store_true",
                    help="conv-only 重算并把 conv 字典合并进已有 cache json(v2.1)")
    args = ap.parse_args()
    if args.conv_patch:
        d = args.target.rstrip("/")
        import json as _j
        outj = os.path.join(args.out_dir or os.path.dirname(d) or ".",
                            os.path.basename(d) + ".json")
        old = _j.load(open(outj)) if os.path.exists(outj) else {}
        rr = collect_u(load_universe(d), window_ns=args.window_ns, run_dir=d,
                       conv_only=True)
        old.pop("conv", None)
        old.update(rr)
        tmp = outj + ".tmp"
        _j.dump(old, open(tmp, "w"), indent=1)
        os.replace(tmp, outj)
        print(f"CONV_PATCHED {outj} {len(old.get('conv', {}))}metrics")
        return
    if args.batch:
        outdir = args.out_dir or "."
        os.makedirs(outdir, exist_ok=True)
        done = skip = 0
        for d in sorted(_glob.glob(args.target)):
            if not os.path.exists(os.path.join(d, "md.xtc")):
                print(f"INCOMPLETE {os.path.basename(d)}", flush=True)
                continue
            name = os.path.basename(d.rstrip("/"))
            outj = os.path.join(outdir, f"{name}.json")
            if os.path.exists(outj):
                skip += 1
                continue
            try:
                r = collect(d, window_ns=args.window_ns)
                json.dump(r, open(outj, "w"), indent=1)
                done += 1
                print(f"OK {name}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {name}: {e}", flush=True)
        print(f"COLLECT_V2_DONE new={done} skip={skip}")
    else:
        r = collect(args.target, window_ns=args.window_ns)
        json.dump(r, open(args.out, "w"), indent=1)
        print(f"COLLECT_V2_OK {args.target} -> {args.out}")


if __name__ == "__main__":
    main()
