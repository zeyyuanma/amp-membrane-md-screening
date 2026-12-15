#!/usr/bin/env python3
r"""stats_core.py — 判分器公共统计核心(修复版 v2, 2026-11-26)

修复对照(GPU执行令_复审后修复_20261124.md §2.1, 审计 C 组):
  #1 ddof: 一切 SEM/SD 用 ddof=1(合同§7); 本模块不含任何 ddof=0 调用
  #2 holm(): 标准步降法 + 单调化(审计合成测试 T12: 旧版对 p=[.01,.02,.30,.31]
     返回 [.04,.06,.60,.31] 非法——缺 cumulative max)
  #3 p 值: 置换检验(小样本精确枚举, 大样本 Monte Carlo)取代
     "bootstrap 均值差跨零比例"(后者不是 p 值; n=4 vs n=8 时跨零比例可低至 ~0.001,
     而精确枚举最小 p=1/C(12,4)=0.00202)
  #4 ±tag 配对: 按副本 ID(r\d+)配对, 不按 glob 顺序(审计: 旧法副本号对上 0/4)
  #5 TOST: bootstrap 90% CI 完全落入 ±等效界 → 等效; 界=25%×melittin 效应
     (验收裁定书 §3.4; 从新锚 ANCHOR_MEL_V3 现算, 不硬编码)

纪律:
  - 全部随机过程显式 seed, 判分可复现;
  - 置换检验枚举上限 max_exact, 超限转 MC 并在返回值标注 method;
  - 配对检验 n=4 时精确枚举 2^4=16 符号翻转, 双侧最小 p=2/16=0.125
    (v4 执行令 §2.4: 如出现极小 p 说明帧/肽被当独立重复)。

单位与口径常量见各判分器; 本模块只做统计, 不读文件。
"""
from __future__ import annotations

import itertools
import math
import re
import warnings

import numpy as np

# ── 冻结常量(文书原文引用) ──────────────────────────────────────────
N4_CONFIDENCE_NOTE = ("n=4 副本下 2×SEM_eff ≈ 86–91% 双侧置信(t 分布近似), "
                      "不以 95% 措辞表述该阈值(补充读数合同 §7)")
SHARED_BASELINE_NOTE = "共享基线(相关非独立, 附录 A.1; 协方差未建模, 仅标注)"
DOMAIN_NOTE = ("本读数适用域: 平面对称双层、CG(Martini 3)分辨率、单侧加载、µs 时长; "
               "含 PE 体系仅校准与 cholmix_pe 重校准; 无 GIPC、无细胞壁、无囊泡几何; "
               "甾醇为 ERG(真菌侧)/CHOL(植物近似侧)/SITO(A0 层)。超出此域的结论不做外推。"
               "(补充读数合同 §8)")
EVENT_NOTE = ("水/离子事件=邻近门(|z_rel|<1.5nm)滞回(±0.1nm)换边计数, 单位 ev/ns 与 "
              "ev/ns/nm²(面积归一); 双向穿越总数 ≠ 净泄漏率(冻结核验附录 D)。")
SS_BRACKET_NOTE = "SS 括号未闭合(coil 臂未全量完赛; 补充读数合同 §6)"
MODEL_RESPONSE_NOTE = ("全部读数为模型响应级, 不是植物膜毒性; 外部校准未通过"
                       "(解锁分级提案 v2 首页要求)")

# 实测电荷(tpr 直读, 2026-11-14 GPU 实测 + 11-25 manifest 复核; His 中性口径)
# 修复计划 §2.2: 文书旧口径 +9/+8/+7/+6 作废
MWQ_MEASURED = {
    "AMP176": (4265.06, 8), "AMP176-tag": (5116.97, 7),
    "PT23": (2396.88, 6), "PT23-tag": (3248.80, 5),
    "AMP7_acid": (1932.47, 5),
}

# 方向表: True=该指标值越低=扰动越强(judge_amp7 裁定 0.2 方向感知的推广)
STRONGER_IF_LOWER = {"thickness", "P2_DLPC", "P2_POPE", "P2_POPC", "P2_POPG",
                     "P2_DOPC", "P2_DOPE"}


# ── 基础统计(#1) ───────────────────────────────────────────────────
def sem(x) -> float:
    """样本 SEM, ddof=1(合同 §7)。n<2 返回 nan。"""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return float("nan")
    return float(np.std(a, ddof=1) / math.sqrt(len(a)))


def mean(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else float("nan")


def sem_eff(a, b) -> float:
    """效应 SEM = sqrt(SEM_a² + SEM_b²)(vF1 §3 口径, ddof=1)。"""
    sa, sb = sem(a), sem(b)
    if not (math.isfinite(sa) and math.isfinite(sb)):
        return float("nan")
    return float(math.sqrt(sa * sa + sb * sb))


# ── bootstrap CI ───────────────────────────────────────────────────
def boot_ci_diff(a, b, nboot=10000, seed=20261126, level=95.0):
    """两独立组均值差的 percentile bootstrap CI(重采样单元=副本)。
    只返回 CI; p 值一律走 perm_p_two_sided(#3), 不再从 bootstrap 跨零比例派生。"""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(nboot, len(a)))
    ib = rng.integers(0, len(b), size=(nboot, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(d, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def boot_ci_paired(diffs, nboot=10000, seed=20261126, level=95.0):
    """配对差均值 percentile bootstrap CI(重采样单元=副本对)。"""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(nboot, len(d)))
    bm = d[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


# ── 置换检验(#3) ───────────────────────────────────────────────────
def perm_p_two_sided(a, b, max_exact=60000, n_mc=100000, seed=20261127):
    """两组均值差双侧置换检验。
    C(na+nb, na) ≤ max_exact → 精确枚举(无随机性, 复现=枚举序确定);
    否则 Monte Carlo(n_mc 次, +1 校正)。返回 (p, method, n_perm)。"""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 1 or nb < 1:
        return float("nan"), "n/a", 0
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    n_comb = math.comb(na + nb, na)
    if n_comb <= max_exact:
        cnt = 0
        for idx in itertools.combinations(range(na + nb), na):
            m = np.zeros(na + nb, dtype=bool)
            m[list(idx)] = True
            d = pool[m].mean() - pool[~m].mean()
            if abs(d) >= abs(obs) - 1e-12:
                cnt += 1
        return cnt / n_comb, "exact", n_comb
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_mc):
        pm = rng.permutation(na + nb)
        d = pool[pm[:na]].mean() - pool[pm[na:]].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_mc + 1), "mc", n_mc


def perm_p_paired_two_sided(diffs, max_exact=65536, n_mc=100000, seed=20261128):
    """配对符号翻转置换检验(双侧)。n≤16 → 精确枚举 2^n。
    n=4 时精确最小 p = 2/16 = 0.125(v4 执行令 §2.4 校验点)。"""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 1:
        return float("nan"), "n/a", 0
    obs = abs(d.mean())
    if n <= 16 and 2 ** n <= max_exact:
        cnt = 0
        for bits in range(2 ** n):
            s = d * np.array([1.0 if (bits >> k) & 1 == 0 else -1.0 for k in range(n)])
            if abs(s.mean()) >= obs - 1e-12:
                cnt += 1
        return cnt / 2 ** n, "exact", 2 ** n
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    cnt = int(np.sum(np.abs((d * signs).mean(axis=1)) >= obs - 1e-12))
    return (cnt + 1) / (n_mc + 1), "mc", n_mc


# ── 多重比较(#2) ───────────────────────────────────────────────────
def holm(pvals):
    """标准 Holm 步降法: 升序排列后 adj_(i) = max_{j≤i} (m−j+1)·p_(j), 截断于 1。
    单调化 = cumulative max(审计 T12: 旧实现缺此步, 返回非单调序列)。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    idx = np.argsort(p, kind="stable")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[idx]))
    out = np.empty(m)
    out[idx] = adj_sorted
    return [float(x) for x in out]


def bh(pvals):
    """Benjamini–Hochberg FDR(并列输出用, 审计 c_stats 双口径)。"""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    idx = np.argsort(p, kind="stable")
    q = np.minimum(1.0, p[idx] * m / (np.arange(m) + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[idx] = q
    return [float(x) for x in out]


# ── TOST 等效检验(#5) ──────────────────────────────────────────────
def tost_bootstrap(a, b, bound, nboot=10000, seed=20261126):
    """TOST 的 CI 等价形式: 均值差 90% percentile CI 完全落入 (−bound, +bound)。
    bound = 25%×|melittin 效应|(验收裁定书 §3.4, 从新锚现算)。
    返回 (bool, lo90, hi90)。bound≤0 或非有限 → (False, nan, nan)。"""
    if not (math.isfinite(bound) and bound > 0):
        return False, float("nan"), float("nan")
    lo, hi = boot_ci_diff(a, b, nboot=nboot, seed=seed, level=90.0)
    return bool(lo > -bound and hi < bound), lo, hi


def equivalence_bound(melittin_effect):
    """等效界 = 25%×|melittin 全效应|(冻结规则)。效应=0 → 界=0 → TOST 恒 False。"""
    return 0.25 * abs(float(melittin_effect))


# ── 副本配对(#4) ───────────────────────────────────────────────────
_REPLICA_RE = re.compile(r"r(\d+)")


def replica_id(name: str):
    """从目录/文件名提取副本号('..._r03' → 3)。无匹配 → None。"""
    m = _REPLICA_RE.search(os_path_basename(str(name)))
    return int(m.group(1)) if m else None


def os_path_basename(p):
    import os
    return str(p).rstrip("/").split("/")[-1]


def pair_by_replica(dict_a, dict_b):
    """按副本 ID 配对两个 {name: record} 字典。
    返回 (pairs=[(ida, idb)], unmatched_a=[...], unmatched_b=[...])。
    副本号缺失(None)的条目计入 unmatched, 不参与配对——绝不按插入顺序对位。"""
    ka = {replica_id(k): k for k in dict_a}
    kb = {replica_id(k): k for k in dict_b}
    ids_a = {r for r in ka if r is not None}
    ids_b = {r for r in kb if r is not None}
    common = sorted(ids_a & ids_b)
    unmatched_a = sorted(ka[r] for r in ids_a - ids_b)
    unmatched_b = sorted(kb[r] for r in ids_b - ids_a)
    if None in ka:
        unmatched_a.append(ka[None])
    if None in kb:
        unmatched_b.append(kb[None])
    return ([(ka[r], kb[r]) for r in common], unmatched_a, unmatched_b)


def dup_detect(records):
    """轨迹重复检测: 值向量完全一致的副本对(测试类 7)。
    records: {name: {metric: value}}; 返回 [(name1, name2), ...]。"""
    vecs = {}
    dups = []
    for k, rec in sorted(records.items()):
        key = tuple(sorted((mk, round(float(v[0] if isinstance(v, (list, tuple)) else v), 12))
                           for mk, v in rec.items()
                           if isinstance(v, (int, float, list, tuple)) and mk != "dir"))
        if key in vecs:
            dups.append((vecs[key], k))
        else:
            vecs[key] = k
    return dups


# ── 收敛判据(修复计划 §2.3 新口径) ─────────────────────────────────
def converged_halfwindow(values, times=None):
    """末 1µs 序列分前后两半窗, |z|<3 视为平台。
    values: 窗口内逐帧(或逐块)序列; z = (mean前−mean后)/sqrt(SEM前²+SEM后²), ddof=1。
    序列长度<8 → 返回 None(不足判)。"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 8:
        return None
    h = len(v) // 2
    a, b = v[:h], v[h:]
    sa, sb = sem(a), sem(b)
    if not (math.isfinite(sa) and math.isfinite(sb)):
        return None
    if sa == 0 and sb == 0:
        # 零方差半窗: 均值不同 → 必不收敛(|z|=∞); 均值相同 → 收敛
        return bool(abs(a.mean() - b.mean()) < 1e-12)
    z = (a.mean() - b.mean()) / math.sqrt(sa * sa + sb * sb)
    return bool(abs(z) < 3.0)


# ── 充分性(#6, 冻结核验附录 C) ─────────────────────────────────────
def sufficiency(detected_or_equiv, conv_frac, in_domain=True, min_conv_frac=0.75):
    """充分 = (检出显著 或 TOST等效) + 收敛(≥min_conv_frac 副本收敛) + 模型域内。
    缺任一 = 证据不足。硬编码 True 已删除(审计 C5)。"""
    return bool(detected_or_equiv and conv_frac is not None
                and conv_frac >= min_conv_frac and in_domain)


# ── 方向感知效应(统一符号约定) ─────────────────────────────────────
def signed_effect(cand_vals, bare_vals, metric):
    """效应 = cand − bare(原始符号)。'扰动幅度'口径另行: magnitude()。"""
    return mean(cand_vals) - mean(bare_vals)


def magnitude(effect, metric):
    """扰动幅度: STRONGER_IF_LOWER 指标取 |效应|, 其余也取 |效应|——
    即一律 |effect|; 区别仅在报告的方向列(哪侧更强)。"""
    return abs(float(effect))


def stronger_side(effect, metric, name_a="A", name_b="B"):
    """effect = a − b; 返回更强一侧名称(方向表感知)。"""
    if effect == 0:
        return "不分"
    lower_is_stronger = metric in STRONGER_IF_LOWER
    a_stronger = (effect < 0) if lower_is_stronger else (effect > 0)
    return name_a if a_stronger else name_b


def mval(rec, m):
    """cache 记录取标量: [mean, sem, n] 元组或裸 float。"""
    v = rec.get(m)
    if v is None:
        return float("nan")
    if isinstance(v, (list, tuple)):
        return float(v[0])
    return float(v)


def load_cache_group(cache_dir, pattern, side=None):
    """读一个 cache 目录 → {replica_name: record}。排序读入(确定性), 副本号缺失告警。"""
    import glob as _glob
    import json as _json
    import os as _os
    group = {}
    for f in sorted(_glob.glob(_os.path.join(cache_dir, pattern))):
        try:
            r = _json.load(open(f))
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"cache 读取失败 {f}: {e}")
            continue
        name = _os.path.basename(r.get("dir", f))
        if replica_id(name) is None:
            warnings.warn(f"副本号缺失, 不参与配对: {name}")
        group[name] = r
    return group


def group_series(group, metric):
    """组内某指标的副本均值序列(保持副本号排序, nan 剔除前先保留对齐信息)。"""
    items = sorted(group.items(), key=lambda kv: (replica_id(kv[0]) is None,
                                                  replica_id(kv[0]) or 0, kv[0]))
    return np.array([mval(rec, metric) for _, rec in items], dtype=float)
