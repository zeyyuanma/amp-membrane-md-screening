# 判分器修复包 scorer_fix_v2(2026-11-26)

> 对应: `md_prep/GPU执行令_复审后修复_20261124.md` 第二层 §2.1 十二项 + §2.2/§2.3,
> 以及 v4 执行令 §2.4 增补(七类测试+手算样例)。
> 性质: 规范侧产出。**修复版未经 GPU 端部署+全量重采集前, 不得出具任何判读报告**
> (复审第〇层纪律不变)。
> 测试证据: [TEST_EVIDENCE.md](TEST_EVIDENCE.md) — 修复包 68 项 + local_work 49 项全过。

## 一、12 项修复 ↔ 文件 ↔ 证据对照

| # | 审计条目(C组) | 修复位置 | 回归测试 |
|---|---|---|---|
| 1 | ddof=0(声明 ddof=1) | `stats_core.sem/sem_eff`(全模块唯一 SEM 入口); 各判分器不再调用裸 `np.std` | `test_sem_ddof1_ratio_n4`(手算: n=4 时 SEM 增 15.5%=√(4/3)) |
| 2 | holm() 非法(无单调化) | `stats_core.holm`(cumulative max) | `test_holm_audit_golden`(审计 T12 金标准 [.04,.06,.60,.60])+ 单调性 50 轮 |
| 3 | "Holm-p"=bootstrap 跨零比例 | `stats_core.perm_p_two_sided`(精确枚举≤60000 组合, 否则 MC); p 与 Holm 解耦 | 精确地板 1/495、与独立暴力对拍、配对 n=4 地板 0.125 |
| 4 | ±tag 配对按 glob 序(0/4 对上) | `stats_core.pair_by_replica`(副本号 r\d+ 配对) | 审计实测乱序场景 4/4 对上; 打乱文件序输出逐行一致 |
| 5 | 无 TOST 却写"等效" | `stats_core.tost_bootstrap`(90% CI 落入 ±界); 界=25%×新锚 melittin 效应(现算, 不硬编码) | 手算样例(差 0.001<界 0.01→等效; 0.02→不等效); 旧冻结界失效论证见 §三 |
| 6 | "充分性"硬编码 True | `stats_core.sufficiency`=(检出或TOST) + ≥3/4 收敛 + 域内, 缺项列名 | `test_sufficiency_no_hardcoded_true` |
| 7 | contacts 无 PBC(cKDTree) | `collect_v2.collect_u`: MDAnalysis `distance_array(box=)` 最小镜像 | 合成体系: 直角口径 3/4 → 修复 4/4(跨界 PO4 计入) |
| 8 | contacts_PO4/STER 归一不对称 | 统一为"BB×单头基珠(PO4 或 ROH)对数÷分子数", 写明 | 合成体系: 旧全珠口径 2.0 → 新单珠口径 1.0 |
| 9 | APL 两套分母 | 统一"全部脂质(含甾醇糖脂)/2"(修复计划原文) | 合成体系: 4磷+2甾 → 21.333nm²(旧 PO4 口径 32) |
| 10 | 水事件全轨迹 vs 结构末1µs | `collect_v2`: 结构+门事件一律**各自轨迹末1µs**(相对末端), 窗口记入 cache `_meta` | 合成 2.5ns 轨迹: 全轨迹 2 事件 → 窗口内 1 事件; 短轨迹回退全轨迹 |
| 11 | rank_3norm 只用裸膜 r01 | `rank_3norm_v2.tri_tables`: 逐指标全副本均值 | 审计金标准: plant 厚度偏移 −0.0045/APL +0.0024 复现并修正 |
| 12 | judge_melgrad 无 Holm 判定 | `judge_melgrad_v2.branch_logic`: 逐剂量 vs bare 置换+全表 Holm+机械四分支 | H1/H2/H4 三分支合成数据各自触发 |

## 二、附带闭合(超出 12 项清单, 逐一标注依据)

| 项 | 依据 | 处置 |
|---|---|---|
| MWQ 电荷 +9/+7→+8/+6(实测) | 修复计划 §2.2 | `stats_core.MWQ_MEASURED`(AMP176+8/tag+7/PT23+6/tag+5/AMP7_acid+5, His 中性) |
| 收敛判据重标定 | 修复计划 §2.3(新口径先于判读冻结) | `collect_v2._conv_flag`+`stats_core.converged_halfwindow`(末1µs 半窗 \|z\|<3) |
| judge_amp7 P1 弱带方向反 | 审计 D4.3 | `judge_amp7_v2.to_strength`: 三指标统一"越大越强"尺度后再判带 |
| judge_amp7 P3 参照 25.97 撤回 | 审计 D4.3+B1 输入无效 | P3 只报测量+标注"参照已撤回, 待 MELHI 新阳性对照" |
| anchor_judge 效应 abs() 丢方向 | 审计 D4.6 | 有符号效应并列输出; 冻结幅度规则(≥2×/≤1×SEM_eff)不变 |
| 报告要件缺失(适用域/SS括号/外部校准/n=4置信/事件注记/每叶结合肽) | 审计 S3-18 | 全部进各判分器输出首页/专节 |
| 轨迹重复检测 | v4 §2.4 测试类 7 | `stats_core.dup_detect`, 报告出警告行 |
| P2 双链口径 | 审计 C1(部分通过: 仅 A 链未写明) | `collect_v2`: A+B 链均值(md_metrics 文档口径), 注记 |
| fungal 判分器标题/路径错位 | 审计 D4.2 | v2 判分器 side 参数化, 单文件双膜 |

## 三、关键口径决策(规范侧裁定, 判读前须知的三个"为什么")

1. **等效界不再用旧冻结数值**(0.001825/0.013/0.00925/0.011): 它们来自坏电荷锚
   (真菌 7/8 套 +8e、植物 6/8 套游离酸)且 APL 分母口径已改(#9)——双重失效。
   冻结的是"25%×melittin 全效应"这条**规则**(验收裁定书 §3.4), 数值从新锚
   ANCHOR_MEL_V3(16 套已完赛)用修复版采集器现算。真菌侧按裁定书 §3.5 用同膜锚。
2. **检出门槛=CI 不含 0 且 族内 Holm<0.05**(冻结核验附录 A.4 字面口径),
   全表 Holm 并列输出且不保持者在判定词内标注。金标准对照: 审计 MC 口径全表
   Holm 幸存 22/49; 本修复包精确枚举更严(~18/49)——差异源于审计 p 最小 0.0012
   低于精确地板 1/495, 属审计侧口径, 不影响"多重比较大幅缩水幸存数"的结论。
3. **p 值地板**: n=4 vs 8 精确最小 p=1/495; n=4 配对精确最小 p=2/16=0.125。
   判分中出现更小 p 即实现错误(v4 §2.4 校验点, 已固化为回归测试)。

## 四、文件清单

```
stats_core.py       公共统计(ddof=1/holm/置换/TOST/配对/充分性/方向表/冻结文案)
collect_v2.py       采集器(PBC接触/对称归一/APL全脂/末1µs窗/双链P2/附录F/收敛flag)
t1_judge_v2.py      Tier-1 判分(plant/fungal 参数化; 双层轴全表+±tag+直接差+三归一)
anchor_judge_v2.py  锚判别力(ddof=1+有符号效应+冻结幅度规则+Holm+等效界表)
rank_3norm_v2.py    三归一(bare 全副本均值+实测电荷; 不下"真反例"结论)
judge_melgrad_v2.py melittin 梯度(机械四分支+置换+Holm)
judge_amp7_v2.py    AMP7 判读环(副本ID配对/P1方向修正/P3只报测量)
tests/              68 项: test_stats_core(25)+test_audit_golden(23)+
                    test_collector_v2(11)+test_seven_classes(9)
TEST_EVIDENCE.md    测试证据(含 local_work 49 项回归)
```

## 五、部署(GPU 端执行令要点, 详见独立执行令文档)

1. 本包同步至服务器 `analysis/scorer_fix_v2/`;
2. **全量重采集**: 对全部已完赛体系(锚 v3 16 套、Tier-1 植物/真菌、AMP7×2、
   PT23SCR 8 套、COIL_A、MELHI 完赛套、裸膜×2)运行 `collect_v2 --batch`,
   产出新 cache(旧 cache 保留不动, 目录分离);
3. 重跑五判分器, 报告落 `reports/v2/`;
4. 回传: 判分器 stdout、报告文件、cache 清单+sha256;
5. 规范侧审阅后出具"判读重启"裁定。
