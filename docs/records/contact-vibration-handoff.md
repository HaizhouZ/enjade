# 接触离散振动：新 agent 交接

## 2026-11-05 production checkpoint
Native AL force recovery is fixed by user instruction; it is not an experimental
selector. History consumes the projected frozen linear result. The discarded
endpoint tangent-force calculation has been removed; penalty growth remains a
scalar normal activation check. This is code cleanup, not a vibration remedy.
All accumulated refactoring is committed at the user's explicit request.
Generated AOT/results remain outside Git. Focused validation is recorded in
`vertex-coupled-contact-reference.md`, section “native AL cleanup and commit”.


更新：2026-11-03。此文件是任务导航，不是算法正确性证明。必须以当前源码和原始数据核实结论；不要继承此前聊天中的成功声明。

## Current reproduction status — 2026-11-04

This section supersedes old success claims below; historical records remain evidence.
- Required position initial: **cloth trial = inertial target**, verified every frame.
  Baseline 6D body initialization is unchanged; do not claim it equals body target.
  Current-position cloth initial is rejected and must not be rerun as a solution.
- Fixed reproduction case: flat sandwich,200frames,dt=.01,5outer,PCG10+RF,LSoff,
  FP32, complete Vertex contact/DAT, installed original BSR/PCG, no bulk solve.
- Reproduced in native Vertex lifecycle: full FB/radial law, within-frame internal
  multiplier carry, zero CONTACT MULTIPLIER seeds on new keys/frame starts.
  Fresh late relative-height ranges .00008723/.00016900/.00010524mm. These ranges
  include drift; they are not pure oscillation amplitudes. Native/shadow, target,
  source/AOT hashes and saved-frame geometry audits pass. No production adoption.
- Normal-map-only change to min-map with that same state policy gives
  .141038/.151547mm. Formula matters; do not claim FB/min-map finite-budget
  equivalence. New-contact coefficient ratio26.25 is verified, but stiffness
  alone has not been isolated from the rest of the normal-map intervention.
- Original AL/linear/diagonal has NOT reproduced historical quietness under
  target. Zero-contact-seed AL also fails (.499/4.118mm). Do not equate the FB
  reproduction with reproduction of old AL claims or mark the combined goal done.
- Completed native-normal-zero-target-20261104-001: original AL tangent with
  FB normal carry and zero prior-force births gives .011167/.011248mm late
  relative-height range, vs matched AL-zero control 4.229716mm. Target verified
  every frame. This does not reproduce the original AL formula or identify a
  unique cause; full FB/radial remains markedly quieter.
- Additional matched normal-law check: native-fb-stiffness-target-20261104-002.
  Retaining FB candidate stiffness but using AL normal force/activation gives
  .030498/.072358mm vs FB-normal control .010110mm, all target positions.
  Same stiffness recipe alone does not recover the same normal response; active
  branches also change. Original fixed100/s AL remains unreplicated.
- New archive-prefix evidence: both old AL quiet runs match BOTH saved current-
  position negative controls bitwise through the first two outers (trial/anchor).
  Target differs; first outer has zero contact rows. Strong initialization/
  workflow-confound evidence, not a direct historical frame-entry witness.
  Read historical-initial-prefix-20261104-001/audit.json. Do not rerun current
  initial or keep treating historical AL quietness as a verified target result.
- Actual upstream FBA now freshly reproduced EXACTLY: upstream-fba-target-20261104-001.
  Two200frame runs match archived fba-curl-pd-stages q/pose/before/free bitwise.
  Every frame first local input equals inertial target bitwise. Late range
  .07612312mm. This is actual bulk/dual FBA, separate from inverse-free VertexFB.
  Comparison video includes native VertexFB and AL, with formulation differences
  explicit. FBA has saved-frame penetration incidences; do not claim identical
  physical constraints or attribute stability uniquely from this comparison.
- Standalone VertexFB confirmed: two fresh processes, one Simulation each, no
  preceding ablation/warmup. Ranges .00005765/.00022646mm, same source/AOT/model/
  physical initial as prior positive; target verified200frames. Low-motion
  reproduction, NOT bitwise trajectories (maxframe q difference5.50um).
  Run `run_al_initial_reproduction.py --fb-reproduce --output <fresh-directory>`
  using .venv/bin/python from repo root. Full evidence and command at
  vertex-fb-standalone-20261104-review/index.html. Original AL remains unproved.
- Completion/precision audit: reproduction-status-20261104/index.html.
  Upstream FBA has FP64 internal linear/contact solve and FP32 position output;
  VertexFB experiment is FP32. Do not describe this as a matched-precision test.
  User scope question pending: must originalAL also be repaired under target,
  or does verified VertexFB meet the requested Vertex reproduction? Do not infer
  acceptance, close originalAL ticket or complete goal without scope resolution.
- Reproduction no longer needs the3.4GB historical archive: only10,931-byte
  versioned source fixture al-fb-reference.zip. Packaged fresh-process200frame
  verification succeeded (.00003592mm late range); identical numerical core,
  actual conditions, production source and AOT. See vertex-fb-packaged-20261104-001.
- Authoritative recent pages:
  results/contact-checks/al-fb-full-state-target-20261104-001/index.html
  results/contact-checks/native-minmap-target-20261104-001/index.html
  results/contact-checks/al-zero-births-target-20261104-001/index.html

## 2026-11-03 接手任务（保持开放）

- [x] 阅读交接并核对当前源码、原始逐轮快照及原生完整轨迹。
- [ ] 查明并修复 VT/EE 数量、插值和分布导致的累计刚度及 overshoot。
- [ ] 查明并修复接触行变化与历史力、罚刚度继承的空间错配。
- [ ] 平面、斜面、曲面、边缘及相应剖分全部达到点参考视觉稳定性。
- [ ] 夹层通过后通过完整 Franka 双折叠。

用户要求顺序：原生基线；每次唯一干预；核对模型、初态、材料、控制、
dt、迭代、RF、线搜索、DAT、历史、实际 AOT；替换关闭先中性对照；
FP32 运行时，FP64 仅离线；完整 VT/EE；不提高预算、不换预条件器；
新目录保存轨迹且视频只能来自该轨迹；保留全部既有未提交改动。
检查合同：contact-storage、contact-unified-chain-design、dual-state-local-pcg、
contact-area、vocabulary；数学参考：runtime、per-color、contact-area。

本次原生 `results/contact-checks/native-20261103-takeover-001` 两次200帧
逐位一致，并与 code-audit-native-final/native-1 及
native-curved-split-v4/trajectory 逐位一致。后者记录的现存 src 文件哈希
与当前一致。采样首轮 k 均1600；因此不能将本配置解释为跨帧罚刚度暴涨。
已定位一个需实验的力律不连续；设计独立保存在
`docs/contracts/contact-offset-continuity-experiment.md`，不改写生产数学定义。

### 本次独立复核与失败实验

新入口 `tests/contact/run_offset_continuity.py` 仅改 mesh 负深度分支的历史
深度偏置；无面积、点、FBA、删行、额外装配/求解或预算/预条件器改变。
`offset-continuity-20261103-001` 与 `-002` 各含关闭、启用两条200帧轨迹。
关闭均与原生逐位一致；启用两次也逐位一致。后100帧布顶点相对均高的
二阶时间差分 RMS：原生0.0667761544mm，启用0.0743725493mm。
不是振幅指标；未改善，不采用。本次后续定位到旧长记录也已有连续偏置
失败控制；此结果只作独立复核，不能当作新根因或足够修复。

第一版端点捕获误用 DAT 后已重置的共享 status[1]，保存了空端点数组。
它的完整轨迹/响应前快照未受影响，但端点数据无效，不用于历史审计。
已改为历史所有者的 control[1]，加入响应边界计数一致断言，并完整重跑
到新目录 `-002`；该次端点逐槽对应，历史力等于实际回代写回值。
旧输出保留不覆盖。两次实验各216个输出及原生4个输出的哈希全部复核。

`tests/contact/audit_discretization.py` 对 `-002/neutral` 独立重建30个非空
快照及24次帧内刷新（7个采样帧，首帧无接触）；FP64仅用于离线矩阵。
最终证据 `results/contact-checks/discretization-audit-20261103-002/audit.json`：

- 最多45条承载行作用于一个软顶点；最大局部接触块特征值61951.3007N/m。
  所有采样单行 k 为1600–1602.6149N/m；把 k 固定回1600、保留原活动集后，
  增长部分的最大局部特征值仅44.9256N/m。行叠加是这些快照中大刚度的
  主要来源；这不单独证明大刚度是 overshoot 的充分原因。
- f180o1：858行（583EE、177VT、97VE、1VV），734承载；最大局部刚度
  57569.0011N/m，且本轮所有 k 均1600。软体法向 Gram 最大特征值
  33251.5411N/m；最大单行法向特征值1600.0005N/m。该 Gram 是固定刚体
  坐标的软体主块，不能冒充完整6D耦合谱。
- 24次刷新中软体节点历史力差的最大L2范数1.56996449N；按相同key作
  代数分解，插值项最大0.05455924N，行状态项最大1.17177910N，
  生灭项最大0.59415652N。各最大值不在同一轮、范数不可相加。
  行状态项不是已证明的法向传输项；没有借key匹配推断实际历史来源。
- 30个端点合计4274行次出现罚刚度增长而回代写回力为零，单轮单行
  最大增量2.130493N/m。该现象与源码两套判据一致，但没有跨帧暴涨证据。
- 保存的70组 before/published 对照验证历史、身份、支撑、trial、anchor
  字节不变；关闭干预全部输入字节相同。完整VT/EE几何和历史仍由原生维护。

未修改生产 src 或 AOT；未跑 Franka；未生成或借用视频。仍无达到完整
夹层视觉验收的修复，所有验收事项保持开放。

### 完整耦合系统证据与插值偏置实验（2026-11-03）

`native-modes-20261103-001` 只读捕获原生完整软体/6D系统，200帧轨迹
与原生逐位一致。`native-motion-modes-20261103-002/analysis.json` 将其
与匹配的原生端点按 canonical key 对齐，要求 trial、响应和历史字节一致。
离线 FP64 分解同时包含接触刚度和右端，重建直接解的最大误差
3.962e-11m。观察量为所选顶点减布平均高度的修正，不是绝对自由落体修正。

| 原生快照 | 实际接受相对上移 mm | PCG 相对修正 mm | 同系统直接解 mm |
| --- | ---: | ---: | ---: |
| f050-o3 / v115 | 0.38780 | 0.40911 | 0.40978 |
| f180-o4 / v28 | 0.28952 | 0.26839 | -0.41565 |

前者精确解仍给出大修正，后者有求解方向差异；不能用一个笼统原因解释。
直接解仅是冻结系统参考，不是经过 DAT 的轨迹，也未区分有限迭代与
FP32舍入误差。f180-o3 的冻结活动集历史力分量贡献 +0.31433mm，
其余 mesh 力分量 -0.09925mm；这不是删除历史后的非线性因果实验。
旧记录已有低模态 PCG 误差，此处不将这一普遍现象当作新发现。

新候选 `run_interpolated_prior.py` 仅将旧深度偏置由“先插值再取正部”
改成“先取正部再插值”，试图消除跨旧接触边界的插值目标偏差。
`interpolated-prior-20261103-001` 因FP32独立重算公共项的舍入不满足
单调检查而中止；改用等价的非负差量公式，未放宽检查。
`interpolated-prior-20261103-002` 关闭对照与原生逐位一致；启用后失败：
后100帧相对高度二阶差分 RMS 0.066776→0.075108mm，后50帧相对
高度时间变化范围 0.494766→0.753270mm。因此不采用，未推进 Franka。
独立验证 `interpolated-prior-verification-20261103-001/verification.json`
复核216个输出哈希和70个快照；几何、历史、trial、anchor不变，
偏置差量与独立FP64公式最大误差7.44e-10m（FP64未回写）。

数学反例（不是测得的位移）：两行要求 x2=d2 与
epsilon*x1+(1-epsilon)*x2=de 时，x1=d2+(de-d2)/epsilon。
epsilon=.04、d2=.4mm、de=.6mm 会要求 x1=5.4mm；任何正的逐行
标量权重都不改变这个两行零残差解。这说明只控制刚度幅值不能普遍
消除小插值系数放大的行目标差异；不声称完整含惯性材料系统与此等同。
本次插值偏置失败只排除该单一修补的充分性，没有证明其他目标一致化修复无效。

### 用户授权的耦合刚度/历史候选：离线第一阶段（2026-11-03）

用户回复“做”，授权验证完整 VT/EE 的耦合刚度和共同空间历史候选。
独立设计 `contracts/contact-coupled-metric-experiment.md`；入口
`tests/contact/audit_coupled_metric.py` 已列入 allowlist。只读当前原生
软体/6D快照，FP64仅用于离线；没有追加运行时求解、变更AOT或预算。

本次具体实现是带完整法向柔度 W=J diag(B)^-1 J^T 的非负乘子响应，
沿用旧局部定标 c=100，历史先转为物理广义力 p0。通过约束最小范数
问题计算响应及其一致切线；不是把行力算完再裁剪。完整摩擦和预算内
运行时实现尚未建立，因此它是法向离线候选，不能称为完整接触算法。

`coupled-metric-20261103-001/analysis.json`：30个实际状态全部通过
原始可行性、非负乘子、力平衡和互补检查。重复行、附加一致凸插值行
的力/切线/下一次响应差异<9e-16；新增独立方向保留；矛盾约束被拒绝。
这只是代数检查。真实冻结系统中，第50帧第3轮相对高度修正最大绝对值
由原生直接解0.40978mm增至3.26067mm；第180帧第3轮0.20507→5.77030mm。
不能把这些修正当作经过DAT的位移或振动轨迹，更不能称为视觉验收。

`coupled-metric-verification-20261103-002/verification.json`：四个状态
由独立SLSQP从零初值复核OSQP结果，最大广义坐标差1.654e-10；
8次方向差分保持活动集，最大相对切线误差2.152e-7。65个原始输入
哈希复核通过。另存“相同原生 RHS、候选切线”和“候选无历史”冻结
对照，均非完整构成律轨迹。原生历史输入与候选自身从初态积累的历史
不同；不能从这些冻结试验直接否定后者的全部非线性轨迹。

问题定位：完整柔度逆的固定活动集切线在其支撑空间内强制定标到c，
不仅消除重复计数，也对近相关约束的弱差分方向定标。解析双行例
J=[[1,0],[-1,epsilon]], gap=(.001,.001) 的响应辅助位移为
(.001,.002/epsilon)，两乘子均为正；不能靠负力裁剪去掉该放大。
这说明对角定标的历史成功不能直接推广为完整柔度逆。当前具体版本
不进入运行时；不宣称所有耦合离散方法失效。仍未修复完整振动问题。

初版输出的 projection_displacement_max_m 混合了平移与转动坐标，
该字段作废；独立验证已分别给出软顶点位移、刚体平移和转角。
原文件保留，原始源码快照保存供复核；没有覆盖旧结果或生成视频。

**清理后的入口以 `tests/contact/README.md` 为准。** 历史 results 脚本、旧 AOT、旧 build 副本已退役；下文历史实验名称仅用于查证，不授权执行。仓库外归档位置：`/home/harper/Documents/vertex_lab_archive/20261103-contact-cleanup/`。具体清理记录见 `docs/records/contact-cleanup-20261103.md`。

## 用户要求与验收

分析并解决：
1. 接触离散如何使局部累计接触刚度过大，导致 overshoot 和振动。
2. 接触离散与接触历史如何相互影响，进一步产生力分配错配和刚度增长。

基线是原生接触处理，不挂面积权重、点接触或 FBA 替代器。
保留完整 VT/EE 接触能力。点接触参考安静但覆盖不完整，不能作为最终修复。
先通过全部夹层场景（平面、斜面、曲面、边缘及相应剖分），达到类似点接触参考的视觉稳定程度，再测试完整 Franka 双折叠正常。
目前没有满足以上验收的方案。不要把测试完成、指标下降、输入哈希一致当成验收通过。

## 接手方式

- 用户要求新 agent 独立接手。不要继续盘点文件或重复道歉，恢复原生基线后推进接触分配问题。
- 不调用更多子 agent；不要并行抢占同一 GPU。
- 本轮交接未改变生产算法、源码或 AOT。
- 工作区有大量跨多轮未提交改动，不能 reset、clean、整文件回滚或声称这些都是本轮新增。用户要求保留 6D、ABD、关节、FEM/四面体能力；MPM 接触暂不处理。
- 不重新进行全局重构或全套测试。只验证当前实验必要的条件和行为。
- FP32 运行时；FP64 只允许离线 CPU 参考解/诊断，不回写仿真。
- 不用调参、额外计算预算或换预条件器代替根因修复。
- 数学算法 skill：`/home/harper/.codex/skills/mathematical-algorithm-development/SKILL.md`。实验设计单独记录；未获生产采用授权时不得改写主契约来追认实验。

## 可靠性纠错——不得再混淆

`results/native-force-recovery/franka-area-budget/tessellation-videos.html`：原生接触行/历史 + 面积权重。
`.../feature-addback.html`：点响应/历史 + 部分原生特征，且箱体网格不同。
它们不是同一方案复测，不能据此解释随机差异或宣布修复。

静态点方案的“成功”不满足接触覆盖要求。面积权重方案也未通过完整验收。
此前关于“唯一根因”的结论均需要重新查证；历史记录仅作定位索引。

## 当前可执行基线

仓库：`/home/harper/Documents/vertex_lab`；Python：`.venv/bin/python`。
现用 AOT：`build/native` 和 `build/native/artifacts`。不要自行选历史 AOT。

原生 curved-split 保存结果：
`results/native-force-recovery/controlled-validation/code-audit-native-final/`
其中 `model.npz`、`native-1.npz`、`native-2.npz`、`control.json`、`provenance.json` 是核对对象。
已有两次 200 帧原生运行（201 个保存位置）逐位一致；这是此配置的可复现基线，不是稳定性通过证明。本次交接前重查 14 个输出哈希无变化，当前 src 和记录的 AOT 文件没有哈希差异；部分实验脚本已变化，不可声称所有代码等同。

重新运行原生重复对照的唯一入口（输出目录必须全新，且位于 results/contact-checks）：

```sh
.venv/bin/python tests/contact/run_native.py \
  --output results/contact-checks/native-001
```

该入口固定：10 ms、5 outer × PCG10、RF 开、线搜索关、DAT2、1 substep、6D、无关节块/面积/FBA适配器，初始路径为当前生产路径。它不是 Franka 的配置。
运行前阅读入口和实际 Simulation 配置，不只看说明文字。
`tests/contact/evidence.py` 记录实际初态、配置、源码、模型、AOT 与输出；检查有无 changed_files、异常或未完成帧。固定模型位于 `tests/contact/fixtures/curved-split.npz`，不再由脚本从任意结果目录选取。记录 complete 只代表执行完成。

## 代码导航

- `src/vertex_lab/contact/contact_area.py`：原生接触响应、装配前状态、历史更新。
- `src/vertex_lab/contact/response.py`：法向/摩擦投影。
- `src/vertex_lab/contact/recovery.py`：线性回代和投影。
- `src/vertex_lab/solver/dual_state_step.py`：外层顺序。
- `src/vertex_lab/assembly/bsr/step.py`：装配。
- `src/vertex_lab/model/rigid.py`：刚体接触部分及初始化。
- `docs/contracts/contact-area.md`、`docs/math/contact-area.md`：已有面积方案定义及限制，不是已成功的修复。
- `docs/records/vertex-coupled-contact-reference.md`：长历史索引。按问题查相关段落，不必从头继承全部结论。

## 已有证据索引：避免重复无效试验

所有目录以下均相对 `results/native-force-recovery/`。以下是待核验的证据定位，不是新 agent 必须接受的解释。

| 目录 | 用途 / 限制 |
| --- | --- |
| `stiffness-history/native-curved-split-v4/` | 原生逐 outer 接触行、状态和几何快照；可查累计刚度及历史支持变化 |
| `stiffness-history/contact-gram-audit/` | 总面积相同不代表完整接触刚度矩阵相同；不证明振动唯一原因 |
| `stiffness-history/material-history/` | 历史转移实验；未通过视觉验收 |
| `stiffness-history/episode-budget/` | 按 episode 归一化实验；未解决振动 |
| `stiffness-history/local-normal-recovery/` | 逐行局部法向系数实验；修好中性装配对照后仍更差 |
| `stiffness-history/sliding-tangent/` | 只改滑动切线失败于第4帧；离线直接解也有大增量，不能算完整轨迹 |
| 归档中的 `repair-prototypes/mesh_coverage.py` | 已移出执行树。CPU FP64 几何面积参考；积分一阶形函数面积，不能当完整一致接触矩阵 |
| 归档中的 `repair-prototypes/geometric_quadrature.py` | 已移出执行树。面积后集中到顶点的旧原型，自己的历史和矩阵发布；不是纯权重替换，不能拿来冒充原生 |

重要调试陷阱：额外重复装配不是天然中性。numeric_counts 会累计，刚体 partials 也需按原顺序生成。此前未清计数导致接触重复装配。参看 local-normal-recovery 的 reassembly-audit 和 curved-split-v2。任何替换器先证明关闭干预时恢复原生结果。

## 后续实验必须控制

同模型和初态、同重力/控制轨迹、同 dt/outer/PCG/RF/线搜索/DAT、同初值、同材料/接触参数、同历史处理、同 AOT。只改变声明的因素。
网格剖分是实验变量时，保持几何、材料、质量、载荷、时间离散一致，明确网格差异，不能要求模型文件哈希相同。
每次新输出目录，不覆盖旧轨迹。视频必须关联实际轨迹及模型；不把视频文件存在当成正确性证据。
需要从局部刚度和历史空间分配的实际机制提出方案，不再穷举任意权重或直接删 VT/EE。

## 本轮清理

`build/contact-handoff-20261103/cleanup.json` 记录删除的可再生缓存和归档输出。
同目录保存交接前 git 状态、完整 tracked diff、untracked 文件清单；不是所有未跟踪源码的备份。源码留在原位。
根目录 `0`、`0.npz`、`MUJOCO_LOG.TXT` 移到该目录的 `orphan-outputs/`，保留内容哈希。
首次交接保留了原路径；随后用户明确要求进一步清理。现用 AOT 和必要基线保留，历史结果/脚本及 build 副本归档移出，旧 AOT 二进制删除。没有自动提交，没有宣称工作区 git clean。

### 对角定标旧结果复现（2026-11-03，进行中）

用户再次要求先复现旧成功结果，特别核对正确力回代。当前新 overlap
候选已暂停；normal-overlap-flat-20261103-001 在关闭对照阶段被主动
中断，未执行候选，不作为结论。没有修改生产 src/AOT。

直接读取归档源码发现：旧 native_stiffness.py 对 mesh 和 analytic plane
一起减去接触得到 bulk，再对两类接触定标；后来的 local-normal-recovery
仅处理 mesh，bulk 中保留 plane。两者不能视为同一个替换的重复测试。
当前原生装配路径的隔离比较 diagonal-planes-flat-20261103-001/-002
各200帧，各对应方案两次逐位一致，关闭对照也与 native 逐位一致。
后50帧相对高度范围 mm：native2.481948，mesh/含plane的bulk3.612953，
mesh/纯bulk5.921767，mesh+plane/纯bulk1.114965。仍未复现旧安静结果。
离线 audit-002 验证所有输出哈希，矩阵差重建最大相对误差1.405e-7，
右端最大绝对误差3.004e-5N，原生块逆相对误差3.156e-6；旧减法定义和
重新装配 bulk 对角最大相对差2.975e-4。audit-001 因只读 NumPy 对角
视图执行原地加法而中止，无物理结论；改为副本后重跑，未放宽检查。

新允许入口 run_diagonal_reproduction.py 按独立合同直接重建旧矩阵
发布、同一冻结 f/H/J 的 PCG 后线性回代、投影及 dual 后历史写回。
不执行归档脚本，不恢复旧 AOT。固定原模型/5x10/FP32/RF/无搜索/DAT2。
用户明确纠正：只能使用惯性目标初值，旧初始化早已删除。误加的旧
初始化诊断已立即中断，入口选项和钩子已删除，合同已纠正。该中断
目录 diagonal-reproduction-historical-initial-20261103-001 仅保留失败
审计，不用于任何结论；不得再恢复旧初值来复现或取得通过。
尚无完整验收通过的修复，仍不运行 Franka。

2026-11-04 当前惯性目标下的复现结果：
`diagonal-reproduction-target-20261103-001` 与 `-002` 均完整运行四组200帧，
原生/关闭对照逐位相同，模型、初态、预算、控制及当前 AOT 无组间变化。
-001 复用了等价但运算顺序不同的切线表达式；-002 对齐归档 FP32
运算次序（episode 最后相乘、同一 einsum 表达式）。不得混称为重复。
-002 后50帧相对高度范围/二阶差分 RMS（mm）：native2.481948/.121050，
host原k1.931694/.083426，host对角定标2.194552/.098077。未复现旧
cross-al-linear 的 .0148426/.0004241；不据此否定旧实验，也不宣布修复。

两次独立回代审计 target-audit-20261103-001 与
 target-audit-20261104-002 均通过全部已记录输出哈希，70个启用状态
重新构造完整软/6D Jacobian；以保存的本轮 f/H/PCG增量作FP64离线
回代和投影，最大误差1.703741e-5N。实际写回与缓存回代力逐位一致，
罚刚度与原生 dual 写入值逐位一致。FP64没有回写。该检查只验证
被冻结方程的回代和写回，不能替代轨迹稳定性，也不证明其所有输入
与历史 AOT 完全相同。

只读模型复核：固定 flat-diagonal 与当前 cloth_sandwich 工厂生成的
rest、16个 model.data 数组、contact 参数和两个刚体的 points、triangles、
inertia、translation、quaternion、velocity、angular_velocity 逐位相同。
这不补足旧实验缺失的完整源码/AOT证据。没有借用旧视频；没有运行
Franka；只允许惯性目标初始化的要求保持不变。旧安静结果的当前路径
复现尚未完成，新的 overlap 候选继续暂停。

### 用户要求查清旧记录（2026-11-04，仅查证，没有新仿真）

直接重算归档 cross 系列 NPZ，并核对原始 JSON、逐 outer 日志和脚本。
结果保存 history-record-audit-20261104-001/record-audit.json，包含轨迹和
源码条目哈希。旧 AL+对角定标+linear 两次范围确为 .0148426341 与
.0040251454mm；并非只测过非线性端点或只在 radial/FBA 下安静。
同定标 normal-only linear .0225076652mm、tangent-only linear6.41267091mm；
原k+linear .3144100678mm。此证据支持“法向回代与定标组合”，不能简化
成单纯降低刚度或只换摩擦。原始 JSON 确认200帧/1000PCG、FB调用0、
bulk solve0、AL tangent、native penalty bookkeeping。

记录断链：长记录1310段原生迁移只改回代，未迁移对角系数；1380段已
明确指出 native recovery alone 不是旧平坦参考。后来
local-normal-recovery-experiment.md:3–6 只概括旧 nonlinear 实验，漏掉
cross 已有成功 linear 组合；14–17 的保留 plane bulk 不能对应成功
native_stiffness.py:87/108 的 mesh+plane 一起剔除。其失败曲面复测
不能冒充原平面完整替换的反证。原契约保留，不在查证中改写历史。

初始化修正段1374明确说历史夹层未重新运行/重新验收。这是已记录的
条件差异，不是“当前失败由初始化造成”的因果证据，更不授权恢复旧
初始化。只允许惯性目标的要求不变。

回代代数审计不能证明输入响应、历史转移、实际旧源码/AOT完全相同。
旧日志也承认 host/native 活动支差异（成功两次共617/411行次，分别
423/295outers）；新 target-002 original_k 的35采样状态切线恰好相同，
但整轨迹仍与 native 不同（最早第2帧）。这些不同采样量不可当成配对
因果比较。当前未复现问题仍开放，不能归罪于初值或否定旧成功结果。

### 精确写回复跑与首个具体承载分叉（2026-11-04）

`diagonal-reproduction-target-20261104-003` 完成四组200帧；唯一路径仍为
惯性目标。按旧脚本以投影后力重新点乘法向判定 episode，并逐轮记录
其与原标量判据差异：全部1000轮、三组均零差异；排除这处细节作为
该次复现失败的解释。新增每轮 trial/anchor 观测。关闭对照与 native
逐位一致；原k范围 .819879mm，对角4.769252mm，均未复现旧效果。
它们与 -002 在第4帧出现极小差异并继续放大，不能把结果差归因于
episode（没有改变任何决定）；新增同步观测后的浮点执行可重复性
仍需区分。原生/关闭对照保持一致。没有更改物理参数或初值。
独立 `diagonal-reproduction-target-audit-20261104-003` 检查输出哈希、
冻结回代和实际写回，最大绝对力误差3.62875e-5N，在既定相对门限内。

`diagonal-first-divergence-20261104-001/analysis.json` 直接对照旧原始
cross-al-linear 与新 -003：首帧结束下箱底面分别为
0.0004999996162950993 / 0.0005000000819563866m。地面几何筛选
因此在第二帧首轮保留旧四行而删除当前四行；下箱首次 trial 相对
帧初的平均下降分别为 .000986503mm / .981000019mm。当前随后几轮
把它抬回。首轮没有任何接触时，旧/新软体位移已不同；旧/新前五轮
地面对角系数相同。此为实际分叉位置和放大环节，不是整个晚期
振动的单因素根因证明，也不授权恢复旧初始化。

独立合同 `contact-plane-history-support-experiment.md` 测试唯一干预：
原几何筛选并集仍有正 AL 支撑的既有刚体地面行；不增加距离容差、
不删VT/EE、不变预算/求解器。使用原 alpha/gamma 帧初暖启动，按
正确冻结力回代后的物理历史保留支撑。生产源码/AOT保持不变。

`diagonal-plane-support-20261104-001` 四组均完成200帧，provenance无
changed_files，关闭发布与 native 全轨迹逐位一致。历史支撑启用后
第二帧首轮下箱下降 .000987202mm，对照 .981000006mm，明确消除了
该早期承载丢失。155行次帧初及541行次dual后恢复支撑，全部既有
历史和 AL 法向响应为正；dual后不改物理力/罚刚度，只恢复 active
与 prior depth，帧初按原暖启动系数处理。保护状态检查通过。
但完整平面仍失败：对角关闭支撑的范围/RMS为1.520562/.061100mm，
启用为5.193240/.133914mm（均后50帧相对高度）。这个单项修补不足，
不采用为生产修复，也不能宣称旧结果已复现。保留独立失败证据；
未运行Franka、未生成视频、未恢复旧初始化/旧AOT或提高预算。

### 复现入口的运行时精度纠错（2026-11-04）

用户再次要求复现旧效果。直接检查本机 NumPy 2.3.5 实现发现：
`linalg.inv` 的 `_commonType` 总是选 double，调用 `d->d` 后才
把结果转回输入 dtype。此前 reproduction 的两处 host 块逆虽输入/
输出为float32，内部却是FP64；撤回这些入口运行“全程FP32”的标记。
旧输出保留，不能把它们视为满足用户精度要求的验收。此结论针对
本机执行和保存的源码，不补足旧 cross 运行缺失的环境证据。

独立 reproduction 合同与入口已纠正：使用显式 LAPACK sgetrf/sgetri，
检查输入/输出float32及info；仍是同一3×3/6×6块Jacobi，不改变其
数学定义、系数、迭代、初值、回代或历史。无运行时double参考回写。
`diagonal-reproduction-fp32-20261104-001` 四组完整200帧：native与
关闭对照逐位相同；原k范围/RMS2.230261/.109409mm，对角定标
.405696/.034921mm，仍未达到旧 .004–.015mm 的变化范围。
独立冻结回代审计 fp32-audit-20261104-001 通过，最大绝对误差
1.703741e-5N；35个对角组快照的块逆相对离线FP64最大误差1.07246e-6。
未把单次改善当作复现，正在原条件独立重复并只读检查相关AOT源码指纹。

独立重复 `diagonal-reproduction-fp32-20261104-002` 完成相同四组200帧，
关闭对照仍与原生逐位一致；原k范围/RMS5.293807/.114025mm，对角
.558078/.039586mm。两次对角结果均未复现旧效果，也不逐位一致。
两组离线回代/写回审计均通过各自完整输出哈希；第二次最大绝对
误差6.163062e-5N，处于既定相对力门限内。两个审计中的全部70个
启用快照块逆相对FP64最大误差分别1.65924e-6 /3.58516e-6。

AOT核对 `diagonal-aot-source-20261104-001` 检查182个相关变体，
初次7个material指纹不匹配，包括平面夹层实际选择的(False,6,False)。
当前源码独立重复生成仍如此，不能只靠二进制哈希声称源码对应。
拟做同输入shadow，独立编译一个当前源码变体到当前artifacts新文件，
但其参数一致性检查在任何仿真前拒绝：新增了plane.recovered参数。
失败尝试保留于diagonal-material-shadow-20261104-001，未执行shadow
仿真、未使用其输出，也未更改manifest或现用二进制。该入口暂停。

进一步IR审计确认：新增参数在函数体中无任何BufferLoad/BufferStore；
仅从签名/buffer_map删除这个未用参数，保留整个函数体、编译选项和
架构，8个material变体全部精确复现现用manifest的input_sha256。
证据material-source-equivalence.json。因此这7项是未使用参数带来的
接口/文本指纹差异，不是材料算术差异；不能把它解释为振动原因。
其余175项指纹直接一致，manifest前后哈希不变。不重建或切换基线。

### 用户指定旧参考与本次复现（2026-11-04，仍未成功）

用户指定归档外只读参考 `reference-linear-delassus/native_stiffness.py.txt`。
它与 historical-results.zip 内原件逐字节一致（SHA256
238aa000236aa32ff484e4e9a094a46d38c539445224a32b6a7afdcd9b37963d），
run.py.txt 也一致。目标仍是 normal/al/linear/native bookkeeping，
不是 radial/FBA。没有执行归档入口或改变初值。

修正运行时求逆精度后，补跑 `diagonal-plane-support-fp32-20261104-001`：
原生/关闭逐位一致；diagonal 范围/RMS3.624547/.133460mm，支撑保留
3.043945/.098860mm，仍失败。独立回代审计通过（最大1.703741e-5N）。
这补足之前混入FP64的支撑实验，不能再将那次当FP32反证。

增加旧成功normal-linear分量组的明确隔离模式，保持同一对角装配，只将
切向写回按旧源码改成端点AL切向+恢复法向的Coulomb圆盘。
`diagonal-normal-linear-fp32-20261104-001` 原生/关闭逐位一致；full-linear
3.925329/.094714mm，normal-linear7.805156/.206493mm，也失败。
独立FP64离线最终选中力/实际写回审计通过，最大1.703741e-5N。

重复FP32 full-linear两条轨迹在f4o1首次分叉，trial最大1.862645e-9m；
此前trial/anchor一致。主机原型按临时行顺序归约，而原生装配按身份排序。
三个冻结原生快照仅按身份重排行后，FP32接触矩阵最大差.03125–.0625N/m，
RHS最大差3.05e-5–9.16e-5N。尚不是实际首个分叉的因果证明。
已定义并启动 `--canonical-order`：原生/关闭、原行序、身份序两次完整
200帧；只改主机累加顺序，保留完整行/映射/回代/参数/预算，额外捕获
2–5帧及未改的原生矩阵/RHS。必须等完整重复结果，不能先宣称复现。

`diagonal-canonical-fp32-20261104-001` 已完成：关闭与原生逐位一致；
身份序两次200帧的q、1000次trial/anchor全部逐位一致。范围/RMS均
2.689747/.069054mm，仍未复现。原行序同次为3.838580/.157253mm。
独立冻结回代验证及 `diagonal-canonical-fp32-audit-20261104-001/ordering.json`
保存实际首分叉：前15轮trial/anchor完全一致；f4o1原生矩阵/RHS、位姿、
自由度、按key对应的行0:17、历史、data和J字节均相同。169条mesh行
位置重排后，bulk对角差.0009765625N/m，kn差.09753418N/m，最终矩阵
差.68261719N/m、RHS差.000894547N，dx差1.86683e-8（含转动坐标）。
这已验证主机临时行序归约是该配对首次分叉来源；不是旧安静效果缺失的
完整解释，也不证明排序本身修复物理振动。生产代码/AOT仍未改动。

### 用户明确要求直接运行参考文件（2026-11-04）

用户问“你直接运行这个文件不行吗？”，明确授权这个归档入口的例外。
新增 `run_reference_file.py` 仅负责只读原件的逐字节副本、新输出目录、
实际条件记录和原生/关闭门禁；原脚本及run.py发布函数实际由原代码执行，
没有手工重写capture/response/solve/endpoint，也没有接入排序/支撑/分量变体。
保留此前FP32约束：Simulation构建之后仅将np.linalg.inv调用接到显式
FP32 sgetrf/sgetri。这是唯一算术适配，不能宣称包含原NumPy内部double
求逆的逐位原样运行；每个目标组实际123000次单精度块逆。

`reference-file-fp32-20261104-001` 完整执行原baseline、shadow、normal
和normal-repeat，各200帧/1000PCG。baseline/shadow的q、trial、anchor
逐位一致；实际builder模型所有保存数组均与flat-diagonal fixture逐字节
一致，baseline位置也与现有原生基线一致。原始脚本完整逐轮诊断保留。
目标参数为normal/al/linear/native bookkeeping，实际DAT2、RF+9、无
线搜索、6D、惯性目标、当前AOT。两次范围/RMS分别
.414437891/.035986283mm、1.941153018/.057216523mm；旧原始范围
.014842634/.004025145mm。仍未复现旧安静效果，不宣称修复或验收。
原文件副本哈希一致、provenance complete且changed_files为空，完整输出
哈希复核通过。没有修改生产源码/AOT，没有覆盖旧结果或运行Franka。

### No-bulk low-vibration reproduction succeeded (2026-11-04)

Do not repeat the claim that no historical quiet branch is reproducible. The
primal-PCG no-bulk branch was rerun with current AOT and explicitly verified
target initialization, twice200frames at5x10, no bulk factor/solve/CR. Late
relative-height ranges .00001712/.00001607mm; current-position diagnostic
.0026496/.0026582mm; historical no-bulk .0027642/.0032042mm. This proves low
vibration is possible with target and no bulk; it does not identify the remaining
causal contact detail or reproduce the distinct native AL diagonal+linear arm.
See record vertex-coupled-contact-reference.md final section and
results/contact-checks/no-bulk-initial-20261104-001/index.html. Full trajectories
and source/AOT hashes retained; no production algorithm changes. Target repeats
are not bitwise identical (maximum positional difference4.23um), but low motion
is repeated. Production acceptance remains open.

**2026-11-04 user clarification:** current-position AL results are NEGATIVE
controls, not successful reproduction. Further tests must use target initial.
FB/no-bulk target low vibration is reproduced; Vertex AL target is not. The
combined reproduction goal remains open; no causal key has yet been identified.
Do not use the current-position group's quietness to claim completion.

### Target-only follow-up evidence (2026-11-04)

Completed three controlled comparisons; production source/AOT untouched. Actual
soft trial=target checked each frame; all runs 10 ms/5 outer/PCG10 FP32. No
current-position run. Source/output hashes verified at completion.
- no-bulk-native-history-20261104-001: live FB carried internal lambda remains
  quiet (late range .00003747 mm). Importing native physical history every outer
  gives .08122/.02571 mm. This changes lambda's representation by omega; do not
  infer native history is invalid or identify it as the AL vibration cause.
- no-bulk-history-births-20261104-001: every-outer control .04895 mm; physical
  history only on row birth .004889/.007936 mm. All continue native history and
  live geometry. Both kinds of initialization affect the FB experiment, but do
  not reproduce the much larger AL anomaly.
- al-tangent-target-20261104-001: exact archived native_stiffness script's AL
  normal/local-diagonal/linear/native workflow, original installed BSR PCG.
  Native baseline/shadow bitwise equal. AL tangent .42814 mm; radial tangent
  .87306/.41958 mm. Replacing only tangent response does not restore quiet AL.
  Geometry audit: no saved-frame triangle/box intersections; max edge/rest
  1.04224/1.04732/1.06061. Video decoded and frame170 inspected.
The current-position modes were removed from run_al_initial_reproduction.py;
its current meaning is target-only tangent comparison. The old no-bulk paired
initial entry is retired from execution in the allowlist; snapshots remain.
Remaining: isolate normal response and physical-force recovery / native-vs-dense
PCG publication differences using verified target only. Do not declare the
combined goal achieved or promote an experimental workflow to production.

### Verified-target normal response evidence (2026-11-04)

Fresh results supersede using old unverified-initial min-map equivalence claims:
- al-continuous-gap-target-20261104-001: native baseline/shadow bitwise equal;
  AL control late range4.54459mm, continuous gap4.19356/2.02995mm. Offset retained.
  No quiet reproduction; changing only gap application does not suffice.
- no-bulk-physical-clip-target-20261104-001: live FB control has negative output
  normal forces up to.02942N. Explicit physical Coulomb projection/re-encoding
  still gives range.000135704/.0000684484mm and zero negative output force.
  No final primal recovery; does not certify exact preprojection equilibrium.
- no-bulk-minmap-target-20261104-001: BOTH arms physically projected, otherwise
  same target/live rows/internal history/tangent/PCG. FB .000153530mm versus
  min-map .431308/.394535mm. RMS .00000310527 vs .0389708/.0384021mm.
  Exact archived normal_minmap helper; its derivative/AL-Schur/tangent checks pass.
  This is a causal normal-coefficient intervention within this workflow, not
  proof a universal FB advantage or that stiffness alone explains everything.
- al-fb-normal-target-20261104-001: reverse ONLY normal block replacement inside
  original AL tangent/history/BSR/conditional-gap workflow. AL4.11458mm vs
  FB-normal .0204201/.186034mm. Both improve, but vary and are not ultra-quiet.
  Native controls match; unchanged tangent component checks pass. No extra solves.
- al-fb-continuous-target-20261104-001: hold FB-normal substitution; conditional
  control .0272202mm, continuous gap .0258118/.0399416mm. Not a further cure.
All soft frame initials checked against TARGET. Baseline 6D body initialization
is unchanged; do not claim its pose equals inertial target. All runs200frames,
5x10/10ms FP32/no bulk; no production source or AOT edits. Native AL's historical
quiet original algorithm still NOT reproduced. Goal remains open. Whole-trajectory
review/videos generated; FB-normal and min-map reviewed/decoded. Relevant entries
are run_no_bulk_row_refresh.py and run_al_initial_reproduction.py, fixed variants
in tests/contact/README.md. Old current-position entry remains retired.

### Target-only installed PCG follow-up (2026-11-04)

fb-native-layout-target-20261104-001 completed: projected FB/live rows/internal
history with original Vertex BSR-PCG stays quiet, late relative-height ranges
.000437252/.000209548mm versus packed control .0000618213mm. Actual native
PCG1000 calls each, no bulk/CR; verified soft target initial each frame, FP32.
Raw provenance verified and whole-trajectory geometry/video reviewed. This is
FB experimental reproduction using native PCG, NOT native AL reproduction.
User's exclusion of current-position initialization remains binding: it is a
negative control only and cannot rescue historical conclusions. Further open
check: native finish reads recovery buffers bypassed by experimental finish;
final force/episode overwrite may make this harmless, not yet causally tested.

### Native finish input control (2026-11-04)

fb-finish-buffers-target-20261104-002: projected FB/native BSR-PCG control
late range .000364055mm; publish already computed force to native recovery
buffers BEFORE finish gives .0000473666/.000110281mm. All actual target,
1000PCG,0bulk/CR; all1000 publications verified and no nonfinite old buffer
reads. Geometry audit: no saved-frame intersections/reversed triangles; max
edge/rest<=1.000297. Publishing valid buffers does not remove quietness.
This is not proof the two schedules are equivalent and not a production edit.
-001 is a pre-simulation wrapper-variable error; it has no physical result.

Next reverse diagnostic al-fb-internal-normal-target-20261104-001 keeps native
AL tangent/episode/conditional gap/PCG, changes only normal FB internal-variable
carry across surviving keys within a frame. New keys/frame starts retain native
physical-history initialization. Baseline/shadow match. Completed: control late range .02123415mm; normal
internal carry .04250925/.1831690mm. RMS .001143685 vs .002588784/.003317888mm.
No quiet recovery; raw hashes verified, no cross-frame internal carry. Normal
carry alone is not sufficient. Original AL quiet result still unreplicated.
Next isolate tangent law/full internal state in the native lifecycle; do not
return to current-position initialization or bulk/packing hypotheses.

### Native radial tangent and full-state follow-up (2026-11-04)

al-fb-radial-target-20261104-001 keeps normal FB/carry and changes only tangent
law, preserving episode. Control range .0193783mm, radial .0112359/.0102565mm.
Raw hashes, normal component preservation, native/shadow and target checks pass;
video reviewed, no saved-frame flips/intersections. This is NOT yet robust quiet
reproduction: the next identical radial control in al-fb-full-state-target-20261104-001
gives .200776mm. Do not report small reductions as a reliable cause from those
individual runs. Current full-state experiment separately carries tangential
variables, then changes CONTACT MULTIPLIER births to zero. POSITION remains
target. Original FBA archived launchers explicitly used contact_warmstart=False;
its solver zeros lambda/omega per timestep by default, then carries within step.
No production, AOT, iteration-budget or position-initial changes. Full-state
results pending; original AL historical quiet result still not reproduced.

### Verified native FB quiet reproduction (2026-11-04)

al-fb-full-state-target-20261104-001 finished. Original Vertex outer lifecycle,
BSR/PCG10+RF,5outer,FP32,full contact/DAT and verified TARGET POSITION.
Full FB/radial response + within-step internal carry: using physical history
on births gives .02972874/.01025393mm late relative-height range; ZERO CONTACT
MULTIPLIERS on births/frame starts gives .00008722875/.0001690004mm. RMS
.00000117242/.00000256521mm, target errors<=1.11e-16m. Each1000PCG,zero bulk
solves,123000FP32 inverses. Raw hashes/native shadow pass; no saved-frame
intersections/flips, maxedge<=1.000213 for quiet repeats. Video decoded/viewed.
This IS a native-lifecycle FB reproduction; it is NOT original AL reproduction.
No production adoption, and no current-position initial. Original FBA launchers
explicitly set contact_warmstart=False; source zeros force variables each step.
Original AL zero-birth reverse check al-zero-births-target-20261104-001 completed:
control5.368931mm; zero-birth .4990036/4.118212mm, not quiet. Zero FB calls,
1000PCG/FP32/target; native baseline/shadow and raw hashes pass. Seeding alone
does not fix AL. The positive FB reproduction does not validate old AL claims.
The matched normal-map comparison below is now complete. Goal remains open.

### Matched normal-map evidence (2026-11-04)

native-minmap-target-20261104-001 complete. Native full-state/zero-birth FB
control .000105239mm late range, min-map normal-only repeats .141038/.151547mm.
RMS .00000116954 vs .0208504/.0192685mm. Native/shadow equal, target/FP32/
1000PCG/0bulk/raw hashes verified. Thus normal coefficient law is causally
important even with state policy fixed. Actual coefficient check at newly
active g<0,lambda=0: FB K*s=4/1.05, min-map K*s=100 (26.25x). Do not claim
this stiffness component alone is the unique cause without isolating it.
This is native Vertex FB reproduction; original AL claim remains unreplicated.

## 2026-11-04 correction and current authorized work

The user correctly identifies low motion in native-minmap-target (.141/.152mm)
and AL-with-FB-candidate-stiffness (.0305/.0724mm), compared with native2.482mm.
These are successful substantial reductions; failure to match older extreme
quietness is NOT evidence that AL-derived updates cannot work. Previous broad
wording that AL could not reproduce low vibration was misleading. Do not discard
these positive results or demand an answer to the old scope question.

User now explicitly requests ALL factor combinations with correct AOT/config.
Active experiment contract: contact-factorial-experiment.md. Five normal recipes,
AL/radial tangents, native endpoint/linear recovery, normal/tangent internal carry,
physical/zero births:160 configurations, two independent runs each. All target,
5x10, current native source/AOT pinned against the positive. Production unchanged.
Full results: results/contact-checks/full-factorial-target-20261104-002/index.html.
Preflight001 is separate guarded-source validation, not a completed grid.
No causal claim until matched contrasts and repetitions are examined.


### 2026-11-04 Full-factorial task COMPLETE
All160six-factor configurations×2=320target-initial trajectories completed; zero runtime/config/AOT/provenance failures. Independent audit verifies7104output files and8000exact frozen-positive comparisons. Report and complete conditional conclusions: `results/contact-checks/full-factorial-target-20261104-002/index.html` and the final section of `docs/records/vertex-coupled-contact-reference.md`. No production/AOT changes or Franka adoption. Important: originalK+linear+zero quietness has large trial−anchor separation; do not promote it. ALforce+FBcandidateK+linear has valid repeated low-motion combinations with zero final-outer separation. Minmap/radial/history also works; minmap/AL/history has substantial repetition variability. All320runs are complete; no dispatcher remains running.

## 2026-11-04 Franka baseline correction
User explicitly states native Franka does not fail. Confirmed: the correct native
Franka in `franka-factor-target-20261104-006/native` passes both transport windows;
`disabled` matches accepted positions/ABD poses bitwise for1260frames. Use saved
`build/production-acceptance/franka-combined` model and recorded GPU joint controls,
ABD + joint DAT + DAT8 + line search ON +5x10 +RF, dt1/120,1260frames.
The earlier003/native-r1 and003/zero-r1 used WRONG6D/DAT2/LSoff/adaptive controls;
they are excluded and must never be cited as accepted-native failures.
The006 candidate zero/history runs are COMPLETE: zero77passes first fold but drops
second; history76drops first and misses second. Native passes both. Use006/index.html
with same-camera video and verified raw hashes. Production/AOT unchanged; these
recipes are not approved for production. No claim that all such combinations fail.

### 2026-11-05 FBA cross-frame warm start
Completed OFF/ON×2 under same200frame target-initial5x10 sandwich. OFF reproduces
previous upstream q/pose/before/free/target bitwise; both conditions repeat bitwise.
Late range0.076123→0.079636mm, second-differenceRMS0.020051→0.035005mm.
ON has stronger alternating frame-to-frame motion but similarly small amplitude.
Official switch carries lambda+omega on identifiable point/rigid rows, excluding
face/self rows; actual nonzero seeds verified. See fba-warmstart-20261105-001.

## 2026-11-05 authoritative correction: actual recovery and Franka factors
Read vertex-coupled-contact-reference.md final wiring audit before interpreting
factorial recovery labels. CURRENT native already performs frozen linear recovery
and projection.1260frame read-only run matches006/native bitwise;12samples verify
native recovery within2.4e-7N and exact force-history writeback. Candidate also
changes friction clipping:100/s normal load sets tangential cap BEFORE normal
replacement. A real f870 finger row hascandidate fn=.01121N,mu fn=.01794N,but
assembled ft=.47098N (before later projection). Original native line search also
reads old contact coefficients. Thus no attribution of006 dropping to force
warmstart/normal stiffness alone. Low-vibration runs remain observations; the
nonlinear-versus-linear interpretation of current factorial recovery is withdrawn.
Evidence:results/contact-checks/franka-wiring-audit-20261105-001. No production edit.


## 2026-11-05 corrected transfer redo complete (not accepted)
User explicitly requested rerunning the incorrect experiment. Current adapter
now consistently uses candidate normal force in friction cap/activation and
matching contact work for line search. Original native already uses linear
recovery. No production/AOT changes; no budget or initial change.
Read results/contact-checks/coherent-contact-redo-20261105-001/index.html and
sandwich.html. Native and disabled match bitwise; native still passes bothfolds.
Corrected zero-force seed: firstpasses19.711mm,secondfails350.029mm drift.
Corrected physical-history seed:firstfails119.329mm,secondfails479.944mm.
Both complete1260frames/6300PCG;zero-alpha count0forboth; allhashesverified.
Sandwich corrected repeats lose reliable low motion:zero15.85/.512mm;
history.883/9.10mm versusnative2.482mm (late relative-height range,includesdrift).
Independent576work-integral and200assembly checks pass. Candidatephysicalcone
intercepts agree withinFP32; source/AOT pinned. This is a failed coherent recipe,
NOT proof no AL-derived solution exists. Do not reuse old mixed-force low-motion
as proof of current coherent recipe. Stable-transfer/root-cause task staysopen.
