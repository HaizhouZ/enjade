# 恢复最大坐标与统一耦合关节

2026-10-16 用户明确选择“回到 maximal，系统化处理耦合关节约束”。
参考 contracts/robot-articulation.md、contracts/pcg.md、math/robot-articulation.md。

## 用户清单与实现

- [x] 移除 minimal FK/Jacobian/CRBA/曲线 DAT，恢复 maximal 唯一生产路径。
- [x] 保留空接触修复、刚体交叉块 shared 复用及软体/刚体状态并行。
- [x] 关节与接触/惯性共同装配 BSR，保留父子交叉项，消除关节重复拉回。
- [x] 独立约束/驱动/完整算子与 graph、多 world、接触夹持验证。
- [x] 同输入 20×5 RF 完整 Franka 两折耗时与 trial/anchor 误差、运输结果。

不调刚度/材料/容量/迭代数。有限 AL 残差必须报告，不能声称最大坐标硬约束精确满足。
minimal 快照 build/fk-before 及历史 records 保留作诊断参考，不作为运行后备路径。

关节 prepare 在原关节 CTA 内生成 shared Jacobian、权重、响应，128线程分工形成
两端 RHS、对称对角和父子交叉块。删除 joint_contribute init/action 入口及全局
Jacobian/weight 缓存；body 装配按原邻接次序读取这些块，PCG 只读完整 BSR。
父子编号颠倒时缓存全局上三角方向，保持乘积和累加顺序。每 joint/world 的被替换
缓存从169个 float 降为36个 float（676→144字节）；这只是存储量，不是实测 L2 流量。
每 outer 少一次 kernel；不增加全局同步或关节单独求解/投影。

## 验证证据

- `build/maximal-shared-check.log`：fixed/revolute/prismatic/ball，W2，差分 Jacobian 最大误差
  5.213e-11；GPU RHS、对角、交叉、action 与独立 FP64 算子一致。
- `tests/robot/check_joint_operator.py`：实际完整 BSR/RHS 核对，覆盖世界关节、父子编号
  反转、同一 body 对多关节贡献；矩阵最大绝对误差 3.182e-4，RHS 1.490e-3，
  按原量纲与显式容差通过，对称性通过。
- `build/maximal-fused-check.log`：链120帧/reset；W2接触夹持151帧，最大约束误差
  3.760e-8m；浮动基座190帧，最大约束误差1.695e-7m，跨2π驱动通过。
- `build/maximal-operator.log`：97接触跨shared tile的普通/解析刚体算子；空支撑
  eager/graph/reset；MPM耦合对称性与图恢复通过。未改 MPM 数值算法。
- `tests/robot/check_parallel_updates.py`：软体、自由及关节刚体并行更新与串行组合
  逐位相同，graph运行正常。该测试不使用 minimal 的精确闭合阈值；关节精度由
  原夹持/链/浮动场景阈值及下述两折残差验收。
- `build/maximal-final-franka/status.json`：1260帧×3次，全部完成、error=0。
  `build/maximal-final-trajectory-compare.json`：相对于恢复后的融合前 maximal，全部
  1260帧的 positions/poses/controls/joint_states/joint_errors/body_contacts/plane_load
  逐位一致。导出用原子归约的 body_loads/body_forces 最大差7.63e-6。
- `build/maximal-fused-transport.json`：两次运输手坐标漂移分别0.01206m/0.00543m，
  均小于原抓取区域直径0.02616m；最终轨迹与该验证轨迹逐位一致。
- `build/maximal-residual.json`：每物理帧末的 trial 平移分量最大9.616μm、anchor
  9.590μm；对应轴向分量差9.368e-5/9.386e-5（无量纲，不是角度）。这是帧末
  采样，不是全部 outer 的极值。原 GPU 导出全帧约束最大9.596μm。
- `build/maximal-final-build.log`：421 AOT variants 构建通过。
  `build/maximal-final-compiler-free.log`：最终库独立数值核对通过，compiler/Torch
  imports=0，subprocesses=0。`build/maximal-final-parallel.log`：最终并行状态更新
  逐位核对和graph通过。Ruff及git diff --check通过。

## 分项性能与失败实验

同输入、prefix900、单帧×5、Nsight node trace；总和除5，单位ms/帧。

| 关节阶段 | 融合前 maximal | 最终 shared 复用 |
| --- | ---: | ---: |
| prepare | 0.05514 | 0.06245 |
| contribute | 0.06693 | 删除 |
| prepare+contribute | 0.12208 | 0.06245 |
| dual | 0.03903 | 0.03951 |

原始证据 `build/maximal-before-nodes.attribution.json` 和
`build/maximal-shared-nodes.attribution.json`。局部收益约0.060ms/帧，不能等同整帧收益。
初版融合 local Jacobian 再复制 shared 使用184寄存器；最终直接生成shared使用56，
shared752B，local spill0。最终 prepare 比初版约多0.0027ms/帧，换取更低的寄存器
占用；尚未据此声称多 world 吞吐提升。

初版 fused 的 dual 聚合曾显示0.13194ms/帧；逐样本检查发现100次中一次466.985μs，
其余约1.95μs。重测最终 dual 恢复0.03951ms/帧，不能把孤立异常归因于代码退化。
原始异常仍保存在 build/maximal-fused-nodes.sqlite，未从数据中静默剔除。
独立双库 joint microbenchmark 在 graph capture 报错，没有有效性能结论，未采用。

## 完整耗时

RTX4060 Laptop，自动频率，完整1260帧、20 outer×5 inner、RF，GPU graph trace。
数据来自 Nsight graph 时段，不包含准备/导出。此前融合前8.357ms/帧、初版融合
8.526ms/帧；最后带记录重测9.212ms/帧。这些跨时段数据波动明显，不能用它们宣称
整帧加速。相邻无记录基线/最终对照：

| 完整1260帧×3 | 平均ms/帧 | 中位整段折算ms/帧 |
| --- | ---: | ---: |
| 融合前 maximal | 9.1579 | 9.1135 |
| 最终 maximal | 9.12599 | 9.06947 |

证据 `build/maximal-baseline-repeat.timing.json`、
`build/maximal-final-repeat.timing.json`，同输入、都关闭记录、均3次完整成功。
平均差0.032ms/帧（0.35%），小于跨时段波动，不宣称显著整帧加速。

## 范围限制

有限 AL 保持原物理预算，不保证所有关节在任意碰撞/任意机器人上严格闭合。
DAT仍按独立刚体接受，所以必须继续检查accepted-anchor误差；本次Franka通过不
代表G1或更大机构已验证。未解决整体7ms目标，也未测本次L2计数器，不声称达到。

## 2026-10-16 工作区审阅

用户请求 review 暂存区。实际 index 为空，审阅范围为全部33个工作区改动/未跟踪文件；
未暂存、未提交、未修改生产代码。沿用 mathematical-algorithm-development 审阅规则，
本节只记录证据，不修改合同或数学定义。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MAX-REVIEW-1 | P2 | 同owner DAT系数合并是额外数值行为变更，当前合同/数学仍描述旧两pass映射，专项测试未覆盖此分支 | contact/dat_accept.py:132–140；math/dual-state-dat.md 的逐端点映射；check_relative_dat.py 不配置共享owner。以c_a=1,c_b=-1,g=0.05,gamma=0.85为例，共享alpha在旧两轮映射中为0.085，新分支为1 | 提交前把这项与maximal装配整理拆清楚；若保留，明确合同并补共享owner、第三方上限、曲线余项的独立验收；本审阅未发现该合并公式本身导致穿透的证据 | done | 用户要求恢复原规则；已撤销同owner合并并完成回归 |

重新运行完整关节BSR oracle、并行更新、空mesh eager/graph/reset和outer gate，均通过。
outer gate包含混合world、独立多流graph、解析plane、厘米单位。
将并行更新夹具放大为30/33网格、两个world，纯状态转换分别覆盖单block/跨block分工，
与串行组合逐位相同：build/review-parallel-isolate.log。

最初直接放大夹具却保持原capacity=2048/cache=4096的完整物理步失败；当前两个batch
status均为21、diagnostic=[1,0,0]，含容量溢出位。融合前maximal-restored快照同样失败
（build/review-parallel-baseline.log）；不能声称是本次关节融合回归，也不能把这个
扩展场景列为通过。没有进一步定位各容量来源，未扩大参数掩盖失败。

未发现已证实的新矩阵符号/交叉项/绑定/状态融合错误。此结论不等于所有场景已验收；
审阅当时MAX-REVIEW-1仍开放；后续按用户要求撤销该分支并关闭，见下节。

## 2026-10-16 恢复原 DAT 接受规则

用户明确要求恢复。按现有 DAT 合同和数学定义撤销同 owner 系数合并；
仅恢复 accept_pair，不撤销空 mesh 发布修复，不修改关节/BSR/状态融合。

- [x] accept_pair 与 HEAD 原规则逐字一致。
- [x] 重建所有依赖该宏的 AOT 产物并验证 DAT/空接触。
- [x] 完整 Franka 两折回归。

证据：build/dat-restored-build.log（完整421变体构建）；
build/dat-restored-relative-explicit.log（W1/W8、定向舍入、逐pass可行性、单调性、
排列确定性、融合/独立传播一致）；build/dat-restored-empty.log（空mesh eager/graph/reset）。
原check_relative_dat.py在np.asarray(GPU Tensor)处报隐式导出错误；仅在build下临时
副本改成显式.numpy()后执行，未改生产接口或跟踪的测试文件。原失败日志保留于
build/dat-restored-relative.log。

build/dat-restored-franka/status.json：完整1260帧，error=0。
build/dat-restored-trajectory-compare.json：相对于撤销前，位置/姿态/控制/关节状态/
关节误差/接触数/plane_load逐位一致；导出原子归约的body_loads最大差1.526e-5，
body_forces最大差7.63e-6。未重新测性能，不更新已有timing结论。
本次生产修改只恢复accept_pair；空mesh修复、关节融合及BSR优化均保留。
Ruff与git diff --check通过；未暂存、未提交。

## 2026-10-16 清理无用代码

用户授权清理不需要的代码。本轮限定当前maximal路径遗留的重复声明、无用字段、
单层转发和不可达分支；沿用现有组件合同，不改变数值公式、kernel调度或物理参数。

- [x] 合并刚体状态辅助模块，删除无用别名/参数及关节initialize转发。
- [x] 删除不可达dual完成路径与冗余选择器。
- [x] 构建核对保留kernel的IR指纹，验证状态/关节/空接触及完整两折。

删除未跟踪的model/state_update.py，辅助函数归入body_state.py；移除多余operands
包装、Mode/AnchorPose/Target/Motion/Factor别名、未使用threads/soft/dt参数。
删除Joints.initialize单层转发、fused_anchor冗余状态、不可达dual-only调度及两个
生产AOT变体；rigid_kind收敛为with_bodies开关，删除单值生成器和空pass。
保留MPM仍使用的body_coefficient接触分支，不把有效消费者当死代码删除。

冻结阶段测试check_outer_transitions.py同步当前绑定方式，显式导出GPU tensor，
用串行组合验证融合状态；dual-only参考只在测试内编译，不加入生产AOT。

build/maximal-cleanup-kernels.json：421→419变体，删除dual-only两项；其余419项
input_sha256及二进制sha256逐项不变，没有新增kernel。由此确认设备算术、资源和
执行代码未变，不进行无意义的重复性能计时。

build/maximal-cleanup-outer.log：W1/W8状态转换、失败诊断拦截、plane/mesh AL、DAT
准备逐位对照通过；parallel/operator/empty同名前缀日志分别验证并行graph、完整
关节BSR、空mesh eager/graph/reset通过。
build/maximal-cleanup-franka/status.json：1260帧完整成功、error=0。
build/maximal-cleanup-trajectory-compare.json：相对于清理前的位置、姿态、控制、
关节状态/误差、接触数量和plane_load逐位相同。导出原子归约的载荷允许原有末位差异。
Ruff及git diff --check通过。未暂存、未提交；历史证据和对照快照未删除。
