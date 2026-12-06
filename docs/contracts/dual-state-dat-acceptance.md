# 双状态DAT接受

本规范定义普通 DAT 和 Hybrid DAT 如何用当前候选几何推进 anchor。普通标量传播的数学见[双状态 DAT](../math/dual-state-dat.md)。

1. 接收冻结anchor、trial-anchor、原动态半径VT/EE候选及参考几何，输出soft逐顶点系数和rigid整body系数；不修改trial、物理prior、AL、摩擦、材料或候选筛选。
2. 在当轮候选几何生成之前初始化接受系数、活动计数及解析plane上限。每次从零接受量开始；plane上限先参与传播，不能发布后再缩小某个已被其他约束依赖的开启端点。
3. 候选通过原过滤并得到分离几何后，就地计算相对系数和第一pass，缓存系数并收集可能限步的活动候选。VT三组、EE四组跨侧端点条件完整参与；同一候选的端点限制先局部取min，跳过值为1的恒等原子写入。
4. 两类候选几何生成结束后发布候选count，根据 `dat_max_passes` 执行后续传播（见下节）。每pass只读上一pass的开启接受量，闭合端点取全部关联限制的min；每一pass在数学假设下均可行，不要求等到收敛。该轮数是几何接受预算，不增加物理时间步或PCG outer。没有全局标量回溯或旧DAT兜底。
5. 若首次计算证明所有跨侧条件的gamma*g不小于闭合系数之和，则该候选在任何[0,1]接受量下均不限制，无需进入第二pass队列。其余候选完整保留。队列仅本次接受有效；队列排列只影响有限非负数min的执行顺序，输出须逐位确定。
6. soft沿原线段接受，rigid沿原旋转曲线保守接受；一个body的全部proxy共享一个系数，不逐点变形刚体。anchor只发布一次，不覆写trial。原解析plane最终检查为已参与传播的同一上限的幂等交集；后续physical geometry仍在新anchor刷新。

数值规则：

- 先用定向舍入FP32计算方向下界及跨侧投影下界，刚体曲线余项取上界。仅当有限非零法向下，每条条件均证明gamma*投影下界>=闭合上界时，直接缓存这些不限制的保守系数。
- 无法证明不限制时，用定向舍入FP32计算间隙、方向及曲线系数。若参考法向产生负跨侧投影或近零法向，以局部原点FP32最近点重算，再检查分离性。重算仍显著不分离、退化到无效分离法向或法向非有限，锁存status32，禁止发布anchor并报告失败。
- 点与非退化三角面的最近点法向不能通过分离性检查时，尝试朝向点的三角面法向，再执行相同的定向舍入分离性检查；仅在可证明分离时接受，不改变成功通过检查的原路径。
- 初始负投影容差为8e-7乘max(一米对应的模型坐标数值,参与坐标绝对值)，按模型坐标单位计。此容差与FP32位置发布意味着本实现不是严格浮点全网格非相交证书；快速证书不得通过NaN或放宽容差。
- 若原gamma预算已保证的剩余间隙下界(1-gamma)*g不小于8e-7乘同一坐标尺度，则保留原间隙预算；否则从间隙下界扣除该发布舍入余量，再以非负剩余间隙计算预算。首次快速证明和局部原点修复路径使用同一判据与余量。此措施避免反复接近后FP32位置发布把正间隙舍入为零；不改变物理接触厚度、不修复初始相交、不放宽status32的失效检查。
- 传播预算用定向舍入FP32：闭合系数之和向上舍入，gamma*g及非负开启贡献向下舍入累积，除法向下舍入。预算不小于闭合量时上界为1，可跳过除法。相对先前FP64预算，允许量有少量ULP差异，必须通过场景回归，不能声称全轨迹逐位等价。

执行与存储：

- 普通接受统一使用下述变化驱动有限轮传播，不再按顶点规模或1/2轮预算选择旧接受核。只需第一轮时直接发布几何阶段的结果，不分配传播索引。
- 几何准备保持跨候选并行，与独立数学测试共用准备/接受宏。工作区、活动索引及计数纳入batch capture/reset；图内无分配、host读取或CPU同步。不得跨outer复用上一轮系数。

### 变化驱动的有限轮传播

`dat_max_passes` 是单次 DAT 接受的最大传播轮数，包含融合在几何生成中的第一轮，
默认 8，必须为正整数。所有预算使用同一个零起点单调映射：几何生成融合第一轮，
其余轮使用变化驱动传播，不重算几何，不改变物理outer或PCG预算。
标量传播和关节块使用同一个最大传播轮数。

每次接受从本次活动候选建立闭合owner的完整入射索引，不计算连通分量。
缓存候选的owner、系数及各闭合端的bound。第二轮计算并缓存全部bound；随后
只有opening接受量相对上一轮变化的候选才重算bound。某个缓存bound变化时标记
对应owner；该owner从所有入射bound（含未变化的缓存值）及plane cap重新取min。
未标记owner保持结果，所有owner都更新上一轮快照。不能把新bound直接与旧接受
量取min，因为单调传播需要增大允许量。跨块约束完整保留，无分量合并或丢行。

候选固定大小分块，归约按owner并行。每轮候选计算完成之后才能归约并发布下一轮
接受量；依赖同步用kernel边界，无cooperative同步、host回读或动态分配。
无变化行只检查输入标记，不重算系数和bound；无变化owner不遍历入射约束。
固定捕获预算允许剩余kernel空转，不要求CPU提前终止。结果须与相同轮数的原
全局映射逐位一致，不能用数值容差、异步更新或不同传播预算换取提速。

索引与缓存仅本次几何有效；工作区纳入capture/reset；只需一轮时不构建索引。
报告包含索引构建、所有额外launch、归约和发布，不能仅报告bound计算部分。
此路径不是完整LP，也不解决零预算闭环、关节等式或trial/anchor反馈。

### Collision thickness
Mesh vertices carry nonnegative collision half-thickness in model length units,
zero by default. It is fixed rest geometry, separate from contact activation
radius and material coefficients. Each VT/EE cross-side separating constraint
subtracts both endpoint radii. Plane constraints subtract the vertex radius.
The existing motion propagation and rigid curvature bounds use this remaining
clearance. Infeasible starting thickness clearance is not silently repaired.
Search conservatively includes thickness in addition to its activation/motion
extent. Physical force rows use distance minus interpolated collision thickness;
activation radius remains additional clearance. Analytic rigid shape dimensions
already describe their surface, so added mesh radii default to zero there.

## Hybrid DAT

Hybrid DAT starts each frame with the committed anchor and the inertial
trial. It searches for contact candidates before the first dynamics solve.
Anchor updates start after the first dynamics correction.

For ungrouped triangle cloth with self-contact, no moving bodies, and
either no analytic plane or one horizontal plane at zero height, automatic
selection uses eight local passes and point DAT for intermediate updates.
For an articulated mesh, the [joint DAT path](joint-block-dat.md) runs the
joint update alongside the soft vertex acceptance. The last outer iteration
uses a coupled spatial LP. A static mesh supplies collision geometry with
zero prescribed motion.

The final cloth LP defaults to one motion fraction per vertex.
`SolverSettings.cloth_final_lp="component"` enables independent Cartesian
fractions. The final search covers the applicable motion bounds and includes
VT, EE and plane constraints. The plane limit participates before the solve.
Unit and millimetre LP coordinates are supported for mesh Hybrid DAT.
