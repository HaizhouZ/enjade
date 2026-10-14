# 多刚体接入提案

状态：2026-10-02用户以“做”授权实现本设计。接入仅适用于显式带body的模型；无body继续遵守现行软体VBD/PCG合同。未通过验证的阶段不得宣称可用。数学约定独立见[广义坐标与刚体DAT](../math/multi-rigid-body-proposal.md)。

## 总流程与范围

目标：多个自由动态刚体、运动学刚体、静态刚体，与现有软体共享接触和双状态求解。每个独立仿真内软体和刚体联合求解；不同仿真继续独立。首版接入双状态PCG+RF，之后才扩展原生VBD；关节连接与驱动由用户随后授权的[机器人关节](robot-articulation.md)扩展；关节限位不实现。

一个物理步：

1. 从已提交软体位置/刚体姿态建立physical prior和惯性目标。建立trial，anchor从上次已提交状态出发；按原约定清RF历史。
2. 接受预测：anchor朝trial推进一次，分别调用软体和刚体的DAT接受接口；两类结果完成后共同发布。
3. 每个outer在anchor刷新碰撞候选、接触几何与稳定身份；仅首outer执行原历史缩放。
4. 在trial计算完整耦合的力、块预条件和矩阵作用，按固定inner预算进行一次联合PCG/RF求解；统一更新trial。
5. 以anchor提供的几何，在trial端点执行原AVBD接触/摩擦AL更新；再做一次共同的DAT接受，更新anchor。
6. 固定outer预算结束，提交anchor及与其一致的速度/旋转惯性历史。trial不跨物理步持久化。失败状态按原world隔离策略拒绝提交，不自动切换求解器。

无刚体输入直接走现有特化，目标是输出逐位一致、没有新增dispatch。模型有刚体才启用新接口。

## 模型与状态所有权

新增BodyModel：稳定body ID、dynamic/kinematic/static模式、质心局部坐标、正质量及有效体惯量、初始姿态、初始速度、表面网格；动态刚体不能通过“把表面顶点质量设为零”隐式模拟。实例共享静态形状，实例状态独立。

BodyState分别拥有physical prior、惯性目标、trial、anchor、已提交姿态及速度历史；姿态用单位四元数表示，迭代增量为平移与世界坐标旋转向量，共6维。质量、惯量只计算一次，不给表面代理顶点重复加惯性。外加力矩接口须与旋转惯性离散一致后开放，不在首版悄悄采用平移公式。

碰撞顶点有稳定全局几何ID及owner：free soft vertex或body-local point。原表面BVH仍读取世界坐标；这些坐标由当前指定状态生成，是几何缓存，不是额外求解自由度。运动学body同样区分规定目标与DAT实际接受姿态，不强行覆写anchor到目标。刚体碰撞面与软体膜/弯曲/体单元分开存放，不能把刚体表面三角形误注册为弹性材料。

可选软体根部硬绑定：被绑定点消除独立自由度，由刚体姿态生成；相关材料/惯性贡献映射回该body。base body质量不包含已在软体粒子惯性中计入的质量，禁止重复计质量或丢弃惯性。首版先用运动学边界完成几何/接触回归，再接动态绑定。

## 接触接口与确定性

保留现有VT/EE/plane、AL法向/摩擦响应、warmstart时机与完整稳定身份。所有primitive ID必须全局唯一，拓扑替换使历史失效。增加body归属只用于自由度映射和同body内部碰撞排除；不同body及软硬之间仍正常检测。初始rest exclusion不得误排除不同body原本靠近的表面。

一个slot继续拥有一个3维接触响应。将其四个角点按求解owner归并，同一body在同一slot最多出现一次；这个归并必须在形成body对角块之前完成，否则会漏掉同body角点间交叉项。plane接触也映射力矩，不能只加质心法向力。

保留目前顶点邻接的增量身份排序；body直接消费已有邻接，不额外建立第二套排序器。每个slot在该body的首个角点处合并全部同body角点，只贡献一次。body按稳定代理顶点ID分为固定区间；每个代理顶点的CSR行由固定线程条带并行消费，按固定归约树合并，初始化时body再按代理顶点顺序合并。action采用[执行布局](solver-layout-design.md)的body-owned CSR、plane和joint消费及块内归并，直接发布，不写代理partial。线程条带和归约树不依赖运行时slot编号或原子执行顺序。2026-10-03用户授权此吞吐优化：允许相对旧串行累加的FP32舍入变化，但不改变矩阵/力公式或新版重复确定性。用户随后明确禁止新增零响应跳过：保留全部CSR行计算，仅改变并行分工。birth/retire沿原连接维护。禁止用浮点atomic_add把全部接触灌入少数body，避免确定性退化和原子热点。旧邻接位置独立于预测临时CSR。

## 联合PCG/RF与数据路径

自由度为3N_soft+6N_dynamic_body。软体材料与body惯性/接触/关节共同装配到当前BSR，统一由burst消费。软硬和刚体间的非对角耦合由同一个接触Jacobian产生，不能先把body冻结再解软体。

保留顶点向量存储，增加紧凑body向量尾段；调用接口提供两个具名span，不把表面代理方向铺成全局3N_collision数组。刚体点方向在接触消费处由6维方向即时计算，结果在寄存器内映射回对应owner。按[local solve](local-only-pcg.md)存储当前稀疏BSR；不另存每接触6×6矩阵。

预条件：软体仍是3×3块，body是完整对称6×6块（包含平移/转动交叉块）。每个outer装配一次，inner内复用；预条件求解采用小Cholesky，不需要EVD。使用正半定接触切线与明确的惯性近似，不能把任意非对称/不定6×6系统交给PCG。

同一个world只有一套alpha/beta/RF标量。软体与body的点积partial进入现有同一归约树；独立body/world任务合批，不按body建立Python循环、单独graph或多套串行PCG。异构world沿既有group规则编译兼容布局；body有效数量显式保存，padding不进入点积、接触或提交。能融合时把body任务放入现有dispatch任务范围；若依赖确实要求新kernel，单独量化，不承诺零launch。

RF保存广义物理方向。首版使用数学文档的未缩放6维坐标，旋转方向统一用世界坐标左乘约定，在每个outer用当前trial姿态重算Jacobian和Ae；不复用旧力矩臂、旧曲率，不累加旧残差。内层冻结所有线性化点；世界间标量保持独立。

## 搜索与DAT接受接口

沿用原逐图元BVH、缓存、候选存储和anchor接触几何。增加rigid运动的曲线覆盖界，而不是新增一套碰撞系统。相同body内部primitive跳过；world间不可产生pair。

刚体不能逐表面顶点各自乘DAT factor；那会破坏刚性。也不能先截断顶点、再做刚体拟合，因为拟合后可能越过已满足的半空间。刚体trial与anchor都必须是合法刚体姿态。

首版保持DAT的分离半空间思路，软体仍按点接受；刚体沿anchor到trial的刚体姿态路径，为整块body求一个共同接受量。不同body可有不同接受量；不是全场统一缩步，也不是在PCG内加projected-CG边界检查。它会牺牲同一body内不同运动分量独立接受的能力，可能有locking，必须实测。

刚体pair的参考分离面须满足所有角点的本侧约束：最近特征的标量几何使用FP64，法向存回FP32后以四角点的FP64支持投影区间放置平面，不能直接使用易受消减误差影响的最近点间插值作为有效性依据。状态、曲线缓存、接触力和联合求解仍为FP32；软软pair保留原算术。支持区间不能分离时不发布正接受量，不把无效平面当成可行约束。

旋转弧不能套用线性顶点factor：broadphase覆盖真实旋转路径，分离平面分配使用路径朝向运动上界；rigid端点按曲线半空间界求接受量。不沿用“端点没朝平面运动就跳过”的dummy判定。最后从接受的刚体姿态生成所有代理点。

这部分需要显式扩展DAT实现，不是只增加6×6块即可完成。现有fast DAT的退化/FP32非认证限制仍存在，设计不宣称获得普遍无穿透保证；本提案新增曲线界的理论前提见数学文档。

## 实施顺序与验收

| 阶段 | 改动范围 | 必须通过 |
|---|---|---|
| 1 | 模型owner/代理表面、运动学与静态body、姿态历史 | 无body逐位回归、刚性距离不变、单位转换、snapshot/reset |
| 2 | body接触归并、6维惯性/矩阵作用/预条件、联合PCG/RF | 显式小矩阵oracle、虚功、对称性、交叉块、作用反作用与力矩 |
| 3 | 曲线候选覆盖、body DAT、动态刚体与软体接触耦合 | 纯平移退化回原界、大旋转薄障碍、边缘旋转、双body同时运动、plane支持 |
| 4 | 全程/吞吐量 | 多物体抓取、堆叠、滑动、斜碰撞，自由落体/自由旋转；1/8world确定性及Nsight |

阶段2离线方程验证不冒充完成动态碰撞。原生VBD后续接入body 6×6块和按求解owner重建颜色；不能直接复用表面顶点颜色以为所有刚体方向都独立。

Nsight分项必须包含：代理姿态更新、BVH/cache、接触与增量邻接、惯性/材料装配、apply、6×6预条件、全体归约、RF、DAT、提交。测Nbody=0/1/8/64及1/8world，分别固定总碰撞面数/总接触数、固定每body复杂度，避免仅靠减少几何量制造吞吐量提升。高接触度单body验证固定分块是否形成瓶颈。现有20×5/10×10延迟目标不自动变成含任意刚体数场景的保证。

## 代码落点

| 现有所有者 | 扩展内容 |
|---|---|
| Model / packing / runtime | body输入、单位、owner映射、姿态及图生命周期 |
| ContactSlots / NonlocalRefresh | body邻接、稳定身份与增量维护，原力律保留 |
| CompactLocalPCG / local RF | body向量span、联合action/预条件/归约；原软体材料核复用 |
| dual-state owner | 两种自由度统一trial/anchor生命周期 |
| retained_dat | 沿原pair/plane流水线增加rigid运动界和body接受发布 |

新增body数学/存储由独立body模块拥有；不复制现有软体求解器或另建PCG运行时。

## 调用边界

`BodyModel`显式接收质心局部points、triangle surface、质量、体惯量、模式及初始pose/速度；四元数顺序为w,x,y,z。`Model.with_bodies`从已有软体模型追加body；`Model.mesh([], bodies=...)`构造纯刚体场景。代理的几何索引位于软体顶点后，碰撞面与材料面分别拥有。保存加载保留body，长度单位转换同时变换局部点、平移、线速度和惯量。

使用同一个`Simulation`和`install_dual_state_local_pcg(..., residual_forwarding=...)`。运动学目标通过`World.set_body_target`设定，由DAT决定接受姿态；`World.body_force`为质心外力，使用当前模型力单位。`World.body_snapshot()`显式导出已提交pose、trial、anchor、线速度及矩阵旋转速率；诊断导出可以同步，求解路径不做主机回读。未安装双状态PCG的body模型禁止推进；安装、reset、替换仍遵循已有重新安装边界。

当前接口不接受软体根部硬绑定；关节输入由[机器人关节](robot-articulation.md)拥有，不允许被隐式近似为代理质量。硬绑定是上文的可选后续能力。body模型暂要求原始顶点顺序；其它排序必须显式支持owner重排后才能启用。

2026-10-09 authorized per-outer plane tangent reuse: body initialization may
publish the six symmetric coefficients of each rigid proxy's plane tangent while
computing its original force/diagonal. Every ordinary/RF action consumes these
coefficients with the original point Jacobian and contraction order. Producers
write all coefficients, including zeros for inactive/no-response planes. Refresh
on every outer; never reuse across AL/trial updates. Storage covers only rigid
proxy vertices and is owned/snapshotted by the rigid runtime. No extra launch,
contact skipping, approximation or change to the plane law. The single-block
resident solver keeps its existing block-local tangent preparation.

## Collision geometry

Production uses native triangle collision for rigid/FEM coupling. The independent
primitive migration has been withdrawn; see [primitive handoff](../records/primitive-handoff.md).
