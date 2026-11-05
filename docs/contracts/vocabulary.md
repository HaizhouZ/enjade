# Vocabulary

| term | definition | owner |
| --- | --- | --- |
| baseline | BSR＋PCG、双状态 DAT 与持久 slot 的唯一运行实现 | runtime |
| substep | 一次物理时间推进，包含指定次数的 sweeps | runtime |
| sweep | 完成一轮接触刷新、BSR＋PCG 提议与 dual 更新 | runtime |
| local | 当轮材料/接触装配与 BSR+PCG 提议 | local-only-pcg |
| slot | 拥有完整 self-contact 身份与持久状态的记录 | contact-storage |
| DAT | 基于碰撞 reference 和所选候选集的半空间 displacement truncation | dual-state-dat math |
| animated deformation | 规定目标与当前接受位置之差，按 DAT 原文 §3.7 接受相同截断；目标和实际位置分别保存 | runtime math |
| canonical | 按 primary 分组的权威搜索缓存 | runtime-search |
| physical prior | 本物理子步入口位置，区别于每轮 reference | runtime math |
| length_unit | 模型长度单位 m 或 cm；质量 kg、时间 s 固定 | runtime |
| XTrial | 双状态的物理优化位置；材料、接触力与残差在此求值，DAT不得覆写 | dual-state-local-pcg；用户/MotoSim |
| XFeasible | 双状态的几何anchor，由DAT推进；不用于材料切线装配 | dual-state-local-pcg；用户/MotoSim |
| residual forwarding | 用户提出跨outer继承未解信息；当前实现为未完成搜索方向在当前刚度下的复用，不直接重复累加旧残差 | 用户；residual-forwarding-experiment |
| BodyModel | 质心局部表面、质量与体惯量、模式及初态的刚体模型；表面点不增加独立求解自由度 | body model/runtime |
| BodyState | 刚体的已提交、physical prior、trial、anchor、运动学目标及速度历史 | body model/runtime |
| body proxy vertex | 由刚体姿态生成的碰撞表面点；只拥有几何身份，其求解方向通过所属刚体的Jacobian获得 | body model/runtime |
| JointModel | 两个刚体/世界端点的局部框架、约束类型及驱动输入，无关节限位 | robot-articulation |
| JointState | 关节乘子、坐标/速度、驱动控制、残差及装配块 | robot-articulation |
| ShellMaterial | SI 单位的膜/弯曲材料输入与建模期系数转换，density 为体密度，damping_time 为材料耗散时间 | shell-material-api；MotoSim 字段命名 |
| SceneBuilder | 命名材料、网格资产与物体绑定的构造接口，输出既有 Model | shell-material-api；MotoSim |
| contact reference area | fixed physical area defining the pressure normalization of existing contact coefficients; zero disables area weighting | contact-area |
| MPM Lite | Particle→cell-center→grid resampling with integration only on grid quadrature | Feng et al.2026/user; MPM Lite component |
| dependent collision surface | Material surface whose displacement uses four-corner grid-face interpolation; contact forces use its transpose | MPM FEM/contact |
| dat_group | Vertices sharing one DAT acceptance unknown to preserve their dependent motion | retained DAT |
| collision_vertex_mask | Geometry membership for collision queries; independent of integration-node mass | mesh contact |
| MPMLiquid | Barotropic MPM material with log-volume energy, positive bulk modulus and zero static shear modulus | MPM liquid/bag |
| MPMSand | Experimental zero-cohesion pressure-dependent elastic-predictor/plastic-relaxation material; explicit selection only | MPM sand demo |
| residual gate | Optional outer stop using fresh absolute nonlinear force/torque residuals, AL projection residual and trial-anchor gap in SI units; never the frozen inner-PCG residual | user; dual-state-local-pcg |
| Morton query order | Morton-code execution permutation; used for isolated VT queries without incident tree leaves, not a substitute for actual BVH leaf order | runtime-search |
| Leaf query order | Query execution order matching BVH preorder leaves, with VT assigned to the first incident triangle leaf | NVIDIA Thinking Parallel Part II; runtime-search |
| Unordered EE leaf pair | One traversal result for two distinct edge leaves; the pair filter evaluates both original directed candidate predicates | runtime-search |
| old-normal/new-tangent | Production membrane approximation: old positive normal block and corrected projected tangent-plane block; one law for all consumers | user2026-10-12; membrane-tangent |

不再使用已删除实验的名称标记运行路径。

## Contact identity replacement

| term | definition | source | owner | forbidden aliases |
| --- | --- | --- | --- | --- |
| physical key / 统一接触身份 | 两个静态最近特征编号组成的完整64位身份，负责唯一性、历史和顺序 | 用户完整替代要求 | contact-storage | primitive ID、slot ID 作为第二身份 |
| geometric support / 几何支撑 | 下一次最近特征求值所需的完整几何引用，不建立独立身份索引 | 接触寿命合同 | contact-storage | 兼容身份、历史 fallback |
| slot | 唯一历史记录的存储地址 | 仓库 | contact-storage | 物理身份 |
| active-set 阻尼 | 零力接触曲率对刚体求解增量的惩罚；不添加物理力，不等同速度阻尼或删除历史 | 用户2026-10-18 | contact-storage/plane-contact | 持久化关闭 |
| DAT refinement / DAT细化 | 在既有单调映射上重算变化输入影响的候选，并完整归约受影响owner的有限轮传播 | 用户2026-10-23 | DAT acceptance | 完整LP、连通分量求解 |
| 关节块 DAT / block DAT | 原零起点多轮 DAT 中，一棵关节树联合求解局部接受量，其他标量块仍按原 DAT 取上界；仅交换旧代开启量 | 用户2026-10-24 | joint-block-dat | flatten Jacobi、整体 Newton、consensus ADMM |
| 18-DOP | Convex bound formed by min/max supports along three Cartesian and six face-diagonal axes, hence eighteen signed planes | standard k-DOP terminology; OBB follow-up experiment | runtime-search | OBB (the two bounds are not equivalent) |

### 完整 ABD 状态与求解基底

| term | symbol | definition | source | owner | forbidden aliases |
| --- | --- | --- | --- | --- | --- |
| AffineState | $q=(p,A)$ | 四个三维节点组成的唯一12维物理状态，trial/anchor独立保存 | 用户完整ABD要求及ABD论文 | model |
| 完整12维基底 | $B$ | 三平移、三瞬时转动、六对称形变组成的可逆坐标变换 | 仿射动力学数学定义 | assembly | 六维降维、刚体代理 |
| BodyDirection | $d=B\delta z$ | PCG输出恢复的完整物理仿射增量，供线搜索读取 | 仿射动力学合同 | solver | 旋转代理 |
