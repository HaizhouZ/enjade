# Vocabulary

|term|definition|owner|
|---|---|---|
|baseline|compact2 双线程 local＋slots＋nonlocal 的唯一保留实现|runtime|
|substep|一次物理时间推进，包含指定次数的 sweeps|runtime|
|sweep|按固定颜色顺序完成一轮 nonlinear GS、逐色 DAT 和原 dual|runtime|
|local|当前色各顶点即时材料/接触装配和 3×3 更新|compact-local|
|slot|拥有完整 self-contact 身份与持久状态的记录|contact-storage|
|DAT|基于碰撞 reference 和所选候选集的半空间 displacement truncation|per-color math|
|animated deformation|规定目标与当前接受位置之差，按 DAT 原文 §3.7 接受相同截断；目标和实际位置分别保存|runtime math|
|canonical|按 primary 分组的权威搜索缓存|runtime-search|
|physical prior|本物理子步入口位置，区别于每轮 reference|runtime math|
|vertex flatten|用户指定的单一全局顶点执行域；顶点、元素和约束显式关联，不含 world 维或由顶点 ID 推导 world 的寻址|flat-vertex-pipeline|

|length_unit|模型长度单位 m 或 cm；质量 kg、时间 s 固定|runtime|

不再使用已删除实验的名称标记运行路径。

|XTrial|双状态实验的物理优化位置；材料、接触力与残差在此求值，DAT不得覆写|dual-state-local-pcg；用户/MotoSim|
|XFeasible|双状态实验的几何anchor，由DAT推进；不用于材料切线装配|dual-state-local-pcg；用户/MotoSim|
|residual forwarding|用户提出跨outer继承未解信息；本独立实验明确实现为未完成搜索方向在当前刚度下的复用，不直接重复累加旧残差|用户；residual-forwarding-experiment|
|BodyModel|质心局部表面、质量与体惯量、模式及初态的刚体模型；表面点不增加独立求解自由度|multi-rigid-body-proposal|
|BodyState|刚体的已提交、physical prior、trial、anchor、运动学目标及速度历史|multi-rigid-body-proposal|
|body proxy vertex|由刚体姿态生成的碰撞表面点；只拥有几何身份，其求解方向通过所属刚体的Jacobian获得|multi-rigid-body-proposal|
|JointModel|两个刚体/世界端点的局部框架、约束类型及驱动输入，无关节限位|robot-articulation|
|JointState|关节AL乘子、坐标prior、已提交坐标/速度及当前线性化状态|robot-articulation|
|ShellMaterial|SI 单位的膜/弯曲材料输入与建模期系数转换，density 为体密度，damping_time 为材料耗散时间|shell-material-api；MotoSim 字段命名|
|SceneBuilder|命名材料、网格资产与物体绑定的构造接口，输出既有 Model|shell-material-api；MotoSim|
|contact reference area|fixed physical area defining the pressure normalization of existing contact coefficients; zero disables area weighting|contact-area|

| MPM Lite | — | Particle→cell-center→grid resampling with integration only on grid quadrature | Feng et al.2026/user | MPM Lite component | MLS-MPM as an alias |

| dependent collision surface | Material surface whose motion is the MPM composite grid interpolation; contact forces use its transpose | MPM FEM/contact |
| dat_group | Vertices sharing one DAT acceptance unknown to preserve their dependent motion | retained DAT |
| collision_vertex_mask | Geometry membership for collision queries; independent of integration-node mass | mesh contact |

| MPMLiquid | Barotropic MPM material with log-volume energy, positive bulk modulus and zero static shear modulus | MPM liquid/bag |

| MPMSand | Experimental zero-cohesion pressure-dependent elastic-predictor/plastic-relaxation material; explicit selection only | MPM sand demo |

| residual gate | Optional outer stop using fresh absolute nonlinear force/torque residuals, AL projection residual and trial-anchor gap in SI units; never the frozen inner-PCG residual | user; dual-state-local-pcg |

| Morton query order | Morton-code execution permutation; used for isolated VT queries without incident tree leaves, not a substitute for actual BVH leaf order | runtime-search |
| Leaf query order | Query execution order matching BVH preorder leaves, with VT assigned to the first incident triangle leaf | NVIDIA Thinking Parallel Part II; runtime-search |
| Unordered EE leaf pair | One traversal result for two distinct edge leaves; the pair filter evaluates both original directed candidate predicates | runtime-search |

| old-normal/new-tangent | Production membrane approximation: old positive normal block and corrected projected tangent-plane block; one law for all consumers | user2026-10-12; membrane-tangent |

## Contact identity replacement

| term | definition | source | owner | forbidden aliases |
| --- | --- | --- | --- | --- |
| physical key / 统一接触身份 | 两个静态最近特征编号组成的完整64位身份，负责唯一性、历史和顺序 | 用户完整替代要求 | contact-storage | primitive ID、slot ID 作为第二身份 |
| geometric support / 几何支撑 | 下一次最近特征求值所需的完整几何引用，不建立独立身份索引 | 接触寿命合同 | contact-storage | 兼容身份、历史 fallback |
| slot | 唯一历史记录的存储地址 | 仓库 | contact-storage | 物理身份 |
