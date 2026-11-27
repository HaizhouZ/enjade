# MPM Lite through the existing FEM/contact solver

2026-10-06 user explicitly selects the existing FEM/rigid-contact path. This replaces the unimplemented independent collider proposal.

1. Particle unload supplies grid nodal mass/momentum and one-point hexahedral cell volume/stretch. Preserve the eight-node incremental potential; do not replace cells with tetrahedra.
2. Elastic materials use a supplied closed material surface as their collision representation, with no added particle mass or membrane stiffness. Each surface sample uses bilinear displacement interpolation on the nearest Cartesian cell face, with exactly four grid corners. Preserve its initial geometric offset from that face; do not snap the material surface to a voxel boundary. Hold this binding fixed during the physical step. The constructor subdivides the supplied surface until its longest edge is no larger than the grid spacing. The material surface has fixed topology; fracture, liquid breakup and topology change are out of scope.
3. Existing LocalPCG owns the joint solve, native complementarity contact, rigid DOFs and friction. The MPM operator contributes bulk gradient/tangent and eliminates the dependent collision vertices using the interpolation and its transpose. Contact work and cross-body terms must satisfy the same adjoint map. No independent velocity/position projection is added.
4. Existing DAT owns feasible geometry. All nodes and dependent surface vertices of this MPM component share a feasible step fraction, preserving their embedding. This initial conservative common fraction is explicit; independent surface truncation is forbidden. Dynamic body factors remain in the existing joint feasible-acceptance constraints.
5. Load the accepted grid gradient into particle material history; retain accepted contact samples, independent FEM and rigid state. In particle-contact mode, publish the accepted sample as particle position and its displacement over the physical step divided by dt as particle velocity. Check the published position against the transfer domain. Explicit elastic surfaces retain center-based particle velocity and advection. The grid itself resets at the next unload. Failed determinant/contact checks terminate the step; no silent fallback.

The coupled operator, DAT embedding invariant, dynamic reaction/friction and full drop trajectory are required acceptance checks. Existing cloth/FEM scenes without this component must retain their current path and results.

Current interface: one elastic MPM component with supplied closed material surface, or MPMLiquid with dependent particle contact samples; optional independent FEM and existing BodyModel objects. Native articulated joints may be supplied alongside the body list, using body-local IDs. Their constraints, drives and state remain owned by the existing joint component and participate in the same joint solve. Analytic planes and mesh contacts use the shared complementarity path. RF is not exposed by this bridge. All quantities are SI.

An optional independent metre-unit FEM Model contributes its existing mass, materials and pins to the same solve. Its vertices retain independent DAT ownership; only dependent surface rows are eliminated.

A local PCG proposal must also remain in the positive-determinant domain of the hexahedral energy. Before advancing trial state, uniformly scale the joint correction using the sufficient cell bound in the liquid mathematical reference. Scale independent FEM/rigid corrections consistently. This is a constitutive-domain restriction, separate from collision DAT; do not evaluate log(J) at an inverted trial cell or suppress its failure flag.

For MPMLiquid/MPMSand, omitting the material surface selects particle-sampled contact: one dependent vertex per particle and no MPM collision triangles/edges. Existing FEM/rigid surfaces supply the triangle side of contact. Four-corner face interpolation, its adjoint and shared DAT ownership apply to these samples. Publish the accepted samples as particle positions and derive particle velocity from their accepted displacement divided by dt; center-based gradient and material-history loading remain unchanged. This intentionally replaces composite position interpolation; it does not claim equivalence to the original particle advection. Elastic materials still require their explicit closed surface.

Construction-time vertex reordering must preserve collision membership and DAT ownership as geometric identities. Reorder the collision mask with vertices, and remap DAT representative vertex IDs into the new numbering as well as reordering group entries. The original model remains unchanged; representatives must still refer directly to themselves.

## 直接 BSR 接入（2026-10-15 用户授权）

碰撞几何身份与求解编号分离。每物理步 GPU 压紧有质量的网格节点，其后连续放置
独立 FEM 节点与刚体六自由度；依赖表面点和空槽位不拥有求解行。几何仍保留稳定
编号供接触持久化与 DAT 使用。GPU 更新活跃计数、编号映射及 PCG 分工，不回读。

仅有最终 BSR。六面体、独立 FEM 及刚体惯性/关节直接写该矩阵，接触直接用组合
Jacobian 写 JᵀKJ 和 Jᵀf。禁止先装配代理点矩阵再凝聚，禁止添加再扣除辅助惯性。
原接触索引只维护几何 incidence，不生成第二套 BSR 支撑。PCG 保留唯一预编译
BSR 实现；求解后在既有提升边界把网格、FEM、刚体修正映射回几何/状态 ABI。

保留 bulk 梯度与 PSD 切线、接触及预条件数学定义、determinant bound、公共 DAT
分组、迭代预算。所有映射/工作区进入快照，图内不分配、不下载。
验收要求独立 JᵀKJ / Jᵀf / Q1 oracle、动态刚体/关节、FEM pins、依赖表面一致性、
GPU 图生命周期及四个完整 MPM 场景，并对照冻结版本的总时间与装配/求解时间。
普通 FEM/Franka 的装配及 PCG 算法保持原路径，需回归验证。

直接接触装配以一个 CTA 处理一个接触，在 shared 内合并重复的实际节点 Jacobian，
复用接触力/刚度，按唯一上三角块直接原子累加最终 BSR；下三角仅引用转置。
刚体自身块仍由现有刚体归约所有，接触 CTA 不重复写刚体自身力/预条件块。
bulk/FEM/刚体先初始化最终值，接触累加后完成软体预条件逆块。没有中间接触矩阵，
新增接触累加与逆块完成边界需纳入计时。浮点原子归约不承诺逐位确定性，独立 LHS/RHS
及已有按 dt 换算物理增量的 eager/graph 容差必须通过，不能仅用推进无报错验收。

最终装配完成边界可使用已有 BSR 行前缀划分 PCG 的连续工作区，以矩阵块数量平衡
工作与缓存负担，同时限制每 CTA 的标量行上限，不拆开刚体六自由度。不引入第二份
算子、CPU 回读、额外阶段或额外支撑表；该分工只属于 MPM 装配所有者，普通 FEM
分工与求解器不变。必须验证连续覆盖、容量边界、刚体对齐及原有数值容差。

## Native contact complementarity (2026-11-20)

MPM contact uses the shared physical-force FB or minmap law. Before response publication, assembly prepares the contact-free diagonal in the compact grid, independent FEM and rigid solve coordinates. Contact composes each geometric Jacobian with the four-corner embedding and sums coefficients for every repeated solve coordinate before computing normal and tangent compliance. Prescribed coordinates have zero compliance. Plane and mesh contacts use the same mapping, response, assembly and recovery, including rigid reactions and joints. The packed geometric ABI remains unchanged.
