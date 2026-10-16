# 机器人接触与性能核对

2026-10-16 用户在撤销 ABD 与在线 Morton/LBVH 后提出六项任务。保留当前撤回以及其他既有优化，不提交未经实测的性能结论。采用数学算法开发流程，生产修改先更新对应契约；OBB 只作为独立实验。

## 用户要求与验收

- [x] 核对双夹爪夹取的异常布边动作是否仍存在；用完整轨迹和对应视角，不以 runner 成功代替视觉验收。
- [x] 解释当前 complementarity 的实现和保障边界，核对实际法向、摩擦、AL 与 DAT。
- [ ] 清理剩余 CUDA 专属代码；优先 TileLang 原生接口，检查原子/向量访问与定向舍入语义、生成代码和性能；不可静默去掉 DAT 保守性或 GPU graph 控制。
- [x] 允许 URDF 中无 collision 几何但有合法惯量的运动 link；加入自碰撞及刚体 DAT 开关，验证保存/加载、空几何与混合几何、GPU graph。
- [ ] 核对 G1 运动效率并与 MJWarp 比较；同物理模型/步长/驱动条件，分别测单 world 与批量，高速关节误差、力/力矩精度，说明接触模型差异。已测数据见下，但后续渲染核查发现固定链接合并惯量不等价，严格同模型对照未完成。
- [ ] 独立 OBB 实验，阅读用户提供 DOBB-BVH 论文，测候选、正确性、构建/更新/查询/总成本以及局部性；不直接采纳光线追踪的速度结论。

相关契约：runtime-search、robot-articulation、multi-rigid-body-proposal、contact-storage、motosim-scenes、dual-state-local-pcg、dynamic-radius-dual-local-pcg-experiment。对应 math 文档是公式依据，不由诊断结果改写。

初始证据：BodyModel.validate 和 load_urdf 拒绝无表面动态 link；已有 ContactSettings.self_contact 是整个 mesh 接触总开关，不能冒充按机器人关闭内部碰撞。已有 contact_identity.cuh 包含 uint64 CAS 与 float4 PTX 访问；其余定向舍入、warp 操作和 CUDA graph 控制分布于 Python 设备代码及运行时。

参考：
- DOBB-BVH: https://arxiv.org/html/2506.22849v1
- MJWarp: https://github.com/google-deepmind/mujoco_warp
- 本机已有 mujoco/mujoco_warp/warp，以及 Unitree G1 URDF 与 Menagerie MJCF，可做本机对照。

所有测试产物放在 build/robot-contact-followup/，不覆盖保留视频。

## 进展与证据

- 双夹爪当前 408 帧完整跑通。`gripper/edge-check.json`：第180帧 44–55–66 转角174.097°，54–65–76 转角174.247°，尖折仍在；5–6–7 的316→317帧仅2.079→2.582°，旧37°突跳本次未复现。完整新视频与曲线保存在任务产物中，不覆盖旧视频。视觉审阅尚未全部结束。
- 无几何刚体：GPU graph 10步自由落体 z=0.9625328m，解析半隐式参考0.96253125m；两world、URDF空碰撞关节、保存加载及过滤表检查通过 `tests/robot/check_collision_options.py`。空几何不能使用融合surface更新的非空维度假设，改用已有body状态核；正常非空路径不变。G1 URDF固定关节的零axis被正确忽略（固定关节不使用运动轴）。
- `load_urdf(self_collision=False)` 经 `RobotModel.to_model` 写出实例内部排除对，复用现有过滤机制；`ContactSettings.rigid_dat=False` 关闭涉及刚体的DAT约束，软体之间与软体/平面不变。开关行为的独立几何测试待完成。
- TileLang原生IEEE舍入、位操作、128位全局读写已编译；404个AOT变体通过无编译器运行测试及几何/关节/材料独立oracle。Franka 2fold全1260帧与撤回LBVH后的基线位置/姿态/关节/接触数量逐位一致，汇总载荷差7.63e-6N。没有改变接触本构。
- G1相同29DOF URDF、固定基座、无碰撞、零重力、初速max约2rad/s、dt=1ms、20×10RF：100步后关节平移残差2.9895m，实际失稳。加诊断表面且禁用接触后结果相同，排除本次空几何支持导致。该问题未解决，不能宣称maximal高速可靠。继续更充分内解和独立关节力装配核对。

## 当前 complementarity 的实际边界

接触响应不是严格互补求解器。每次响应计算把法向试值截断为非负：
`fn = max(0, lambda_n + kn * eff)`；这里 `eff` 是当前冻结接触几何与
穿透修正对应的量，不可直接冒充真实非线性表面间隙。切向力投影到半径
`mu * fn` 的 Coulomb 圆盘，因此响应非拉力和摩擦圆盘约束由投影直接满足。
历史力、刚度与AL更新在固定outer预算内推进；没有在提交前检查真实间隙
乘法向力是否为零。因此有限迭代不保证 `g >= 0, lambda_n >= 0,
g * lambda_n = 0` 三者同时精确成立。DAT控制anchor几何接受，既不是
互补残差收敛证明，也不是关节约束收敛证明。关闭rigid_dat还会主动移除
涉及刚体的连续不穿透约束。核对来源：contact_slots.endpoint_response /
response_point、plane_store以及dat_accept；本轮不改变力学定义。

## G1 对照与力核对

同一LAFAN G1 29DOF URDF，固定基座，去除碰撞和关节限位/阻尼；后续核查发现
两个导入器的固定链接合并惯量不等价，不能把同URDF视为同物理模型。
零重力，初始速度为各关节 `speed*sin(i+1)`。两端相同步长1ms。
VertexLab使用174个maximal未知数、20×10RF；MJWarp使用29个广义速度。
CPU MuJoCo作独立参考，MJWarp慢速100步的坐标差约1.22e-7rad。

单次图计时（自动频率，仅局部基准，不是接触场景/稳态吞吐承诺）：

| 条件 | VertexLab ms/物理帧（整个batch） | MJWarp ms/物理帧（整个batch） |
|---|---:|---:|
| 1 world，20步，约2rad/s | 3.306 | 0.586 |
| 8 worlds，串行，20步 | 21.053 | 0.619 |
| 8 worlds，并发stream，20步 | 9.514 | 0.560 |

W1有诊断记录开销，W8没有；两边都无逐步主机驱动，但VertexLab为设备while图、
MJWarp为展开步数的图，不能把差距全部归因于坐标表示。并发只隐藏部分延迟；
当前BSR+PCG仍按独立world解算，不是MJWarp同一个kernel内的大批量调度。

20步慢速运行已产生最大15.35um关节平移误差，坐标对MuJoCo偏差0.01536rad。
100步慢速误差增至2.9895m；约20rad/s时100步平移误差407.53m，物理失败。
关闭RF和inner=80仍失败；给相同惯量补诊断表面并禁用碰撞，轨迹与空几何
完全相同，排除本轮空几何路径。未将“增加迭代可解决”写成结论。

29个G1关节在第20帧姿态、随机历史乘子与非零驱动下，GPU装配对独立FP64
残差/Jacobian：最大力误差0.0024529N，力矩0.00017723Nm，交叉块最大差
0.0017834。既有正反body排列BSR耦合oracle也通过。这只核对装配，不证明
失稳轨迹的真实关节反力可信。可复现脚本及输出：g1_force.py、g1-force/result.json；
场景对照工具为tests/performance/check_g1_mjwarp.py。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-1 | P1 | G1无接触慢速亦会失稳 | g1-slow、g1-surface、g1-no-rf、g1-inner80、g1-fast | 单独定位关节/惯性时间推进稳定性，未授权切换坐标或改物理定义 | open | |
| G1-2 | P1 | 巨大关节漂移仍返回error=0 | g1-fast/result.json | 增加明确的关节接受/失败契约后实现物理失效检测 | open | |

## OBB 首阶段实验

实现位于tests/performance/check_obb_candidates.py，只做独立GPU叶子筛选。
13个离散轴、8个角，加identity；每图元选105个候选中表面积最小的朝向。
不是论文的最大面积子节点启发式/26-DOP传播/硬件ray traversal完整移植。
读取真实GPU查询输入的Q、Delta、曲率包络、margin和retained slack；投影时
保留曲率与padding，所有对照通过独立FP64投影检查，没有错删重叠包络。

| Franka帧 / 类型 | 原AABB候选 | 重新收紧AABB | OBB保留 | 减少 |
|---|---:|---:|---:|---:|
| 30 / VT | 3202 | 3202 | 2333 | 27.14% |
| 30 / EE | 7784 | 7784 | 3219 | 58.65% |
| 300 / VT | 3502 | 3502 | 2045 | 41.60% |
| 300 / EE | 9568 | 9568 | 3510 | 63.32% |

GPU离线图重复测量，OBB准备约0.034–0.044ms，筛选0.0024–0.0041ms/种类；
两个类型合计约0.08ms。重新收紧AABB准备约0.0016ms/种类，朝向选择有明显成本。
额外OBB数据约264KiB（VT+EE，各包含旋转表）；未引入生产分支。
当前实验没有改变树遍历，所以不能报告BVH节点访问、查询加速或完整帧提速。
下一步是否移植完整DOBB层次应由端到端收益决定，而不是候选减少比例决定。
NCU尝试返回ERR_NVGPUCTRPERM，L2流量/硬件寄存器统计未测得；ncu-ee300.csv
保存错误。不使用受profiler干扰的时间覆盖正常计时结果。

## 使用与清理范围

```python
robot = load_urdf(path, self_collision=False)
model = robot.to_model()  # 无collision的运动link仍保留质量、惯量、关节
model.contact.rigid_dat = False  # 在创建Simulation之前设置；默认True
simulation = Simulation([model])
```

空几何与混合几何（空body在前/在后）、双world自由落体、URDF保存加载已测。
DAT开关通过soft-only、mixed pair与W1/W8 plane独立接受量测试。胶囊pair30帧
及graph/reset回归通过。原版Franka默认开关保持轨迹。

设备数值代码的CUDA定向舍入/位操作与float4 PTX已替换为TileLang原生接口。
仅后端保留目前TileLang 0.1.14缺失或上游有问题的四类适配：CAS、masked warp
OR、shared atomicOr、CUDA graph条件；64-bit CAS保留8行头文件aot/atomics.cuh。
common/runtime.cc仍是存储/stream/graph的CUDA后端。不能宣称仓库无CUDA。

最终验证：全部404个AOT变体构建通过，Ruff及diff whitespace检查通过。最终清理后再跑Franka1260帧，位置/姿态/关节状态/接触数仍逐位一致。相同refit运行所有者、旧/新设备库同进程AB/BA/AB三组完整轨迹计时：旧均值8.123292，新8.228394 ms/帧，变化+1.29%。这是当前可复现的小幅退步，不能宣称零性能代价；测量无其他GPU任务，自动频率，原始数据runtime-timing.json。调用列表一致=True，未增加运行阶段。

## 2026-10-16 追问：间隙残力、graph 后端、G1 视频、论文范围

用户要求按 2/3/5/6 回答并继续清理可等价替换的 CUDA 调用。

- [x] 核对超过接触半径后的力更新，不改物理定义。
- [x] 检查当前安装的 TVM/TileLang graph 和剩余 intrinsic 能力。
- [ ] 完全移除 graph/CUDA 专属后端：当前上游缺少等价接口，未完成，不以转移源码位置冒充完成。
- [x] 输出 G1 低速/高速完整 100 步录像；只用已记录独立刚体姿态。
- [x] 明确 OBB 已测叶子筛选与论文完整层次树的区别。

### 正间隙仍有残力

`contact_slots.py` 的历史更新与响应均使用
`depth = rho - dot(n, x)`，`depth < 0` 时 `eff = depth`，
所以冻结接触几何的正间隙 `g = -depth` 对应
`fn = max(0, oldn - kn*g)`。投影消除拉力，但不立刻清除全部正间隙残力；
当 `oldn > kn*g` 时仍有排斥力，摩擦限额 `mu*fn` 也仍非零。
此处不是用吸力缩短距离，也不是严格互补条件的即时实现。
真实曲面距离与冻结几何间隙可能不同，不能用此公式宣称提交后的真实互补已满足。

### CUDA 清理审计结果

核对本机 TileLang 0.1.14 随带 TVM 源码，并查询实际加载的 FFI 注册表：
`runtime.Device_StreamCreate`、`runtime.Device_StreamSync`、
`vm.builtin.cuda_graph.run_or_capture` 均存在。

| 剩余项 | 上游实情 | 本轮处理 |
|---|---|---|
| graph 捕获/回放、条件 WHILE/IF | TVM `src/runtime/vm/cuda/cuda_graph_builtin.cc` 的入口需要 Relax VirtualMachine/closure；捕获前自动执行 warmup。没有条件句柄创建/子图捕获接口，内部本身仍调用 CUDA Graph | 保留现有 GPU 条件图；未迁入 VM，也未新增一个调用 CUDA 的 C++ 壳。上一轮不能声称 graph 已迁移到 TVM |
| shared atomic OR | TileLang `src/tl_templates/cuda/atomic.h:975` 的原生 AtomicOr 对 int32/uint32 的 relaxed 等分支硬编码 global PTX，不能直接作用于 shared；seq_cst 分支虽走 atomic_ref，却加强内存序，不能当作同成本替换 | 保留 shared workaround |
| CAS | 本机 TileLang language/TVM TIR Python 未提供对应的原生 CAS 接口 | 保留单条设备 CAS，uint64 薄包装仍在 |
| masked warp OR | 原生 warp_reduce_bitor 不接受参与线程 mask；DAT 当前按 match_any 得到子组掩码 | 保留 masked reduce，不能改成全 warp |
| 填充/带 pitch 复制、设备全局同步 | TVM 原生张量复制与流同步并不等价于现有 pitched memset/copy 和 device-wide sync | 未以逐行调用、额外 kernel 或单流同步冒充等价清理 |

本轮没有修改求解器/接触生产路径，没有性能变化可宣称。清理工作仍有明确上游接口缺口。

### G1 视频及新发现

复现脚本 `scripts/render_g1_comparison.py`，输出：
`g1-slow/comparison.mp4`、`g1-fast/comparison.mp4`。
每段101帧（初始帧+100步），dt=1ms，30fps，33.3倍慢放，固定镜头。
左侧直接使用 `vertex.npz/poses`；右侧使用已存 MuJoCo CPU 参考关节坐标。
原URDF visual网格仅为离线渲染简化，不反向参与物理，也不以FK覆盖左侧关节漂移。

渲染核查发现固定链接合并后的惯量不等价；此前只检查质量相同是不充分的。
初始 COM 对照的最大差为0.032921884m（右腕）；torso、左腕、右腕存在差异。
按世界坐标比较完整惯量张量，最大分量差分别约
0.001238289、0.000211948、0.000269415 kg m²。
初始COM速度也是由MuJoCo COM Jacobian映射，因此不能再宣称两端初始刚体状态完全物理等价。
已在 `check_g1_mjwarp.model_inputs` 加入COM和完整惯量检查，当前模型会在计时前
明确拒绝；不再生成错误的“严格同模型”性能/精度结论。
参考渲染用link坐标变换而不是不相同的合并COM，避免把导入差异画成额外网格偏移。
已有耗时保留为原始测量，但同模型比较资格撤回；Vertex自身关节平移残差与散开仍是独立成立的失败证据。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-3 | P1 | 同URDF的两个固定链接惯量合并结果不一致，原同模型对照声明不成立 | 已关闭参考端固定link融合；独立汇总质量/质心/惯量与初速检查通过；g1-fixed-slow/fast重跑完成 | 保持已验证等价输入和独立精度参考 | done | y |

Ruff检查通过；ffprobe确认完整101帧。已目视审阅初始/中段/末段，
失稳不是FK或镜头缩放造成。运行同模型校验预期拒绝了不等价输入。

### DOBB-BVH

已阅读 https://arxiv.org/html/2506.22849v1 的方法与实现章节。
论文对已有wide BVH做转换：同一父节点下子节点共用离散旋转、26-DOP代理
自底向上合并、7位旋转编码，并按面积启发式决定保留OBB或AABB。
当前实验是叶子105种朝向枚举+筛选，不包含上述完整层次转换与遍历。
密集VT 3502→2045、EE 9568→3510证明候选缩减，不证明完整树总耗时收益。

## 2026-10-16 修复已确认问题

用户授权“先把能解决的解决了”。延续数学算法开发流程，先修对照输入、再定位生产关节失稳；只对已证明原因修改，不增大迭代预算或改变坐标路线掩盖失败。

- [x] 修复G1等价参考输入并验证全惯量和初始速度。
- [ ] 定位并修复已复现的关节散开，重跑低速/高速及既有场景。
- [ ] 核对剩余CUDA调用，仅在等价接口存在时替换；不降低GPU控制能力。

独立检查：在MuJoCo URDF扩展中设置compiler fusestatic=false，按原URDF的固定连接组汇总各body质量、世界质心及平行轴惯量。全部组的质心与Vertex加载器相符（1e-7m内）；原默认fusion对torso和两腕的结果不同。参考保留固定body不增加关节自由度，采用未融合参考直接模拟，不覆写惯量或增加阻尼。

### 已完成：参考输入与精度口径修复

`check_g1_mjwarp.py` 生成的URDF显式关闭MuJoCo fixed-link fusion。
按原固定连接组汇总质量、世界质心、旋转后的惯量及平行轴项，逐体断言等价。
初始线速度在同一合并质心计算；另外用独立JointModel Jacobian检查
`J*v=0`以及自由关节速度等于参考初速。2rad/s及20rad/s均通过。
G1-3的输入不等价已在对照工具中解决；没有修改生产URDF加载器的正确合并算法。

默认Euler不能当高速精度真值：同一无外力模型0.1s后，1ms Euler动能为初始的
1.373581倍，关节坐标对10us RK4最大差4.818081rad；1ms RK4误差0.001219rad，
100us RK4误差7.55e-8rad。因此基准现在独立输出10倍细分RK4精度参考，
MJWarp仍以原Euler和1ms步长计时，另外核对其与同积分器CPU的差异。
没有把CPU参考计算放入生产图，也没有用参考状态覆盖Vertex轨迹。

### 已完成：G1测试配置中的跨帧发散

相同模型、dt=1ms、20×10RF、100步，单因素诊断：

| k | warmstart | 全程最大平移约束误差 m |
|---|---:|---:|
| 1e5 | 0.95 | 4.646168 |
| 1e5 | 0 | 1.16322e-5 |
| 1e6 | 0.95 | 1.48453e-5 |
| 1e7 | 0.95 | 2.38419e-7 |
| 1e8 | 0.95 | 2.38419e-7 |

这不是只凭试参下结论。初态完整BSR对独立FP64装配的相对差1.21e-7，
最小特征值119.23，交叉块与正定性正确。对线性化约束计算
`S=J*(M/h²)^(-1)*Jᵀ`，145个非零模态，最小特征值2.57518e-8。
每outer精确内解时，一个模态经过N轮后的剩余因子
`a=(1+k*s)^(-N)`。结合位置差分速度和跨帧warmstart w，其误差递推为
`e[t]=a*((2+w)*e[t-1]-(1+2*w)*e[t-2]+w*e[t-3])`。
因此即使内解精确，有限轮AL加跨帧乘子也可能不稳定。

| k | 最大剩余因子 a | 最大跨帧增长倍率 | 不稳定模态数 |
|---|---:|---:|---:|
| 1e5 | 0.949863 | 1.135062 | 9 |
| 1e6 | 0.601387 | 1.043198 | 1 |
| 1e7 | 0.010226 | 0.235074 | 0 |

1e6短录像看起来稳定但线性化仍有增长模态，未选为默认。
G1工具默认k改为1e7，保留0.95 warmstart和20×10RF；仅改变明确的基准数值配置，
未改JointModel通用默认值、物理惯量、关节力律、GPU阶段或迭代预算。
这解决已测G1配置的散架，不构成任意模型/预算都稳定的通用AL算法修复。

### 修复后结果与未解决项

| 条件，0.1s物理时间 | 全程最大平移约束误差 | 末帧关节坐标对细分RK4最大差 | Vertex ms/步 | MJWarp ms/步 |
|---|---:|---:|---:|---:|
| 初速2rad/s，dt1ms，k1e7 | 2.384e-7m | 0.003935rad | 3.198 | 0.831 |
| 初速20rad/s，dt1ms，k1e7 | 1.937e-7m | 2.443945rad | 2.934 | 0.813 |
| 初速20rad/s，dt0.1ms，k1e9，1000步（诊断） | 2.384e-7m | 0.852993rad | 2.535 | 0.938 |

计时均是单次自动频率图计时，不能把差值当作性能优化结果；W1含设备记录。
最后一行增加物理步数、改变dt/k，仅诊断精度，不作为“同成本修复”。
高速k1e7把inner从10增至80后，对旧Euler参考误差4.0188→4.0197rad，
且耗时增至15.26ms；没有采用此预算变更。高速运动精度仍未解决，不归罪于
接触（本场景没有接触），也不能因约束连接残差小而判定动力学已正确。

更新视频在 `g1-fixed-slow/comparison.mp4` 与 `g1-fixed-fast/comparison.mp4`；
右侧现为细分RK4参考，质量、质心、惯量、初始速度已验证。
保留旧视频以便对照，不覆写保留的正式results目录。

- [x] 修复G1等价参考输入并验证全惯量和初始速度。
- [x] 修复已测G1基准配置的散架；低速/高速100步均验证，不增加预算。
- [ ] 通用默认AL稳定性、高速动力学误差和关节残差失败门仍未解决。
- [x] 剩余CUDA等价接口审计完成；当前版本没有新的可直接等价替换项，生产后端本轮未改。

## 2026-10-16 TVM runtime封装

用户明确“用tvm隐藏也行”，授权扩展现有TVM FFI runtime。
- [x] 原生对象管理graph捕获/实例化/回放/销毁和异常生命周期。
- [x] 条件图、填充/复制、设备查询/同步及profiler接口移入原生后端，移除Python cuda-bindings依赖。
- [x] 验证原生存储、跨流、条件循环、错误锁存、多world与Franka轨迹。
只改主机接口所有权，不改GPU内核、预算或阶段顺序。

### TVM封装完成与验证

- `common/runtime.cc` 作为离线构建的TVM FFI扩展，持有graph原生资源。
  返回的TVM Function闭包拥有RAII graph；Python不再负责裸graph/executable销毁。
  begin/end/abort/launch与条件句柄/子图接口保持原捕获顺序。
- pitched memcpy、32位填充/清零、设备属性、设备同步、显存查询及profiler也经TVM FFI。
  1行的带stride FP64视图仍按contiguous处理，避免错误进入32位pitched填充分支。
- Python运行源、测试、示例和脚本已无cuda-bindings导入/调用，pyproject删除直接依赖。
  CMake显式使用CUDA13工具包，静态链接cudart且隐藏静态符号，保留系统driver依赖；
  运行不依赖本机编译器，也没有新增现场JIT。设备intrinsic仍属于AOT编译后端。
- 原有契约及README改为唯一TVM FFI主机路径，未保留旧Python CUDA后备分支。

验证：
1. `cmake --build build/cmake --target runtime_support`成功，manifest同步更新。
2. `check_native_runtime.py`在禁止torch/tilelang/tvm编译器/cuda Python导入与DLPack下通过。
   覆盖原生张量/alias、pitched复制填充、跨流、graph回放、reset、多world；新增
   未捕获graph拒绝回放、条件子图Python异常回滚、CUDA捕获失效后退出及重新捕获。
3. `check_device_run.py --franka .../runtime-franka.json`通过GPU时钟、连续发射、
   容量失败锁存、reset、嵌套outer、跨流、多world/子步及420帧双侧抓取保持。
4. `check_precompiled_library.py build/native/artifacts`通过404个产物的覆盖和独立oracle，
   compiler_imports=0、subprocesses=0。
5. `check_precompiled_simulation.py ... --grids 15 --worlds 2 --group-size 1`通过；
   测试初始化已移到禁止框架导入之后，避免TVM FFI在测试封锁之前探测可选Torch。
6. 完整Franka 2fold 1260帧成功，保存在tvm-runtime-franka。
   与franka-final相比，positions/poses/controls/joint_states/joint_errors/body_contacts/
   plane_load逐位一致；body_loads/body_forces汇总最大差7.6293945e-6N。
   汇总使用原子归约，不把这两个数组宣称逐位一致。原GPU调用清单完全一致，
   没有增加GPU阶段；本轮未重新给出性能提升或零耗时变化承诺。
7. Ruff及git diff --check通过。

- [x] 原生对象管理graph捕获/实例化/回放/销毁和异常生命周期。
- [x] 条件图、填充/复制、设备查询/同步及profiler接口移入原生后端，移除Python cuda-bindings依赖。
- [x] 验证原生存储、跨流、条件循环、错误锁存、多world与Franka轨迹。

这里完成的是用户本轮明确允许的TVM封装，底层仍使用CUDA；不再把上游没有
现成包装当作此目标不能实现的理由。没有修改上轮G1物理算法或OBB实验范围。

## 2026-10-16 优先复用 tilelang.contrib

用户要求“尽量走tilelang.contrib”。范围为已有上游能力的直接复用，保持现有
GPU条件循环、物理计算和离线编译边界；不引入CPU循环或新的运行时编译依赖。
依据契约：precompiled-simulation-library.md；本轮不改数学定义。

- [x] 检查已安装0.1.14的contrib接口：cc/nvcc/nvrtc/hipcc/rocm及工具辅助，
  没有graph捕获或条件节点接口。nvcc.have_cudagraph仅检查工具包版本。
- [x] 原生后端构建复用contrib共享库编译与工具包库目录查询，移除CMake直接编译命令。
- [x] 验证构建、增量构建及禁止编译器/框架导入时的运行回归。

实现：build_runtime.py替代仅写manifest的native_manifest.py，使用
`tilelang.contrib.cc.create_shared/get_cplus_compiler`和
`tilelang.contrib.nvcc.get_cuda_library_dirs`。CMake保留原编译器、CUDA13
版本/头文件发现与依赖关系，传入同一工具包根；构建输出和manifest原子发布。
保持-O2、C++17、静态cudart及隐藏静态符号设置；不改runtime.cc、运行接口、
设备kernel或graph阶段。AOT指纹直接从contrib.cc获取C++编译器。

验证产物位于build/robot-contact-followup/contrib-*：
- configure/build成功；第二次runtime_support构建为“no work to do”。
- readelf确认只保留系统driver、TVM FFI及标准运行库依赖，无动态cudart新增依赖。
- check_native_runtime.py通过，禁止Torch/TileLang/TVM编译器/cuda Python导入
  和DLPack；包含别名、pitched填充/复制、graph异常退出/重捕获与并行world。
- check_device_run.py通过设备时钟、失败锁存、嵌套outer、跨流、多world和
  GPU控制器；Franka完成420帧，error=0、抓取断言通过。
- Ruff、格式检查和git diff --check通过。

本轮只复用构建工具，不声称contrib提供graph管理，也不声称移除了底层CUDA
或带来性能提升；GPU程序未改，未重复跑完整1260帧timing。

## 2026-10-16 清理可直接替换的runtime接口

用户要求“先把能清理的清理，做不到的等我决定”。本轮依据
precompiled-simulation-library.md，仅直接复用现有TVM能力和去除必装诊断依赖，
不修改数学、GPU阶段、原子语义、内存布局或同步范围。

- [x] 常用设备属性直接走TVM；原生后端只补TVM缺失的三项驻留资源属性。
- [x] 显存查询改用TVM，删除自维护cudaMemGetInfo接口。
- [x] NVTX改为可选profiling依赖，验证缺少包元数据时模拟仍可运行。
- [x] 构建并验证属性一致、原生存储/graph/跨流回归和设备控制抓取。

待用户决定的边界：填充/带pitch复制换kernel、CAS/shared OR/子组归约替换、
graph条件控制和PCG驻留调度。当前TVM流同步只同步指定流，不能直接替代
全设备同步；TVM FFI 0.1.12 Python无as_strided/data_ptr入口，现有薄绑定
已经直接使用TVM C++，不是可删除的重复实现。profiler采集开关无已核对的
等价TVM接口，保留在现有后端，不增加新的诊断库或平台分支。

完成：删除vertex.memory_info和旧vertex.device_properties导出。常用属性及
显存查询通过runtime.GetDeviceAttr；vertex.device_residency只查询每SM线程数、
每SM共享内存和单block可选共享内存上限，不改变PCG资源判断。
pyproject不再强制nvidia-nvtx，profiling extra提供原NVTX标记；缺包时trace
不调用标记库，安装时标记功能正常。

证据均位于build/robot-contact-followup/runtime-cleanup-*：
- build成功。before/after JSON的8项设备属性与总显存一致；空闲显存即时查询，
  不缓存且不要求不同进程运行时相等。
- check_native_runtime.py通过，测试中模拟PackageNotFoundError并保持NVTX未加载，
  完成存储/别名、捕获异常恢复、跨流、reset及并行world回归。
  同时禁止Torch、编译器、CUDA Python bindings和DLPack。
- 独立进程验证已安装NVTX时可正常写标记；检查依赖清单中NVIDIA包只在可选项。
- check_device_run.py通过设备控制、嵌套循环、多world、跨流及420帧Franka抓取，
  completed=420、error=0、passed=true。
- Ruff与git diff --check通过。无数值kernel、预算或执行阶段改动，未声称完整
  跨平台已实现，未把其余需要取舍的接口替换为新算法。

## 2026-10-16 用户选择接口清理方案

用户“都听你的”接受表中推荐：1B预编译TileLang存储操作（性能通过再替换）、
2A保留CAS、3B修复/使用正确的TileLang shared原子接口、4A保留warp合并、
5B按完整流依赖改用TVM同步、6A保留动态graph、7A保留PCG驻留、8A保留profiler。
依照precompiled-simulation-library.md，物理定义和迭代预算不变。

- [x] 存储操作独立正确性与性能比较，通过后删除对应原生实现。
- [x] shared OR生成代码/并发正确性/装配性能验证，通过后删除外部调用。
- [x] 审核每个全设备等待调用，使用已有fork/join与最后发射流完成TVM等待。
- [x] 原生运行、多world/跨流、Franka抓取及稀疏/密集性能验收。
基线原生产产物及相关源文件保存在build/robot-contact-followup/portability。


完成实现：
- common/storage_kernels.py 提供11种dtype的有限预编译变体；维度、步长和
  填充值为运行参数。连续填充单独使用线性索引，避免每元素动态除法；跨步
  填充/复制一次launch覆盖整个二维view，不写padding，不分配临时设备存储。
  连续复制仍用TVM；高维非连续view沿用既有降维分派，未改动该接口语义。
- 删除runtime.cc的tensor_fill、tensor_copy_pitched、CUresult错误处理和
  cuda.h依赖，构建不再显式链接-lcuda。TVM FFI薄层仍包含已批准保留的graph、
  驻留属性、诊断同步/profiler等后端功能，不声称完全移除了CUDA。
- assembly/bsr及mpm_bsr的shared位图更新改为T.atomic_or。TileLang0.1.14的
  AtomicOr模板错误地对shared地址发出global指令；AOT CUDA postproc局部修正
  地址空间分派，不改安装包。relaxed shared仍生成ATOMS.OR，原block屏障保留。
  编译参数中版本标记使模板修正使缓存失效。CAS/warp OR/条件graph/PCG不变。
- Simulation批流已经join回调用流；step、capture等待调用流。DeviceRun.result
  等待previous_stream；连续跨流launch仍保留wait_stream。MPM捕获同样仅等待
  已完成子流join的调用流。显式诊断gpu.synchronize仍保持全设备语义。

验证产物均在build/robot-contact-followup/portability：
- full-build.log：426个变体完成（原404+存储22）；runtime-build.log构建成功。
  运行不导入Torch、TileLang/TVM编译器、CUDA Python bindings或DLPack。
- storage-final.log：11种dtype，跨步别名、padding、非整tile尾部、非对齐连续
  地址、1D跨步复制、整数极值、负零/NaN/Inf位模式和graph回放通过。
- atomic-oracle.log：int32/uint32、relaxed/seq_cst、shared/global并发OR通过。
  fixed-atomic-*.sass确认旧调用和T.atomic_or均发出ATOMS.OR，未增加fence。
- native-final/library-final/simulation-final/device-final.log全部通过：原生存储、
  图异常恢复、材料/查询/平面/关节oracle、两world、跨流、设备控制及420帧抓取。
  check_device_run现在全程禁止gpu.synchronize，验证生产依赖不借助全设备等待。
- franka-full完成1260帧，error=0。trajectory-comparison.json：位置、pose、
  控制、关节状态/误差、接触计数和地面载荷与旧完整记录逐位一致；body_loads及
  body_forces诊断最大差7.62939453125e-6，不能声称所有输出逐位相同。
- mpm-device-final.log通过初始化和设备控制/续跑/失败停止；MPM矩阵oracle
  的既存失败另列为open，不修改物理实现或放宽原测试容差。

性能：保持20 outer×5 PCG/RF预算。主机单帧计时明显波动，故最终使用Nsight
--cuda-graph-trace=graph，profile_scenes.py --case franka_cloth --frames 1
--repeats 40；prefix分别为29与299。保存旧runtime源码和原生产二进制隔离复跑，
没有重置工作区。gpu-timing.json及四份gpu-*.sqlite为原始证据。

|场景/操作|旧实现|新实现|结论|
|---|---:|---:|---|
|第30帧graph中位数|3.8616ms|3.6111ms|均值3.8556→3.7509ms；波动明显，不宣称稳定提速|
|第300帧graph中位数|6.4472ms|6.5135ms|均值6.6009→6.6231ms；差异小于样本波动|
|16MiB连续填充|24.224μs|24.065μs|持平|
|32768×26、pitch32填充|43.494μs|8.352μs|避免原生pitched操作开销|
|同布局复制|49.664μs|12.051μs|采用TileLang跨步复制|
|shared OR microkernel|约0.983μs|约0.983–0.985μs|保留原指令及同步语义|

最小操作多约0.05–0.16μs，并非每种尺寸均更快；未观察到明显整帧退化。
拒绝的实现：朴素连续填充包含动态除法，16MiB约53μs；强化内存序的shared OR
约1.4μs且增加指令。两者均未采用。主机计时探针仅保留在build证据目录，正式
性能测试复用已有profile_scenes.py，未新增重复场景计时框架。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|PORT-MPM-01|P2|既有MPM投影装配oracle失败，不能算全部数学回归通过|check_bsr_coupling.py新旧均120/8100项超容差、最大绝对差13；old/new-mpm-matrix.npz的actual/expected/rhs/force四数组分别逐位一致|单独核对该夹具的接触输入和当前装配契约；本轮不改MPM数学或放宽容差|open||

计时口径纠正：用户追问为何从原5/8ms变成3.6/6.5ms。本轮表格使用普通
franka_cloth的第30/300帧重复快照，不能替代此前franka_2fold基准。已核对
build/contact-cleanup/current-cleanup-confirm0-frame144.timing.json中的第144帧
中位5.05602ms，以及runtime-timing-summary.json中的完整2fold平均8.228394ms/帧。
最终答复未交代场景/帧选择差异，容易造成加速误解；撤销任何跨这些口径的提速
暗示。本轮仅支持所测同状态的新旧实现基本持平，未测本轮完整2fold前后耗时。
后续性能基准继续采用用户指定的Franka2fold及一致的采样/计时范围。
