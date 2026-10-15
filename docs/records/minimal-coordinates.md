> 2026-10-16：用户选择恢复maximal；本文件仅保留历史实验。当前工作见[maximal耦合关节](maximal-coupled-joints.md)。

# 最小坐标迁移

2026-10-15。用户要求：把当前 maximal coordinate 改成 minimal coordinate。

## 清单

- [x] 用根部自由度和关节自由度作为刚体系统的独立求解未知量。
- [x] 接触、惯性和驱动直接映射到这些未知量，保留统一 BSR+PCG。
- [x] 以 FK 发布 trial/anchor；DAT 沿真实关节运动接受，不能事后投影。
- [x] 删除被替代的关节等式 AL 及其装配，不保留兼容求解分支。
- [x] 验证 Jacobian、完整算子、固定/浮动基座、接触、graph/reset 和 Franka。
- [x] 汇报自由度、性能和未解决限制，不以编译通过代替验收。
- [ ] 消除相对旧快版的性能退化；目前不能宣称性能验收通过。

必须保持之前刚体空接触区间和装配复用修复；不改材料、接触参数或迭代预算。
参考：robot-articulation、pcg、dual-state-dat-acceptance 合同及同名数学文档。

## 当前发现

旧系统给每个 body 分配两个三维节点，关节使用等式 AL；静态 body 也占向量槽位。
独立自由刚体本身只有六个自由度，不是本次减少维数的主要对象。
固定基座 Franka 应有七个 revolute 和两个 prismatic，即九个刚体系统自由度。
不能只对 PCG 输出作关节投影：旧 DAT 允许每个连杆独立接受，会重新破坏关节。

生产路径已接入，Franka 刚体求解维数从 60 降至 9。完整场景通过，性能尚未保住。未提交。

## 已验证

- 独立 FK/Jacobian：绝对误差 2.60e-7 / 1.45e-7；包含无序森林、世界关节、
  fixed/revolute/prismatic/ball 和浮动根。FK 曲线导数与保守界通过采样检查。
- 97 接触完整 BSR/RHS：固定与浮动根（2/7 独立刚体自由度）、软刚耦合、
  同一接触多个刚体角点及解析 witness；包含跨三维块与尾部填充。
- 链 120 帧及 reset、浮动根 190 帧、双 world 夹持 151 帧通过；夹持物保持
  高度 >0.1717m，关节几何残差 <8e-9m。最终 DAT 改动后已重跑通过。
- 无关节 97 接触 ordinary/primitive 算子、空支撑图/reset、RF、outer gate、
  URDF/单位序列化及 436 AOT 变体构建通过。运行检查没有导入 torch/编译器。
- MPM 只适配坐标耦合；矩阵对称、正曲率和 capture 状态恢复通过。

## 场景与未结项

| id | 状态 | 事实与处理 |
| --- | --- | --- |
| M1 | done | 初始旋转坐标分支曾偏 2pi；现在按主值初始化、动态连续累加。 |
| M2 | done | articulation 存储未进入捕获快照；已归入 dual_state 前缀并验证。 |
| M3 | done | 广义块初版按列串行扫描所有接触，34.46ms/帧；已改块内接触并行。 |
| M4 | done | 原固定第二抓取目标对应旧第一折形态，新第一折布角约偏1cm；用现有 second_fold 规划器根据新第一折结果离线重生成第二抓取目标，完整重放通过。旧目标抓空时的7.79ms不算成功场景性能。 |
| M5 | done | 同树接触被旧 DAT 当作两个独立接受量处理，共同运动形成虚假限制；同 owner 系数合并后，专项测试和完整场景通过。 |
| M6 | done | 曾在937/996/1024帧触发候选容量错误。缓存未扩大；按身份支撑次序归约、收紧 FK 路径界及M5修复后，1260帧连续三次无错误。 |
| M7 | open | 最终完整场景平均9.155ms/帧，旧记录8.098ms/帧，约慢13%。自动频率、记录设置与实际接触轨迹存在差异，不能作为严格同状态A/B，也不能据此声称性能已保住。 |

最终结果：`build/minimal-warp-franka/status.json`、
`build/minimal-warp-timing.timing.json`、`build/minimal-fold-transport.json`。
最后一次完整轨迹的两次运输最大手部相对漂移为4.79mm和12.92mm，均小于约26.16mm的抓取片区直径；
每10帧采样的最大关节闭合误差为1.57e-7m。三次完整重放均无求解错误，运输检查针对最后一次导出轨迹。
最终专项回归日志：`build/minimal-final-regressions.log`；436个AOT变体构建通过。

当前边界：闭环关节、动态父体下的规定运动子体不支持；纯规定运动且没有任何求解自由度的场景
仍受PCG非空要求限制。旧JointModel stiffness/warmstart只保留为旧模型序列化元数据，不参与求解。

临时日志和原始数据位于 build/minimal-*。旧快版无关节修复仍保留。

## 2026-10-15 分支遍历优化

用户在核对 MJWarp 根到叶子遍历实现后授权“先做了再说吧”。沿用数学定义和 DAT 接受规则。

- [x] GPU 初始化根到叶子路径；共同祖先采用唯一写入者，禁止并发覆写。
- [x] 验证 FK 分支递推是否可采用；完整回归失败，保留原乘法结合顺序并复用相对变换。
- [x] 路径界沿分支顺序递推，移除逐 body 重算祖先链及二次寻址。
- [x] 验证无序森林、分叉、浮动基座、曲线界、graph/reset 和完整抓取。
- [x] 测量分项资源与耗时、完整场景耗时；无收益或回归则不宣称优化成功。

参考 MJWarp main 的 io.py 路径预处理和 smooth.py::_kinematics_branch。
本地不照搬其主机预处理，拓扑计划在 GPU 初始化一次，多 world 共用。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | high | 根到叶 FK 改变浮点乘法结合顺序，完整场景失败，不能采用 | branch-after-franka 在1027帧、重规划 branch-planned-franka 在947帧报 error=21（容量和PCG诊断标志）；该版本已撤销，顺序敏感根因未查，不把独立数学检查通过视为完整验收 | 保留原乘法顺序；若将来重新提出改变顺序，必须先解决此回归 | open | |
| B2 | medium | 初版测得状态阶段下降，但不足以证明整体收益 | 最终 branch-resource-comparison.json、branch-baseline/reuse-timing.timing.json 已完成相同输入与记录设置对照 | 保留最终复用版，报告小幅整帧收益 | done | |

最终采用：FK 每节相对变换只计算一次，放入 shared，复用原有坐标更新后的
block barrier，保留最终变换乘法顺序。路径界使用设备预建根到叶路径，共同
祖先指定唯一写入者。没有新增每轮 kernel、同步阶段或全局中间数值数组。
初始化 kinematics 额外一次 block barrier；Franka 运行期 shared 增加280字节。
拓扑路径存储为 B×(B+2) 个int32，多world共用，不按world复制。

| 测量 | 修改前 minimal | 最终复用版 |
| --- | ---: | ---: |
| 完整两折平均 ms/帧，1260帧×3 | 8.84937 | 8.73432 |
| 901帧状态 kernel 合计 ms，节点插桩各5次平均 | 0.80606 | 0.58911 |
| 其中 body_motion（含路径界）ms | 0.35474 | 0.27711 |
| 其中 body_anchor ms | 0.21541 | 0.07230 |
| 其中 body_trial（含Jacobian）ms | 0.22195 | 0.22764 |
| 状态kernel最高寄存器数/线程 | 72 | 72 |
| 状态kernel local bytes/线程 | 0 | 0 |

整帧下降0.11505ms（1.30%），自动频率，分项插桩时间不能与整帧直接相加。
这是与本次修改前minimal的对照，不是与旧maximal的同条件对照；M7仍未解决。
最终版与此次重跑基准使用同一个 `build/minimal-fold-input`，没有采用失败实验
重新规划的输入。三次完整运行均通过；最后导出轨迹的 positions、poses、controls、
joint_states、body_contacts、plane_load 逐位相同。导出body_loads/body_forces最大差
7.63e-6，不能称所有导出数组逐位一致。两次运输漂移仍为4.79mm/12.92mm，通过原判据。

最终回归：`build/branch-regressions.log`（37连杆分叉森林、独立FK/Jacobian和曲线界、
同owner DAT、浮动解析接触完整算子、120帧链/reset、190帧浮动根、151帧双world夹持、
MPM耦合/capture）；`build/branch-final-build.log`（436变体）。
完整结果：`build/branch-baseline-franka`、`build/branch-reuse-franka`；
逐位比较：`build/branch-matched-trajectory-compare.json`；运输：
`build/branch-reuse-fold-transport.json`。未测试实际G1模型的场景性能。

## 2026-10-15 独立状态更新并行

用户要求：“软体 刚体 articulated都得并行执行 改”。

- [x] 同一次发射调度软顶点、自由刚体和各独立关节树，不按对象类别串行发射。
- [x] 保留已有 prediction/dual_anchor 融合；把独立刚体任务加入这些阶段，避免拆出软体读写。
- [x] 树内只用 block 同步，下游几何发布沿用 kernel 边界；不新增全局同步。
- [x] 检查混合对象、graph/reset、浮动根、完整两折及资源/性能。

保持 minimal 坐标定义、FK乘法顺序、DAT路径界和接受规则；不调整材料、容量或求解预算。

最终实现：普通状态阶段把每棵独立树、自由刚体任务和软顶点tile放入同一grid，
树任务优先排列；prediction与dual_anchor直接加入这些任务。根列表在GPU初始化，
多world共用。树内依赖使用block同步，没有cooperative全局barrier。只消除独立
对象类别之间的串行阶段；树内父子依赖和更新完成后的表面发布仍有真实依赖。
单次发射允许独立CTA并行调度，不保证具体硬件上每个CTA都有同时驻留空间。

小型无关节场景保留单block更新与表面发布融合，软顶点和刚体分配到不同warp。
初版全部改为多CTA，额外表面发布导致free_flyer平均1.107→1.181ms；此方案没有保留。
最终五次完整重测为1.08320→1.07584ms，未保留该回退。小场景门槛为软顶点向上
对齐32加刚体任务数后，所需线程数能容纳于设备单block限制。

| 测量 | 本轮修改前 | 最终并行版 |
| --- | ---: | ---: |
| Franka两折平均 ms/帧，1260帧×3 | 9.03510 | 8.54083 |
| free_flyer平均 ms/帧，240帧×5 | 1.08320 | 1.07584 |
| 901帧受影响状态阶段合计 ms，节点插桩各5次平均 | 0.81791 | 0.62307 |
| 上述阶段每帧kernel发射数 | 151 | 85 |
| 上述阶段寄存器峰值/线程 | 72 | 90 |
| 上述阶段local bytes/线程 | 0 | 0 |
| 上述阶段shared峰值/block | 512 | 512 |

受影响阶段包括预测、物理刚体状态、关节状态、软体状态及顶点完成；合并后不能
只对比其中某个kernel名字。整帧实测下降5.47%，状态阶段插桩合计下降23.82%。
自动频率未锁定，因此不能把这个幅度视为所有规模的保证；插桩分项不能与整帧相加。
与本轮之前另一轮8.73432ms不同，本表使用本轮重新测量的同输入minimal基准。
仍不是旧maximal的严格对照，M7保持open。

完整Franka输入仍是minimal-fold-input，没有重新规划。三次1260帧均error=0；
最终导出positions、poses、controls、joint_states、body_contacts和plane_load
逐位一致，body_loads/body_forces记录原子归约最大差分别3.81e-6/7.63e-6。
两次运输漂移4.79/12.92mm，通过原判据；采样关节闭合误差1.57e-7m。

验证：新增check_parallel_updates.py对软体+独立自由刚体+关节树四种状态转换，
与原串行组合逐位比较，并检验graph/reset；链、浮动根、双world夹持、空支撑、
outer gate与MPM耦合通过。小场景双world RF自由飞行20帧，刚体形状误差1.86e-8m。
check_rigid原来仍调用已不存在的Tensor.copy，已改测试快照读取后重跑通过。
452个AOT变体构建及禁止torch/编译器导入和启动子进程的运行检查通过。

证据：build/parallel-{franka,before-franka}-timing.timing.json、
build/parallel-small-{before-free,free}-timing.timing.json、
build/{branch-reuse,parallel}-nodes.attribution.json、
build/parallel-trajectory-compare.json、build/parallel-fold-transport.json、
build/parallel-{update,extra,mixed}-check.log、build/parallel-final-regressions.log、
build/parallel-final-build.log、build/parallel-compiler-free-check.log。

### 为什么FK/Jacobian很小，整帧仍未更快

本次仅检查代码和已有profile，不修改算法。Franka输入含1681个布顶点，软体有
5043个标量自由度，刚体60→9只削减全系统约1%的标量维数；不能由刚体维数比例
推导整帧收益。现有profile没有严格同状态maximal对照，不能认定全部差距来自FK。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | medium | FK/Jacobian反复扫描共同祖先，微小任务有串行依赖 | articulation.py::forward_body、body_column；后者对每个body×column扫描祖先，source_column重复构造关节世界坐标系 | 保持浮点结合顺序前提下复用关节frame/axis及拓扑映射；不能直接采用B1失败方案 | open | |
| P2 | high | 广义矩阵块各自遍历刚体顶点的接触索引并重算接触Jacobian | assembly/bsr/articulation.py::body_program，每个(block,peer)执行proxies/contact循环；parallel-nodes第901帧20次合计0.71774ms | 优先评估跨广义块复用接触数据和Jacobian，限制同步与额外流量 | open | |

motion还包括沿祖先计算速度以及分支加速度、曲率、jerk路径界，并非一次普通FK。
第901帧profile中全部PCG为0.77149ms，广义刚体块装配为0.71774ms；两者是当前
实现的插桩绝对成本，不是相对maximal的净新增成本。现有证据支持实现存在重复
工作，不支持把未获得整帧收益简单归咎于minimal数学本身。

## 2026-10-15 FK/Jacobian递推与CRBA

用户要求采用MJWarp/Pinocchio式高效FK/Jacobian，并指出广义装配可用CRBA。
沿用mathematical-algorithm-development工作流，先更新contract，不改变离散能量。

- [x] 根到叶FK，关节世界轴/原点一次计算，消除Jacobian逐列祖先搜索。
- [x] 以CRBA递推替代局部六维能量逐矩阵块扫描；区分跨体接触拉回。
- [x] 保持软体/自由刚体/关节树并行、GPU初始化、多world复用和原有融合。
- [ ] 独立FK/Jacobian与完整BSR验证、完整两折回归、性能和资源对照。

参考官方源：MJWarp smooth.py::_kinematics_branch；Pinocchio v3.4.0
algorithm/jacobian.hxx与crba.hxx。本轮基准保存于build/recursive-before。


### 实现与验收结果

根到叶路径采用局部FP64累积，状态仍为FP32；相对四元数只归一化一次。
关节frame/axis共享，设备初始化的Plan直接定位坐标祖先；并未引入旧算法兼容分支。
局部单刚体接触合入原六维能量，由CRBA形成子树合成量；跨刚体接触保留完整
Jacobian拉回。现有body chunks同时写每chunk跨体标志，使无跨体接触的块跳过
后续索引遍历。没有新增运行kernel或全局同步；拓扑Plan多world共用。

FP32新结合顺序的完整两折失败：仅FK版第1027帧error21，初始CRBA版第939帧
error21。后者定位到DAT cache prefix：总候选262482超过容量262144，差338，
仍有5599空页，不是页分配耗尽。FP64本身也未单独消除失败（第1010帧error5）；
不能宣称FP64独立修复了问题。最终组合通过完整回归，但B1的容量/数值敏感性仍open。
未改容量、材料、DAT裁剪规则、控制输入或迭代预算。

| 测量 | 本轮修改前 | 当前 |
| --- | ---: | ---: |
| 完整两折1260帧×3，平均ms/帧 | 8.63933 | 8.46972 |
| 第901帧body chunks，ms | 0.07092 | 0.12124 |
| 第901帧能量/CRBA，ms | 0.05946 | 0.23675 |
| 第901帧广义矩阵装配，ms | 0.71774 | 0.41036 |
| 第901帧parallel_transition，ms | 0.30089 | 0.50061 |
| 第901帧vertex_complete，ms | 0.28015 | 0.26022 |
| 第901帧predict，ms | 0.01206 | 0.01235 |

整帧同输入、同预算，自动频率，轨迹已因浮点结合顺序改变。分项来自各版本第901帧
恢复后5次节点插桩，不是严格同物理状态的逐kernel微基准，也不能与整帧直接相加。
整帧约1.96%下降不足以证明稳定的大幅提升。三个装配阶段合计只省0.07977ms；
三个状态阶段合计增加0.18008ms。递推减少运算但串行依赖、低并行度和局部FP64
抵消收益；不能把未达标解释成接口兼容开销。局部内存均0，不支持溢出为主要原因；
当前body chunks/CRBA/广义装配寄存器103/96/120，CRBA shared3360 bytes。
未测本次L2字节数，不能宣称L2流量实测下降。

验证通过：37体无序森林3world CRBA完整PSD能量、生产矩阵拉回与虚功；
独立FK/Jacobian及DAT曲线界；软体/自由刚体/关节树并行与串行等价及graph；
120帧关节链/reset、151帧双world夹持、190帧浮动根、MPM耦合/capture；
453个AOT变体及禁止编译器/torch导入、禁止子进程的运行检查。
证据：build/recursive-final-regressions.log、recursive-final-build.log；
recursive-before-timing.timing.json、recursive-final-timing.timing.json；
parallel-nodes.attribution.json、recursive-final-nodes.attribution.json。
完整两折三次通过，结果build/recursive-final-franka；性能目标仍未完成，M7保持open。
P1中的逐列祖先搜索已经消除，但FK延迟未降低；P2的单体项已递推化，跨体项仍有
按广义矩阵块重复遍历，因此不能关闭这两个性能票据。

参考：[MJWarp smooth.py](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/smooth.py)、
[Pinocchio CRBA](https://github.com/stack-of-tasks/pinocchio/blob/v3.4.0/include/pinocchio/algorithm/crba.hxx)。


## 2026-10-15 修正FK性能退化

用户要求“改”：对照同输入、同精度的FK/Jacobian，消除上一轮的状态更新退化。

- [ ] 隔离FK/Jacobian微基准，分别对比精度与调度，不能用整帧代表FK。
- [ ] 用实测更快的实现替换退化路径，不新增兼容分支、kernel或全局同步。
- [ ] 独立数学、DAT、完整两折和资源回归，记录仍未解决问题。

当前代码及AOT快照：build/fk-before；更早FP32基准：build/recursive-before。


隔离微基准（build/fk-exact-micro.json）：64组随机Franka坐标，新FP32 FK+缓存
Jacobian与recursive-before参考的姿态及Jacobian逐位一致。GPU graph每次256次
调用、9组；单world FK 2.524→2.524us，Jacobian 8.548→2.256us，组合
10.764→3.612us。是独立微基准，不是整帧速度。另有同精度根到叶FP32
约3.848us，劣于逐连杆FP32；FP64根到叶约9.684us（build/fk-micro-trim.json）。
额外缓存旋转矩阵没有稳定优势，没有纳入生产。

build/fk-state-compare.json：在相同扰动输入下，begin/trial/motion/anchor/commit
五个状态更新与recursive-before全部输出逐位相同。不能把当前完整场景失败
简单归因于FK。候选全场第1027帧error21，未通过验收；此前CRBA等改变尚未
单独隔离。未放大容量、改变物理或调整输入使其过关。

用户随后指出minimal整体代价过大、DAT不友好，路线待选择。本轮FP32候选
已从生产撤下，源码两文件及AOT manifest恢复到本轮开始的已通过完整回归
版本build/fk-before；微基准工具与证据保留。未声称本轮性能修复完成。
