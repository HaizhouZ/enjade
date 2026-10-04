# MotoSim 常见场景迁移

2026-10-03 用户要求北京时间01:00前迁移常见test，明确包括boxstacking与two gripper grasping。

- [x] 迁移原three_box_stack的几何、质量、初态和物理时长。
- [x] 迁移cloth_gripper_lift的两套三自由度夹爪、原始平布、闭合/抬升时间线。
- [x] 补充free_flyer_robot_drop与two_robot_contact。
- [x] 各场景保存输入、来源哈希、参数差异、轨迹和验收指标；失败不改称成功。

沿用contracts/robot-articulation.md、multi-rigid-body-proposal.md、dual-state-local-pcg.md，不修改生产求解算法。迁移为场景级，不复刻MotoSim求解器。原URDF只有visual，按MotoSim实际用于碰撞的网格显式复制成collision；不改变通用URDF加载规则。不移植关节限位。MotoSim接触阻尼不移植，遵循用户已明确关闭接触阻尼的选择。原壳模型与VertexLab膜/弯曲离散形式不同，记录物理系数映射，不声称材料能量完全等价。

用户追加cloth sandwich / cloth-ground-box，映射原`cloth_between_two_boxes.py`/`box_on_grounded_cloth.py`，共六个case。北京时间00:56完成六个输入CPU检查，409个双夹爪控制点与源函数逐点一致。01:00前代码、资产、来源哈希与入口已就绪，box_stacking40步通过，但其余GPU验证未完成；已向用户明确报告未达验证期限，继续完成运行。

首次双夹爪及sandwich使用16384搜索cache，原生运行时明确报容量溢出，结果无效。这是测试工作区容量，修改runner默认262144并保留旧目录`*-cache16k`、`two_gripper_grasping-initial-mu34`，不改变算法/验收/物理参数。最初双夹爪摩擦误用了算术均值3.4，检查原源码后修为几何均值3.0；初次运行也发生cache溢出，不能用作有效证据。默认无摩擦的two_robot_contact按源SceneBuilder默认0修正，未用原先猜测0.5。所有差异保留，后续只认可正确输入的完整运行。

新增工作仅在tests/motosim与文档，未改生产src。新增入口支持独立保存输入/预算/来源、accepted轨迹、逐帧诊断、物理成功断言和失败后的最后有效状态。迁移验证不构成速度比较；首次编译耗时不报告为单步耗时。

追加验证：缓存扩大后，含布场景继续触发原candidate/contact槽4096上限。将含布三场景contact.capacity也设为262144，覆盖169顶点/272面/428边的VF＋EE组合上界；不缩小搜索半径、不删碰撞对。旧`*-slots4k`保留。三个刚体场景已在原默认完整物理时长通过：堆叠40步、落地240步、双机器人碰撞120步；其视频已生成。所有布场景是原11×11顶点/5cm尺寸，不复用历史5625顶点夹布模型。

核对原生`tile_math.membrane_prepared`及`tile_material_tables`后，修正迁移说明中误写的“StVK”：实际为稳定Neo-Hookean表面能，内部使用lambda+mu与alpha=1+mu/(lambda+mu)。输入采用平面应力Lamé系数映射。修正scenes/README及已保存run.json中的材质名称文本，模型、数值系数和轨迹均未变化。这进一步说明迁移不具有原壳模型的非线性能量等价性。

## 最终迁移与验收状态（北京时间2026-10-03 01:14）

六个场景代码、对应资产、统一runner/suite、来源核对与视频输出均已接入。GPU验证比用户01:00期限晚约14分钟；不得描述为按期全部验收通过。

| 场景 | 有效步数/目标 | 场景及独立轨迹检查 |
|---|---:|---|
| box_stacking | 40/40 | 通过：三块1kg箱体，地面/箱体间隙非负、堆叠高度保持 |
| two_gripper_grasping | 408/408 | 通过：末帧布平均z=65.181mm，四指受载contact数40/11/6/3；normal load=27.434/14.567/23.939/10.364N；最大anchor长度化关节误差0.282121mm；最大边应变0.114823、面积比0.902556～1.122283，无布顶点进入刚体box |
| cloth_sandwich | 35/100 | 未通过：第36步Local PCG diagnostic failure，保留35个有效推进步；此前最大边应变43.423809，面积比0.100017～45.608612，最低z=-5.042667mm |
| cloth_ground_box | 120/120 | 未通过：最低z=-0.206508mm，超过地面允许误差20μm；max edge strain=0.041570，面积比0.973836～1.052964，无布顶点进入箱体 |
| free_flyer_drop | 240/240 | 通过：着地高度与无穿地检查 |
| two_robot_contact | 120/120 | 通过：形成接触、OBB分离与顺序检查 |

共同预算20×5 RF，保留各自源dt。结果总表`results/motosim-migration/summary.json`，每例`model.npz/run.json/trajectory.npz/report.json/audit.json/video.mp4`。sandwich视频明确只有35个有效推进步，不能当作100步完整结果。代码不跳过failed测试或把条件改成仅finite。Ruff、diff check、CPU输入/409点controller对照通过。所有GPU进程已结束，无后台接续任务。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-01 | high | sandwich默认预算下异常大变形并触发PCG失败 | cloth_sandwich/report.json与audit.json，第36步拒绝，最大边应变43.42 | 下一步隔离重箱-软布耦合、残差/切线与DAT接受；不得靠改软参数掩盖 | open | |
| MIG-02 | high | cloth-ground-box出现瞬态穿地 | 原最低z=-0.206508mm；修复后ground-20x5完整120步最低z=+4.503643μm，组合plane GPU检查通过 | 补齐软点plane DAT并融合发布；已验证 | done | y |

这些是移植场景暴露的未解决现象，不已证实为某一算法原因；本任务没有改变生产求解器修复它们。四例pass是移植后的物理检查，不代表原MotoSim收敛比例/CCD TOI统计等价。

## 追加诊断（用户：有DAT为何穿地，PCG失败是否为布参数问题）

- [x] 从保存的原始模型重放，定位首次穿地的anchor接受与DAT factor。
- [x] 捕获sandwich首次PCG异常的outer/stage/数值；确认数值失效，另外隔离更早的冲击大步，未声称完成材料参数敏感性试验。
- [x] 记录可复现证据；本轮不修改生产算法或材料参数。MIG-01/02保持open。

检查dual-state-local-pcg、local-pcg-residual-forwarding、motosim-scenes契约及residual-forwarding-experiment数学。离线轨迹：ground-box第23帧首次布z<0（-0.206508mm）；sandwich第16帧首次布z<0，PCG第36帧拒绝。

### 原模型重放与冻结系统证据

命令（沿用GPU环境配置）：`tests/motosim/diagnose.py cloth_ground_box`、`tests/motosim/diagnose.py cloth_sandwich`、`tests/motosim/diagnose.py cloth_sandwich --frame 11 --probe-displacement 0.02`；随后`PYTHONPATH=src .venv/bin/python tests/motosim/analyze_diagnosis.py`。从保存model.npz重放，三个截取点前一帧与原trajectory最大坐标误差均0；只在目标帧关闭graph插入读数。全局375×375矩阵由冻结状态的原生matrix_action逐基向量探测得到，仅用于诊断，不接入生产求解。

- MIG-02已定位但未修复：`retained_dat/owner.py:advance`只调用mesh DAT和`make_body_plane_dat`。后者起始索引soft_n，软顶点未纳入plane DAT；plane prediction/dual只维护计数/AL状态。第23帧outer20，软顶点24的anchor z=+0.583330460mm，trial z=-0.206507626mm，factor=1，穿地endpoint直接发布。不是原动态半径太小，也不是近似误差20μm以内。
- 第36帧outer2装配首次诊断[1,0,0]；没有进入本轮RF/PCG更新。三个顶点48/58/59的预条件逆均全零，body逆块有限正定。相应三角形87=[48,59,58]，当前形状的FP64叉积面积比0.0325561681；CPU FP32原Gram差`aa*bb-ab*ab`为0。此CPU证据不声称与GPU FMA逐位相同。原GPU算子块最大元素2.8271623e20，RHS最大绝对值2.19659328e8；这是面积分母灾难性消减导致切线爆大的可复现见证，不能解释为正常低刚度参数或单纯迭代数不够。
- 现实现面积使用`sqrt(max(aa*bb-ab*ab,1e-20))`，差为非正时J被置1e-10，再用J作分母。局部inverse3显式余子式/行列式在这种尺度下溢出/消减。仅det>0也不能排除正无穷：三个逆块归零而诊断计数只有1，不应将此计数解释为仅一个坏顶点。
- MIG-01的严重变形早于上述报错，也早于穿地：第10帧最大边长比1.0117866，第11帧上箱撞布后16.043123；首次负z到第16帧才出现。缺失地面DAT不是初始冲击大变形的充分解释。
- 第11帧outer7同一冻结A、RHS比较：A对称误差1.9023e-8，最小特征值0.0419044，最大145674.9714；PCG最大软顶点提议27.98198mm，FP64直接解24.66812mm；RHS范数460.7601，线性残差分别16.90357/4.58e-6，二次模型变化-2.73905/-2.75608。该轮原算子正定，充分线性求解依然给出大步。只能证实大步不是由inexact PCG单独制造；不能把线性下降宣称为非线性/接触收敛。

数据：`results/motosim-migration/diagnosis.json`；两个case的diagnosis/stages.json、failure.npz、operator.npy以及sandwich/diagnosis-frame11。原物理参数、原生产src未改；本轮诊断不代表修复完成。后续需处理数值公式和软地面接受遗漏，冲击阶段的trial/AL非线性大步还需要进一步闭环，不以改软材料掩盖。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-03 | high | 膜面积Gram差灾难性消减，巨大切线使3×3逆失效 | triangle87真实面积比0.032556、FP32差0；GPU块达2.827e20，三个逆块全零 | 用稳定面积及导数表达，验证近共线拉伸三角形和局部逆有限性，保持原材料能量 | open | y；本轮已实现并验证，见末节当前范围 |

## 用户授权修复（2026-10-03）

用户：“先把dat修复；异常拉伸先用调节迭代数处理”。

- [x] 补齐软顶点的解析plane DAT，每次prediction/outer接受都生效，保持trial与AL不变。
- [x] 验证软体单独/软刚混合、不同平面与多world、与已有mesh factor取交集；复跑ground-box全程。
- [x] 保持sandwich原材料、dt及RF不变，仅调outer/inner预算并尝试100步；三个预算均失败，未完成100个有效步，异常拉伸未修复。

按顺序先修DAT、再调预算。MIG-02本轮获授权修复；MIG-03面积数值公式暂不修改；不得用缩短时长或改材料冒充迭代改善。

DAT修复实现：保留rigid plane路径，软plane限制融合进`anchor_accept`；以原reference和本轮D计算半空间预算，复用curve_fraction的线性特例及dat_gamma，与已有Factors取min，再执行原FP32 FMA。无新增搜索/dispatch，不改trial/AL或材料。单位测试覆盖1/8world、无plane/两个plane、纯软体/软刚混合、边界向内/向外和已有mesh接受量，最大endpoint对FP64参考误差2.95e-8；trial和body代理未改变。

ground-box原20×5完整120步通过：全程最低软点z=+4.503643μm（旧-206.508μm），无cloth vertex inside box，max edge strain=0.0312334、面积比0.971978～1.039825。产物`results/motosim-dat-fix/ground-20x5`，含视频。

用户追加：如果迭代数不能解决，则检查布材料参数是否合理，以及哪一部分残差过大。20×5、20×20、80×20均保持原输入，分别在frame35/32/30失败；最大边应变36.34/48.51/51.39，不能称迭代改善。停止继续盲增预算，转为原参数来源/单位核对和撞击帧分项残差诊断。新增诊断只在冻结装配中隔离项，恢复完整原装配后才继续迭代，不修改生产方程。

### 材料映射与分项残差（授权追加诊断）

原MotoSim代码`src/fem/shell_fem.cpp:268`使用L²/(A0+A1)的hinge weight；`src/world/bulk.cu:840`弹性角系数（除统一dt²）为B*weight。各向同性directional_bending_modulus恒为B。VertexLab `tile_math.bending_prepared`角系数为input_bending*L。迁移错误地直接传B，少了L/(A0+A1)，sandwich为199.999986～282.842710倍差异。B=7.111111e-7N·m，native输入本应为N。膜E=8000Pa、厚度1mm、mu=3.2N/m、lambda=2.133333N/m和面密度0.16kg/m²均与源相符。源也是stable Neo-Hookean膜（不是StVK），但切线近似不同。源材料阻尼时间membrane=.002s/bending=.01s，迁移值0也不是等价输入；接触阻尼依用户要求仍0。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-04 | high | 弯曲输入混淆plate modulus与按边长积分的系数，漏网格权重 | material-audit.json，原角系数B L²/(A0+A1)，迁移B L，差200～283倍 | 核对后按边映射；隔离实验不自动修改默认输入 | done | y；本轮已实现并验证，见末节当前范围 |

隔离实验合同`contracts/motosim-bending-mapping-experiment.md`。只改sandwich输入bend=B L/(A0+A1)，保持20×5、dt、膜/质量/接触/RF/阻尼：完整100步无PCG报错，但最大边应变109.93675、面积比0.005911～204.9969，retained_layer失败，因此不是材料映射修正即可解决。结果`sandwich-bending-map-20x5`；默认scenes未改。补全audit对sandwich的原源阈值：最大边应变≤.25、面积比.6～1.5，不能将仅finite称为成功。

冻结项消去测量：`probe_residuals.py`在每个outer的同一trial上暂置膜/弯曲表为0，分别取RHS差，再恢复完整装配。接触从总RHS减材料和精确惯性项得到；另按slot weights直接散射ContactResponse，分解上箱、下箱、自接触。微小弯曲分项受FP32相减噪声限制，不将其10^-4N量级当精确弯曲力。20×5/80×20第11帧重放和测量后位置均与对应完整run逐位一致；力单位N，布分量单独统计，未混用刚体转矩范数。

20×5撞击帧：outer1上箱301.812N、下箱2.660N、自接触0；outer8上箱313.332N、下箱100.999N、自接触2924.266N；outer20接触4486.804N、膜12.6326N、惯性.004768N。80×20 outer80接触11822.081N、膜196.4848N、惯性.008683N，本轮PCG线性残差37.7274N，trial-anchor最大距离172.59mm。增加迭代没有使外层接触残差趋零。自接触是后续主导项，但最初撞击大残差来自上箱；不能将自接触开关直接视为已证明的唯一根因。原场景self_collision=False，当前迁移共享self_contact=True，这是已声明但重要的场景差异。

进一步在更新trial之后、mesh AL之前/之后重装配（只读测量并恢复所有PCG/响应暂存）：20×5 outer4线性残差.30829N，真实新trial RHS=290.852N，mesh AL后581.993N，下轮anchor接触刷新后444.578N。残差的大跳变已发生在AL和anchor刷新之前；AL又将其放大。outer7对应11.3064→2105.552→4207.943N。因此不能只归咎于AL或anchor刷新，也不能把更精确的固定线性系统求解当作非线性接触收敛。测量代码同时校验最终轨迹逐位不变。

最后确认同一批slot在trial更新前后的激活分支变化：outer4有237个原本fn=0的行变为fn>0（不是新broadphase pair），这些新激活行散射到布的力范数290.84443N，对应完整真实RHS290.85245N；原线性残差仅.30829N。outer7新激活236行，贡献2091.8608N，完整RHS2105.5525N；outer8新激活450行，贡献3385.8952N，完整RHS3400.7056N。原`contact_response`仅对active接触赋非零曲率；原固定线性系统没有包含后续跨入受压分支的曲率。这证实主要残差再生源是trial大步跨接触激活分支，而不是候选漏检或PCG线性残差独自降不下去；随后AL累积进一步放大。诊断后轨迹仍逐位一致。并未据此修改全局化/AL/PCG路径。

本轮生产改动仅为软体解析plane DAT遗漏修复；MIG-02关闭，MIG-01/03/04保持open。异常拉伸未修复。所有测试已结束，无后台任务。Ruff与diff check通过。未commit（用户本轮未要求）。

## 237个接触的激活历史追踪（2026-10-03）

用户问切换是首次还是先退出再进入。
- [x] 从第0帧按(kind,left,right)稳定primitive pair身份记录每个outer装配、trial更新后、AL更新后的受压状态，不能用会复用的slot编号代替。
- [x] 对第11帧outer4的237个激活行统计首次/重新激活，报告先前受压时刻与法向是否翻转。
- [x] 校验诊断轨迹与保存轨迹逐位相同；不改生产算法。

追踪结果：237行中225行（94.9367%）曾经受压，随后明确变为零法向力，再在outer4 post_trial激活；12行（5.0633%）为从帧0起所有已评价状态中的首次激活。225行的上次受压全在同一物理帧11的outer1～3；退出原因全部为zero_normal_force，没有candidate_absent。法向与上次受压法向的点积最小0.909313，均高于重置阈值0.5，非翻面伪装的重新激活。

按最后退出阶段：outer1 post_trial 96行；outer2 assembly 7行、post_trial 29行、post_dual 23行；outer3 post_trial 36行、post_dual 34行。例如key=(0,130,55)：outer3 assembly受压→outer3 post_trial为零→outer4 post_trial重新受压，法向点积0.993120。故此前“新激活”只是相对本轮装配状态而言，绝非全为首次碰撞；该次大残差主要伴随已有接触退出/重新进入。

命令：`tests/motosim/trace_activation.py results/motosim-dat-fix/sandwich-20x5`。结果`activation-history.json`保存逐pair身份、上一受压/退出时刻和法向。从第1帧到第11帧，每帧诊断结果与原轨迹逐位一致；只额外计算/读取contact_response并恢复缓存，不改求解。Ruff通过。MIG-01仍open，此追踪不代表修复。

## 激活接触的压入量与力（2026-10-03）

用户问多大的penetration导致大接触力。
- [x] 对第11帧outer4的237行读取trial/anchor的带符号法向间距、接触radius、原AL偏置、kn、lambda_n和最终fn。
- [x] 分开报告每接触力与散射后的布顶点力范数，不把trial的线性化压入量称为anchor实际几何穿透。
- [x] 保持原输入并验证逐位重放。

继续同一trace_activation追踪，逐接触保存ContactData/SlotState和trial/anchor的加权法向间距。237行的rho均0.500000mm，初始深度偏置均0，因此eff=depth=rho−n·Σwq。trial depth中位1.734625mm、P95 4.546269mm、最大5.042466mm；trial法向间距中位−1.234625mm、最小−4.542466mm。这是当前anchor法向/权重下的trial压入，不是重新执行几何narrowphase所得全局穿透深度。对应anchor法向间距均为正，最小+0.973539mm。

kn范围1600～1600.9823N/m（约1.6N/mm），并没有升高几个数量级；旧lambda_n中位0、P95 .034614N、最大.117284N。kn*eff中位2.775914N、最大8.068819N；实际fn中位2.775913N、最大8.068818N。FP64按现存FP32字段重算max(0,lambda_n+kn*eff)，与GPU响应法向分量最大差2.834e-6N。大力主要来自本轮毫米级trial压入，而非旧乘子巨额累积。

237行散射后的布力向量L2=290.84443N，法向部分L2=180.44556N、切向部分L2=181.66603N（范数不可直接相加）。峰值布顶点96上有52个非零权重接触贡献，合力模长207.41874N；237行法向力标量和758.48676N，不是净支持力。这解释290N是多个接触项/多个顶点的合成范数且含摩擦，不能理解为单个接触力。所有11帧重放逐位一致，原237=225再激活+12首次保持不变。数据仍在sandwich-20x5/activation-history.json的逐行及force_depth_statistics/assembled_new_contact_force字段。Ruff和diff check通过。

## 顶点96的52个接触项（2026-10-03）

用户问为什么单顶点有52项。复查既有逐行捕获，不改代码路径：
- [x] 核对图元类型、物体归属、非零权重和稳定ID。
- [x] 检查是否多个图元对退化到同一实际最近特征；区分独立ID和独立几何约束。

这52项仅指outer4新激活的237行中，向顶点96散射非零力的子集，不声称这是该顶点所有候选总数。13个VT、39个EE，全部是布与上箱(body1)，52个primitive pair key不同。但其中28项有完全相同的非零权重支持：布点96与上箱点131的VV（8个VT和20个EE退化而来），其权重精确为±1，其余为零。单行fn范围1.837752828～1.837756267N；28项在顶点96的向量和=(-3.805572,5.457265,-92.526764)N，模长92.765652N（含摩擦）。因此primitive pair身份去重并不等于最近特征去重。

其余22个三点支持、2个四点支持；按非零权重保留6位小数分组，52项得到7组，但这个近似分组不能被当作7条严格相同方程。可确认的28项VV无需权重舍入即相同。多个VT共享角点、多个EE最近点落在共享端点时，当前pair_geometry返回退化权重；slot身份仍是(kind,left,right)，没有按VV/VE实际最近特征归并，也没有针对重复表示分摊单行刚度。slot_contact逐角点累加每一行Response及weight²曲率，故重复项确实叠加。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-05 | high | 不同VT/EE对退化到同一VV仍分别计接触力与刚度 | 顶点96与上箱点131被8VT+20EE共28行表示；这组叠加力模92.76565N | 区分DAT安全候选与物理接触项，检查最近特征规范化/去重和历史归属；先隔离验证，不任意删安全候选 | open | y；本轮已实现并验证，见末节当前范围 |

这是已证实的力放大来源；尚未做消除此重复的轨迹ablation，不宣称它已经完整解释或修复所有接触激活振荡。证据来自sandwich-20x5/activation-history.json。

## Overshoot不收敛的隔离诊断（2026-10-03）

用户明确先不处理重复接触，只查overshoot为何不收敛。
- [x] 在第11帧outer4同一完整系统冻结接触身份、几何与AL，比较实际RF-PCG方向和高精度线性解。
- [x] 沿原方向扫描接受比例，记录真实残差、线性预测和接触激活数，区分方向错误与全步越过当前分支有效范围。
- [x] 结合既有AL前后/下轮刷新证据定位再生环节；保留全部重复项，不更改生产求解。

命令：`tests/motosim/probe_overshoot.py results/motosim-dat-fix/sandwich-20x5`。从model/run重放10帧，第11帧outer4截取原RF-PCG结果，通过原matrix_action逐基向量构造375×375矩阵，仅用于诊断。每个样本恢复同一状态，固定所有slot（包括重复）、接触权重/法向、AL、物理prior，调用原trial更新与原装配评价真实RHS。结束恢复所有缓冲区并继续原帧，最终位置与原trajectory逐位一致。数据为`overshoot-direction-scan.json`和`overshoot-frozen-system.npz`；格式化及Ruff通过。

A对称相对误差4.59088e-9，特征值范围[.0080103174,77649.61876]（混合平移/转动坐标，不能将此裸谱条件数当物理无量纲量）。直接探测的PCG线性布残差.308290350N，与递推.308290681N一致；没有线性递推虚假收敛。起点布RHS=19.679664631N。

| 方向 | 步长比例 | 线性预测布RHS/N | 真实布RHS/N | 相对装配时新增受压行 |
|---|---:|---:|---:|---:|
| 原RF-PCG | .001 | 19.660018 | 19.659932 | 0 |
| 原RF-PCG | .125 | 17.223891 | 17.848686 | 48 |
| 原RF-PCG | .25 | 14.768231 | 26.151026 | 96 |
| 原RF-PCG | .5 | 9.857592 | 74.766617 | 159 |
| 原RF-PCG | 1 | .308290 | 290.852435 | 237 |
| FP64直接解 | 1 | 5.82309e-7 | 239.950721 | 424 |

小步未切分支时预测与实际吻合；全步即使使用FP64精确线性解仍大幅再生真实残差。因此该轮失效不能归为5次PCG不够、RF递推错误或非正定矩阵。原方向上真实广义力与固定方向的内积从起点+.05862993变为alpha=.125时−.00249188，全步为−4.43885651；说明沿原方向的合力投影已经反向而仍接受全步。此处不把该内积宣称为含摩擦/刚体有限转动目标函数的严格能量导数，也不将1/8步的局部改善当作全程修复证明。FP64方向也在alpha=.125变号。

代码链路：`tile_contact_slots.make_slot_response`仅active行给非零接触曲率；`tile_dual_local_pcg.make_dual_state`的trial_step在诊断通过后直接Trial+=D，无非线性接受检查；`DualStateLocalPCG.advance`立即在该trial更新plane/mesh AL，再推进anchor。DAT缩短的是anchor，不会回退trial或本轮AL。结合前述225/237同帧重新激活的历史、outer4在AL前290.852N→AL后581.993N→下轮444.578N、outer7/20继续放大的证据，具体反馈链是：受压行退出→下一轮该行曲率为零→全步重新压入→真实力再生→在未平衡trial上推进AL→下一轮再解另一个活跃集。没有机制保证这些外层全步收敛，增加inner求解精度也不控制此跨分支反馈。

这是保留现有重复集合下对本次失效的定位，不是无重复版本必然失败的证明，也不证明新增步长接受足以修复完整轨迹。MIG-01/03/04/05仍open；本轮没有生产改动、去重或更换AL/DAT/PCG。后续修复建议应针对trial步的跨分支接受和未平衡trial的AL更新时机，先隔离验证，不能以继续盲增PCG预算代替。

## 视频与形变分析（2026-10-03）

用户指出残差误差未必导致异常形变，要求视频和数据分析图。
- [x] 渲染同一20×5轨迹的全部已接受anchor，明确失败帧与慢放；不把trial渲染为提交结果。
- [x] 从保存坐标计算逐帧边长/面积变化，并对第11帧每个outer捕获trial和DAT后anchor形变，与残差对齐。
- [x] 区分观察到的时间关系与因果证明；不更改生产算法/重复接触。

沿用dual-state-local-pcg契约及现有诊断数学口径。probe_residuals仅增加advance_anchor后只读坐标捕获，恢复/逐位重放检查保持；本轮产物直接来自同一model/run，不变材料、预算、dt。

产物：sandwich-20x5/overshoot-anchor-video.mp4（两固定相机、蓝布/棕下箱/紫上箱，0～34已接受帧，35失败未渲染；10倍慢放另在关键帧停顿）；impact-shapes.png（10/11/12帧同相机）；overshoot-analysis.png（逐帧边长与面积、frame11分阶段残差及trial/anchor最大边长比）；shape-by-frame.csv、visual-analysis.json。三角线框与20mm标尺，无位移放大或插值。渲染前模型位置转换为米。

核查：frame10最终anchor最大边长比1.01178665；frame11最大16.04312481、P95=3.24775570、中位1.24897863，面积比.10001674～22.65675038。frame11 outer1 trial/anchor最大边长比1.63071169/1.48026202；outer4为1.48206738/1.36815506；outer5为3.65724152/2.53756676；outer14为14.91961338/10.77064363；outer20为24.01350397/16.04312481。因此形变并非仅存在于未接受trial，也不是每轮残差与变形单调对应。尤其outer4只是已选观测点，异常在outer1已经出现，不能把outer4跨分支当作异常最初起因的证明。要证明因果仍需受控ablation，本轮没有做，也没有声称修复。原frame11重放逐位校验通过；只增加只读坐标捕获。图像已打开检查，视频由ffprobe确认H.264/1440×640。

## Newton AVBD对照（2026-10-03）

用户要求同一cloth sandwich用Newton AVBD分支测试：先与当前相同初始接触刚度，再Newton默认初始刚度。
- [x] 确认本地Newton版本及AVBD开关/初始刚度默认定义，核对软刚体接触支持与材料映射。
- [x] 保持同一几何、质量、dt和时长，运行k0=1600及默认k0两组；除指定初始刚度外两组参数相同，记录不可等价项。
- [x] 保存视频及逐帧形变数据，比较此前VertexLab失败轨迹，不将不同算法迭代数视为等价计算量。

使用mathematical-algorithm-development技能，沿用本记录；本轮是独立对照实验，不修改VertexLab生产路径。检查motosim-scenes及dual-state-local-pcg契约、Newton本地实现定义。

本地路径/home/harper/Apps/newton，Git main基点e6ea232a4a6ff52621a6c28192b6b2f34788a0a7，工作树已有软AVBD及几何修改；本轮未改Newton文件。系统安装包1.3.0不含particle_avbd，故不能误用。来源哈希在两组run.json。实验契约contracts/newton-sandwich-comparison.md；运行tests/motosim/run_newton_sandwich.py，输出results/newton-sandwich/k1600和default，后者不传k-start；仅两个k-start选项不同，实际particle/rigid初值分别1600/1600与100/100。两组beta均1000、20sweeps、100帧、dt=.01、无子步，未采用Newton默认beta10。

原保存布质量/tri_materials/tri_poses/拓扑、body质量/惯量断言通过；弯曲保持相同未修正native系数。粒子-刚体friction按输入映射覆盖平均后mu，保留soft-box1.5/soft-plane.4/self1.5；阻尼0。Newton使用解析box/plane+原生full-surface接触，soft-rigid每物理step生成，自接触每sweep更新，刚体硬接触history开启。与VertexLab逐outer mesh pair/动态DAT/双状态不同，故不是严格只改求解方向的消融。

| 路径 | 完成帧 | 第11帧最大边长比 | 共同0～34帧最大边长比 | 自身全程最大边长比 | 末帧最大边长比 | 布最低z/mm | 布点最深进入箱体/mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| VertexLab20×5RF | 34，第35失败 |16.0431|37.3431|37.3431|37.0144|+.00935|0|
| Newton AVBD1600 |100|1.58943|2.10372|2.10372|1.05531|−.60749|3.83781|
| Newton AVBD默认100 |100|1.000596|1.40409|11.46816|8.91724|−3.85384|4.40892|

Newton1600没有VertexLab同样的持续拉爆，但存在瞬态严重拉伸/穿地/入箱，不能称为正确参考解。Newton100前34帧形变较小，后段亦恶化到11.47倍，且更早已穿地，不能用前期看似平坦作为成功。两组finite执行完整，形变/穿透验收均失败。穿透指标仅为cloth vertex inside analytic boxes，非完备三角形相交检测。MIG原问题仍open，未修复生产算法。

compare_newton_sandwich.py导出逐帧CSV、comparison.json、comparison.png及同相机三列comparison.mp4，视频左列VertexLab在35帧后明显标注停止/末状态保持，不伪造其后帧。第10/11帧额外停顿；Newton均显示全部100帧。图/关键帧已打开检查，ffprobe验证H2641800×580/347帧/11.5667s；Ruff与git diff --check通过。没有性能测量或timing结论。

## 对照结果分化的追加研究（2026-10-03）

用户“研究研究”，延续Newton/VertexLab异常形变诊断。
- [x] 从保存轨迹定位各组首次入箱/穿地/显著拉伸，拆开布与上下箱运动，不能只看布的z。
- [x] 核对Newton DAT实际覆盖对象与AL/位置更新时序；对关键帧增加只读力/刚度/位移观测。
- [x] 给出证据支持的解释及剩余因果缺口，不修改生产算法或去重。

继续使用mathematical-algorithm-development；检查独立newton-sandwich-comparison契约与dual-state-local-pcg契约，原始模型/两组参数和已有记录保持。诊断采样不改变实际求解路径。

只读研究新增tests/motosim/newton_trace.py，通过runner可选--trace在原end_sweep之后读取lambda/k/坐标；begin_contacts之后读取初始匹配与恢复历史；不另算力、不多执行dual。源码路径/输入不变。trace-k1600、trace-default各100帧，trace-start-default14帧检查启动历史；repeat-k1600是不带诊断的100帧复跑。所有轨迹独立保存，未覆盖原结果。Newton各次重放不逐位一致，不能将新trace后期数值冒充原视频对应状态；差异量显式存于sweep-trace.json。

1. 原轨迹event-order.json：k1600下箱首次低于地面20μm是frame2，全程箱底最低−12.32751mm（frame24）；布首次穿地frame22。默认100下箱frame1已穿地，frame6箱顶−.305mm、整个箱体沉到地面下；箱底最低−20.54676mm（frame13）；布首次穿地frame15、拉伸首次超过1.25到frame16。原VertexLab布与两个箱体都未穿地。因此不能把默认100前期平坦解释为更好物理收敛，承载几何已变化。

2. 本地Newton solver_vbd.py:1964的_penetration_free_truncation仅接入model.tri_indices/edge_indices和trimesh_collision_info，网格中只有布，解析box/plane不在其DAT内；body solve无DAT接受。它对软刚、软地、刚地靠接触力处理。step:1764先rigid iteration再particle iteration，particle每个color后:2665 DAT直接写当前particle_q，最后soft_avbd.end_sweep在接受坐标更新AL。VertexLab则global trial先整步接受/更新AL，再DAT更新独立anchor，且body plane和soft plane均受DAT限制。两边约束覆盖与状态点并不等价。

3. 地面接触warmstart丢失得到直接证据：默认100 trace-start-default frame3～13始终有4个下箱-地面接触，却全部matched_ground_rows=0；每帧初始化k=[100]*4、lambda=0，frame2和14才恢复4个匹配。Newton rigid_vbd_kernels.py:2405 init_body_body_contacts_avbd对match_index<0明确冷启动；contact_match.py:309按世界坐标距离/法向匹配，pipeline默认距离阈值.0005m，实际下箱每步移动毫米级。观测已证实匹配失败→历史重置，未通过阈值消融证明世界距离是唯一拒绝原因。

第4帧结束ground lambda_z=33.933N、箱底−5.760mm，而箱重49.05N。第10帧结束lambda_z=60.512N、k约461.48，但第11帧起点再次lambda=0、k=100；刚度和支持力不能正常跨帧累积。所有报告的量是dual后存储乘子，未额外重复施力计算，不能偷换为下一次力评价。用于解释数量级的固定活跃集单自由度AL模型：p=m/dt²=50000N/m，4个接触总刚度Nk分别400/6400，则误差缩减因子p/(p+Nk)，20轮残留约85.27%/8.99%；这是简化模型，不是实测残差拟合，实际有增刚/历史/C0/转动/分支变化。

4. 原来的“1600组不持续拉爆”仅对那一次成立，撤回作为稳定性概括。相同1600配置再次无诊断完整运行：最大边长比31.075、末帧26.044；原运行2.104/1.055。第5帧两者最大坐标差2.794e−9m，到frame11为6.575mm，全程最大321.015mm。带只读trace的1600组为1.666/1.032。默认100原运行11.468/8.917，带trace重跑1.604/1.319。输入/预算/源哈希相同，证明当前运行不具备逐位可复现性且微小差异被强烈放大；未定位首个非确定性kernel，不能武断只归因某个atomic或DAT分支。不同重复不能用来做k0优劣的稳定统计结论。

产物research-findings.json/png：同1600三次最大边长、原两组下箱高度、默认100帧起/帧末ground乘子及匹配数量；已打开图检查。analyze_newton_divergence.py可复现离线分析。Ruff及diff check通过。未修改Newton/VertexLab生产代码，未去重，未做接受策略或参数消融。下一步因果实验需首先固定/对齐下箱支撑及几何可行性，再比较接触历史和trial接受，不能直接将现有跨求解器视频视为PCG/GS单因素实验。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-06 | high | Newton对照没有软刚/地面DAT覆盖，且低k0下地面warmstart连续丢失，承载边界显著改变 | 下箱−20.55mm；frame3～13四行均match失败、k100/lambda0重置；本地源码路径及trace-start-default | 隔离地面承载/匹配保持实验，约束覆盖对齐后再比较求解器；不以穿透换取小形变为成功 | open | |
| MIG-07 | high | Newton同参数运行对微小数值差异极敏感，单次k0结论不稳健 | 无诊断1600两次最大边长比2.10/31.08；frame5差2.8nm、frame11差6.58mm | 定位非确定性首个分叉；后续消融从固定捕获状态比较并记录重复性 | open | |

## 相同DAT支撑下trial接受消融（2026-10-03）

用户“做”授权上一轮建议的受控消融。保留VertexLab原软/刚地面及mesh DAT，使所有分支有同一种非穿透支撑；不再把缺少这些约束的Newton轨迹当作单因素对照，也不把5kg下箱改成固定物体。
- [x] 写独立实验契约：同一frame10完整状态分叉，原整步与受控trial步长；保持材料、接触集合生成/重复、AL频率、RF、DAT、20×5、dt和动态箱体定义。
- [x] 从同一捕获先比较第11帧真实残差与anchor形变；检查测量恢复和基线逐位重放。
- [x] 向后运行至总100帧或显式失败，记录形变、穿透、步长/拒绝和AL前后残差；渲染对比，不以卡住代替成功。
- [x] 区分抑制残差/形变与正确完成物理接触，报告实验局限；不采纳为生产默认。

执行完成：独立契约`contracts/trial-acceptance-ablation.md`；运行`tests/motosim/ablate_trial_acceptance.py results/trial-acceptance-ablation`，离线分析/渲染`tests/motosim/analyze_trial_acceptance.py`。没有更改生产trial接受，也没有固定下箱、去重或更改材料、AL、RF、DAT。原组0～34帧坐标与原sandwich轨迹全部逐位一致；实验后恢复frame10再跑原frame11也逐位一致。确认诊断恢复/分支隔离没有改变控制轨迹。实验run.json按实际完成帧覆盖来源元数据，不继承原run的complete标志。

| 指标 | 原trial全步 | 残差回溯trial |
|---|---:|---:|
| 完成帧 | 34，35数值诊断失败 | 100，无数值失败 |
| frame11最后outer布RHS，AL前/N | 11775.620740 | 1.534403339 |
| frame11最后outer布RHS，AL后/N | 23691.290840 | 1.553481309 |
| frame11最终anchor最大边长比 | 16.043125 | 1.256120 |
| 共同0～34帧最大边长比 | 37.343064 | 2.011190 |
| 自身全程最大边长比 | 37.343064 | 3.027224 |
| 最终最大边长比 | 37.014447 | 2.801008 |
| 全程最小/最大面积比 | .100017 / 137.760638 | .111018 / 2.751028 |
| 布最低z/mm | +.009350 | +10.755522 |
| 下箱最低z/mm | +.000091 | +.278182 |
| 布顶点进入箱体最大深度/mm | 0 | 0 |

回溯1800个outer全部满足固定M merit接受条件；平均alpha=.1572363，最小1/1024，零步0，平均试探4.525次。回溯组上箱质心从z=.08m落到.020624m，最终水平位移约8.21mm；不是把整个场景固定。trial-anchor最大间距全程12.818mm，最终.0754mm（原全程532.703mm）。这些排除了零步停滞/完全冻结的解释，但没有证明接触力完全平衡或动态完全准确；没有采集本实验逐帧支持力，不能据此宣称夹层承载已验收。穿透指标只覆盖保存帧的顶点入解析箱和最低高度，不是连续全图元无相交证明。

结论边界：同一完整捕获、同一DAT/支撑及求解预算，仅改变trial步接受就同时大幅降低残差再生和已提交anchor的灾难性拉伸，支持原全步接受是本例发散的重要原因，而非仅线性PCG迭代不足。回溯仍出现3.03倍边长及严重面积变化，原形变验收明确失败；MIG-01保持open。不能把此结果说成全部由全步接受引起、剩余问题已解决或回溯已经可用于生产。需要平均4.525次试探/装配且含host读回，本实验没有性能结论。

产物`comparison.mp4`同相机两列，左原全步在35失败后保持末帧并明确标记，右回溯完整100帧；10倍慢放、10/11帧额外停顿。`comparison.png`几何指标；`residual-analysis.png`frame11残差/anchor形变、全程trial-anchor差距与接受比例；`comparison.json`/逐帧CSV/`verification.json`保留数值。已打开100帧图和残差图检查；ffprobe确认H2641200×580、347帧、11.5667s。两新增脚本Ruff通过；没有进行无关参数扫描。

## Newton补齐DAT碰撞对与回溯成本（2026-10-03）

用户要求：“给newton添加碰撞对支持看原生avbd/vbd是否爆炸……回溯代价多大”。授权增加本例缺失的DAT覆盖并分别测试两条原生局部求解路径，不改其力/切线/AL公式。
- [x] 写独立契约并接入布—解析箱、布—地、箱—地、箱—箱的接受约束，保留原生布自碰撞DAT；不把穿透换取小形变。
- [x] 用相同输入和预算分别测软AVBD和软VBD，明确Newton刚体部分仍是AVBD；核验形变与几何约束，并记录重复性。
- [x] Nsight量化当前回溯试探/重装配/读回成本，区分实验成本与可能的生产实现，不臆测性能。
- [x] 给视频、数据和限于当前实现/配置的结论；不以单例直接否定整个VBD/AVBD方法。

实施：`contracts/newton-extended-dat-experiment.md`先定义独立实验。Newton源仅添加两个受保护空钩子及四处调用，覆盖刚体预测和每color更新前后；实际截断在实验子类`tests/motosim/newton_extended_dat.py`。保留Newton本地原有改动；本轮增量单独存于`results/newton-extended-dat/newton-hooks.patch`，备份于`results/newton-before-dat-hooks.py`。没有修改原生力、切线、AL或增加VertexLab生产分支。runner新增--soft-solver及--extended-dat，软VBD仍用原生刚体AVBD；VBD自接触使用其原native penalty，不能将其与软AVBD的乘子/增刚说成同一接触算法。

扩展DAT以当前分离轴为半空间，每个cloth triangle对每个解析box做完整SAT，箱—箱也做SAT；全部枚举，无半径遗漏。粒子附加比例只进一步缩短原生DAT基点位移。刚体旋转按最短旋转曲线，用一阶投影+旋转二阶上界限制整个运动区间；刚体每color接受后才原生dual。三项unittest通过：三顶点均在箱外但三角内部穿箱的检出、随机旋转下分离面两侧支撑值恒等式、200个随机旋转/平移候选沿30个路径采样的上界约束验证。仍为诊断CPU实现，非高吞吐实现。

运行所有组100帧，20sweeps、dt=.01，无额外substeps，原121布点/2箱和材料；命令`tests/motosim/run_newton_sandwich.py results/newton-extended-dat/<case> --extended-dat`加--soft-solver vbd及/或--k-start1600。1600两条路径各独立重复一次；另跑原生软VBD1600无扩展DAT对照及扩展软AVBD1600只读力诊断。结果：

| 软局部求解 | k0 | 全程最大边长比 | 最终最大边长比 | 面积比范围 | cloth-triangle/box最小SAT间隙/m |
|---|---:|---:|---:|---:|---:|
| AVBD+扩展DAT |1600|1.160563|1.031551|.770535～1.268536|3.20189e-6|
| VBD+扩展DAT |1600|1.019442|1.000426|.984362～1.016715|4.83162e-4|
| AVBD+扩展DAT |100|1.053376|1.019332|.940656～1.063813|9.55537e-6|
| VBD+扩展DAT |100|1.000713|1.000071|.999595～1.000795|2.77463e-4|

四组均finite、原边长/面积阈值通过、cloth/box均不穿地、箱—箱SAT间隙非负；原生布自DAT保留，未另证布自相交完备性。1600重复AVBD最大边长比1.144786、末帧1.025272；VBD1.016316/1.001449。仍非逐位确定性，但这些重复均没有灾难性形变；不声称任意输入必然稳定。无扩展原生软VBD1600此次最大1.422717/末1.002662，下箱最低−.557873mm，不能代替扩展组几何约束对照。主四组上箱质心均从.08m落到约.0185m，无粒子零比例拒绝；刚体在贴地时存在零比例截断，不宣称无locking。

更重要的物理局限：扩展AVBD1600只读trace的第100帧下箱底z=0，ground存储lambda_z仅.0488776N，下箱重49.05N；上箱对cloth的存储lambda净z为−9.86978N，上箱重仅.0981N。这里是原dual后存储乘子，不额外装配真实力。这说明几何支持包含DAT截断，不能用无爆炸/有限结果冒充完整力平衡，也不能把该运行作为已收敛groundtruth。该trace文件的replay差异字段沿用脚本与原无扩展Newton参考比较，**不是同扩展配置的重复性指标**。

因此本轮没有复现“补齐碰撞对后原生局部AVBD/VBD也拉爆”。不能据此认定普遍AVBD/VBD缺陷，也不能反过来认证完全物理正确；此前VertexLabtrial全步发散和本例缺少约束的Newton原轨迹仍是不同问题。MIG-01/06/07保持open。

Nsight：`nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -o results/trial-acceptance-profile ... tests/motosim/ablate_trial_acceptance.py results/trial-acceptance-profile-data --end-frame 11 --profile`。同一个frame10完整捕获分别跑native graph、native eager、诊断full、诊断backtrack及full replay；编译在capture前，未并行其他GPU工作。原整步第11帧仍逐位一致。SQLite/CUDA相关ID关联NVTX装配区间由`analyze_trial_profile.py`计算；不是手动计时。

| 单帧20×5，同121布点/2箱、容量262144 | Nsight整帧wall/ms | GPU kernel累计/ms |
|---|---:|---:|
| 原生产graph，无诊断 |261.086|258.881|
| 原生产eager，无诊断 |260.504|257.932|
| full+全部只读诊断 |410.334|313.580|
| 回溯+全部只读诊断 |527.590|393.585|
| full诊断重放 |395.586|311.101|

回溯相对原生产本次约2.02倍总耗时；对带同类诊断full为额外117.256ms。第11帧试探93次（4.65/outer），另20次AL后只读装配，共113次，GPU装配累计173.618ms，约1.536ms/次；40次诊断full装配60.387ms。试探装配约142.9ms是按平均单次计算的估算，不是独立计时区间。全100帧前述平均4.525次/outer仍成立。回溯device-to-device拷贝累计3.999GB/34.265ms；D2H仅.396MB/.358ms，但386个带readback标签的CPU区间累计353.170ms包含等待已有GPU工作，不能与GPU累计相加。原生产D2D仅3288B；因此保存/恢复整容量缓冲为实验附加流量。profile/full和backtrack轨迹/接触数在frame11内开始分化，117ms差值不是只含纯回溯操作的固定场景微基准。这个超大容量诊断sandwich绝非此前优化抓取场景，不能外推其绝对性能。未进行生产优化/性能承诺。

视频`results/newton-extended-dat/comparison.mp4`四格全部100帧；用逐像素深度缓冲避免薄布与大箱面按三角平均深度排序造成假遮挡。`comparison.png/json`及逐帧CSV保存形变/几何数据；Nsight报告、SQLite、分项JSON保存原始证据。Ruff通过；相关几何unittest通过。没有commit。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-08 | high | 扩展DAT虽抑制爆炸但几何支撑不能代替AL力平衡验证 | AVBD扩展trace frame100地面lambda_z .04888N vs下箱49.05N，仍贴地；上箱cloth净lambda约9.87N vs自重.0981N | 单独核对接受点真实RHS、截断提供的隐含反力及刚体方向locking，不能用无爆炸作为groundtruth | open | |
| MIG-09 | high | 本场景整步未达到用户5ms目标 | 同输入W1 Nsight steady改前132.909ms，当前15.142/15.593ms；DAT搜索/缓存/几何仍5.103ms | 继续压缩完整非local和local成本，不能减少预算或省略接触 | open | y |

## 261ms异常性能追查（2026-10-03）

用户指出121布点场景261ms不合理；继续按mathematical-algorithm-development检查现有Nsight证据，不以诊断容量配置替代正常性能结论。
- [x] 将无诊断native eager帧的CUDA kernel关联至最内层NVTX，定位主要成本和实际launch规模。
- [x] 核对容量、真实接触计数及源码循环边界；必要时只做容量消融，保持物理/算法不变，检查overflow与轨迹差异。
- [x] 给出有证据的原因，修正之前回溯代价的适用范围。

已完成证据定位，不做容量盲改。`attribute_native_profile.py`将原Nsight native_uncaptured的CUDA runtime correlation关联最内层NVTX，输出`results/trial-acceptance-native-stages.json`。该帧wall260.504ms、kernel累计257.932ms，主要为body/chunks_action89.572ms(100次，每次grid=2、block=32)、软local_pcg/action44.720ms(80次)+rf_action11.092ms(20次)、order_contacts26.750ms(20次)、body/chunks_init13.744ms、soft assembly11.740ms。矩阵乘合计145.384ms，是首要瓶颈，不能只归因262144预留容量。

只读`probe_contact_workload.py`重放原frame10，再每outer原装配后读CSR/ContactResponse。frame11最终坐标与原轨迹逐位一致。每outer真实live slots10644～12910，CSR incidences42576～51640，soft最大degree944，刚体角点最大degree792。outer4 live10808但ContactResponse的两个矩阵系数非零仅21行；其余行仍进入contact_action和body_chunks_action的逐行计算。此处live为几何保留接触，不等于受压非零力接触；不是把262144预留槽全部当成live测量。

源码确证：body_runtime按每32个代理顶点建chunk，每箱8点→每箱仅1warp，两箱总2warp且每warp仅8lane访问有效顶点；tile_body_local.py逐顶点T.serial(hi-lo)，每关联行先算杠杆/归属、接触K和四端点方向，未在K系数均0时跳过整个action。soft contact_action也先遍历四端点再乘response零系数；每点只有两个part。tile_contact_order.py对每点新生行做串行插入排序，最坏二次复杂度，接触变动时成本显著。两箱体的稀疏表面代理导致计算集中到少量线程，不能从137几何顶点数推断低实际接触工作量。重复对问题仍按用户此前范围保留，未趁本轮删除。

结论：261ms是真实当前实现开销，不是PCG或回溯算法必需的成本；此前仅强调容量解释不足，应撤回该归因。需要改善刚体按接触行分担的并行度、零响应行的apply跳过和高degree增量排序；仅缩容量不能处理这些按实际degree循环的主要开销。本轮只做定位，未修改生产算法或声称已加速，仍不以该配置推算合理生产回溯倍数。两诊断脚本Ruff和diff check通过。

## 刚体接触吞吐优化（2026-10-03）

用户“处理。刚体应该几乎0开销”授权优化上述生产计算路径，保留物理/接触/AL/DAT/RF预算。
- [x] 刚体按CSR接触行分工，固定归约顺序，消除每角点单线程长串行；按用户追加要求，保留零响应行计算，不新增跳过。
- [x] 保留完整身份增量排序语义，消除高degree新生接触的二次插入排序。
- [x] 显式小矩阵、同一冻结状态operator一致性、确定性及1/8world相关回归。
- [x] 同一frame10状态Nsight比较，报告刚体绝对成本与全帧成本，未达目标不得称近零。

先更新multi-rigid-body-proposal/contact-storage/local-only-pcg合同的执行所有权；数学B^T K B、力/曲率、同body角点归并和物理更新保持不变。允许固定归约树改变FP32舍入，但同一新版重复必须确定。

用户追加“就不应该跳过零响应！为什么会有零响应？”：已撤掉本轮soft/body新增零系数跳过，恢复全部CSR行消费。尚未定稿的1.34ms测量包含该跳过，不能当最终性能；必须重测仅并行版本。代码现有make_slot_response在anchor提供几何、trial计算深度，fn=max(0,lambda_n+k*eff)，active=dot(fc,n)>0，inactive的两个矩阵系数为零；几何slot保留并不代表当前trial上受压。该既有接触分支本轮不修改。继续用户原性能任务，只保留并行/排序改变。

零响应原因补充：原源码隔离副本重放原第11帧，最终位置逐位匹配原trajectory，诊断见`results/trial-acceptance-zero-response.json`。首outer11658个live slot中411非零，11247零；11242在trial上depth<0，5个depth>=0但eff=depth-initial_depth后不激活；零组刚度kn=0的数量为0。20outer零响应合计214721个slot-observation，214681个depth<0，40个depth>=0；用同式float64重算未发现argument>1e-5而GPU系数零的情况（不认证临界舍入）。仅199个零响应观测属于anchor depth>=0而trial depth<0，不是大量零行都由trial卸载造成。模型radius=.0005m、margin=.01m；首outer零组depth中位−.0065413m，说明主要是保留的未受压近邻。历史乘子存在但卸载到零的观测8269个。几何槽保留与力律是否受压是不同判定，未改变任何接触集合或力律。

并行排序实现中发现第一半work按新CSR跨度复用会覆盖其他block尚未读完的旧survivor跨度；修复为独立stage_survivors kernel先完整搬到原整数CSR，再kernel边界后复用work。无新数组。1/8world capacity512及1world capacity2048的6次birth/retire/复用/空集合/预测clobber转换、每次3次graph重放全部与CPU身份排序一致。编译器要求动态循环长度显式scalar，已处理。曾试的heap排序更慢，已删除；仅保留最终协作归并及原大网格调度。

最终无零跳过W1 Nsight `results/contact-opt-final.nsys-rep/sqlite`：相同frame10输入，eager169.823363ms，graph134.419398ms，graph_repeat134.135622ms。body/chunks_action 100次1.632497ms，chunks_init20次.369643ms，reduce_action .234786ms，reduce_init .141572ms；四项共2.378498ms，约118.9us/outer。stage_survivors1.089242ms+order_contacts_parallel1.003639ms（均20次）。旧eager对应chunks_action89.572ms、chunks_init13.744ms、order_contacts26.750ms。完整帧改变归约树后trajectory可分化，因此全帧比较是相同起点而非每outer完全相同工作量；补充冻结action性能对照后再定论。

最终冻结第一outer与原版本operator比较：RHS maxabs.00012207/relativeL2 9.58e-8；soft inverse完全相同；body inverse maxabs1.1176e-8/relative4.82e-7；action maxabs.125/relative2.62e-7，大绝对数值下使用相对误差，不把.125隐去。最终新版graph重放逐位一致且finite。显式小矩阵/虚功body check_operator通过，force最大误差1.17e-7、action3.556e-4、解1.278e-8、惯性能量梯度1.282e-6。全帧形变未修复，MIG-01/06/07/08保持open。

补充同一冻结状态Nsight，消除后续非线性轨迹不同的影响：`contact-opt-original-frozen.json`与`contact-opt-final-frozen.json`都在同一个frame10恢复后、第一次装配处停住，用相同seed=932方向连续apply10次。旧body/chunks_action11.982037ms，新.175908ms；包含body/reduce_action后分别12.002486ms与.198852ms，即一次完整body action约1200.25us→19.89us（约60.4倍）。这组没有零跳过，也没有利用不同的后续接触工作量。原版同driver重测graph259.536569/256.377072ms，新134.419398/134.135622ms；eager原298.422894ms、新169.823363ms。全帧仍不够快，且这不是通用刚体近零开销的证明。

最终回归：`check_collision.py --soft --frames60`在W1/W8均通过真实软硬/刚刚接触、box分离/地面检查及完整graph重放逐位确定性；W8各相同实例也逐位一致。W1 minrigidgap=.000376138m，W8=.000492767m；峰值body contacts均111、soft分别80/72。W1与W8布局本身的FP32调度不同，不要求两种布局之间逐位相同。排序转换测试和显式body operator测试通过，Ruff及git diff --check通过，未commit。

性能目标仍有限制：刚体local action已经约19.9us/次（冻结输入），完整帧仍134ms；body DAT累计13.188ms，且软体action/RF占68.391ms，不能宣称“刚体全链路近零”或全场景速度达标。原失稳sandwich在新归约树下第11帧相对旧版最大坐标差.08017394m/最大顶点距离.10215295m，不能用小的单次算子误差掩盖非线性轨迹差异。这里仅接受等价代数的确定性并行调度，不宣称解决原异常形变；MIG-01/06/07/08保持open。

## 134ms剩余开销归因（2026-10-03）
用户问“这134ms是哪里异常导致的”。沿用数学算法技能，只读核对现有Nsight：
- [x] 对实际graph帧做GPU分项，不能把169.8ms eager分项冒充134ms graph。
- [x] 将热点对到现有源码的任务规模/接触循环/归约，区分实现低效与异常轨迹放大的工作量；未经消融不归因材料或几何异常。
参考contact-storage、local-only-pcg、multi-rigid-body-proposal及现有性能记录。

`attribute_graph_profile.py`只解析已有SQLite，无仿真/代码改动。eager与graph共1697kernel，按实际执行顺序逐个核对名称、grid/block、寄存器、shared/local memory签名，全部一致；eager虽含side stream但GPU核区间完全不重叠，graph为单stream；物理输出q/pose也逐位一致。用eager关联NVTX确定阶段名称，时长全部取graph，未用eager时长冒充graph。

实际graph134.419398ms，GPU核累计132.000244ms，核外区间2.419154ms（含调度/同步/可能copy，不简单归为CPU）。软local action+RF54.869292ms；DAT搜索/筛选/缓存/几何等37.523779ms；混合body_truncate8.036487ms；软体及接触响应装配12.051053ms；接触刷新7.205521ms；刚体local init/action/reduce2.234734ms；其它核10.079378ms。原先13.188ms的body_truncate为eager时长，实际graph为8.036ms。body_truncate同时处理软软pair与含body pair，不能将全部时间当刚体独占附加成本。

源码定位：tile_local_pcg.contact_action每顶点固定2worker，CSR循环ceildiv(degree,2)，每关联重复读取四端点并对刚体端点做广义方向映射；实测action grid16×block32，即全核仅16warp。make_slot_response按n建立2block，每block仅16个vertex-lane任务/W1，在其中循环真实live slots；该graph20次响应核8.283021ms，材料/local-init另3.752289ms。group_filter jobs=ceildiv(n,128)=2，串行循环Control[w,1]有效候选；group_pair_filter jobs按n/ne设2/3，scan_geometry封顶4blocks，body DAT封顶8blocks。任务分配按小几何规模，实际接触/候选行多的情况没有同比扩大并行规模。确认存在上述静态并行不足，未以Nsight Systems冒充NCU带宽/占用测量。没有跳过零行。

保留近邻规模是另一个工作量来源：模型margin10mm/radius.5mm，原第11帧首outer11658live/46632incidences；大部分尚未受压。本轮没有改变margin/候选集合，也未通过半径消融量化可省时间。异常trial位移可能增大动态DAT范围，但未做几何状态消融，不能宣称134ms主要由物理异常拉伸造成。已确认耗时位置与小几何/大接触度实现不匹配；整体加速及原物理问题仍未解决。

## FEM软体调度与接触并行优化（2026-10-03）
用户“改，有fem就走软体调度”授权：
- [x] 有FEM的材料组保留现有软体plan/融合材料计算，纯刚体保留独立刚体求解行；不按含body把FEM组改走刚体调度。
- [x] 小规模FEM组的长CSR接触在原block内协作，固定归约，不新增全局Hessian/接触中间缓存，不跳零行。
- [x] 接触响应及候选行消费者并行度匹配行工作量；不改变集合/AL/DAT/预算。
- [x] 同一冻结输入oracle、重复确定性、W1/W8回归及Nsight实际graph验证。

用户追加硬目标：本场景W1、20×5、RF、整帧CUDA Graph压到5ms以内；中途85.96/55.26ms均未达标，不能作为完成结果。继续全量计算，无减预算/删接触。

5ms目标阶段性证据（仍未完成）：8中心更多contact worker版本85.961ms；扩大slot/cache/geometry行并行后55.255ms；小FEM每block1中心后44.551ms；小树query逐叶协作与refresh清理并行后24.917/25.552ms（冷测）。上述不是最终达标结果。后续为避免NPZ主机恢复导致GPU降频，driver新增--steady：恢复数据驻留device，用冻结action graph预热，计时仍只取Nsight，不用主机/手工计时；不能将steady数值和前述cold当成控制硬件状态的纯代码加速比。

同样frame10恢复输入，steady Nsight：query版20.250/19.519ms；parallel survivor + warp计数18.566/18.973ms；小RF融合与树共享传播17.656ms/1457kernel；树按静态level传播16.720ms；DAT geometry+truncate融合18.434ms（其中若干未修改kernel也出现抖动，未作为收益结论）；每slot action复用已有response前三通道15.803ms/1536kernel。Nsight report/SQLite/签名归因JSON均在results/fem-contact-{steady,warp,fused,levels,datfused,slotaction}。5ms目标仍open。

RF融合保留soft/body块预条件、全量方向、当前A及原RF投影/停止掩码，每world<=128个soft/body unit时在单block合并curvature归约、update、RF scalar、direction/final发布，larger原调度。每次普通inner少3kernel，20outer共少240kernel。独立check_fused_rf覆盖W1/W8、soft/body、zero/negative/converged及final history/output；与旧分阶段递推全局范数误差<=2e-6*max(norm,1)，diagnostic一致。最初逐分量2e-5检查在W8无body投影抵消处失败（4/2904项，最大abs6.685e-4，最大relative5.25e-5）；不能写成逐位等价，最终采用全向量归约误差检查并保留该失败记录。

query→warp、共享树传播→level树传播、level→DAT融合的全帧q/pose逐位相同。每slot action改变soft端乘法/相加顺序，冻结rhs/inverse/bodyinverse全同，action maxabs.0009765625、relativeL2 2.729e-9；但是不稳定sandwich整帧q最大差.03097835m、pose元素最大差.1512666，不能声称轨迹等价或物理问题解决。新版每次graph独立恢复重复逐位一致。每slot action使用全live row，包括零响应；初始化先消费force通道，apply复用这3个通道为KJp，不新增global数组，AL finish继续读slot物理state/data。显式body operator oracle通过，force maxabs1.171e-7、action3.556e-4、solution1.278e-8。fixture补全真实slot rows/count，重复init前恢复手工输入force以遵循新临时通道生命周期。

尝试4中心block未获益：16.891ms，action冻结relative变化6.10e-8，已退回1中心；不要将它留下为第二条运行路径。小树在非32倍数leaf数时自动插入的局部屏障编译失败；改用已有显式屏障编译策略，leaf唯一、同level无父子依赖，装载/leaf/每level后都有全block barrier。生产代码不绕过required同步。

刚体DAT的块内min另试15.930ms，无可靠收益，且与逐对原子版q/pose逐位一致，已删除该尝试及先前warp DAT min，保留整数队列warp聚合；没有保留无收益生产分支。显式树同步已通过3body小operator模型编译及oracle。soft/body碰撞W1的60frame加重放通过：最小box间隙.000492767m、floor高度.04049277m，111个body峰值接触、74个soft峰值接触，重复逐位一致。

最终同为--steady的Nsight对照：改前`fem-contact-before-steady`1697kernel，NVTX整步132.909ms，GPU首核起到末核结束132.636ms（repeat132.857ms）；改后`fem-contact-verified-steady`1536kernel，NVTX整步16.447ms，GPU跨度16.250ms（repeat15.684ms）。计时全部从Nsight trace获取。澄清既有attribute_graph_profile的wall_ms实际上是NVTX范围（含launch/synchronize），不是纯GPU跨度，现另外显式输出gpu_span_ms及wall_scope，保留旧字段避免偷换历史数据口径。两种口径均远未达到5ms，不以GPU核累加14.182ms替代整步。

W8 soft/body碰撞60frame+重放通过：minrigidgap2.8803e-5m，minfloor.040000012m，body/soft峰值111/74，graph重放及相同实例逐位一致。`check_small_tree_grow.py`以非warp整倍数的叶数，跨W1/W8、VT/EE、直线/曲线、inactive及8次增量变化逐项比较原子祖先版本，Bounds/NodeDirty/QuerySizes全部逐位相同。大FEM/大树保持原分阶段路径；小混合路径的W8性能对照仍在进行，5ms及原sandwich物理问题都保持open。

最新保留实现的W1分项（Nsight GPU kernel累计；不与NVTX整步直接混为一栏）：DAT搜索/缓存/几何及已融合截断5.992216ms，物理contact刷新1.220325ms，soft/contact装配.628067ms，soft material action及其RF action1.407652ms，共享per-slot action .740676ms，body local1.422817ms，其余kernel2.770519ms，合计14.182272ms。整步16.446549ms。主要剩余单核项：DAT EE几何+截断2.885103ms/21次，soft普通action1.124355ms/80次，增量排序1.093958ms/20次，body action.845380ms/100次。不可称已实现5ms，也不能从这组数字证明5ms不可能。

W8改前对照已完成：同一frame10 snapshot由改前源码生成，结果`fem-contact-w8-before`NVTX整步236.039ms、GPU跨度235.746ms，1697kernel，输出有限且重复逐位一致。不是将W1输入无条件复制八份：独立构建原生8world并跑至第10帧，然后保存其状态供新旧两实现恢复。当前snapshot约93MB压缩；此W8测量未启用resident --steady（避免额外约2.4GB device snapshot），后续新版也须使用同口径。

后续定位DAT候选/缓存输出编号的单地址atomic-add竞争，将同warp同地址计数合并（所有行仍计算），更新`emit_pair`、retained pair filter与group filter。`fem-contact-reservations`Nsight W1整步15.141737ms、GPU跨度14.913533ms、1536kernel，kernel累计12.745233ms；DAT搜索/缓存/几何合计5.102806ms。与前版verified-steady的q/pose逐位一致，重复恢复也逐位一致。明确仍未达5ms，没有删行或缩减预算。W8对应测试正在使用原生W8 snapshot完成。

固定第一outer、相同seed932方向的完整matrix_action（含共享接触、soft/body、标量归约）10次Nsight kernel累计：改前5.854065ms，当前.321989ms，即585.407us→32.199us/次。该对比不受后续非线性轨迹分化影响；这是GPU核累加，不伪装成含launch间隙的整步。新版1536kernel包含新增每次slot action，总数仍比原1697少161。

最终W8性能核对：`fem-contact-w8-final`同一原生W8 snapshot、同为非resident计时，NVTX整步86.209277ms（改前236.039129ms），GPU跨度85.756104ms（改前235.746431ms），1536kernel；RHS relativeL2 4.515e-8、soft inverse5.744e-10、body inverse完全相同、action5.466e-8（maxabs.09375），graph独立恢复逐位重复且有限。W8没有性能回退，但不声称满足旧的25ms目标。

最终完整回归已复跑：`fem-contact-collision-final-w1.json`及`-w8.json`均PASS（60frame+重放、soft/rigid与rigid/rigid实际接触、box SAT间隙/地面检查、同实例一致）。W1 min gap.000492767m、W8 .0000288032m，峰值body/soft contacts111/74。当前固定方向矩阵oracle、RF staged/fused、树grow exact、身份排序与warp编号等验证见前述独立记录；最终Ruff和git diff --check通过。未commit；MIG-09的5ms目标仍open，原物理异常tickets也仍open。

## 为什么小场景比6603顶点抓取慢（2026-10-03）
用户只要求定位；本轮无生产算法改变/无新GPU计时。
- [x] 核对真实模型规模、单位和margin，而非猜测顶点数。
- [x] 读取已保存接触slot，核对软软/软硬/刚刚组成。
- [x] 用已有Nsight解释剩余耗时；不同预算旧记录不混作同口径性能对照。

旧抓取data/grasp-core-soft-cloth/model.npz确为6603点、11976三角、4096四面体；当前sandwich为121软点+16刚体代理、200 FEM三角、0四面体。旧run-config的SI物理margin=.0005m，当前=.01m，相差20倍；当前布5cm宽、11×11点，网格间距5mm。原frame10 snapshot的9749 live slots中8456软软、1278软硬、15刚刚（见results/small-vs-grasp-workload.json），所以大量保留行来自布自身近邻，不能将其全部解释为刚体接触。首outer及每outer密度数据沿用原frame11 probe，不冒充当前归约改变后的每outer工作量。旧高刚度20×5报告逐帧末尾contacts峰值6899，当前原frame11每outer10644～12910；采样位置/轨迹不同，不作精确耗时比例归因。

原134ms根因的小顶点数驱动并行不足已在前节记录；当前剩余Nsight kernel项：DAT搜索/缓存/几何5.103ms，物理刷新1.114ms，排序及survivor .840ms，soft/contact装配.591ms，soft action1.408ms，共享contact action .643ms，body local1.417ms。整步15.142ms。body reference geometry含FP64最近点/法向，body_dat_pair另含曲率限制和FP64投影，旧纯软路径没有这些刚体分支；未通过消融量化FP64或单一刚体分支的独占耗时，不能将整个DAT5.103ms归咎FP64。

旧incremental-verified Nsight的7.154ms为5×10全204帧平均kernel累计，并非20×5整帧，不能用它直接相除比较15.142ms。接触预留capacity262144对16384确实16倍，但旧搜索cache1048576反而比当前262144大，故不能笼统解释为所有缓存都扩大。现有证据指向过宽物理近邻集合、高degree接触消费以及混合刚体附加路径；没有证明缩margin就一定达5ms。动态DAT运动覆盖半径与物理margin不同，不应混改或以跳过零响应代替修复。MIG-09仍open。

## 修正sandwich物理margin（2026-10-03）
用户“修 应该用0.5mm”：延续当前场景诊断，使用数学算法技能；只改cloth_sandwich物理margin，按motosim-scenes/contact-storage合同，不改动态DAT运动覆盖、厚度、材料、预算、容量或零响应行处理。
- [x] 修改场景源和生成元数据，避免重新生成时回到10mm。
- [x] 从第0帧运行同预算20×5+RF完整100帧，记录接触和物理验收（几何应变验收仍失败）。
- [x] 用新margin生成新snapshot，Nsight按此前steady口径测第11帧，明确与旧轨迹不同。

实现：scenes.build的cloth_sandwich显式margin=.0005m，其他case保持原设置；run.json新增SI margin/radius，profile driver允许显式--model并记录model/snapshot/margin。旧model/result未覆盖。逐项比较旧新Model：仅contact.margin .01→.0005，其余contact字段相同，所有data数组逐位相同。plane_margin保持-1继承，所以地面物理margin同步继承.0005；动态DAT覆盖规则没有改变。

完整100帧results/sandwich-margin05-20x5（dt=.01,20×5,RF）运行检查通过，峰值contacts198，第11帧末124，第30/60/90帧157/112/103。新frame10 snapshot有39个非plane live slots，0个软软，max degree39；旧snapshot9749/8456/max641。它们各自由自己的margin从第0帧生成，不能当作相同几何的集合消融。独立audit：无布顶点进box、地面检查通过；max_edge_strain=.276264727>既定.25，area ratio .600770652～1.143165946，几何总验收仍失败，不能宣称原物理问题完全解决。

Nsight同样--steady，第11帧graph NVTX整步7.361158ms，repeat7.737526ms；GPU首末跨度7.232120ms，kernel累计5.707519ms，1536核。旧10mm此前15.141737/15.592914ms；这是改变margin后的轨迹性能对比，不是固定每outer接触的算子比较。新DAT搜索/缓存/几何1.666045ms（旧5.102806），物理刷新.306874ms，装配.364534ms，soft action/RF1.093517ms，共享contactaction .255197ms，bodylocal .761304ms，其余1.260048ms。profile图与eager的核签名逐个匹配，graph重复q逐位一致且有限。原始report/sqlite及分项在results/sandwich-margin05-profile*。5ms目标仍未达到，MIG-09及物理tickets保持open。Ruff和diff check通过；未commit。

## 撞击异常代码review（2026-10-03）
用户要求review代码；本轮仅审查，不修改生产算法。
- [x] 核对接触响应/曲率、trial接受、AL与DAT顺序，区分现合同设计缺陷与实现偏离。
- [x] 核对重复接触和迁移材料参数，给出代码位置及已有可复现证据。
- [x] 明确0.5mm新运行尚未采集的力证据，不把旧几百牛套到新运行。
参考dual-state-local-pcg、contact-storage、local-only-pcg、multi-rigid-body-proposal、motosim-scenes合同及接触/弯曲数学文件。

本轮复核源码及本机MotoSim shell_fem.cpp:268/bulk.cu:840；只读新snapshot和trajectory，无生产代码变更，无新增GPU运行。现合同明确要求完整trial步和原AL后再DAT，因此该链路是已知设计鲁棒性缺口，不是新性能融合违背了合同，也不是inactive行曲率为零本身算错。以下复用原ticket，均仍open。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-01 | high | trial全步跨接触分支后直接推进AL，DAT不能控制trial残差再生 | dual_state_local_pcg.py:126-136；tile_dual_local_pcg.py:77-85；slot响应441-449、finish310-336。旧10mm同状态线性.30829N→真实290.852N→AL后581.993N，精确线性解仍239.951N | 修改前先针对trial接受和AL推进建立受控方案；不要将inactive曲率置零本身认作导数bug，不继续只增inner | open | |
| MIG-05 | high | primitive身份保留多个相同最近特征，物理响应分别叠加 | tile_contact_geometry.py:31-47只匹配kind,left,right；slot_contact.py实际位于tile_contact_slots.py:29-44逐行累加。新0.5mm frame10点72与边(125,127)相同非零权重被1VT+5EE共6行表示，法向maxdiff9.80e-7，各kn1600，当前lambda均0；旧28重VV有92.77N合力见原证据 | 仅物理接触做最近特征规范化及历史归属验证，保留DAT安全候选；此前按用户要求未处理，此次仍不擅自改 | open | y；本轮已实现并验证，见末节当前范围 |
| MIG-04 | high | 迁移仍将plate B直接作为按边长积分的弯曲输入 | scenes.py:124-130，tile_math.py:351；Model.mesh只是tile输入。当前输入缺L/(A0+A1)，200～282.843倍 | 在场景输入层按边映射并做单hinge能量对照；此前隔离修正单独不足以治愈爆炸 | done | y；本轮已实现并验证，见末节当前范围 |
| MIG-03 | high | 近共线膜面积Gram差消减，夹到极小正数后仍作除数 | tile_math.py:383-399，inverse3在tile_local_pcg.py:375-383；旧第36帧已有2.827e20切线/归零逆块证据 | 保持材料能量，改稳定面积/导数及有限逆验证；属于大形变后的数值放大，非初始几百牛的直接来源 | open | y；本轮已实现并验证，见末节当前范围 |

新重复特征证据在results/sandwich-margin05-review-duplicates.json；该snapshot乘子为零，不能当作已测得新几百牛力峰值。源码仍按primitive分别拥有k/lambda，因此再激活时可叠加，但未测新运行的力峰值。

重要纠正：前一回复将新0.5mm的max_edge_strain=.2762647称为最大拉伸并据此断言旧撞击异常未解决，这个推断不成立。离线逐边复算新100帧最大伸长比1.1707736，最小比.7237353（最大绝对应变是frame41 edge4的压缩）；新frame11最大边长比1.0116204，而旧10mm frame11为16.043123。新状态未通过原压缩阈值，但不能称旧16倍拉爆仍出现，更不能用该形变推断旧几百牛仍出现。审核结论只确认代码风险和材料映射问题仍在；当前margin修正后力峰值是否异常仍待同口径逐outer读数。

## 材料映射修复与物理响应去重（2026-10-03）
用户明确：以新0.5mm结果为准，无需回溯；修材料模型bug，研究MotoSim去重并高效接入，不能影响性能。
- [x] 修复迁移壳B到原生hinge系数的按边映射，核验源能量；不改膜能量、AL/DAT/trial接受，不加回溯。
- [x] 阅读MotoSim精确候选/响应去重实现，记录其deformable排除；建立含软体响应的等价性判据和确定代表，不合并不同法向接触。
- [x] 在当前混合体接触发布前去重，DAT候选不变、原AVBD历史仍只归属稳定primitive身份，不转移重复行乘子。
- [x] 完成W1/W8去重/历史/确定性验证、新场景100帧和Nsight完整预算测量；如实记录sandwich形变验收失败与非零性能增量，不宣称所有场景通过或严格零开销。

实现进度：材料映射已提升为场景源的唯一输入构造，删除已过时的二次乘权重实验入口/合同（旧结果不改）。6场景CPU输入与409控制样本检查通过，新增每hinge角能量对源公式核对。新0.5mm、正确B映射的100帧（去重前）运行通过，但独立几何strain .34309/area .4840～1.4543仍不通过预设阈值；不是旧10mm爆炸证据。

MotoSim源码device_active_set.cu:1330 exact候选去重；1370～1520为support/gradient/distance响应判据、严格内容顺序，明确跳过deformable。当前接入扩展到含软体的同批等价响应，另比较切向weights，不迁移持久乘子。选择发生于匹配历史前；不影响DAT。新staging复用physical contact geometry的10float行（原路径不使用），另4int/候选保存primitivekey+next；head来自原slot clear，新stage独立raw计数，发布只有1个新增kernel/outer。候选support的32bit hash仅提前排除不等组，碰撞仍逐项比较，不以hash相等直接合并。纯软原生VBD不启用。

最初发布kernel的Settings.access_ptr只读别名被编译成const float*到void*，编译失败；改为现ABI统一rw视图，无实际写Settings。单独head clear/count合并进slot clear/geometry后100帧q和pose逐位相同。0.5mm新场景去重版本全100帧运行通过，几何审查仍需独立报告，不能替代物理验收。

同次材料修复补齐MIG-03的面积消减问题：将现有膜面积及梯度代数等价改写为叉积；不改变能量/曲率分支/面积floor，不增加回溯。原直接3×3逆不在本次修改范围；必须确认近共线输入不再凭Gram相消制造虚假巨大切线。新增独立FP64/有限差分/生产force-action对照后才能标记面积问题完成。


面积修复验证：`tests/motosim/check_membrane_geometry.py`直接调用生产elastic_geometry、membrane_prepared、elastic_action和inverse3，共102组一般/近共线/精确退化三角形。FP64以相同FP32输入为起点；能量有限差分最大绝对力差7.36e-6，面积最大绝对差5.14e-7；最窄旋转样本(夹角约1e-6)仍有FP32力相对误差最高1.536%，未声称精确。原Gram为0的轴对齐样本面积1e-6，新计算9.99999997e-7；所有force/action有限，局部块对应完整action对角、对称和PSD检查通过，局部块加单位惯性后的生产inverse3与FP64逆通过。102组最大action条目63.52，无虚假1e20切线。保持原floor及正曲率近似，未更改逆算法或增加正则。

去重生产结果：新箱堆叠40帧物理/独立audit通过；每帧末226个raw mesh响应选出8个unique mesh响应（另4个plane），同批不同接触法向/距离仍分别保留。源码源依据是MotoSim的response_support与same_candidate_response，不是任意按距离合并接触。最终场景suite仍在运行，不能以这一项代替含布验收。

最终性能接入结构：hash按完整非零支持集合分桶，VT/EE合并生产raw响应，一个消费kernel选择+原slot匹配。20outer总kernel数1536，与未去重版相同。去重前后使用相同修正B输入的Nsight分项：W1物理刷新.309112→.322199ms，W8 .440505→.489790ms；仅此分项增量分别13.087us与49.285us/整步。两端各自从零推进得到snapshot，后续去重改变trajectory，不能将分项差叫纯固定输入cost。6次整步读数有明显降频/调度波动（W1 7.4～8.9ms、W8 12.3～15.5ms）；不据此宣称严格零开销。GPU kernel累计的正常读数仅小幅改变。最终膜面积修复后的性能将再次测量，不把上述中途版本当最终结果。

为了排除NPZ序列化后的笔记本GPU降频，Nsight driver的--steady现每次测量前运行同一冻结action graph预热，然后从device snapshot完整恢复再计时；预热不计入被测帧。所有前后对照必须使用同一该口径。建立results/contact-dedup-material-reference，仅在接入去重前的隔离源副本同步新的tile_math，使最终对照只隔离去重，材料两端相同；此副本仅测试，不是可选生产路径。


最终W8真实碰撞回归通过：`results/dedup-material-collision-w8.json`，60帧软刚/刚刚接触+完整重放，q/pose逐位一致，8个相同实例逐位一致；最小刚体SAT间隙0.000257259m，地面最低0.04025726m，峰值body48/soft58个物理接触。新版双夹爪完整408帧及独立audit通过：最大边应变0.0217861，面积比0.986803～1.014824，无布顶点进入box；抬升、四指接触和关节条件通过。box stacking、free flyer和two robot也均通过完整时长及audit。


MIG-03/04/05实现验证完成：材料bug由上述源能量、面积/force/action/逆块数学检查覆盖；当前带显式body双状态路径的物理重复响应由W1/W8三响应类、12写入排列、持久slot首次缩放/出生数量和空集合测试覆盖。pure-soft原生VBD保持既有接触集合，本ticket不宣称其已具备响应去重。W1实际碰撞60帧+重放也通过（min SAT .00122942m、body47/soft57），W1/W8均逐位确定。

不能混淆上述bug修复完成与场景物理全通过：最终cloth_sandwich 100帧运行、夹层保留、地面与顶点入box检查通过，但独立形变audit失败；当前第11帧最大边长1.6636258倍、最小.42332247倍，整个轨迹面积比.347074～2.066462。明确这是当前修复后20×5+RF、0.5mm margin的结果。没有用旧10mm案例推断它，也没有增加回溯/改材料或验收阈值以掩盖失败。MIG-01等全场景非线性鲁棒性ticket继续open，本轮用户无需回溯指令优先，不因此扩展生产算法。


最终Nsight（面积修复也启用）：`results/material-dedup-final-performance.json`和`dedup-final-w{1,8}-{before,after}.nsys-rep/.sqlite`。两个版本都有相同B映射和稳定膜面积；同一个对应world布局的frame10 snapshot独立恢复，每次冻结action预热后再次恢复，完整20×5+RF、dt=.01、margin=.0005m。6次graph测量全部q/pose逐位重复。去重前后从相同帧入口开始，去重改变该帧后续轨迹，因此整帧差异包含工作量变化，不是仅比较一段固定raw队列。

| Nsight中位数/整步 | 1 world 去重前 | 1 world 去重后 | 8 world 去重前 | 8 world 去重后 |
|---|---:|---:|---:|---:|
| NVTX完整帧ms（含launch/sync） | 8.273082 | 8.499857 | 10.734350 | 10.854267 |
| GPU首末跨度ms | 7.947124 | 8.161574 | 10.386488 | 10.533924 |
| GPU kernel累计ms | 6.277467 | 6.669226 | 8.697236 | 8.749002 |
| physical contact refresh累计ms | .309435 | .314604 | .346155 | .371783 |
| kernel数 | 1536 | 1536 | 1536 | 1536 |

各行分别取6次中位数，不要求中位数分项之和等于总量中位数。整帧W1 +.226775ms(+2.74%)、W8 +.119918ms(+1.12%)；physical刷新仅+5.1685us/+25.628us。此实现控制住接入开销，但用户“不要影响性能”若按严格零回退理解尚未满足，不能宣称零开销。数据仅覆盖当前137几何点sandwich、262144容量和该snapshot，不外推到6603顶点旧抓取或所有动态状态。

最终场景suite `results/motosim-material-dedup-final/summary.json`：六项均运行完整并通过runner检查，五项通过独立audit；仅sandwich的形变audit失败（详见上文），因此suite最终退出1并保留失败。单/八world 60帧碰撞及重放通过；102组膜数值检查、6场景输入/409控制时刻、响应去重历史及排列测试通过。未修改任何迭代预算来通过验收，未添加回溯。当前5ms旧性能目标及sandwich形变问题仍未完成，本轮只关闭已验证的MIG-03/04/05修复范围。未commit。

## 当前材料与去重代码审查（2026-10-03）
用户请求“代码审查”。只审查当前工作树，不修改生产实现/合同/数学。
- [x] 审核膜面积/梯度与弯曲映射，以及数值测试覆盖。
- [x] 审核物理响应等价判据、确定性代表、历史、容量与发布同步。
- [x] 用最小反例核实可操作问题并记录准确代码位置；不将旧运行问题重复列为本次新缺陷。
依据compact-local、contact-storage、motosim-scenes、local-only-pcg及per-color数学；继续使用数学算法技能。


审查结论：重新打开MIG-03、MIG-05。以下只列本轮当前代码的可复现缺陷，不改变生产合同或实现；先前“修复完成”不能覆盖这两个新反例。MIG-04的逐边板模量映射未发现新问题。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-03 | high / P1 | 新叉积面积仍受FMA差积收缩影响，精确共线输入产生虚假面积与O(1)面积梯度 | tile_math.py:396–402；tile_backend.py:10开启--fmad=true。64个FP32输入x0=0、x2=2*x1（随机旋转方向，FP64面积严格0），64/64被算成高于1e-10 floor的面积，最大2.2723415e-7，面积梯度max5.487564；测试mu=2、lambda+mu=5、measure=.5下force与规定floor参考最大绝对差19.20647。隔离同宏仅关闭FMA收缩后面积全部回到1e-10、梯度全部0。results/review-membrane-collinear.{json,npz}、review-membrane-fma.json及对应log；复现脚本results/review_membrane_fma.py | 在该差积局部使用可验证的补偿计算/控制收缩，而非全局关闭FMA；补充旋转精确退化与近退化回归，重新核对force/action/逆 | open | y（原材料修复）；本次审查未指示修改 |
| MIG-05 | high / P1 | 同一VE最近特征经不同VT几何路径舍入后，逐分量相对容差拒绝合并，物理刚度仍可重复装配 | tile_contact_dedup.py:75–77、217–224。两面共棱形成凸折角，点到两面最近点严格为同一公共边（FP64对两面向内投影均<-3.99995e-6）；128个旋转/平移样本中51个未通过实际scalar_matches，第三角权重全部0，最大权重差5.96e-8、距离差4.07e-10m、法向分量差4.53e-6。调用生产make_response_publish的样本0输出两行[0,0,0]/[0,0,1]；相同规范几何正对照输出1行。results/review-dedup-geometry.json、review-dedup-publish.json；脚本results/review_dedup_geometry.py、review_dedup_publish.py | 先对最近特征规范化并由公共特征一致地计算几何，或者给出覆盖几何求值误差的响应比较；必须保留不同法向/摩擦响应的区分。增加真实pair_geometry→publish的VE/EE退化测试，不能只手填VV法向 | open | y（原去重修复）；本次审查未指示修改 |

范围与限制：检查本轮材料/去重及直接调用链，旁查当前slot发布/容量同步接口；没有宣称全仓库所有未提交性能修改都已逐行认证。去重的kernel边界、独立raw计数溢出报错和确定性字典序选择在所查路径未发现新的竞态。材料测试现只有轴对齐精确退化，旋转测试最小角约1e-6；去重测试是手填VV响应，因此均漏掉上述反例。未增加长场景运行/性能测试，未证明这些问题是当前sandwich第11帧1.66倍伸长的原因。本轮仅写审查记录及results中的隔离证据，无生产代码、合同或数学改动。


## 参考IPC Toolkit修复当前审查反例（2026-10-04）
用户“你要不参考ipctoolkit修复？”授权修复当前MIG-03/MIG-05。继续数学算法技能；先更新compact-local/contact-storage合同，不改数学模型、DAT、AL、预算，不加入回溯。
- [x] 阅读官方IPC Toolkit的最近特征分类、统一距离求值与重复响应处理，明确借鉴范围。
- [x] 局部修复膜差积的FMA误差，补充精确旋转共线的force/action/逆块回归。
- [x] 修复真实VT/EE降维特征的几何不一致，保留不同响应与确定性/历史规则；回归真实geometry到发布流程。
- [x] 同参数完成场景验证，并用Nsight对照W1/W8性能，记录残留问题（sandwich形变仍失败）。
官方源https://github.com/ipc-sim/ipc-toolkit，commit 869e489e8db8a964897c797655418abf7bf9103e。normal_collisions_builder.cpp:300–328按距离类型把VT转VV/VE，:545–585按特征身份去重并累加barrier权重；point_edge.cpp按特征调用point_line/point_point。只借鉴特征规范化与统一求值，不移植权重累加、barrier或CPU调度。IPC源码未提供本次膜面积FMA反例的直接修复，该项是本项目FP32差积补偿。
修改前源备份results/pre-ipc-fix-source/vertex_lab，审查反例和已有Nsight保留，MIG-03/MIG-05均open且user-action=y。

修复实现：膜叉积每个分量使用__fmul_rn与两个__fmaf_rn补偿乘积误差，其他算子的FMA不变。物理geometry在DAT发布后、stage_response前，依据精确非零权重个数识别VV/VE，按全局顶点ID统一公共边的方向，从相同点差算投影和距离，再映回原primitive角点；不扩大容差、不新增kernel/全局buffer，不改原slot历史策略。
数学回归results/membrane-geometry-check.json：166组全部通过，64个随机方向精确共线输入的面积严格等于FP32(1e-10)、面积梯度严格0；force最大相对误差2.99137e-7（上次102组为1.536%），能量有限差分最大绝对差7.35946e-6，action局部块/对称PSD/惯性加单位块的逆检查全部通过。
真实接触回归tests/motosim/check_contact_features.py：128个VE+128个VV旋转样本，含相反顶点顺序的2个VT与正反向/互换侧的4个EE；每组4次原始候选排列及重复W8，均6个DAT候选完整保留、6个raw物理行发布1个最小身份行。权重/法向核对FP64公共边最近点。原check_response_dedup的W1/W8、12排列、不同法向/距离与历史缩放也通过。结果results/contact-features-check.json、response-dedup-check.json。

场景验证：W1/W8真实软刚+刚刚碰撞各60帧并重放，所有q/pose重复逐位一致，相同8world也逐位一致；min rigid SAT gap分别.00129933947m/.00131874532m。六场景保持原参数与完整时长，runner全部通过、独立audit仍5/6通过，唯一失败仍是sandwich。新100帧最大边长比1.6940740(frame12)、最小.5569743(frame12)、面积比.5261433～1.7153479；无顶点进入box、地面检查通过。原修复前分别1.6636258/.4233225、面积.347074～2.066462，不能称本次解决了大形变。
双夹爪408帧抓取及audit通过，但轨迹明显变化：最大绝对边应变从.0217861变为.2068849（压缩），最大边长比1.1860672、最小.7931151，面积比.7895851～1.2329485。没有修改预算/材料/验收阈值，不把代码反例修复归因成所有场景物理问题已解决。结果results/motosim-ipc-fix/summary.json及ipc-fix-strain-comparison.json。输入6场景/409控制时刻复核通过。

最终Nsight：results/ipc-fix-performance.json及ipc-fix-w{1,8}-{before,after}.nsys-rep/.sqlite。before为本次改动前源副本、after为当前源；相同frame10 snapshot、20×5+RF、dt=.01、0.5mm margin，每次冻结action预热后再次恢复，每版本6次graph，按中位数报告。各自eager/graph全部1536个kernel签名/顺序匹配，graph重复q/pose逐位一致且有限。整帧包含修复后的后续接触工作量变化，不把差值当作纯固定候选算子成本。

| Nsight ms/整步 | W1修复前 | W1修复后 | W8修复前 | W8修复后 |
|---|---:|---:|---:|---:|
| NVTX整帧（含launch/sync） | 8.089462 | 8.453371 | 11.019674 | 11.073736 |
| GPU首末跨度 | 7.832566 | 8.103679 | 10.711121 | 10.785169 |
| GPU kernel累计 | 6.266186 | 6.319285 | 8.810210 | 8.944844 |
| physical contact refresh | .310371 | .312183 | .377106 | .383667 |
| kernel数 | 1536 | 1536 | 1536 | 1536 |

physical刷新中位增量W1 1.8125us/W8 6.5615us；GPU kernel累计+.85%/+1.53%；含launch/sync整帧+4.50%/+.49%。六次整帧读数范围分别before W1 7.978～9.764、after7.918～9.517、before W8 10.378～12.040、after10.537～12.756ms，保留全部样本，不按最快值宣称零开销。该修复无新增kernel或buffer；有小幅实测开销，不宣称严格零回退。此证据仅覆盖137点sandwich snapshot，不外推至6603顶点抓取。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MIG-03 | high / P1 | 膜叉积差积的FMA收缩导致精确共线假面积 | 166组生产force/action/逆块数学回归通过，64旋转共线的面积floor与零梯度逐位验证；W1/W8 Nsight见上 | 已按局部FP32补偿修复，不改能量/面积floor/曲率近似 | done | y，参考IPC Toolkit修复；IPC未提供膜差积实现，该项是本项目修复 |
| MIG-05 | high / P1 | 同一VV/VE特征由不同VT/EE路径舍入后漏合并 | 256旋转样本及W8、4队列排列真实生产geometry→publish通过；不同法向/距离与历史归属检查通过；W1/W8 60帧重放确定；DAT候选保持6行 | 已按公共特征规范化求值，保留原AVBD/DAT/代表历史，不移植IPC barrier权重累加 | done | y，参考IPC Toolkit修复 |

本次两个代码反例已修复；sandwich非线性形变仍未解决，未确认它的主因，既有物理鲁棒性/性能目标ticket保持原open状态，不因本次局部回归通过而关闭。未加回溯、未调参数/预算、未commit。最终限定文件Ruff及git diff --check通过。


## 提交后定位当前sandwich形变原因（2026-10-04）
用户“commit 然后告诉我sandwich形变的原因”。先提交当前验证工作，commit 912deca；本轮随后只诊断当前results/motosim-ipc-fix/cloth_sandwich，不修改生产算法、参数或数学定义。
- [x] 定位异常边/单元和发生帧，区别压缩与拉伸。
- [x] 回放相同轨迹，分离trial更新、接触AL、DAT接受及弹性/接触/惯性残差；验证探针不改轨迹。
- [x] 用针对性证据判别PCG未解完、非线性接触变化、DAT或材料问题，报告已证实与尚未证实的范围。
依据dual-state-local-pcg、local-only-pcg、contact-storage、local-pcg-residual-forwarding、motosim-scenes合同及per-color/contact数学。保持此前无需回溯、保持参数/预算的要求；诊断中的隔离求值恢复全部状态后再前进。

诊断工具同步修正：probe_overshoot支持--frame/--outer。共享contact action会覆盖ContactResponse前三通道，因此原探针在PCG结束后把该暂存当力判断active会误计；现overshoot在冻结快照内显式重新装配物理响应后恢复，probe_residuals保存initialize时的物理响应作比较。只修测试读取，不改生产力/求解；更新后的第11/12帧残差探针和第12帧outer18方向探针均验证最终轨迹与原保存q逐位一致。未依据错误的旧active计数作结论。

当前直接原因证据（全部来自新0.5mm、正确B、IPC特征修复后轨迹）：
1. 第10帧布的边长比仅.999137～1.001137，第11帧max1.14714，第12帧顶点5–16的5.000001mm边到8.470371mm（1.694074倍），第13帧全布max回到1.08776。这是撞击期间的瞬态异常，非初始网格固有拉伸。
2. 上箱第11帧已受DAT保护停在center z=.01880579m，但按anchor差计算的帧入口竖直速度仍-.7239098m/s，dt=.01的惯性目标进入夹层。第12帧outer18，上箱的全部mesh接触当前未受载；其质量.01kg、m/dt²=100N/m，刚体z RHS=-1.06556177N，冻结精确平移=-.0106556177m。生产PCG得-.010657087m（10.66mm下移），软体最大步1.564882mm。未受载分支不含尚未压上的接触曲率，完整trial更新越过有效分支范围。
3. 固定同一组候选/法向/权重/lambda/k和物理prior，不做搜索或AL，outer18软体RHS=.115608674N。5次RF-PCG的显式f-Ad残差=.014611595N（递推值=.014611593N），真实更新后非线性RHS=95.114565N；26个既有接触从未受载转受载。接触[1,220,339]的冻结法向gap从+.540320mm到-10.519829mm（trial量，不是accepted几何穿透），k=1600N/m、lambda_n=0、relaxation=.001995mm，fn从0到17.628534N，正好满足1600*(.5+10.519829-.001995)/1000。不是beta把这一条k增到异常量级，也不是新broadphase候选才出现。
4. 同一375维生产matrix-free算子逐列重建，relative asymmetry=1.566e-10，谱[.007083333,64611.225]；FP64直接解线性残差5.35144e-9N。其完整更新仍产生87.697116N软体非线性残差、同一接触fn16.389171N。只消除这轮线性求解误差不能消除失稳；没有据此声称整个后续精确非线性轨迹已运行。
5. 生产outer18在trial上推进AL后软体非线性RHS又升到190.7473N；下一轮刷新后的RHS248.0927N。outer19顶部对布合力z=-1000.2557N、底部+.1729N；outer20顶部0、底部+865.7059N（另有plane贡献）。这是trial在上下接触间往返过冲并更新AL的过程，非布的真实重力平衡力；outer20 contact RHS L2=175.575N、膜3.707N、弯曲.006516N、惯性.002457N，当前强迫来源是接触。
6. outer20末5–16边在trial中已8.976718mm（1.7953倍）。DAT对两个顶点接受比例分别.0380095和1，anchor边变8.470371mm；DAT没有制造一个原本正常的trial边，而是在顶点分别截断后留下了已有大应变。DAT负责几何可行，不等于弹性平衡/应变约束；最终以固定20outer预算提交该anchor。

证据：results/motosim-ipc-fix/cloth_sandwich/residual-frame{11,12}.{json,npz}、overshoot-frame12-outer18-{scan.json,system.npz}、deformation-cause.json。所有三次探针完整恢复后继续前进，最终q逐位等于原轨迹。本轮生产代码无变更，未加回溯、未改参数/预算。已定位当前异常的直接链路：完整trial步跨接触受载分支，刚体/布在上下接触间过冲，AL在该trial上推进，顶点DAT接受后仍留有应变。不能把原因简化为PCG5次没解够，或再次归因于已修复的面积数值错误。材料软硬会影响变形幅度，但本轮没有完成材料参数消融，不声称材料无任何贡献。MIG-01的非线性鲁棒性问题仍open；本轮为定位，不是生产修复。
