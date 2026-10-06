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


## 廉价globalization实验（2026-10-04）
用户授权“你试试吧要不”。采用独立contracts/cheap-trial-globalization-experiment.md，只在测试安装，生产路径不改；继续数学算法技能。先核对contact-storage、dual-state-local-pcg、local-only-pcg、RF合同及已有冻结系统证据。
- [x] 实现GPU候选法向分段模型，以已有完整二次模型为基底；统一缩放软/刚trial增量，无重复材料装配。
- [x] 用独立CPU公式核对分值与选择，在frame12 outer18验证真实残差和状态隔离。
- [x] 原参数frame0起完整100帧sandwich，完成形变、接触、停滞和确定性检查；形变验收仍失败，未关闭原问题。
- [x] Nsight比较完整帧和新增kernel成本，给出是否值得采用的结论；本轮不接入生产默认。

实现仅在tests/motosim/cheap_trial.py，由run/profile的--cheap-trial显式安装。每outer额外保存RHS一次，一次接触遍历评分8个alpha，再归约并统一缩放软/刚增量；原PCG5次、RF历史、AL/DAT频率不变。没有生产src修改。新缓冲进入storage供capture/reset，非有限评分触发原diagnostic。运行参数与baseline相同：20×5 RF、dt=.01、0.5mm半径、原材料。

数学与隔离检查：1000组CPU法向积分导数/连续性/零步检查通过；冻结baseline frame12 outer18，GPU八项分值与独立FP64公式最大绝对差2.11e-7，均选1/32。真实非线性软体RHS由完整步95.11457N降到1.088867N，但入口仅.115609N，所以这不是残差下降保证。探针恢复后完整frame12的q逐位等于baseline，结果results/cheap-trial-frozen-check.json。未因一轮收益声称整个场景修复。

完整100帧结果results/cheap-trial-sandwich：runner通过、独立audit仍失败。基线最大边长比1.694074降为1.545914，最小边长比.556974改善为.759922；面积比由.526143～1.715348改善为.722676～1.571353。最大拉伸仍54.59%，未满足25%阈值，最大面积比仍超过1.5。无cloth顶点进入box，地面检查通过；该检查不是完整triangle intersection证明。2000个outer的alpha计数：1:1604、1/2:262、1/4:65、1/8:31、1/16:15、1/32:9、1/64:9、1/128:1、0:4；帧末soft trial-anchor距离最大10.1293mm。完整重复运行results/cheap-trial-sandwich-replay，全部101个q/pose状态以及所有帧alpha和诊断rows逐位一致，证据repeat-check.json。

剩余失效证据：实验frame12 outer13固定几何AL更新后的软体RHS为.1784N，outer14接触刷新后初始化为66.5537N；outer1 AL后9.1038N到outer2初始化227.6288N。该边界包括DAT接受和接触几何/历史刷新，当前证据未进一步分离这些分项的独立贡献，不归因成已证明的摩擦问题。便宜评分只覆盖当前冻结几何上的法向受载切换，不能保证下一轮刷新后的非线性残差。probe_residuals实验分支仍验证最终q与保存轨迹逐位一致；详见residual-frame12.json。

Nsight同一当前frame10 snapshot，W1，原参数，冻结action预热后恢复，6次CUDA graph，全部eager/graph kernel签名顺序匹配；两版本各自eager和6次graph的q/pose全部逐位一致且有限。结果results/cheap-trial-performance.json、cheap-trial-profile-{baseline,cheap}.nsys-rep/.sqlite、cheap-trial-profile-check.json。

| 每帧，Nsight中位数 | 原路径 | 廉价步长实验 |
|---|---:|---:|
| NVTX整帧含launch/sync (ms) | 7.933668 | 8.528511 |
| GPU首末kernel跨度 (ms) | 7.599895 | 8.154028 |
| GPU kernel累计 (ms) | 6.012186 | 6.309869 |
| kernel数 | 1536 | 1576 |
| 新增候选评分 (ms) | 0 | .114321 |
| 新增选择/缩放 (ms) | 0 | .030255 |
| 新增20次RHS D2D copy (ms) | 0 | .017072 |

整帧中位数增量.594843ms（7.50%），新增kernel和copy本身合计.161648ms，其余差值含调度及后续轨迹导致的工作量变化，不能把整帧差全归因成评分算子。整帧六样本baseline为8.337356/7.983535/8.982070/7.797126/7.883800/7.810186ms，实验8.742228/8.314793/9.671899/8.977317/8.209122/8.255428ms，读数重叠，不把单次差作稳定性能保证。只覆盖该小场景W1，不外推W8或6603点抓取。

结论：法向分支过冲能够被便宜模型抑制，但完整sandwich仍未通过形变验收，MIG-01保持open。该实验不推荐直接作为生产修复；保留显式测试入口供后续分析，不替换当前默认求解，不新增另一个globalization方案。本轮未commit。

### 接触大力是否弹起（2026-10-04）
用户询问“这个大接触力是直接给他弹起来了吗”。只读两版完整accepted轨迹，检查上箱中心与cloth竖直运动，不改算法。
- [x] 区分trial接触力与accepted运动，核对撞击帧箱体及布的高度/帧差速度。
结果results/cheap-trial-bounce-check.json。廉价步长版上箱frame11/12/13中心z=18.9042/18.8868/18.6207mm，对应帧差vz=-.714067/-.001744/-.026606m/s，没有明显向上弹飞；cloth最高点z=14.7774/19.6827/20.5092mm，frame12最快向上顶点速度.551832m/s。基线cloth frame11/12最高点11.6874/14.9348mm，frame12最快向上速度.343301m/s。步长版拉伸指标改善，但该局部上拱更高，不能称所有形态改善。上箱帧差速度与生产commit的(anchor-prior)/dt定义一致。trial残差L2不是净竖直接触力，求解迭代不是物理子时间；不将中间几百N直接乘dt解释成最终冲量。本次确认cloth存在被向上推出并提交的运动，未完成力/惯性/弹性及DAT接受各项对该上拱的因果消融。

## 当前输入Newton撞击上拱对照（2026-10-04）
用户要求“看看newton是否会出现这个现象”，继续数学算法技能和本记录。依据更新后的独立newton-sandwich-comparison及已有newton-extended-dat-experiment合同；仅输入适配和只读分析，不改Newton/VertexLab生产实现。
- [x] 将旧对照runner改为显式读取当前模型，逐hinge核对弯曲参数与0.5mm margin；记录Newton本地AVBD来源。
- [x] 当前参数从第0帧完整运行原Newton AVBD1600、默认100，以及已有扩展DAT的AVBD1600；1600两组重复检查结论。
- [x] 对照布的向上运动、箱体运动、拉伸和穿透，给图像与可复现指标，不把穿透/有限状态称为正确物理结果。

输入适配run_newton_sandwich.py新增--source（默认results/motosim-ipc-fix/cloth_sandwich），按hinge两端及相邻对顶点身份一一映射320条edge属性，验证rest angle/length、膜/质量/惯量/初态不变；不再广播第一条boundary edge的B。所有组源模型SHA256为cdadff5bc1bc527e777dad6bd6e2a074f3e4859b5107346cf53898ef132c0c32，radius/margin均.0005m、dt=.01、121布点、20sweeps、beta1000、阻尼0。Newton本地基点e6ea232a4a6ff52621a6c28192b6b2f34788a0a7，沿用已有soft_avbd.py等本地改动；各run.json记录具体源哈希，不能称官方未修改的Newton。原路径仍无解析box/plane DAT，扩展路径为之前授权的CPU诊断DAT，本轮没有改Newton或VertexLab生产文件。

命令：PYTHONPATH=src .venv/bin/python tests/motosim/run_newton_sandwich.py results/newton-current-bounce/<case>，native1600及repeat加--k-start1600；native100省略；dat1600及repeat加--k-start1600 --extended-dat。5次均完整100帧、无异常终止。只读tests/motosim/analyze_bounce.py产生bounce-summary.json、逐运行bounce-frames.csv、bounce-curves.png和同尺度frame12/13.png。下表峰值窗口统一为第11～20帧，避免把19.5mm的初始悬空布高度算成反弹；拉伸为完整100帧最大值。

| 路径 | 撞击窗口cloth最高点/mm | 最大向上顶点帧差速度/(m/s) | 全程最大边长比 | 最大cloth顶点入箱/mm |
|---|---:|---:|---:|---:|
| 当前VertexLab |14.9348|.378099|1.694074|0|
| VertexLab廉价步长实验 |20.5092|.551832|1.545914|0|
| Newton本地AVBD1600原路径 |81.1868|6.463399|25.651875|7.38605|
| 原路径1600重复 |77.2786|5.627495|16.126160|5.20665|
| Newton本地AVBD100原路径 |13.0126|.858957|6.894658|6.88195|
| Newton AVBD1600+扩展DAT |11.6940|.130441|1.221914|0|
| 扩展DAT1600重复 |11.1644|.064879|1.114097|0|

原1600路径上箱撞击之前已上弹：frame4布9.690mm（低于下箱顶部约10.023mm），frame6最高15.357mm，frame10最高24.625mm；随后frame13最低−36.752mm、最高79.805mm。故它确有更严重向上运动，但伴随明显穿透和拉爆，不能作为正常冲击参考。默认100也穿箱/穿地，不能因其第12帧布低而说更正确。

扩展DAT两次在frame11最高约10.503mm，上箱中心约17.895mm；frame12上箱回升到18.303/18.196mm，布最高11.694/10.751mm，存在小幅上拱/箱体回弹，但没有VertexLab目前的大幅鼓起。两次cloth全程最低10.0108/10.0094mm，顶点入箱观测为0，扩展DAT过程min_start_gap为0/−3.62e-10m。小形变/几何可行不等同于验证力平衡；未新增力诊断，不将其认证为groundtruth。两条路径均非确定：首次逐位分歧均frame5，原路径q最大分量差530.87mm、扩展DAT1.88819mm；因此报告两次范围，不声称逐位复现。重复结果对“原路径严重失稳、补齐DAT后上拱小得多”的分类一致。

结论：该场景在另一接受/局部求解流程下不必出现当前VertexLab的大幅上拱，不能把它直接归为必然的真实冲击响应；但本轮跨实现对照不能独立区分GS/PCG、dual状态点、DAT接受和接触表示各自贡献。MIG-01/06/07保持open。本轮只完成对照，未改生产求解器、未commit、无性能测量。Ruff与git diff --check通过；图像已人工检查。

## 双状态接触历史与RF的撞击因果诊断（2026-10-04）
用户“查”，明确禁止回到DAT覆写trial的失败路线。保持双状态、当前材料/20×5 RF/DAT不变；只读轨迹诊断和完整恢复的单轮隔离，不采用任何新的生产算法。依据dual-state-local-pcg、contact-storage、local-pcg-residual-forwarding及per-color/RF数学定义。
- [x] 在同一撞击帧记录trial/anchor差距、AL前后上下接触法向/切向力与乘子、几何刷新和RF seed/最终方向。
- [x] 核验接触力与AL公式、RF seed使用当前A/f；分离更新点差异、最新AL增量、几何刷新与未完成方向复用的影响。
- [x] 必要的单轮冻结消融完全恢复，不改原轨迹、不回写trial；给证据区分已证实因果与相关，保留未解决项。

诊断合同独立保存在contracts/dual-state-impact-diagnostic.md。tests/motosim/probe_dual_impact.py在当前baseline和cheap两版分别重放frame11/12，入口和出口q/pose均逐位匹配各自完整轨迹。按当前slots的正常力、摩擦锥投影和AL公式独立FP64求值；不读PCG暂存力。基线/cheap的GPU force与CPU最大绝对差3.8592e-6/5.0401e-6N，AL乘子更新差3.6236e-6/3.3561e-6N。RF逐outer核对当前e、f及重新计算Ae的seed x/r恒等式，位移最大差1.1087e-7/2.1824e-8，残差最大差3.0351e-5/3.4388e-5。未发现这些公式的重复累加或旧A误用证据；此检查不是全部算子正确性的独立证明。

最关键的定位是**新进入物理AL响应集合的约束，在已远离anchor的trial上产生大深度响应**。不是DAT/broadphase漏掉候选的证据，也不把每次新primitive身份等同于新物理特征；下面明确区分保留身份和新发布身份，使用同一trial坐标比较刷新前后力，不把位置更新混入geometry差值。

基线frame12 outer11→12：上一轮DAT后soft trial-anchor最大距离15.35394mm。刷新前下箱对布竖直力138.39877N；刷新后947.51948N。旧28个下箱响应中27个保留、1个消失；新113个响应中86个新发布。保留27个竖直力121.632997N，新86个贡献825.886486N，构成这次主要跳变；新组k=1600、lambda=0。把当前全部lambda置零仅作冻结公式求值，下箱/全部mesh竖直力仍为887.816452N，故不能将主跳变归为旧乘子累积。

具体行(kind0,vertex79,triangle203)：lambda=(0,0,0)，k1600N/m。cloth79的trial z=−4.99583mm，anchor z=10.29397mm；对应冻结接触的trial深度15.83013mm，anchor深度仅.328565mm。该行对布向上约25.1153N（含原relaxation与切向分量），完全不需要非零旧乘子。此处depth是原接触公式的radius减法向间隙，不是accepted几何穿透；anchor并未走到trial的位置。该轮RF seed最大向上步仅.716mm，完整local提议19.7908mm，DAT实际允许某顶点向上9.1772mm，cloth最高点由14.22695变20.28283mm。DAT约束非穿透，并不拒绝朝自由方向的过大反弹，也不强制弹性平衡。

廉价步长frame12 outer13→14：同一trial下刷新前mesh竖直力+.105356N，刷新后−137.966818N。之前上箱物理响应0行，刷新后新10行贡献−138.141828N；其lambda均0，最大trial深度8.87319mm。最强行(kind0,vertex51,triangle212)的anchor深度只有.0115029mm，trial深度8.87319mm，k1600。全部lambda置零后总mesh竖直力仍−138.016029N，印证此跳变不依赖旧乘子；对应完整软RHS从前轮AL后.1784N到下轮66.5537N。cheap outer1→2也新发布93个上箱响应贡献−1124.72893N，旧上箱0行。因此只评估当前物理响应集合的cheap评分根本没覆盖下一次集合新增所带来的这一项，不能靠“本轮分值下降”保证外层下降。

AL确实进一步放大响应，但影响因轮而异：baseline outer18同一上箱几何上，trial更新后向下364.4408N，AL后730.8934N；新lambda最大17.6285N，而同一几何的anchor最大depth只有.348mm。下一轮refresh增加17个上箱响应，再增加269.2709N向下力。AL影响已经证实，但它不是上述所有大力的唯一源头；增刚很小，不能把几百N说成beta把k涨到异常量级。

单轮隔离从原生refresh前完整snapshot开始，只回退上一轮mesh lambda增量、mesh k增量、plane AL，或清零RF history；保留当前trial/anchor，执行原refresh/local/AL/DAT一轮后恢复，不在anchor更新AL，不做DAT覆写trial。baseline探针outer12/19、cheap探针outer2/14。每个control分支的原始anchor/trial/body pose和原轨迹对应outer逐位相同；恢复后的整帧出口也逐位相同。诊断初版几何统计FP32/FP64混用导致统计数末位比较不等，已统一FP64并追加原始坐标逐位检查，重新跑过所有隔离，未放宽主状态相等条件。

| baseline frame12 outer12分支 | 初始软RHS L2/N | local最大向上步/mm | DAT后cloth最高点/mm |
|---|---:|---:|---:|
| 原样control |166.400|19.791|20.283|
| 仅去上一轮mesh lambda增量 |149.832|18.056|19.624|
| 仅去上一轮mesh k增量 |166.328|19.790|20.283|
| 仅去上一轮plane AL |160.435|28.551|22.413|
| 清零RF history |166.400|15.217|17.913|

RF清零分支保持5次action，首个recycle作用于零history，随后只有4次普通PCG；不冒充5次普通PCG等价比较。它表明复用历史会改变有限预算方向/上拱幅度，不是证明RF独自制造了外力，也不是支持全程关掉RF。反例：baseline outer19清RF后local最大向上步从22.403增到23.291mm；去最近mesh lambda后则降到.353mm，但accepted最高点反而从16.216升到16.554mm。故残差或trial步变小不等于accepted形态自动改善，单轮结论不外推抓取成功率。

产物：两目录各dual-impact-frame{11,12}.{json,npz}；frame12的dual-impact-attribution-frame12.json/png由tests/motosim/analyze_dual_impact.py从保存数组独立归因，保存全部19次刷新前后分组力账目、最强行的坐标/深度/历史。Ruff、diff check通过。只诊断、无生产修改/性能测量/commit。

最终限定结论：此前“主要可能是AL在trial更新积累了未接受运动的力”不充分，已被本轮新生零lambda响应证据修正。当前可直接跟踪的链路是trial/anchor大分离→anchor附近新发布的接触在trial上已有毫米级至厘米级违反→当轮大响应和方向→部分上行运动被DAT接受；AL放大和RF有限预算方向是后续影响因素。该发现不能推导应改回DAT覆写trial，亦未验证替代双状态设计。MIG-01保持open，抓取路径不变。

### 固定撞击帧入口增加outer（2026-10-04）
用户追问“为什么增加outer没能收敛掉overshoot”。仅延长同一frame12的求解，前11帧维持20×5RF/原输入；保持物理prior、预测和整个outer流程不变，延长至160轮，区分衰减、反复激发与anchor滞后。
- [x] 同一入口延长outer，核对20轮前缀与原轨迹逐位一致。
- [x] 对照20/40/80/160轮的力残差、trial-anchor距离、接触切换、accepted形变及步长，限定结论。

probe_dual_impact.py增加--outer-limit，仅在目标帧入口回放检查通过、取消graph后修改sim.sweeps；cheap诊断trace容量提前扩至160但前11帧仍20轮且q/pose逐位匹配。两个版本各自目标帧原20轮末anchor及body pose也逐位匹配原帧末，之后沿相同序列继续至160。没有重新预测或重置物理prior/AL/RF，没有额外substep。输出两目录dual-impact-frame12-outer160.{json,npz}及attribution对应产物，汇总results/dual-impact-outer-budget.json/png。

| 原版本帧预算 | 最后一轮入口软RHS L2/N | 该轮DAT后cloth最高点/mm | 最大边长比 | soft trial-anchor最大距离/mm |
|---|---:|---:|---:|---:|
|20|176.2631|14.9348|1.69407|15.3886|
|40|.457801|13.9477|1.11078|0|
|80|11.26633|15.0316|1.16490|1.08352|
|160|2.839594|12.4366|1.13695|0|

这是各轮入口残差与该轮末几何，不把两者称同一状态的残差；也不声称160轮后的精确终端非线性残差已测。结果纠正“增加outer完全没有收益”的暗示：严重拉伸和大分离明显减轻，但反复出现反弹，且不单调。41～80轮入口残差范围.20698～164.83267N；81～120为.10885～16.08703N；121～160为.19447～11.49772N。有限160轮不能证明数学上永不收敛。

反复再激发的具体循环（同一frame12，惯性目标固定）：上箱惯性目标由p11+(p11-p10)+g dt²得到center z10.585691mm。第68/69/70轮上箱trial中心19.25536/19.97400/20.58983mm；70轮DAT也接受到20.58983mm。第71轮刷新后上箱物理响应0行、接触力0，local再次提议上箱下移9.989325mm，trial中心到10.60050mm，DAT anchor只到19.43982mm，两者竖直差8.83931mm。该轮入口软RHS仅.312788N。第72轮新发布10个上箱物理响应，lambda全部0，合计对布向下184.10611N，最强一行trial深度12.27991mm而anchor深度.121022mm；新入口软RHS89.52946N。73轮上箱响应33行、对布向下319.96684N；74轮又减为1行。此证据说明接触退出后惯性目标重新驱动大trial步，随后接触重新进入，再次产生大响应，不能把增加outer理解为只迭代消除同一旧误差。

analyze_dual_impact增加当前soft f减去固定trial下mesh刷新力差的诊断：72轮刷新前soft RHS推算.05747N，刷新后89.52946N，mesh改变量L2为89.52855N。该前值是分量扣除推算，非额外一次全装配读数；单独记录避免混淆。66轮相同诊断3.64873→147.01778N，78轮14.59919→123.55145N，说明再激发延续到较晚outer。没有改接触集作反事实求解，也没有断言所有晚期震荡都来自这一项。

廉价步长版同入口延长也有收益但不清除全部上拱：20/40/80/160轮cloth最高19.6827/16.8223/16.0967/16.4240mm，最大边长比1.54591/1.11536/1.08093/1.03740，入口软RHS13.93494/22.41682/.211429/.788296N。不能把拉伸改善等同于最大高度必然回到Newton结果；当前帧入口已经继承该版本此前的位移/速度，该实验不改前11帧。

结论：当前外层的接触发布/退出、完整trial步和AL更新没有由本实现保证统一残差单调下降；上述循环实测存在，增加outer主要缓解并等待振荡衰减，不能保证在几十轮内稳定消除过冲。此为已观测机制，不是收敛性定理或已验证修复方案。保持双状态及抓取路线；本轮无生产改动、无性能测量/commit，MIG-01仍open。Ruff及git diff --check通过。

### 零响应曲率与slot持久性的区分（2026-10-04）
用户追问零力是否被移出Hessian、持久接触为何反复进出。只查生产代码，无算法修改。
- [x] 查清零响应曲率分支与物理记录退役的独立条件，并映射至70→71轮证据。
tile_contact_slots.py:448附近active=dot(fc,normal)>0；false时ContactResponse通道3/4均为0。tile_contact_action.py:65–67使用这两个系数组装作用，故保留记录的零法向响应也不贡献当前接触曲率，但该力判断本身不退役记录。
记录生命周期是另一路：retained_dat/grouped_cache.py的物理geometry导入原tile_contact_geometry.make_slot_geometry，contact_dedup同样沿原emit_pair发布；tile_contact_geometry.py:156要求anchor distance<settings[1]（当前margin=.5mm）。未发布旧slot的Seen不等于当前epoch，tile_contact_slots.py:240–251将其退役并归还free槽；publish_geometry的新生分支重置lambda和初始k，不因为旧lambda非零而绕过距离筛选。当前“持久slot”只对连续命中且身份/法向匹配的接触保存历史，不是物理步内所有曾出现接触一直保留。
baseline frame12第70轮上箱记录36行（10行受载）、第71轮记录0行，所以该次是记录集本身退出，不只是留下36行但Hessian系数清零。零力曲率清零与几何退役都会让对应曲率消失，须分别报告。之前只说“退出”没有区分两层，当前证据不支持声称已经做了全物理步持久约束集合；是否应改生命周期/曲率策略不由本次问答自动授权。MIG-01仍open。

### 接触 episode 持久化（2026-10-04，用户授权）
请求：改成持久化，参考 MotoSim 每多少轮没有才退役。
- [x] 查 MotoSim 默认生命周期：settings.hpp Outer decay_factor=.9、prune_threshold=.01；device_active_set.cu update_contact_episode_gamma 在张开且零法向力时衰减，闭合/受载或再次 CCD 命中续期；44 次连续衰减后低于阈值。
- [x] 在原稳定 slot 路径实现 operative persistence，纳入 geometry/CSR/AL，不只缓存身份。
- [x] 验证退役阈值、续期、warmstart、去重、图恢复及确定性。
- [x] 复测 sandwich 与抓取，Nsight 测额外开销；区分生命周期改正和 overshoot 是否解决。
范围：保持 AVBD 力律/零力曲率分支、trial/anchor、材料/预算/RF/DAT 不变。参考 contact-storage、nonlocal-pipeline、dual-state-local-pcg 合同及 runtime 数学。MotoSim 的 episode gamma 单独拥有，不复用 AVBD warmstart gamma。

实现：新增slot episode FP32数组；finish融合更新，不增加dual kernel。physical refresh增加一遍previous live几何重算，当前candidate按旧live identity避免重复发布；dedup对存续和新生并集选代表。原retire/birth、确定性CSR排序、force law和DAT沿用。未扩展检测半径、未增加搜索，geometry在anchor，episode force/gap见证用AL trial端点；由于AVBD采用anchor冻结几何，gap是原冻结线性约束gap，不声称与MotoSim非线性接触流形完全相同。被等价代表替代的旧primitive仍立即退役，防止保留重复响应。

已验证：check_contact_persistence.py W1/W8，43轮不退役、44轮后下一refresh退役；新检出/闭合/正力续期，未检出但存续记录仍进入degrees和response；零力response三个力和两个曲率通道全零，first warmstart仅一次，已到期但新检出不重置k，CUDA Graph重复衰减。results/contact-persistence/lifecycle.json。

场景结果（未更改输入/预算）：
- sandwich 100帧20×5RF完整完成，无布顶点进入盒子/穿地，材料audit失败。旧最大边长比1.694074（f12），新2.844990（f12）；f12最高点14.9348→22.2175mm，撞击后全程最高14.9348→29.6993mm（新f72）。持久化未解决overshoot，不能关闭MIG-01。results/contact-persistence/sandwich及comparison.json。
- 原高刚度grasp-high-stiffness-v1，20×5RF、dt1/120、204帧验收通过；physics SHA256仍9959d822bdf9ef5122140780b293c59710747f37055f15ddce63a580de67358a。156..204每帧双侧承载49/49，原布片最低245.356mm，无手指tet翻转/根部误差。最大布边拉伸比1.92405，末帧p99=1.02158；量化验收通过不表示已完成视觉审查或所有形变物理性保证。results/contact-persistence/grasp。

性能：Nsight Systems，保留修改前src快照results/contact-persistence/before，前后独立进程恢复同一results/cheap-trial-current-capture.npz（当前IPC修复后的sandwich frame10），W1、20×5RF、6次graph replay、steady，未开cheap-trial。旧capture无episode字段，profile恢复时为已有live slot初始化完整episode=1，free槽内容不消费。eager/graph kernel签名序列逐一校验，graph重复输出逐位一致。
|6次中位数|修改前/ms|持久化/ms|
|---|---:|---:|
|NVTX整帧含launch/sync|8.102918|9.644056|
|GPU首尾kernel跨度|7.800292|9.299154|
|kernel合计|6.245647|7.024481|
|contact_refresh kernel合计|.302241|.406224|
|其中persistent geometry|0|.078289|
新增20个kernel（每outer一个），1536→1556。整帧实测+19.0%，不能称免费；contact_refresh新增约.104ms，剩余差异包含接触集合/轨迹改变后的后续工作与系统抖动。六次整帧原范围7.646..8.682ms，新8.468..14.890ms，不把单点或差值当纯kernel开销；本轮只测W1该撞击入口，不外推W8或6603点抓取。完整原始trace/sqlite/逐range归因和timing-summary.json均保留。

其他回归：check_contact_features（VV/VE各128旋转、W8重复、每组4种追加排列）通过；check_response_dedup W1/W8各12排列、不同法向/距离、空批通过；check_vbd_dat原生VBD两sweep、8colors、3次graph replay通过，DAT调用数和reference保持断言通过。Ruff及diff check通过。

最终补充：two_gripper_grasping 408帧完整通过solver与独立geometry audit，最大边长比1.203371、面积比.784836..1.253907，无布顶点进入盒子；sandwich第二次独立100帧run的q/pose与第一次逐位相同。results/contact-persistence/two-gripper及repeat-check.json。本次授权的持久化改动与验证完成；MIG-01撞击形变仍open，当前持久化版sandwich形变更大，未宣称修复、未改力律/材料/预算或引入其他globalization，未commit。

### 持久化后形变变大的归因（2026-10-04）
用户问“为啥”。仅诊断，不继续改生产力律/求解器。
- [x] 回放当前持久化sandwich f12，校验轨迹一致，区分存续/新增、lambda/k、零响应到受载的切换。
- [x] 用定量证据解释直接机制，不能仅凭前后结果宣称根因。

f12诊断结果：`tests/motosim/probe_dual_impact.py results/contact-persistence/sandwich --frame 12`回放前11帧以及第12帧逐位一致，GPU入口force与FP64原力律、AL endpoint更新、RF恒等式均通过既有断言。生产无修改。保存dual-impact-frame12.{json,npz}。

对每轮当前geometry和preAL state，在上一轮trial（本轮local入口）及本轮trial endpoint各求一次原response；完整primitive身份与前轮比较识别存续。以anchor最近点距离>=原margin=.5mm标记仅因持久化而保留的行。所有距离/力均由保存数组独立算出，非重新求解；`persistent-activation.json`和`retained-only-activation.json`记录完整分类。

直接证据：f12 outer19共225行，全部225均为前轮已有身份，212行在anchor检测margin以外。57个上箱—布存续行入口fn恰为0（故生产曲率通道均0），全在margin以外；同一几何/同一lambda,k下，local完整trial步后合计对布向下526.206878N。这些行k最大1646.638N/m，仅比1600初始值高2.915%，最大trial冻结约束违反12.6864mm，anchor距离最大5.59643mm。该轮soft固定线性系统残差25.600824→1.021102N，但这不含新激活响应的非线性重装配。outer20另有47个margin外保留的下箱—布行由入口fn=0变成对布向上267.083691N（全部53个原有下箱新激活行合计276.831509N）；上轮大下压力在下一轮又大幅消失/反向纠正。

同样过程不是只挑一轮：outer7/12/14 margin外上箱存续行新激活42/42/54行，endpoint对布向下101.281981/295.509170/444.967892N；对应全部上箱零转正行46/43/54行。当前完整列表保留并未防止force-active set切换。零力保留记录进入CSR，但其当轮Hessian贡献为0；PCG只解入口冻结切线，不会在5个inner内重装新激活曲率。AL之后保存的响应又进入下轮；DAT仅截断anchor，未截断trial。这些新增保留行在旧距离筛选下不会进入同状态的当轮物理装配/AL，因此持久化确实多保留了一批可在完整trial步后大幅激活的响应。

限定：以上直接确认“记录保留但曲率为零→完整trial跨激活拐点→大反力”的实际循环及持久化额外行贡献；不是证明所有帧形变增量/最终2.84499边长比都由这些特定晚期outer独自造成。完整前后运行f12入口已不同，不能冒充同入口受控ablation。不能把恶化归因为k无限增大（样例k仅+2.9%），也不能把固定线性残差低称为非线性已收敛。持久化解决身份即时退役，未解决冻结切线越过激活区的问题。当前诊断完成，MIG-01仍open。

### 补齐MotoSim持久接触的求解权重（2026-10-04，用户纠正授权）
用户指出只参考了一半。上一版只迁移episode退役，把episode明确规定为不影响装配，遗漏了所参考global-only ScalarPdal的求解权重和法向曲率；先前称零力保留曲率为“虚假曲率”不适用于该primal-dual系统。
- [x] 阅读默认ScalarPdal的projection、primal factor、Schur action/RHS及gamma用途，并区分其AVBD分支。
- [x] 补齐当前持久mesh slot的episode加权响应及完整法向曲率，统一assembly、preconditioner、action；保留AVBD乘子/摩擦更新、DAT和双状态。
- [ ] 用显式primal-dual消元参考验证两种分支及零力不产生吸引力；复测sandwich/抓取/性能。

源码核对结果：MotoSim settings.hpp默认GlobalOnlyContactModel::ScalarPdal，不是其独立AVBD分支。contact/pdal.cu:linearize_projection 使用gamma同时加权projection correction和dual diagonal；令投影导数d取0/1，则primal normal block为gamma*rho*(1-d) JᵀJ，cross=-gamma*d*J，dual diagonal=gamma/rho；mas/primal_schur.cu的加法消元给总法向块gamma*rho*JᵀJ，RHS为gamma*max(0,lambda-rho*c)Jᵀ。因此零力d=0仍有法向曲率，受力d=1通过Schur补齐；并非把同一个惩罚能量的精确Hessian强行改为常数。其摩擦用历史摩擦载荷和平滑范数，与本项目AVBD投影摩擦不同。其AVBD/local_stiffness.cuh也有独立Eq14分支，不能混称两者。

此次代码在原response内补齐mesh slot法向块与统一episode权重；不新增launch/存储，force通道与alpha/beta一起加权；AL存储仍是未加权原AVBD投影lambda。当前为未提交实现，不能宣称已经完整移植ScalarPdal（解析plane、摩擦、AL/globalization未整体替换）。生产默认当前包含此修改，以下抓取回归失败须解决才能验收。

验证：更新check_contact_persistence，W1/W8 lifetime仍通过；新增128组显式2x2 primal-dual block消元，active/inactive法向matrix+RHS核对GPU、gamma减半使全部响应系数/力逐位减半、无拉力、原AVBD摩擦锥检查通过。初次测试的“负depth必定零力”断言失败是测试输入lambda可能大于k*|depth|，已改用保证投影自变量负的输入，未改生产来通过。weighted-lifecycle.json。probe_dual_impact采样episode；初始化force按加权响应核对，AL单独按未加权更新核对，防止把二者混淆。

场景：weighted-sandwich100帧通过runner与geometry/material audit，max边长比1.092869、area .923079..1.043886、无顶点进入box。f12 probe入口出口逐位一致且原力/AL/RF公式断言通过，后几轮trial-anchor距离为0。相较上一版2.84499明显改善，但不能因此认定所有材料/抓取通过。

weighted-grasp204帧仍能抬布，保持期49/49双侧承载，布片最低223.591mm；但129帧起出现手指tet翻转，最大17个，最大布边长比9.735764，完整验收FAIL，不能取“夹住了”冒充成功。未修改迭代数/材料/dt/RF来掩盖回归。

Nsight W1相同f10 capture、6次steady graph：整帧中位7.429627ms、GPU span7.204960ms、kernel sum5.492881ms，1556kernels（与仅持久化版相同）；六次整帧7.154..7.835ms。该入口下没有额外launch，轨迹/接触集合变化，不能把前后整帧差全部当response算术速度差；未外推大抓取或W8性能。

另查到仅带显式body双状态启用response dedup，原软指路径没有该筛选。按独立persistent-contact-dedup-check合同，在当前weighted源码上用测试wrapper为软指启用已有去重，复跑204帧；未改生产默认去重范围，结果待验。不在结果出来前声称这是回归根因。

软指去重隔离对照weighted-dedup-grasp结果：204帧完成、保持期49/49承载，但最大17翻转tet、max边长比7.71450、曾有4.558mm根部误差，验收仍FAIL。没有把该去重扩展推入生产，也不能称其为已证实根因。当前补齐法向块验证通过、sandwich改善，但通用抓取回归未通过，最后一项验收与MIG-01/抓取回归仍open，未commit。后续不得把这版称为完整MotoSim ScalarPdal，更不得只选择sandwich结果报告成功。

### 抓取局部异常拉伸定位（2026-10-04）
用户接受翻转作为观测而非本轮否决条件，要求查为何布边拉伸这么大。只进行诊断，不修改生产接触公式、预算、材料或DAT。
- [x] 扫描weighted-grasp保存轨迹，定位最大边及首次异常帧。
- [x] 原输入确定性回放，逐outer区分trial提议、AL更新与anchor接受，追踪实际限制候选。
- [x] 记录直接机制、已证实原因及未证实因素；不以翻转相关性代替因果证据。
参考grasp-input、dual-state-local-pcg、contact-storage、dual-state-impact-diagnostic及既有DAT数学。静态扫描最大值f151，public边379–380，rest5mm，anchor48.678821mm、trial10.622622mm；端点379 trial-anchor=0，380=38.142850mm。首次全局边长比>2在f131，最终该边比1.50516；峰值帧40条边>2、11条>5。原始scan保存weighted-grasp/stretch-scan.npz。

诊断完成：新增只读probe_grasp_stretch.py，从原weighted-grasp有效输入重放1..151帧，每帧anchor与trial均逐位核对保存轨迹；128/129/130/131/151帧仅移除graph执行观察hooks，不改计算。逐outer保存local入口RHS、当前GPU ContactResponse及实际slot几何、pre-DAT anchor/trial、真实DAT候选/geometry/factors、accepted anchor。原始stretch-probe.{npz,json}和日志保存同目录。

analyze_grasp_stretch.py独立重算实际限制对的分离平面、hit与factor，FP64重算与GPU fraction误差在2e-5绝对容差内。四个直接证据：
- f128 o20 vertex380因纯布自接触VT(vertex304,triangle380/455/454)限制至.1442299。该帧提交态无tet翻转，说明异常截断并不需要先发生已提交翻转。
- f131 o20，布边231–306的trial边长5.041112mm、DAT后12.758745mm（rest5mm）；231接受1，306接受.024589693。最小候选是右指vertex6126对布triangle306/381/380，起始最近点间距.233549mm。四点trial提议竖直位移分别7.243929、8.120813、7.750015、6.228704mm，固定分离平面对各点独立限步。
- f151 o20，379–380在DAT前anchor边长48.521242mm，trial目标10.622622mm，DAT后48.678821mm。379接受1，380接受.017644342；380提议竖直移动38.589401mm，但只接受约.680885mm，最终trial-anchor差38.142850mm。实际限制候选EE：右指edge6371–6469与布edge381–380，anchor边间距.096486mm。该轮local入口顶点380的全部mesh contact GPU力加权合计严格为[0,0,0]N，仍有15个非零支持持久contact行；所以该峰值局部锁住不是物理接触力直接产生黏着。
- 同一f151迭代序列o1→o20，trial379–380边长27.53→10.62mm，accepted边35.20→48.68mm。弹性求解在trial上缩短边，DAT两端不同接受率却让anchor边继续增长；不是只测一个峰值快照。

对上述限制pair按全量trial线性运动构造四点共面性三次多项式，9个时间采样与直接行列式核对；f128/129/131/151四个样本均在[0,1]内无实根。f131根为-16.9897,-10.1505,-2.92417；f151根为-2.55767,-.128470,1.07205。因此这些特定pair的同步完整运动不发生零厚度相交，但DAT固定半空间仍有截断。这是浮点数值个案证据，不是鲁棒全网格CCD证书，也不证明有厚度间隙全程满足，更不能据此跳过DAT。其余pair及不同逐点接受时间可能仍需约束。

直接机制已确认：DAT对协同提议的逐顶点保守截断→相邻端点接受量悬殊→anchor布边异常拉长；有限outer内trial上的弹性纠正未被anchor等量接受→跨帧累计，之后提交态又进入下一帧惯性预测。f131 trial局部比1.00822而anchor2.55175，f151局部2.12452而anchor9.73576。不能称trial整体已经收敛（f151最终入口线性RHS9.0921N、末递推残差13.8299N；其余trial布边也有形变）。这解释巨大局部拉伸如何产生，不是证明新episode加权/零力法向块中某一项独自触发了最初轨迹分岔；这一更早触发因素未隔离，不能把“两套方法混用”作为已证实根因。

[x] 本轮三个诊断步骤完成；MIG-01/抓取形变修复仍open。未改生产算法、输入、预算或DAT，未回退当前weighted版本、未commit。图stretch-attribution.png分别展示逐帧和同帧逐outer的trial/anchor边长。诊断代码ruff及diff check通过；所有原始结果保留。用户本轮接受翻转，不再仅以翻转否决当前版本。

用户要求图示解释截断：生成dat-plane-explanation.png，上排明确为单pair二维同向运动原理示意，不冒充真实局部网格；下排使用f131/o20/vertex306真实法向数据：起点到分离平面.22207345mm，trial法向前进7.67644161mm，实际接受.18876488mm，fraction=.024589693。平面基于本轮参考几何和提议分配间隙，本次截断期间固定，下一轮重建；没有声称所有outer使用永久世界固定平面。真实vertex6126因其他候选也只接受.025160864，示意手指可走仅表示该单pair不限制其离开平面的方向，不能当整场景结果。无生产修改。

### 面向双状态修改DAT（2026-10-04，用户授权）
用户指出DAT并非为双状态设计，要求修改以适配双状态。
- [x] 建立anchor→trial同步相对运动的接受规则，明确不同接触对之间接受量的兼容性，避免直接移动平面后漏碰撞。
- [x] 先在已定位限制样本验证共同运动、相向运动、被第三个约束阻挡的运动，再接入原有候选/anchor通路。
- [x] 原20×5RF/高刚度材料抓取与sandwich复测；检查碰撞、异常拉伸、Nsight开销。
保留trial独立、anchor负责几何/提交、AL/friction及当前episode响应；禁止DAT覆写trial，禁止通过材料或迭代数改变掩盖问题。先做隔离数值设计验证，验证前不把新规则推入生产或更改旧算法数学。原生VBD路径不随本任务重设计。

隔离原型采用从零单调释放接受系数（非从全步逐步缩小），避免第三方后续限步破坏已允许的共同运动。四pass的每个结果在初始分离/精确算术条件下均可行，推导和授权定义记录dual-state-dat数学，生产接入接口为dual-state-dat-acceptance合同。原prototype仍多计算一次旧截断然后丢弃，计时不能冒充已优化生产。

第一轮新抓取f64拒绝：两条cloth边230–229与4–79真实FP64最近距离.003113442mm，FP32分离法向[.00613349,.9997589,-.02108387]产生最差初始投影-.003660361mm；局部原点FP64最近点法向[.00758221,.9997491,-.02107736]四组投影全为+.003113442mm。已定位数值法向失效，未放宽检测或忽略status。仅在负投影时重算候选法向后完成204帧。

隔离relative-grasp-p4-refined：同physics SHA9959d822、20×5RF dt1/120，hold49/49，min patch244.97918mm，maxedge1.5196153（旧weighted9.735764），0翻转、0root误差；未以参数或预算降低标准。relative-sandwich-p4完成100帧且runner/独立geometry-material audit通过。W1/W8 check_relative_dat：共同运动第二pass完整释放；相向运动保留间隙；第三方限步正确传播；八pass逐次可行且单调，反转候选顺序逐位一致。当前准备接入原RetainedDAT、删除多余旧截断计算并复测graph/性能。


生产接入完成：RetainedDAT使用RelativeAcceptance，四次几何接受传播后原anchor仅发布一次；关闭旧geometry融合body截断并删除重复truncate/plane调用，不再计算旧因子后丢弃。新增工作区纳入batch snapshot/reset，status32拒绝无效初始分离；原生VBD接受路径不变。run manifest标记relative-motion-monotone-4-pass。AVBD/episode/friction/RF和trial独立性不变。

当前生产验证：
- dual-dat-grasp与dual-dat-grasp-repeat两次完整204帧：physics SHA256为9959d822bdf9ef5122140780b293c59710747f37055f15ddce63a580de67358a，20×5RF、dt1/120。两次q/trial全轨迹逐位相同；hold49/49、min patch244.979181mm、maxedge1.519615300、末帧p99=1.01992053、0tet翻转、0root误差。与旧weighted9.735764相比巨大局部拉伸显著消除，但1.52仍不是严格不可伸长或全部形变物理正确的证明。完整视频grasp-full-204.mp4已渲染，检查f132图像没有旧巨大尖刺；没有声称逐帧人工看完视频。
- dual-dat-sandwich100帧runner及独立geometry/material audit通过，maxedge1.116160512、area .8837834..1.12169695、box内布顶点0。
- check_relative_dat W1/W8：共同平移、相向、第三方限制、接触链、单调/每pass分离以及候选反转确定性通过。dual-dat-w8.json为完整solver W8短程2outer×5inner、dt1/480，40次真实motion检查，独立系数oracle最大误差4.2549854e-8；graph三次回放q/trial/anchor/velocity/RF history逐位一致，history/world failure隔离通过。不是W8全204帧或W8性能结果。
- 最后单位尺度容差/非有限法向检查整理后，重复完整抓取仍逐位相同。radius oracle用模型dat_gamma，避免测试固定写死.85。

Nsight Systems配对结果：修改前源码快照relative-before，修改后当前src，各恢复相同sandwich f10 capture（results/cheap-trial-current-capture.npz），W1、20×5RF，steady 6次graph replay，eager/graph全部kernel签名匹配，重复输出逐位一致。Nsight原始trace、sqlite及每range归因保存dual-dat-before/after-*，汇总dual-dat-timing-summary.json。该入口比较包含新接受轨迹改变后的下游成本，不视为纯单kernel差值。

|6次中位数|旧固定平面/ms|双状态相对接受/ms|
|---|---:|---:|
|NVTX整帧（launch/sync在内）|7.938951|10.498200|
|GPU首尾kernel跨度|7.677811|10.219516|
|kernel合计|5.961443|8.183388|
|DAT全部子阶段kernel合计|1.444495|3.494684|
|其中新相对接受|无独立阶段|2.201565|

整帧增加32.24%，kernel数1556→1745（21次接受，每次净增9）。旧rigid截断融合在geometry中，归因表没有独立truncate行，不能据此说旧截断0成本。新接受累计2.201565ms/帧≈.104836ms/调用。旧整帧范围7.115551..8.534387ms，新9.423684..10.866266ms；没有把这次W1 sandwich数值外推到6603点抓取或8world。

本轮双状态DAT改造和上述验收完成；性能有明确回退，尚未优化到原固定平面接受的成本。当前抓取回归通过；MIG-01的通用迁移问题继续保留open，不将这些有限场景结果扩展为所有碰撞/形变已解决。没有更改材料/迭代数、没有将DAT回写trial或添加全局标量回溯，未commit。

### 双状态DAT性能审查与改进（2026-10-04，用户授权）
用户明确拒绝性能退步，要求审查设计并改进。保留已验证四pass相对接受数学、双状态/材料/物理预算；不靠减少pass或退回固定平面取得速度。
- [x] 依据Nsight定位新增计算、往返、同步及可消除的工作。
- [x] 改进实现，验证与原四pass规则一致、有限pass可行性和确定性。
- [x] 完整抓取/sandwich回归并进行Nsight配对，报告相对旧固定平面与原相对接受成本。
依据dual-state-dat-acceptance、dual-state-local-pcg、dual-state-dat math；原四pass源码保存relative-unoptimized。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DAT-P01 | high | 每个跨侧条件都写全局atomic_min，即使允许全步也写；刚体大量proxy竞争同一个body地址 | tile_relative_accept.py末尾无bound<1判断；Nsight传播63calls累计1.166ms，准备21calls .674ms，向量105calls仅.088ms | 跳过恒等min，合并同一pair重复endpoint归约；仅必要时执行除法 | done | |
| DAT-P02 | medium | 缓存传播每pass重算FP64预算与除法，初始化/重置/发布分离带来189个净新增kernel | dual-dat-after-graph.json；四pass×21，1745vs1556 kernels | 先测精确等价减少工作，再决定是否需要压缩表示/融合；不破坏全局pass屏障 | done | |

逐项实测（同sandwich f10输入，Nsight六次）：跳过恒等原子写入/候选内归约后相对接受中位1.217569ms；首次压缩活动候选后.685265ms，整帧8.352168ms。该阶段与原双状态实现的同入口q/pose逐位一致，完整204帧q/trial也逐位一致（dual-dat-optimized-grasp-equivalence.json），表明主要收益来自去掉无效约束传播，非物理路径变化。复用预检间隙并未带来可辨认GPU收益（.685032ms），不将其夸大为优化主因。

后三次传播融合为world专属shared双缓冲后，kernel数1745→1619，接受阶段.656272ms；不是0.6ms都属于launch，新首遍准备仍占大头。静态extent<=8192使用至多64KiB shared，其他规模沿用多block同步实现同一映射。TileLang默认自动barrier在原子分支给出hoisting警告，改用已有显式屏障编译策略，所有shared producer/consumer边界手动同步；不允许依赖有警告的隐式barrier。

进一步用有向舍入FP32表达传播上界（几何/法向FP64保留）。该变化不再保证与原FP64预算逐位相同，已明确告知并重新完整跑场景：dual-dat-fast-grasp204帧通过，hold49/49，min patch245.259705mm、maxedge1.283893054、0tet翻转、0root误差。材料/预算/physics hash不变。不能将因ULP差异造成的轨迹变化称为提高物理精度。

最终验收发现中间优化的回归：dual-dat-final-sandwich runner通过且inside box=0，但min area=.559779<.6，material audit失败，maxedge1.231819。不得仅凭solver通过交付。此前仅传播预算使用FP32的dual-dat-fast-sandwich通过，min area=.939994；中间还将方向/曲线系数改为向下舍入FP32。现恢复所有待定/可能限步候选的FP64方向和曲线系数，只在先验证明不限制的快速证书中使用FP32上下界；不修改验收阈值、材料或迭代。此为恢复已验证数值精度，尚待当前完整回归确认，不能先声明为已证实唯一原因。

恢复方向系数精度后：dual-dat-final-precise-sandwich100帧与先前通过的dual-dat-fast-sandwich q/pose全轨迹逐位一致，audit全部通过，min area=.939994276、maxedge1.089584827、inside box=0。这证实本次回归由方向/曲线系数低精度改动触发，已经撤回；不能将其扩大解释为所有浮点轨迹敏感性的完整原因。当前优化保留传播预算的有向舍入，并保留不限制候选的低成本证书。

最终完整抓取dual-dat-final-precise-grasp：20×5RF、dt1/120、physics SHA9959d822不变，204帧PASS；hold49/49、min patch245.259705mm、maxedge1.283893054、0tet翻转、0root误差。与同一预算FP32、精确方向系数的dual-dat-fast-grasp q/trial全轨迹逐位一致（dual-dat-precise-grasp-equivalence.json）。恢复精度没有丢掉候选压缩/几何融合/共享传播优化。

最终Nsight：dual-dat-final-precise-w1 trace/sqlite及每range归因，W1同sandwich f10输入、20×5RF、6次steady graph，eager/graph所有kernel签名对齐，重复输出逐位相同。最终结果与本轮重测旧fixed版本如下；原初始双状态数据列作优化幅度对照。

|六次中位数|旧固定平面（本轮重测）|原初始双状态|最终双状态|
|---|---:|---:|---:|
|整帧NVTX/ms|7.796977|10.498200|7.556024|
|GPU首尾跨度/ms|7.556190|10.219516|7.264159|
|kernel合计/ms|5.820522|8.183388|5.688726|
|DAT标记下kernel合计/ms|1.444592|3.494684|1.624885|
|kernel数|1556|1745|1598|

当前整帧回到原测量水平，相对最初双状态中位耗时下降28.0%；DAT合计下降53.5%。DAT本身仍比旧算法多.180293ms，未宣称单独DAT零额外工作。最终独立relative_accept .118528ms只包含剩余传播，首次准备已经融合在geometry中，禁止拿.118528对比旧2.201565声称消掉95%成本。旧整帧范围7.285253..8.393000，最终7.474100..7.941899，范围重叠；不宣称相对旧版3%的中位差是稳定加速，更不外推W8/大抓取性能。报告的是同输入整步结果，接触轨迹改变后的下游成本也在内。

最终全部验证完成：dual-dat-final-precise-contracts包含8192条随机约束×6pass、FP64上界oracle最大接受量差1.4175202101e-7（均在保守侧）、单调性、真实投影核对、W1/W8共同/相向/第三方/链式约束、共享融合与逐pass执行逐位一致、候选排列逐位一致。dual-dat-final-precise-w8为真实fixture W8、2outer×5inner、dt1/480：40次实际位移检查，独立系数oracle maxerr1.2937582627e-7；3次graph replay的q/trial/anchor/velocity/RF history误差全部0，history与失败world隔离、禁止额外搜索通过。此项是正确性/图回放验证，未计W8性能或全204帧。

代码使用一个准备宏和一个接受宏，几何融合与独立数学测试复用；大型extent沿用相同算子的多block实现。移除小模型不调用的独立prepare/reset/publish kernel编译；整理传播预算的SSA变量命名，消除不可变变量重绑定警告，算术操作次序不变。Ruff与git diff --check通过。

本轮性能审查/实现/指定回归完成；没有降低材料/outer/inner/pass预算，没有改trial/anchor职责或AVBD力律。当前W1测量整帧无原32%回退；DAT核算仍+.18ms，其他规模性能未验证，不能推广为所有场景绝对零开销。通用迁移MIG-01未因此关闭；未commit。

### 局部坐标系简化审查（2026-10-04）

用户不接受固定四轮传播，要求按接触特征局部坐标系构造更简洁的方法。
- [x] 区分随动平面的约束表示与多接触下的位移协调；检查直接使用trial特征运动是否充分。
- [x] 建立并验证无需固定四轮的独立双阶段实验，见下节；生产仍未采纳。

检查dual-state-dat数学定义。移动分隔平面并消去其位置，得到相对间隙不等式，但这不自动给出独立单遍截断算法。最小一维反例：anchor A=0、B=1、固定C=2；trial位移A=B=10、C=0。AB的trial共同运动保持间隙1，不限步；BC以gamma=.85限制B的alpha=.085。若独立归约只缩小B，最终AB间隙=-8.15。Python标量核验得到上述结果。该反例仅否定按完整trial随动后独立截断的简单规则，不否定其他局部坐标系算法，也不证明必须四轮。当前四轮仍是预算选择；不能把表示简化等同于已解决共享顶点/刚体受第三方约束的协调问题。

### 双阶段移动平面实验（2026-10-04，用户授权试验）
- [x] 独立合同dat-moving-plane-experiment.md先定义流程、保守曲线投影、数值范围和生产隔离。
- [x] 实现一次独立DAT预算加一次终点平面放宽，不撤销alpha0。
- [x] 数学/GPU确定性验证，完整204帧高刚度抓取和100帧sandwich。
- [x] Nsight同capture与四pass对照，记录全部DAT和整帧成本。
第一阶段复用当前几何融合的第一pass，不伪称历史旧DAT执行结果；不更改主合同或生产默认。

实现仅位于tests/motosim/moving_plane_dat.py、run_moving_plane.py、check_moving_plane.py；复用生产搜索与第一pass，在显式实验安装后将剩余三次传播替换为一次移动平面放宽。没有改src、生产默认或物理参数。本次平面不是固定取中点：在安全投影区间内按两侧剩余最大闭合需求分配；双方各保留(1-gamma)*初始特征间隙/2，避免把gamma再乘到共同运动上。这样单纯共同平移可在第二阶段完整释放，同时仍不撤销第三方确定的安全量。该选择写入独立实验合同；一旦存在长接触链，仍不保证全部释放。

验证命令（CUDA_HOME=/home/harper/miniconda3，PATH加入其bin，TILELANG_CACHE_DIR=results/grasp-20x5/cache）：
- .venv/bin/python tests/motosim/check_moving_plane.py；最终日志moving-plane-contracts-final.log。W1/W8共同运动、相向、第三方上限、链式约束、候选逆序逐位一致；48个随机VT/EE fixture×W8；独立FP64平面oracle；基准接受量不降低、真实投影分离；每fixture三次graph replay逐位一致。另有一刚体旋转triangle共享body系数，保守曲线系数检查及101个运动时刻的实际投影核对。不是完整刚体CCD证书。
- .venv/bin/python tests/motosim/run_moving_plane.py grasp --output results/contact-persistence/moving-plane-grasp；204帧、20×5RF、dt1/120、1substep、grasp-high-stiffness-v1及physics SHA9959d822bdf9ef5122140780b293c59710747f37055f15ddce63a580de67358a不变。PASS，49/49双侧夹持，min hold patch245.257664mm，maxedge1.291750126，末帧p99=1.020877455，0tet翻转/0root误差。四pass参考maxedge1.283893054，不能宣称该实验减少了全部伸长。
- .venv/bin/python tests/motosim/run_moving_plane.py motosim cloth_sandwich --output results/contact-persistence/moving-plane-sandwich --frames 100；runner及tests/motosim/audit.py均通过。box内部布顶点深度0，maxedge1.084540844，minarea.959196508，maxarea1.076125979。
- render_dual_state_grasp生成moving-plane-grasp/grasp-full-204.mp4，205幅包含初态。检查f132图像未见旧巨大拉伸尖刺；未声称逐帧人工完整观看。

Nsight本轮重新测四pass与两阶段，同sandwich f10 capture、W1、20×5RF、6次独立恢复steady graph replay；逐kernel签名/执行顺序匹配eager。原始moving-plane-four-pass-repeat与moving-plane-two-stage trace/sqlite/graph*.json，汇总moving-plane-timing-summary.json：

|六次中位数|四pass本轮重测|双阶段移动平面|
|---|---:|---:|
|整帧NVTX/ms|7.980514|8.158017|
|GPU首尾/ms|7.537319|7.789655|
|GPU kernel合计/ms|5.844271|6.033134|
|全部DAT核合计/ms|1.771668|1.683679|
|剩余接受核/ms|.120994|.233393|
|kernel数|1598|1598|

整帧区间四pass7.761454..8.478591ms，两阶段7.736521..9.059186ms，存在重叠，不主张整帧加速；单独移动平面核比缓存三pass传播多.1124ms/帧，FP64参考投影重读/平面构造是新增工作。全部DAT的下降同时包含候选轨迹及波动，不能用它掩盖新接受核变慢。虽然没有循环，原三pass原本已融合成同一个kernel，因此kernel数未减少。W8这里只验证小数学fixture，没有声称完整W8场景性能。GPU测试和profiling串行执行。

本次“试试”完成，场景通过且安全依据在所列数学假设内成立；没有证明彻底消除locking、达到最大接受量或获得性能收益。独立实验保留，生产四pass未替换，未commit。Ruff和git diff --check通过。

### 双阶段实验的几何重读与融合审查（2026-10-04）
用户询问为何重读几何、是否可融合。本次只审查设计，未更改算法/实现。
- [x] 检查第二阶段输入是否变化、重复工作和同步依赖。
结论：moving_plane_dat.make_shift每活动候选从reference重新gather四个位置并读Geometry法向，FP64计算z_i=n·(r_i-r_0)和尺度；这些都不依赖第一阶段归约后的alpha0，且reference/normal在两阶段间不变，因此重读是实验实现冗余，并非算法需要。可将投影/尺度准备融合入候选几何阶段，保存紧凑连续的局部投影；第二阶段只读缓存系数与最终alpha0。需计入新增缓存写读，保持精度/舍入规则，不先宣称会降到具体耗时。
真正的依赖是alpha0必须先对全部VT/EE、解析plane以及同body所有proxy完成min归约。当前多block几何调度下，不能让每个candidate在第一阶段就用自己的局部alpha0立即挪平面；需要kernel边界或等价的全局同步。第二阶段的平面位置计算、最终上限归约及因子发布已经融合成一个kernel。当前授权为解释/审查，生产和实验代码均保持不变。

### 融合移动平面准备并定位持久化后的震荡（2026-10-04）
用户要求先改融合，再研究接触持久化后是否重现过去接触阻尼型震荡。
- [ ] 融合静态投影准备，保持两阶段规则；验证轨迹并以Nsight比较全DAT和整帧。
- [ ] 审查实际阻尼、episode退役/续期、零力曲率和法向历史；同输入隔离震荡原因，不把视觉相似直接当作同一机制。
- [ ] 记录因果实验和未解决项；未经后续授权不修改持久化生产力律。
默认先查最新204帧抓取视频，已异步询问是否也指sandwich。
用户明确所指为最新抓取视频的布面起伏。静态核查发现实际profile configs/grasp/high-stiffness-v1.json的mesh contact.damping=2.0，只有plane_damping=0；run-config.json和已保存model一致。publish_geometry将其除以dt写入Data[13]，当前dt1/120对应240；response对受力且法向相对位移为负的slot确实加入阻尼力和矩阵项。不能声称接触阻尼已关闭，也不能仅凭这一事实判定持久化是震荡唯一原因。诊断对照保持新移动平面、材料、20×5RF不变，分别只关mesh阻尼、只去掉零力法向曲率、只禁止远距离episode保留；均为独立诊断，不改生产力律。

融合验证完成：静态局部投影在候选几何阶段准备，只为限制候选写入连续FP64缓存；第二阶段不再读取reference几何/Geometry法向。候选缓存32→64bytes，首阶段工作增加，不能称为无代价融合。生产默认仍使用原布局/四pass，仅实验显式开启cached_projection。moving-plane-fused-contracts.log与moving-plane-fused-production-contracts.log通过。完整204帧grasp的q/trial、100帧sandwich的q/pose与融合前逐位相同（moving-plane-fused-equivalence.json）；抓取49/49夹持、最大边伸长比1.291750126，无指头翻转。

Nsight同sandwich f10、W1、20×5RF、6次恢复graph回放：融合前/后剩余接受核中位.233393/.1808485ms，全部DAT1.683679/1.686219ms，整帧8.1580165/8.1526565ms，kernel数1598不变。仅第二阶段下降22.5%，总DAT和整帧没有可辨认收益，不能以单核收益宣称整体加速。原始moving-plane-fused trace/sqlite/graph0..5.json，初始化dtype分配清理不改变kernel算术。
- [x] 本轮融合和等价/性能验证完成，未采纳为生产默认。

用户先否定frame156红色区域，随后明确时间为“刚夹取合拢的时候”。此前提起后global mean height诊断不回答该问题，停止使用该口径。新范围是约50–105帧，f64两指停止合拢，约f108后才起提。closing-phase-views.png展示40/64/100帧真实轨迹。以下空间ROI是根据右指后方拱起选取的临时材料区域，尚未获得用户确认，不能宣称已确认唯一目标：rest x=[.24,.29]m、y=[-.1503,-.0902]m，143布顶点/240三角形。

同材料/outer20/RF、不同单项诊断，64–105帧ROI最高点的最大离地高度（不是振幅）：

|诊断|高度/mm|
|---|---:|
|当前5 inner|8.845691|
|只关接触阻尼|9.494951|
|只去零力接触法向曲率|7.428140|
|只禁远距离episode保留|8.735734|
|后两项同时|8.398305|
|同一f49状态起，从f50改20 inner|7.320883|

branch-f50-inner20.json/npz验证分岔前q逐位一致；仅增加inner，不改outer/材料/接触律。该分支f64即已拱起4.2896mm，基线1.1895mm，说明不仅幅度改变，起拱时序也受求解预算影响；20 inner不是收敛参考，不能据此排除求解不足。

closing-probe.json在60/64/70/80/100帧、每帧20outer记录真实装配接触；每帧q/trial与保存轨迹逐位一致。临时ROI在这些采样outer均没有mesh接触slot，所以不能说这些顶点被持久化mesh接触直接拖住。解析地面另有路径，本probe不覆盖；不能把0 mesh slot写成0接触。接触区通过弹性传播仍可能间接影响ROI。

几何测量显示先面内压缩再拱起：基线f64 ROI最小主伸长中位对应压缩1.5448%，最高点1.1895mm；f80压缩.6459%，最高点8.7947mm。与压缩释放为离面屈曲相符，但未证明此形态物理正确、未排除有限预算/DAT对传递时序的影响。关闭阻尼仍有波峰、远距离episode开关差异小，现有实验不支持“恢复接触阻尼或远距离保留就是唯一成因”。零力曲率与增加inner均能改形态，不能把视觉相似称为同一根因。

证据生成：tests/motosim/analyze_grasp_oscillation.py输出grasp-closing-summary.json和grasp-closing-ablation.png。持久化力律生产代码未作诊断改动。该波动根因/合理性问题保持open，下一步须针对用户确认的合拢区域区分压缩来源与有限预算传递，不能用post-lift均值、一个局部高度或未收敛的20inner作结案证据。

### 合拢波动的历史回归定位（2026-10-04）
用户指出此前没有该问题。继续同一诊断，优先验证历史版本差异，不能用当前消融或“屈曲”解释代替回归定位。
- [ ] 找持久化之前/仅生命周期/加入权重曲率/双状态DAT/移动平面各阶段保存轨迹，核对材料、motion、预算。
- [ ] 同视角比较合拢阶段，量化时间和形状变化；若定位到相邻阶段则做必要的受控隔离，不改生产算法。
- [ ] 明确可确认的引入阶段及未证明的原因，保持回归问题open直到验证修复。

历史回归证据：grasp-high-stiffness-v1/run-1为1.825941mm；grasp-determinism/20x5-rf-1为2.691mm。所有材料/质量/网格数组与当前逐位一致，motion全部字段逐位一致；早期metadata仅缺后来增加的空bodies/joints，physics SHA9959d822相同，均20×5RF、dt1/120。不能将旧/新差异推给材料参数或输入运动。

为消除早期baseline与持久化之间其他改动的混淆，本轮真正加载results/contact-persistence/before/vertex_lab重跑105帧，并加载weighted-before/vertex_lab重跑105帧。后者名称虽为weighted-before，其response仍完全是原active门控、未episode加权的力/曲率，属于生命周期持久化版本。仅两个包的8个.py文件不同：contact_dedup、contact_slots、grouped_cache、retained_dat/owner、tile_contact_dedup、tile_contact_geometry、tile_contact_persistence、tile_contact_slots；差异全部保存在closing-lifecycle-source.diff。material/local PCG/DAT实现相同。没有在当前工作树替换源文件。

命令环境CUDA_HOME=/home/harper/miniconda3、PATH加入其bin、TILELANG_CACHE_DIR=results/grasp-20x5/cache。可复现runner为tests/motosim/replay_grasp_snapshot.py SNAPSHOT --output OUTPUT --frames 105；run-config记录实际源码快照的逐文件SHA，检查vertex_lab模块只从指定snapshot载入，不能用当前git SHA冒充旧实现身份。first before replay采用等价inline package预载方式，code字段亦明确记录snapshot完整hash。输出closing-before-replay及closing-lifecycle-replay。两者均从0帧跑，105帧完整完成；截断在起提前，不宣称完整204帧抓取验收通过。

|阶段|64–105帧临时ROI最高点最大离地高度/mm|f80同一帧/mm|
|---|---:|---:|
|早期高刚度baseline|1.825941|.979806|
|紧邻持久化之前的源码快照，重跑|4.685855|4.093578|
|仅生命周期持久化的源码快照，重跑|7.766235|7.198354|
|随后加入权重/零力法向曲率，历史轨迹|9.634871|9.443647|
|当前移动平面DAT|8.845691|8.794742|

生命周期重跑q与原results/contact-persistence/grasp的前106帧逐位一致，max difference=0，确认该存档可复现。该相邻版本对照直接支持生命周期改动使波峰增大；同时紧邻前版已比早期baseline增大，所以“所有回归都由持久化首次引入”不成立。weighted曲率与后来的DAT改变继续改形态，融合前后逐位一致排除本轮投影准备融合为原因。没有确认持久化中哪一条接触历史/约束响应导致新增压缩，不应将阶段定位冒充已经找到并修复具体错误。

analyze_grasp_history.py检查输入/预算，生成grasp-closing-history.json/png及同视角f80三图grasp-closing-history-frame80.png。图中底栏cloth top是整块布最大高度，表中是右指后方临时ROI高度，两者不可混用。暂不改生产算法/材料/迭代，Ruff和git diff --check通过。历史版本与相邻实现范围已定位；具体压缩来源及修复仍open。

### 合拢回归的接触路径归因（2026-10-04，继续）
用户要求继续查。沿用数学算法开发技能，诊断授权不改变生产力律。
- [ ] 相邻生命周期源码中隔离“远距保留”与“存续接触改走独立几何核”，验证是否为接触集合/历史还是计算路径引起。
- [ ] 在实际分岔帧按完整primitive身份比较几何、lambda/k、接触力，排除队列/slot编号噪声。
- [ ] 查早期高刚度baseline到持久化前的独立改动，以源码重跑或同输入单改动实验定位1.83→4.69mm。
- [ ] 报告证实的直接机制、实际误差尺度、哪些尚未排除；不把历史形状一致当物理正确性证明。
参考contact-storage、dual-state-local-pcg、vocabulary及原数学；诊断隔离合同grasp-closing-regression-diagnostic。

本轮中间证据：closing-near-only在生命周期旧快照中只去掉distance>=margin的保留，105帧q/trial与closing-before-replay全部逐位一致。closing-native-refresh另恢复candidate发布、禁previous-live发布，也得到同样逐位一致结果；因此不是几何重读调度或slot排列本身解释该阶段差异。closing-lifecycle-replay与before首次坐标分岔f43。

probe_grasp_snapshot.py真实重放first divergent frame43；第一轮入口anchor/trial两版逐位相同，before 0 mesh contacts，生命周期版232个，全部在anchor margin=.5mm之外、全部右指—布，158个受力。所有232个旧lambda为0、k=100N/m；不能归因为遗留乘子未清零。GPU装配给布净向下20.376375N，独立FP64原AVBD+damping重构误差最大1.9511e-6N；法向1.547219N向下，切向.122896N向下，阻尼18.706267N向下。最强pair(1,1871,17956)anchor间距.522774mm，trial冻结法向depth .206227mm，力.141814N，其中阻尼.121191N。这个20.38N是outer入口装配力，不是收敛后的真实载荷或物理时间冲量。首次local后两版trial/anchor立即分岔。closing-first-divergence.json和原npz可独立重构；探针帧末q/trial保持与保存轨迹逐位一致。

反事实closing-far-no-damping只在远距保留pair关闭eta（力与对应切线），仍保留正常接触阻尼、AL/法向/摩擦，ROI峰高7.487181mm，对比生命周期版7.766235mm，不能把f43的阻尼大项称为整个波峰的充分根因。closing-far-no-response保留历史与AL、但远距行RHS/切线置0，ROI降至3.197652mm；此诊断后期trial-anchor最大间距增加、f105导出的原AL接触载荷很大，不是修复方案，不凭局部高度宣布通过。

早期f6e1f17、a548ebd、53fadce三提交完整源码分别重跑105帧，q/trial三者逐位相同；f6与results/grasp-determinism/20x5-rf-1前缀也逐位相同，ROI2.690758mm。排除刚体/机器人接入为该软指回归来源。pre-FEM性能快照只比53fadce多五源文件，其中大型布局接触排序仍旧算法、body核不执行；唯一实际新增物理约束是DAT解析地面截断，现隔离核验。随后pre-dedup快照ROI7.801465mm；将持久化前源码仅恢复旧tile_math得到相同q/trial结果（待完整断言），说明膜稳定面积改写将该链路峰高降低至4.685855mm，不支持“材料变软导致回归”。只恢复旧膜代码没有恢复早期好轨迹，不能作为修复。

较早变化的确切引入点已验证：fem-contact-before-source相对53fadce只有五.py差异，soft-only大网格真正新增的约束是DAT解析地面限制。隔离副本仅把make_dual_state的planes参数置0（plane力、AL和其余调度不动）后，closing-pre-fem-plane-off前106帧q/trial与f6、a548、53三个提交的旧轨迹全部逐位一致。该变更诊断恢复了旧的不完整碰撞检查，不可采纳为修复。早期旧版2.690758mm→补齐地面约束7.660385mm是该约束造成的真实轨迹改变。随后优化调度/算术得到7.801465mm；恢复旧膜代码与pre-dedup轨迹q/trial逐位一致，稳定面积改写后为4.685855mm。

实际穿地证据来自f43每outer真实anchor：旧f6第一轮入口5625/5625布顶点在地面以下，z范围[-.231599,-.162476]mm；补齐限制后z范围[.067378,.077434]mm。两版此时trial逐位相同，且都没有mesh接触，第一轮local后的trial（第二轮入口）也逐位相同。区别首先发生在DAT接受的anchor/运动路径，第二轮发布mesh集合为332 vs336行，第三轮入口trial开始分岔（最大坐标差.063364mm）。旧版第三轮入口另有一个布顶点z=-.033418mm。穿地是物理帧内部预测/outer的中间anchor，并非声称旧版最终提交帧全布穿地；因此旧视频通常看不见。新旧全部采样帧末与各自轨迹逐位一致。不能因新版本波峰更大就倒推地面约束应删除，也不能把旧低波峰当物理ground truth。

最终隔离结果（同输入、同预算，临时ROI 64–105帧峰高）：
- 旧确定性f6/a548/53提交：2.690758mm，三者q/trial逐位一致。
- 只补齐DAT地面约束：7.660385mm；只撤该约束逐位恢复旧轨迹。
- 后续pre-dedup/旧膜诊断：7.801465mm，两者q/trial逐位一致。
- 持久化前最终源码/稳定膜：4.685855mm。
- 加生命周期保留：7.766235mm；只禁止远距保留逐位恢复4.685855mm的完整前缀。
- 只去远距阻尼：7.487181mm，排除把整个波峰完全归因于阻尼。
- 仅远距行装配置零、历史AL照常：3.197652mm，但f105trial-anchor分离达1.7515mm、AL导出净力明显恶化，不建议采纳。
- 加持久化求解权重/曲率：历史9.634871mm；后续双状态DAT和移动平面当前8.845691mm。未将这些阶段效果当可相加的独立量。

机械诊断异常记录：第一次plane-off构造检查发现替换文本出现两次，未完成修改；随后的未修改重复run未用于plane-off结论。已用只匹配make_dual_state调用的唯一模式修正并重跑，实际有效源码的planes=0与哈希保存在closing-pre-fem-plane-off-source和对应run-config。老f6探针起初因旧ABI不含local.values.ContactCounts而报KeyError，改为已有batch.storage.count兼容读取，再验证帧末逐位回放。没有为诊断修生产代码。禁止拿失败探针/未修改重复run作算法结果。

产物：closing-first-divergence.json、closing-ground-regression.json/png，tests/motosim/analyze_closing_contact.py可重算；closing-pre-fem-source.diff及closing-lifecycle-source.diff标明相邻变化。snapshot源码哈希、全部运行日志/轨迹保留。Ruff（本轮新增/修改诊断）与git diff --check通过。当前已确认两个引入机制：旧DAT漏地面约束造成不同的接触建立路径；远距持久接触扩大trial响应集合造成后续额外变化。未发现材料参数被改变，未把算术稳定性修复改回旧版；未证明当前8.85mm拱高已物理收敛正确，回归问题仍open，无生产算法改动/commit。
- [x] 相邻生命周期几何/保留路径隔离，恢复原轨迹验证。
- [x] 同状态第一处分岔的接触身份、力与旧乘子核对。
- [x] 早期DAT地面限制隔离、内部anchor穿地和接触建立时序证据。
- [ ] 当前满足地面可行性与持久化后的拱起是否为正确收敛解，及无需放弃可行性的修复。

### 更正最早地面阻尼消融与当前回归的归因范围（2026-10-04）
用户指出最早删除接触阻尼就消除了同位置波动。重新读取2026-09-28历史会话的实际CommandExecution报告（原日志line7985），确认该结论有实验支持：原生VBD10轮，原阻尼后方峰高17.467mm；同完整frame40检查点、只删除地面阻尼而保留指布阻尼，三次完整204帧实验峰高0.478/0.474/0.479mm。更早闭合段拆分消融报告原阻尼16.24–17.92mm，仅关闭指布阻尼16.91–17.80mm，仅关闭地面阻尼0.474–0.498mm。故“删除地面接触阻尼能消除当时的大拱起”并非错误结论，也不需要粗修正才成立；不扩大为当时完整抓取已经成功（完整报告保持阶段仍失抓）。

最近关闭阻尼的对照关闭的是指布阻尼，地面阻尼此前已为0；这不能推翻最早地面阻尼消融。此次查到的DAT缺少地面截断属于后来双状态PCG版本，不能拿来否定最初原生VBD实验。相似外观不等于同一原因，当前拱起归因仍需遵循前文隔离结果；更正混淆的阻尼对象和版本范围，不改变生产代码。

历史证据摘录与原工具报告另存results/contact-persistence/historical-ground-damping-evidence.txt，包含原session绝对路径、行号。未重新运行GPU实验，未修改材料/接触参数。

### 当前合拢拱起的收敛与力学诊断（2026-10-04）
用户继续要求“查这个拱起”。保留旧VBD地面阻尼结论，单独诊断当前移动平面双状态PCG。
- [ ] 当前固定输入从0帧重放，分别增加inner和outer，区分线性解预算与接触/非线性更新预算；不改材料/阻尼。
- [ ] 同步检查anchor/trial形状、压缩与运动方向，确认拱起是否来自DAT截断造成的形状差或trial本身。
- [ ] 将新增证据与既有持久接触分岔结合，明确直接原因及尚未证实的部分。
采用grasp-closing-regression-diagnostic独立诊断合同，dual-state-local-pcg、contact-storage及dual-state-dat数学为当前工作流依据。所有变体仅诊断，不更改生产默认。

用户进一步指定测试最初PCG+RF是否无拱起。既有f6重跑属于共享local迁移后的代码，不能冒充最初独立PCG。已定位旧r119运行命令（2026-09-29T16:05:52Z），20x5 RF、无粗空间、dt1/120、非持久trial、原独立PCG+tet guard；尝试从当时会话FileChange记录恢复隔离源码，严格标明恢复缺口。不恢复到生产目录。

当前拱起新增证据：同一physics SHA与motion从0帧跑到105，移动平面DAT、RF不变，20x5/20x20/80x5/80x20后方ROI峰高分别8.845691/15.83778/9.741724/6.481919mm。四组45–105帧末该143顶点区域anchor/trial差精确为0，故该区域拱形不是直接DAT形状截断；不排除指尖处DAT通过全局耦合间接影响。区域240三角在64帧最小主伸长中位数压缩1.54479%，膜真实力律的弹性PK2最小主应力中位数-6.488N/m，全部三角存在压缩主方向。80帧仍压缩0.64586%，不能当成整片刚体位移。

probe_closing_forces.py冻结状态分别减去膜/弯曲装配，独立CPU重构地面力和网格接触力，惯性按真实storage order与cm单位还原；cloth未分配项约1e-7N，ROI约1e-8N。每次额外装配/action后还原workspace，逐帧q/trial与保存轨迹逐位一致。该ROI在采样outer没有mesh接触，地面阻尼系数确实为0；仍有地面法向和摩擦，不能把阻尼0说成接触0。

20x5、f80/o20：ROI起始残差.0168187N、PCG递推残差.00702353N，显式b-Hd复算.00702353N相符；在AL/几何更新之前重装真实非线性残差.0154062N。力变化与冻结H预测的失配分项范数：膜.0172694N、弯曲.0001239N、接触.001856N。f64对应膜.0104782N、弯曲.0000507N、接触.0052964N。因此不能只看线性PCG残差判定实际弹性力已平衡；该处失配主要膜项，不是弯曲项。这是近似切线/有限步非线性误差的实测，不直接证明膜代码bug。

80x20并非ground truth：f80最后8轮ROI残差奇轮约.0307–.0308N、偶轮.3599–.4116N，较大残差由地面支持力主导。f80/o80地面净z力2.60574N，PCG线性残差.001443N但实际非线性残差.0260556N。高outer仍循环，正在查看逐点接触状态，尚不将增加预算列为修复。诊断图closing-current-diagnosis.png及同视角预算图closing-current-budgets-frame80.png；完整数据closing-current-diagnosis.json及各目录closing-forces.json/npz。

80x20逐点验证：f80公共顶点534在outer73–80之间，z交替约0.502mm与0.397mm（地面AL半径0.45mm），法向装配力交替0与0.144–0.147N，k约972–974N/m；旧lambda并非每轮丢失，约0.043/0.094N交替。DAT物理地面z=0未截断此处，指布mesh接触也没有直接作用于该ROI。此处是AL接触响应阈值两侧往复，不是穿过几何地面。大预算确实存在接触循环；不能凭其较低波峰宣布物理收敛。

旧版复现恢复障碍：r119源码当时未提交到Git；从e1bf51c加会话FileChange自动恢复546事件中322操作成功、259更新缺失/上下文不匹配，完整恢复清单保留r119-recovered/recovery.json。该目录显式标注不可作为原版测试，没有运行其不完整源码。最早完整Git PCG+RF存档b429ea5用git archive原样提取，正在以当前保存model/motion及20x5RF/dt1/120/radius/无粗空间重跑。不要把它称为独立PCG r119。

最早完整Git存档b429ea5原源码完成两次0–105帧20x5+RF、radius DAT、dt1/120、无粗空间测试。model全部非metadata数组、contact设置、motion全部数组与当前逐项相同。右指后方ROI峰高分别6.921930/7.487956mm，f80为5.119056/7.111398mm；两次完整轨迹最大顶点差12.646943mm，确认旧存档仍非确定。不能把某一次旧图较平当作稳定零拱起结论。f6确定性存档既有相同输入复现峰高2.690758mm，当前8.845691mm。图closing-earliest-pcg-frame80.png：b429第一次/f6/当前同视角f80。旧b429脚本使用的历史metrics未正确覆盖后续保留接触队列，导出的loaded_contacts=0不用于接触力结论；本轮只采用其保存位置、trial、参数和预算。

r119第二次恢复补上只读解析的shell heredoc源文件写入，4869事件中576操作成功，仍有142更新缺失/不匹配，包括scene.py等依赖。Git unreachable检查只找到e1bf51c改写前的066e11c，没有独立PCG提交；并未实际复现r119，更不能以b429替代它宣称原版结果。恢复目录保持不可运行标识，任务中“最初独立PCG r119的原样复现”仍未完成。无生产代码/算法更改，无commit。
- [x] 当前固定输入独立提高inner/outer，确认结果不单调且高预算有地面接触循环。
- [x] 区分trial形状与anchor截断、膜/弯曲/地面/指布力和线性/非线性残差。
- [x] 测试最早完整Git存档并重复检查非确定性，提供同视角图。
- [ ] 最初独立PCG+RF r119缺失源码/轨迹的完整恢复与原样重跑。
- [ ] 当前拱起的物理正确性及消除回归的修复；仍不宣称已解决。

### f6到当前拱起的直接归因（2026-10-04）
用户要求debug f6跟现在是什么导致拱起增大。本轮不再追溯更早r119。
- [ ] 整理已逐位验证的相邻改动链，报告第64/80帧而非混用区间峰值。
- [ ] 在当前源码反向隔离地面DAT接受和持久接触响应的改动，验证它们在当前组合中的实际作用。
- [ ] 以同输入轨迹、第一处分岔和力学时序给出可证实的因果解释，区分成因与修复。
材料、阻尼、RF、预算不变。诊断合同grasp-closing-regression-diagnostic；生产合同contact-storage/dual-state-local-pcg和dual-state-dat数学保持不变。

本轮相邻链以同一第80帧汇总（mm）：f6 1.755629 → 补地面DAT限制6.906087 → 后续调度/稳定膜算术、持久化前4.093578 → 生命周期保留7.198354 → episode权重+零力法向曲率9.443647 → 后续相对/移动平面DAT当前8.794742。对应第64帧为1.093613/.899317/3.337135/1.006915/.895951/1.189513。表是连续版本，不是高度可相加的独立效应；主回归在闭合后的演化中显现。

已再次断言两个反事实的完整q/trial逐位恢复：pre-fem只关地面接受恢复f6；生命周期版只不保留margin外pair恢复持久化前。f43/o2两版本trial逐位相同、anchor不同，mesh332→336行；独立按slot/corner累加，cloth净力由[.692280,-.374359,-27.150152]N变为[.749430,.146209,-25.302702]N，差[.057150,.520568,1.847450]N，逐顶点差范数1.040470N。四个新增完整身份在原npz；该变化在实际trial首次分岔前，证明作用通道是改变接触集合/几何和其力，而不是直接把后方ROI截弯。不能把这个outer装配力叫收敛物理载荷。

当前源码反向隔离（所有物理输入相同，20x5 RF，从0到105，完全隔离导入和实际源码SHA记录）：
|当前版改动|f80 ROI mm|64–105峰高mm|
|---|---:|---:|
|无|8.794742|8.845691|
|只撤解析地面DAT限制，含caps和endpoint|9.594227|9.675571|
|只恢复旧mesh响应：无远距保留、无episode力权重、无零力曲率|7.190444|8.398305|
|两者同时撤回|6.742429|7.269667|
进一步将上述组合整个retained_dat组件换为持久化前存档（并非只换投影一行），f80降至.565756mm，但两侧导出法向力仅.0617/.0589N；再换旧膜算术f80 .560287mm，法向力.0512/.0565N。这个“变平”伴随预紧/夹持载荷崩塌，不是修复，亦不能将整组件替换归因为单一DAT公式。五个变体只在results/source副本，无生产更改。

f6真实力分解新增probe_closing_forces --snapshot兼容分支，旧无episode视为权重1，ContactCounts旧ABI从batch count绑定；f64/f80均验证完整轨迹逐位回放。f80/o20 ROI：f6起始残差.0125050N、显式/递推线性残差.00388675N、更新后实际非线性残差.0111458N；当前对应.0168187/.00702353/.0154062N。膜力模型失配f6 .0130395N、当前.0172694N，两版都存在，不能把该通用有限预算/近似切线现象当成版本差异的独有根因。ROI无直接mesh接触；地面净z支持f6 .035905N，当前.070740N。两边地面阻尼仍0。f80导出左右法向载荷总和f6约25.799N，当前约62.337N，属于各自不同演化状态，不能当作同状态力律oracle。

分析脚本analyze_f6_regression.py逐项检查模型数组、contact、motion、dt/预算/RF一致；生成f6-regression-attribution.json/png。现已定位真实引入阶段与首处分岔作用通道，但没有证明当前高拱形或旧低拱形哪个是收敛物理解，亦没有安全修复。Ruff、git diff --check通过；旧源码包/现有脏改均未重置或commit。
- [x] 相邻引入阶段与第64/80帧统一口径，反事实恢复再次逐位验证。
- [x] 当前源码反向隔离，确认多个改动耦合，不能把高度差当可加贡献。
- [x] 首次同trial不同接触几何的逐点力证据，f6与当前同口径残差对照。
- [ ] 满足接触/地面可行性和实际夹持的安全修复，回归ticket保持open。

### 解析地面DAT到拱起的机制复核（2026-10-04）
用户质疑“限制地面就导致拱起”的解释，要求debug。
- [ ] 核对地面法向力/摩擦/AL的真实状态点和几何截断，区分力响应与位置接受。
- [ ] 直接记录首次接触前后预测及每outer接受，量化地面限制是否额外抑制切向运动。
- [ ] 同trial分岔处拆分新增接触和已有接触几何变化的力贡献，避免只凭最终拱高归因。
沿用grasp-closing-regression-diagnostic，仅增加只读诊断，不修改生产算法或数学。此前“旧版漏处理地面”表述不准确：解析地面力原已求解，新增的是原生Newton SolverVBD基础版本e6ea232a也未覆盖的解析平面DAT几何限制。

新增只读probe_ground_acceptance按状态转换采样f42/43/44/50/64/80的预测及全部outer，完整帧末q/trial与pre-FEM原轨迹逐位一致。解析地面力在trial按AL法向clamp与库仑摩擦装配、dual也在trial；地面DAT只是几何anchor接受。接触半径0.45mm、物理平面z=0，单位和法向未查出错误。地面阻尼为0。dt=1/120时重力预测g*dt²=0.68125mm，故支撑尚未求解的预测会使近地静止布穿过z=0。f43预测时5625/5625布顶点触发地面上限；f64预测5472/5625，最大切向位移削减1.227174mm、ROI最大0.512423mm。地面限制按同一alpha缩放xyz，几何截断本身确实附带抑制切向运动；不能凭此称新增物理摩擦力，也不能凭f64后期大截断解释f43第一分岔（该处最大切向截断仅0.003670mm）。多数outer没有地面限制；采样最终outer的ROI anchor/trial重合。

首处分岔进一步拆解：f43/o2相同trial，原332个共同接触的法向偏转中位数3.578944°、最大12.894783°；额外4个接触法向/摩擦/阻尼力全为0，因此此前“332→336”不能当成力差的主要原因。共同pair的布面净力差[N]：法向[.002630,.068509,.180008]；摩擦[.039265,-.213109,.025636]；指布阻尼[.015258,.665162,1.641801]。两版CPU完整响应重构误差最大2.30e-6N。地面阻尼仍0，这里的阻尼来自既有指布响应；该轮阻尼差占净z差约89%，不等于它独自解释最终拱高。这里验证的是anchor几何改变同一trial下的响应，而非候选数增多造成力差。

新增隔离反事实保持完整模型数组、接触参数、运动、20x5 RF一致，从0到105：
|地面DAT作用范围|f80 ROI高mm|64–105峰高mm|
|---|---:|---:|
|f6不加地面DAT|1.755629|2.690758|
|pre-FEM全部阶段/所有顶点|6.906087|7.660385|
|仅每帧预测阶段、outer不加|7.308483|7.623538|
|仅布顶点、预测与outer均加|7.267124|7.829805|
|仅手指、预测与outer均加|2.239470|2.251485|
这些反事实定位到布的预测anchor接受是该次新增地面限制回归的主要入口，不是手指地面限步，也不是仅PCG更新后的地面接受。它们不是安全算法候选，未证明高/低拱哪个是正确物理解，不能直接删除预测地面可行性作为修复。另一个“预测不加、outer加”变体在预测已穿地后违反初始可行性条件，f104搜索缓存溢出，103帧之前布已掉到-3.65m；此失败完整保留，不拿其结果作有效形态对比。

隔离源码位于results/contact-persistence/ground-{prediction-only,outer-only,cloth-only,fingers-only}-source，builder和每次运行实际源码hash保留；没有生产代码改动。分析首次遇到旧model metadata不含空bodies/joints的序列化区别，补缺省空集合后语义完全相同，其他模型数组全部逐位检查。产物ground-acceptance-diagnosis.json/png、ground-contact-geometry.json，probe原数组ground-acceptance.npz。新增脚本Ruff和git diff --check通过。
- [x] 地面力/AL与DAT状态点、单位、半径/物理平面核对。
- [x] 逐阶段截断量及切向抑制的直接证据，逐位回放验证。
- [x] 同trial力差拆分到原有接触几何，新增零力pair排除。
- [x] 阶段与布/手指隔离实验定位预测anchor通路。
- [ ] 在保留地面及网格可行性的前提下解决预测几何对接触响应的偏置，并验证最终物理形态/抓取。当前ticket仍open。

### 抓取地面摩擦调整（2026-10-04）
用户要求“增加地面摩擦到0.7”。已将当前默认configs/grasp/high-stiffness-v1.json的plane_friction从0.2改为0.7。与HEAD配置对比确认仅该字段变化，并实际调用grasp_input.load_input验证模型生效值0.7、指布摩擦1.6、地面阻尼0；旧结果中的保存输入不改写。本次仅参数调整及加载验证，未重新运行抓取，未声称拱起改善。
- [x] 修改当前抓取配置的地面摩擦为0.7并验证生效。

### 地面摩擦0.7完整抓取测试（2026-10-04）
用户要求测试已修改参数。
- [ ] 当前显式移动平面DAT实验，从0到204帧，20x5 RF、dt1/120，与此前0.2相同实现/输入对比，仅地面摩擦改变。
- [ ] 检查原抓取验收、合拢后方ROI、保持阶段载荷和形变，输出完整视频。

完整204帧已完成。当前移动平面DAT显式实验，0.7输入physics SHA=134a36dd91daf772864aa22b02231ce6a34f92d77cc20f3112cc431b05c8dd8d；20x5 RF、dt1/120、W1不变。最初检查发现旧0.2存档的未跟踪relative_accept.py哈希不同（tracked diff一致），故以当前代码另跑0.2对照，未直接假设版本等价。两次新run的code/implementation/solver身份完全相同，全部模型/运动数组hash相同，仅plane_friction=0.2/0.7不同。新0.2完整205个q/trial样本又与旧moving-plane-fused-grasp逐位一致，确认旧结果仍可复现。

后方固定143顶点ROI：f80高度0.2为8.794742mm、0.7为0.900318mm；45–105及64–105峰值分别8.845691与1.179419mm，下降86.67%。f64为1.189513/1.065760mm。两者完整抓取验收均通过，保持49帧持续双侧受载；抓取patch最低245.2577/248.4966mm；全程手指tet翻转0；布边最大伸长比1.29175/1.28987，0.7并未导致该最大值增加。f204两侧导出法向载荷0.2=23.2935/23.1184N、0.7=30.4221/30.3614N，不把它们称为已收敛的真实接触力。

实际查看同视角f80对照和f204全景/近景：0.7右指后方大拱明显消退，抓取褶皱更局部，末帧布被提起。全204帧视频grasp-full-204.mp4含第0帧共205帧，30fps、4倍慢放。生成friction-comparison.json/png及frame60/frame80静帧；analyze_ground_friction.py做参数与实现身份断言、保存比较。

这次单参数实验说明当前地面DAT保留时，增大地面摩擦足以显著压低所关注后方拱起；先前定位的DAT引入阶段仍属真实历史回归，但不能称其为无法通过物理接触参数改变的唯一根因。本轮没有改DAT/求解器，不把参数改善当作对全部几何安全性或物理收敛的证明。
- [x] 当前0.7完整204帧及当前0.2严格同代码对照。
- [x] 抓取验收、后方ROI、形变、同视角图片及完整视频。

### 当前代码审查（2026-10-04，地面摩擦0.7抓取通过后）
用户要求“马上review code”。范围：未提交生产代码、当前已验收移动平面实验实现、持久接触与去重、输入及验收一致性；诊断脚本按影响结果可信度的部分检查。只记录问题，不改生产算法。
- [ ] 检查双状态接受的数值安全、失败传播及边界规模。
- [ ] 检查持久slot/去重生命周期、确定性、容量和warmstart。
- [ ] 运行现有针对性测试，记录可复现问题及严重性。

本轮审查完成：检查了当前未提交src差异、relative_accept/tile_relative_accept、持久slot几何/episode响应、物理去重调用链，以及显式moving_plane_dat融合缓存/两阶段接受。未发现新的可复现P1/P2正确性问题；没有为凑数量将合同允许的保守性、已明确的实验规模限制或既有设计选择列为缺陷。

验证命令使用CUDA_HOME=/home/harper/miniconda3、TILELANG_CACHE_DIR=results/grasp-20x5/cache：
- tests/motosim/check_moving_plane.py通过：W1/W8共同/相向/第三方限步、链、FP64 oracle、候选排列、重复graph及刚体曲线检查；日志review-moving-plane.log。
- tests/motosim/check_relative_dat.py通过：FP64舍入界、每pass可行/单调、融合与分kernel逐位相同、W1/W8及排列；日志review-relative-dat.log。
- tests/motosim/check_contact_persistence.py通过：W1/W8，44次无载张开衰减、warmstart一次、续期/退役/free-count、graph，128个加权force/H矩阵例；日志review-contact-persistence.log。
- tests/motosim/check_contact_features.py通过：VE/VV各128个旋转样本及W8、4种队列顺序；DAT保留6行，等价物理响应压为1行；日志review-contact-features.log。
- 审查范围生产文件、显式移动平面入口Ruff及git diff --check通过。
- 本轮之前刚完成的当前同代码0.2/0.7各204帧作为场景证据；没有重复跑，不将W8 kernel验证冒充W8全场景或性能验证。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |

本轮没有新增缺陷行。集成范围提醒（不当作违反现有合同的bug）：用户认可的0.7视频通过tests/motosim/run_moving_plane.py显式安装两阶段路径，src默认RelativeAcceptance仍四pass，符合现有实验合同“生产默认不变”。因此本次抓取验收不能直接标成默认入口已验收；若后续采纳该效果为生产默认，需要独立整合入口并保持轨迹验证。审查未擅自改默认算法。此前未关闭的其他场景/数学问题不因本轮审查自动关闭。
- [x] 双状态接受数值边界/失败传播与两种调度核查。
- [x] 持久slot/去重生命周期、确定性、容量、warmstart核查。
- [x] 针对性测试与审查结论记录；无生产算法修改、无commit。

### 提交当前代码并生成测试视频（2026-10-04）
用户明确要求“commit 然后生成所有测试的视频”。先提交已审查的当前代码/合同/诊断和地面摩擦0.7配置，再为可视化场景生成完整视频。至少覆盖MotoSim迁移的六个场景及刚通过的高刚度软指抓取；清点其他机器人/刚体抓取可视化入口，纳入结果索引。数值单元检查无动画时仅记录结果；失败场景仍输出真实已有轨迹并标明失败，不调整算法掩盖失败。两阶段移动平面显式入口身份保持，不擅自改生产默认四pass。
- [x] 提交已审查工作树：`9b72057`。
- [x] 场景运行、审计、视频生成与播放文件检查；two_robot_contact中止，不能声称所有场景完整通过。
- [x] 汇总提交号、13段视频及失败/异常情况；物理问题保持open。

#### 用户指出视频问题（2026-10-05，仍待物理核查）
用户指出two_gripper/sandwich视觉穿透、前者异常运动、cloth_ground_box异常力及刚指回归异常，并要求避免视频生成拖延。原有audit的inside-box仅测试顶点，不足以说明完整表面或动力学正确。撤回将这些场景的检查通过直接表述为效果正常；总览标为待核查。

已证实一个显示缺陷：tests/motosim/render.py使用整面平均深度排序，近共面cloth/box遮挡错误。同一q/pose，逐像素深度缓冲消除截图中的条带假穿透；depth-comparison.png保存同几何前后对照。改用现有render_depth.py重新渲染六段视频，不重算物理。完整保存帧的cloth三角形裁剪至box内部（20um容差）检查在two_gripper/sandwich/cloth_ground_box均未发现面穿入；这不是连续碰撞、自交或动力学正确性证明，不能解释用户指出的异常运动/力。

刚指旧基线cloth-grasp-preload-gap085的max edge为1.433009，本次22.054611（第149帧），末帧3.673531。两者同0.85mm夹口、20×5RF、dt1/120；接触输入差异仅plane friction 0.2→0.7，此外生产求解实现/接受路径已有历史变化。本轮明确安装两阶段移动平面实验，旧基线不是该路径。尚未做受控归因，不将异常归咎于单一参数。本次既有hold判据仍通过，说明该判据遗漏了严重材料变形，不应当作完整场景验收。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| VID001 | P1 | 平均三角面深度排序制造cloth/box假穿透 | `results/test-videos-9b72057/depth-comparison.png`同一几何前后对照；六段已重新渲染 | 视频用已有逐像素depth buffer | done | 用户指出视觉穿透 |
| VID002 | P1 | 预紧刚指严重拉伸，hold检查遗漏材料形变 | 旧移动平面maxedge22.054611；修复后两次204步逐位一致、maxedge1.432932、两指高度差0；软指/关节指回归通过，详见本记录修复节 | 撤销失败的额外平面预算，统一两pass相对接受；增加形变/同步验收 | done | y：用户明确要求修复DAT |
| VID003 | P1 | 用户观察到two_gripper异常运动、cloth_ground_box异常响应，现有检查不足 | 本次完整q/pose、report/audit保留；三角形-OBB离散帧检查不能验证力或路径 | 按异常帧辨识实际力/位移，不能用渲染修正代替物理解释 | open | 用户要求避免视频延迟 |
| VID004 | P1 | two_robot_contact第61步被DAT拒绝 | report.error=`DAT reference geometry is not separating; anchor step rejected`；视频仅0..60 | 核查接触时参考分离失效，保留拒绝语义，不跳过继续输出伪全程 | open | |

#### 视频交付完成（2026-10-05）

输出根目录：`results/test-videos-9b72057`；本地总览`http://127.0.0.1:8787/index.html`。13段全部通过FFmpeg完整解码检查，编码帧数与保存轨迹一致（`video-verification.json`）。六段MotoSim已使用depth buffer重渲染，旧平均深度视频单独标为superseded，不在总览展示。刚体/机器人视频基于只读step后anchor姿态导出；机械臂只展示第一遍120步，重复回放仅用于原测试逐位检查。刚体手指/关节手指各保存完整204步。当前所有仿真与渲染队列已结束，只保留本地视频服务。

| 场景 | 视频帧数 | 结果说明 |
| --- | ---: | --- |
| 高刚度软指0.7 | 205 | 复用当前提交前已验收204步；maxedge1.289871 |
| box_stacking | 41 | 原检查通过 |
| two_gripper_grasping | 409 | 原检查通过，用户指出异常运动仍待查，不认定物理验收通过 |
| cloth_sandwich | 101 | 原检查通过；显示假穿透已修，仍待用户重新看修正视频 |
| cloth_ground_box | 121 | 原检查通过，用户指出异常响应仍待查 |
| free_flyer_drop | 241 | 原检查通过 |
| two_robot_contact | 61 | 第61步拒绝，仅保存初帧及前60步；非完整时长 |
| rigid_cloth_grasp | 205 | hold通过但maxedge22.054611，物理效果不接受 |
| robot_cloth_grasp | 205 | hold及joint检查通过；maxedge1.402179，maxjoint .105936mm |
| robot_gripper | 151 | 原检查通过 |
| robot_arm | 120 | 原检查及120步reset逐位回放通过 |
| floating_robot | 190 | 原检查通过 |
| two_object_grasp | 180 | 原检查通过；导出接触合力全零的旧诊断字段未验证，不作为力学证据 |

只新增录制所需`check_cloth_grasp.py --output`、`render_robot.py --title`以及MotoSim深度缓冲/中止标注；未修改求解器数学/生产算法。两个机器人渲染最初因极小负数科学记数法触发argparse失败，改用小数形式的相机参数重渲染成功；原失败日志保留，最终视频验证作为完成依据。Ruff、格式检查及git diff --check通过。

视频生成范围扩展过大且多套冷编译串行使交付延迟，用户已明确指出不可接受。后续同状态视频直接使用保存轨迹，只重渲染必要片段；不要把额外场景冷编译挡在用户主要视频之前。

### 定位运动学刚指回归（2026-10-05）
用户在澄清两项均为刚体、驱动方式不同时要求“查”。继续VID002，使用mathematical-algorithm-development诊断流程，只收集因果证据，不修改生产算法或数学定义。
- [x] 核对同输入历史结果、异常首次出现帧及空间位置。
- [x] 受控区分地面摩擦0.2/0.7与当前两种DAT接受路径；不重跑视频套件。
- [x] 依据分岔结果定位约束/残差/状态更新机制，记录可证实结论与未解决项。
参考：contracts/dat-moving-plane-experiment.md、contracts/dual-state-dat-acceptance.md、contracts/multi-rigid-body-proposal.md，math/dual-state-dat.md及math/multi-rigid-body-proposal.md。

#### VID002受控定位结果

三个新增204步实验均使用现有kernel缓存、原20×5RF及dt1/120，不生成视频，不改生产代码。`results/rigid-grasp-regression/probe.py`复用原check_cloth_grasp.build/main，只显式覆盖诊断输入/接受路径；原始输出和命令参数保留。

| 接受路径 | 地面摩擦 | 夹口mm | 最大边长比 | 最大目标滞后mm | 最大左右指高度差mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两阶段移动平面（原失败） | .7 | .85 | 22.054611 | 41.901052 | 41.901054 |
| 两阶段移动平面 | .2 | .85 | 1.369189 | 0.0000094（输入FP64→FP32差） | 0 |
| 四轮相对运动接受 | .7 | .85 | 1.439728 | .056190 | 0 |
| 两阶段移动平面 | .7 | .82 | 2.037572 | 4.785112 | 0 |
| 关节驱动（原视频） | .7 | .82 | 1.402179 | 不与独立运动学目标混比 | .081093 |

`.85`同输入仅变接受路径的对照证明：不能归因于运动学边界模型本身、材料变软或PCG预算变化。只改摩擦也能避开此次严重分岔，但不证明.7不合理。`.82`运动学版本仍有短暂2.038倍拉伸、两个手指同步延迟，未出现右指单独落后41.9mm；因此先前两项“关节/运动学”也夹杂夹口差异，不能把全部改善单独归因于关节。汇总`summary.json`。

**同轨迹逐outer证据。** `trace.py`从原保存模型/运动从0帧回放，127/128/129帧关闭graph读阶段数据；每帧anchor与原视频逐位一致。原3帧数据`trace-moving.npz/json`，补充全活动候选的128帧数据`trace-moving-f128.npz/json`。最初诊断脚本把retained owner的body_factor误从RuntimeBatch读取，进程报错；修正读取owner.batch.body_factor后重跑成功，不改solver。

- f128 outer1：进入DAT前trial全布maxedge1.278545，接受后的anchor1.826944。同一条边451–452在trial仅1.017593；两个端点接受系数为1和.057168。由此直接观察到接受阶段破坏局部形状，不是单凭不同全程结果推测。
- f128 outer20：trial全布maxedge1.341425，anchor1.542607；边303–378在trial1.180290，接受后1.542607。系数.996776/.085318。局部点地面Active为0、plane caps均1，坐标z约92–100mm；此时不是地面力直接粘住这些点。
- f129 outer1：同边451–452在trial1.190975，接受后2.081054，系数1/.034157。f129结束全布maxedge2.629286，最终149帧22.054611。下一帧惯性prior/速度来源于已提交anchor（dual_state_local_pcg.advance及commit），所以接受后的形状/速度误差继续进入下帧，而不是保留较好trial。

**具体互相依赖的限步对。** `limiters.py`读取真实活动VT/EE、缓存投影/方向及alpha0，CPU FP64重算移动平面界；输出`limiting-pairs.json`，与GPU系数差约1e-9。

- f128 outer20，布点380被EE `[380,455,5896,6069]`限制，后两个是右指proxy。布380/455闭合投影1.228934/1.586574mm，右指开启投影1.330535mm，初始间隙.014433mm。计算平面时只使用右指alpha0=.062186，导致布380最终只能接受.077310。
- 同轮右指被VT `[6066,306,381,380]`限制：右指闭合投影1.805572mm，布381/380可开启.573304/1.732826mm，但alpha0仅.029202/.009983；右指最终只能接受.071303。
- 即布等右指先让空间、右指等布先让空间。一次移动平面从alpha0做一次放宽，对这些耦合约束的共同运动释放不足；不同端点/左右body被独立截断，右指逐步落后。此证据定位到保守接受的耦合问题，不是数学安全性证明被反例推翻，也未证明四轮在所有输入都足够。

旧高刚度软指0.7视频通过不能外推到独立运动学刚指。四轮路径在同.7/.85输入通过本次完整204步及伸长/同步对照；仍未修改默认或将它作为无条件fallback。VID002物理修复与额外验收保持open，本轮完成诊断而非宣称已修复。

### 修复刚指共同运动的DAT接受（2026-10-05）
用户明确要求“你修复dat”，授权修复VID002。保留地面摩擦0.7、夹口0.85mm、原材料和20×5RF/dt1/120；不以参数避开问题，不覆写trial。
- [x] 用已捕获失败状态验证接受规则，保留候选完整性、解析plane和刚体共享接受量。
- [x] 修改失败的接受路径，保持单次anchor发布，避免额外搜索/几何读取。
- [x] 原参数完整204步验证抓取、最大拉伸及两指同步；检查软指与碰撞安全回归。
- [x] 检查GPU成本并同步合同、回归测试与证据。
参考现有双状态DAT相对运动不等式与移动平面实验合同。先验证同样两阶段直接使用跨侧顶点对余量是否足够，避免单个公共平面的位置再次压缩可用预算；此对照仅改变既有RelativeAcceptance的pass配置，不改变数学定义。

#### VID002修复与验证

实现选择：撤销独立的终点平面预算分配，直接复用已有跨侧相对运动不等式；生产默认由四pass改为两pass，原`run_moving_plane.py`入口也只运行同一两pass规则。不是增加传播轮次或引入新的约束求解器。保留首次几何融合、活动候选缓存、定向舍入、解析plane上限、body共享系数及一次anchor发布；原生VBD、搜索半径、trial、AL/RF、材料/摩擦/夹口/迭代预算均不变。删除独立移动平面kernel。实验专属FP64缓存路径不再被启用。

`grasp_input`从实现读取DAT身份，旧源码快照没有身份字段时明确记为unreported，不能错标成当前实现。旧runner保留命令兼容但标为生产接受，合同不再维护第二套平面算法。

复现结果（均20×5RF、dt1/120）：

| 场景 | 步数 | 最大边长比 | 夹持/附加检查 |
| --- | ---: | ---: | --- |
| 运动学刚指，.7/.85mm | 204，两次 | 1.432932（旧22.054611） | 49/49；最大目标滞后.033569mm，左右高度差0；两次q/pose/dt逐位一致 |
| 同原高刚度软指.7 | 204 | 1.237822 | 49/49，无翻转tet、无root误差；physics hash134a36dd…不变 |
| 关节驱动刚指.7/.82mm | 204 | 1.378566 | 通过；最大关节anchor误差.109474mm |
| cloth_sandwich源输入 | 100 | 最大绝对应变.103718 | 通过；离散帧box内部顶点深度0，面积比.904079..1.123415 |

刚指验收补充本fixture的回归阈值：maxedge<=2，target lag及左右高度差<=1mm，与既有hold条件同时成立。这些是拦截已复现22倍拉伸的场景阈值，不是一般材料定律。先前汇报“目标滞后为零”仅来自稀疏打印帧；以逐帧最大值.033569mm为准。详细结果在`results/dat-acceptance-fix/{rigid-grasp,soft-grasp,robot-grasp,sandwich}`，预实验在`results/rigid-grasp-regression/relative-two-mu07`。

数学/执行验证：`tests/motosim/check_moving_plane.py`已改为两pass跨侧约束测试，保留W1/W8、共同/相向/第三方限制、候选重排确定性、48个随机VT/EE、真实投影分离、旋转刚体整段曲线检查、每次3次graph重放逐位一致和FP64预算上界oracle。全部通过。`ruff check`、`ruff format --check`与`git diff --check`通过。

同状态Nsight：使用已保存sandwich第10步capture，W1、121布点+2body、20×5RF，各6次graph回放。旧源码/旧移动平面kernel冻结在`results/dat-acceptance-fix/before`，新旧读取同一capture；没有同时运行其他模拟任务。

| Nsight量 | 旧独立移动平面 | 当前两pass相对接受 |
| --- | ---: | ---: |
| eager DAT所有stage/dat_anchor子阶段GPU kernel合计ms | 2.763844 | 2.553098 |
| 其中几何VT+EE（含第一pass）ms | 1.209488 | 1.119285 |
| 其中独立第二阶段接受ms | .181187 | .065984 |
| graph整帧GPU kernel合计中位数ms | 12.213206 | 11.832906 |
| graph整帧GPU span中位数ms | 13.837968 | 13.752689 |

原始`before-profile.nsys-rep`、`after-profile.nsys-rep`、SQLite及`timing.json`均保存。整帧span变化很小，不声称显著整帧提速；此profiling包含graph-node追踪开销且是小sandwich，不当作大抓取或W8吞吐成绩。可确认本次接受阶段没有以更高测得成本换场景通过。

视频只生成一段刚指204步，复用经逐位比对的相同轨迹渲染到当前输出，不重新渲染整套测试。来源与SHA记录于`rigid-grasp/video-provenance.json`，FFmpeg完整解码通过；132帧截图确认两指同步、布面没有旧版严重撕扯形变。总览新增“DAT修复后”条目，旧失败视频保留作对照。

限制：既有相对接受每一pass可行，但有限两pass仍不能保证任意接触链完全释放，也不保证形状或能量最优。对旧的已经恶化的f128冻结状态，重新计算两pass仍得到约1.827的同一条边比，不能声称一次接受能修好任意坏状态。本次从0帧的受控双次回归证明修复了VID002的已复现场景，并撤销导致该回归的额外平面预算；不把它描述成普适消除locking的数学证明。VID003/VID004不据此关闭。

- [x] 用已捕获失败状态验证接受规则，保留候选完整性、解析plane和刚体共享接受量。
- [x] 修改失败路径，单次anchor发布，无额外搜索/几何读取。
- [x] 完整204步刚指/软指/关节指及100步sandwich验证，补充形变验收。
- [x] Nsight成本检查，合同、测试、身份和证据同步。

### 更新视频页面并处理三个布料场景震动（2026-10-05）
用户要求按顺序：先更新视频页面，再处理双机器人夹布、cloth_ground_box及sandwich的布料异常震动。继续VID003，不把之前的几何检查通过等同于动力学正常。
- [x] 更新同一视频页面，最新/历史结果身份明确，不再展示旧移动平面作为当前算法。
- [ ] 在当前两pass DAT下量化三个场景的震动，定位到trial、接触/材料力、接受或状态提交。
- [ ] 按证据修复，保持源场景参数；必要的合同变更先于实现，不以额外阻尼遮掩问题。
- [ ] 同输入完整回归，更新这三个视频、量化结果及性能影响。
阅读：motosim-scenes、dual-state-local-pcg、dual-state-dat-acceptance、contact-storage及相关数学；复用已有capture/诊断，避免重新生成无关视频。
发现run.py仍硬编码四pass身份，而当前实际默认两pass；先修正运行元数据来源。

当前sandwich第64帧逐outer回放与已保存轨迹逐位一致。first outer PCG软体线性残差3.451473N，与显式矩阵残差一致；初始RHS1.282817N，完整提议3.785mm。冻结同一H/RHS的FP64直接解提议1.239mm，非线性缩放残差降至初始的.04891；原4次有效PCG完整步反而为3.84936。矩阵对称相对误差6.77e-9，不能把有限PCG近似方向的过冲误报为DAT单独制造。
已有廉价法向积分实验补上episode权重后，100帧late RMS加速度3.062→3.002m/s²，尚未消除震动，不采用生产。接着仅作预算辨识：全outer inner20，以及仅第一outer inner20/其余inner5；不改变物理参数/子步/状态规则，元数据显式记录非均匀预算。

#### 当前两pass下的完整运动对照

全部121布点、原材料/质量/dt/摩擦，接触阻尼保持0。当前生产的额外改变只在场景默认预算：two_gripper_grasping和cloth_sandwich由20×5改20×10；run.py从场景读取默认且允许显式覆盖。其他场景仍20×5。新增analyze_motion.py量化accepted anchor，不把加速度指标当作正确性门槛。

| 场景/窗口 | 20×5 RMS加速度 m/s² | 20×10 | 几何检查 |
| --- | ---: | ---: | --- |
| 双机器人，t>=2s（frame240） | 1.501229 | .378177 | 408步通过；最大绝对应变.033466、顶点入box深度0 |
| sandwich，t>=.2s（frame20） | 3.061617 | .016765 | 100步通过；最大绝对应变.019126、顶点入box深度0 |
| groundcloth，frame20以后 | 3.711085 | 6.461881 | 增加预算反而恶化，不能按同一原因处理 |

sandwich首outer20、其他19outer5的115-action对照RMS .122277，优于原100-action但不如全20×10；未新增不均匀预算API。双机器人早期全程峰值RMS24.96241→10.75456m/s²，后段峰值5.62257→1.36513；不是仅挑一个帧。窗口值来自物理dt有限差分，包括真实驱动和撞击，不能直接等同于误差。三项数据和对照图位于results/cloth-oscillation-fix，当前视频页以不同新目录链接替换，旧结果保留；链接、FFmpeg完整解码、当前默认模型数组/接触/刚体及预算与已跑结果匹配均验证。

groundcloth隔离对照（材料均未采用更改）：20×10恢复源弯曲阻尼时间.02s后RMS2.688258、最大高度2.430854mm，只部分改善；去掉摩擦RMS6.908986、高度5.372705mm，不支持摩擦是唯一原因；只保留有旧法向乘子的plane曲率RMS4.736629、高度4.122691mm，试改已撤回；dt减半保持时长，RMS9.713708、高度3.393366mm（不同dt二阶差分峰值不直接当误差比较）。40×20高度4.064511mm，80×40高度2.258548mm；均有撞击瞬态，不能声称预算已经收敛。

源迁移差异复核：MotoSim scene_simulation.cpp会把shell厚度一半写入collision entity radius，plane_ccd和mesh_ccd再加入minimum_separation，接触力另加contact_offset。源groundcloth初始z=.001m等于.0005布半厚+.0005offset；当前只映射offset，故起始布悬空.5mm。仅把布初始z降至.5mm的20×10诊断，将前20帧峰值RMS50.306→.505m/s²，但后段仍有4.098785mm起伏，因此不是完整修复，没有改默认输入。原README已声明不膨胀厚度，不应冒称此前完全等价迁移。原例材料膜/弯曲阻尼时间均.02s，当前为0；已向用户询问希望恢复源粘性还是继续纯弹性，尚未改变材料。

被拒绝的廉价法向步长实验episode加权修正仅留在结果目录冻结副本，生产及tests默认未启用，源实验代码已恢复，避免留下不完整oracle更新。plane曲率试改亦已撤回，不进入默认。

Nsight同一新生成sandwich第10步snapshot，W1，原材料映射、6次独立恢复的graph回放：20×5整帧GPU span中位8.21525ms/kernel合计6.90410ms；20×10为12.33092/10.14018ms。整帧约增加50.1%，明确是预算换质量，不声称免费修复或吞吐提升。包含graph-node profiling开销，不外推W8或大型抓取。旧snapshot材料压缩表尺寸不匹配而被检查拒绝，改用当前模型重新capture后完成；未跳过形状检查。两个预算各自graph重复逐位一致。

当前尚在隔离验证接触depth=0的一阶力跳变：本地Newton的soft_avbd.py为未跟踪的后加文件，不能以此为官方实现背书；它与当前生产都存在depth<0取消C0稳定化的条件。新的独立合同continuous-contact-relaxation-experiment.md只定义受测plane改用连续depth-alpha*C0，force/dual一致，不改材料、预算或DAT；在验证前不作为生产修复结论。

#### groundcloth有限预算修正及最终采用

连续plane稳定化隔离对照RMS6.365960m/s²、最高4.852334mm（对照20×10为6.461881/5.097595），未解决问题，生产force/dual源码已恢复原样；不把可证明的力跳变直接宣称为此次起伏的主因。该独立合同保留为未采用诊断，没有另设生产路径。

保持20×5 RF，仅调整初始AL数值刚度的完整120步对照：

| 初始AL刚度 N/m | frame20后 RMS加速度 m/s² | 最高布顶点z mm | 最大边长比 |
| --- | ---: | ---: | ---: |
| 1600 | 3.711085 | 2.785335 | 1.014709 |
| 200 | 1.655789 | .995142 | 1.002091 |
| 100 | 1.260551 | .781656 | 1.001516 |

此处物理平衡高度约.5mm，因此相对地面的额外拱高2.285335→.281656mm（约降低87.7%）。采用100，不改变beta=1000、dt1/480、外层20、inner5、质量、膜/弯曲、摩擦、阻尼或DAT。它是针对该场景有限预算的AL参数修正，不是降低布的物理刚度，也不是全接触力律已普适修复的证明。邻近200同样改善，未以单个边界值作为证据。

采用后正常run.py无参数覆盖生成`ground-final`，与诊断`ground-k100`全部q/pose/control/dt逐位一致。最大布顶点进入箱体深度0，面积比.999004..1.002546；最后地面最小z=.499354mm。重复轨迹一致后复用其视频，video-provenance.json记录哈希和逐位比较，不重新渲染相同轨迹。

最后第120帧逐outer读数回放与保存轨迹逐位一致，force/dual oracle通过。outer20后箱子对布总竖直力-.098102794N（法向-.098102837N），箱子重力.0981N；本outer初始cloth RHS L2=8.8054e-5N，PCG线性残差L2=4.4014e-6N，trial-anchor最大差0。改善不是靠丢失箱体承载。原始dual-impact-frame120.json/npz保留于ground-final。

最终页面仍为http://127.0.0.1:8787/index.html：三项当前完整视频、明确预算/AL参数、motion.json、几何audit与原/新对照图；其他未更新视频明确标历史。ground原视频30fps相对dt1/480慢放16倍，新增实际速度与慢放切换。元数据读取实际DAT身份、预算、初始接触刚度与beta。

完成：页面更新；三项完整当前基线与受控对照；采用场景预算/AL参数改善并更新对应默认；完整视频、量化、输入与几何/确定性检查；20×5/20×10 Nsight额外成本已报告。仍开放：VID003关于所有异常运动的普适根因与完整物理正确性，源厚度/材料阻尼等迁移差异；本次不把数值调参的显著改善等同于这些问题全部解决。用户对恢复材料粘性的可选问题未回复，默认继续保留无材料/接触阻尼，当前改善不依赖其回复。

### 双机器人夹布仍异常：当前视频定位（2026-10-05）
用户明确指出20×10视频仍不行，要求“查”。继续VID003。本次先只读定位，不用整体RMS下降或末帧四指有接触代替夹取正确。
- [x] 从完整轨迹标出异常阶段与具体布片/指头。
- [ ] 核对关节目标与实际夹口、相对滑移、各指法向/摩擦载荷及布形状。
- [x] 对明确异常帧从0重放，分清local trial、AL接触更新、DAT接受及下一帧预测；保存相同轨迹验证。
- [x] 汇报可复核原因与现有验收漏项，更新页面诊断状态，不宣称仅增加预算已修复。
采用已读mathematical-algorithm-development技能，继续既有场景/dual-state/接触合同与数学，不另改参数试图绕过问题。

#### 本次定位证据（未修复，不关闭VID003）

复用了当前408帧20×10 RF轨迹，不重渲染视频。诊断脚本此前没有重放机器人control；本次仅修复probe_dual_impact.py与probe_overshoot.py的控制回放，并按body分别统计作用在布上的加权法向/切向力。第8与240帧从0回放，前后q/pose与原轨迹逐位一致；force oracle最大差约3.4e-5 N。生产算法、材料、预算未改。

- **异常先于夹取**：前15帧没有手指候选；前25帧四指均无接触载荷。第15帧布最高2.3676mm、COM1.5088mm，初始平布z1mm。FP64按同一stable-NH能量评估并减去rest值，第15帧膜能154.914μJ，整块布初始重力势能只有3.924μJ（以z=0为基准），约39.48倍。没有手指对布做功时，膜能单项已大幅超过初始机械能；当前accepted轨迹存在数值能量注入，不能解释为合理夹取褶皱。
- 第8帧20个outer的DAT后anchor与trial完全一致。outer1地面法向试算力75.798N；outer10..20地面法向力及乘子都为0，outer20开始仍有向下5.36894mN的净RHS，布自重仅3.924mN。该75N是未收敛trial上的罚/AL力，不当作真实施加整dt的冲量。
- 第8帧outer20，初始soft RHS L2=.07731665N，实际PCG线性残差约.00171N；把冻结矩阵交给FP64直接解，线性残差1.78e-5N，但完整步实际soft RHS变为2.92351N。全步导致重新接近/进入地面力区间；mesh活动数没有变化不代表plane未变化。不能将“换精确线性解”宣称为非线性收敛修复。
- 第240帧是夹口闭合、尚未正式抬升的状态。outer20开始四指作用在布上的竖直力分别−6.46081、−6.65955、−6.43710、−13.66386N，合计−33.2213N；地面+34.8904N，净RHS z=+1.66527N，soft RHS L2=2.83077N。该轮PCG线性残差.513808N，DAT对soft最终提议改动0。这里报告的是加权到布顶点的实际响应，非报告中的无符号lambda总和；很大的双侧预紧力本身不直接判错，但剩余不平衡不能忽略。第240帧实际夹口4.894/4.640mm，目标为−2mm（驱动目标重叠产生预紧，源轨迹如此）；末帧实际2.686/3.227mm。负目标间距本身不是新发现的迁移错误。

#### 膜近似曲率的确定性数学问题与归因边界

`src/vertex_lab/tile_math.py`的membrane_prepared及`tile_local_pcg.py`的elastic_action都使用`r=max(0,ln*(J-alpha))/J`。这是共同的PSD近似，不是两处矩阵action不一致。在无应力平布J=1处，未截断的s=−mu，其面积项二阶导数应与mu项抵消法向曲率；当前把s裁为0，留下人工法向刚度。

独立GPU生产macro+FP64梯度差分测试：单位直角三角形、mu=2、lambda=3、area=.5，生产法向块为`[[2,-1,-1],[-1,1,0],[-1,0,1]]`，真实膜能法向块随差分步长收敛到0（h=1e-6，最大约7e-12）。rest真实H为PSD，故这里额外法向曲率不是消除负特征值所必需。当前例mu=64000，等形5mm三角形对应单三角形法向顶点对角约32000或64000 N/m；不能把这个人工膜曲率称为材料弯曲刚度。原check_membrane_geometry只检查力对能量、近似H action对diagonal、对称和PSD，未检查该零应力法向极限，因而会通过。

该近似明确会把真实柔软的法向形变/旋转当成很硬的方向，但**本次未替换生产近似，尚未证明它单独解释全部能量增长及夹持异常**。不能直接将s恢复负值用于全局PCG：一般变形时需要保证整个元素/全局算子的PSD，不能仅凭per-vertex对角推导。

补充排除：第8帧outer1冻结矩阵中cloth/body交叉块严格为0。FP64重现9次PCG的cloth线性残差8.18824N（生产8.18833）；只在cloth块上跑相同9次得到5.88538N，仍未良好收敛。共享CG标量确有有限迭代影响，但不是充分解释，未增设独立求解分支。

可复核结果：`results/two-gripper-diagnostic/evidence.json`、`diagnosis.png`、`rest-hessian.json`、`disconnected-cg.json`；原运行目录下`dual-impact-frame8/240.{json,npz}`与`overshoot-frame8-outer1/20-{scan.json,system.npz}`。生成能量时必须把mu/lambda先转FP64再算alpha和rest基线；最初临时initial.py的能量列有FP32基线消减误差，已由energy_trace.py与plot_evidence.py重算，不作为证据。

页面原位置已改为“当前结果不通过动力学验收”，双机器人量化链接换成本次时序/能量/力残差图，原408帧视频保持，不重复渲染。现有通过条件（末帧接触、COM抬升、几何不穿透）确实漏掉接触前能量增长和受力不平衡。

定位阶段完成：异常从地面接触后的早期数值运动开始，夹持阶段有显著未平衡受压；已对明确帧分离DAT作用与求解残差。仍开放：对膜PSD近似与AL切换/RF的因果修正验证、夹取后的滑移/持久夹持完整验收。此次用户要求“查”，未采用新算法或再次增加预算。

### 授权修复双机器人夹布（2026-10-05）
用户要求“你修一下呗”，授权修复上述定位问题。继续VID003。
- [x] 修正膜近似的人工法向曲率，同时保持全元素PSD、action/diagonal一致、原力和材料不变。
- [ ] 同输入、20×10 RF完整408步，检查接触前机械能、夹紧受力与完整夹持；不以原passed字段代替验收。
- [ ] 复核共享VBD/PCG材料路径及sandwich/groundcloth，检查性能并更新当前视频。
第一步采用现有PSD近似的切向块，只将两个法向形变自由度的曲率换为真实膜曲率的PSD投影。这个2×2解析处理不需要全元素矩阵、EVD库、缓存或额外launch。一般受压时不能直接使用未投影负曲率。若完整场景未改善，不将数学单测通过宣称为修复。

法向修正初轮同输入408步：f15膜能154.9μJ降至3.39e-9μJ，f240净竖直残差1.665→−.525N，仍有受压残差。进一步核对完整元素导数，发现旧global action把逐顶点块的面积项扩展为全局action时缺少切平面上的跨列项；该项在单顶点对角中恰好抵消，故旧diagonal/action一致性测试不能发现。补充完整rest Hessian对能量梯度差分的检查，并将同一解析PSD近似覆盖切平面的对称/反对称模式。保持力、材料、预算；不增加EVD/全局缓存。

#### 膜切线修复实现与最终验证（2026-10-05）

实现位于tile_math.py与tile_local_pcg.py，新增membrane_tangent_coefficients供初始化和action共同消费。复用elastic_geometry中补偿叉积得到的法向，存入原局部geometry的空闲行；没有全局几何/矩阵数组。切平面基础算子的两个模式mu±s分别截到非负，再加入ln*g*gᵀ；法向2×2真实曲率独立PSD投影，用解析两特征值计算。不宣称它是完整6×6 Hessian最近PSD投影。完整rest Hessian与真实能量一致，包括先前遗漏的跨顶点切向项；其他变形仍使用明确的PSD近似。原力、能量、Lamé系数、膜/弯曲阻尼、RF/AL/DAT及预算不变。

初版法向重新计算用了普通叉积，在极共线时与原补偿面积不一致，导致测试负曲率/逆失败；已改为复用原补偿法向。失败日志保留，不把初版视为最终源码。最终214组测试通过：原166组（含64精确共线）、12旋转rest与各向拉伸/压缩48组；力对能量梯度、法向曲率对独立2×2谱投影、完整rest Hessian对FP64梯度差分、对称、PSD和diagonal/action一致。测试代码tests/motosim/check_membrane_geometry.py；日志results/two-gripper-diagnostic/full-tangent-rest-test.log。

最终双机器人结果results/two-gripper-tangent-final；模型全部data数组、控制序列和dt与当前失败20×10输入逐位相同（初始AL1600、beta1000、121布点）。408步完整抬升，末帧四指均保有载荷；最大边长应变1.894593%、面积比.995234..1.015248、布顶点进入box深度0。原顶点检测不构成所有三角相交的证明。完整视频已替换原8787页面双机器人条目，页面明确写未完全收敛。

| 量 | 修复前20×10 | 最终修复20×10 |
| --- | ---: | ---: |
| f15膜能（减rest基线，J） | 1.549137e-4 | 1.111981e-12 |
| f0..25最大膜能（J） | 7.174407e-4 | 1.661459e-7 |
| f240 outer20开始soft RHS L2（N） | 2.830771 | .782371 |
| 同时净竖直RHS（N） | +1.665269 | −.405671 |
| 该轮PCG线性残差L2（N） | .513808 | .292135 |

f240诊断从0重放与最终轨迹逐位一致。该轮地面力10.4511N、四指对布竖直力合计−10.8528N，DAT改动0。前期非物理大起伏的材料矩阵原因获得同输入修正对照支持；剩余受压不平衡仍显著，不关闭VID003。不能将线性残差降低或末帧夹住作为全部动力学正确的证明。

其他场景同参数回归：sandwich100步通过，后段RMS .016765→.005469m/s²；groundcloth120步通过原几何/保层检查，但f21以后RMS1.266793→4.875262m/s²，最高点.781656→.788240mm，末帧最低点.147751mm，接触距离.5mm仍有明显残余压入。仅法向修正的k1600对照也未彻底消除，不采用参数变更；生产ground仍原k100。共享材料修正消除错误刚度，并不自动解决低预算接触问题，ground动力学退步作为开放项，不更换页面成“已修好”。双机器人t>=2s RMS .378177→1.674203m/s²，修复后允许更多重力下垂/折叠，不能据此宣称余下运动全是正确或全是噪声；该量仍明确披露。

Nsight同一恢复的sandwich第10帧输入（W1，121布点+2刚体，20×10 RF，6次独立恢复graph，期间无其他GPU任务）：整帧GPU span中位10.6806→9.99458ms；kernel合计8.29786→8.03138ms；每帧2098次launch不变。10次冻结action的kernel累计.225152→.218273ms。热状态/系统波动仍有影响，不据此宣传稳定6%提速；本次未观察到W1额外开销，未测W8吞吐。所有6次graph输出各自逐位一致。原始nsys-rep/sqlite与timing.json位于results/membrane-normal-performance。run.py元数据补记两个材料实现源文件哈希，已跑最终结果补入实际版本哈希，避免视频版本歧义。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MAT004 | P1 | 膜PSD近似在rest保留人工法向刚度，global action漏掉rest跨顶点切向项 | 214组生产GPU数学回归；同输入f15膜能1.549e-4→1.112e-12J；源文件/结果见本节 | 已同步修正共享初始化和matrix-free action，保留原力和物理参数 | done | y：用户要求修复 |
| VID003 | P1 | 双机器人受压残差仍非零，groundcloth低预算波动指标退步；数学修复不等于全场景动力学验收 | f240竖直残差−.405671N；ground后段RMS4.87526m/s²；最新视频及完整轨迹 | 继续定位接触/RF有限预算误差，不能靠原passed字段、再增加预算或只挑改善指标关闭 | open | 用户要求修复 |

### 修复后剩余误差定位（2026-10-05）
用户继续要求“查”，沿用VID003，只做同输入诊断，不新增生产算法。
- [x] 对双机器人f240受压残差冻结同一线性化，比较RF方向、同action预算无RF与FP64直接解，区分线性误差和非线性误差。
- [x] 定位groundcloth当前轨迹的波动峰值帧，检查地面/mesh接触分支、AL更新与DAT。
- [x] 给出可复现的分项归因，保留仍未证实的原因，不重复生成无关视频。

#### 冻结系统分项辨识结果

本次只改诊断probe_overshoot.py，增加--compare-rf及接触/材料模型误差分解；未修改生产。每次从0回放，冻结当前outer的geometry、lambda、k、material prior和惯性目标，测试原RF-PCG方向、RF seed单独方向、相同action总数的无RF FP64 PCG及FP64直接解。RF history必须在initialize时保存，不能误用该轮结束后已更新的history；最初临时输出已用正确初始history重跑覆盖。所有最终扫描结束后原轨迹逐位恢复。

| 冻结状态 | 原RF-PCG完整步后soft RHS L2 N | 同action无RF（FP64） | FP64直接解完整步后实际RHS |
| --- | ---: | ---: | ---: |
| 双机器人f240/o20 | .459254 | .499768 | .441065 |
| groundcloth f24/o20（早期峰值） | .0102251 | .0101318 | .0107927 |
| groundcloth f120/o20（后期） | .0102983 | .0162417 | .0188013 |

直接解的线性soft残差分别约9.69e-7、4.05e-10、5.02e-10N。上述是固定AL状态下完整提议后的力重新评估，不是更新AL/刷新几何后的最终残差；不能与不同状态的数据混为同一收敛量。无RF对照使用FP64以避免将FP32舍入误认为RF差异；不据三个冻结状态推断全轨迹关闭RF的结果。证据不支持RF为这三个状态的主导误差，也不支持仅增加线性求解精度就消除实际残差。

将E=f(q+d)-[f(q)-A*d]分为mesh、plane及剩余bulk/惯性舍入部分。mesh/plane用与生产相同的冻结响应系数和解析刚体Jacobian计算线性作用，真实端点力由原生产kernel与FP64 plane oracle评估。每项是向量，下面范数不能相加；投影占比仅表示其沿总误差方向的贡献。

1. **mesh候选的曲率范围过宽**。tile_contact_slots.py中，force为零时仍令ContactResponse第4通道含episode*k；法向刚度适用于所有live物理候选，不仅已受载的持久接触。双机器人f240当前3818条零力，其中3808条乘子也为零、3534条离接触激活间距至少1mm，中位间距超出接触半径4.6298mm（AL半径.5mm），对应k中位1600N/m。ground f24有1954条零力零乘子，中位超出激活间距5.8134mm、1921条超过1mm、k中位100N/m。这些条目的真实力在受测步两端都为零，矩阵仍预测其产生力变化。
2. ground f24原RF-PCG的总E范数9.03727mN，其中一直零力候选的K*d范数8.30331mN、mesh全部误差8.32521mN、plane3.75809mN、bulk .124284mN。一直零力项沿总E投影占83.54%；该状态主要不是材料误差。双机器人对应总E .373130N、一直零力项 .249303N（沿E占47.26%）、mesh .256139N、plane .137699N、bulk .223353N，因此双机器人还有不可忽略的材料PSD近似/非线性误差，不能把全部归给候选。
3. **ground后期的地面激活切换是另一主项**。f120原RF-PCG完整步最大位移.133372mm，39点新受力、8点卸载；这39点在装配时plane曲率为0，端点已经产生力。总E10.20646mN，plane10.16084mN，其中新受力点9.91077mN；法向10.08518mN、切向1.23760mN。mesh1.91230mN、bulk .373174mN。FP64直接解反而激活48点，端点实际RHS18.8013mN，plane误差18.8312mN。该现象是普通接触激活的连续力折点/刚度切换，不应全称作一阶力不连续。
4. plane depth=0的C0条件分支另有一阶跳变。固定同一前后状态，将其与连续depth-alpha*C0力差分比较，f120原方向相关误差2.07225mN（直接解2.08177mN）。这不是此帧最大的贡献。与新激活项有重叠，不能直接相加或相减后声称精确比例。

结论边界：已定位的是受测状态的线性模型误差和受力候选范围；需要受控完整轨迹修正才能证明消除所有波动。接触缓存/历史的持久化与给所有搜索候选完整法向曲率是不同决定。建议后续保留身份和历史，先修正曲率参与范围；地面则需处理本轮从零到非零力的分支切换，不能只移除RF或仅增加PCG精度。本次“查”不采用新物理法则、活动集或截步策略。

数据：results/two-gripper-tangent-final/overshoot-frame240-outer20-{scan.json,system.npz}；results/tangent-fix-ground/overshoot-frame24-outer20-{scan.json,system.npz}、overshoot-frame120-outer20-{scan.json,system.npz}及dual-impact-frame24.{json,npz}。源探针ruff/format与git diff --check通过。VID003仍open，未重复渲染视频。

#### 上述诊断结论更正：投影力与求解矩阵不能混同（2026-10-05）

- [x] 用户指出“有刚度但是不等式会clip掉它”；复核clip、法向矩阵及既有合同。
- contact-storage合同明确规定零力slot保留episode*k法向求解块，力仍由max(0,lambda_n+k*eff)及摩擦锥投影给出。现代码符合这一规定。此前本记录已说明该块来源于primal-dual/Schur构造，不能当作投影后力的精确导数来要求一致。
- 撤回上一节“mesh候选的曲率范围过宽”作为已证实缺陷的定性，也撤回基于该诊断直接删除零力曲率的建议。“矩阵弹簧”不等于额外物理吸引力；不等式投影使分离分支响应为零。
- E=f(q+d)-(f(q)-A*d)及分项数字仍为测量事实，但只刻画当前求解矩阵相对真实力变化的差异，不能单独证明这种primal-dual近似错误，更不能证明其导致异常运动。是否拖慢收敛、完整primal-dual消元/RHS/对偶推进是否一致需另外验证；VID003仍open。
- 本轮未改生产算法，未采用上一回复提出的曲率清零、连续力律或trial步长筛选方案。

#### 法向矩阵、RHS、投影与对偶推进一致性复核（2026-10-05）

用户要求继续查证，不授权更改生产算法。
- [x] 对照MotoSim ScalarPdal原始投影线性化、Schur RHS及dual恢复，区分当前借鉴的矩阵与完整方法。
- [x] 核对本项目response/PCG action/endpoint AL各自状态、符号和权重，检查旧Schur测试覆盖边界。
- [x] 在已有抓取冻结状态上量化与完整更新的差异，报告可证结论，未证根因保持open。

关联合同contact-storage、local-only-pcg、dual-state-local-pcg；数学runtime。诊断不得把零力保留曲率本身判作错误，不修改生产力律/预算/DAT/RF。

复核完成（本段取代上一节关于“无效刚度”的根因定性）：

1. **法向配套性未发现漏项。** 令P=max(0,lambda+k*eff)、s=1[P>0]，MotoSim的primal块为gamma*k*(1-s)JᵀJ，交叉块B=-gamma*s*J，D=gamma/k，dual RHS=-gamma*(P-lambda)/k。消元给gamma*k*JᵀJ及gamma*P*Jᵀ，正是当前mesh normal response。force clip不会删除PCG中的求解块，但零力行没有额外吸引力。常数法向块相对于投影力导数的差异是该近似的一部分，E不能作为本方法应为零的正确性残差。
2. **不能把缺少显式dual回代认作当前bug。** MotoSim mas/primal_schur.cu:292做线性dual恢复，但global_only/problem.cpp:294接受trial后调用residuals.cu:94的endpoint投影，参考乘子固定为linearize_projection保存的reference_lambda，lambda_new=max(0,reference-rho*c_new)。当前SlotState在PCG内不改，finish也从同一个旧lambda投影endpoint；两者法向更新结构相同。当前仍不等同MotoSim完整方法（摩擦、C0、k推进、globalization各自不同）。
3. GPU原有check_contact_persistence重跑通过：W1/W8生命周期和graph、128个法向显式Schur/力及摩擦锥case。新audit_contact_update.py只读已有GPU capture，双机器人f240的20outer共81331行、ground f24共41047行，逐项核对endpoint法向/摩擦乘子、episode更新及法向块消元恒等式。所有oracle零力行的GPU存储force严格0。双机器人法向AL最大误差6.37778e-6N、完整向量最大误差6.18722e-5N；ground分别1.46839e-8N/1.11703e-7N。对应k误差最大6.30448e-5及3.84654e-6N/m（来自原逐位轨迹探针的GPU核对），未出现重复episode缩放或额外累加lambda证据。法向消元RHS FP64误差<=2.22e-16N，矩阵<=2.28e-13N/m。
4. **另外验证了一阶力跳变。** 现mesh/plane均用eff=depth（depth<0）或depth-alpha*C0（depth>=0）。clip后单侧极限差是max(0,lambda_n)-max(0,lambda_n-k*alpha*C0)，不应无条件写成k*alpha*C0。f240的20outer有291次带非零极限差的depth分支跨越（接触行/outer事件，不是291个唯一物理接触）。最大例outer6、EE key(1,230,358)，lambda_n=.076736074N、k=1600.12427N/m、alpha*C0=15.813786um、episode=1，极限差.025304023N。生产make_slot_response同参数固定几何，仅控制depth至-10nm/+10nm，实际GPU法向力.076723409→.051451327N；±100nm也验证两侧。证实是有限跳变，非clip到零或浮点舍入。此处depth=0是AL接触半径边界，不是DAT表面碰撞本身。该跳变在response和finish中一致存在；它的存在已验证，但它是否主导完整视频异常仍未证明。

新证据：two-gripper-tangent-final/contact-update-audit-frame240.json（含生产GPU边界采样）、tangent-fix-ground/contact-update-audit-frame24.json；日志results/two-gripper-diagnostic/contact-update-{grasp,ground}.log和contact-consistency-unit.log。没有新全程模拟/视频，没有更改src、合同、材料、预算、RF、DAT或接触策略。法向配套审查完成，VID003异常运动仍open；不以此诊断授权曲率清零或连续力律改动。

### 材料参数试验（2026-10-05）
用户“调材料参数试试”；先延续当前双机器人夹布问题。
- [x] 复用runner增加显式膜/弯曲倍率，保存实际参数；不改生产求解器或默认场景。
- [x] 同20×10 RF、dt1/120、408步跑膜E/4、弯曲B×10及组合，核对唯一输入差异。
- [x] 对比抓取、阶段运动和形变，生成同步视频并更新页面。
按独立motosim-material-parameter-experiment合同执行；contact-storage、dual-state-local-pcg、motosim-scenes定义的接触和工作流不变。当前基准results/two-gripper-tangent-final。

本轮材料试验完成：runner新增正有限膜/弯曲倍率（默认1），三组完整408步保存于results/material-parameter-trial。所有model.npz字段逐项与当前tangent baseline比较，除tri_materials前两列/edge_bending_properties第一列按倍率缩放外完全相同；控制逐位相同，dt/outer/inner/RF/DAT与材料kernel SHA相同。没有改src、接触或阻尼。

|参数|合拢0.85–1.8s RMS m/s²|提起2–3.3s RMS m/s²|末段3.3–3.4s RMS m/s²|最大边长应变|
|---|---:|---:|---:|---:|
|原E160MPa/B7.111e-7Nm|1.5761|1.7211|.8582|1.8946%|
|膜E/4|.9501|1.1289|.8313|1.7970%|
|弯曲B×10|1.3769|1.6433|1.2052|1.8561%|
|膜E/4和弯曲B×10|1.0141|1.8031|4.3457|1.6358%|

四组t>=2s的169帧全部四指有受载接触；新三组runner和独立geometry audit通过，无布顶点进入box（不等于完整连续相交证明）。只降膜刚度在合拢/提起阶段RMS降低39.72%/34.41%，组合早期平稳但末段明显恶化，不能仅取早期宣称成功。仅降膜组最终布平均高度61.052mm、最低46.780mm，原55.619/43.498mm。加速度包含真实运动，不据此证明物理正确或根因消除；未采纳默认参数，VID003继续open。

compare_materials.py生成409帧四格同步video、comparison.json/png，摄像机统一跟随规定lift目标而非各自布运动；视频完整FFmpeg解码通过，1200×900、30fps、13.633s。总览首页新增材料对照卡，独立页面http://127.0.0.1:8787/material-parameter-trial/index.html。未重新生成其他无关视频。首次对照启动早于组合轨迹落盘而退出，待组合完成后正常重跑，无物理运行失败。ruff及diff检查通过。

### 布边异常定位（2026-10-05）
用户纠正：关注布边异常，不是整体加速度；请求“查”。撤回上轮仅凭RMS判断材料组优劣的结论，保留测量事实。
- [x] 对四条实际边界的轮廓/局部弯角定位时刻和顶点，不以整体RMS或全局最大边应变替代。
- [x] 区分边长改变、内部hinge折叠、接触/接受造成的运动，并沿对应顶点取证。
- [x] 输出布边标注图与可证结论；未证根因不判修复，不改生产材料/接触/求解器。
延续VID003。使用现有四组完整轨迹及当前膜/弯曲/双状态合同。

布边诊断结果（取代整体RMS改善的形态结论）：

- 实际边界按y-min(0..10)、x-max(10,21,..120)、y-max(110..120)、x-min(0,11,..110)追踪，四角自身90度不计入边内转角。原参数合拢阶段x-min顶点55 / x-max顶点65达到约174.3度；frame180局部三点44/55/66的两段边长4.99943/4.99984mm，两底点相距.502146mm，中点离两底点中点4.99333mm。原11×11网格只有这两条5mm线段表示该褶皱；两边随夹持闭合形成近对折单hinge形状，并非边长被大幅拉长。四组材料frame180的局部尖高4.9933..4.9945mm、底宽.5021..5058mm，几乎相同。材料试验没有消除这个异常边形。此处只解释离散几何机制，不把未做网格收敛的形态认定为物理正确。
- 原轨迹所有内部hinge的面积阈值均未失效，最小双面积2.48808e-5m²，大于1e-6阈值；无相邻物理帧角度跨±pi。check_bending_capture调用实际production bending macro，6帧(60/102/180/240/330/408)共1680个hinge，与FP64能量中心差分对照；最大force误差2.50339e-10N、最大net-force误差1.55882e-10N。没有发现这里弯曲force漏算、符号反向或角度分支跳变；该核对覆盖macro与真实输入，不宣称穷尽runtime所有装配错误。
- 提起阶段另一条边(y-min)顶点6在frame316→317由4.08947°变37.34339°，frame318达55.42974°。对侧y-max顶点116靠近：两个提交点距离frame314/315/316为5.4497/2.5172/.61385mm。frame317预测trial已经越过冻结法向接触面；第1outer涉及点6的10条受载self-contact（不是刚体接触），旧法向乘子均0，主要行法向违反1.305..1.814mm、单行Fn约2.09..2.90N。GPU物理response经原weights散射到点6为(1.76957,-22.82869,2.50846)N，模23.0342N；法向模16.8056N、切向模7.1654N。不得把trial法向违反称成提交态实际穿透，也不得把outer迭代力乘dt当作物理冲量。
- 同帧local已把点6/其边邻点5、7推成23.64°(outer1)、30.95°(outer4)、37.34°(outer20)。每个outer这三个点的trial_after与anchor_after逐位相同，局部DAT接受差为0；预测DAT有截断，不能称整帧DAT完全不参与。outer10/20点6已无非零self-contact response，但既有形态继续演化；仅凭contact消失不能说完整非线性已收敛。此次折角形成不能归因于“DAT把这三点分别截断”或前轮C0小跳变；入口这批旧lambda=0时depth=0的clip后单侧力跳变是0。多条受载接触的权重/法向不同，不能未经核对认定它们是去重bug；但已定位需要辨识的局部响应集合。

证据：boundary.json / boundary-marked.png / closing-profile.png / boundary-angles.png，edge-event317.json/png、bending-force.json/npz；图表均基于真实保存顶点。probe_dual_impact frame317回放整帧提交q/pose逐位相同。首次探针在outer10的FP64/GPU力oracle上失败：1/16671个分量相差.00183979N。新增显式--record-oracle-mismatch模式记录失败而不弱化assert阈值（默认仍报错），完成轨迹输出并标oracle_checks_passed=false。该mismatch支持为[69,70,80,47]，不含本例边点6或116；未把失败oracle称为通过。

分辨率反证尝试：独立probe_edge_resolution把11×11改21×21，原面积/密度/物理材料和控制不变；原262144搜索缓存第一帧溢出，保存失败report与初帧，未扩大生产缓存或采用新默认。该次没有有效细网格轨迹，不能拿它证明粗网格是唯一根因。独立合同cloth-edge-resolution-diagnostic记录试验范围；本轮不继续投入新shape/cache重编译，已有几何和局部接触证据仍有效。

材料页面及总览卡已撤回“仅降膜刚度形态改善最好”表述；保留原RMS数据并明确不代表布边改善。生产算法/参数均未改。本轮完成两阶段直接机制定位，VID003仍open，尚未完成分辨率收敛或该局部接触集合的因果ablation，不宣称修复。

### 采用单夹爪材料并调软（2026-10-05）
用户要求“参数改成那个单个指头夹布的参数，但是搞软一点。指头不要换”。授权双机器人场景材料默认输入变更，不授权更换指头或求解器。
- [x] 单夹爪high-stiffness-v1的膜400N/m、板弯曲7.111111e-5Nm各取0.5；泊松比0.25。仅换弹性系数，保持当前质量、网格、零材料/接触阻尼、全部接触、手指、关节、控制及预算。
- [x] 完整408步、20×10 RF、dt1/120；核对保存输入及控制的唯一差异，检查抓取与布边形态。
- [x] 更新现有材料视频页面，不重跑其他场景。

本轮三项完成：场景默认膜=200N/m（等效E200kPa）、B=3.5555556e-5Nm、nu=.25，来源profile和0.5倍率写入run.json。输入与results/two-gripper-tangent-final逐项比较，只有tri_materials[:,:2]和edge_bending_properties[:,0]改变，分别为旧值/800和旧值×50；其余NPZ字段逐位相同，实际409帧控制也逐位相同。保留零材料阻尼，不把原cm制的弯曲系数直接搬到m制网格。check_inputs六场景及409控制采样通过，ruff和diff检查通过。

完整408步保存results/material-parameter-trial/single-gripper-half，runner通过，提起阶段四指受载169/169帧，最终均高60.1437mm/最低47.963mm。独立audit未全部通过：无cloth vertex inside box，但边长最短55.59%（压缩44.41%）、最长117.21%（拉伸17.21%），最小面积比.56578，超过原形变阈值；保留失败，不修改阈值。合拢x-min/x-max尖褶仍约174.26°，y两侧合拢最大转角从38.59/41.65°降为6.16/6.77°；提起y-min仍出现167.48°折角。材料改变影响形态但没有消除所有布边异常，VID003继续open。

已生成409帧双栏同步视频（原参数vs新参数），使用同一规定升降相机；检查180/408帧并完整FFmpeg解码。现有material-parameter-trial/index.html顶部更新本轮参数、视频和未通过的形变检查，下方保留历史试验。没有重跑或重渲染其他场景，没有更改src、手指或驱动。

### 初始运动与场景合理性复查（2026-10-05）
用户指出整个设计诡异，包括开头布的移动。先只读诊断初始布/地面/手指间隙、规定轨迹、实际运动与首次受载；不继续调材料，不把最终提起等同物理正确。保留VID003 open。
- [x] 核对初始与早期布运动、接触和控制设计，定位能解释/不能解释的部分。

早期轨迹复核：第1帧布从z=1mm落至地面接触高度0.5mm；前16帧平直，xy变化为浮点量级。第17帧开始扰动，第32帧max z=1.10741mm，首次四指非零受载在第35帧。第30帧指底2.6449mm、布最高.9799mm，至少1.665mm竖直分离，超过.5mm接触半径；该帧全20outer的实际GPU mesh ContactResponse严格0（含布自接触），重放q/pose逐位相同且force/AL oracle通过。此时布的拱起不是手指物理接触力造成。零响应行仍可参与线性求解，但本轮证据不判其Schur矩阵定义错误，也未做因果隔离；需继续区分地面响应、RF和未收敛的求解耦合。

场景规定驱动也需与异常区分：单指宽10mm，最终中心目标±4mm相当于2mm总过行程；下压指底目标.15mm，实际布/地面接触使指底约1mm。这些是原场景预紧设计，不是本次材料修改产生；它们不能解释第17–32帧的无手指受力拱起。检查源文件注释写“0.8mm”与实际.01365-.0135=.00015m不一致，应以几何和轨迹实值为准，不沿用注释。未修改任何算法或场景输入；本轮已核对初始运动及设计，VID003仍open，未修复。

### 重设双机器人抓取输入（2026-10-05）
用户明确要求修改场景setup。保留手指/机器人资产、布材料和现求解器；重设初始支承、接触邻域和驱动时间线。
- [x] 布从地面接触高度0.5mm开始；手指初底高2.5mm，短暂停稳后下降至目标底高0.9mm，避免旧0.15mm压入地面接触层。
- [x] 每台升降重力补偿使用自身0.474kg，而不是旧0.96kg；闭合目标保持0.8mm正净间隙而不是-2mm。
- [x] 物理接触margin改0.5mm，不让10mm邻域作为接触响应缓存；DAT实际运动覆盖不改。
- [x] 408步20×10 RF完整验证、早期无接触运动检查和视频；如仍有异常不宣称setup完全修复。

重设完成，完整408步results/two-gripper-setup-v1。模型与上一轮材料相同的single-gripper-half对照，NPZ只有rest和metadata改变；tri/edge材料、质量/网格逐位相同，未改src求解器或手指资产。输入checks验证六场景、净间隙、真实质量补偿、初始/接近底高以及全部阶段连续性；ruff/diff通过。

新run/audit全部通过：提起169/169帧四指受载，最终布均高57.5753mm/最低46.1856mm，各指法向乘子聚合约1.87–2.03N（旧10.09–10.44N）；此为接触行聚合，非单指净合力。最大边长变化.206943、面积比.807789–1.097854，无cloth vertex inside box（不是连续完整相交证明）。首次受载f56；此前max z=.587122mm，相对静态接触高度提前拱高.087122mm，旧.607408mm；提前xy最大.000613mm，旧.051079mm。首次受载前仍有小幅扰动，不能称消除。

布边提起y-min/y-max最大转角由167.48/46.64°降到19.84/17.72°；中央x-min/x-max尖褶仍约174.2°。同物理时间窗提起RMS加速度由1.213升到4.434m/s²（不同控制轨迹，不能据此直接断言物理正确或错误），未宣称动态完全修复。场景改善与求解器未收敛问题分开，VID003保留open。

只为该case生成新旧setup双栏409帧视频，检查180/408帧，完整FFmpeg解码通过；material-parameter-trial页面顶部已更新新setup视频、参数、通过检查及剩余问题，首页卡链接同步更新。其他场景未重跑/重渲染。

### 清理与提交（2026-10-05）
用户要求“清理代码先commit”，保留已接受当前实现，不继续算法实验。
- [x] 将绑定旧结果路径的一次性绘图/材料比较/网格试验归档至results，保留可复用回归检查和历史证据。
- [x] 清理过时默认值/入口描述，保证诊断从保存控制回放而不是套用新场景控制；不改变求解器行为。
- [x] 运行相关静态/输入/膜与DAT回归；VID003保持open。
- [x] 提交当前版本。

清理结果：4个固定结果路径脚本（analyze_cloth_edges、compare_materials、probe_edge_resolution、check_bending_capture）及2份未采用/失败试验合同归档到results/diagnostic-source-20261005，不加入版本库；原视频和证据未删除。保留通用analyze_motion、audit_contact_update、膜/DAT回归和诊断。DAT身份从生产单一常量读取，移除抓取元数据的静默fallback。旧DAT入口仅使用生产默认pass数，不维护另一套算法。

诊断回放改为直接读取trajectory.npz的已保存joint_control；新旧setup不再相互污染。单outer反事实分支未支持joint dual更新，机器人输入现在显式拒绝该可选分支，普通完整trace不受影响。本次没有更改力律/材料/预算/生产求解行为。

验证：ruff format/check、git diff --check通过；check_inputs六场景通过；check_membrane_geometry 214cases（64个精确共线旋转、12个旋转静态）通过；check_moving_plane W1/W8/刚体曲率/3次graph重放通过；对旧single-gripper-half第30帧重放，保存控制恢复后q/pose逐位一致，全部force/AL oracle通过（未启用忽略oracle失败选项）。日志results/cleanup-{membrane,dat,replay}.log。408步新setup采用上轮已通过结果，本次未改模拟行为，未重跑无关视频。提交范围含当前膜切线修复、两passDAT、setup及必要回归/文档；VID003保持open。

### 当前setup速度统计（2026-10-05）
用户要求统计速度；只读profiling，不调整实现或场景。
- [x] Nsight Systems 2025.3.2 CUDA/NVTX全408步graph级追踪，排除编译/初始化/捕获/预热和视频生成。
- [x] 冻结第240帧6次node级graph回放，以逐kernel签名匹配eager顺序归因；全部q/pose与已保存轨迹逐位一致。

配置：commit f2d3798，RTX4060 Laptop、接电；W1，121布顶点/总169顶点，6刚体6关节，20outer×10actions（RF+9PCG），dt1/120，cache/contact capacity262144。全程final q/pose逐位一致。408步Simulation.step NVTX平均9.03905ms，中位8.96945ms，P95 10.19314ms，范围7.06324–11.37195ms；GPU graph平均8.75182ms，含控制提交全段3.70496s（step范围累计3.68793s），约110.63步/s。不含视频/逐帧状态导出与contact诊断。

分项是独立的第240帧node追踪6次均值（带node profiling扰动，不与9.04ms相加）：PCG+RF含刚体/关节action 5.71984ms；DAT搜索/几何/接受2.06173ms；软体/接触/刚体/关节装配.689087ms；physical contact refresh .503496ms；其余状态/关节/未细分kernel .866817ms；kernel合计9.84096ms，kernel外范围1.63587ms，整步11.47683ms，2361kernels。kernel外包含间隙、同步及host检查，不能全部称归约成本。原始报告、SQLite、脚本、各帧/分项与验证结果results/timing-setup-v1/summary.json等；无手工计时。此次只测当前小场景，不冒充6600顶点原抓取或W8结果。

### 小型混合场景全面性能优化（2026-10-05）
用户指出121布顶点+6刚体9.04ms太慢，授权优化。保持当前setup/material/20×10RF/接触力律、DAT接受预算、失败检测与完整408步物理任务。
- [ ] 定位并优化软体中心调度、稀疏接触action、刚体/关节kernel依赖、RF归约及DAT固定并行度。
- [ ] 冻结状态验证耦合action/初始化、W1/W8相关回归；完整408步检查抓取/形变。
- [ ] Nsight同配置复测整段与分项，仅保留有收益且通过检查的改动。
原测量results/timing-setup-v1；禁止用降低迭代数、改变模型、跳过零响应候选或缩小安全容量制造提速。

用户纠正：不要小场景特判，要求成体系cost model和针对性布局。已撤回按G<=256选择缓存/中心数的未验收变更；独立关节融合候选保存在results/timing-setup-v1/pending-joint-fusion.patch，生产src恢复f2d3798。未将这次候选吞吐结果冒充最终优化。后续先统一材料/接触/刚体/关节/归约依赖和W1/W8资源成本建模，再选择布局；生产合同不预先纳入未验证调度。

成体系cost model首轮证据：results/cost-model-20261005/inventory.py/json从真实编译前plan统计W1/W8。121软点组W1材料逻辑线程2/128，W8为16/128；6603点原抓取的5625点膜/弯曲组W1为16/32、W8为128/128，而462点tet组和516点混合组仍分别为2/128（W1）或16/128（W8）。这不是只发生于小场景，而是“低block数材料组继承128接触worker布局”的系统问题。这里是静态逻辑线程比例，不冒充硬件occupancy。

使用此前用户授权的管理员权限，以root运行Nsight Compute（普通用户ERR_NVGPUCTRPERM；未修改驱动/系统配置）。对f2d3798冻结第240帧的material action（基准operator逐位相同）采集15pass硬件计数器：128blocks×128threads，70regs/thread，shared约1.58KB；平均active lanes4.80/warp、非predicate-off4.18/warp；82.17% scheduler cycles无eligible warp；barrier wait占采样warp等待约64.6%；DRAM吞吐2.30%、5.86GB/s，L1命中85.65%、L2命中72.27%；无local spill。Ncu replay时钟1.54GHz、单kernel22.34us，不能当作Nsight Systems生产action耗时或推算其82%可实现加速。证据支持优先修正phase线程布局/同步，不能称该kernel已达到DRAM带宽极限。

数学模型docs/math/solver-cost-model.md区分issued instructions/有效lane、各级memory transactions、dependency/barrier、resource occupancy和critical path；拟定布局docs/contracts/solver-layout-design.md给出material/contact/body/joint/RF/DAT的数据所有者、布局和融合依赖。此为未晋升设计：还缺多规模校准系数、候选布局性能与留出样本预测误差，不把文档等同完成性能优化。待验收joint fusion patch仅保留results中；生产src与f2d3798一致。


### 2026-10-05 — execute workload/layout optimization

User: "做". Continue the systematic cost-model request; do not use scene-name or particle-count shortcuts. Protect the 6603-vertex throughput path.

- [ ] Implement and verify body-owned contact/plane/joint action without producer partial round trips.
- [ ] Measure material/contact worker alternatives and select using workload/resource evidence.
- [ ] Nsight whole-step timings across demos, with original grasp W1/W8 regression.
- [ ] Record actual speedup and remaining floor; do not claim the requested 10–100x expectation achieved without evidence.

Body action changes the fixed FP32 reduction tree only. Physics, budgets, DAT, contact persistence and controls remain unchanged. Baseline: `results/timing-setup-v1`, cost evidence: `results/cost-model-20261005`.

User correction: "像小例子你应该思考如何塞进一个block内避免通信". Move the optimization boundary to the complete coupled local solve. Phase-level improvements above do not fulfill this request. Implement resource-qualified block residency; retain distributed execution for worksets that do not fit. Mathematical RF/PCG, outer budgets, AL and DAT stay unchanged.

- [ ] Complete local residency and resource eligibility.
- [ ] Coupled/RF oracle and deterministic W1/W8 replay.
- [ ] Complete-local and full-demo timing; preserve large-world throughput.

Implementation/evidence update (2026-10-05):
- Body-owned contact/plane/joint action and frozen ten-coefficient inertia reuse implemented. Standalone body and four-joint-type coupled operator oracles passed. Frozen current-gripper action relative L2 error 3.37e-8; assembly RHS/inverses unchanged. Removed eager registration of unused former action chunks/reducers.
- Material workers use unused lanes of each existing owner warp, leaving center/grid ownership fixed. Complete W1 demo Nsight step means, f2d3798 / phase-optimized: two_gripper 8.985/6.945ms; sandwich 8.090/7.081ms; ground_box 8.944/8.359ms; box_stack 4.342/4.384ms; free_flyer 2.461/2.337ms. No assertion of 10–100x. Geometry audits passed for these runs; two_robot_contact fails DAT in both paths and remains unresolved.
- Original grasp profile uses its actual cache capacity1048576 (an earlier harness default262144 caused invalid overflow runs; those are excluded). W1 full204 accepted: baseline18.636ms / phase-optimized16.291ms. BaselineW8 full20449.863ms; optimizedW8 interrupted by concurrent source refactoring during Python macro inspection and must be rerun. Do not use that failed run as a performance result.
- Resident complete-local implementation is an explicit candidate, not default dispatch. It keeps RF, all inner actions/updates, vectors and world reductions inside one block. Static resources include geometry factors and corner-action shared scratch, actual device thread/shared limits; large worlds are rejected before compilation. No reduced iterations or omitted contacts.
- Early resident schedules on the historical frozen gripper local: distributed203.3us versus resident357.0us; geometry-factor cache alone413us; four material workers/two body warps287.3us; element-owned actions274.5us. These are failed performance candidates, not claimed improvements.
- During widening, TileLang replicated a fragment with extent smaller than block threads, causing multiple shared X+= writers. Fixed by giving reduction/update fragments at least the full block-thread extent. Prior unguarded variants are not valid production candidates even when one run passed tolerance. The checked-in test now verifies deterministic replay as well as distributed local displacement/residual/RF history/diagnostics.
- Explicit synchronization candidate on freshly replayed current setup f240: distributed158.6us, resident209.2us (100 Nsight graph samples). This input is not the historical frozen snapshot and must not be compared directly against its203us baseline. W1 output relative errors below3e-5, exact repeat history. W8 and full-trajectory validation pending. No promotion of the slower W1 cloth schedule.

User correction (2026-10-05): “你别只优化个求解啊 全部流程都优化”. The acceptance unit is the complete timestep. Stop spending further iterations exclusively on local RF/PCG candidates. Preserve the candidate evidence, but do not mark the task complete from local timings.

Requested workflow, in order:
- [ ] Prediction and beginning-of-step state: eliminate redundant copies/publications and empty work.
- [ ] Contact search/geometry, persistent identities, ordering and CSR publication: model real work and communication, preserving all required pairs.
- [ ] Material/contact/body/joint assembly and complete RF/PCG: carry the current local candidate only where complete-step evidence justifies it.
- [ ] Trial publication, joint/contact AL updates: combine compatible owners and avoid reloading published state.
- [ ] DAT preparation, search, two-pass acceptance, anchor publication: preserve safety/curvature and optimize the entire dependency chain.
- [ ] Final committed poses/coordinates/velocities, counts and error reporting: publish once at the required boundary.
- [ ] Nsight complete-step W1/W8 across the demos and original6603 path; report the full cost table and full trajectories. No reduced physical or iteration budgets.

### 2026-10-05 — complete-flow optimization, not local-only

Implemented topology/resource-qualified nonlocal work:
- Resident BVH growth uses preplanned bottom-up node IDs. Only the nodes of each level are visited; an inactive cache resets query size without loading/writing the tree. Shared bound/dirty footprint, not vertex-count threshold, selects eligibility. General ancestor path remains for larger trees.
- Trial/body publication, anchor-bind/body motion/curvature, anchor-accept/body publication and final commit join in a resource-qualified world block. Same point macros serve distributed and joined owners.
- Analytic plane AL and mesh-slot AL share one loaded trial geometry, retaining every live slot, Coulomb projection, episode decay and stiffness growth. Count clear and count publication are integrated.
- DAT count/header reset, acceptance initialization and analytic-plane curvature caps share a block with an explicit initialization/atomic-min barrier. The actual two-pass pair acceptance is unchanged.
- A static contact-support proof eliminates mesh search/geometry/slot matching/CSR/action dispatches only when a pure rigid topology has no allowed distinct-body pair. Soft vertices or any unfiltered pair retain the full mesh path. Plane dynamics, friction, DAT curvature and capacity/failure gates remain. This is not removal of zero-force contact stiffness.
- Added CSR substage NVTX ownership; attribution now separates body action, joint, RF/vector, state/AL and search costs.

Verification:
- `check_small_tree_grow.py`: exact bounds/dirty/query sizes for W1/W8, VT/EE, curved/linear, incremental and inactive updates against ancestor propagation.
- `check_outer_transitions.py`: W1/W8 distinct-world loaded states, all visible phase buffers exactly equal for distributed/joined vertex/body transitions, failed diagnostic gating, plane/mesh AL and DAT preparation.
- Full W1 trajectories: two_gripper408, sandwich100, ground_box120, box_stack40, free_flyer240. All q/pose arrays exactly equal to phase-optimized-v2 before the nonlocal changes. Finite and available geometry audits pass; pure rigid cases have no cloth geometry audit, so an empty audit dictionary is not an intersection certificate.
- W8 two_gripper408 and original6603 grasp W1/W8 full204 completed without solver errors. Original W1 q exactly equals phase-optimized-v2. Original W8 versus f2d3798 has substantial trajectory differences (maximum17.486cm, final RMS5.746cm over vertices), not attributable yet to this nonlocal refactor rather than earlier material reduction changes; retain as open physical-equivalence issue. Both baseline/current W1/W8 satisfy the existing >=50mm tracked-patch hold-height criterion (current W8 minimum261.919mm). Timing harness did not log bilateral forces; do not claim the full force/strain/inversion grasp certificate from timing alone.

Nsight Systems complete-step means at unchanged budgets (phase-optimized-v2 -> complete-flow, ms): two_gripper6.945->6.331; sandwich7.081->6.780; ground_box8.359->8.170; box_stack4.384->4.252; free_flyer2.337->2.024 before empty-graph elimination, then1.406 with elimination and exactly equal240-frame q/pose. W8 two_gripper9.345ms. Original6603 W1 full-flow16.432ms (earlier phase16.291; ~0.9% difference), W8 full-flow48.206ms versus f2d3798 49.863ms. Clocks are not locked; these are measured values, not guarantees or 10–100x claims.

Separate same-frame node attribution at current-gripper f240: kernel count1961->1754, summed GPU kernels7.779->6.923ms, BVH grow .972->.256ms (v1 measurement). Node instrumentation perturbs elapsed time; do not substitute its8.727ms for full-trajectory graph6.331ms. Source reports, raw .nsys-rep, SQLite, verified per-stage signatures, trajectories and source manifest are under `results/cost-model-20261005/`. Full cost-model coefficient calibration and whole-timestep residency remain open; phase fusion alone does not fulfill the user's10–100x expectation.

Final checks for this nonlocal change:
- Original6603 W8 complete204 replay using `pre-fullflow-src` is **bitwise equal** to `grasp-fullflow-w8` (max coordinate difference0). This isolates the large baseline-vs-current morphology difference to the earlier phase-optimization state; the new nonlocal transitions do not cause it. The earlier phase-level physical-equivalence question remains open, not a full grasp-force certificate.
- Empty-mesh single-body W8 full240 completes, Nsight step1.512ms / graph1.334ms; W1 step1.406ms / graph1.235ms. W1/W8 saved q and pose arrays are bitwise equal, as are W1 before/after empty-graph elimination.
- Found a TileLang StorageRewrite scalar-read type failure at large packed per-world strides (reproducer ni1364236, nf69716, W8, n8+B1). Disabling vectorization and explicit thread mapping alone did not fix it. Binding per-world packed integer/scalar views before plane-owner/reference reads fixes compilation without changing array storage or formulas. No third-party library or global compiler flags changed. Added `check_dat_prepare.py`: W1/W8 exact separated/fused plane caps and publication, distinct world caps, large-stride compilation. Both pass.
- Re-ran `check_outer_transitions.py` after that address change: W1/W8 exact AL/DAT/transition buffers and failure gating still pass. `ruff check` and `git diff --check` pass. Kernel construction now omits unused separated preparation/relax stages; separated preparation can still be built explicitly for the oracle.
- Profiling harness now records recursive source hashes (including retained_dat) and selected phase execution plans for subsequent runs. No newly claimed throughput comes from manual wall-clock timing.

Status: the new complete-flow changes have equivalent trajectories in the measured W1 demos and originalW1/W8 and passed phase oracles. The full performance task remains open: current improvements are not10–100x, cost coefficients are not yet calibrated across all scales, and the entire timestep is not resident in one block. The slower cloth resident-local candidate remains explicitly opt-in, not the production schedule.

### 2026-10-05 — Newton MJWarp throughput reference

User requests Newton's MJWarp interface on the same rigid scenes, followed by performance comparison/alignment whose architecture must extend to FEM–rigid coupling. This continues the complete-flow performance task; rigid-only speed is not completion.

- [x] Build the reference from the existing scene geometry, mass, inertia, gravity and timestep; record contact/solver differences rather than claim identical equations.
- [x] Nsight complete-step latency and world-steps/s for W1/W8 and larger batches, including collision detection and Newton state conversion. Record actual constraint counts/iterations and resource capacities.
- [x] Locate execution/work differences using the installed MJWarp implementation and node traces.
- [ ] Implement measured improvements in shared execution machinery, then check mixed FEM scenes and protect original6603 W1/W8 throughput.

Relevant contracts: solver-layout-design, local-only-pcg, multi-rigid-body-proposal, robot-articulation; mathematical cost reference: solver-cost-model. Do not replace mixed FEM by MuJoCo flex or infer throughput equality from different iteration/contact workloads. Compare complete GPU graphs and synchronized API costs separately. Compilation, warmup, rendering and trajectory export remain excluded.

Reference implementation and measurements:
- Implemented `tests/motosim/profile_newton_mjwarp.py` using the installed Newton `SolverMuJoCo(use_mujoco_cpu=False, use_mujoco_contacts=True)`. Newton1.3.0, MuJoCo/MJWarp3.8.1, Warp1.15.0; source hashes and version metadata saved. Rigid source boxes, poses, masses, inertias, gravity, timestep and initial free-joint velocity come from the same `scenes.build`; asserts check the export. Native box and source convex-mesh variants are explicit. Native MuJoCo contact softness, damping, zero shape inflation and convergence differ from VertexLab AL/DAT; this is a throughput reference, not an equal-equation/accuracy claim.
- Nsight Systems graph traces include collision detection, native solve, integration and Newton state import/export. Complete synchronized NVTX API times are also saved. VertexLab graph timing includes physical stages and device health, while its API time additionally includes external status clearing/readback. No CPU rendering/export is in either interval. GPU clocks are not locked. Do not infer a kernel time by summing overlapping concurrency traces.
- Reference full-trajectory GPU graph means (ms), W1/W8/W64/W512: box stack .273347/.290089/.394279/.631937; free flyer .184087/.185170/.202203/.300423. These are 40 and240 steps respectively; the drop includes both flight and ground contact. W512 aggregate throughput is .810M and1.704M world-steps/s, not per-world Hz. Box mean actual Newton iterations are ~1.3–1.5, with at most48 scalar constraints/world; budgets are not equivalent to our fixed20×5.
- Additional complete-trajectory native-convex-mesh box reference W8: .419312ms GPU graph versus primitive-box .290089ms. It uses the source triangles/vertices, not a different box surface; manifold/iteration differences remain. Even this mesh reference is much faster than our3.762ms W8 resident candidate.

Implemented alignment experiments and storage fix:
- Found `_advance` serializes complete independent RuntimeBatch executions, with at most8 worlds/batch. Added explicitly installed `batch_execution.ConcurrentBatches`: caller-stream fork, whole existing pipeline per batch on bounded streams, then caller join. Includes FEM, joints, contact, AL, DAT and final publication; does not modify their kernels, budgets or laws. Independent experiment contract `batch-execution-experiment.md`; no unmeasured default policy was promoted.
- Combined this with the already explicit resident-local candidate for rigid tests. The slower mixed-cloth resident-local layout remains disabled. Rigid candidate gains therefore cannot be attributed wholly to the general FEM scheduling change.
- Pure rigid reference tests use search capacity4096 rather than262144: source box topology has at most N*T+E*E=3780 raw directed primitive pairs (free flyer420). This is a geometric upper bound, not dropping candidates. W1 box trajectory with4096 is exactly the earlier262144 trajectory. Physical contact capacity4096, radius and all20×5 actions remain unchanged.
- W16 mixed capture initially OOMed during repeated aliased `t.clone()` backups. Added `storage_snapshot.snapshot_storages`, one raw-byte backup per underlying device allocation, preserving views/strides and restoring original storage. CPU/CUDA overlapping/strided/dtype-alias oracle passes. W16 current mixed model now captures without reducing262144 capacities: allocated3.346GB, peak6.387GB. Storage still scales poorly (~209MB/world); the snapshot fix does not solve live contact workspace scale.

Measured VertexLab complete GPU graph means (ms), serial / concurrency-only / concurrency+resident:

| Scene | Worlds | Serial | Concurrent batches | Concurrent + resident local |
|---|---:|---:|---:|---:|
| box_stacking |64|30.5411|7.3517|6.0224|
| free_flyer_drop |64|10.0772|2.0156|1.2647|
| two_gripper_grasping,121 FEM vertices+6 bodies+6 joints,20×10 |16|18.2547|13.2198|not adopted|

W1/W8 rigid resident complete graph: box3.1484/3.7623ms versus serial4.0957/4.8663; free .8796/.8975 versus1.2738/1.3244. The best measured W64 candidates still trail MJWarp by15.3× (boxes) and6.25× (drop). Mixed scheduling improves1.38×, not MJWarp-level throughput.

Verification:
- W1/W8/W64 rigid baseline vs resident/concurrent candidates: full saved world0 trajectories and all-world final q/poses are bitwise equal. No solver error.
- Mixed W16 complete408: serial/concurrent saved q/pose trajectories and all-world final outputs bitwise equal; existing cloth-inside-box/strain/area checks pass. Initial x-force perturbation was constrained away, so this test alone does not certify distinct-world arithmetic.
- Additional128-step mixed W16 test uses distinct z forces .001*(world+1)N. Final world0/world15 poses differ1.47894e-6 while serial and concurrent outputs are bitwise equal. This verifies distinct-world response isolation through contact/assembly/RF/AL/DAT.
- Original6603 W1/W8 full204 after the capture-storage change: q bitwise equal to the prior fullflow runs, no errors. No change to their default kernel scheduling. This verifies numerical preservation, not a newly timed speed claim.
- Node trace at loaded box frame30,W8: MJWarp native-box94 kernels, convex-mesh124 kernels, VertexLab1166 kernels. VertexLab nonoverlapping kernel sum4.071ms includes DAT/search1.052, contact refresh .838, contact action .607, body action .431, vectors/RF .450, body init .350, state/AL .234. Instrumented node timings are not substituted for graph-level trajectory timings. Native-box graph node span .435ms versus mesh .602ms; these node runs have2 versus4 nonlinear iterations at that frame and different manifolds, so the difference is not a pure narrowphase microbenchmark.

Evidence: `results/mjwarp-throughput-20261005/{comparison.json,comparison.csv,throughput.png,all-regressions.json,equivalence.json}`, per-run .nsys-rep/SQLite, source/parameter metadata, trajectories, native Newton iteration/constraint histories and distinct-world validation. Profiling uses Nsight only.

Remaining alignment work (open):
1. Separate the eight-world lane packing from whole-grid batch scheduling. The experiment overlaps groups but still launches a separate phase sequence per group. A shared-topology grid with an independent group dimension should dispatch the same stage across all groups, preserving `[group,vertex,coordinate,world_lane]` ownership and each world's scalar reduction. This is a proposed next design, not implemented or validated here.
2. Reduce complete-outer publication/search/refresh boundaries, not only PCG iterations. Native MJWarp detects collision in its forward pass, then solves that step's constraint system; our dual-state20-outer path refreshes and accepts repeatedly. Eliminating required AL/DAT work without an equivalence argument is not authorized by the throughput target.
3. Lifetime-plan the large contact/search/legacy packed workspaces before large FEM batches: current memory scales with reserved capacity, not live contacts. The W16 resident allocation is already3.35GB. Do not present pure rigid W512 throughput as demonstrated FEM throughput, or copy the small dense rigid Cholesky into a large FEM operator.

The Newton reference and measured alignment attempts are complete for these scenes. Matching MJWarp throughput and fully resident/multi-group complete-outer execution remain unfinished. Earlier phase-level grasp equivalence and the known two_robot_contact DAT failure remain open; these rigid benchmarks do not resolve them.

## 2026-10-05 — MJWarp execution-layout follow-up (user: “做”)

Requested outcomes, in order:
- [x] Inspect installed MJWarp world/DOF/constraint storage, shared collision work queues and dispatch boundaries rather than describe our prior changes as MJWarp-derived.
- [ ] Implement a corresponding complete-pipeline execution improvement, preserving FEM/rigid coupling, RF, AL, DAT, capacities and iteration budgets.
- [x] Verify distinct-group IR/allocation oracles and full homogeneous mixed trajectories; restore the exact pre-turn source protecting the existing 6603-vertex W1/W8 path. Full heterogeneous scene validation was not claimed.
- [x] Measure complete steps with Nsight and report remaining gap without declaring MJWarp parity.

Applicable authority: solver-layout-design, batch-execution-experiment, existing numerical component contracts and solver-cost-model. No numerical formulation change is requested.

Installed primary sources: mujoco_warp/_src/types.py defines world-major state and global contact pool with explicit world IDs; collision_driver.py dispatches all worlds together, including prefix-sum SAP work packages; solver.py executes per-world gradients/constraints with device done flags and a captured loop. Shared model arrays may have zero world stride (io.py). Its dense solver size restriction and once-per-step collision refresh do not transfer to our FEM/AL/DAT workflow. Our first implementation target is horizontal batching of equivalent stages across existing eight-world groups, retaining each group's native layout, reduction order and buffer ownership.

Horizontal batching prototype: retained existing TileLang IR and eight-world physical layouts, added a group grid coordinate and device pointer descriptors. All 40 box frames at W64 match serial q/pose and all-world final outputs bitwise; multidimensional-grid/shared-memory/dynamic-extent and prefix-scan oracles pass. One rejected placement of pointer declarations interrupted the thread-loop nest and caused scan lowering to infer one thread; corrected by placing declarations inside the device root. Raw failure retained in results/mjwarp-stage-batching-20261005/scan-lowering-failure.log.

Performance is NOT accepted: initial W64 box graph 9.994 ms (resident local 8.669 ms), compared with previous concurrent 7.352/6.022 ms. Free-flyer resident 1.598 ms versus previous concurrent 1.265 ms. Fewer launches alone are insufficient. Investigating address binding/code generation and rerunning current baselines before choosing a final execution path. No production adoption.

### 2026-10-06 — complete-step result: candidates rejected, throughput target still open

The implementation/improvement checklist remains OPEN: none of the new stage-batching candidates beats the previously measured concurrent implementation. Do not interpret correct trajectories, fewer launches, or completion of these experiments as achievement of the throughput goal.

All timings below are complete GPU graph spans from Nsight, with the original scene budgets and contact capacities. Rigid uses 20x5 and the already-tested resident local option; mixed uses 20x10 and the distributed FEM local path. Controls/export are outside graph timing as in the reference.

| Adjacent final pair | Worlds | Frames | Existing concurrent path (ms) | Contiguous affine candidate (ms) | Result |
|---|---:|---:|---:|---:|---|
| box_stacking | 64 | 40 | 6.517263 | 7.300387 | rejected: +12.0% time |
| two_gripper_grasping (121 soft vertices, 6 bodies/6 joints) | 16 | 408 | 13.612743 | 14.365078 | rejected: +5.5% time |

Other rejected measurements: W64 box pointer table 8.6690 ms, explicit typed pointer parameters 10.6039 ms, two-group tiles/four streams 9.4916 ms, native-heavy-stage hybrid 7.9328 ms. W16 mixed pointer table 14.9581 ms, typed parameters 14.2915 ms, hybrid 14.8613 ms. Initial affine measurements were 7.3470/13.8636 ms; final adjacent reruns above confirm the regression rather than relying on old machine-state measurements.

Nsight node evidence: horizontal resident box planning reduced 6616 group instructions to 827 scheduling items, but tensor mutations still execute per group; actual node trace contains 1001 kernels. The pointer-table variant increases body-chunk registers/thread from the native W8 reference's 64 to 96 and response-publish registers from 72 to 110. These resource changes accompany expensive kernel execution; they are not a proof that registers alone explain the entire timing difference. No cache-hit or DRAM-bandwidth cause is claimed without counters. The native W8 and lifted W64 traces have different total work and are not equal-work latency comparisons.

The contiguous-allocation candidate removes pointer tables and uses fixed group strides. Setup initially ran out of memory by replicating temporary allocations. A storage-weak-reference discovery pass excluded expired setup allocations; the final mixed run used 218 live arenas out of 987 construction allocations, 3,344,732,160 allocated bytes and 6,385,679,872 peak bytes. This fixes construction feasibility, not the throughput regression. The earlier mixed test-harness warmup snapshot also exceeded memory; final mixed timing uses warmup=0 exactly like the previous full mixed reference (Simulation graph warmup/capture still executes).

Verification:
- 15 complete candidate/reference comparisons pass bitwise for full world-0 q/pose trajectories and all-world final q/pose. All runs completed their requested frames with finite state and no diagnostic failure. This is equivalence to the current solver, not an independent physical-force or collision certificate.
- Distinct-group IR tests cover 2D grids, dynamic extents, shared barriers, prefix scans, pointer/typed/affine addressing; allocation tests cover 256-byte alignment, overlapping views, independent values and lifetime. No new heterogeneous full-scene claim is made.
- Rejected implementation and test entry points are archived in results/mjwarp-stage-batching-20261005/rejected-implementation. Removed the new recorder, stage batching, affine kernel and arena allocator from src, and restored the original profiler interface.
- Every src/vertex_lab Python source hash now matches results/mjwarp-throughput-20261005/validation/grasp-w8/run.json, the latest validated pre-turn source. restoration.json records zero differences. Existing prior-turn work, fast concurrent path and 6603-vertex W1/W8 implementation are preserved. No commit made.

Evidence directory: results/mjwarp-stage-batching-20261005. final-comparison.json contains the final Nsight pairs; equivalence.json/verify_results.py contain comparison results; README.txt documents archived reproduction; raw reports and failure logs are retained. Installed MJWarp source inspection is complete, but MJWarp-level FEM-compatible throughput is NOT achieved. The measured outcome rejects an outer scheduling/layout wrapper as a sufficient optimization; the remaining performance work is inside the contact/assembly execution and its working-set reuse, and remains open.


## 2026-10-06 — direct throughput comparison

User: “直接对比吞吐不久得了？” Evidence only; no algorithm or contract change.

- [x] Convert existing whole-step Nsight graph means to total world-steps/s = 1000 * worlds / milliseconds.
- [x] Compare box-stacking scaling to Newton MJWarp and state measurement scope.

| Worlds | VertexLab world-steps/s | MJWarp world-steps/s | MJWarp / VertexLab |
|---:|---:|---:|---:|
| 1 | 317.6 | 3658.4 | 11.52 |
| 8 | 2126.4 | 27577.8 | 12.97 |
| 64 | 9820.1 | 162321.8 | 16.53 |

Sources: mjwarp-throughput-20261005/comparison.csv; W64 VertexLab replaced with latest final-box-w64-concurrent from mjwarp-stage-batching-20261005/final-comparison.json (6.5172631 ms). Existing runs, not a new adjacent cross-engine benchmark; GPU graph timing excludes controls/export. MJWarp uses native boxes and its own solver/contact formulation, VertexLab triangle surfaces and fixed 20x5. This is application throughput, not equal arithmetic cost. Mixed FEM has no corresponding MJWarp measurement here. No throughput bottleneck attribution follows from these totals alone; parity remains open.

## 2026-10-06 — locate throughput gap by stage (user: “查”)

Evidence-only task; preserve current production code, numerical budgets and contacts.
- [x] Attribute the current fast implementation's complete step to search/DAT, contact preparation, assembly, local solve, state/AL and scheduling gaps using Nsight.
- [x] Compare W1/W8/W64 stage scaling where attribution supports concurrency; compare MJWarp corresponding work without asserting equal arithmetic.
- [x] Include the mixed FEM workload and separate kernel calls from consumed work/capacity.
- [x] Report measured largest costs and precise limits on causal attribution. Keep the throughput target open.

References: contracts/solver-layout-design.md, contracts/batch-execution-experiment.md, math/solver-cost-model.md; earlier Nsight evidence in mjwarp-throughput-20261005 and mjwarp-stage-batching-20261005. The prior W8 node profile used distributed local, not the retained fast resident rigid option; new node measurements are needed before attributing the current path.


Evidence result: results/throughput-attribution-20261006/analysis.md and summary.json. Five fresh node profiles (box W1/W8/W64 frame30, mixed W1/W8 frame180), six same-state graph replays each; concurrent attribution verified per stream signatures, never summed as elapsed time. W64 node tracing inflates span to10.812ms and does not replace6.517ms graph-only production timing.

Current box W8 kernel sums: search/cache0.3043ms, DAT geometry/accept0.8290, contact refresh0.8347, initialization/assembly0.4059, full resident RF+PCG0.3638, state/AL0.2371, other0.0489.826 kernels versus MJWarp94 at frame30; underlying collision/solver work differs. Current mixed W8 sums: search1.4282ms, DAT0.9314, refresh1.8377, assembly1.0507, RF/PCG4.9668, state/AL0.5329, other0.0695. Mixed contact refresh W1→W8 throughput gain3.82x, weakest major stage.

Read-only per-outer census confirms concrete costs: mixed282–300 retained mesh rows/world but524288-int slot hash cleared20/20 outers in all8 worlds;320MiB logical writes/frame, not a measured DRAM traffic claim. csr_degrees including clearing0.765664ms. Box226 raw response rows occupy3 support-hash buckets, max chain115; response_publish0.446711ms/20calls, producing8 retained mesh rows +4 plane contacts/world. Exact chain comparison count and isolated clearing time are not measured; no promise that eliminating either recovers the full stage time.

No src changes. Proposed work is live-work-proportional hash maintenance and grouped support dedup, plus mixed local action/update optimization; not production adoption. Throughput parity remains open.

## 2026-10-06 — optimize measured contact maintenance (user: “做”)

Authorized production optimization, in order:
- [x] Replace capacity-wide slot-table clearing with occupied-entry maintenance, preserving capacity, lookup and lifetime.
- [x] Reduce response-dedup bucket collisions and repeated support ordering without changing tolerance or selected primitives.
- [x] Verify adversarial slot/hash lifecycle, response equivalence, deterministic ordering, full rigid/mixed trajectories and established grasp.
- [x] Measure whole steps with Nsight against the saved current source; retain only improvements and report remaining limits.

Contract owner: contact-storage.md; nonlocal-pipeline.md, vocabulary.md and math/runtime.md inspected. Existing stage boundaries and all numerical operators are unchanged. Baseline source archived at results/contact-maintenance-20261006/baseline-src before edits.


Accepted result: four production files changed relative to the archived pre-turn source. Occupied-location list replaces full-capacity table clearing, resets at the existing scan boundary and records first empty→occupied insertions. Stable support permutation is prepared once and stored in previously unused geometry channel9; stronger sorted-support hashing reduces collisions without changing exact comparisons. No extra kernel, capacity reduction or numerical formulation change.

Fresh whole-step Nsight pairs: box W64 40frames6.049168→5.882055ms initially, repeat6.660119→6.427538ms (2.8–3.5% lower time); mixed W16 408frames13.395147→11.764333ms (12.17%). Original6603 PCG+RF20x5,204frames W1 16.187110→16.180260ms and W8 48.492773→48.172810ms, treated as unchanged, not a sub-percent improvement claim. Clocks not locked.

W8 node attribution: mixed csr_degrees0.765664→0.040373ms, csr_scatter0.126178→0.135911ms (list bookkeeping); entire contact refresh1.837690→1.124425ms. Box response_publish0.446711→0.288838ms; full refresh0.834653→0.685066ms. Mixed logical clear stores320MiB→182.22KiB/frame at frame180, live contacts282–300/world unchanged. Box max response chain115→58, nonempty buckets3→7, retained8mesh+4planes unchanged. Logical stores are not hardware DRAM-byte counters.

Verification: contact-order/lookup/occupied-list lifecycle oracle passes W1/W8 with births/retirements/reuse/empty/full capacity and repeated graph restoration; response-dedup permutation/history/empty tests and production VV/VE geometry oracles pass. Full rigid/mixed trajectories and all-world final outputs match the baseline bitwise; original6603 W1/W8 match both archived validated results and fresh baseline source. Changed-file lint/diff checks pass. No commit made.

Evidence: results/contact-maintenance-20261006/README.md, comparison.json, final-timing.json, grasp-equivalence.json, raw Nsight reports, source snapshot, workload census and test logs. These two improvements are retained; remaining mixed local cost and overall MJWarp throughput parity remain open.

## 2026-10-06 — approach MJWarp whole-step throughput (user: “我要看到几乎一样的速度”)

The requested outcome remains near-MJWarp throughput, not the previous 3–12% contact-maintenance improvement.
- [ ] Reduce complete outer execution boundaries while preserving all numerical work, budgets, contact identities, RF, AL and DAT.
- [ ] Validate vertical stage fusion on rigid and mixed FEM workloads; reject unsupported synchronization and resource layouts at planning time.
- [ ] Measure unchanged complete scenes with Nsight, directly compare world-steps/s with MJWarp, and protect the existing 6603-vertex implementation.
- [ ] Achieve near-MJWarp whole-step throughput; keep this item open until measurements support it.

References: solver-layout-design, batch-execution-experiment, local-only-pcg, nonlocal-pipeline, vocabulary, solver-cost-model. First inventory the existing launch DAG to determine which successive stages admit a single-block ownership proof. No change to mathematical definitions. Prototype artifacts: results/vertical-execution-20261006. Current production source is not being replaced by the previously rejected horizontal scheduling wrapper.

User steering: “你需要停止这些细枝末节的优化。” Stopped this implementation investigation. No prototype was integrated into src; no commit made. No experiment/profile process remains running.

Isolated whole-step prototype reused generated native arithmetic, with one independent world per physical block, explicit virtual-block ordering, subgroup-local shared scratch/barriers, and original fills/copies. On the box W8 test, 40-frame q/pose/count comparisons passed exactly for serial, grouped, inline, constant-thread and selected live-bound variants. This is NOT complete persistent-state or FEM validation, and NOT production acceptance. One subgroup prototype hung because native named reduction barriers were not remapped; terminated its process, remapped them in the isolated successor and retained the failed artifact. No production numerical code changed.

Nsight whole-step candidate means (W8, original box20x5): serial7.11551ms, grouped9.21152ms, inline9.52142ms, constant-thread6.89413ms, live-bound6.12326ms, pointer-descriptor6.17656ms. The same-run recorded W1-per-world serial reference (~19–20ms) is ONLY a trajectory/reference-execution control and is NOT the fast packed W8 production baseline. Candidates do not beat the previously measured fast packed path. No speedup over production and no MJWarp parity are claimed. Register compilation reports reach255/thread with stack/spill usage. These findings reject this wrapper approach as implemented; they do not establish an impossibility result.

Artifacts: results/vertical-execution-20261006, with isolated scripts, generated sources, compilation logs, raw Nsight reports and per-run comparisons. The final descriptor NCU check reused its output directory with frames=1, so its current trajectory/comparison files represent that one-frame check; its box-w8-descriptor.log and graph-only profile retain the preceding40-frame run. Mixed FEM validation, full-state oracle, production integration and near-MJWarp throughput remain uncompleted. Stop changing execution microdetails under this approach; do not promote experimental generated-CUDA rewriting into the production architecture.

### User correction — single-world throughput is the first acceptance gate

User: “本质上单个world mjwarp就已经是10倍的吞吐了。你再怎么改善multiworld也没有用”; “你必须做到单world先差不多吞吐 再扯别的”. This supersedes multiworld scaling as the next work priority.

- [ ] First achieve comparable SINGLE-WORLD complete-step throughput against Newton MJWarp, before resuming multiworld optimization.
- [ ] Include contact discovery/maintenance, assembly, RF/PCG, AL, DAT and publication in that timing; preserve scene physics and the original solver work rather than changing budgets to claim parity.
- [ ] Use the native fast single-world production path as baseline. Independent W1 graphs serialized across worlds are not that baseline.

Existing whole-trajectory Nsight reference: box_stacking W1 MJWarp0.273346675ms, Vertex resident-local3.14837665ms (11.52x); these are historical measurements, not a new adjacent rerun. Practical engineering target is approximately0.3ms complete step for that reference, pending actual validation. Mixed FEM must remain supported; the rigid MJWarp reference is not a mixed-physics equivalence certificate.

Earlier W1 node attribution records local RF/PCG alone0.354ms across20outers; removing all other work would still exceed the MJWarp complete-step reference. This comparison is diagnostic only (node tracing differs from graph-only timing), and reinforces the need to redesign the complete single-world dataflow. Do not continue multiworld tuning or the discarded execution-wrapper microvariants before this acceptance gate passes. The gate remains OPEN; no near-parity result has been achieved.

### 2026-10-06 — implement the single-world dataflow (user: “做啊”)

- [ ] Replace repeated rigid geometry/Jacobian reconstruction in inner actions with a block-local frozen rigid operator, retaining soft–rigid off-diagonal actions.
- [ ] Verify coupled operator identity, fixed-body masking, RF/PCG and complete rigid/mixed trajectories at original budgets.
- [ ] Continue joining producer/consumer state under component ownership; accept only measured complete W1 steps.
- [ ] Near-MJWarp W1 gate remains OPEN. This work is not the rejected generated-CUDA execution wrapper.

Contract update precedes implementation; solver-layout-design owns block-local storage/scheduling. Physical objective, PCG/RF formulas, AL, DAT, contact geometry and iteration counts are unchanged.

Frozen rigid matrix candidate rejected: Nsight complete box W1 40 frames at unchanged20x5: native resident3.20848015ms, candidate3.354202225ms (+4.54%). Displacement local agreement1.39e-7 relative did not complete residual/oracle validation (test binding error, near-zero residual issue unconfirmed). Removed candidate integration and archived exact sources/tests in results/single-world-dataflow-20261006/rejected-matrix. No numerical change promoted.

Next implementation: world-owned contact refresh, from retained identities through geometry/dedup/birth/retirement and deterministic CSR publication. Preserve all native mathematical macros and identity ordering. Acceptance requires loaded-state/trajectory tests and Nsight whole W1; no multiworld performance tuning.

World-owned refresh results: first uncached128-thread fusion regressed complete W1 box2.96742945→3.1192751ms, despite40-frame bitwise q/pose equivalence. Nsight node attribution606 vs826 kernels, refresh0.691881ms,77registers/thread. Shared immutable lookup plus512 workers: complete W1 box2.5777341ms (13.13% lower than adjacent baseline). This is component progress, not near-parity. Final bounded lookup (global-capacity independent), trial binding and response fusion require revalidation. Full mixed tests and throughput gate remain open. Next address static packed-header dependent loads in DAT geometry; no mathematical change.

### 2026-10-06 — compare iteration budgets at matched physical dt (user: “试试”)

User correction: fixed20outer×5PCG versus MJWarp actual1–2 Newton iterations confounds work count with implementation efficiency. Matched existing box dt=.01s and free flyer dt=1/240s are verified; their MJWarp actual means are1.30 and1.15 respectively. The earlier requirement to retain20outer while reaching~.3ms was an engineering assumption, not a demonstrated equal-quality workload requirement.

- [x] Sweep smaller outer/PCG budgets on complete box and free-flyer trajectories, with original dt, geometry, material and contact settings.
- [x] Report ground/body penetration, motion difference and stability; distinguish finite output from physical convergence.
- [x] Measure complete steps through Nsight and normalize by physical dt; identify quality/cost tradeoffs without equating Newton iterations and AL/DAT outers.

Only benchmark budget overrides are authorized here; production defaults and numerical algorithms remain unchanged. References: solver-layout-design, local-only-pcg and solver-cost-model. Evidence destination: results/iteration-budget-20261006.


Budget experiment completed (production defaults unchanged). Nsight W1 box20x5=2.884175ms,10x1=1.275339ms,10x5=1.369533ms,15x5=1.970750ms; fresh MJWarp=.233942ms. All complete40frames;10x1 max center deviation from20x5=.4280mm. Box1/2/5outer tested variants reject at DAT separating-geometry check, including5x20; original refresh5x5 has identical accepted trajectory and rejection, so this is not introduced by resident refresh. The rejection's underlying cause remains open; no safety check changed. 40x10 reference completes with max center difference .1601mm from20x5.

Free flyer240frames:20x5=.866154ms,1x1=.064695ms,1x5=.072315ms,2x2=.103883ms,2x5=.114743ms,5x2=.220810ms,5x5=.243557ms. All meet existing geometry/landed checks. 1x1 max center difference3.8591mm and finaldifference .17184mm vs20x5; contact transient is not certified equivalent. FreshMJWarp=.183519ms. dt is unchanged in both engines; normalized wall seconds per simulated second are box10x1=.127534/MJWarp=.0233942 and flyer1x1=.0155269/MJWarp=.0440445. MJWarp default softness allows transient penetrations (boxfloor .943mm, bodypair1.232mm; flyerfloor25.549mm), failing our strict20μm geometry criterion. Do not claim equal physical quality or universal throughput parity.

Evidence: results/iteration-budget-20261006/README.md, comparison.json, budget-comparison.png and raw Nsight/trajectory records; tests/motosim/analyze_rigid_budget.py. Lint/diff checks pass. Only benchmark overrides/analysis added this request. Cheapest tested passing budgets are not a proof of globally minimal iterations. Near-MJWarp W1 coupled-stack throughput remains OPEN.

Previous world-owned refresh validation now complete for tested oracles: forced tiny-cache global lookup fallback passes; W2 mixedframe240outer5 CSR/state/response/isolation passes. Full final valid source comparisons in results/single-world-dataflow-20261006: box3.053360→2.740213ms, mixed6.384714→6.214738ms; q/pose bitwise equal. Earlier mixed4096-capacity runs failed after147frames and are invalid timing evidence; full408frame comparison uses262144. Mixed baseline and candidate both fail pre-existing edge-strain audit(.324058), so no complete physical-quality pass is claimed. Resident refresh remains opt-in. Large6603 regression for these latest native helper refactors is still outstanding; do not promote candidate by this note.
