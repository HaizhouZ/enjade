# MotoSim场景迁移

原场景输入来自本机MotoSim `examples/`；所有来源SHA256在`assets/provenance.json`。执行不依赖MotoSim包。URDF原本仅含visual，资产迁移显式补collision，保留原几何、惯量和关节。无需关节限位。

| case | 原示例 | 完整步数 | dt |
|---|---|---:|---:|
| box_stacking | three_box_stack | 40 | 0.01 |
| two_gripper_grasping | cloth_gripper_lift | 408 | 1/120 |
| cloth_sandwich | cloth_between_two_boxes | 100 | 0.01 |
| cloth_ground_box | box_on_grounded_cloth | 120 | 1/480 |
| free_flyer_drop | free_flyer_robot_drop | 240 | 1/240 |
| two_robot_contact | two_robot_contact | 120 | 1/240 |

源frames包含初帧，上表为真正推进的步数。双机器人夹布和sandwich默认20×10 PCG＋RF，其余20×5；保持原dt与物理时长，不增加子步。运行目录拒绝覆盖：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/check_inputs.py
PYTHONPATH=src .venv/bin/python tests/motosim/run.py box_stacking --output results/motosim/box_stacking
PYTHONPATH=src .venv/bin/python tests/motosim/run.py two_gripper_grasping --output results/motosim/two_gripper_grasping
PYTHONPATH=src .venv/bin/python tests/motosim/render.py results/motosim/two_gripper_grasping
```

其余case替换命令中名称即可。`--outer/--inner`显式覆盖预算；`--frames`只做短测时，full_duration不会通过。每次保存model.npz、run.json（实际预算、初始AL刚度/beta、来源、差异和输入哈希）、trajectory.npz（包含初帧的accepted q/pose及控制）、report.json。物理验收失败返回非零状态，但仍保存完整轨迹；读取report不可仅凭进程结束宣称成功。

迁移的是场景，不是MotoSim求解器。明确差异：原CCD换为现有DAT；原compliance penalty没有同义AL参数，一般采用stiffness=1600、beta=1000；groundcloth在20×5预算下采用初始AL stiffness=100、beta仍1000；接触阻尼按用户选择关闭。除双机器人用户指定的单夹爪半刚度材料外，壳材质E/nu/h和密度保留，映射到VertexLab稳定Neo-Hookean膜（用平面应力Lamé系数映射）与dihedral bending，离散形式及材料阻尼不同。VertexLab接触表面没有额外shell厚度膨胀，只将原contact_offset映射radius。接触friction取原几何平均的cloth/body系数，现接口不能逐材质配对；plane friction单独设置。源cloth self-collision=False在现共享接触路径中仍开启。上述差异记录在每次run.json，不把任务成功当成与MotoSim数值等价。

`check_inputs.py`需要本地记录的源文件，用于验证源哈希、双机器人正净间隙/支承高度/真实重力补偿与分阶段连续控制；正常run和render不需要源仓库。视频从保存的anchor渲染，不插入假运动。

迁移壳的板弯曲模量按每条内部边映射为原生输入 `B*L/(A0+A1)`，角能量系数与源模型一致；`check_inputs.py`逐边验证。`cloth_sandwich`物理接触margin为0.5mm，DAT动态运动覆盖规则不变。显式body场景在slot匹配前去重同批等价物理响应，report分别记录raw/unique physical contacts；这不减少DAT安全候选，不引入trial回溯。

数值回归：`check_membrane_geometry.py`覆盖166组膜面积/力/action/逆块输入，包括64组任意方向精确共线输入；当前统一身份几何检查在`tests/body/check_contact_identity_geometry.py`，历史归属与发布对照在`tests/performance/check_contact_identity.py`和`check_contact_publication.py`；旧浮点响应匹配和native resident/RF测试入口已移除。

独立步长实验可用 `run.py cloth_sandwich --cheap-trial --output <新目录>` 显式安装；默认关闭，仅在测试目录实现。它同时评估8个步长，用分段法向接触功替换冻结二次模型中的法向项，不重复材料装配。`check_cheap_trial.py`核对FP64公式及冻结失败状态，实验合同见 `docs/contracts/cheap-trial-globalization-experiment.md`。当前100帧结果减轻了撞击形变，但仍未通过原形变验收，不能当作生产修复；完整非线性摩擦、刚体转动及下一轮接触几何刷新不在该评分模型的保证范围内。

整套顺序运行（保留失败，最后统一返回非零码）：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/suite.py --output results/motosim-suite --render
```

`audit.py`从保存轨迹独立检查cloth顶点进入刚体box的深度，以及边长应变/三角形面积比。双夹爪采用源示例的几何阈值：边应变≤0.25、面积比0.60～1.50。最终查看`audit.json`，不能只看`report.json`。这不是完整的triangle intersection证明，也没有假造MotoSim的converged_fraction、CCD TOI或接触锥收敛统计；目前为场景级物理验收。runner的双夹爪抬升/持续受载条件与源统计不同，具体检查保存在report.checks。

含布场景为覆盖最坏图元组合使用262144个候选/接触槽；搜索cache默认同样262144，可用`--cache-capacity`显式更改。工作区没有按这几个小case调到最小，不将该配置称作性能基准。

当前接触持久化使用MotoSim默认episode衰减0.9、阈值0.01：未重新检出且连续44轮张开/无力后退役。mesh slot同时用episode加权响应及矩阵，零力仍保留法向曲率；保留AVBD未加权lambda/k更新和解析plane力律，不宣称完整ScalarPdal移植。`check_contact_persistence.py`覆盖W1/W8生命周期及128组显式法向primal/Schur消元。

双状态DAT采用相对运动的两pass单调接受传播；仍使用anchor检测、从上次anchor走向独立trial，最后仅发布anchor一次。第三方约束参与传播，避免固定分离平面对共同运动的独立截断。数学和工作流见`docs/math/dual-state-dat.md`及`docs/contracts/dual-state-dat-acceptance.md`。原生VBD的DAT不变。

历史四pass生产回归在`results/contact-persistence/dual-dat-final-precise-*`：同一高刚度抓取输入、20×5RF、dt1/120，204帧通过，49/49保持帧双侧承载，最大布边长比1.2838931、无手指翻转。sandwich100帧独立几何/材料audit通过，最大边长比1.0895848、最小面积比.9399943。W8短程完整solver图回放与W1/W8接受规则测试通过，不代表W8完整204帧或所有迁移场景都已重测。

接受准备与候选几何融合，第二pass只处理可能限步的候选，小模型接受量驻留shared双缓冲；明确证明不限制的候选使用保守快速判定。可能限步的方向/曲线系数与法向修复保留FP64。传播预算用定向舍入FP32；精确定义、同步和大型模型调度见接受合同。旧weighted-grasp的9.735764倍拉伸属于固定平面接受对照，旧dual-dat-grasp的1.5196153倍属于未优化相对接受，均不冒充当前结果。

历史四pass测量：Nsight同入口W1 sandwich六次graph整帧中位：旧固定平面7.80ms、最初相对接受10.50ms、当前7.56ms；DAT标记下kernel合计分别1.44/3.49/1.62ms。当前整帧回到旧测量水平，单独DAT仍有.18ms额外成本；范围重叠，不把小幅中位差声称为稳定加速，不外推大抓取或W8性能。原始trace、逐range归因与最终汇总`dual-dat-final-precise-summary.json`保留。

两阶段DAT（2026-10-05修复）：`run_moving_plane.py`保留历史命令入口，但现在与生产共用两pass跨侧相对运动接受，身份`relative-motion-monotone-2-pass`。原独立移动平面预算导致刚指拉伸回归，已撤销；不再运行另一套平面分配算法。合同见`docs/contracts/dual-state-dat-acceptance.md`。完整刚指回归还必须检查最大边长比、目标滞后及左右高度差，不能只以hold通过验收。

2026-10-05运动对照：双机器人与sandwich默认20×10 RF，groundcloth为20×5 RF/初始AL刚度100；材料与接触阻尼均未更改。`analyze_motion.py <目录> --reference <对照目录> --start-time <秒> --plot <输出PNG>`按物理dt量化accepted布顶点的有限差分加速度、最高点和边长比。加速度包含真实驱动/撞击，数值降低不是物理正确性证明；完整原/新轨迹与当前视频保存在`results/cloth-oscillation-fix/`。

材料输入对照可显式指定 `--membrane-scale 0.25`、`--bending-scale 10`，默认均为1。膜倍率同时作用于两个Lamé系数，弯曲倍率作用于已映射hinge刚度；质量、厚度、阻尼、接触与预算不变，实际E/B及基准倍率写入run.json。该参数试验不替换场景默认值。历史四组材料对比、固定路径布边绘图与网格细化脚本已归档到 `results/diagnostic-source-20261005/`，不作为当前回归入口。

双机器人当前setup（2026-10-05用户要求重设）：布初始平放在z=0.5mm接触高度；原手指底高2.5mm起步，静置0.15s后到0.5s下降至目标0.9mm，0.7s开始合拢，1.65s到0.8mm净间隙，保持至2s再抬升，3.3s停止。每台lift按真实palm+两指质量0.474kg补偿重力；物理接触margin从10mm降为0.5mm，DAT动态覆盖不变。仍是原手指/惯量/驱动刚度、121顶点布、单夹爪膜/弯曲各半、20×10RF、dt1/120、408步。该控制已不等于MotoSim源轨迹，run.json的setup和differences显式记录差异。
