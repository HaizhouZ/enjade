# 机器人关节接入

2026-10-02 用户：“添加完整机器人支持 无需关节限位”。这是在已提交多刚体上的新任务，不修改无关布料参数。

- [x] 建立关节、驱动、状态和接触耦合合同及数学定义。
- [x] 固定/浮动基座，fixed/revolute/prismatic/ball关节；位置/速度/力矩（移动关节为力）驱动，无关节限位。
- [x] 接入原联合PCG/RF、dual-state、DAT、保存加载/单位转换/reset/graph/multiworld；相邻连杆碰撞过滤。
- [x] 提供URDF加载及可执行机器人示例，明确不支持的URDF扩展而不静默丢失。
- [x] 独立导数、矩阵作用/交叉块、单位及关节状态测试；机械臂/双指接触、多world/确定性和无joint回归。
- [x] 如实报告关节trial/anchor误差、控制跟踪与验证范围，不以规定link位姿冒充机器人动力学。

参照contracts/multi-rigid-body-proposal.md、dual-state-local-pcg.md、local-only-pcg.md、local-pcg-residual-forwarding.md、vocabulary.md；math/multi-rigid-body-proposal.md。新所有者contracts/robot-articulation.md与math/robot-articulation.md。不新增关节限位，不引入独立求解循环或后处理位置投影。

用户选择“双指夹爪＋多关节机械臂”作为验收。JointModel及四类行Jacobian接入既有body RHS/对角块/矩阵作用，等式AL只在outer更新，驱动目标可在graph捕获后修改。新增固定/旋转/移动/球关节，不加限位。相邻过滤复用pair_ownership共同入口。

初步证据：joint-oracle.json，四类关节独立FP64有限差分最大误差5.213e-11；实际GPU双world Jacobian/RHS/块对角/含交叉项Ap通过。chain1.json：120帧20×5+RF，anchor长度化关节残差最大1.728e-7m；chain8.json为2.069e-7m。8个world独立目标均响应，世界0与单world同轨迹；reset重放逐帧pose逐位一致。关节静态目标0.3/-0.4rad，单world最终0.318865/-0.390216rad；这是有限驱动刚度承重的误差，不称作关节约束漂移。

URDF模型测试已通过：固定tool合并后的质量0.12kg、质心及FK，初始角度0.3/-0.4（超出文件中的声明limit但按用户要求不执行）、单位与保存加载。世界旋转后惯量矩阵在FP64计算中以对称均值消除浮点非对称，未修改物理惯量。格式依据官方ros/urdfdom joint.cpp与link.cpp（2026-10-02读取），实现不复制解析源码。

## 2026-10-03 场景验收

所有运行均为FP32、dt=1/120 s。下列时刻/误差是物理验证，不是性能计时；未做机器人Nsight性能承诺。

| 测试 | 预算 | 证据与结果 |
| --- | --- | --- |
| 关节独立导数、GPU双端矩阵作用 | 四类关节，2 world | `results/robot-articulation/joint-oracle.json`：差分最大5.213e-11，GPU Jacobian/RHS/块对角/交叉Ap通过 |
| 两关节动态机械臂 | 20×5 RF，120帧，1/8 world | `chain1.json`/`chain8.json`：最大anchor长度化残差0.000173/0.000207 mm；所有world各自驱动，reset逐位重放；另核对W1与W8的world0逐位一致 |
| 全动态双指夹持自由刚体 | 20×5 RF，151帧 | `gripper1.json`：0.1kg物体从z=22mm抬到171.725mm，保持段最低171.722mm；最大anchor关节残差0.000788mm；底座由世界移动关节驱动，两指由底座移动关节驱动，无规定body位姿 |
| 关节驱动两指夹原高刚度布 | 20×5 RF，204帧 | `cloth-grasp/report.json`：通过；保持段夹持patch最低245.760mm，末帧245.871mm，双边47/41个受载接触、法向载荷24.332/24.014N；最大anchor关节残差0.051658mm |
| 浮动基座、速度/effort驱动、连续旋转 | 20×10 RF，190帧 | `floating10.json`：前180帧质心漂移1.371μm、最大anchor关节残差0.000179mm，角度7.428975rad越过2π；随后切换纯effort，状态有限 |
| 旧无关节夹布完整回归 | 原保存预算，204帧 | `no-joint-replay/`：使用已提交gap085的model/motion/config与trajectory，`audit_cloth_slip.py`逐帧`array_equal`通过，不改原结果文件 |

高刚度布仍是5625个cloth顶点、37cm、膜400N/m、弯曲7.11111e-5N·m、初始接触刚度1600；cloth数组未修改。本次关节夹布采用0.82mm闭合命令间距及动态两指，公共底座仍为运动学升降；不要将其说成完整动态机械臂夹布。全动态基座/两指抓刚体由上一行独立验证。关节连接约束是理想约束，渲染不虚构导轨。

### 有限迭代精度边界

浮动基座内部驱动，在相同20×5预算下，180帧质心漂移29.769μm，未通过预先设定的20μm精度阈值；对应`floating5.json`保留为fail证据。只把inner增加到10，漂移降为1.371μm并通过，角度从7.428977到7.428975rad、约束残差近似不变，表明整体动量精度受有限内迭代影响。此结果不是关节方程精确动量守恒的证明，也没有据此改物理参数、放松20μm阈值或默改运行时默认预算。浮动基座精度验收脚本显式用10次inner；`--inner 5`可重现原失败。这项精度限制仍需由调用者选择预算；不声称20×5适合所有机器人。

URDF CPU检查：保存/加载、米厘米转换、初始FK及合并惯量通过；非法尺寸、负惯量、mimic显式拒绝。live control先验证全部输入，再修改，避免错误调用留下半次更新。小关节数据仅用原body reduce合并；无joint的新增调用分支不执行。

视频均从已保存accepted anchor渲染：`arm.mp4`、`gripper.mp4`、`cloth-grasp/cloth-grasp.mp4`。夹布的run-config/model/motion哈希校验通过。首次脚本漏写report的run-config哈希，渲染前补写实际文件哈希，并修正脚本；未重写物理输入或轨迹，report仍保留原运行脚本哈希。

复现（统一环境：`PYTHONPATH=src CUDA_HOME=/home/harper/miniconda3`，PATH添加该bin，TILELANG_CACHE_DIR=`results/grasp-20x5/cache`，TMPDIR=`results/multi-rigid-body-design/tmp`；GPU逐项顺序执行）：

```sh
.venv/bin/python tests/robot/check_model.py
.venv/bin/python tests/robot/check_joints.py
.venv/bin/python tests/robot/check_chain.py --worlds 1 --output results/robot-articulation/chain1.json
.venv/bin/python tests/robot/check_chain.py --worlds 8 --output results/robot-articulation/chain8.json
.venv/bin/python tests/robot/check_gripper.py --worlds 1 --output results/robot-articulation/gripper1.json
.venv/bin/python tests/robot/check_cloth_grasp.py
.venv/bin/python tests/robot/check_floating.py --inner 10 --output results/robot-articulation/floating10.json
.venv/bin/python tests/body/audit_cloth_slip.py results/robot-articulation/no-joint-replay
```

夹布脚本明确拒绝覆盖既有输出目录；重跑先保留/移走旧输出。原有无关节回归目录只对四个输入/基准文件创建符号链接，诊断输出写在新目录。

`tests/body/check_rigid.py --worlds 1 --rf --frames 3`也通过：无joint的动态自由落体、运动学目标、静态body和固定软体共同场景，刚体proxy误差最大2.646e-8m（`no-joints.json`）。新增及修改Python文件的Ruff检查、`git diff --check`通过。

URDF命令行端到端验证通过：`scripts/simulate_robot.py tests/robot/fixtures/arm.urdf --target shoulder=0.3 --target elbow=-0.4 --frames 30 --output results/robot-articulation/urdf-demo`。实际加载fixed tool并合并后推进30帧，全部pose有限，最大anchor长度化关节残差1.33434e-7m，末帧角度0.321424/-0.388608rad；轨迹见该目录。
