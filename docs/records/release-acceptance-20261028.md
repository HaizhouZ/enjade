# 验收证据快照：2026-10-28

**历史快照，不再更新状态；当前进度见[验收表](../release-checklist.md)。**

更新：2026-10-28。验收对象为未提交工作区；**尚未通过整体验收，未发布**。

本表按验收对象合并同类项，保留原ID，便于追溯已有讨论。每个旧ID只归属一行；C13、V14为新增。已批准的是方案决定，自动测试、人工视频及最终安装包签收分别记录，不互相替代。

**版本边界：** 最新ABD由 `affine_bodies=True` 启用，默认6D尚未切换。10-27旧六坐标结果、10-28早期ABD、最终24CTA/128reg优化版分别标记；此前wheel及Excel不能代表当前候选。此次只整理证据和文档，不重跑物理场景或修改算法。

证据缩写：

- **H**：`build/release-retest/`，2026-10-27全项复测；详细旧检查标准/命令快照在 `build/checklist-update/before.md`，历史过程见[发布复测记录](historical-investigations.md)。
- **L**：`build/abd-complete/`，ABD复用旧LP的早期复验。
- **P**：`build/abd-pcg/`，最终PCG/局部装配优化；`build/abd-performance/`保留此前行构造优化证据。
- **I**：`build/abd-impact/`，自然冲击及能量/线搜索追踪；解释见[ABD记录](../records/abd-recovery.md)。
- **API**：`tests/body/check_affine_material.py`、`tests/check_material_api.py`；[参数用法](../material-usage.md)。

测试命令从仓库根目录运行：`PYTHONPATH=src:. .venv/bin/python <脚本>`。历史ABI/独立构建库须按对应记录设置，不能直接拿旧二进制验证新源码。“待人工签收”不等于通过；“历史通过”不等于当前版本重测通过。


## 版本、分发与运行边界

| ID | 验收对象 | 通过标准 | 现状与剩余工作 | 证据 |
| --- | --- | --- | --- | --- |
| R01 / R06 / Q05 | 发布版本与产物签收 | 源码/输入/库/wheel哈希一致；最终候选完成冷构建与安装后再签收。 | **未完成**：工作区未冻结、未提交/打tag/上传。10-27冷构建522核及wheel只能作历史证据；新增ABD源码/接口尚未重新完成发行包验收。 | H/source-validation.json；H/source.json；H/git-status.txt；H/cold-proof.json；H/cold-library-comparison.json；H/cold-source-comparison.json；H/trajectory-repeat.json；docs/release.md；本表 |
| R02 | 许可证 | Apache-2.0及随包元数据一致。 | **通过（用户已批准）**：许可证选择明确；10-27包内元数据检查通过。 | H/package-audit.json |
| R03 / R10 | 包内容与第三方声明 | 无临时结果/凭证/本地路径依赖；第三方许可和NOTICE完整。 | **部分通过**：历史包内容清洁；TVM NOTICE与CUDA分发核对仍缺，最终包须重查。 | H/package-audit.json；H/checks/tests-check_aot_build.log |
| R04 / R05 / R07 | 独立构建、安装与运行依赖 | sdist冷构建；隔离环境运行/reset；不导入Torch/编译器、不JIT。 | **历史通过，最终包待重验**：10-27冷构建522核、零复用，独立venv smoke/reset通过。允许TileLang上游构建依赖的用户决定不变。 | H/cold-proof.json；H/cold-build.log；H/cold-install.json；H/cold-franka.json；H/trajectory-repeat.json；H/installed.log |
| R08 / R11 | 平台与渠道 | 发布平台、Python、CUDA/sm与实测一致；上传产物即验收产物。 | **受限/未完成**：仅Linux/Python3.11/sm89有本机证据；conda、发布CI、多架构矩阵及上传尚无。 | H/package-audit.json |
| R09 | 公开示例 | 所有公开入口在所需extra和数据齐备时可运行。 | **不通过，待修复复测**：10-27八个公开示例有Tensor接口/status2304等问题；安装smoke不能替代。 | H/scenarios.json；H/example-*.log |
| A01 / A02 | 唯一框架与公开选择项 | 保留BSR+PCG/RF，拒绝旧参数；默认值、DAT轮数与声明一致。 | **方案通过/候选待收口**：BSR+PCG与dual-state决定已批准；ABD由affine_bodies=True启用，默认6D尚未切换，不宣称已完成唯一坐标路径替换。 | H/checks/performance-check_bsr_only.log；H/interface-cases.json |
| A04 / A05 / A06 | GPU准备、图内推进及multiworld | 初始化按合同在GPU进行；图内无CPU数值回读/分配；共享模型、独立状态。 | **部分通过**：旧GPU准备/复用/device-run夹具通过；新增ABD有2world reset与6D 8world隔离证据。全初始化分支审计仍缺。 | H/checks/performance-check_gpu_preparation.log；H/final-tests.json；H/checks/performance-check_model_preparation.log；H/checks/performance-check_device_run.log |
| A03 / A07 / A08 | 状态所有权、生命周期与reset | trial/anchor/history写入明确；stream/graph存活正确；reset使旧run失效并可重放。 | **对应夹具通过**：旧生命周期与状态测试通过；10-28 ABD 2world×120帧reset、旧graph拒绝及安装库reset通过。 | P/report.md；L/simple-lp-affine-reset.log；旧项详见H及原ID |
| A09 / A10 / A11 | 容量、空碰撞及开关 | 溢出/非法输入显式拒绝；无collision保留动力学；自碰撞/rigid DAT开关只改声明范围。 | **部分通过/仍有失败**：输入及rigid DAT开关有通过证据；旧无collision health grid=0、零尺寸BVH query及开关组合尚未复验通过。 | H/checks/performance-check_row_capacity.log；H/checks/body-check_primitive_inputs.log；H/final-robot-check_collision_options.log；H/checks/motosim-check_rigid_dat_switch.log |
| A12 / D07 | 精度与数值失败处理 | 关节块及ABD FP32，原始行校验/失败锁存；其他精度用途公开。 | **部分通过**：关节块FP32检查、ABD现行FP32实验通过；旧6D线搜索仍含FP64，不能写全仓纯FP32。 | I/run.py；src/vertex_lab/model/trial_search.py；旧项详见H及原ID |
| A13 | 跨次确定性（RS-1） | 同冻结版本多次轨迹一致，或定位差异及其物理影响。 | **部分通过，RS-1开放**：新ABD最终128reg与149reg轨迹逐位一致；冲击插桩与原轨迹逐位一致。旧958帧分叉及旧26CTA版1027帧error21未解决，不能因新夹具通过而关闭。 | P/report.md；I/energy-ledger.json；I/linesearch-trace.npz；旧项详见H及原ID |


## 材料、接触与装配

| ID | 验收对象 | 通过标准 | 现状与剩余工作 | 证据 |
| --- | --- | --- | --- | --- |
| C01 / D09 | 搜索和运动路径覆盖 | BVH8/18-DOP、primitive及关节路径由独立几何参考验证无漏检。 | **部分通过**：已有有限采样/几何覆盖测试通过；全域高速关节路径与广相穷举oracle仍缺。 | H/final-tests.json；H/checks/performance-check_bvh_dop.log；H/checks/performance-check_bvh_captured.log；H/checks/robot-check_joint_block_live.log；H/last-check_primitive_bounds.log |
| C02 | 计数口径 | 候选、DAT有效行、物理接触、历史slot、数值角点分别记录。 | **部分完成**：旧300/1200帧20outer历史角点7258/670655、数值角点1684/53159；完整DAT有效行统一口径仍缺，不能把slot当接触。 | H/counts.json；H/counts-300.npz；H/counts-1200.npz；H/scene-metrics.json |
| C03 | 统一身份与支撑索引（DC-1） | 唯一历史、无重复施力；特征迁移、退役和动态BSR支撑正确。 | **不通过/未关闭**：方案已批准；旧identity/publication/sources及MPM oracle失败仍须定位，不以ABD场景成功替代。 | H/final-tests.json；H/adapter-check_primitive_coverage.log |
| C04 / C05 / C06 / S06 | 接触历史、零力装配与重激活 | 非零响应才重置衰减；单边力不吸引；零力后可重新激活；软体零力跳过数值装配。 | **部分通过**：历史/法向/重激活夹具通过；软体零力不装配、刚体阻尼政策已批准。旧ABI矩阵对照受阻，旧新装配等价检查未补全。 | H/checks/motosim-check_contact_persistence.log；H/checks/tests-check_contact_normal.log；H/recheck-body-check_primitive_inactive.log；H/zero-force-assembly.log；H/counts.json；H/final-tests.json；H/checks/performance-check_trial_linesearch.log；H/checks/robot-check_rigid_linesearch.log |
| C07 | 摩擦、阻尼与面积尺度 | Coulomb粘滑、方向、面积归一化符合合同。 | **历史夹具通过**：area/damping/primitive AL三项；不代表任意抓取摩擦或形变已验证。 | H/checks/tests-check_contact_area.log；H/checks/tests-check_contact_damping.log；H/final-body-check_primitive_al.log |
| C08 / C09 | 接触几何与法向 | VT/EE端点/内部、sphere/capsule距离/旋转/边界正确。 | **历史夹具通过**；ABD仿射几何另见D04/D08/D11/D12，不把刚性primitive公式的结果外推到仿射像。 | H/checks/robot-check_joint_block_normals.log；H/checks/body-check_contact_identity_geometry.log；H/checks/body-check_primitive_geometry.log；H/checks/body-check_primitive_rotation.log；H/last-check_primitive_bounds.log |
| C10 / V12 | 胶囊位置、远移与可视化 | 碰撞/渲染一致，无半埋地或远处污染。 | **部分通过**：旧Franka远胶囊420帧逐位一致，接触胶囊/primitive bounds等通过；最终候选近景视频人工签收仍缺。 | H/recheck-body-check_primitive_inactive.log；H/primitive-contacting.json；H/last-check_primitive_bounds.log；H/final-tests.json |
| C11 / C13 | FEM与ABD材料创建接口 | 物理输入、单位、序列化、对象隔离及GPU系数一致；已有能量/切线oracle通过。 | **接口通过（10-28）**：AffineMaterial/create_body/from_stiffness新增4项、原Shell API 7项，共11项通过，含实际GPU绑定。默认c=1e5不变、无新增在线计算。FEM梯度/细化为历史证据；ABD算子另见S01/S03。 | API；docs/records/abd-recovery.md；旧项详见H及原ID |
| C12 / V13 | MPM Lite算子、耦合与成片 | 保留批准的固定网格/四角面接触范围；沙袋、倒水及矩阵/运动学回归通过。 | **不通过**：四角方案与工作范围已批准，但status2304、Tensor接口、矩阵/运动学失败未修复；旧视频不替代当前测试。 | H/final-tests.json；H/scenarios.json；H/example-*.log |


## DAT、PCG与线搜索

| ID | 验收对象 | 通过标准 | 现状与剩余工作 | 证据 |
| --- | --- | --- | --- | --- |
| D01 / D02 / D03 | 多轮DAT传播与早停 | 零起点、同代Jacobi、2/4/8轮可配置，冻结几何复用；停机/reset正确。 | **数值夹具通过/成本部分验证**：普通多轮/gate旧回归通过；ABD复用旧LP的72随机混合问题×4world、快照/热启动/早停通过。 | L/simple-lp-old-lp.log；旧项详见H及原ID |
| D05 / D06 | 关节块LP与热启动 | 整树局部块与其余标量Jacobi共存；独立LP一致、失效基正确更新。 | **对应夹具通过**：旧LP oracle与新ABD复用回归通过；未恢复完整全局LP/IPM回退。 | L/simple-lp-old-lp.log；旧项详见H及原ID |
| D04 / D08 / D11 / D12 | DAT几何可行性与支持边界 | 原始半平面、真实点轨迹和错误法向反例检查；不支持的组合明确拒绝。 | **部分通过**：旧路径/夹持墙300帧最小gap约0.7905µm；ABD独立几何、native primitive、2world/reset通过。覆盖有限夹具，不扩大为全域/任意primitive证书。 | L/dat-live.json；L/primitive-simple-lp/report.json；旧项详见H及原ID |
| D10 / V09 | 刚柔耦合与sandwich | 双方同代运动/发布；刚体DAT开启，完整高刚度夹持无穿透或求解失败。 | **部分通过/旧失败待重验**：小型混合及ABD Franka通过；旧5625软点+516刚点高刚度sandwich首帧PCG拒绝，未由新Franka结果关闭。 | H/checks/robot-check_joint_block_live.log；H/recheck-transport-franka.log；H/final-body-check_cloth_grasp.log；H/final-tests.json |
| S01 / S03 | BSR算子、12维耦合及工作分配 | 独立矩阵作用/增量一致，交叉项无漏算；6D/12D单元完整、初始/动态分区覆盖。 | **10-28定向检查通过**：mesh/analytic contact、完整混合ABD BSR/PCG、随机分区与graph检查通过。冻结局部装配输出逐位一致，未删除6个形变方向。 | P/report.md、run_checks.py、final_suite.py；旧项详见H及原ID |
| S02 | PCG与RF状态 | 残差、零RHS、固定行、历史及失败隔离正确。 | **10-28定向检查通过**：6D RF/nonRF、固定行、溢出/非有限拒绝、8world eager/graph隔离及ABD reset。 | P/report.md、run_checks.py；旧项详见H及原ID |
| S04 / S05 / S07 / S09 | 线搜索调用、数据复用与统一步长 | PCG后trial/AL前缩步一次；复用残差/装配包，候选无状态副作用、软刚一致。 | **旧夹具通过/ABD检查边界已核实**：ABD包含正交势四次修正；冲击实测alpha与轨迹留档。不把冻结模型功估计等同独立真实总能量验证。 | I/linesearch-trace.npz；docs/records/abd-recovery.md；旧项详见H及原ID |
| S08 | 线搜索保证范围 | 公开支持/拒绝组合、冻结目标、预测和DAT发布是否受检查。 | **已明确边界**：只检查当前trial增量；帧初预测及之后DAT发布没有同一能量重验。无跨帧能量守恒/最终anchor能量下降保证；ABD组合功的独立分项核验仍待完成。 | I/linesearch-trace.npz；docs/records/abd-recovery.md；旧项详见H及原ID |


## 完整场景与人工验收

| ID | 验收对象 | 通过标准 | 现状与剩余工作 | 证据 |
| --- | --- | --- | --- | --- |
| V01 / V05 / V07 | Franka完整双折：正常及低预算 | 1260帧两次定位/抓取/运输/释放；固定输入与判据，数值与视频分别签收。 | **最新ABD自动指标通过，视频待签收**：5×10/8DAT最终两抓漂移7.073/7.948mm<26.163mm；最终128reg与149reg保存轨迹一致。旧6D紧曲率界第二抓62.333mm失败仅属旧路径；旧20×5结果不能替代新ABD同预算复测。 | P/report.md；results/franka-abd-lp/index.html；results/franka-grasp-showcase/index.html；旧项详见H及原ID |
| V02 / V03 / V06 | 布的局部与整体运动质量 | 分开检查C/D外端拱起、240–360悬空布波动、1081–1260密集释放；不以指尖噪声代替整体波动。 | **待人工签收**：旧对应视角/慢放和能量齐全；须对当前ABD候选同帧检查，自动抓取成功不等于无异常形变/抖动。 | results/release-retest/franka-clamp-top.mp4；results/release-retest/franka-full.mp4；results/release-retest/franka-airborne.mp4；H/scenes/franka/energy.npz；H/scene-metrics.json；results/release-retest/franka-release.mp4 |
| V04 | 地面释放与粘滞 | 零力历史不拖拽布；离地响应、膜能和释放视频一致。 | **部分完成**：旧边界抬起开/关线搜索420帧及AL历史计数齐全；当前ABD候选视频/accepted响应签收待补。 | H/scenes/boundary/report.json；H/scenes/boundary-off/report.json；results/release-retest/boundary-full.mp4；results/release-retest/boundary-off-full.mp4 |
| V08 | 刚体夹持水平搬运 | 水平共同运动无持续DAT卡死、滑脱或错误法向。 | **历史部分通过**：抓取180帧、水平0.12m/300帧未持续零接受卡死；当前ABD等效夹持仍需独立验收。 | H/last-check_grasp.log；H/horizontal/report.json |
| V10 / V11 | G1大dt、关节误差与反力 | 原生collision primitive；20/50ms完整跌落，几何/形变/反力分别检查；mjwarp比较须同口径。 | **部分通过**：最终ABD20ms/250帧gap≥0.758µm、关节位置分量≤0.238µm、伸缩≤0.476%。此前ABD50ms完成5s但峰值伸缩6.48%；最终优化版50ms未重验。mjwarp非有限/接触律不同，尚无可靠反力精度结论。 | P/report.md；L/g1-simple-lp-50/physical-check.json；旧项详见H及原ID |
| V14 | ABD自然冲击与形变恢复 | 未预压缩起步；记录峰值/残余形变、地面gap、det、关节误差及能量去向。 | **恢复指标通过；能量精度未决**：8组冲击完成，主双体10m/s峰值3.037%，下一帧约0.0005%，30s未残留。提交正交能1468.89J→1.91e-5J且未转为同量动能，ABD-IMPACT-1仍开放；不将暂时形变直接判永久恢复失败，也未把用户“觉得还好”扩大成能量精度签收。 | I/summary.json、energy-ledger.json、stage-trace.npz；results/abd-impact/index.html；旧项详见H及原ID |


## 性能、访存与发布收口

| ID | 验收对象 | 通过标准 | 现状与剩余工作 | 证据 |
| --- | --- | --- | --- | --- |
| P01 / P02 / P03 / P04 | Franka完整与分阶段计时 | 正确场景同输入/预算；完整预热1次+3次实测，首次/第二次/密集释放分别报告。 | **当前5×10实测完成**：最新ABD全程3.592、首次2.891、第二次4.165、密集释放4.690ms/帧；普通6D3.809ms仅不同轨迹速度参考。旧ABD重放1027帧失败，不给其完整加速比。20×5旧表独立保留，不能跨预算比较。 | P/report.md、corrected_timing.py；旧项详见H及原ID |
| P05 / P07 | 分项时间、驻留与局部资源 | 实际graph与同输入算子分开；注明register/shared/local、CTA、缓存及profiling扰动。 | **部分完成**：PCG真实graph每帧0.925→0.510ms（不同前缀）；冻结矩阵26CTA/1024=204.790µs、24CTA/1024=206.583µs、24CTA/2048=95.627µs。PCG寄存器72，shared42736→83696B；局部装配171→128regs、shared+384B、local bytes=0，8.788→8.155µs。非全域spill/驻留硬件证明。 | P/report.md、graph-pcg.json、frozen_capacity.py、body_frozen.py；旧项详见H及原ID |
| P06 | L2流量 | 同输入记录读写、cache策略与阶段范围，不以候选减少代替实测。 | **部分完成**：ABD frame1081六次行构造37,694,368→9,672,800B（−74.34%）；仅该阶段，不是整帧。当前6D/ABD同输入全链路L2仍缺。旧完整graph计数只作历史参考。 | build/abd-performance/report.md；P/report.md；旧项详见H及原ID |
| P08 | 数据复用与新增overhead | 冻结数据不逐轮重建；无重复身份/打包或隐藏全局求解。 | **定向通过/全域审计待补**：ABD行构造shared复用、装配紧凑临时量和PCG缓存优化，无新增kernel/global buffer/index/物理迭代。完整生产数组访问审计仍未完成。 | P/report.md；build/abd-performance/report.md；旧项详见H及原ID |
| P09 | G1整帧与每迭代成本 | 报告dt、outer/PCG/DAT与gate口径，不用平均摊销冒充单轮实测。 | **部分完成**：最终ABD20ms、20×5、8DAT、250帧，4次全程完成，计时中位3.923ms/帧；50ms当前版本成本及pivot/传播逐次归因未完成。 | P/report.md；旧项详见H及原ID |
| P10 | 初始化与multiworld成本 | 准备/capture/稳态分开，模型复用且峰值显存口径明确。 | **历史部分完成**：Franka1/2/8world短程各80帧，采样显存800/1500/5690MiB；不是完整双折或精确峰值。另cloth41首帧error21时间无效；当前ABD规模性能待补。 | H/multiworld-franka-1.json；H/multiworld-franka-2.json；H/multiworld-franka-8.json；H/multiworld.json |
| Q01 / Q03 | 文档、静态质量与接口一致 | 链接/命名/默认值一致；Ruff/import/diff审计；不把旧结果写当前。 | **本次文档整理；有限检查通过**：材料接口及测试Ruff通过；旧全仓静态结果只属10-27版本。当前全仓语义/import/Ruff尚未重验，文档链接检查见本次记录。 | H/final-static.log；docs/records/release-retest.md；H/source-validation.json |
| Q02 / Q04 | 回归证据与未关闭问题 | 每项绑定版本/参数/日志；保留失败和人工待签；最终候选完整复测。 | **未完成**：10-27的115入口为95通过/18失败或阻断/2未执行；不是当前总数。新ABD只有定向复验。DC-1、RS-1、能量精度及运行/分发缺口不因合并消失。 | H/final-tests.json；H/scenarios.json；docs/records/release-retest.md |

## 已批准事项（方案签收）

以下依据均来自本对话中的用户原话，本次仅补记既有批准，记录日期为 2026-10-26。方案批准不替代同一行列出的数值、性能或最终包检查；不再要求重复批准这些决定。

| 对应项 | 用户明确决定 | 已通过的范围 |
| --- | --- | --- |
| R02 | “Apache-2.0” | 项目许可证选择 |
| R07 | “就不允许任何torch存在”；“tilelang如果需要那就没办法” | 不在仓库／运行时使用 Torch，允许上游构建依赖 |
| A01 | “你直接删掉native Pcg 只保留bsr+burst”；“行，清理旧代码 保持唯一生产路径” | BSR+PCG 为唯一生产求解框架；旧称 burst 已删除 |
| A03 | “dual state架构不能改变” | 保留 trial／anchor 架构 |
| C03 | “我说了是去繁就简，统一身份是为了代替掉旧的那一套id”；“做干净” | 统一身份替换旧链路 |
| C06 | “你把持久化看成一种activeset的阻尼行为 只对刚体施加这个阻尼”；“软体零力难道不久应该直接去掉这块计算吗？取消装配啊”；随后“改” | 软体零力曲率不装配，刚体保留对应阻尼；历史与曲率分开处理 |
| C12 | “你就做成4点表面接触得了，未来出问题再说”；“改。然后就这样吧，不再改mpm了” | 当前四角表面接触方案和 MPM 工作范围 |
| D01、D02 | “那就0开始 多轮传播 跟目前生产路径一样对吧？”；“允许用户设置最大传播轮数 利用局部缓存性质进行多轮refine” | 零起点、可配置多轮传播及局部复用方案 |
| D05 | “多刚体作为jacobi内部的一个block 你需要做的仅仅就是进行一个block solve”；“那这不是已经可以跟普通fem共存了吗？不是很好吗”；随后“做” | 关节树块求解与其余标量 Jacobi 共存 |


## 性能口径速查

| 版本/预算 | 全程 | 首次1–600 | 第二次601–1260 | 密集1081–1260 | 用途 |
| --- | ---: | ---: | ---: | ---: | --- |
| 最终ABD，5×10/8DAT，10-28 | 3.592 | 2.891 | 4.165 | 4.690 | 当前候选完整阶段ms/帧；P/report.md |
| 旧6D，20×5/8DAT，10-27 | 7.892 | 6.616 | 9.051 | 11.268 | 历史预算参考；H/franka-timing.json |

两行预算和轨迹不同，**不能计算两者的优化加速比**。同次普通6D的5×10全程3.809ms也不是等质量抓取对照。旧ABD重放失败的计时已排除。当前完整稀疏/密集阶段数据与同输入算子数据各归P01–P08，不重复设验收项。

## 最终签收

- 当前源码/库/输入/wheel的统一冻结摘要：**待完成**。历史HEAD `1bbf9a26562f0b5d5791a17a1b4421f4d4644052`与113文件摘要仅对应10-27，不能标识当前ABD工作区。
- 历史冷构建wheel SHA256：`c452d1fa85ad334132fa861df46b10b734450385c41d881edcde35e5d5db8adc`，只作10-27追溯，不作为当前发行产物。
- 环境：Linux / Python3.11 / RTX4060 Laptop 8GB / sm89；其他平台不冒充通过。
- 自动检查：按行注明版本与范围；影片、动力学精度和发行决定尚待相应签收。
- 未关闭项：DC-1、RS-1、ABD-IMPACT-1、旧空碰撞/高刚度sandwich/MPM/示例失败、最终包与第三方声明、未测资源与人工视频。其所属版本和剩余验证见对应行，不笼统标成当前ABD都失败。
- 发布决定：**未通过整体验收；未提交、打tag或上传。**
