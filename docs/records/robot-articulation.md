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

## 2026-10-06 — cleanup and Franka cloth grasp (user: “清理代码 实现franka 抓布”)

- [x] Remove unused experimental scheduling entry points and consolidate reusable scene/render helpers without changing the accepted solver.
- [x] Import licensed Panda assets with explicit provenance, seven dynamic revolute arm joints and two dynamic finger drives; no joint limits or body-pose overwrite.
- [x] Build reproducible approach/close/lift/hold cloth scene, preserving native AL/RF/DAT and reporting all changed physical inputs.
- [x] Validate initial kinematics, contact load, accepted joint errors, persistent lift and cloth deformation; render the complete accepted trajectory.

References: contracts/robot-articulation.md, math/robot-articulation.md, robot-usage.md and original robot test record above. New scenario owner: contracts/franka-cloth-grasp.md. Existing repository /home/harper/Documents/moto_sim/examples/assets/panda contains licensed collision geometry and URDF; its finger mimic tag will not be silently ignored by the general importer. Scene-specific independent finger actuation must be explicit in the derived asset and provenance.

Initial native run: 41x41 cloth,20x10+RF,dt1/120,300frames. Grasp lifts and persists: final patch244.206mm, loads2.775/3.094N, joint anchor residual .00436mm. Fails declared25% strain gate: a9.25mm edge inside jaw compressed to .858mm. 40x20 preserves grasp but still compresses that region~84%; extra iterations alone do not resolve the spatial representation. Testing a conforming locally refined cloth mesh (same37cm boundary, areal mass and constitutive parameters), with~1mm edges near the jaw; no hanging vertices and source point ordering/mesh saved in the model. This is scene mesh resolution, not a solver change or an acceptance relaxation.

Cleanup removes the unselected ConcurrentBatches production module, its profiler flag and obsolete experiment-only contracts; historical evidence stays in motosim records. Extracted rectangular cloth/mass and plate-to-hinge mapping into vertex_lab.cloth, preserving old demo arrays bitwise. Moved depth rasterization and accepted-scene rendering out of tests into common scripts, retaining the old test renderer entry point. The attempted optional Numba accelerator was discarded because the installed version is incompatible with NumPy and upgrading its LLVM dependency was too slow; no Numba dependency retained and no package installation completed.


Final evidence: `results/franka-cloth-20261006/compliant-drive/`, 300 frames / 2.5 s, 20×10+RF, dt=1/120 s. Seven dynamic arm joints plus two independent dynamic fingers; 1681 cloth vertices, 10 rigid bodies including the fixed base. Default scene now uses membrane200 N/m, bending7.111111e-7 N·m and finger PD1000 N/m,18.8 N·s/m. These are explicit scene choices, not changes to native solver or to original high-stiffness cloth benchmark. The chosen membrane/bending pair corresponds to an equivalent isotropic plate thickness0.2mm, E1MPa, ν0.25; it is not a measured fabric calibration.

| Predeclared check | Result |
| --- | --- |
| Complete approach, pinch, lift and hold | 300/300 frames; finite; no below-ground accepted vertex beyond20μm tolerance |
| Mean grasp patch throughout hold >50mm | minimum231.328mm; final231.328mm |
| Both fingers loaded throughout hold >1mN | minima0.3000N /0.3729N; final0.4134N /0.4588N |
| Max length-scaled anchor joint residual <1mm | 0.009257mm |
| Max absolute edge strain <25% over full run | 20.5102%; final13.8739% |

The reduced finger-drive stiffness resolves the strain-gate failure for this scene; no post-hoc relaxation. This does not establish convergence of all transient contact multipliers: the right-finger summed AL normal multiplier peaks at111.668N during approach (frame90), versus final0.459N. That diagnostic remains in the report and is **not** claimed to be a calibrated or converged physical contact force. A force-accuracy investigation remains open beyond the grasp/geometry acceptance achieved here.

Failed evidence is preserved: `initial` and `refined-solve` retain the stiffer-bending41×41 trials (20×10 and40×20); local refinement trials `refined-mesh`, `refined-capacity`, `refined-neighborhood` failed search-cache capacity, the latter at frame197 despite2M capacity. Rejected refinement is removed from the runnable example, with exact exploratory source archived as `results/franka-cloth-20261006/franka_cloth_experiments.py`. `flexible-bending` (20×10, fingerPD5000/42) fails peak strain68.89% despite final20.14%; `flexible-budget` (40×20, same5000/42drive) still fails. Final1000/18.8 finger drive uses the same flexible material and20×10 budget as the prior flexible trial. No coarse correction, kinematic pose overwrite, cloth attachment or runtime solver modification was added.

CPU verification: `tests/robot/check_franka.py` passes FK, static/dynamic ownership, cloth mass and finite-difference gravity-feedforward gradient; `tests/robot/check_model.py` passes URDF regressions. Shared11×11 cloth builder output matched old scene helper bitwise. Ruff and `git diff --check` pass. The accepted trajectory is rendered using the shared renderer at physical playback speed with full-arm and fingertip-detail views. Full-run diagnostics and CPU sampled controller are not a solver-throughput benchmark.

Reproduce with the repository CUDA environment and TileLang cache:

```sh
.venv/bin/python examples/franka_cloth.py --output results/franka-cloth
.venv/bin/python scripts/render_scene.py results/franka-cloth --detail 0.245 -0.15 0.16 0.40
.venv/bin/python tests/robot/check_franka.py
.venv/bin/python tests/robot/check_model.py
```

## 2026-10-06 — rejected Franka budget and unstable cloth

User: “不行 我觉得有非常大的问题1.20x10的预算太高 2.这个布料太不稳定 缺少真实感 修”. The prior scalar grasp gates do not establish visually or physically stable cloth; prior completion claim was too broad.

- [x] Reduce the Franka budget below20×10 without introducing additional hidden substeps.
- [x] Identify and fix cloth instability; compare motion/contact diagnostics and full accepted-trajectory video, not only lift height.
- [x] Keep the native dynamic robot, contact and cloth coupling; record any changed material/controller/solver settings explicitly.

First test10×5 with otherwise identical inputs; inspect the saved20×10 trajectory before touch and during grasp/hold. Relevant contracts: franka-cloth-grasp.md, dual-state-local-pcg.md, local-pcg-residual-forwarding.md, robot-articulation.md; math definitions unchanged unless an implementation defect is established.

Pre-contact diagnosis: original20×10 shows4.223mm maximum cloth z and0.05474m/s RMS velocity in the first0.2s before any finger contact; old10×5 reaches14.928mm. RFoff10×5 also oscillates and drops the cloth. Independent cloth-only10×5 with the old plane rule is exactly stationary after settling (plane load0.214832N versus weight0.214878N), identifying the mixed-system/inexact-solve sensitivity rather than a rest-shape/material force error.

Retaining live plane normal curvature changes no projected force. GPU macro oracle passes loaded/zero-force/inactive, friction/no-friction and translated-plane cases. Mixed10×5 pre-contact maximumz becomes0.514665mm, RMS speed0.0002644m/s. However10×5 still drops and10×10 fails to gather the edge: stability is not equivalent to grasp completion. Lower joint stiffness1e5 also fails and is reverted. Raising the grasp pad0.8mm does not cure grasp and is reverted. These failed runs are retained as `plane-curvature`, `plane-10x10`, `conditioned-joints`, `clearance-10x5`.

Next test20×5 (half original PCG action budget) with physical bending-rate damping time0.01s, matching the source scene's bending dissipation scale. No contact damping; membrane/bending elastic stiffness and drive coefficients unchanged. This is explicitly a material change, not the cause claimed for the resolved initial jitter. Grasp and motion-energy validation remain open.

### Retained repair and final verification

The constant-curvature trial is **reverted**. The shared plane force/dual/Hessian are unchanged. Its reduced visible motion also hindered fold formation and was not sufficient evidence for adoption. Pure force finger closure, centered-preload feedback, sampled Cartesian torque control, raised/partly unloaded grasp targets, and local remeshing did not pass the combined tests; none remain in the runnable example. Their inputs/reports and exploratory source are retained under `results/franka-cloth-20261006/` and `stability/`. Archived example source uses its canonical example asset path and must be restored there to rerun, rather than run directly from the archive directory.

The retained numerical change is **prediction initialization only**. Physical inertia/prior stay untouched; dynamic soft vertices receive the independent mass-plus-initial-plane-penalty normal starting guess within existing prediction publication, before ordinary first-outer refresh and DAT. No extra launches, global reductions, buffers, outer iterations or per-outer projections. Native VBD prediction remains unchanged. The full coupled contact/elastic solve still determines accepted motion. The independent GPU oracle verifies the scalar minimizer and unchanged prior, inertia, rigid proxies and VBD prediction; it passes again on the final source.

Final runnable default:10×10+RF, dt1/120,552frames/4.6s. Elastic cloth coefficients return to the prior flexible baseline (membrane200N/m, B7.111111e-7Nm); added native strain-rate damping uses membrane mu×1ms and hinge stiffness×10ms, contact damping stays0. Retain the implicit joint PD+gravity controller. References use a minimum-jerk slower approach/close/lift and a1s hold. This is a changed physical actuation/material dissipation scenario, not an isolated timing comparison or a claim that the predictor alone provides all improvements.

`final-10x10/report.json` passes all prior gates and added startup-rest/opposing-normal-load/centering checks. It replays `flexible-dissipative-10x10` positions, body poses and actual controls **bitwise**; its video is reused only after that equality check, avoiding redundant rendering. Reported metadata and actual controls remain saved separately. Numbers:

| Metric | Old rejected20×10 | Final10×10 |
| --- | --- | --- |
| Frames / physical duration |300 /2.5s |552 /4.6s |
| PCG actions per physical step |200 |100 |
| Total scheduled actions in complete motion |60,000 |55,200 |
| Startup maximum z (initial0.5mm) |4.223185mm |0.50000006mm |
| Startup cloth speed RMS |0.0547411m/s |1.71848e-9m/s |
| First0.5s after lift speed RMS |0.309574m/s |0.0387868m/s |
| Maximum absolute edge strain, full trajectory |20.5102% |22.6351% |
| Minimum hold grasp-patch height |231.328mm |238.954mm |
| Minimum opposing normal load during hold |not recorded |0.541936 /0.652682N |
| Maximum hold finger-center error |not recorded |0.202194mm |
| Maximum anchor joint error |0.009257mm |0.005111mm |

The hold-window motion reduction is87.47% for the **whole new configuration** and equal0.5s windows. Later final-run hold motion also remains bounded, but this is not proof of asymptotic convergence. The22.6% peak strain is slightly higher than the old20.5%, not an improvement claim. Ground/contact multiplier accuracy is still a separate unresolved finite-budget issue: do not describe multipliers as calibrated converged forces or the scene as universally physically exact. User judgment of the complete video remains important; scalar grasp checks alone previously missed the instability.

10×5 still exceeds the25% strain gate; failed `plane-predict-10x5`, `predict-bending-10x5`, `smooth-motion-10x5`, `strain-damping-10x5`, `force-grip-10x5`, `unload-close-10x5` are not promoted.20×5 constant-curvature/damping also fails. The accepted budget reduction is50% per physical step, not75% and not a measured wall-clock speedup. Local mesh refinement was discarded; final mesh remains1681 soft vertices plus298 rigid proxies. No full robot preconditioner, new solver or coarse correction was introduced.

CPU checks: `check_franka.py`, `check_model.py` pass. GPU `check_franka_prediction.py` passes scalar-seed/unchanged-state checks. Ruff and `git diff --check` pass. Final evidence and physical-speed1440×720 video: `results/franka-cloth-20261006/final-10x10/`.

## 2026-10-06 — MotoSim-style shell material API

User: “motosim的用户api就很好 直接实现”, following the rejection of manual demo material conversion and hidden damping edits.

- [x] Read MotoSim's actual public material/mesh/object API and implement the supported shell-construction path in src.
- [x] Move physical material parameters into an explicit Franka config; remove demo coefficient conversion and material-array writes without retuning the scene.
- [x] Verify physical conversion/validation, reusable assets/materials, and unchanged compiled Franka inputs.

References: local MotoSim python/moto_sim/modeling.py (add_shell_material, add_mesh, add_shell_object), include/motosim/scene/schema.hpp, src/scene/cloth_builder.cpp; VertexLab contracts/shell-material-api.md, contracts/franka-cloth-grasp.md, contracts/membrane-tangent.md, contracts/grasp-input.md, math/runtime.md and math/units.md. Read source locally; no solver or constitutive definition change. Old inputs saved at results/material-api-20261006/before-{11,41}.npz before implementation.

Implemented `ShellMaterial` and MotoSim-style `SceneBuilder.add_shell_material/add_mesh/add_shell_object/add_plane/build`. Multiple shell objects/materials compile into the existing Model, with independent buffers and preserved boundary sentinels. Conversion is construction-time only. Native shell model is explicitly stable_neo_hookean; unsupported StVK/orthotropy are rejected. ContactSettings remain global; no claim of MotoSim per-object contact-material or UV compatibility.

Franka uses `configs/franka/cloth.json` and `--material`; the implicit dependency on another grasp profile and `--bending-scale` were removed. Physical damping values remain explicitly configured rather than added inside example internals. The material config and SHA256 are saved in run.json. No controller, physical motion timing, solver, contact rule or iteration budget changed in this task.

Verification: `results/material-api-20261006/input-equality.json` reports every NPZ array and serialized metadata field exactly equal before/after at both11×11 and41×41 cloth resolutions, including material arrays, masses, contacts, rigid bodies and joints. `tests/check_material_api.py` passes7 test groups covering analytic mass/Lame/hinge conversion, thickness scaling, explicit/zero bending, default zero damping, multiple materials and instances, array ownership, contact separation, input rejection, unit conversion and serialization. `tests/robot/check_franka.py` and `tests/robot/check_model.py` pass. Ruff and `git diff --check` pass. Exact unchanged compiled inputs and unchanged runtime/control avoid another unnecessary full simulation/video. This validates the API migration, not a new improvement in motion speed or physical realism; prior user objections to the slowed motion and manual dissipation choice remain outside this API-only repair.

## 2026-10-06 — fixed 20×5 Franka acceptance

User: “总之我要20x5就能解决这个 因为之前更难的高刚度布都可以”.

- [ ] Complete Franka approach/close/lift/hold at20outer×5 actions withRF, dt1/120, original2.5s motion; no hidden substeps, added damping or slowed commands.
- [ ] Inspect full motion and unchanged grasp/strain gates, preserve failed evidence, and publish a complete video.

References: franka-cloth-grasp, dual-state-local-pcg, local-pcg-residual-forwarding, shell-material-api contracts and existing robot/membrane math. Historical joint-driven high-stiffness cloth passed20×5 using two dynamic prismatic fingers on a kinematic common base (cloth-grasp/report.json). Franka additionally solves the full dynamic arm; this difference is evidence, not an excuse to raise the requested budget. First restore original2.5s reference exactly from compliant-drive/motion.npz; keep the explicit current material config unchanged and run20×5 before choosing any solver repair.

First original-motion20×5 failed: full300frames, stable startup/finite/DAT/joints, but cloth dropped during hold and exceeded25% strain. Original reference exactly equals compliant-drive/motion.npz. Removing the added material damping in an isolated config also fails, so it is not promoted. Original model20×10 had never validated that this robot/setup was physically well posed.

Geometric diagnosis: nominal GRASP forward kinematics gives both fingertip minimum z≈0, while initial cloth vertices are z0.5mm and self-contact radius0.5mm. During close, plane-cloth normal multiplier sum reaches118.975N; at1.5s one finger coordinate is0.305mm, the other18.979mm despite symmetric0.3mm commands. This is press/friction/closure interaction, not evidence of excessive cloth stiffness. Correct the GRASP translation upward1mm to match the actual rest surface+contact gap, retaining orientation, timing, drives, material and20×5. IK is offline nominal reference construction only; runtime poses remain dynamically solved. Full validation pending.

Height-corrected20×5 completes and holds with both fingers, but fails strain: peak39.2593% atframe279 (99th percentile9.3067%). Do not call it solved. The damping-free original variant also failed; neither is promoted.

Historical input audit: saved joint-driven cloth-grasp model has5625 cloth vertices (75×75,5mm edges), area mass0.021904kg, surface mu160/lambda106.666664 and native membrane damping1.06666666e-4; bending damping/stiffness ratio5e-6s, B7.111111111111113e-5Nm. Current flexible Franka had1681 vertices, half the surface stiffness, 1/100 the bending rigidity, and much larger damping. An isolated full20×5 run now uses the actual historical cloth resolution and constitutive coefficients (via physical material API), retaining original2.5s duration, corrected1mm pad reference, dynamic arm, contact radius0.5mm/friction1.6 and zero contact damping. It is explicitly a harder/reference-material comparison, not an unchanged-material solver result. Runtime andPCG remain unchanged.

Historical-cloth20×5 does not pass: strain29.8% already during close,46.5% atframe210, and search capacity overflow at235 (262144 versus historical1048576). It is a failed diagnostic and not a default. Material restoration alone does not resolve the discrepancy.

Next isolated numerical test on the41×41 fixed material: restore the existing importer/joint-model AL penalty1e5 instead of the example's1e6. This is the same stiffness used in the historical dynamic-joint cloth grasp; drive kp/kd and the equality constraint equations remain unchanged. At fixed20×5 verify both the existing1mm joint-error bound and cloth/grasp gates. No physical material, damping, motion duration, timestep, PCG kernel or additional iteration change.

Trial/anchor and residual audit: budget-audit records20outers atframes120/150/180/210/240/270/279/300. At the maximum stretched edge, final trial and anchor positions are identical; atframe210 trial strain68.955%, so direct DAT truncation is not the source of that maximum. Soft residual ratios after5 actions range from<1% during quiet closure to~30–48% in later hold outers; first-outer RHS norms become~140–225N. This does not prove a single global low-mode cause.

Joint penalty1e5 fails with peak71.939%; reverted to1e6. Joint-compatible prediction at1e5 reduces some motion but peak54.438% still fails. At1e6 with the raised1mm reference it never forms a grip. Therefore the earlier categorical claim that nominal targetz=0 was a scene error was too strong: finite-stiffness drives may command a press to generate preload. Restore the original GRASP reference and remove the raised-height production claim. Joint-prediction/original-GRASP fails as well. A source-finger-drive5000/42 diagnostic forms/holds a grasp but fails strain. None of these predictor/drive prototypes are production defaults.

Next diagnostic `stability/try_articulated_precond.py` isolates a coupled body block preconditioner with unchanged original initialization, original GRASP, material, drives1000/18.8,20×5 and2.5s. Uses exactly one RF+four ordinary A actions; reconstructing the small body block is setup work, not extra PCG steps. This numerical experiment is governed by franka-joint-prediction-experiment.md, not production adoption.

### Fixed-budget task remains open

All tested candidates fail the original combined gates. Coupled body preconditioning forms/holds a grasp but peak strain57.138% for the flexible41×41 scene; its75×75 historical-material variant completes with1M search capacity but peak149.307% and failed opposing/centering checks. No coupled-body prototype is promoted. Sliding-friction tangent experiment also drops cloth; exact source of both tile_contact_slots.py and tile_plane_store.py restored from the pre-experiment copies. All experimental code remains outside src; no new preconditioner, predictor or contact tangent is active.

Retained default now explicitly requests20×5+RF, dt1/120, original300-frame2.5s reference, originalGRASP, original joint penalty1e6 and drives1000/18.8, current versioned flexible material. This is the **failed target configuration**, not a success release or a hidden fallback to10×10. Original reference restored bitwise against compliant-drive/motion.npz. Its `original-motion-20x5/report.json` has peak44.8957% strain and drops during hold (minimum patch4.928mm); finite, startup, ground and joint checks pass. Its complete failed video is available and markedCHECKS FAILED. The root cause of a robust, low-budget grasp has not been established; the earlier blanket claims attributing it to target height or joint penalty were not sufficient and are withdrawn. No claim that20×5 is inherently insufficient.

Cleanup verification: retained build's complete serialized model (including every material array, contact/body/joint metadata) and301 reference samples exactly equal the recorded original-motion20×5 failure inputs. CPU Franka FK/mass/gravity-gradient check, Ruff and diff whitespace checks pass; these do not close the full20×5 grasp task.

## 2026-10-06 — matched pure-finger diagnostic

User: “查。拿纯双指对比”.

- [x] Compare current full-arm failure with the same cloth, Panda hand/fingers, finger joints/drives, contact, dt and20×5+RF, removing only the dynamic arm and prescribing the hand reference.
- [x] Verify retained inputs and record closure/lift/hold load, joint coordinates and cloth strain; distinguish nominal hand reference from actual hand motion.
- [x] If necessary replay measured full-arm hand motion to separate tracking effects from changing dynamic coupling. No production solver changes.

References: contracts/franka-cloth-grasp.md, robot-articulation.md, dual-state-local-pcg.md, local-pcg-residual-forwarding.md; math/robot-articulation.md. This is diagnostic evidence only; the full-arm20×5 acceptance remains open.

Matched diagnostic complete; underlying full-arm acceptance remains open. Code: `tests/robot/compare_franka_fingers.py`; raw models/motion/trajectories/reports and analysis in `results/franka-finger-comparison/`. No src/example/solver changes in this diagnostic. Exact input checks pass. Fresh full-arm run is bitwise identical to original-motion-20x5 in q, pose and control. Both reduced models preserve all soft inputs, finger body properties and joint parameters (only owner IDs remapped). Full-arm nonfinger/cloth normal multiplier sum is zero throughout; this does not exclude unloaded geometric constraints.

| Condition | Hold result | Both finger loads first zero during hold | Peak absolute edge strain |
| --- | --- | --- | --- |
| Full dynamic arm | drops | frame274 /2.2833s |44.8957%, frame272 |
| Pure dynamic fingers, nominal prescribed hand | holds through300, patch minimum244.273mm |never |49.1140%, frame205 |
| Pure dynamic fingers, recorded full-arm hand | drops, still falling at300 |frame293 /2.4417s |57.7230%, frame292 |

Replay accepted hand translation exactly matches the recorded full-arm hand; quaternion component difference <=1.192093e-7. Full-arm actual hand-reference position error peaks15.2458mm, is4.7535mm atpreload end and9.937mm atlift end. This controlled replay shows that removing dynamic arm unknowns does not eliminate the loss: changing hand motion alone between the two pure-finger cases changes holding outcome. It does not prove controller error is the only cause or that a converged coupled solve would reproduce these finite-budget results.

All three conditions fail the unchanged25% strain gate. Nominal pure fingers also do not close on schedule: atframe180, command0.3mm per finger versus accepted25.2507/24.3175mm. Added read-only final-trial trace repeats q/pose/control bitwise. Atframe180 trial coordinates25.2507/24.3140mm are already close to the open anchor, not a closed trial solely truncated back by finalDAT. After lift begins, frame185 accepted6.4665/9.0783mm, frame1901.9046/3.6733mm, with strain33.2% and42.8%. Thus the hold result does not certify correct preload/closure; rapid delayed closure and deformation remain open. This trace cannot exclude prior DAT/contact-geometry effects.

Nominal holding minimum outward normal multipliers0.56165/0.88522N; these remain finite-budget multipliers, not certified physical forces. Table/chart: comparison.json/png. Full physical-speed three-column detail video: comparison.mp4; columns full arm, nominal-hand two fingers, recorded-hand two fingers. Videos/plots inspect accepted anchor states. Diagnostic input/code style checks pass; no numerical production changes or commit.

- [x] Complete matched pure-finger comparison and input verification.
- [x] Replay actual palm motion and check tracking, preserving fixed budget.
- [x] Trace delayed closure at trial/anchor and verify passive diagnostics do not alter the result.
- [ ] Resolve delayed closure/abnormal strain and full-arm20×5 acceptance (not fixed by this diagnostic).

## 2026-10-06 — delayed finger closure force/residual audit

User: “查为什么”, following the matched pure-finger comparison.

- [x] Identify which forces/tangents oppose finger closure before lift, holding all physical and solver inputs fixed.
- [x] Separate assembled force imbalance from unfinished PCG residual and DAT truncation using per-outer trial snapshots.
- [x] Verify passive instrumentation reproduces baseline; retain unresolved physical acceptance issue.

Use existing matched-finger experimental contract, robot-articulation/plane-contact/local-RF contracts and robot-articulation math. Read-only instrument current assembly and fixed-budget solve; no production numerical changes or parameter tuning. Reconstruct plane force independently from saved active/state/depth/table and physical old positions, subtract from native body contact partials to separate plane versus mesh contribution. Project translational forces onto each prismatic axis with parent fixed. Verify the decomposed sum against the actual assembled body RHS.

### Closure audit evidence

Completed passive captured traces with unchanged20×5+RF inputs in `results/franka-finger-comparison/closure-final-nominal/` and `closure-final-full/`. `closure-verification.json` verifies q/pose/control bitwise equal to the preceding nominal/full baselines. Native RHS versus independently summed body inertia + contact partials + joint partials agrees within2.85e-5N. Independent plane law versus mesh-slot force split agrees within3.05e-6N. These are actual pre-solve force responses, not only end-of-step stored multipliers. The reader must use current `ContactCounts[1]` at assembly: `ContactControl[1]` still refers to the preceding refresh. An early reader used the latter and had a1.03N accounting mismatch atfull frame181; final reader corrected that and all sampled force identities pass. No production contact-count bug is inferred.

Frame180, lastouter, positive is opening:

| Condition/body | Drive N | Plane friction N | Mesh normal projection N | Mesh friction N | Assembled axial RHS N | Post-PCG axial residual N | DAT fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal pure fingers/left | -24.950748 |24.950714 |0 |0 |-0.000038 |~0 |1 |
| Nominal pure fingers/right | -24.030267 |10.373936 |-2.145114 |15.145279 |-0.657047 |0.148587 |0 |
| Full arm/right | -18.661379 |0 |0.002777 |18.593718 |-0.063076 |0.007802 |1 |

The pure left finger is in an actual near-zero axial force balance; more PCG on that frozen system does not supply a missing25N closing force. Its ground normal response is54.030454N, giving Coulomb capacity37.8213N atmu0.7, above the24.95N drive. Four bottom vertices havez≈0.000164mm while the analytic contact offset is0.5mm: effective contact-layer penetration0.499836mm, despite no geometric ground penetration. The kinematic hand and prismatic constraints maintain this height. For nearly fixed depth and stiffness,20AL updates withalpha0.95/gamma0.99 give an approximate stationary normal response `20*(1-alpha)*depth*sum(k)/(1-alpha*gamma)`=54.08305N (0.097% from measured). The force is sustained by the commanded position/contact-offset interaction, not cloth weight; this estimate is a diagnostic approximation with slowly changing stiffness, not a new contact law.

Full-arm right finger instead has zero direct plane response. Its mesh normal resultant isapproximately(-0.031,-0.110,40.193)N and tangential resultant(-0.670,18.586,0.044)N: principally pressing cloth downward and resisting lateral drag, not opposing the other finger in a pinch. Its18.59N friction almost balances the18.66N closing drive, withDAT1 and axial residual0.0078N. After lift, that support changes and closure proceeds rapidly. These observations establish delayed closure's force mechanism; they do not certify the full subsequent dynamics or prove all remaining deformation is a setup issue.

Geometry independently checked from URDF FK at approach end: nominal left bottom footprinty=[-0.215180,-0.199980]m is outside clothy>=-0.18025m, right footprinty=[-0.150020,-0.134820]m is over cloth. Both nominal bottom heights≈0. Thus this command sequence first presses a finger onto the table and the other onto cloth before lateral closure. This is not isolated evidence that changing material or addingPCG is the appropriate repair. A contact-aware approach/closure construction is a proposed correction; prior+1mm experiment did not pass the full scene and must not be relabeled a fix.

Pure right finger has an additional meshDAT restriction: atframe180 all21acceptances yieldfraction0, while the analytic-plane cap becomes1 after earlyouters. This is a mesh bound, not final plane truncation. Final trial≈24.314mm versus anchor24.317mm alone had hidden this history. The prior conclusion was limited to “not a closed final trial merely truncated open”; do not generalize it to noDAT involvement. The precise limiting mesh pair remains open, as does reliable full20×5 grasp/strain acceptance.

- [x] Identify and separate forces opposing pre-lift closure at fixed inputs.
- [x] Distinguish actual force balance, PCG residual and DAT fraction.
- [x] Verify passive instrumentation and independent force accounting.
- [ ] Repair/validate full20×5 physical grasp; no production solver/model change in this audit.

## 2026-10-06 — objection to closure attribution

User: “不对”. Keep the prior measured force decomposition, but withdraw the blanket causal claim that it excludes insufficient coupled solve or proves the trajectory/setup must be changed. A small axial RHS/residual is not a full coupled equilibrium certificate; off-axis/body/cloth residuals and coupling can alter closing motion. Full-arm frame180 lastouter still has cloth RHS norm15.0046N and remaining linear residual0.1519N; the right finger's remaining vertical linear residual is1.49915N despite its small axial projection. The measured54N can be explained by the implemented AL recurrence but this is not independent validation that the contact history/load is physically appropriate. Root cause and repair choice remain open; clarification requested on which inference the user disputes. No production changes.

## 2026-10-06 — cloth deformation only

User: “我只觉得布料形变大是个问题”, then “查”.

- [x] Locate actual excessive cloth deformation in the full-arm and matched pure-finger trajectories; distinguish tensile stretch, compression and bending without treating25% as a physical truth.
- [x] Trace the responsible triangle/vertices through trial/anchor and the fixed20×5 local solve; test force/operator consistency where needed.
- [x] Report a supported cause or bounded uncertainty, keeping material, trajectory,20×5+RF and dt unchanged. Grasp loss/delayed closure are not acceptance goals for this diagnostic.

References: membrane-tangent, shell-material-api, dual-state-local-pcg contracts and math/runtime.md. Continue mathematical-algorithm-development evidence workflow. No production changes or parameter sweeps.

### Deformation audit evidence

Completed passive all-outer traces in `results/franka-deformation-audit/full/`, using `tests/robot/audit_franka_deformation.py`; q/pose/control are bitwise identical to `results/franka-finger-comparison/full/`. Production20×5+RF, dt1/120, materials, trajectories and contacts unchanged. No numerical production edits.

Physical triangle deformation-gradient singular values (not a bending/absolute-edge proxy) give full-arm maximum principal stretch1.5801103 atframe261, triangle162=[83,84,124], otherprincipal.8265795 and arearatio1.3060868. Only14/3200triangles exceed1.25 atthat frame; p99=1.1518548. Maximum physical edge ratio1.4489568 atframe272, edge[82,123], length9.25→13.40285mm. Matched nominal pure fingers also reachprincipal1.5445108 (frame218), so large membrane extension is not exclusive to the arm model. Replay reaches1.6005833. `locations.json` and `*-strain.npz` retain full measurements.

Atframe261 all21trial/anchor snapshots are identical over the entire cloth. Triangle162 is already1.55714 in the previous accepted frame and1.57797 after prediction; successiveouters finish1.58011. Thus DAT does not directly create that frame's strain by differential truncation. This does not exclude earlier DAT effects in the trajectory.

`tests/robot/analyze_franka_deformation.py` independently differentiates the membrane law and bending angle potential on CPU, reconstructs metric damping/inertia/plane forces, and uses actual captured mesh contact responses for19vertices surrounding the peak. Across12frames×20outers×19vertices the maximum force-accounting error versus native pre-solveRHS is1.7037512e-6N. Atframe261 outer19, vertex83 has meshnormal(-.130733,-.532082,-.003437)N and friction(-.036502,.003311,.875903)N; elastic force(.166426,.486671,-.820218)N; damping(.001353,.004517,-.020750)N; bending~.0004N, inertia~.000086N, no planecontact. Native RHSnorm.0487974N; remaining linear residualnorm.004960N. This establishes concentrated friction loading opposed by membrane elasticity; it does not validate that contact load as the fully converged physical load. Whole-cloth RHSnorm1.2061347N and remaining linear residualnorm.4192455N remain non-negligible.

`tests/robot/probe_franka_frozen.py` freezes exactly frame261 outer19, after reproducing the first260frames bitwise. Pre-solveq and20×5displacement match passive capture exactly. A diagnostic sparse direct oracle reconstructs the native coupled matrix through matrix-action basis probes, removes fixed DOFs using preconditioner support, and solves the frozen equations. It never commits the reference direction or changes the simulation budget. Results in `frozen-direct-full/frozen-reference.npz`: relative matrix asymmetry1.611428e-9; direct direction's true native-action residualnorm1.193111e-4N (relative7.247269e-6), compared3.597790N for5actions over cloth+bodyDOFs. Cloth residual falls.4192455→.0001192303N. Applying these directions algebraically to the frozenq gives peaktriangle stretch1.5801109→1.4796561; direct maximumcloth displacement9.154879mm. This is an unconstrained one-step linear diagnostic, not a DAT-accepted step or converged nonlinear trajectory. Consequently it proves appreciable missing coupled correction in the5-action solve, but cannot establish that48%stretch persists after nonlinear convergence. A500iteration restartedPCG probe was not converged (true residual.415017N); it is not used as the reference.

The current constitutive surface Young modulus is200N/m (E1MPa×thickness0.2mm), isotropic stableNH, without a woven-fabric stretch stiffening law. At principalstretches(1.58011,.82658), the largest principal firstPiola membrane stress is about94N/m, i.e. order0.87N per9.25mm referencewidth. That is the measured local load's order of magnitude, not a claim that this isolated strip reproduces the coupled equilibrium. The measured extension is consistent with the implemented extensible law under concentrated loading; a material implementation/sign error was not found in the force identity. Do not conclude from this that parameter tuning alone fixes it, that the contact forces are validated, or that more nonlinear iterations cannot reduce it.

Plot: `full/deformation.png` from `tests/robot/plot_franka_deformation.py`. Ruff passes for all four new audit/analysis/probe/plot scripts.

- [x] Locate actual tensile stretch versus compression/bending in matched trajectories.
- [x] Trace trial/anchor and check independent local material/contact force accounting.
- [x] Separate unfinished frozen linear solve from remaining deformation with a direct reference; preserve bounded nonlinear uncertainty.
- [ ] Excessive-deformation repair and full nonlinear/contact-load validation remain open. No production change or commit.

## 2026-10-06 — successful independent fingers versus Franka clarification

User asks why successful independent fingers become severely deformed with an arm, rather than another isolated peak-strain audit. Rechecked the historical successful `results/robot-articulation/cloth-grasp/model.npz`, its report and `tests/robot/check_cloth_grasp.py`:5625cloth vertices, surfaceYoung400N/m, prescribed common-base lift with dynamic finger sliders; currentFranka uses1681vertices, surfaceYoung200N/m, different drive inputs and full arm motion. Historical scalar slider kp1e6 versusFranka1000; both budgets20×5+RF. Do not silently equate the historical successful fixture with the newly reduced Franka nominal-hand fixture: the latter already reaches54.45%principal stretch with the arm removed. Therefore the current experiments do not isolate adding an arm to the successful historical fixture. They demonstrate that excessive membrane stretch also exists in the new Franka fixture without arm DOFs. Arm tracking/coupling adds differences, but is not an established sole cause of the difference from the old successful scene. No parameter change authorized/adopted here; a genuinely matched historical-fingers-plus-arm comparison is still missing. This is an explicit gap in previous attribution, not evidence of a proven material-only root cause.

## 2026-10-06 — isolate successful-fixture differences

User: “查清”. Keep20×5+RF and dt1/120. Diagnose with isolated fixture-input substitutions, not production parameter adoption.

- [ ] Identify the latest successful independent-finger evidence and compare physical inputs, motion, geometric deformation and acceptance gates consistently.
- [ ] Run matched substitutions separating cloth/material, contact settings and actual grip trajectory; isolate full-arm contribution with an identical prescribed-hand comparison.
- [ ] Identify a reproducible causal difference with counterfactual evidence. No claim that a pass flag means small deformation.

The historical2026-10-03 joint cloth report did not include a strain acceptance gate. Its stored trajectory reaches44.48%principal stretch, although visually accepted. This is an explicit baseline fact, not grounds to disregard the user's shape objection. Old raw contact inputs additionally differ in radius, plane contact, damping and beta; convertcm→m before all comparisons.

### Attribution results: material changes and a cross-version numerical confound

All artifacts below are under `results/franka-fixture-attribution/`. Tests are read-only experiments: source defaults and production kernels unchanged. The latest accepted independent-finger video source is `results/test-videos-9b72057/robot_cloth_grasp/scene`, not the earlierOct3 plane-friction0.2 fixture. Its plane friction is0.7. `summarize_franka_attribution.py` measures true triangle principal stretches and area fractions in each saved model's native units.

CurrentFranka input substitutions,300frames20×5+RF atdt1/120, unchanged dynamic arm, drives, motion, mesh and other inputs:

| Substitution | Peak principal stretch | Maximum rest area above10% stretch | Outcome qualifier |
| --- | ---: | ---: | --- |
| Current baseline |1.580110 |8.34375% |loss later |
| Historical material coefficients including damping |1.435330 |1.90625% |both fingers retain hold; other acceptance gates still fail |
| Historical membrane and bending elastic stiffness only |1.441304 |2.46875% |both fingers retain hold; other acceptance gates still fail |
| Historical membrane stiffness only |1.419646 |0.93750% |drops; not a repair |
| Historical bending stiffness only |1.486125 |5.00000% |bilateral hold fails; not a repair |
| Historical contact settings only |1.709793 |8.31250% |does not remove deformation |

Historical membrane modulus400N/m versus200; bending7.111111e-5N·m versus7.111111e-7. The stiffness-only trial preserves current numeric damping coefficients, and the full-material trial restores historical damping separately. These are actual input-change effects, not proof that contact forces are converged or the material is calibrated. In particular the membrane-only lower peak cannot be presented as a successful grasp improvement because it drops.

`attach_arm_to_saved_grasp.py` preserves the old cloth/finger arrays and closure commands, transforms the old base collision surface into the Panda hand COM frame, and computes arm references matching the old base translation and fixed orientation (FK residual<=2.22e-10). Both complete204frames: prescribed hand holds>=247.297mm but reaches2.63656 transient principal stretch; dynamic arm holds>=236.244mm but reaches2.19298 and has maxp99=1.44348. These cannot establish reproduction of the old good shape, because even the prescribed-hand condition has transient extension absent from the historical saved result. The first full-arm attempt is explicitly invalid for comparison: its initial joint6 reference3.293869rad differed by2pi from the initialized principal-angle coordinate. It is marked invalid in `old-with-arm/diagnostic-validity.json`; `old-with-arm-wrapped/` corrects the reference branch. Added startup coordinate assertions prevent this harness error from recurring. This initial-angle issue is not attributed to the productionFranka run, which begins belowpi.

Exact original centimetre model/initialq/control replay exposed the important confound: current source also degrades the old independent-finger result. `old-exact-replay/` reaches2.380011 principal stretch; disabling only the later plane-aware predictor reaches1.653749 but drops. Neither reproduces the old good result. Therefore the predictor is not a sufficient explanation and cannot be removed as a claimed repair.

### Decisive version isolation

`replay_saved_grasp.py` loads the exact same centimetre model and motion with20×5+RF,dt1/120 and204frames against isolated git source snapshots. Source9b72057 reproduces the old result closely:1.444644 versus saved1.444158, initial5frames bitwise identical. Between9b72057 andf2d3798 the only source changes are the paired membrane diagonal/action tangent correction andDAT relative acceptance default4→2 passes. Factorial tests separate them:

| Membrane tangent source | DAT passes | Maximum principal extension | maxp99 stretch |
| --- | ---: | ---: | ---: |
|9b72057 old |4 |44.4644% |1.174377 |
|9b72057 old |2 |41.4693% |1.167872 |
|f2d3798 corrected |4 |102.4006% |1.428441 |
|f2d3798 corrected |2 |137.5496% |1.250849 |

`factorial-input-check.json` verifies all serialized model fields, initialq, control tensors anddt bitwise equal across all four cases. This is an intervention on the tangent update at fixed material, trajectory, robot and budget. It localizes the loss of the historical finite-budget shape primarily to the membrane tangent change, with DAT passes affecting its detailed trajectory. It is not an arm-only failure: the unchanged independent-finger scene exhibits it without an arm.

Mechanism visible in the algebra: at an unstressed flat membrane,J=1 ands=-mu. True membrane energy has zero second derivative for first-order normal displacement; the old tangent's max(s,0) construction omits the cancellation and retains extra normal curvature. In the old cloth at an interior vertex, the old membrane adds~640N/m normal diagonal; physical bending plus its damping is~68.31N/m and inertial diagonal~.0768N/m. The corrected membrane contribution iszero in that rest-normal limit. The old term does not change material force; it regularizes/suppresses normal updates in the fixed iteration solve. Removing it changes finite-budget stability and the accepted trajectory. It is not legitimate to label the old stabilizing tangent contribution as real fabric stiffness, nor does using an approximate tangent itself change the converged force equilibrium.

Current `tests/motosim/check_membrane_geometry.py` passes214cases, including force/energy derivatives, assembled diagonal versus action and rotated-rest normal curvature. Maximum independent normal-curvature discrepancy4.855e-5; energy finite-difference force discrepancy7.359e-6. Thus these tests support the corrected rest-normal cancellation; the causal trajectory test is not evidence to silently revert to the old tangent as a physical repair. The new finite-budget update lacks the old numerical stabilization. The exact best globalization/regularization remedy remains open; no claim is made that a particular backtracking, extraPCG, or material retuning fixes it universally.

Diagnosis: previous reports incorrectly compared a historical success under the old stabilizing tangent with a newer,softerFranka fixture under the corrected tangent. Both numerical-update history and material changes were conflated with adding an arm. CurrentFranka's material reduction amplifies deformation; however the legacy same-input factorial establishes a separate solver-version contribution that cannot be explained by its material or the arm. The production repair remains open; the requested causal comparison is now backed by matched-input counterfactuals.

- [x] Identify latest saved success and compare equivalent physical inputs/metrics.
- [x] Complete material/contact substitutions and matched old-grasp attachment experiments, retaining their limitations.
- [x] Reproduce historical baseline with historical source and isolate tangent versusDAT changes at identical inputs.
- [ ] Repair/validate finite-budget stability with corrected membrane force/tangent; no production adoption or commit in this diagnosis.

### Historical reason for removing the normal curvature (2026-10-06)

User: “查一下当初为什么要删掉这部分 应该是导致了什么问题吧”. Evidence-only history investigation; no production change.

- [x] Check the original change, contemporary diagnosis and same-input comparison.
- [x] Distinguish the demonstrated original benefit from the newly discovered old-grasp regression.

Commit f2d379895620c7421931f6f52371f2976e71a0f5 records the change. The contemporary record is `motosim-migration.md`, lines1331–1390; raw final comparison is `results/two-gripper-tangent-final/fix-comparison.json`. The motivation was concrete pre-contact energy injection in the very stiff121-vertex dual-robot scene, not merely a preference for a more exact derivative. No finger loads existed in the first25frames; at frame15 membrane energy above rest was154.914µJ versus initial gravitational potential3.924µJ. The recorded normal-only intervention, preserving the old tangential approximation, reduced frame15 membrane energy to3.39e-9µJ under the same408-step20×10+RF inputs. A subsequent correction also restored omitted tangential cross-column terms in the global action. The final comparison reduces frame15 membrane energy1.549137e-4→1.111981e-12J and frame240 soft RHS L2 2.830771→.782371N. Thus the earlier conversational account that the change simply preferred exact curvature over stability was incomplete.

The original record already disclosed worsened groundcloth late acceleration RMS1.266793→4.875262m/s² and remaining dual-robot force imbalance. The change was not a verified universal dynamics improvement. Conversely, the new old-grasp factorial isolates the combined membrane tangent change, not removal of normal curvature alone: it also includes the tangential action correction. The normal-curvature algebra is a plausible mechanism for the regression, but attribution of that regression exclusively to this term remains unverified. No rollback is justified solely by these history checks; the finite-budget dynamics discrepancy remains open.

### Restore a bounded 20×5 grasp baseline (2026-10-06)

User authorizes the proposed scope: freeze the historical grasp fixture, material and20×5+RF budget, separate normal-curvature and tangential-action changes, identify the regression before a minimal repair. Other scene development and performance optimization stay paused.

- [x] Split both changes in isolated source copies and verify the intended matrix blocks, symmetry, PSD and diagonal/action agreement.
- [x] Replay the two missing factorial cases with the same saved inputs and DAT4, compare against retained old/old and new/new runs.
- [ ] Select and verify a minimal repair if supported; preserve full grasp, deformation and original pre-contact-regression evidence. Do not label baseline recovery universal physical correctness.

Read the existing membrane-tangent contract, attribution experiment and original mathematical checks. Production changes remain contingent on results and an explicit corresponding contract update; no parameter changes or budget increases.

#### Normal/tangent isolation

`tests/robot/isolate_membrane_tangent.py` constructs only the two missing mixed source variants under `results/franka-fixture-attribution/membrane-split/`, retaining f2d3798 outside the membrane macros. GPU64 rotated/rest/compressed/stretched/sheared cases per variant verify symmetry, PSD, diagonal/action agreement and unchanged force. Each mixed full9×9 action matches the independently selected normal/tangent projections of the old/new reference actions; max absolute discrepancies5.61e-7 and7.41e-7. Source hashes and checks are saved. The204-frame replays use20×5+RF,dt1/120,DAT4; serialized model fields, initialq, controls anddt match the retained reference bitwise.

| Normal block | Tangent-plane block | Peak principal stretch | MaxP99 stretch | Max rest area above10% extension |
| --- | --- | ---: | ---: | ---: |
| old | old |1.444644 |1.174377 |3.88057% |
| new | new |2.024006 |1.428441 |13.62308% |
| new | old |2.458491 |1.295255 |8.19942% |
| old | new |1.419774 |1.167089 |3.75274% |

Both mixed runs retain bilateral loaded contact throughout frames156–204 with grip patch above245mm and joint anchor residual below1mm. These grasp checks alone do not establish acceptable shape: new-normal/old-tangent remains severely stretched. Old-normal/new-tangent restores the historical deformation envelope while retaining the tangential cross-column correction. This isolates normal-curvature removal as the relevant intervention for this historical fixed-budget grasp, rather than inferring it from the earlier combined source difference. The original pre-contact energy regression is being replayed before considering production adoption.

#### Rollback candidate rejected by the original failure

`replay_membrane_precontact.py` replays the saved original121-vertex scene from rest for25frames, preserving its20×10+RF budget,dt1/120,model arrays and recorded joint controls. Old-normal/new-tangent gives frame15 membrane energy1.26651986e-4J and maximum over25frames1.98620809e-4J, versus initial cloth gravitational energy3.92400018e-6J. Frame15 maximum height1.93696mm from initial1mm. Thus restoring old normal curvature also restores the known pre-contact abnormal-energy behavior; keeping the tangential correction does not prevent it. This does not identify the detailed energy-injection mechanism and is not a reason to change parameters.

`check_membrane_repair_evidence.py` locks both checks together: identical model/control/initial state/dt,204-frame bilateral grasp, principal maximum/P99 within1% of the historical reference and deformed-area fraction no more than.001 above it, plus original pre-contact membrane energy not exceeding initial gravitational energy. Shape tolerances are regression envelopes, not physical admissibility limits; the energy gate rejects the known failure and does not prove all dynamics correct. Running it on old-normal/new-tangent exits1 intentionally: all grasp/input/shape checks pass, pre-contact energy fails. `repair-gates.json` records the rejection. Ruff checks and formatting pass for all four diagnostic scripts.

The reproducible old-shape reference and mixed candidate are retained with source hashes and exact inputs, but neither is presented as a universally repaired solver. No production source, material, budget or default has changed. A safe production repair is still unfinished; the identified normal-curvature tradeoff must not be hidden by reverting the global default or choosing only the successful grasp metric.

### PSD legitimacy versus observed energy growth (2026-10-06)

User asks why the energy is called abnormal when SPD projection is standard and Newton uses it. This is a clarification/audit, not authorization for another solver change.

- [x] Verify Newton's actual membrane rule: `/home/harper/Apps/newton/newton/_src/solvers/vbd/particle_vbd_kernels.py:577` and installed package counterpart at `/home/harper/miniconda3/lib/python3.11/site-packages/newton/_src/solvers/vbd/particle_vbd_kernels.py:940` both use `s_clamp=max(0,s)`, the same old local-block formula. The checkout's uncommitted diff does not modify that membrane section. This verifies these local versions, not an unexamined upstream release.
- [x] Separate a valid positive-definite approximate solver matrix from physical energy accounting. Nonzero rest-normal curvature alone does not make a quasi-Newton approximation invalid. Changing it does not change the force law. The earlier material-bug framing conflated derivative exactness with the legitimacy of a solver approximation.

The observed membrane energy126.7µJ versus initial cloth gravitational energy3.924µJ is a physical-energy warning under the assumption that no external contact/drive work supplied the difference. The saved model is initially flat at1mm, at rest, above the.5mm contact radius, with zero rest bending angles. Original-run diagnostics reported no finger loads for25frames. For the mixed candidate, saved accepted geometry remains at least4.40986mm from all rigid AABBs through frame25 (10.7069mm atframe15). However accepted geometry alone does not exclude transient trial contact work in this dual-state scheme; the mixed run did not record all outer contact work or a complete energy balance. Therefore its energy gate is a conservative regression alarm, not a complete proof of energy-source attribution and not a proof that the old PSD approximation is mathematically wrong. The joint gate's failed energy label must not be interpreted as such a proof. No further production changes.

### Compare MotoSim/IPC PSD and visible pre-contact motion (2026-10-06)

User requests: (1) inspect MotoSim and libipc PSD and determine whether their method could avoid this problem; (2) determine whether the measured energy growth actually corresponds to visibly abnormal motion. Evidence collection and isolated diagnostic comparisons only; no production adoption.

- [x] Read the actual MotoSim projection paths and IPC Toolkit projection implementation, distinguish material law and projection domain; compare their matrices on the same stable-NH states where applicable.
- [x] Quantify and render the saved first25frames at identical camera/physical scale; distinguish energy magnitude, shape displacement and velocity, and avoid treating an energy alarm alone as visible failure.
- [x] Report what these comparisons do and do not establish about a repair, preserving current solver/material/budget.

Continue the existing membrane-tangent and attribution-experiment contracts and recorded block-isolation evidence. No new production path.

#### Projection implementations and matrix reference

MotoSim checkout HEAD6cf54f8 has the original shell geometric-stress2×2 eigenvalue clamp in `src/world/bulk.cu:260`; its strain/material term is retained. This is an orthotropic/StVK shell path, not the same stable-NH law. The working tree also contains untracked `include/motosim/math/shell_stable_neo_hookean.hpp` and `shell_psd.hpp`: stable-NH exact6×6 F-space Hessian followed by a double-precision Jacobi eigensolve and negative-eigenvalue clamp. These are local additions, not represented as committed/upstream standard behavior. The current AVBD branch requests Projected material curvature and explicitly does not use an Armijo merit in branch_trial; do not invent a line-search guarantee from its PSD choice.

IPC Toolkit `project_to_psd` in `src/ipc/utils/eigen_ext.tpp` performs an Eigen self-adjoint eigensolve on the supplied symmetric matrix. CLAMP maps negative eigenvalues to0; ABS reflects them to positive; NONE leaves it unchanged. `project_to_pd` is a separate epsilon-regularized utility. Verified the local reference checkout869e489 and official raw main source https://raw.githubusercontent.com/ipc-sim/ipc-toolkit/main/src/ipc/utils/eigen_ext.tpp . IPC Toolkit is a reusable collision library; this generic utility does not itself define our membrane law, projection domain or outer acceptance.

`tests/robot/membrane_psd_reference.cpp` calls the actual local MotoSim energy derivative and projection headers. `compare_membrane_psd_reference.py` compares their output against an independent NumPy evaluation of IPC's CLAMP/ABS formula (not a run of IPC's runtime) and the existing GPU64-case matrix dumps. MotoSim versus spectral CLAMP maxabs9.24e-14. Current versus full-PSD normal-block maxabs7.41e-7; full-matrix relative difference reaches31.47% in these synthetic compressed/stretched/sheared cases, entirely consistent with different tangent-plane approximation. Rest-normal norm of fullPSD is3.59e-7 on rotated FP32 inputs versus old3.1623 atmu2; exact rest limit iszero. Full CLAMP therefore does not restore the old normal stiffness. This alone does not prove a full-PSD trajectory will improve or worsen grasp.

The IPC ABS option motivates one isolated normal-only ABS replay with current tangent-plane approximation. GPU64 cases verify unchanged forces, symmetry/PSD/diagonal agreement and an independent full-Hessian ABS normal-block oracle while preserving the current tangential block. This is explicitly not full-matrix IPC ABS. Source, matrices and oracle errors are under `membrane-split/abs-normal-new-tangent*`; full grasp and pre-contact replay pending.

#### Visible early motion, not energy alone

`visualize_membrane_precontact.py` reads the three existing first25-frame trajectories: original old/old, isolated old-normal/new-tangent, corrected new/new. Same camera, SI scale,50×50mm121-vertex cloth, no vertical exaggeration. `visual/comparison.mp4` contains real-time repeats and a labeled8× slow replay; frames15/25 and `motion.png/json` retain measurements. Directly inspected both rendered frames and curves.

| Implementation | Max spatial height range over25frames | Max mass-weighted height RMS aboutCOM | Max principal extension | Max membrane energy aboveinitial |
| --- | ---: | ---: | ---: | ---: |
| old normal/old tangent |6.06455mm |1.60764mm |.273812% |717.441µJ |
| old normal/new tangent |1.63385mm |.31660mm |.142408% |198.621µJ |
| new normal/new tangent |.14484mm |.02369mm |.017718% |.166146µJ |

Original old/old has visible whole-cloth elevation/warping byframe25. The mixed rollback candidate exhibits smaller visible ripples/uneven elevation, not the severe tensile extension of the separate5625-vertex grasp regression. Its frame25 heights are.519..2.122mm, versus original.525..6.590mm and corrected.479.. .588mm. The very stiff material stores measurable energy under tiny strains; a large energy-to-initial-gravity ratio is not a quantitative measure of visual severity. The prior inference that the mixed candidate's energy warning alone established a severe visual failure was too strong. Neither screenshots nor this energy ratio resolve the complete trial/contact-work balance.

#### Normal-only ABS outcome

The isolated normal-ABS/current-tangent version completes204frames20×5+RF with original saved inputs andDAT4, retains bilateral hold (minimum hold patch245.564mm), but maximum principal stretch1.742111, maxP99 1.316522 and rest area above10% extension8.86596%. This is improved relative to current CLAMP normal1.024006 maximum extension, yet worse than old-normal/new-tangent.419774 extension and the historical baseline.444644. No claim is made about full-matrix IPC ABS: only the two normal eigenvalues were reflected, and the independent oracle error is1.01e-6.

Original121-vertex25-frame pre-contact replay at its unchanged20×10+RF gives frame15 membrane energy5.87897e-13J, maximum4.28555e-8J (.0428555µJ), and frame15 uniform height.5mm. `repair-gates.json` verifies identical input fields/controls/initialq/dt; bilateral grasp and early energy guard pass, all historical shape-envelope checks fail. The guard's exit1 is expected evidence, not a harness failure. Therefore no tested projection variant yet satisfies both baseline shape and the early energy alarm. Complete energy accounting remains unresolved, and the visual evidence does not justify equating the mixed candidate's modest ripples with severe deformation. No production changes, no parameter changes, no commit. All new Python diagnostics pass Ruff; the C++ reference compiles and runs against the actual local MotoSim headers.

### libuipc identification and PSD inspection (2026-10-06)

User: “看看libcipc这个”. Exact name search found no matching physics library; spiriMirror/libuipc (Unified IPC/Stiff-GIPC) is the relevant likely referent. Asked a concise asynchronous identification question while beginning read-only source inspection; the user subsequently confirmed “libuipc”.

- [x] Confirm the intended project and inspect actual cloth/material PSD plus update acceptance, not IPC Toolkit's generic helper.
- [x] Explain differences relevant to the current membrane curvature/grasp regression; no production implementation or parameter changes.


Read-only upstream checkout: `spiriMirror/libuipc`, commit `9c748a759bb9952a7aeedd59076a70591dc61d6c`, `/tmp/vertex-libuipc-reference` (clean). Findings:

- `utils/make_spd.h:8–18` computes full EVD and clamps negative eigenvalues to zero. Despite its name this is PSD, with neither ABS nor a positive eigenvalue floor.
- `finite_element/constitutions/neo_hookean_shell_2d.cu:106–121` keeps the material gradient and projects the complete triangle vertex-space 9×9 Hessian before assembly. Its documented energy is log-J Neo-Hookean, integrated with area times full thickness 2r. This differs from our stable-NH area penalty as well as our split tangent approximation. Projection after the vertex map is not generally equivalent to projecting the 6×6 deformation-gradient Hessian before a nonorthogonal congruence.
- `strain_limiting_baraff_witkin_shell_2d.h:182–268` instead constructs separate analytic PSD stretch/shear 6×6 contributions, mapped to vertices by its kernel. Its energy includes an extension-only cubic stiffening term alongside quadratic stretch and shear; this is a different material, not a generic PSD replacement or a hard strain bound.
- `engine/advance_ipc.cu:380–454` combines feasible-step/CCD filtering with backtracking against the incremental objective. It has a converged-step exception and iteration-limit handling; do not assert unconditional energy monotonicity. `advance_al.cu:360–450` also backtracks, restores the start after rejection, and does not update multipliers/reference after a backtracked unconverged step. `al_progress.h` accepts finite E <= E0 + 1e-12 or an already-converged Newton step.

Interpretation: libuipc does not establish that PSD itself injects physical energy or that any PSD replacement will fix our fixed-budget grasp. A controlled comparison must hold the material gradient and all simulation inputs fixed while changing the complete element-Hessian projection. Changing to its log-J/Baraff–Witkin material is a separate experiment. No libuipc runtime benchmark or end-to-end grasp validation performed; no production change or commit.

### Franka fold with old normal / new tangent (2026-10-06)

User explicitly requests running the old-normal/new-tangent combination now and showing Franka folding the cloth. Follow-up: use the previous independent-finger cloth material, reducing stiffness; keep Franka fingers.

- [ ] Run an isolated copy of current source with only the previously verified old normal block restored; preserve corrected tangent,20×5+RF,dt1/120.
- [ ] Use the saved independent-finger material with membrane and bending stiffness each halved; retain its density, Poisson ratio and material damping times. Keep contact damping disabled.
- [ ] Extend the dynamic Franka joint-reference sequence to grasp, fold, release and withdraw, without cloth attachments or prescribed dynamic poses.
- [ ] Render the actual accepted full trajectory and inspect fold/strain/release outcomes. Report any failure honestly.

This is a requested demonstration with the selected approximation, not closure of the pending material-energy regression.

Fold evidence: `results/franka-fold-old-normal/source/src` copies the current source with only the normal block substituted. Its coefficient macro equals the previously tested old-normal/new-tangent macro exactly after removing comments; every other Python source is byte-identical to current source. No production solver change. Config `configs/franka/fold-cloth.json` reproduces all saved model arrays exactly: surface modulus200N/m, nu≈.25, areal mass.16kg/m², bending3.55555e-5N·m, membrane damping time6.66667e-7s and bending damping time5e-6s, preserving the saved finger fixture's times and halving stiffness. This bending is50× the previous flexible Franka material, not the prior1% variant.

Both full600-step runs completed at20×5+RF,dt1/120, with dynamic Franka and no cloth attachments. First compile/graph preparation took minutes; stepping plus diagnostics took11.1/11.2s, not a kernel-only timing. First arc radius.244m/release clearance4mm yields peak stretch1.33174, final corner gap53.80mm and reflected half-pair median83.08mm. One trajectory-only revision lowers the arc to80% height and releases20mm above the original grasp height, reducing release interference; `release-clearance` peak stretch1.23507, final max stretch1.03512/P99 1.02214, reflected pair median46.98mm/P90 69.00mm, corner gap61.13mm, final cloth max height34.69mm and final speedRMS.02718m/s. Minimum cloth height stays positive (.00284mm across trajectory). No material/budget changes between runs.

Direct frame inspection confirms a visible diagonal fold and withdrawal, with persistent ridge and layer misalignment. Full neat folding remains open; report retains `passed=false`, `released_fold=true`, `aligned_fold=false`. Video is actual accepted state at physical playback speed with full-arm/detail views, no geometry exaggeration. Render-only C++ rasterization under `/tmp` matches the existing NumPy renderer pixel-for-pixel on the independent comparison; no simulation changes. Gallery updated at `http://127.0.0.1:8787/franka-fold/index.html`. No commit.

- [x] Selected normal/tangent rule and half-stiffness double-finger material verified.
- [x] Full physical grasp/fold/release/withdraw trajectory and video produced.
- [ ] Neatly aligned final fold: not achieved; retain visible misalignment/ridge as unresolved.

### Fold material and visible separation audit (2026-10-06)

User asks whether cloth inputs are correct and why rendering looks separated.
- [ ] Recheck effective membrane, bending, damping, mass and mesh against the saved independent-finger fixture.
- [ ] Separate actual layer clearance from corresponding-point misalignment and flat-shaded rendering artifacts; no solver/material change authorized by this question.

Audit result: material values are correctly halved versus the saved independent-finger model: mu160→80N/m, lambda106.6667→53.3333N/m, plate bending7.11111e-5→3.55555e-5N·m; mass21.904g and material damping times unchanged. Bending extraction/comparison applies only to interior hinges; boundary storage is not a physical hinge. However the Franka demo retains41×41 vertices/9.25mm spacing versus saved75×75/5mm, and contact radius/margin.5/1mm versus.25/.5mm. Thus it is a material match, not an identical discretization/contact setup. The half-stiffness saved-finger bending is50× the earlier flexible Franka example's7.11111e-7N·m; this is a material choice difference, not evidence by itself that it causes the ridge.

`tests/robot/audit_fold_separation.py` measures vertical intersection with the opposite rest-material half, excluding a10mm rest diagonal band. Of780 moving-half samples,504 overlap the other half inXY. Signed final vertical gaps: min.4983mm, median.5421mm, P75.5816mm, P90 7.8094mm, max20.7693mm;16.27% exceed2mm,8.53% exceed10mm. These are vertex-sampled vertical gaps, not area-weighted distances or an exhaustive penetration test. The previous46.98mm corresponding-point error measures material misalignment, NOT layer clearance. Section figure shows a real raised ridge while most overlap is near the.5mm contact scale. Root cause of this ridge (motion/bending/finite-budget effects) remains open; no causal attribution to PSD or DAT from this diagnostic alone.

Cloth topology has one connected component,160boundary edges and no nonmanifold edges; renderer uses accepted shared-vertex triangles, no mesh extrusion or geometry displacement. Per-face constant normal shading highlights the coarse mesh facets. Figure `release-clearance/separation-audit/actual-layer-gap.png` plots actual vertical gaps and an unexaggerated geometric section. Ruff passed. No solver, material or production-rendering changes.
- [x] Effective inputs and geometric/visual separation checked.
- [ ] Physical/numerical cause of the raised ridge remains unresolved.

### Mesh sensitivity of fixed cloth parameters (2026-10-06)

User requests making the configuration as insensitive as possible to mesh vertex count for fixed material parameters.
- [ ] Audit continuum-to-discrete mass, membrane, hinge and dissipation scaling under refinement, with unchanged physical geometry and input values.
- [ ] Expose one fixed fold configuration whose resolution is independent of physical contact/material/control settings; no per-grid retuning.
- [ ] Validate multiple mesh resolutions and distinguish discretization error from finite-budget/contact effects. Do not promise exact mesh independence or claim material API alone makes contact dynamics independent.

Refinement results: added `tests/check_cloth_refinement.py` and resolution-only `--grid` to `examples/franka_fold.py`; no solver or material coefficient changes. Updated shell API/fold contracts before the interface change. Independent physical mass and affine-energy oracles, plus the native hinge cylindrical boundary-factor identity pass. Existing7 material API tests and Ruff pass.

21/41/75 grids: total mass21.9039997/21.9039997/21.9039999g; homogeneous membrane energy.133514030/.133514030/.133514010J; metric dissipation2.9205335e-8W for all. Axis-cylinder bending20.8088/21.3564/21.6080microJ; continuum reference21.9040microJ.41→75 difference: mass~1e-8 relative, membrane1.44e-7, metric dissipation4.60e-8, axis bending1.164%, diagonal bending.390%. Rotating cylinder45degrees instead gives32.2994/32.5799/32.7073microJ: persistent triangulation/orientation bias, not an isotropic continuum convergence claim. No ad-hoc boundary renormalization added.

A frozen new-contact plane probe with zero multiplier/prior depth, identical.1mm current penetration and k0=1600N/m at every vertex gives aggregate70.56/268.96/900N for21/41/75 grids. This analytically evaluates the current per-vertex AL initial response; it is NOT the support force in the simulated fold. Source: plane_force uses fn=max(0,lambda_n+kn*eff), and contact slots start each row at the same Settings[7]. Area-based contact quadrature plus consistently weighted penalty increments/history/friction would be needed for a mesh-stable finite-budget contact response; simply dividing by vertex count/candidate count is not a valid general surface-contact discretization. Full AL convergence can remove penalty sensitivity in an ideal fixed-constraint solve, but that is not the fixed20×5 regime.

- [x] Material scaling and input separation audited; fixed-input refinement regression implemented.
- [x] Grid selection exposed independently of physical inputs.
- [ ] Complete contact quadrature, controlled residual accuracy and multi-resolution dynamic-fold verification remain open. No claim of completed full-scene mesh independence. No commit.

### Area-weighted contact implementation (2026-10-06)

User accepts the contact-integration design and requests implementation.20×5,RF,dt and material are fixed; no extra iterations or early-stop implementation.
- [ ] Add explicit opt-in fixed physical reference area and rest-area quadrature for cloth contact, preserving legacy scenes when disabled.
- [ ] Partition each soft vertex's rest area among live rows against the same opposing connected surface and same local side; treat opposite sides separately. Soft-soft uses symmetric half weighting, soft-rigid uses only the cloth side. Plane uses direct lumped area.
- [ ] Preserve pressure-equivalent AL state, beta, warmstart and friction; scale the assembled force AND Hessian consistently. Export diagnostics in physical force units.
- [ ] Verify CPU/GPU area conservation, duplicate invariance, side separation, unit conversion, and fixed-budget multi-resolution scenarios. Profile new work; record limitations of the discrete partition.


Implementation evidence: added opt-in `ContactSettings.reference_area`; zero retains legacy scheduling. Model unit conversion scales this area quadratically. Rest shell area and connected-component identities are constructed after storage ordering. Mesh response integration runs after fresh response assembly and before local assembly; plane force and Hessian use the same factor. Snapshot diagnostics convert pressure-equivalent histories to physical integrated units. Shell+rigid dual-state PCG only; no DAT, RF, material or iteration-budget change.

Review caught and corrected a staging bug before accepting scenario results: slot `Control[:,1]` is the previous outer extent until finish, whereas refreshed `Counts[:,1]` defines current rows. The area kernel now uses the current counts, consistently with native response assembly. Runs in `grid41-stale-count` and `grid75-stale-count` are superseded invalid implementation evidence, not physics comparisons. Current valid outputs are `grid41` and `grid75`. A separate first initialization abort/retry was a compilation setup failure, not a trajectory failure.

Tests: `tests/check_contact_area.py` passes reference-area conservation across5/11/21 grids, metre/centimetre scaling, independent CPU/GPU row partition, exact-duplicate invariance, opposite surfaces/sides, soft-soft symmetry, sparse/reordered live slots and all5 response coefficients. Actual native plane-force macro including nonzero multiplier produces68N at both2x2 and5x5 for equal area/penetration; its Hessian scales consistently. Existing material API7 tests, refinement tests, and moving-plane eager/capture regression pass. No extra outer/PCG iterations.


Valid full-scenario evidence (all600steps,20×5+RF,dt1/120, fixed material/reference_area25e-6m² and robot control):

| measure | legacy41 | legacy75 | area41 | area75 |
| --- | --- | --- | --- | --- |
| peak principal stretch ratio |1.23507|1.64115|1.25897|1.40616|
| final P99 stretch ratio |1.02214|1.08267|1.02986|1.02454|
| final maximum height mm |34.689|18.819|23.230|24.878|

`tests/robot/compare_fold_refinement.py` compares coarse vertices against fine positions interpolated inside the actual reference triangles, with reference-area weights and no rigid alignment. Legacy41→75 final/mean/max trajectory material-position RMS14.855/8.703/18.162mm; area41→75 gives27.182/17.548/33.934mm. Thus the dynamic mesh-sensitivity objective FAILED, despite more similar heights and improved fine-grid stretch. No causal claim is established about the remaining difference. Native legacy41 rerun reproduces prior accepted baseline peak/final stretch and height. Area mode stays opt-in, example/default config stays legacy. This is not accepted as a mesh-independent production replacement.

Nsight `area41.nsys-rep`:50 replayed area kernels on final real41-grid graph with771current mesh rows. Median175.067us, mean215.077us (max1.066ms startup/outlier);20×median3.501ms is only an estimate for20 identical contact graphs, not whole-frame timing or all-scene overhead. No per-PCG work; new partition still traverses repeated incident rows and needs optimization before adoption. Whole simulation wall times include diagnostics and compilation/cache conditions and are not used as solver timing claims.

Artifacts: `results/franka-contact-area/comparison.json`, `refinement.png`, four600-step trajectories/videos and `index.html`; served at `http://127.0.0.1:8787/contact-area/index.html`. The area41/75 mid-fold and final accepted frames show held cloth followed by released fold with a residual ridge. No claim of aligned final folding; reports remain passed=false. Preliminary stale-count runs are explicitly marked invalid_for_comparison. Final Ruff and all contact-area regressions pass, including the response-before-weighting call-order regression.

- [x] Explicit area setting, rest quadrature and disabled-path preservation implemented.
- [x] Deterministic same-surface/side partition and force/Hessian/diagnostic consistency verified against independent oracles.
- [x] Fixed-budget41/75 area-on/off600-step comparison, videos and Nsight stage profile completed.
- [ ] Dynamic mesh insensitivity: NOT achieved; material-position trajectory discrepancy worsened.
- [ ] New area-stage cost:0.175ms median/outer in measured41-grid final state; not accepted as negligible overhead.

No commit; no increase in20×5 or other material/physical parameters. These unresolved objectives remain open.

### Explain contact-area refinement discrepancy (2026-10-06)

User asks to explain the measured difference, not change the solver.
- [ ] Locate the first growing discrepancy in the saved 600-step trajectories.
- [ ] Separate material-position differences into translation and centered variation, and check hand motion/grasp-region differences at identical material samples.
- [ ] Explain what area conservation does and does not establish; distinguish measured effects from unverified causes. No parameter or solver change.

Decomposition verified using the same material-space interpolation as the original RMS. First area-mode RMS>1mm at frame155 (1.292s), >5mm at167, >10mm at176; closure finishes1.2s, preload ends1.5s, fold starts1.5s, release3.5s. Thus the difference begins during preload, not at release. At1.0s both modes have only0.04mm cross-grid RMS. Area mode at1.5/2.5/5.0s has12.17/33.80/27.18mm; legacy6.64/6.69/14.85mm.

Final area-mode delta: horizontal RMS26.787mm, vertical4.615mm, material-area centroid shift20.539mm, centered RMS17.804mm. The exact identity RMS²=centroid_shift²+centered_RMS² holds; quantities are not additive. Legacy final horizontal14.078mm, vertical4.742mm, centroid9.229mm, centered11.640mm.97.12% of area-mode squared position discrepancy is horizontal. Centered variation can include rotation, fold shape and redistribution, not solely elastic strain. At2.5s area-mode centroid shift30.97mm dominates its33.80mm RMS, while hand translation differs0.18mm and the originally grasped material patch relative to hand differs2.40mm. These are geometry observations, not measured slip/contact-force attribution. No claim of a uniquely established ground-friction or finger-contact cause.

Mechanism audit: the implemented mesh measure partitions a vertex's lumped area among retained contact rows, including zero-force rows. Area conservation establishes sum(A_e), but force is sum(A_e*p_e*n_e) and histories/active sets differ. A one-loaded/one-unloaded equal-participation pair can redistribute a fixed area from the loaded row to an unloaded row and reduce integrated force, despite conserving area. This is an algebraic limitation of this partition, not proof that this exact event dominates these saved runs. Different mesh contact sampling and fixed-budget histories are not normalized by area conservation alone. Saved trajectories lack per-contact force/area histories, so a causal split between plane friction, finger contacts, self-contact and incomplete nonlinear solve remains open. No solver changes or parameter tuning made for this explanation.

- [x] Timing and geometric decomposition completed; test helper extended and Ruff passes.
- [x] Conservation limitation and limits of causal evidence recorded.
- [ ] Dominant force-level cause is not established from saved positions; retain as unresolved rather than asserting friction failure.

### Commit checkpoint (2026-10-06)

User explicitly requests committing the current accumulated work. Area weighting remains opt-in and defaults to zero; dynamic refinement limitations and measured overhead remain open. This checkpoint also includes the preceding Franka examples/assets, shell material API, shared renderer, plane-aware initialization and diagnostic evidence. Generated videos, trajectories and profiling artifacts remain ignored under results/.

Pre-commit verification: all45 changed/new Python files compile and pass Ruff; material API7 tests pass; static cloth refinement oracle passes; GPU contact-area force/Hessian, sparse-slot partition and stage-order regressions pass; git diff --check passes. No additional scenario or performance claims are made by this checkpoint.

### Second consecutive Franka fold (2026-10-06)

User requests one additional fold.
- [ ] Extend the existing first-fold demo with a second grasp/fold/release from its accepted settled state.
- [ ] Keep20×5+RF,dt1/120, current material, default area weighting off and the selected isolated old-normal/new-tangent source.
- [ ] Use joint references only; no cloth attachments/position edits. Choose the regrasp point from actual cloth geometry.
- [ ] Run from frame0, inspect both grasps and released final geometry, publish the actual video and report failures accurately.

Second fold result: `examples/franka_fold.py --folds 2` defaults to1260steps/10.5s. At frame600 it reads current accepted material patches near the remaining two corners, plans raised transit5.0–5.6s, descent5.6–6.2s, closure6.2–6.7s, preload to7.0s, second fold7–9s, release9–9.3s and withdrawal9.3–9.8s. Initial pose and material are unchanged; controls only. Patch availability is explicitly checked. Selected source[.579377,-.147604,.008740]m, receiving[.250592,.192123,.000929]m; second IK max residual1.80e-9. Source remains the previously selected isolated old-normal/new-tangent implementation, area setting0.

Full run `results/franka-double-fold/run1` completed1260steps without solver error. Accepted cloth vertices for frames0–600 are bitwise identical to `franka-contact-area/grid41-legacy`. Second moving patch displacement460.67mm; final separation from receiving material patch47.73mm. XY convex-hull area after first fold.0772256m², final.0464965m² (this is hull area, not exact contact footprint). Peak principal stretch1.52954 during second fold; final maximum1.10765 andP991.06605. Final highest cloth point26.064mm. Thus physical transport/release completed, but fold alignment and stretch quality remain imperfect; no neat-fold claim. Reports retain passed=false and distinguish completed_folds=2 from aligned_fold=false.

Actual frame960 shows the cloth held during the second lift; final1260 shows the released smaller fold. Rendered1260-step video at physical playback speed using existing render acceleration, no geometry editing. Page `http://127.0.0.1:8787/franka-double-fold/index.html` includes full video, jumps to second grasp/fold and numerical limitations. Solver budgets, friction/material coefficients, RF and DAT are unchanged. Ruff and diff whitespace checks pass. No commit requested for this extension.
- [x] Additional physical grasp/fold/release implemented and run from frame0.
- [x] Fixed solver/material settings and exact first-fold preservation verified.
- [x] Accepted-state video, second-lift/final visual inspection and quantitative limitations published.

### Library PSD comparison, 2026-10-07
User clarifies the requested candidates are libuipc/MotoSim/IPC Toolkit. The earlier generic seven-rule generator was out of scope and failed during preparation; its partial outputs are archived as invalid and must not be used as evidence.
- [x] Verify the three actual implementations and source provenance; MotoSim current NH path is6x6 F-space CLAMP, libuipc is9x9 X-space CLAMP, IPC offers CLAMP/ABS on supplied matrices.
- [x] Verify unchanged force and projected matrix/action on common inputs.
- [x] Run fixed-budget full grasp and original early-contact diagnostic.
- [x] Measure warmed GPU runtime/Nsight costs and select the best supported quality/time tradeoff.

MotoSim current contract avbd.md:162–167 and newton-vbd-corner-experiment.md:14,26–37 explicitly adopt the local NH projection; its untracked status alone does not make it an unused experiment. The older committed StVK stress2x2 path is not used as the requested NH comparison.

Source checks and numerical gates completed for MotoSim current NH, libuipc9x9 and IPC ABS adapters. Native FP64 CPU calls to libuipc make_spd and IPC project_to_psd(CLAMP) agree exactly on48 matrices, including three nonorthogonal rest mappings; both match independent NumPy spectral decomposition. GPU force, finite-difference Hessian, PSD/symmetry, translation modes and diagonal/action checks pass. Relative matrix errors: MotoSim3.919e-7, libuipc4.387e-7, IPC ABS3.520e-7. Isolated FP32 invariant-block evaluation of the SAME MotoSim6x6 rule also passes (3.022e-7); it is an optimized implementation, not an additional PSD method. No production adoption.

Native MotoSim full204-frame20x5+RF run completed, bilateral grasp maintained; peak stretch3.662828 atframe107, maxP991.304777, max rest-area fraction above10% stretch9.87034%. This is not a shape-quality win. Native reference EVD is recomputed at each vertex action in this adapter, so its event timing is implementation cost, not a lower bound for the projection rule. Other library trajectories, matching-state/Nsight timings, early-contact and optimized MotoSim trajectory remain pending. Initial native Nsight compilation run was interrupted before any trajectory/report; its output is archived as interrupted-profile-setup, not used as evidence.

All three optimized method adapters now pass the48-case FP64 oracle: MotoSim principal-stretch correction3.022e-7; libuipc orthogonal4+2 reduction1.427e-6; IPC ABS4+2 reduction1.438e-6 maximum relative matrix error. Native libuipc full-trajectory preparation was interrupted during repeated compilation, before frame output; it is NOT a runtime measurement or failed-physics result. Use source functions as numerical references and complete the fixed-input trajectories with their verified FP32 equivalents. No native IPC end-to-end claim is made.

Optimized MotoSim completed204 frames, grasp maintained. Peak stretch4.109623, maxP991.338142, maxarea>10%9.55077%; Nsight frame60 graph span28.585185ms, kernel sum28.503581ms,1891 kernels. Native/FP32-equivalent trajectories differ despite small matrix error; no bitwise equivalence claim. The original native code was a slow repeated-EVD reference adapter, not a lower-bound timing.

Optimized libuipc completed204 frames, grasp maintained. Peak1.714214, maxP991.352211, maxarea>10%11.34039%; Nsight frame60 graph span49.599613ms, kernel sum49.380789ms,1891 kernels. Thus lower peak stretch than MotoSim but not uniformly better area/P99 or faster. Early-contact/IPC ABS/full baseline/matching-state comparisons remain open.

Profiling workflow now warms the complete graph outside Nsight before capture. The earlier libuipc native and reduced profile-first preparations were interrupted before dynamics output; both retained as interrupted-profile-setup, excluded from correctness and timing. Native function oracles remain passed. Warmup frames are not grasp tests and have no warmed timing samples.

The full X-space spectral projection also admits an analytic rank-one reduction: after removing translations, its tangent base has two double eigenvalues; the area rank-one term changes one direction from each eigenspace, leaving only a2x2 projected update plus the2x2 normal block. Independent FP64 random reference over2000 attempted geometries (excluding near-singular rest maps) agrees with full EVD to1.044e-14 relative error. GPU48-case checks against the actual9x9 library functions pass at3.645e-7 for CLAMP and3.820e-7 for ABS. This is an equivalent projection implementation, not another physical method. Degenerate/tiny-J behavior retains the experimental clamped-area extension; no universal degenerate-domain or production adoption claim.

Both analytic implementations completed204 frames20x5+RF and held the grasp. CLAMP peak2.982671/P991.308306/area>10%9.45946%, Nsight frame60 span28.518189ms; ABS peak1.835689/P991.298913/area>10%11.21256%, span22.401783ms. The earlier4+2 EVD implementation yields CLAMP peak1.714214 and ABS peak2.215775. These materially different fixed-budget trajectories despite small matrix error demonstrate sensitivity to implementation precision; one favorable peak is not proof of robust superiority.

Original25-frame20x10 startup diagnostics completed for all five primary implementations. MotoSim/CLAMP/ABS centered height RMS maxima0.03903/0.04172/0.02589mm and membrane-energy maxima0.09921/0.15728/0.42894microjoules. These are physical quantity measurements, not an energy-balance proof. The matching-state material benchmark initially rejected noncontiguous NumPy input at the packed ABI boundary before kernel execution; corrected by explicit contiguous input packing. No failed timing sample is accepted. Fresh source generation passes syntax checks and has identical active AST for the optimized projection helpers; unused reference-helper allocation cleanup has no executed effect. Ruff and diff whitespace checks pass.

Final suite completed. `results/library-psd-comparison/comparison.json` verifies identical model arrays, initial positions, controls and dt; `measured-source-manifest.json` hashes every measured Python source. Full grasp has5625cloth/6149total vertices and10952triangles. `report.md` and `comparison.png` contain results and measurement scope. No video rerender or production PSD change.

| primary implementation | full-grasp peak / maxP99 | frame60 Nsight graph ms | fixed-input material Nsight microseconds |
| --- | --- | --- | --- |
| current analytic split |2.02401 /1.42844|24.63554|119.0465|
| old-normal/new-tangent |1.41977 /1.16709|23.77001|115.0654|
| MotoSim F-space CLAMP |4.10962 /1.33814|28.58519|119.1781|
| libuipc / IPC X-space CLAMP, analytic evaluation |2.98267 /1.30831|28.51819|126.7730|
| IPC X-space ABS, analytic evaluation |1.83569 /1.29891|22.40178|126.2097|

Material microbenchmark uses identical hashed inputs,10graph replays,3corner force/diagonal/inverse evaluations plus5matrix actions per corner, diagnostic writes included and damping excluded. It is not production PCG or assembly timing. Full-frame capture is one warmed frame60 per resulting trajectory. ABS is slightly more expensive than MotoSim on identical material inputs despite its faster measured full frame; do not attribute the full-frame difference solely to a faster projection. No portable speed guarantee or full-run Nsight average is claimed.

Selection: retain IPC ABS analytic as the preferred combined quality/time experimental candidate among the three library policies in this fixture. It is not uniformly best: X-CLAMP has lower area fraction above10% strain, the old-normal control has lower grasp stretch, and FP32-equivalent implementations produce materially different trajectories. Uniformly recomputed25-frame height RMS is0.362238mm for old-normal versus0.025887mm for ABS (all121cloth vertices); earlier commentary's0.317mm was from the prior historical summary and is superseded for this comparison. Current analytic control gives0.024203mm. Thus no blanket claim that ABS improves every metric. Peak1.836 stretch and broader physical-realism/robustness concerns remain unresolved. No production default adoption or commit.

### Commit checkpoint, 2026-10-07

User accepts retaining the current PSD and requests commit before studying nested AL/PCG iterations. Commit includes the accumulated MPM Lite/contact demos, dual-Franka sand-bag setup, two accepted review repairs, DAT publication changes and isolated library-PSD experiments. Production PSD is unchanged. All48 changed/untracked Python files pass AST parsing and Ruff; git diff --check passes. Earlier scenario results and unresolved physical-quality limitations remain as recorded; this checkpoint does not claim additional scenario validation.
