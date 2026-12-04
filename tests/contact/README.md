# 当前接触测试入口

## 生产入口

- `tests/check_solver_budgets.py` 验证生产预设、预算和 MPM 配置。
- `tests/contact/check_mesh_hybrid.py --output NEW` 验证两连杆与布料的网格绑定。该检查仅验证执行路径。
- Franka 冻结输入存放在 `tests/contact/fixtures/franka-combined-thickness`，不依赖历史构建目录。默认倾斜控制器和 `--verify-setup` 都使用 unit 坐标、布料 FB 偏置和 5×10 预算。

## Franka 常用回归

生产双折用 `.venv/bin/python tests/contact/run_franka_gpu.py --tilted-fold --output NEW`。双折、中央抓持和 `run_franka_gpu.setup` 的默认 hybrid 使用同一个绑定入口。预测与中间轮默认使用 maximal_jacobi，每个动态刚体一个比例，关节不等式参与配对消元。布点独立更新。中间轮随后执行点 DAT。Franka 仅末轮联合求解刚体和布点。G1 所用的全动态球体/胶囊树在单个 z=0 地面上，末轮按每个刚体七分量联合求解，关节仍受误差界约束。记录中的 `lp_objective` 表示目标，`lp_coordinates` 单独标明变量尺度。`--from-start-grasp jacobi-mm` 也进入同一个生产首抓入口。其他目标对照与 `--compare-grasp-slip` 单独用于诊断。

可选对照在上述倾斜控制器入口增加 `--joint-solver primal_simplex_jacobi`，对应 `SolverSettings.mesh_hybrid(comparison=SolverComparison(hybrid_joint_solver="primal_simplex_jacobi"))`。仅替换预测与中间轮的关节求解，点 DAT、末轮 LP 和默认最大坐标 Jacobi 不变。

- 第一抓从接近跑到抬升，使用倾斜控制器和 hybrid 毫米 DAT：`.venv/bin/python tests/contact/maximal_scalar/run.py --from-start-grasp jacobi-mm --output NEW`。
- 中央预褶抓持从张指跑到十秒保持：`.venv/bin/python tests/contact/check_center_hold_controller.py hessian replay NEW --hybrid-mm-hold`。加 `--hold-coarse64` 仅在保持段开启 64 模态。[验收与对照](../../docs/records/contact-vibration-handoff.md)

## 其他测试入口

`check_point_normal_dat.py` 核对逐点 DAT 的法向截断、切向保留、共同切向零空间、各接触法向位移和原标量 DAT 的一致性。加 `--sandwich-output NEW` 运行相同负载的布夹层对照。Franka 对照使用 `run_franka_gpu.py --replan-second-grasp`，实验组加 `--point-dat`。

## Authorized pure-cloth FBA comparison (2026-11-13)
`run_fba_cloth.py --backend prepare|vertex|fba --output NEW [--fixture INPUT] [--young E]`:
contact-free hanging cloth; identical mesh/mass/small-strain material parameters,
native5x10 versus upstreamFBA5PD. See `docs/contracts/fba-cloth-comparison-experiment.md`.
No production algorithm changes or Franka acceptance.
`--backend fba --primal` uses the recovered GPU primal RF10 in place of the
upstream global inverse, retaining all FBA local projections and five PD rounds.
Contract: `docs/contracts/fba-primal-isolation-experiment.md`.

只测试当前生产实现：默认法切 FB、force_decay=False；minmap 可显式选择。
未采用候选、旧Warp替代求解器、人工cap/刚度匹配/历史映射/力归零/速度替换及其启动开关已删除。
删除清单见 `docs/records/contact-test-cleanup-179.json`；旧结果保留为历史证据，不能执行其中的旧脚本。

## 生产自动回放

从仓库根目录使用 `.venv/bin/python`：

```sh
.venv/bin/python tests/contact/run_production_update.py --fb-production-batch --output results/contact-checks/NEW
```

8条刚体/布夹持轨迹，25%/80%拉力及刚体4倍压力；300帧、5 outer × 10 PCG、完整VT/EE。
5个场景与178已采用候选的冻结数据比较，3个 `disabled` 名称保留为兼容的重复控制；它们直接运行生产代码，不安装候选适配器。
记录模型、初始状态、设置及实际加载当前AOT。生产算法没有任何测试注入。
仅离线重建报告：同入口 `--fb-production-report --output COMPLETED`。
`--controlled-clamp-case` 只供批处理调用，校验batch计划与源码/AOT哈希。

## 生产组件

```sh
.venv/bin/python tests/check_fb_production.py --output build/checks/NEW
.venv/bin/python tests/check_fb_production.py --runtime --output build/checks/NEW-RUNTIME
.venv/bin/python tests/check_normal_complementarity.py
.venv/bin/python tests/check_shared_contact_response.py
.venv/bin/python tests/check_contact_work.py
```

243组冻结公式、默认/序列化、显式 minmap、历史运输、面积一致性和软体/6D/ABD网格及地面入口。
独立数学oracle在 `tests/fb_reference.py`，不依赖另一个求解器。
`--runtime`包含已修复的ABD解析球体对检测，并记录实际模型、初态、求解设置及加载AOT。
仿射几何组件另可运行：

```sh
.venv/bin/python tests/body/check_affine_pair_geometry.py build/checks/NEW-GEOMETRY
.venv/bin/python tests/body/check_affine_pair_runtime.py build/checks/NEW-RUNTIME
```

覆盖完整仿射球/胶囊的独立距离、支持点/运动界，以及双world的解析对、网格/软体、图捕获和reset。

## 原生场景

- `tests/contact/run_native.py --output results/contact-checks/NEW`：固定curved-split场景、当前原生算法双次重放。旧fixture缺物理厚度，当前加载会明确拒绝；须取得该fixture材料厚度并显式迁移后才能运行，不回退零厚度。
- 双折默认入口为 `tests/contact/maximal_scalar/run.py --output NEW`。使用倾斜位置控制器，每指预载 2 N，第 600 帧重规划第二折。中间轮用最大坐标关节 DAT 加点 DAT，末轮用毫米目标的完整 dual。
- `tests/contact/run_franka_gpu.py --output NEW [--first-grasp-only]`：恢复的原生生产Franka验证。冻结41×41模型与录制双折目标，输入SHA256检查；布料材料全厚度0.2mm固定对应碰撞半厚度0.1mm，迁移记录保留原始模型各数组及控制逐位一致；5×10、ABD、line search、joint DAT、8 passes、默认FB/no decay。默认1260帧，首抓前缀420帧；须先通过夹层。保存实际模型/初态/设置/当前AOT及完整轨迹，运行完成不等同物理验收。
- `tests/contact/run_franka_gpu.py --first-grasp-only --contact-trace --output NEW`：同原生首抓，仅在240–370帧排队GPU接触快照；离线核对与189原轨迹是否一致，不改变物理算法。
- `tests/contact/run_franka_gpu.py --replan-second-grasp --output NEW`：运行原双折任务。原生图完成前600帧，从当次布角重算后660帧关节目标，续跑同一图；用原材料点和原26.16mm片区直径检查两段搬运。输出实际控制、轨迹和运输结果。
- 双折入口可加 `--finger-preload-n N`，两指各增加 N 牛顿的闭合预载，轨迹保存逐帧双指法向载荷。见 `docs/contracts/franka-fold-preload.md`。
- 同入口可加 `--contact-trace --contact-trace-window BEGIN END`，只观测指定帧段两侧接触力与接受运动，不修改控制或物理。重放若分叉，按新轨迹独立分析，不嫁接到旧轨迹。
- 同入口 `--motion-only`：仅减少落盘字段，不保存逐outer的trial/anchor；q/poses/commands/linesearch及dt保留，采样与物理步进不变。
- `--contact-trace --ground-trace`：同一窗口加存布/地面的active、物理历史、柔度、深度与平面参数，只读核对吸力/摩擦；不改求解器。
- `tests/contact/run_franka_gpu.py --verify-setup`：只检查冻结输入及当前接口绑定，不步进。
- 离线视频：`.venv/bin/python scripts/render_scene.py NEW --detail 0.22 -0.16 0.15 0.4`。
- `tests/robot/check_franka.py`、`tests/robot/check_franka_prediction.py`及现有软体/刚体/地面组件测试保留。

`surface_suite.py`仅保留多接触面模型构造；`controlled_clamp.py`、`rigid_clamp.py`为生产夹持fixture。
`observation.py`、`support_observation.py`只在GPU流上排队观测，步进结束后导出。
`evidence.py`记录来源；`validation_report.py`只提供页面样式。辅助模块不作为独立实验入口。

只使用 `build/native/artifacts` 和 `build/native/pcg_artifacts`，每次用新输出目录。
不执行归档代码、不自动恢复旧AOT、不以完成运行代替物理验收。其他非接触单元测试不受此入口表限制。

## 专项诊断

- `run_fba_cloth.py --observe-primal`: read-only first-system capture for the
  upstream FBA control; `--primal` replaces only its global solve with recovered
  RF-PCG using the exact same PD matrix and local projection. See
  `docs/contracts/fba-primal-isolation-experiment.md`.
- `run_fba_cloth.py --backend fba --primal --bulk-low-modes 64`: isolated
  pre-PCG correction using the actual FBA bulk SPD low eigenvectors; zero disables.
  See `docs/contracts/fba-bulk-low-space-experiment.md`.

Hybrid DAT 的生产入口仅使用 CuTeDSL。`tests/robot/check_hybrid_port.py NEW 3 --dense` 检查两种目标权重，可加 `--final-ubt`。
历史 CUDA DAT 的源码及配套实验见提交 `a05f3da`。依赖旧库的离线诊断不属于生产入口。

`check_shared_simplex_capacity.py LIBRARY [--reference PREVIOUS_LIBRARY]` runs analytical acceptance-factor cases on the Franka buffers. It covers the supported limit of 768 consecutive pivots, 65,539 retained rows, and ties between disconnected constraints. Each run checks every output bit and the pivot count.
For a frozen spatial capacity failure, pass `--spatial-input capacity-input.npz` with the spatial library to replay the input and compare all rows and the objective with HiGHS. An optional previous spatial library checks the original capacity failure.

- 中央保持使用 `check_center_hold_controller.py hessian replay NEW`。默认采用录制的 314/kp4 指令、最大坐标 PCG 和毫米目标 hybrid DAT，持续十秒。可加 `--hold-coarse64` 开启布料低频修正。历史最小坐标 PCG 与 DAT 对照须显式指定 `--legacy-minimal`。

- `check_maximal_scalar_dat.py --output NEW` 从已保存的 G1 地面阻挡和 Franka 1135 原始输入离线重建单比例最大坐标 LP。只读取模型和状态，不启动仿真。见 `docs/contracts/maximal-scalar-dat-experiment.md`。
- `check_maximal_scalar_dat.py --g1-axis-reference|--franka-axis-slides|--franka-axis-reference|--franka-spatial-reference|--rotation-reference --output NEW` 在冻结输入上检查三分量 ABD、滑动副、多行 LP 或有符号转动修正。每次只选择一个对照。
- `check_maximal_scalar_dat.py --g1-live --output NEW` 将同一 FP64 参考 LP 接入 30 体 G1 实际地面跌落。Franka 的隔离 CUDA 实验使用 `maximal_scalar/run.py --output NEW [--control | --frozen FROZEN/franka.json]`，共享当前 AOT 与原搬运验收。
- `maximal_scalar/uniform_comparison.py --output NEW [--endpoint] [--g1 [--historical-floor]]` 为等权单比例入口。默认以当前已接受位置确定所有关节误差界。`--endpoint` 仅复现历史双端点对照。`maximal_scalar/sample.py --uniform --ref1135 --output NEW [--endpoint]` 对照相同原生预测与独立 LP。双端点 CUDA 试验库由 `cmake -S tests/contact/maximal_scalar -B build/checks/maximal-scalar-endpoint-native -DMAXIMAL_ENDPOINT_BOUND=ON` 配置。
- `maximal_scalar/endpoint_cause.py --output NEW` 从共同的第 88 帧状态分组切换关节上界，沿用等权 LP 和原控制器，仅诊断第一折。
- `maximal_scalar/initial_accept.py --mode native|defer|publish --output NEW [--inspect FRAME]` 测试双端点 LP 的帧初接受次序，检查模式从原生共同轨迹取同一输入。
- `maximal_scalar/grasp_onset.py --mode anchor|endpoint|defer --output NEW` 从同组已记录的闭指轨迹逐轮读取布边、手指试探及接受位移与接触载荷，检查观测后的提交与原始轨迹一致。
- `maximal_scalar/grasp_friction_window.py --mode anchor|endpoint|defer --output NEW` 在同一闭指状态短时关掉网格摩擦，保留桌面摩擦、法向接触和原 DAT，随后恢复并检验第一折。
  加 `--right-outer` 从第 113 帧已提交状态，仅改变第 114 帧所选 outer 的右指–布接触行摩擦系数，随后恢复原控制器至第一折结束。
- `maximal_scalar/base_z.py --output NEW [--single-frame]` 核对同输入的第 89 帧 LP，再保持原摩擦和控制运行第一折，仅切换固定基座关节 z 位置界或其生效阶段。

- `maximal_scalar/shared_scenes.py g1|sandwich --body-xyz --output NEW [--audit]` 在实验后端运行每体三个世界行比例。G1 的 `--common-matrix` 对照保留三个平移比例和共同的矩阵比例。单 world 正常图可用 `--time-frames` 记录到流完成的逐帧时间，排除轨迹读取。`sandwich --rotation-reference` 在同一 10 kg 夹层逐步发布允许有符号转动的 FP64 解。
- `maximal_scalar/shared_scenes.py g1 --g1-spatial-device --output NEW` 用实验 CMake 目标 `spatial_simplex` 在冻结 G1 输入上核对材料点坐标表示、FP64 稀疏接触行及 GPU 解。原始 FP64 行、HiGHS 和计时随结果保存。单次 GPU 求解时间不含主机装配。
- `maximal_scalar/shared_scenes.py g1|sandwich --rotation-reference angular|bounded-spin --output NEW` 运行完整 FP64 参考轨迹。夹层还支持 `translation`、`scalar`、`prefer-translation`。后一模式可附加 `--angular-pulse K` 仅在第 K 次接受开放转向，或用负数仅禁止那一次。夹层的 `--vertex-plane` 独立核对每个顶点的地面界。
- `maximal_scalar/shared_scenes.py g1|sandwich --output NEW [--audit]` 运行 G1 跌落或 10 kg 夹层的 GPU shared simplex，默认使用设备图。夹层为每个布点求解三个世界坐标比例，每个刚体一个比例。配置现有的 `build/checks/point-support` 并构建 `cartesian_simplex box_support` 两个 CMake 目标。审计模式逐次检查 GPU 解和独立 CPU 目标，夹层同时检查实际发布端点。原标量对照用 `scene_motion.py sandwich-control`。同入口的 `sandwich-cartesian-replay --frames 13` 保持旧标量轨迹，在第 12 帧各轮同输入上另解三分量 LP。
- 同入口的 `sandwich --warm-resident --worlds 8 --output NEW` 使用现有 `cartesian_warm_resident` 和 `box_support`，在独立 world 的整帧 CUDA 图中比较每个 world 的网格大小。默认测第 12 至 19 帧，`--stagger` 让相邻 world 相差三帧，`--full-trajectory` 从初态量到第 200 帧。计时外逐帧对照已有 10 kg 夹层独立审计轨迹。

- `maximal_scalar/scene_motion.py CASE --output NEW` 隔离已录制 G1 抬腿和夹层翘边，沿用 shared_scenes 的 GPU LP。

- `maximal_scalar/compare_acceptance.py --output NEW` 在前 14 帧落箱的同一输入上运行八轮与 shared DAT，两种接受量都记录，只提交 shared。

10 kg 平板夹层的接受端点摩擦写回实验使用现有 `maximal_scalar/scene_motion.py`。先用 `cmake -S tests/contact/maximal_scalar -B build/checks/mesh-accepted-tangent -DPython3_EXECUTABLE="$PWD/.venv/bin/python"` 配置，再用 `cmake --build build/checks/mesh-accepted-tangent --target mesh_history --parallel 2` 构建两项 CuTe AOT 到一个库。用 `sandwich-post-trial` 核对原试探力，`sandwich-commit-full` 在帧提交时按接受位置恢复合力，`sandwich-post-bound` 在每轮按接受位置限制切向力幅值。各入口沿用 `--output NEW`。实验限于本落箱模型，`sandwich-bound-audit` 导出第 12 帧逐行独立力对照，`sandwich-bound-timing` 交错测量完整两秒轨迹及同一起点的单帧。用 `sandwich-bound-profile` 在 Nsight Systems 的 cudaProfilerApi 模式分别记录原版与幅值限制版的第 97 至 100 帧。

自由 trial 的接触准入实验沿用 `maximal_scalar/scene_motion.py`。在仓库根目录用 `cmake -S tests/contact/maximal_scalar -B build/checks/trial-witness -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DTRIAL_INPUT_PATCH="$PWD/tests/contact/maximal_scalar/trial_witness.patch"` 配置，再运行 `cmake --build build/checks/trial-witness --target trial_crossing --parallel 2`。两项原生 CuTe AOT 共用一个实验库。使用 `sandwich-witness` 检查所有 outer、`sandwich-witness-prediction` 只检查每帧自由预测。分别追加 `-timing` 测整段 GPU 时间。`sandwich-native-residual` 记录原方程，`sandwich-witness-once-residual` 只改变第 12 帧第一轮并记录同输入数据。所有入口要求新的 `--output` 目录。

点 DAT 搜索界使用同一 `maximal_scalar/scene_motion.py`。用 `cmake -S tests/contact/maximal_scalar -B build/checks/point-support -DPython3_EXECUTABLE="$PWD/.venv/bin/python"` 配置，再编译 `point_support` 和 `diameter_support` 两个实验目标。10 kg 平板用例 `sandwich-tight-tangent` 利用常驻平面法向，`sandwich-diameter-tangent` 只用位移直径球，`sandwich-retain-tangent` 提供原宽界对照。`--audit-search` 记录逐次容量，`--audit-support` 另外保存相同输入核对所需的图元队列与接受位置。每次运行指定新的 `--output`。

在同一个 `sandwich-tight-tangent` 入口用 `--point-window FIRST LAST` 只在指定区间发布切向补回，整数编码为 `100 * 帧号 + outer`。例如 `1116 1116` 只改变第 11 帧第 16 轮，`0 0` 为相同搜索下的标量对照。可用 `--point-vertices 4` 限制顶点，或用 `--point-rhs95` 只替换第 12 帧第 20 轮 95 号点的 y 右端（N）。观察记录包含逐轮位置、载荷及最后一轮候选行。

`maximal_scalar/scene_motion.py sandwich-frame-history-residual --frames 13 --output NEW` 复用原标量夹层，按布点 95 和下板三角形的图元编号跟踪同一行，在第 12 帧位置提交前后与第 13 帧首次接触刷新前后只读历史、参考位置和速度。

10 kg 夹层的试探状态切向近端修正由 `maximal_scalar/scene_motion.py` 运行。配置 `cmake -S tests/contact/maximal_scalar -B build/checks/trial-force -DPython3_EXECUTABLE="$PWD/.venv/bin/python"`，单独构建 `trial_force`。使用 `sandwich-force-control-residual`、`sandwich-force-bulk-residual`、`sandwich-force-stick-residual` 选择空更新、体柔度及黏着正则柔度，均要求新的 `--output`。可用 `--drop-offset-mm` 改初始上箱高度。对体柔度版，`--hold-load 10` 从第 101 帧起给上箱施加持续 +y 力，附加 `--hold-native` 在同一落稳状态恢复原生力更新。

`maximal_scalar/scene_motion.py sandwich-stiffness --frames 13 --output NEW` 只读导出原标量落箱第 12 帧第 1、20 轮的完整 BSR、材料单元和实际刚度因子，供离线分解与单位力试验。

- Existing-velocity DAT uses the seven bounded components in the maximal-coordinate experiment contract. Run `maximal_scalar/shared_scenes.py g1 --velocity --output NEW` for the GPU graph, with `--audit` for independent LP and published-pose checks or `--time-frames` for natural-frame timing. Incrementally build `maximal_scene_rows` and `body_simplex` in `build/checks/point-support` for G1. The frozen Franka GPU solver uses the `spatial_simplex` target. The same velocity basis is exercised on the complete sandwich by `maximal_scalar/shared_scenes.py sandwich --rotation-reference velocity --output NEW` and on frozen Franka contact and prismatic rows by `check_maximal_scalar_dat.py --franka-velocity --output NEW`.

- The 10 kg sandwich GPU graph uses `maximal_scalar/shared_scenes.py sandwich --velocity --output NEW` after incrementally building `velocity_mesh` in `build/checks/point-support`. Add `--audit` to check every original endpoint, including rows removed by box pruning, against independent FP64 optimization. Use `check_maximal_scalar_dat.py --velocity-timing --output NEW` for matched scalar and decomposed G1 stage timings. Add `--velocity-timing-against LIBRARY` to interleave an earlier decomposed solver. For all 2100 calls on the same G1 trajectory, record `shared_scenes.py g1 --velocity --save-dat-inputs --output RECORD` and pass `--velocity-timing-inputs RECORD/dat-inputs.npz` to the timing command. This replay times each frame’s 21 DAT calls, including device copies of the saved anchor and trial. Use `--time-frames` separately for whole-simulation timing. On a saved two-owner frozen Franka input, `--franka-pivot-replay DIR --pivot-owner-columns` compares compatible libraries with identical device addresses and alternating order.

- `maximal_scalar/shared_scenes.py sandwich --velocity --paired-dat --output NEW` measures preparation and simplex for the scalar-rigid and velocity-rigid formulations on each of the same 4,200 live inputs. Both use Cartesian cloth factors. Only the velocity result advances the world. The per-call CUDA event times exclude final displacement publication. Use the ordinary graph with `--time-frames` for end-to-end timing.
  For a solver-only change, pass `--paired-velocity-against PREVIOUS_LIBRARY` with `sandwich --velocity` to run both velocity versions on every input and check every published factor byte.
- For the rigid-velocity sandwich, add `--worlds W --full-trajectory --velocity-reference AUDIT/trajectory.npz` to the usual `shared_scenes.py sandwich --velocity` run. Every world checks all 200 frames against the audited positions outside the timed samples. The Franka `--franka-velocity` frozen check compares the GPU-selected VT/EE endpoint IDs, mesh and joint coefficients, and budgets with independent FP64 construction. The shared simplex reads row and column buffers assembled and normalized on the GPU.

- `check_maximal_scalar_dat.py --franka-velocity --save-pivot-input --output NEW` saves both frozen normalized row assemblies. Replay them with `--franka-pivot-replay NEW --output NEW_TIMING`, repeating `--pivot-library LIB` for interleaved comparisons. Each library must reproduce the recorded device factors byte for byte. Probe libraries may also report entering and leaving source rows. On the same frozen geometry, repeat `--compare-pack LIB` with `--franka-velocity` to check the packed owner IDs, coefficient bytes and bounds, and retained endpoint IDs. In rotating order, the replay times packing alone and geometry preparation through packing. The report identifies libraries that use the reference implementation for preparation.

- The bounded seven-component Franka experiment runs the existing two-fold controller with `maximal_scalar/run.py --velocity --output NEW`. Add `--frames N` for a prefix of the first 600 frames. The graph reads live mesh counts, plane caps and trial displacements. A prefix reports solver status and does not establish two-fold transport.
  Use `--trace-first-grasp TRAJECTORY` on the same velocity trajectory to sample the first closure and check published steps against the independent ABD basis. `--tie-rigid` and `--tie-cloth` restrict the corresponding physical factors for a control. With rigid factors tied, `--scalar-slide` restores the original scalar transverse bound. For a same-input LP comparison on a successful scalar prefix, use `maximal_scalar/sample.py --uniform --compare-spatial --frame 89 --output NEW`.





自然三分量的指垫接触追踪用 `--velocity --trace-first-grasp TRAJECTORY --trace-pads-until 140`。该模式逐帧比对已有轨迹的全部顶点和位姿。可附加 `--pad-friction-window FIRST LAST MU`，只在指定帧改变右指垫与布的响应行摩擦系数，随后沿原生图跑至第 420 帧，输出布边高度和第一折搬运漂移。原摩擦对照须逐位复现参考轨迹。








零预载指底净距诊断用 `maximal_scalar/run.py --velocity --frames 150 --clearance-case CASE`。选项包含原生、移布空抓、空抓抬高整臂、停在首次钻入前及单独调整两类接触响应半径，逐轮保存指底高度与桌面反力。

`maximal_scalar/surface_gap_press.py --output NEW --law fb|minmap [--sheet] [--true-gap]` isolates the level Franka pad with a 12 N dead load. Configure the maximal_scalar CMake project at build/checks/surface-gap-press and incrementally build surface_gap_plane. Retain the existing velocity_mesh and body_box_support libraries. See the surface-gap press experiment contract.

在同一 `maximal_scalar/surface_gap_press.py` 入口使用 `--replay-lp ORIGINAL --output NEW` 独立重放原始失败行，并核对完整 HiGHS 解。可用 `--library PATH` 指定用于比较的 shared simplex 模块。

`maximal_scalar/run.py --velocity --surface-gap-motion RECORDED_FOLD_DIR --output NEW` runs both recorded position-controlled folds with FB, true surface gaps and native hard separation. The archive supplies both position target segments and the second grasp material IDs.

For the same fixed-position replay, add `--finger-preload-n 2` to ramp an inward feedforward effort on each finger as the recorded command closes. Build the `finger_preload` target in `build/checks/point-support` for this option. The arm and finger position and velocity targets come from the same archive as the zero-preload control.

For the original fold-two replanning workflow use `maximal_scalar/run.py --velocity --surface-gap --output NEW`, optionally adding `--finger-preload-n 2`. At frame 600 the existing planner reads the current cloth and supplies the remaining joint targets.

The uniform-sheet 12 N pad press accepts `--true-gap --ordered-plane` to admit rigid pad–plane force rows on the DAT-accepted positions and strictly below one full shell thickness. Build the isolated `ordered_plane` target alongside `surface_gap_plane`. Omit `--ordered-plane` for the original admission control.

Franka 原速双折基准为 1260 帧（120 Hz，10.5 秒）。原位置控制器在第 600 帧读取当次布形，重规划第二抓。布接触 FB 零点 0.5 mm、纯刚体 0 mm、每指 2 N 闭合前馈的双折成功记录在 `outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/any-cloth/fold`。该记录全程使用分量 dual。用现有入口选择相同配置：

```sh
fb=outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/any-cloth
.venv/bin/python tests/contact/maximal_scalar/run.py --velocity --surface-gap --cloth-fb-kernels "$fb" --finger-preload-n 2 --output NEW
```

比较最大坐标关节 DAT 加点 DAT、末轮完整 dual 时，去掉 `--velocity`。两条轨迹首折的 `trajectory.npz` 中，`commands[:600, :, :2]` 可逐帧核对下发的位置和速度目标。第二折随各自第 600 帧的布形重新规划。搬运验收使用 `tests/robot/check_fold_transport.py`。


原速双折的分阶段对照使用同一混合 FB 目录和每指 2 N 前馈。在上面的命令去掉 `--velocity`，加 `--audit-spatial-early prediction --audit-grasp-final alpha --audit-two-folds`，可复现分量 α 预测、四轮最大坐标关节 DAT 加点 DAT、末轮分量 α dual 的两折实验。不加 `--audit-two-folds` 时，此对照在首折 300 帧结束。

Franka 抓取失败按控制器问题记录。比较毫米和 α 目标的滑移时，使用已抬离桌面且两指均承载的同一状态，直接量布相对指垫的切向运动。使用 `tests/contact/maximal_scalar/run.py --compare-grasp-slip mm --output NEW`；`alpha` 使用 α 准备抓取，`mm-to-alpha` 在开始抬手时切换准备阶段的目标。三种入口均在第 230 帧核对抓持，然后从同一份快照用两个目标分别续跑到开指前。 加上 `--include-jacobi-hybrid` 可在同一快照对照两种末轮目标。Jacobi DAT 指最大坐标关节 DAT 加点 DAT。Hybrid 在预测及前四轮调用原有 Jacobi DAT 路径（点修正在校正轮执行），第五轮调用完整空间 dual simplex。 要从第 0 帧直接跑到首抓开指前，可用 `--from-start-grasp {mm,alpha,jacobi-mm,jacobi-alpha} --output NEW`。此入口包含闭指和抬手，不筛选初始抓持状态。

### G1 最大坐标 Jacobi

G1 第 13 帧历史对照使用 `maximal_scalar/shared_scenes.py g1 --production-impact outputs/g1-hybrid-SsbP/run1986/model.npz --impact-no-linesearch --outer 5 --inner 10 --g1-passes 16 --g1-scalar-final --g1-joint-solver maximal_jacobi --output NEW`。

Production impact throughput uses shared_scenes.py with --production-impact MODEL --worlds N --outer 5 --inner 10 and a fresh --output. Optional --profile-impact brackets graph replay for Nsight Systems. Exclude profiled runs from throughput.

Wuji GPU throughput uses `maximal_scalar/shared_scenes.py wuji --production-impact outputs/wuji-tet/driven-servo-stiff-64/model.npz --worlds 16 --outer 5 --inner 10 --output NEW`. Uses model and adjacent trajectory cmd only. Public joint servo, 490 steps, 5 ms, joint DAT without a final LP. Check ball z over frames 290–330 and after release.
