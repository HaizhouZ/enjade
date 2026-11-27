# 当前接触测试入口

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
- `tests/contact/run_franka_gpu.py --output NEW [--first-grasp-only]`：恢复的原生生产Franka验证。冻结41×41模型与录制双折目标，输入SHA256检查；布料材料全厚度0.2mm固定对应碰撞半厚度0.1mm，迁移记录保留原始模型各数组及控制逐位一致；5×10、ABD、line search、joint DAT、8 passes、默认FB/no decay。默认1260帧，首抓前缀420帧；须先通过夹层。保存实际模型/初态/设置/当前AOT及完整轨迹，运行完成不等同物理验收。
- `tests/contact/run_franka_gpu.py --first-grasp-only --contact-trace --output NEW`：同原生首抓，仅在240–370帧排队GPU接触快照；离线核对与189原轨迹是否一致，不改变物理算法。
- `tests/contact/run_franka_gpu.py --state-based-second-grasp --output NEW`：第一抓记录不变，600帧后按接受布形选点/夹入建立第二抓；随后连续2秒搬运，实际手到位后松指、实际张开后抬手。选定材料覆盖仅作搬运观察，不据此停走或等待布片追上。最多2400帧，完成或明确超时停止。应用层CPU观测/IK，仅上传关节参考；物理仍为当前GPU原5×10。输出state-controller.json和实际motion.npz。
- `tests/contact/run_franka_gpu.py --replan-second-grasp --output NEW`：运行原双折任务。原生图完成前600帧，从当次布角重算后660帧关节目标，续跑同一图；用原材料点和原26.16mm片区直径检查两段搬运。输出实际控制、轨迹和运输结果。
- 双折入口可加 `--finger-preload-n N`，两指各增加 N 牛顿的闭合预载，轨迹保存逐帧双指法向载荷。见 `docs/contracts/franka-fold-preload.md`。
- 同入口可加 `--contact-trace --contact-trace-window BEGIN END`，只观测指定帧段两侧接触力与接受运动，不修改控制或物理。重放若分叉，按新轨迹独立分析，不嫁接到旧轨迹。
- 同入口 `--center-hold`：第一抓选择布片几何中心，沿用当前状态接近/闭合，竖直抬30cm（2s）再保持3s，不做折叠或自动松指。控制完成不等同夹持成功。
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

## Deprecated，仅保留历史诊断

`tests/robot/check_franka_grasp.py`保留可执行，运行会明确警告；它是另一个45×45、6D模型及控制器，不是上述生产场景。不得用其183–187结果判断生产方案退化，不作为当前接触验收推荐入口。

## Authorized bulk inverse experiment (2026-11-13)
`tests/contact/run_bulk_inverse.py --mode native|block|bulk --output NEW [--frames N]`:
center-hold5×10/fullVT-EE. Native delegates unchanged; block/bulk share host RF-PCG.
Bulk directly factors current contact-free matrix; no production default change.
Contract: docs/contracts/bulk-inverse-experiment.md.
`--mode cloth-bulk` isolates the full cloth bulk inverse while retaining original
12x12 robot block inverses; full coupled contact A remains unchanged.
`tests/contact/run_direct_contact.py --output NEW [--frames N]`: user-authorized
full native contact-system sparse direct solve replacing PCG/RF, five outer,
unchanged center-hold physical model, control, line search and DAT. Experimental.

- `run_direct_touch.py`: isolated user-authorized full direct solve with bilateral
  measured finger/cloth contact gate and bounded additional controller descent;
  `--disabled` preserves the original center controller. See bulk-inverse contract.
  `--native-pcg` uses unchanged native RF-PCG with this same contact-gated
  controller for the authorized bending comparison (five outer, ten inner).

- `run_pcg_lift_outer.py --output NEW`: isolated user-authorized 5/10/20 outer
  branches from one native PCG center-grasp lift state, inner fixed at10.
  Contract: `docs/contracts/pcg-lift-outer-experiment.md`. No direct solver.

- `run_lift_direct.py --source COMPLETED223 --output NEW`: user-authorized
  complete direct solve versus native RF-PCG from223's saved grasp state; both
  five outer,120steps, unchanged physics and controller. Restored native first
  step must exactly match223 before direct runs. Contract:
  `docs/contracts/lift-direct-unloading-experiment.md`.
  Same entry `--pcg-inner 10 20 50`: fixed5outer native PCG iteration diagnostic
  from the same223 snapshot, no direct solve; baseline10 must match223.
- `run_lift_direct.py --topology-coarse --source COMPLETED223 --output NEW`:
  nativeRF10 + one fixed topology Galerkin residual correction, fiveouter;
  native/body-only/16/64 scalar graph modes from identical saved grasp state.
  Diagnostic only; contract `docs/contracts/topology-coarse-lift-experiment.md`.
  Add `--cloth-only` to omit all robot columns from the topology coarse mapping;
  native control plus cloth-only16/64, no body-only branch.
  Add `--coarse-before` for a topology coarse initial correction before native
  PCG solves the residual equation; no coarse correction after PCG.

- `run_fba_cloth.py --observe-primal`: read-only first-system capture for the
  upstream FBA control; `--primal` replaces only its global solve with recovered
  RF-PCG using the exact same PD matrix and local projection. See
  `docs/contracts/fba-primal-isolation-experiment.md`.
- `run_fba_cloth.py --backend fba --primal --bulk-low-modes 64`: isolated
  pre-PCG correction using the actual FBA bulk SPD low eigenvectors; zero disables.
  See `docs/contracts/fba-bulk-low-space-experiment.md`.

Franka shared simplex 双折实验沿用上述重规划入口和搬运验收。单独编译实验库后，实验组添加 `--shared-simplex build/checks/franka-shared-fold/shared_simplex.so`，对照组使用原八轮 DAT。两组使用相同的 `--finger-preload-n` 以及 `--frame-timing`。后者以 CUDA event 分别测前 600 帧、后 660 帧的完整运行图，含设备轨迹记录，CPU 第二折重规划和落盘在计时外。实验契约见 `docs/contracts/gpu-global-dat-simplex-experiment.md`。
```sh
mkdir -p build/checks/franka-shared-fold
nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC tests/contact/franka_shared_simplex.cu -o build/checks/franka-shared-fold/shared_simplex.so
```

`check_shared_simplex_capacity.py LIBRARY [--reference PREVIOUS_LIBRARY]` runs analytical acceptance-factor cases on the Franka buffers. It covers the supported limit of 768 consecutive pivots, 65,539 retained rows, and ties between disconnected constraints. Each run checks every output bit and the pivot count.
For a frozen spatial capacity failure, pass `--spatial-input capacity-input.npz` with the spatial library to replay the input and compare all rows and the objective with HiGHS. An optional previous spatial library checks the original capacity failure.

- `check_center_hold_controller.py` 核对 314/kp4 中央保持的控制器干预，使用当前 AOT、正式 coarse_modes=64、最小坐标与全局 DAT 实验组件。用 hessian replay 和 pd64 replay 分别指定独立输出目录，两次传入相同的 --hold-checkpoint FILE 即可从同一第 257 帧状态运行十秒；第一次创建快照，后续运行恢复它。 在空间 DAT 分支用 `--spatial-library LIB` 指定对照库。单独运行 `--compare-selection LIB` 或 `--compare-dat LIB`，分别在同一输入上对照端点压紧或从装配至 simplex 的 GPU 时间、端点及接受比例。 用 `--scalar-stages` 在空间轨迹上对照原标量及分解版的装配、simplex 和两步合计，并分项计时分解版的关节行、候选筛选及约束写入。`--compare-dat` 交错测量两套库的装配，在两者都使用双 owner 列时逐字节对照列、系数和边界。`--inspect-relaxation` 额外逐行检查求解子集。比较不同换基路径时，配合 `--compare-dat LIB --different-basis` 仍逐位核对输出。 用 `--compare-frames OLD_LIB` 从同一抓稳状态创建三个独立仿真，按十帧分段、轮换顺序比较两代分解库和标量的完整帧。 同时指定 `--compare-worlds N` 可在每种求解器上并发推进 N 个独立抓持世界，记录每十帧的批次耗时与每个世界的轨迹。

  在当前 AOT 下对照最大坐标 DAT，使用 replay、同一份新建的 --hold-checkpoint FILE 和 --maximal-dat scalar 或 spatial。两者共用刚体坐标盒搜索和同一抓取前缀，以第 257 帧的位置、速度、夹力和接触历史复核起点。spatial 可用 --compare-pivots LIB 在十秒保持中抽取相同的 LP 交错计时，或用 --profile-frame 采集保持首帧的 GPU 核。
  中央抓持的最小坐标模块单独构建：
  `cmake --build build/cmake --target center_hold_minimal --parallel 3`。
  创建模型求解器时预计算各刚体的 ABD 质量块。运动双指的保持段默认将布和九个关节坐标送入原生驻留 RF-PCG 的双精度特化，使用正式的 64 模态粗修正。第 257 帧前沿用共同的抓取过程。用 `--reference-pcg` 可重复历史双精度对照。原生内核变动时增量构建 `solver_pcg` 并更新 AOT 清单。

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

Franka 第一折的 DAT 切换实验用 maximal_scalar/run.py --velocity --switch-grasp-at FRAME --prefix-reference TRAJECTORY。默认先运行空间分解再接等权标量；--scalar-prefix 可反向切换。参考轨迹应来自相同求解器和坐标盒搜索。脚本逐位核对切换前的顶点和位姿，然后沿原控制运行到第一折松开；若设备提前停止，crossover.json 记录最后有效帧。

在同一第 89 帧定位单次接受时，在上述切换实验中指定 --switch-grasp-at 88 --scalar-prefix，再用 --spatial-calls 2 等参数选择该帧调用，0 表示预测、1 至 5 表示 outer。之后始终回到标量。--spatial-calls 不带编号时逐位检验完整标量前 420 帧。单次空间调用保存实际装配 LP。对容量故障快照可用 check_maximal_scalar_dat.py --franka-pivot-replay FILE --output NEW，将 GPU 的发布解对照全行 FP64 LP。 在此对照上加 `--trace-pads-until 180` 可逐轮读取左右指垫与布的接触键、材料位置、法向载荷和 DAT 接受位置。

单次接受的逐点对照使用 `--spatial-points 167 --spatial-axis y --scalar-call-reference FILE`。FILE 是当前脚本纯标量回放生成的 `accepts.npz`，含逐点比例。其余点和坐标使用同输入的标量接受位置。省略 `--spatial-axis` 时保留所选点的三个空间分量。`--trace-pads-until` 同时记录目标材料点的轮初、试探与接受位置。要从成功轨迹隔离某条接触，指定 `--spatial-calls --trace-pads-until 115 --omit-response-keys FILE`。JSON 例如 `{"frame":104,"outer":1,"keys":[[1972,7973]]}`，只在指定轮从响应列表去掉指定几何特征，随后照常运行到第 420 帧。空键列表可检查回放是否逐位复现。

在同一第 88 帧标量前缀上，`--direct-grasp native|scalar|spatial|unclipped|unclipped-frame` 只重放下一帧。native 沿原五轮执行。其余分支把该帧延长至 192 轮，逐轮以 FP64 稀疏 LU 解完整装配并经原生线搜索。前三个直接解分支从第 2 轮开始，unclipped-frame 从预测开始接受完整试探并从第 1 轮用 LU。免截步分支的中间试探可以穿透地面。结果记录轮初及帧初材料相对位移、可行间隙和线性残差。

自然三分量的指垫接触追踪用 `--velocity --trace-first-grasp TRAJECTORY --trace-pads-until 140`。该模式逐帧比对已有轨迹的全部顶点和位姿。可附加 `--pad-friction-window FIRST LAST MU`，只在指定帧改变右指垫与布的响应行摩擦系数，随后沿原生图跑至第 420 帧，输出布边高度和第一折搬运漂移。原摩擦对照须逐位复现参考轨迹。

第 114 帧布边起褶用 `--velocity --switch-grasp-at 113 --prefix-reference TRAJECTORY --edge-audit MODE`。标量分支加 `--scalar-prefix`。native 核对 420 帧并保存完整线性系统。holdz4 和 holdxy4 在第 4 轮限制右指 ABD 世界竖直或水平修正，其他自由度按同一装配回算；holdz2 在第 2 轮生效。direct4 仅在第 4 轮用直接解，direct 覆盖该帧全部五轮。continue 保留原五轮并延长该帧至 192 轮，settle 则从该帧第 1 轮开始直接求解，随后均恢复原预算。

同帧交换 DAT 使用上述入口的 `--edge-audit swap-dat`。指定 `--switch-grasp-at 88` 或 `113` 时，只在下一帧的预测接受和五次 outer 接受使用另一种 DAT，随后重放原前缀的图到第 420 帧。`native` 为同前缀对照。两种模式均保存六次调用的材料点与 ABD 的 anchor、trial 和接受状态到 dat-stages.npz。

首折自由边形状干预在同一入口指定 `--switch-grasp-at FRAME --prefix-reference TRAJECTORY --edge-heights-from DONOR`，保留前缀的 DAT。只在帧末替换最外两排布点的世界 z，随后用已捕获的原图运行到 420 帧。`--edge-columns near` 选择靠近抓取角的第 0–4 列，共十点，`far` 取其余 72 点；默认使用两整排。两条轨迹传同一文件时核对到 420 帧的全部点与刚体位姿。

第 114 帧单轮交换布的桌面 zz 对角项，沿用同一回放入口，使用 `--edge-audit cloth-floor2` 或 `cloth-floor4` 搭配 `--cloth-floor-delta FILE.npy`。文件为每软点一个 N/m 改变量。测试保留原刚体方向、布载荷和 PCG 线性残差，只回算该轮布增量；全零文件核对完整 420 帧与原轨迹。

布边卸载诊断可用 `--edge-audit unload-frame` 只改变前缀后的第一帧，`unload-window` 改到第 150 帧，`unload-control` 记录原生对照。从已验前缀下一帧至第 150 帧，每个 outer 记录 15 个边缘点外推压力穿零的数量，随后按原图运行到 420 帧。左指钻底摩擦复核在自然首抓追踪的 `--pad-friction-window` 上指定 `--friction-pad left`，以原摩擦系数作整轨迹对照。

对同一分量前缀检查 DAT 行，使用 `--velocity --switch-grasp-at 123 --prefix-reference TRAJECTORY --dat-row-replay -1`。该诊断记录下一帧的原始候选、端点预算、平面上界、归一化 LP 和六次发布。将 -1 改为 0–5，只在指定接受调用运行原标量实现，保留该调用以前的分量状态。每次运行使用独立输出目录。

双折夹力对照用 `maximal_scalar/run.py --velocity --finger-preload-n N` 复用原控制器的闭合预载。已核验前缀的 `--finger-pulse-n N` 只在下一帧给两指增加向内驱动力，保留指距和速度目标，并记录实际接触载荷与第一折输运结果。

零预载指底净距诊断用 `maximal_scalar/run.py --velocity --frames 150 --clearance-case CASE`。选项包含原生、移布空抓、空抓抬高整臂、停在首次钻入前及单独调整两类接触响应半径，逐轮保存指底高度与桌面反力。

左指贴桌实验用 `maximal_scalar/run.py --velocity --table-force-n N --table-force-effort --frames 180`，完整两折指定 1260。省略 effort 选项时使用手掌竖直位置导纳。两种实验均使用零夹爪预载，N 为桌面法向力目标。每次只读左指和桌面在上一提交帧的反力，输出物理前缘两端距桌净高。

左指力控入口附加 `--trace-table-wrench`，逐轮记录实际 joint trial 驱动、腕与指关节传力和布/桌反力，全部力矩取左指前缘中点。

用 `--table-force-roll` 替代 effort 选项，以左指桌面反力控制世界 x 轴腕部倾斜，保留手掌水平目标、右指底中心标称高度及原指距指令。闭合和双折用同一控制参数。
同一倾斜实验可加 `--right-support-n 12`，用右指实测支撑力调节手掌高度。

倾斜实验加 `--trace-table-wrench` 可原样重放 90–144 帧，输出每轮腕部 PCG 方向、线搜索试探及 DAT 接受，并记录恢复后各关节和接触反力。

双指支撑的位置轨迹实验用 `maximal_scalar/run.py --velocity --bilateral-support --table-force-n 12 --frames 180`。两指目标各 12 N，夹爪额外预载为零。左指在空中收至闭合位置，手掌向布边外侧平移 8 mm，右指沿原指距曲线收拢。每帧记录每指的竖直支撑合力及直接桌面分量。实验仅在上一帧左指直接触桌、右指承载且手掌水平误差在 3 mm 内时推进闭合。180 帧入口未达到支撑闭合条件会报告失败。完整两折用 1260 帧。该实验尚未通过抓取验收。

双指支撑入口附加 `--compliant-wrist`，在已提交状态上调整关节位置目标，使手腕升降和左右倾斜响应支撑力及速度，水平位置沿记录目标。用 `--frames 180 --support-settle-frames 600` 先固定指距五秒；该实验目前未通过连续承载和闭指验收。

柔顺夹爪的求解预算对照沿用上述入口与五秒等待。`--record-support-input` 输出原生逐帧位置、姿态和九个关节的完整驱动指令。`--replay-support-input FILE --support-window FIRST LAST OUTER INNER` 先逐位核对原预算前缀，再用记录的驱动重放该窗口；单帧窗口输出每轮 DAT 接受后的位置和已回代的载荷。附加 `--feedback-support-window` 可改为在分支后读取新反力并重新计算控制器目标，此时只要求分支前的指令和状态一致。这些预算仅用于诊断。

裸桌测试使用 `--velocity --frames 180 --bilateral-support --compliant-wrist --table-force-n 12 --bare-table MODE`。布移开 1 m。两指张开，直接桌面承载和指垫角点位置连续稳定 24 帧后，再运行 48 帧对称闭指（`close`）或保持张开（`hold`）。`fixed-close` 与 `fixed-hold` 在首次取得双侧载荷并完成加载斜坡后固定腕部位置指令，继续等到同一放稳判据。逐帧记录直接桌面反力、指底最低高度和指关节位置。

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

`--timed-two-fold` 复现单抓柔顺手腕实验延伸到双折的 2460 帧诊断。每折额外停稳 600 帧，第二抓在第 1200 帧重规划。

原速双折的分阶段对照使用同一混合 FB 目录和每指 2 N 前馈。在上面的命令去掉 `--velocity`，加 `--audit-spatial-early prediction --audit-grasp-final alpha --audit-two-folds`，可复现分量 α 预测、四轮最大坐标关节 DAT 加点 DAT、末轮分量 α dual 的两折实验。不加 `--audit-two-folds` 时，此对照在首折 300 帧结束。

Franka 抓取失败按控制器问题记录。比较毫米和 α 目标的滑移时，使用已抬离桌面且两指均承载的同一状态，直接量布相对指垫的切向运动。使用 `tests/contact/maximal_scalar/run.py --compare-grasp-slip mm --output NEW`；`alpha` 使用 α 准备抓取，`mm-to-alpha` 在开始抬手时切换准备阶段的目标。三种入口均在第 230 帧核对抓持，然后从同一份快照用两个目标分别续跑到开指前。 加上 `--include-jacobi-hybrid` 可在同一快照对照两种末轮目标。Jacobi DAT 指最大坐标关节 DAT 加点 DAT。Hybrid 在预测及前四轮调用原有 Jacobi DAT 路径（点修正在校正轮执行），第五轮调用完整空间 dual simplex。 要从第 0 帧直接跑到首抓开指前，可用 `--from-start-grasp {mm,alpha,jacobi-mm,jacobi-alpha} --output NEW`。此入口包含闭指和抬手，不筛选初始抓持状态。
