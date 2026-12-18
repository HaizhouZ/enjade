# 当前接触测试入口

## 生产入口

- `examples/folded_cloth_drag.py` 使用同一张八层折叠布比较 Hybrid DAT 与全局 CCD。固定材料、驱动和 5×10 预算，使用 `--hz 30|60|120`，输出到新目录。

- `tests/test_solver_budgets.py` 验证生产预设、预算和 MPM 配置。
- `tests/test_mesh_hybrid.py` 验证两连杆与布料的网格绑定。该检查仅验证执行路径。
- Franka 冻结输入存放在 `experiments/contact/fixtures/franka-combined-thickness`，不依赖历史构建目录。默认倾斜控制器和 `--verify-setup` 都使用 unit 坐标、布料 FB 偏置和 5×10 预算。

## Franka 常用回归

网格 Hybrid DAT 统一通过 `Simulation.capture_run()` 执行。多环境首折可加 `--first-fold-only --frame-timing --worlds 8 --execution concurrent`。默认固定预算。多环境首折在每个反馈帧批量计算机械臂逆运动学，各环境按自己的位姿、误差和收敛状态独立更新。单独核验 VT/EE 队列可加 `--audit-queues`，核验耗时不用于性能比较。早停参数会改变求解结果，详见[调度说明](../../docs/records/throughput.md)。

生产双折用 `.venv/bin/python experiments/contact/run_franka_gpu.py --tilted-fold --output NEW`。双折、中央抓持和 `run_franka_gpu.setup` 的默认 hybrid 使用同一个绑定入口。帧初保留上一帧的 anchor，惯性预测只初始化 trial。中间轮默认使用 maximal_jacobi，每个动态刚体一个比例，关节不等式参与配对消元。布点独立更新。中间轮随后执行点 DAT。Franka 仅末轮联合求解刚体和布点。G1 所用的全动态球体/胶囊树在单个 z=0 地面上，末轮按每个刚体七分量联合求解，关节仍受误差界约束。记录中的 `lp_objective` 表示目标，`lp_coordinates` 单独标明变量尺度。`--from-start-grasp jacobi-mm` 也进入同一个生产首抓入口。其他目标对照与 `--compare-grasp-slip` 单独用于诊断。

可选对照在上述倾斜控制器入口增加 `--joint-solver primal_simplex_jacobi`，对应 `SolverSettings.mesh_hybrid(comparison=SolverComparison(hybrid_joint_solver="primal_simplex_jacobi"))`。仅替换中间轮的关节求解，点 DAT、末轮 LP 和默认最大坐标 Jacobi 不变。

- 第一抓从接近跑到抬升，使用倾斜控制器和 hybrid 毫米 DAT：`.venv/bin/python experiments/contact/run_franka_gpu.py --tilted-fold --first-grasp-only --output NEW`。
## Native libuipc articulated CCD baseline (user authorized 2026-12-02)

`build/external/genesis-py312/bin/python experiments/baselines/run_libuipc_franka.py --output NEW`
imports the existing flat-cloth first-grasp fixture into native ABD joints and
AL-IPC. No Genesis FK backprojection. Default 300 frames, dt=1/120,
2 N closing preload, native nonlinear convergence settings (not 5x10 timing).
The material mapping is defined in `experiments/baselines/run_libuipc_franka.py`.
`experiments/baselines/render_libuipc_franka.py NEW` renders native affine surfaces;
`experiments/baselines/audit_libuipc_franka.py NEW` checks saved endpoint crossings.
Native libuipc diagnostics: `--frames 180 --contact-trace` stops at closure and
exports contact gradients where the backend provides them. AL reports an empty
exporter list; do not treat empty exports as zero contact force. `--robot-only`
is an explicitly labelled controller-isolation run, never a grasp benchmark.
`experiments/baselines/summarize_libuipc_contact.py NEW` sums the native force exports.

Native libuipc AL force diagnostic: `run_libuipc_franka.py --contact-probe PATH`
may load the read-only receiver in `experiments/baselines/libuipc_contact_probe.cu`.
It is optional, disabled by default, and not a timing path. Use
`experiments/baselines/split_libuipc_al_contact.py OUTPUT CONSOLE` and
`experiments/baselines/summarize_libuipc_contact.py OUTPUT` to process its saved data.
No contact forces are reconstructed by these analysis tools. Replays can vary under the native adaptive stopping policy.

Native AL-IPC impact diagnostic: `experiments/baselines/run_libuipc_box.py --output NEW` imports current paper10kg/5kg/100kPa snapshot,dt10ms,200frames,unlimited native nonlinear budget1024; reportsouter/PCG/CCD. It reads archived model data but never imports or executes archived launchers.

Native AL-IPC Wuji baseline: `experiments/baselines/run_libuipc_wuji.py --output NEW`,
490frames,5ms, dynamic native joint servo, original stiff-64 inputs. The runner defines the material mapping and collision exclusions.

`experiments/baselines/run_libuipc_cloth_drop.py --output NEW --speed 0` runs the
native AL-IPC inclined-cloth/table diagnostic,180frames,dt1/120. Speed in m/s
is the only sweep parameter. Render with `render_libuipc_cloth_drop.py NEW`.

Franka 全局 CCD 对照使用同一条倾斜控制轨迹。运行
`experiments/contact/run_franka_gpu.py --tilted-fold --global-ccd --first-fold-only --frame-timing --output NEW`。
`--inner N` 指定每轮 PCG 预算。预测保留帧初 anchor，五轮动力学修正各做一次全局 ACCD。
匹配 libuipc 成功组的控制器、接触对及 0.5 mm offset 做 hybrid 对照可用 `--libuipc-grasp`。
`toi_and_reduce_us` 从共享 BVH 输出开始计时，包含 VT、EE、平面扫掠及全局步长分发。
解析几何核对可用 `.venv/bin/python -m pytest tests/test_global_ccd.py`。
该对照直接调用 libuipc 的 VT/EE ACCD。构建两个独立模块使用
`cmake --build build/cmake --target contact_global_ccd enjade_libuipc_accd -j2`。

For the flat-start EnJade / libuipc ACCD first fold, use
`experiments/contact/run_franka_gpu.py --tilted-fold --global-ccd --along-hem --first-fold-only --inner 100 --frame-timing --output NEW`.
The along-hem controller closes symmetrically across the corner, with its jaw
motion parallel to the free edge. The original across-hem controller remains
available by omitting `--along-hem`. The same optional nominal policy is
available to the native AL runner alongside `--adaptive-tilt --tilt-layer-height .0007`.
`experiments/baselines/render_libuipc_franka.py NEW` renders either trajectory.

Across-hem ACCD first fold with fixed tilt and accelerated final closure:
`experiments/contact/run_franka_gpu.py --tilted-fold --global-ccd --cross-hem --first-fold-only --inner 100 --frame-timing --output NEW`.
The controller shifts the wrist target 3 mm inward and 1 mm downward, uses
the calibrated 2000 N/m and 37.6 N s/m finger gains, and traverses the last
20 right-jaw target samples in five frames. The opening-based preload is
still 2 N per finger at full closure. This timing is specific to this motion.

### G1 最大坐标 Jacobi

G1 第 13 帧历史对照使用 `maximal_scalar/shared_scenes.py g1 --production-impact outputs/g1-hybrid-SsbP/run1986/model.npz --impact-no-linesearch --outer 5 --inner 10 --g1-passes 16 --g1-scalar-final --g1-joint-solver maximal_jacobi --output NEW`。

Production impact throughput uses shared_scenes.py with --production-impact MODEL --worlds N --outer 5 --inner 10 and a fresh --output. Optional --profile-impact brackets graph replay for Nsight Systems. Exclude profiled runs from throughput.

For G1, add `--inner-rtol 1e-4 --outer-speed .01` to enable RF-PCG and Newton
early exits. Without these flags both budgets stay fixed. Compare identical
models and settings, including `--impact-no-linesearch` for the drop benchmark.
Check every world in `status.json` before using timings. `execution.json` reports
per-world calls, updates and early exits. RF-PCG counts exclude the history seed.

G1 can use `--g1-primitive-motion` to replace the final LP's per-vertex
motion limits with conservative bounds on spheres and capsules. The solver
keeps the seven motion variables per body, joint rows and ground rows.
Each primitive reserves six inequalities per coordinate. The sign test
uses the combined trial motion over the entire solid. For a fixed sign,
the bound preserves cancellation of the common part of the three linear
modes. When motion changes sign across the solid, the participating modes
share one scale on that axis. A zero translation is left unconstrained.
This can change the trajectory. Leave the flag off for the vertex baseline.
It requires a dynamic tree on a single horizontal ground plane, no mesh
collision faces and all motion points inside the body's analytic shapes.
The option is incompatible with `--g1-scalar-final`. See `dat.json` for
the motion, joint and plane row counts.

Wuji GPU throughput uses `maximal_scalar/shared_scenes.py wuji --production-impact outputs/wuji-tet/driven-servo-stiff-64/model.npz --worlds 16 --outer 5 --inner 10 --output NEW`. Uses model and adjacent trajectory cmd only. Public joint servo, 490 steps, 5 ms, joint DAT without a final LP. Check ball z over frames 290–330 and after release.

Native FB first grasp uses `run_franka_gpu.py --tilted-fold --first-grasp-only
--native-fb-hz 300 --output NEW`. Supported rates are 120, 240, 300 and 480 Hz.
Resample the controller in physical time, retain 5×10 and carry joint multipliers
in full. Scale joint penalties by (reference_dt / dt)². Omitting the flag keeps
the original model settings.
