# 当前接触测试入口

## 生产入口

- `examples/solid_materials.py <新目录> <场景...>` 导出绳索、纸盒、FEM 和 MPM 固体的逐步状态。场景参数见[材料指南](../../docs/material-usage.md#paper-interfaces-and-fracture)。
- `tests/test_solid_events.py` 验证混合材料切割、断裂、开口和重新接触。
- `tests/test_cosserat.py` 检查独立截面旋转、单轴解析解、刚体不变性、塑性历史和 Hybrid DAT 落地。见[杆模型说明](../../docs/math/cosserat.md)。

- `tests/test_mpm_grid.py` 和 `tests/test_mpm_stable.py` 检查固体网格装配、翻转恢复及局部截断。见[固体 MPM 指南](../../docs/mpm-lite-usage.md)。

- `examples/stflip_compare.py <新目录>` 对照 ST-FLIP 和禁用时空抖动的 FLIP，复用水坝、喷流与 Franka 杯子输入。薄壁与反力检查见 `tests/test_stflip.py`，已知限制见[流固耦合说明](../../docs/material-usage.md#fluid-contact)。
- `examples/stflip_rest.py <新目录> <模式> ...` 复用倒水场景检查延长静置与静水对照，记录粒子速度、液面与质心。
- `examples/stflip_suite.py <新目录>` 静水、晃动、波速、冲击、气相、浮力、柔性容器、切割、纤维和混合材料对照。使用相同输入的旧求解器作为对照，保留逐阶段能量、压力、原始粒子和 AOT 指纹。

- `examples/fiberic_fem_plasticity.py` 和 `--elastic` 对照检查绳索、纸盒及参考构型。相关单测见 `tests/test_fiberic_fem_plasticity.py` 和 `tests/test_mpm_coupling.py`，设置与限制见[材料指南](../../docs/material-usage.md#rope-carton-and-plasticity)。

- `examples/folded_cloth_drag.py` 使用同一张八层折叠布比较 Hybrid DAT 与全局 CCD。固定材料、驱动和 5×10 预算，使用 `--hz 30|60|120`，输出到新目录。

- `tests/test_solver_budgets.py` 验证生产预设、预算和 MPM 配置。
- `tests/test_mesh_hybrid.py` 验证两连杆与布料的网格绑定。该检查仅验证执行路径。
- Franka 冻结输入存放在 `experiments/contact/fixtures/franka-combined-thickness`，不依赖历史构建目录。默认倾斜控制器和 `--verify-setup` 都使用 unit 坐标、布料 FB 偏置和 5×10 预算。

- `tests/test_closed_chain.py` 验证浮动闭环、固定基座和带布料的四连杆。在相同初态去掉闭合边，检查开链确实会超出原关节误差界。
- `tests/test_contact_sites.py` 比较压缩和完整接触点列表的轨迹与支撑力，验证固定稀疏结构与每轮重建一致。
- `tests/test_pcg_packed.py` 在纯布和混合系统中逐项对比块内打包与协同网格的解、残差、历史和退出计数。

### 固定吞吐基准

在仓库根目录执行 `./benchmark`。Franka 和 G1 默认启用混合关节缓冲区（C 方案），保留求解器内部 AoS 布局。使用 `./benchmark --no-joint-io` 运行原始基线。无关节场景不受此开关影响。默认先跑夹压、旋转球和 Franka 的 17 项固定测试，再跑 G1 的 8 项测试。需要[本地预编译库](../../docs/build.md)和含 CUDA PyTorch 的运行环境。可用 `ENJADE_PYTHON=/path/to/python` 指定解释器。每次新建结果目录。

```sh
./benchmark
./benchmark --build --output results/before
./benchmark --compare results/before --max-regression 3
./benchmark --suite mesh
./benchmark --suite g1
```

`--build` 在已配置的 `build/cmake` 上先增量编译。默认输出在 `results/benchmark-时间-随机后缀`。总表 `summary.csv` 含总环境帧率、计时口径、轨迹和诊断摘要。对照时 `change_pct` 以指定目录为基准，`matches` 检查所有轨迹数组和求解记录。发现差异后会保留结果，列出变化项并以非零状态退出。默认列出全部吞吐下降项，按降幅排序。`--max-regression 3` 会在任意一项吞吐下降超过 3% 时返回非零状态。阈值由调用者指定，单次超限应同卡复测。原始 17 项的历史对照在 `mesh/summary.csv`。`--suite mesh --compare` 也接受原 `throughput.py` 生成的完整目录。比较时保持同一张卡和相近的外部负载。

G1 使用[固定自由跌落模型](fixtures/throughput/g1.npz)。每步 20 毫秒，FB、Hybrid DAT、解析运动界限，5×10 双早停，默认开启线搜索。使用 `./benchmark --suite g1 --no-g1-linesearch` 可复现关闭线搜索的对照。CUDA 事件计时包含记录，不含场景构建、图捕获和主机校验。逐环境检查初态及 100 帧的顶点位置、刚体姿态和迭代计数与单环境一致，只存第一份轨迹。末轮 DAT 记录取第一个环境。

| G1 窗口 | 环境数 | 计时区间 |
| --- | ---: | --- |
| same | 1、16、64、128、256、512 | 同相推进 100 步 |
| mixed | 128 | 按固定排列预推进 0 至 63 步，再同步推进 37 次单步，记录第 95 百分位耗时。计时后补齐 100 步 |
| stagger | 128 | 两段各环境不等长请求，总计每环境 100 步。第一段步数取环境编号乘 29 对 83 的余数 |

### G1 6D 解析自碰撞对照

`--g1-rigid6` 在同一个回放入口使用 6D 刚体、240 Hz、24 帧、位置目标 0、kp=20、kd=1 和固定迭代次数。沿用输入模型的碰撞排除、关节过滤和初态。该选项只适用于 `same` 窗口，要求关闭线搜索，不使用 12D Joint DAT 的终轮投影或早停。仿真记录、关节缓冲区与各环境一致性检查沿用原接口。运行前按[构建说明](../../docs/build.md)一起重建模型预处理和碰撞搜索 AOT。

以下示例只对冻结 G1 排除四对初始穿透。其他模型应按实际几何检查。原始 fixture 已关闭自碰撞，作为对照组。两个文件均不修改原有相邻关节规则。

```sh
export PYTHONPATH=src:.
out=$(mktemp -d results/g1-rigid6-XXXXXXXX)
python - "$out" <<'PY'
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from enjade import Model

model = Model.load("experiments/contact/fixtures/throughput/g1.npz")
assert not model.contact.self_contact and model.data.excluded_body_pairs is None
pairs = [("pelvis", side+"_hip_roll_link") for side in ("left", "right")]
pairs += [(side+"_elbow_link", side+"_wrist_pitch_link") for side in ("left", "right")]
model.data.excluded_body_pairs = np.array([
    sorted((model.body_id(a), model.body_id(b))) for a, b in pairs
], dtype=np.int32)
model.contact = replace(model.contact, self_contact=True)
model.save(Path(sys.argv[1]) / "filtered.npz")
PY
for mode in off on; do
    input=experiments/contact/fixtures/throughput/g1.npz
    if [ "$mode" = on ]; then input="$out/filtered.npz"; fi
    python -su experiments/contact/maximal_scalar/shared_scenes.py g1 \
        --production-impact "$input" --g1-rigid6 --impact-no-linesearch \
        --outer 5 --inner 10 --worlds 16 --check-replicas --joint-io --output "$out/$mode"
done
```

检查 `status.json` 的每个环境和 `trajectory.npz`，再对照 `timing.json`。调度使用的线程块数见 `execution.json` 的 `grid`。这组短窗口主要测量候选搜索开销。含真实接触和选择性重置的回归见 `tests/test_collision_search.py`。

### G1 ABD + Joint DAT 自碰撞长测

复用上面生成的 `$out/filtered.npz`，保持关节增益和初态。使用同一台机器和同一份 AOT，在新目录运行下列三组。默认关闭自碰撞时使用七分量终轮。开启自碰撞后，关节、地面和刚体对共用每个动态刚体一个运动比例的终轮 LP。`scalar` 组关闭自碰撞且使用相同的终轮参数化。中间各轮都使用 Joint DAT。通过 `dat.json` 核对求解状态和列数。

```bash
for hz in 50 240; do
    for mode in off scalar on; do
        input=experiments/contact/fixtures/throughput/g1.npz
        extra=()
        if [ "$mode" = on ]; then input="$out/filtered.npz"; fi
        if [ "$mode" = scalar ]; then extra=(--g1-scalar-final); fi
        python -su experiments/contact/maximal_scalar/shared_scenes.py g1 \
            --production-impact "$input" --impact-no-linesearch --outer 5 --inner 10 \
            --worlds 256 --joint-io --check-replicas --g1-steps 1000 --g1-hz "$hz" \
            "${extra[@]}" --output "$out/abd-$mode-$hz"
    done
done
```

这些参数只适用于 ABD 的 `same` 窗口。标准 `./benchmark` 仍使用原来的时间步、帧数和早停设置。

### G1 向量化重置

G1 向量化重置测试沿用上述固定模型和求解预算，单独运行，默认基准不变。用已设置好本地预编译库的环境执行。

```sh
for mode in reset phase; do
    PYTHONPATH=src:. python -su experiments/contact/maximal_scalar/shared_scenes.py g1 \
        --production-impact experiments/contact/fixtures/throughput/g1.npz \
        --impact-no-linesearch --outer 5 --inner 10 --worlds 512 \
        --inner-rtol 1e-4 --outer-speed .01 --g1-primitive-motion \
        --g1-window "$mode" --output "results/g1-$mode-$(date +%s)"
done
```

- `reset` 比较整段回放、逐步回放、空掩码和每步随机重置约 1%、5%、10%、25% 的环境。每步独立抽样，步内无放回。掩码提前放入显存。每步重置开销以 CUDA 事件计时。随机重置会改变落地前各帧的占比。
- `phase` 对比同时重置和随机打散各环境的初始帧。周期分别为 100 和 20 步，每个环境在计时段内经过相同的物理帧且重置次数一致。预推进不计时。

每组使用种子 724、725、726。检查每次重置前的全部设备时钟和错误码，核对各环境保留的轨迹与原生对照逐位一致。`timing.json` 保存各次测量，逐步数据、掩码和时钟保存在对应的 `.npz` 中。

`experiments/contact/throughput.py` 固定 2026-12-17 的 17 项生产测试。输入和历史数值保存在 [baseline.json](fixtures/throughput/baseline.json) 与同目录的网格、位置、速度、驱动文件中。原表将 Franka 8 环境同一次测量列了两次，这里只计一次。后续性能改动使用同一个入口，在同一台机器、相近外部负载下各测一次。新建输出目录，保留旧结果。

在仓库根目录，用有 CUDA PyTorch 的 EnJade 运行环境和当前 `build/native` 预编译库执行。PyTorch 用于按 GPU 时钟回放规定的运动边界。Franka 使用原有冻结模型及反馈控制器。

```sh
python -su experiments/contact/throughput.py --output results/timing-before
# 完成改动和当前内核重建后
python -su experiments/contact/throughput.py --output results/timing-after --compare results/timing-before
# 同样的固定预算和双早停阈值，改用三跳六邻居
python -su experiments/contact/throughput.py --pcg-radius 3 --output results/timing-hop3 --compare results/timing-after
```

默认 `--pcg-radius 0` 使用块 Jacobi。半径 1 至 3 使用稀疏近似逆，各工况均保留原预算。三跳六邻居按非对角块的范数、负迹和邻居对角强度选边，沿间接路径首次扩展时给两倍权重。只有排序分数使用舍入，局部求解读取原矩阵。短行按 32 个槽扫描，遇到长行重新按 128 个槽完整选边。超过构建或反向引用容量、局部求解失败时整次回退到块 Jacobi。切换算法前应一起重建 `solver_pcg`、`runtime_support` 和 AOT 清单。

多跳因子的缓存按协作网格需要的每个流式多处理器驻留块数选择。单块缓存 24 个矩阵块。双块且刚体自由度布局为 6、邻居上限为 6 时，缓存 7 个正向块和 5 个转置块。其余情况流式读取。转置行超出缓存时继续读取全部尾项。调度不会修改邻居、迭代预算或退出阈值。更新后需要重建 `solver_pcg` 和预编译清单。

| 工况 | 并发环境数 | 预算 | 计时 |
| --- | ---: | --- | --- |
| 单层整面夹压 31×31 | 64 | 15×20，固定及早停 | 300 Hz，预热 8 帧后计 32 帧墙钟 |
| 四层夹压 25×25 | 1 | 15×20，固定及早停 | 同上 |
| 四层夹压，缓存余量 1 μm | 2 | 15×20，固定 | 同上 |
| 五层旋转球，从 605、805、1005 帧开始 | 1 | 15×20，固定及早停 | 同上 |
| Franka 倾斜抓取首折 | 1、2、4、8 | 5×10 固定，1 和 8 另测早停 | 120 Hz，600 帧，CUDA 事件 |

- 各项均保留完整 VT/EE、Hybrid DAT 和线搜索。旋转球为 MinMap，其余为 FB。双早停使用 `outer_speed=0.01` 和 `inner_rtol=1e-4`。PCG 预算含历史种子，`pcg_updates` 只计之后的平均递推次数。
- `--cloth-only` 运行前 11 项。完整运行先验证夹压与旋转球，再验证 Franka 所有环境的首折搬运。每个环境都要完成全部帧，错误会终止本次运行。
- `summary.csv` 的 `fps` 是环境总帧数除以总计时。重复次数沿用原表。布料含窗口末同步。Franka 的 `wall_fps` 另计反馈控制在内的墙钟吞吐。两种计时不合并排名。每项的 `timing.json` 保留各次时长，`manifest.json` 保留输入与内核清单哈希。
- `change_pct` 对照 12 月 17 日历史成绩，`vs_reference_pct` 对照本次指定的参考目录。`positions_match` 比较每个环境首轮回放的完整位置序列与原存档的 SHA-256。数值算法调整可能影响轨迹，需同时检查早停统计、抓取抬升和漂移。该标记只表示逐位复现情况。

### 固定外轮、不同 PCG 预算的对照

使用 `--fixed-inner N` 运行 10 个固定外轮工况，布料保持 15 轮，Franka 保持 5 轮。所有场景的 PCG 预算统一为 N，含一次历史投影，不启用内外层早停。省略此选项仍执行原始 17 项。跨预算比较应使用同卡对应的 `fps` 和轨迹，`change_pct`、`positions_match` 仍指向 12 月 17 日旧预算的固定存档。不同预算的运行不使用 `--compare`。

```sh
python -su experiments/contact/throughput.py --fixed-inner 10 --pcg-radius 3 --output results/hop3-inner10
python -su experiments/contact/throughput.py --fixed-inner 20 --pcg-radius 0 --output results/jacobi-inner20
```

## Franka 常用回归

网格 Hybrid DAT 统一通过 `Simulation.capture_run()` 执行。多环境首折可加 `--first-fold-only --frame-timing --worlds 8 --execution concurrent`。默认固定预算。多环境首折在每个反馈帧批量计算机械臂逆运动学，各环境按自己的位姿、误差和收敛状态独立更新。单独核验 VT/EE 队列可加 `--audit-queues`，核验耗时不用于性能比较。早停参数会改变求解结果，详见[调度说明](../../docs/records/throughput.md)。

生产双折用 `.venv/bin/python experiments/contact/run_franka_gpu.py --tilted-fold --output NEW`。双折、中央抓持和 `run_franka_gpu.setup` 的默认 hybrid 使用同一个绑定入口。帧初保留上一帧的 anchor，惯性预测只初始化 trial。中间轮默认使用 maximal_jacobi，每个动态刚体一个比例，关节不等式参与配对消元。布点独立更新。中间轮随后执行点 DAT。Franka 仅末轮联合求解刚体和布点。G1 使用全动态球体和胶囊，地面位于 z=0，末轮按每个刚体七分量联合求解，关节仍受误差界约束。记录中的 `lp_objective` 表示目标，`lp_coordinates` 单独标明变量尺度。`--from-start-grasp jacobi-mm` 也进入同一个生产首抓入口。其他目标对照与 `--compare-grasp-slip` 单独用于诊断。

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
models and settings. Use `--impact-no-linesearch` only to reproduce the disabled control.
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

### Wuji 混合几何高接触回放

下面的命令使用 UniLab 已准备好的手和四面体球，按关节名称驱动，保留模型中的增益。
490 步依次包含下压、屈指、抬手和松开。计时和接触统计分开执行。

```sh
python experiments/contact/maximal_scalar/shared_scenes.py wuji \
  --production-impact ../UniLab/cache/enjade/wuji.npz --worlds 8 \
  --outer 8 --inner 5 --wuji-squeeze-mm 28 --wuji-hybrid --wuji-audit \
  --output results/wuji-mixed-28
```

共享边回归使用同一个启用球面自碰撞的四面体模型。将上面命令中的
`--wuji-squeeze-mm 28` 替换为
`--wuji-squeeze-mm 30 --wuji-distal-only --wuji-cache-capacity 65536 --check-replicas`。
相邻三角面可能同时报告同一条边。各环境必须在全部 490 帧内逐元素得到相同的
顶点位置和刚体位姿，否则命令失败。该检查仅保存首个环境的轨迹，保留所有环境的统计。
用两个独立输出目录复跑，比较两份 `trajectory.npz` 中的 `q` 和 `pose` 数组。

先将上面的 `--wuji-squeeze-mm 28` 换成 `--wuji-hold`，使用单独的输出目录做静置检查。
全部关节保持初始目标，球自由运动。490 步内任一环境质心水平位移超过 0.1 mm 会报错。
同时检查 `wuji_trace.csv` 中的 `hand_ball` 全程为零。
要单独检查掌心接触引起的运动，在 `--wuji-squeeze-mm 30` 后添加
`--wuji-lift-only`，保持所有手指的关节目标不变，只驱动垂直滑台。
用 `--wuji-squeeze-mm 27` 作短行程对照，检查实际是否接触。
计时轨迹和重置审计是两次运行，应在各自的轨迹内分析速度和接触时序。

使用新的输出目录分别测试 26、28 和 30 毫米。省略 `--wuji-hybrid`
和 `--wuji-audit` 可测试普通 Joint DAT。`commands.npz` 保存原始控制目标，
`wuji.json` 逐环境报告离地高度、停滞和体积统计。四面体翻转只记录。
`contact_rows.csv` 来自计时后重置回放的第一个环境，逐帧统计载荷非零的手球接触数和终轮 LP 行数。
该压力测试不评估策略抓取成功率。
额外使用 `--wuji-distal-only` 可以保持近端关节初始角，仅弯曲远端关节。
该工况与全指屈曲分别记录，避免仅以关节 LP 行数推断手球载荷。
远端屈指的高接触回放建议新旧版本同时设置 `--wuji-cache-capacity 65536`。
默认 32768 行搜索缓存可能溢出（错误码 5）。实际容量写入 `run.json`，
出现溢出的回放不能用来计算全程吞吐。

`--wuji-audit` 还会在计时外输出 `wuji_trace.csv`，每行来自同一次重置回放的同一帧。
区分搜索缓存、DAT 候选、受力接触和终轮 LP 行。球体自身的候选按顶点与三角形、
边与边分别规范化后检查重复。位移和球体尺寸使用毫米，球心为软顶点坐标均值。
`search_max_mm` 是该帧结束时保留的搜索运动量，不能当作整帧实际位移。
压力脚本可能把球挤出手掌，需结合球心轨迹判断工况是否有效。

### Sandwich adjoint

在安装可选依赖 CUDA PyTorch 与 Triton 的环境中运行。此选项只测夹压，沿用
`press1` 和 `press4` 的第 0 个环境、40 帧输入、完整 VT/EE、15×20 前向和 300 Hz。
单层只测一个环境，结果不能与 64 环境吞吐量直接比较。

```sh
.run-env/bin/python -su experiments/contact/throughput.py --sandwich-adjoint --output results/adjoint-new
```

对比原生轨迹和插入反向后的逐帧位置。末帧对上板施加竖直和水平平移，使用
±1、3、10 μm 中心差分核对同方向布料平均位置的导数。四帧检查对最后四帧同时
加相同偏移，求末帧均值。前向时间为预热后 32 帧墙钟均值。反向和预分配记录
分别给出 CUDA Graph 事件与普通调用计时。首次编译和图捕获不计入。记录分配
及同步单列。每组的 `run.json` 和 `gradients.json` 保存配置、输入哈希、计时和
差分结果，根目录 `manifest.json` 保存预编译库的清单哈希。

### Sandwich long horizon

```sh
.run-env/bin/python -su experiments/contact/throughput.py --sandwich-long --output results/sandwich-long-new
```

沿用上述夹压设置，保留 40 帧静止输入，再延长 560 帧。下板不动。每帧保存最后一次
装配和接触信息，反向从零开始做 5 步 PCG。静止夹持与上板水平往返 4 mm 两种场景，
分别对末帧布料自由顶点平均 X、Z 坐标求导。CSV 以反向时间排列，第 1 行数据对应
末帧命令和该帧之前的状态。state_gain 为自由顶点状态 (q, dt v) 的梯度范数除以
末帧种子范数。plate_x/y/z 是对上板整板平移的梯度。directions.json 比较运动场景中
早期 X 脉冲、末段 X 斜坡对末帧均值的反向导数和两档中心差分。

轨迹优化从静止开始，上板 XY 平移使用两端固定且端点速度为零的 14 段三次 Hermite
曲线。最小化后 560 帧布料平均 XY 位移到目标曲线的平均平方距离的一半。反向贯穿
全部 600 帧，在控制点空间按基函数 Gram 矩阵预调节方向。用原生前向确认下降，
最多更新 16 次，跟踪 RMSE 小于 0.025 mm 时提前结束。optimization.npz 保存目标、
接受的控制点、夹板与布料轨迹。control.json 和 replay.json 分别记录静止和优化后
开关记录功能的逐帧位置一致性检查。结果只适用于这两个场景和所测目标。

### Franka 首抓的关节梯度

使用上面的原生倾斜首抓及 SciPy、CUDA PyTorch 和 Triton。运行两个命令分别优化
和独立回放，输出目录须为新目录。

```sh
.run-env/bin/python -su experiments/contact/throughput.py --franka-adjoint --output results/grasp-new
.run-env/bin/python -su experiments/contact/throughput.py --franka-replay results/grasp-new --output results/grasp-check
```

420 帧、120 Hz、5×10 原生前向，反向每帧复用最后一次装配并从零做 5 步 PCG。
先保存反馈控制器发出的目标序列，再开环优化。重力补偿和手指预载仍在前向运行。
对 7 个转动关节和 2 个滑动关节的采样目标求近似梯度，含目标速度差分、关节阻尼历史
和预载斜坡内部的导数。冻结反馈规划器、重力补偿、摩擦状态切换、约束乘子和 DAT。
每个候选从完整重建的初态出发，检查未改指令前的顶点位置。这里还
逐位检查原生首抓和带记录的开环回放，以及优化后开关记录的全部顶点轨迹。

两个独立任务共用首抓的九点布角区域。grip.json 记录手指闭合量更新，第 96–144 帧
平滑施加两个偏移直至第 420 帧。只接受布角在手掌坐标系相对第 180 帧的均方根滑移
降低且峰值高度超过 180 mm 的试算。optimization.json 记录机械臂轨迹更新，固定手指，
以标称腕部雅可比的伪逆构造三条关节轨迹基，按最大梯度分量做坐标下降和回溯。目标为
第 197–396 帧布角在原轨迹上的正弦平方偏移，峰值 X 加 10 mm、Z 加 20 mm。布角到
指垫标记的距离须保持在 18 mm 内。两者均按实际前向损失接受更新。输出 grip.npz
及 optimized.npz 包含采样目标和轨迹。中心差分仅用于核对。独立回放检查各自的轨迹、
直接组合的指令及夹爪小扰动。单场景局部改善不能作为泛化验证。

### 四索象鼻写字

按 [Zeng、Shi 等人的论文图 12](https://arxiv.org/pdf/2603.16478#page=15) 在 EnJade 中独立搭建。
使用上文的 CUDA 环境、adjoint 可选依赖和 SciPy，在仓库根目录运行。每次选择新输出目录。

```sh
python experiments/contact/throughput.py --elephant both --letters SIGGRAPH --updates 22 --output results/trunk
python experiments/contact/throughput.py --elephant both --elephant-replay results/trunk --output results/trunk-check
```

可分别指定 `--elephant 6d` 或 `--elephant abd`。两者使用相同的固定三角网格墙和 168 个四面体组成的象鼻。
重力为零，摩擦系数为 0.035。基座沿法向推进 5.8 mm。四条索按路径长度和指令收短量计算单向张力，
两对拮抗索的差动控制从零开始。鼻尖的两个切向坐标仅用于损失和记录，不施加轨迹约束。
每字从同一初态跑 252 步，240 Hz，前 60 步定位，后 192 步跟踪等弧长采样的单笔字形。
重复的 G 复用同一组控制。逐字平移排版不计入物理模拟。

前向保留 VT/EE 和 5×10 预算，逐步保存最后装配的系统，反向固定 5 步 PCG。
索长、受力方向、拖曳项显式求导，接触使用冻结近似。梯度平滑后投影到控制范围，
回溯只接受误差下降且书写段始终有接触载荷的试步。
检查关闭伴随记录时基线及最终轨迹逐元素一致，检查最终轨迹的墙面穿透和单元翻转。
回放还沿初始负梯度以 0.05 mm RMS 扰动做中心差分，目标为各帧二维毫米误差平方和的一半。
该检查给出局部梯度偏差，不能由最终笔迹推断局部梯度精度。

每字 NPZ 中 `q` 和 `baseline` 为含初态的米制位置，`commands` 为四索收短量（米），
`target` 和 `loss` 为毫米制目标与历次 RMSE。`grad` 为各次反传的原始四索梯度，
`loads` 为法向载荷，`normal` 和 `forces` 分别为法向力向量与含摩擦的合反力，单位 N。

### 连续书写与换步

参考[作者主页的演示](https://ziqiu-zeng.github.io/homepage/figures/difffba26.gif)和[更新版论文图 17、18](https://arxiv.org/pdf/2603.16478#page=22)，添加 `--walking` 以单条轨迹在同一面固定墙上书写。可复现 6D 优化并在 ABD 下回放同一组指令。

```sh
python experiments/contact/throughput.py --elephant 6d --walking --updates 4 --output results/walk
python experiments/contact/throughput.py --elephant abd --walking --elephant-replay results/walk/6d/walk.npz --output results/walk-check
```

用 160 mm 长的四面体象鼻跟踪约 96 mm 高的字形。按目标预设根部位移和姿态，抬落与换步也由根部驱动。
鼻尖自由，整段仿真不重置。仅优化四索收短量，采用 5 步 PCG 对全部 6753 步反传，书写区间以外不加跟踪损失。
`walk.npz` 中 `q[1:,63]` 是世界坐标下的鼻尖位置（米），`ranges` 是与之对齐的左闭右开书写区间，
`base` 为鼻根九个顶点的预设位置。展示中的象身、步态、耳朵与尾巴使用程序动画，不参与动力学。

### 固定鼻根的两种实验

`--elephant 6d --fixed-root` 沿用上述静态摩擦墙，固定每个字的鼻根位姿，采用双向弹簧近似拉索。它从字形估计拉索初值，只有误差下降且始终有正载荷的试步才会被接受。

`--trunk-paper` 单独测试平面目标跟踪，见 [Zeng 等论文第 6.5.2 节](https://arxiv.org/pdf/2603.16478#page=21)。字形只进入损失。从四根索的静长开始，默认按上一窗口的平均收放速度外推四索指令。每字固定鼻根的 33 个顶点，抬落和侧移发生在字间。无重力、无接触面、无自碰撞，笔迹取三维鼻尖在目标平面上的投影。该实验不用于摩擦或接触验收。

```sh
python experiments/contact/throughput.py --trunk-paper --updates 20 --output results/paper
python experiments/contact/throughput.py --trunk-paper --paper-reference --updates 20 --output results/reference
python experiments/contact/throughput.py --trunk-paper --updates 0 --output results/rest
python experiments/contact/throughput.py --trunk-paper --elephant-replay results/paper/paper.npz --output results/replay
```

长度 2.617 m，709 个点、1972 个四面体，密度 1000 kg/m³，杨氏模量 100 kPa，泊松比 0.2。网格和字形独立构建。每根索有 10 段、20 个锚点。采用 EnJade 弹性步后再做六次耦合长度投影的分步方法，基于静态弹性刚度加 12 倍质量矩阵构造投影度量，柔度正则 1e-10。每步保留 93% 的旧速度，未单独添加抗扭项。没有复现原文的 PD 与 Fischer–Burmeister 耦合求解。鼻尖为末端截面中心节点。时间步长 0.01 s，前向 10×10，投影显式反传，弹性部分按最后装配矩阵做 5 次 PCG。

每个窗口最多 5 步，最多 20 次梯度更新，学习率从 3 起，拒绝后减半。默认最小化窗口内三维距离平方的均值，加上 0.02 倍各步四索指令变化量平方和的均值。变化量包含从上一窗口末帧到本窗口首帧的跳变。整窗三维跟踪 RMSE 小于 0.15 mm 时提前结束。此阈值用于早停，达到更新上限时仍可能超出。输出为仿真原始轨迹，未滤波。

使用 `--paper-reference` 复现上一版。窗口初值重复上一窗口最后一条指令，仅最小化三维距离平方的均值，均值小于 1e-4 m² 或末帧误差小于 12 mm 时提前结束。两种模式均按论文表 6 的逐字步数分配 1884 个书写步。总计 5220 步，所以转换段取 3336 步，正文标出的 3340 步与总数相差 4 步。每次转换包括回中、垂鼻、侧移、抬鼻和对准起笔。

`paper.npz` 记录每步结束的米制 `q`、目标 `target`、四索相对静长变化 `commands`、左闭右开的书写区间 `ranges` 和窗口记录 `trace`。记录的列依次为窗口起始下标、步数、初始三维跟踪均方误差、接受后的三维跟踪均方误差（均不含正则项）及试步数。回放按保存的指令重算整段轨迹，逐元素比较位置。基线设 `--updates 0`，不使用字形推算控制。运行环境和上文相同。

### 四索前馈与闭环回放

先用上面的默认优化生成 `results/paper/paper.npz`。以这一次无扰动仿真为基准，独立比较相同前馈补偿下开关反馈的表现。每次指定新的输出目录。

```bash
python experiments/contact/throughput.py --trunk-paper --elephant-replay results/paper/paper.npz --feedforward-only --output results/ff
python experiments/contact/throughput.py --trunk-paper --elephant-replay results/paper/paper.npz --feedback --output results/closed
python experiments/contact/throughput.py --trunk-paper --elephant-replay results/paper/paper.npz --feedforward-only --tip-pulse 10 --output results/ff-push
python experiments/contact/throughput.py --trunk-paper --elephant-replay results/paper/paper.npz --feedback --tip-pulse 10 --output results/closed-push
```

两种模式均先计算未补偿的三维残差（目标减去已记录的鼻尖位置）。书写时使用完整残差，起落笔两侧各 20 帧平滑过渡，移身阶段为零。前馈用当帧及前四帧的残差加权，再用静止构型的正则化索长雅可比伪逆映射成四索增量。五个系数为 `[1, -1.20, 0.19, 0.16, 0.065]`，针对本模型的 100 Hz 响应，在 SIGG 上拟合后取近似值。改变时间步长、材料或投影模型后宜重新验证。

`--feedback` 额外开启闭环。每步仿真前读取上一帧实测位置、速度，在鼻根坐标系计算参考减实测的误差。前两步仅用前馈。之后对位置误差、速度误差乘时间步长分别施加 0.55 和 0.32 的增益，积分逐步保留 98% 并累加 0.06 倍映射后的位置误差。积分分量限幅 35 mm，前馈增量和反馈增量分别限幅 45 mm，最终每根索相对静长的变化限制在 −0.30 至 0.55 m。默认回放不求导。使用下文的 --fit-tip-gains 可对反馈控制器求导。

`--tip-pulse` 在每个字写至四分之一时沿世界 y 方向施力 150 ms（可用 --tip-axis 改轴），总力以牛顿指定，均分到末端 33 个点。控制器不知道外力及其时序。比较扰动时，对照各自同模式无扰动的轨迹。输出 `commands` 为实际施加的指令，`pulse` 为逐步外力，`feedback`、`compensated`、`feedforward_taps` 记录控制模式。只给回放路径且不施力时，脚本仍检查原样回放与记录逐点相同。

### 改变鼻子仿真步长

`--trunk-dt` 以秒指定步长，可取 0.01（默认）、0.02、0.04、0.08。控制器每个仿真步更新一次，反向 PCG 仍用 5 步，优化窗口仍为最多 5 个仿真步，每窗最多更新 20 次。每个步长都从静长重新优化。以下示例用 20 ms。

```bash
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --updates 20 --output results/opt20
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --output results/closed20
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --tip-pulse 10 --output results/push20
```

在原始目标曲线上按阶段重采样并包含首尾点。按累计时间舍入阶段边界，每个边界最多偏离半步。速度保留率为 `0.93 ** (dt / 0.01)`，起落笔参考过渡约 0.2 s，松索时间 0.55 s。外力末步按覆盖比例取平均，保持指定冲量。前馈系数和离散 PID 增益仍用 10 ms 标定值，实际时间覆盖范围随步长改变。回放必须与记录的步长一致，旧记录默认 10 ms。大步长可能使换字期间的鼻尖响应滞后或导致严重网格形变，应单独检查，不能仅凭写字帧误差验收。

在 SIGGRAPH 整段实测中，20 ms 时闭环回放的 2610 帧均未翻转，笔迹连线对原曲线 RMSE 为 0.204 mm。40 ms 时第一次抬鼻结束后鼻尖仍低于中心约 1.19 m，起笔对准期间有指令达到限幅。80 ms 是失效对照，闭环无扰动的 652 帧中有 18 帧出现非正四面体体积，均在书写区间之外。脚本保留该数据用于诊断。

### 对任务空间反馈增益求导

从上面 20 ms 的原始四索优化结果开始。以下命令只用 SIGG 的侧推片段拟合增益，再从头回放全部八个字。第二条命令在竖直方向检验这组增益。对照实验省略增益参数，保留 `--feedback` 与相同的推力设置。

```bash
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --tip-pulse 10 --fit-tip-gains 4 --updates 12 --output results/learn20
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --tip-axis z --tip-pulse 10 --tip-gains 1.0103432305393618 0.5544693468270607 0.09514494916019449 --output results/test20
```

`--tip-gains` 按 P、D、I 顺序给出大误差下的增益。三维位置误差 e 在鼻根坐标系计算，权重为 `w = ||e||² / (||e||² + (0.0004 m)²)`。实际增益等于原始增益加上 w 倍两组增益的差。三轴共享一组参数，仍使用静止构型下的正则化伪逆映射到四索。控制器只读取测量和参考，不读取推力。未传增益参数时沿用固定 PID。

`--fit-tip-gains N` 固定前馈，取前 N 个字各自施力前三步至施力开始后约 380 ms 的片段，限制在本字内。起始位置和速度来自原始优化轨迹，片段起点积分归零。损失为三维跟踪误差平方和加上 0.65 倍误差二阶差分平方和，按总帧数归一化。每步对 PID 局部计算图反传，把位置、速度和积分的梯度传回上一步，每 7 步截断，弹性伴随固定做 5 步 PCG。梯度近似，试步仅在前向损失下降时接受。中心差分只用于检查初始方向。完整评估重新从初始状态开始，闭环状态跨窗连续。输出 gains.json 包含片段范围、中心差分、梯度、接受后的参数和损失，paper.npz 记录实际指令、推力轴、增益与过渡尺度。

### 构型相关的任务空间反馈

`--fit-tip-matrix N` 训练共享同一组基函数的 P、D、I 矩阵。N 表示参与拟合的前 N 个字。可用 `--tip-gains` 给出上一版标量控制器的大误差增益作为初始值和换字时的回退值。省略时使用固定 PID。示例沿用上述 20 ms 的原始优化结果，先用 SIGG 的侧推片段学习，再对全部字施加竖直推力。

```bash
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --tip-pulse 10 --fit-tip-matrix 4 --updates 14 --tip-gains 1.0103432305393618 0.5544693468270607 0.09514494916019449 --output results/matrix
python experiments/contact/throughput.py --trunk-paper --trunk-dt 0.02 --elephant-replay results/opt20/paper.npz --feedback --tip-pulse 10 --tip-axis z --tip-matrix results/matrix/gains.json --output results/matrix-z
```

每步观测上一步鼻尖与第 15 个轴向位置的截面中心（从鼻根 0 计到鼻尖 20），两点连线在鼻根坐标系中归一化。令 a 是鼻根轴向单位向量，b 是该连线方向在横截面内的投影，保留投影长度。每个矩阵采用五个基矩阵的线性组合，依次为 `aaᵀ`、`I−aaᵀ`、`abᵀ`、`baᵀ`、`bbᵀ`。绕根轴旋转时矩阵随之旋转。后三项体现构型变化，前两项允许轴向和横向增益不同。小误差和大误差各有 3×5 个系数，共训练 30 个参数，按前述误差权重插值。输出仍通过同一静态伪逆映射到四索。仅在书写时使用完整矩阵，起落笔前后各约 200 ms 平滑切换，移身阶段使用原标量控制器。

训练时位置伴随传回两个观测点，速度伴随只传回鼻尖。矩阵模式每 4 步截断一次反传，PCG 固定 5 步。梯度为近似值，更新需通过前向损失下降检查。该模式的 gains.json 中 fd 是沿初始单位梯度方向的中心差分，cosine 为空。matrix 数组的三个维度依次表示误差端点、P/D/I 和五个基矩阵，fallback 记录回退增益。将 matrix 最后一个维度的后 3 项置零可测量保留轴向与横向增益、关闭构型变化的效果。旧版标量参数和回放命令仍可使用。
