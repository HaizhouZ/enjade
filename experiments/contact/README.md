# 当前接触测试入口

## 生产入口

- `examples/solid_materials.py <新目录> <场景...>` 导出绳索、纸盒、FEM 和 MPM 固体的逐步状态。场景参数见[材料指南](../../docs/material-usage.md#rope-carton-and-plasticity)。
- `tests/contracts/test_resident_state.py` 和 `tests/test_mpm_separation.py` 分别验证 多环境常驻存储与重置、MPM 粒子动量传递与分离。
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

`--build` 在已配置的 `build/cmake` 上先增量编译。默认输出在 `results/benchmark-时间-随机后缀`。总表 `summary.csv` 含总环境帧率、计时口径、轨迹和诊断摘要。对照时 `change_pct` 以指定目录为基准，`matches` 检查所有轨迹数组和求解记录。若旧诊断摘要与本次仅移除新增 `contact_models` 字段后的摘要完全一致，`schema_change` 记录 `+contact_models`，仍保存本次完整摘要。已有字段值变化、字段丢失或轨迹差异会保留结果，列出变化项并以非零状态退出。默认列出全部吞吐下降项，按降幅排序。`--max-regression 3` 会在任意一项吞吐下降超过 3% 时返回非零状态。阈值由调用者指定，单次超限应同卡复测。原始 17 项的历史对照在 `mesh/summary.csv`。`--suite mesh --compare` 也接受原 `throughput.py` 生成的完整目录。比较时保持同一张卡和相近的外部负载。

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
