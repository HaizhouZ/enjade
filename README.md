# vertex_lab

TileLang VBD/AVBD 与 BSR＋burst。PCG 只保留 BSR 装配与 burst 求解，共用现有材料和接触基础设施；双状态以 trial 求解、以 DAT anchor 提交位置和速度。VBD 使用原生逐色 DAT；双状态 PCG 使用实际 trial-anchor 位移的动态半径 DAT。动态半径 DAT 在 `src/vertex_lab/retained_dat/`，旧独立 PCG、粗空间实验和历史测试产物已删除。

## 当前生产版本与交接

保留原生三角形接触通路及已验证的 AOT、材料装配、PCG/RF、BVH 优化。
旧独立 shape 调度已移除；解析 primitive 通过原接触与 DAT 框架接入，不使用 GJK。
`install_local_pcg` / `install_dual_state_local_pcg` 直接安装 BSR＋burst；native PCG 执行路径已移除。普通 `Simulation` 仍是独立的 VBD 入口。
多 world 使用现有单 world batch 调度；四面体和 condensed MPM 尚缺 BSR 装配，明确拒绝运行。
删除前后数值回归和性能状态见[性能记录](docs/records/franka-coacd-performance.md)，不能将旧 frozen BSR 验收当作当前完整场景的速度或质量保证。
当前状态、运行命令和待办见 [交接文档](docs/records/primitive-handoff.md)。

本机预编译产物位于 `src/vertex_lab/aot/artifacts`，运行时默认加载，不再依赖
`results/` 中的实验库。产物面向 sm_89，未纳入 Git；新设备需要显式离线构建。
完整构建、核心检查与 Nsight 性能复验命令见 [测试说明](tests/performance/README.md)。

## 当前 Franka 折布示例

```sh
PYTHONPATH=src .venv/bin/python examples/franka_fold.py --folds 2 --output results/franka-fold
```

当前已验证普通、近处胶囊和远处胶囊各1260帧；最新动态行更新与更新前轨迹逐位一致。
同输入稀疏/密集帧的 Nsight kernel 时间和为5.451/9.493ms；密集帧 CUDA event约9.43ms，尚未达到7ms。
接触邻接和BSR结构按变化行更新，PCG仅读取有效条目；数值力和刚度仍每轮更新。

## 历史抓取输入与诊断

下面的 core/soft 高刚度输入包含四面体，当前 BSR 装配不支持，PCG命令保留作历史复现说明，不能作为当前运行或验收入口。VBD示例不受此限制。

保留本机 `data/` 中的模型、运动输入和原始抓取快照；这些数据由 `.gitignore` 排除，不随源码提交。

```sh
# VBD 旧场景示例；材料输入不同，不能直接当作下面 PCG 的同参数对照
.venv/bin/python scripts/simulate_grasp.py --scene data/original-grasp-v3 --worlds 8 --sweeps 50 --substeps 1 --output results/vbd-grasp

# 默认历史高刚度抓取输入，当前双状态 local PCG：20×5、RF、dt=1/120、单 world、204 帧
.venv/bin/python scripts/simulate_dual_local_pcg.py --output results/dual-grasp

# 同一物理输入，显式改变 world 数；不得混用单 world 的验收结论
.venv/bin/python scripts/simulate_dual_local_pcg.py --worlds 8 --output results/dual-grasp-w8

# 渲染已保存的 anchor 轨迹
.venv/bin/python scripts/render_dual_state_grasp.py results/dual-grasp
```

双状态 PCG 的唯一默认输入是受版本控制的 [high-stiffness-v1.json](configs/grasp/high-stiffness-v1.json)，来源哈希不匹配时拒绝运行。它从保留的 core/soft 场景恢复旧 r119/r126 实验中生效的参数；所有材料配置在创建仿真前完成，推进过程中没有隐藏覆盖。

| 参数 | 历史高刚度基线有效值 |
|---|---:|
| 膜模量 / 泊松比 | 400 N/m / 0.25 |
| 膜绝对阻尼系数 | 1.0666667e-4 |
| 弯曲刚度 D | 7.1111111e-5 N·m |
| 弯曲绝对阻尼 | 保持原 D=7.1111111e-7、阻尼时间 5e-4 s 的系数，不随 D 放大 |
| 初始接触刚度 / beta（SI） | 100 N/m / 10000 |
| 指布摩擦 / 地面摩擦 | 1.6 / 0.2 |
| 指布接触阻尼 / 地面接触阻尼 | 2 / 0 |
| 软层 Young / 材料阻尼 | 0.3 MPa / 10 Pa·s |

**“高刚度”不是膜模量 4000 N/m。** `data/grasp-core-soft-cloth` 是历史构造输入，不是已应用覆盖后的基线；`data/grasp-pcg-20x5` 是错误回归中的软弯曲实验，也不是基线。物理参数改动必须使用新 profile id。`--profile other.json` 和 `--scene path` 互斥，后者始终标记为 `custom-scene`，不冒充基线。

RF 默认开启，`--no-residual-forwarding` 显式关闭。RF 每帧清空、跨 outer 复用未完成方向；`inner=5` 包含一次复用方向的矩阵作用与四次普通 PCG。没有粗修正或跨帧 trial 持久化。默认预算只由配置文件提供，命令行覆盖会记录在输出中。

每次输出包含完整有效 `model.npz`、`motion.npz`、`run-config.json`（物理参数、数组哈希、最终预算、代码身份）、anchor/trial 轨迹及独立 `assessment.json`。报告和视频标识 profile；渲染会检查保存的配置与输入是否被修改。204 帧运行完成后自动验收，抓取失败返回非零退出状态，短轨迹标为未评估。当前抓取指标只检查 world 0。**恢复历史输入不等于恢复旧求解器，也不等于当前抓取已经通过**；该历史结果使用当时的原生 LocalPCG 和动态半径 DAT，不代表当前 BSR 后端支持此输入。

2026-10-02 恢复输入后的首次默认预算回归（`results/grasp-high-stiffness-v1/run-1`）：完整运行 204 帧，保持阶段 49/49 帧双侧受载，抓取区域最低高度 242.44 mm；但第 135–138 帧 anchor 出现四面体翻转，最多 6 个，因此完整验收失败。该记录不能称为无异常通过，也尚未证明翻转原因。

`scripts/build_core_soft_gripper.py` 和 `scripts/configure_grasp_cloth.py` 保留夹爪与布料输入构造；`scripts/render_grasp_iterations.py` 保留 VBD 抓取分析和渲染。

## 核心检查

```sh
.venv/bin/python tests/grasp/check_vbd_dat.py
.venv/bin/python tests/grasp/check_input_profile.py
.venv/bin/python tests/performance/check_bsr_only.py --output results/bsr-only/contract.json
.venv/bin/python tests/performance/check_contact_sources.py
.venv/bin/python tests/performance/check_row_capacity.py
```

检查抓取状态归属、动态半径绑定、接触发布和 CUDA Graph 重放。分项计时使用 Nsight，整帧 CUDA event 单列报告；不混用两种口径。

运行需要 CUDA Torch 和安装好的原生库；TileLang 0.1.14 和 nvcc 仅用于显式离线构建。渲染需要 NumPy、Pillow、ffmpeg；交互查看需要可选的 viser。安装求解路径须在首次推进或图捕获之前完成；重置或替换模型后须重新安装。

[抓取输入身份](docs/contracts/grasp-input.md) · [运行流程](docs/contracts/runtime.md) · [Local PCG](docs/contracts/local-only-pcg.md) · [双状态](docs/contracts/dual-state-local-pcg.md) · [动态半径 DAT](docs/contracts/dynamic-radius-dual-local-pcg-experiment.md) · [RF](docs/contracts/local-pcg-residual-forwarding.md) · [材料与接触数学](docs/math/per-color.md)

## 代码分工

- `compact_local.py`：原生材料遍历与接触装配。
- `compact_local_pcg.py`：安装 BSR＋burst；`burst/live.py`、`burst/bsr/`：动态行、装配与求解。
- `dual_state_local_pcg.py`：trial/anchor 生命周期。
- `retained_dat/`：动态半径 DAT 接入和实现。
- `burst/bsr/burst.cu`：PCG 与跨 outer 的 RF 方向复用。
- `tests/grasp/`：抓取核心检查。

求解器源码位于 `src/vertex_lab/`；求解参数和材料模型不由清理操作改变。
