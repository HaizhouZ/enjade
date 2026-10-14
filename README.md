# vertex_lab

TileLang VBD/AVBD 与原生 CUDA BSR＋PCG。PCG 使用唯一的 BSR 装配和 RF 求解实现，共用现有材料和接触基础设施；双状态以 trial 求解、以 DAT anchor 提交位置和速度。VBD 使用原生逐色 DAT；双状态 PCG 使用实际 trial-anchor 位移的动态半径 DAT。动态半径 DAT 在 `src/vertex_lab/contact/dat.py`，旧独立 PCG、粗空间实验和历史测试产物已删除。

## 当前生产版本

保留原生三角形接触通路及已验证的 AOT、材料装配、PCG/RF、BVH 优化。
旧独立 shape 调度已移除；解析 primitive 通过原接触与 DAT 框架接入，不使用 GJK。
`install_local_pcg` / `install_dual_state_local_pcg` 直接安装 PCG；旧 matrix-free PCG 执行路径已移除。普通 `Simulation` 仍是独立的 VBD 入口。
多 world 使用现有单 world batch 调度；四面体和 condensed MPM 尚缺 BSR 装配，明确拒绝运行。
删除前后数值回归和性能状态见[性能记录](docs/records/franka-coacd-performance.md)，不能将旧 frozen BSR 验收当作当前完整场景的速度或质量保证。

源码目录运行时默认加载 `build/native/`；安装后的 wheel 加载包内原生库，运行时不编译。
使用 `python -m build --wheel` 统一构建 TileLang 和 CUDA 库，默认目标 sm_89。详见[构建说明](docs/build.md)。
完整构建、核心检查与 Nsight 性能复验命令见 [测试说明](tests/performance/README.md)。

## 当前 Franka 折布示例

```sh
PYTHONPATH=src .venv/bin/python examples/franka_fold.py --folds 2 --output results/franka-fold
```

动态行更新版本已验证普通、近处胶囊和远处胶囊各1260帧，轨迹与更新前逐位一致；后续文件整理另验证了182帧前后逐字节一致。
同输入稀疏/密集帧的 Nsight kernel 时间和为5.451/9.493ms；密集帧 CUDA event约9.43ms，尚未达到7ms。
接触邻接和BSR结构按变化行更新，PCG仅读取有效条目；数值力和刚度仍每轮更新。

当前未解决：小型双层布 PCG 首帧 diagnostic 间歇失败；历史输入测试的地面摩擦预期与配置不一致；已有接触 ID 重新出生时的历史归属仍待核对。证据与状态见[任务记录](docs/records/franka-coacd-performance.md)，不因文档清理视为解决。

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

## 源码目录

`src/vertex_lab/` 按以下六类归属组织；包根目录只保留 `__init__.py`。

| 目录 | 职责 |
|---|---|
| `common/` | 公共字段、数据打包、数学工具、查看工具 |
| `model/` | FEM/布料、刚体、关节、primitive、MPM 的模型输入、材料与对象专属实现 |
| `contact/` | 通用接触几何、BVH/DAT、筛选、统一身份与历史维护 |
| `assembly/` | 通用材料/接触装配、支撑索引、BSR 矩阵结构与写入 |
| `solver/` | PCG/RF、VBD 调度、trial/anchor 状态推进与停止条件 |
| `aot/` | 编译策略、预编译清单、构建、加载与参数绑定 |

PCG 只有 `solver/pcg.py` 与 `solver/pcg.cu` 这一套实现，没有后端选择或旧名称转发。
`assembly/` 只有 7 个实现文件：`plan.py`、`local.py`、两份 TileLang 装配文件及 `bsr/` 下三份 CUDA/header。CSR 形式的邻接索引用于查询关联项，不是另一套矩阵求解器。
`assembly/bsr/` 持有装配 CUDA 源文件；根目录 `CMakeLists.txt` 统一构建装配、求解和 TileLang 库，产物位于 `build/native/`。
动态半径 DAT 已展开到 `contact/dat.py`、`dat_search.py` 和 `dat_*.py`，不再有 `retained_dat/` 子目录。已禁用的 MPM–FEM 耦合按用户要求暂留在 `model/`，本次不恢复它。

运行入口使用 `vertex_lab.solver.runtime`；模型使用 `vertex_lab.model.model`、`vertex_lab.model.modeling`。
脚本、示例、测试和 AOT 操作清单同步使用新路径；不保留旧导入路径兼容层。


接触目录只有 26 个实现文件（另有包入口），按以下职责阅读：

| 文件 | 职责 |
|---|---|
| `contact_state.py` | slot/历史、响应发布、角点邻接与面积权重的主机侧管理 |
| `search.py`、`pipeline.py` | VBD 的候选缓存与逐色 DAT 调度 |
| `dat.py`、`dat_search.py` | PCG 的动态半径搜索与相对运动接受 |
| `morton.py`、`spatial.py`、`search_guard.py` | 空间拓扑、BVH refit、查询与缓存覆盖判定 |
| `contact_*.py` | 几何、统一身份、历史更新和有序支撑发布 |
| `dat_*.py`、`vbd_dat.py` | 动态 DAT 与 VBD DAT 的各自数值实现 |
| `shape*.py`、`primitive_geometry.py` | 解析形状距离、运动界和接触系数 |

VBD 与动态 DAT 中精度、单位或截断规则不同的函数继续分开；只有完全相同的辅助计算共用定义。

文件按职责命名，不使用 `tile_` 前缀。主机管理与编译器依赖分开：如 `contact/dat_search.py` 管理搜索，`contact/dat_queries.py` 定义 GPU 查询；`solver/runtime.py` 管理运行，`solver/integration.py` 定义推进核。
公共编译期视图在 `common/types.py`，由宏展开消除，不创建 GPU 结构体副本。DAT 接受状态、搜索缓存、刚体状态与材料装配按命名视图传递；原生 kernel 的张量 ABI 仍显式声明。
小模块按职责归并：world/warp 辅助归 `common/device.py`，存储快照/顶点排列归 `common/packing.py`；刚体参考几何归 `model/body_math.py`，关节几何归 `model/joint.py`，材料历史归 `model/material_tables.py`，MPM sand 计算归 `model/mpm_kernels.py`；apply、dual state、convergence 各自收拢在 solver 同名文件，PCG 安装归 `solver/pcg.py`。
