# Vertex Lab

GPU 物理仿真库：CUTLASS CuTe DSL 材料与接触内核、BSR+PCG/RF，以及 trial/anchor 双状态 DAT。
支持布料、刚体、关节和接入同一求解器的 MPM Lite。运行时加载预编译内核，
不作 JIT 回退。

当前为 **0.1.0 开发版**，支持 Linux、NVIDIA GPU 和 CUDA 后端。尚未公开发布到
PyPI/conda；功能范围、已知限制和发布检查见[发布状态](docs/release.md)。

## 构建与安装

需要 Python 3.11+、CUDA Toolkit 13+（含 nvcc）、C++ 编译器和 Clang 22+；
CUDA 13.3 需要 Clang 22 的 CUDA 支持。离线构建使用 CUTLASS CuTe DSL 4.6.1，
默认 GPU 目标为 `sm_89`，须与运行设备一致。构建命令和 CPU 并行限制见
[构建说明](docs/build.md)。

目前不提供自动下载内核或跨 GPU 架构回退。

## 最小示例

安装后可在源码目录以外运行，无需外部模型或资产：

```python
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation, SolverSettings

model = cloth(9, height=0.05)
sim = Simulation(
    [model], dt=1 / 120, sweeps=20,
    solver_options=SolverSettings(inner=5, residual_forwarding=True, dat_max_passes=8),
)
run = sim.capture_run()
run.launch(10)
status = run.result()  # 显式等待和读取结果
assert status["error"] == 0, status
positions = sim.worlds[0].positions()  # 显式导出到主机
```

`run.launch()` 后，时钟、控制、物理推进和错误停止在GPU执行。模型准备与资源分配在
捕获前完成；同输入multiworld复用不可变计划，状态独立。`record=N` 可在设备保存轨迹，
结束后显式导出。reset 或重建使旧 run 失效。
需要逐帧从主机更新控制时，在循环前调用一次 `sim.enable_graph()`，每帧更新已有控制缓冲区并调用
`sim.step()`。每步同步返回，沿用同一张图。reset 后缓冲区会重建，需要再次捕获。

生产求解器只有BSR+PCG。普通DAT使用从零开始的有限轮传播；`dat_max_passes` 控制最大轮数。
`affine_bodies=True, joint_dat=True` 对 ABD 关节树启用最大坐标 Jacobi。Hybrid 的预测与中间轮仅收紧上界和分配剩余间隙，末轮使用完整 dual simplex。`linesearch=True` 启用统一trial线搜索。
两者有明确的输入限制，默认关闭，不会在不支持的输入上静默切换算法。
Franka 的 hybrid DAT 通过 `SolverSettings(affine_bodies=True, joint_dat=True, point_dat=True, dat_max_passes=8, hybrid_dat_coordinates="unit")` 选择。双折场景使用五轮动力学迭代、十次 PCG 预算，并设置 `cloth_only_fb_offset=True`。用 `sim.capture_run(...)` 执行，`sim.dat_report()` 读取调度配置；需要分支计数时在创建仿真前设置 `record_dat_stats=True`。发布时将配套原生库放入 `VERTEX_NATIVE_DIR/hybrid_dat`，CMake 安装时会将整组库随包交付。

实验性 CuTe hybrid DAT 可在相同配置中显式设置 `hybrid_dat_backend="cute_experimental"`。它尚未进行数值或性能验证，入口限定单 world、水平平面、非解析碰撞几何以及模型层支持的旋转／平移关节树（包括世界父根关节）；DAT 统计和布料专用 FB 偏移尚不支持。中间轮和末轮均接入本仓库 CuTe AOT，筛选保留的原始行及盒界验收通过后才发布；工作区耗尽或求解失败会锁存状态。默认 `hybrid_dat_backend="native"` 不变。实验入口复用普通 AOT 生成绑定，并核对普通与 hybrid 清单及产物散列；更新 hybrid 模块后须同时刷新 `hybrid_dat_kernels` 和 `cute_kernels` 清单。

多world线搜索沿用同一入口：`Simulation(models, batch_execution="concurrent", solver_options=SolverSettings(linesearch=True))`。
各world独立选择步长，在独立GPU流上推进；没有跨world最小步长归约。

## 使用与验证

- [材料和布料](docs/material-usage.md)
- [URDF、关节和Franka示例](docs/robot-usage.md)
- [MPM Lite](docs/mpm-lite-usage.md)
- [当前算法规范与数学索引](docs/README.md)
- [回归测试与性能测量](tests/performance/README.md)

Franka示例需要源码附带资产和 `robot,test,render` 可选依赖；ffmpeg用于视频导出：

```sh
PYTHONPATH=src python examples/franka_cloth.py --output results/franka-cloth
PYTHONPATH=src python examples/franka_fold.py --folds 2 --output results/franka-fold
```

折布控制规划属于示例层，包含主机计算；需要纯设备连续推进时，用预先准备的
`JointTrajectory` / `RecordedJointTrajectory` 配合 `capture_run()`。
整帧耗时、固定帧核时间、候选数量和物理验收是不同指标，不能互相替代。

## 源码结构

| 目录 | 职责 |
| --- | --- |
| `common/` | 原生Tensor、流与图接口、公共数据结构 |
| `model/` | 模型、材料、刚体、关节与MPM对象实现 |
| `contact/` | BVH、接触几何、身份与历史、DAT |
| `assembly/` | BSR结构与材料／接触数值装配 |
| `solver/` | PCG/RF、线搜索、trial/anchor与设备推进 |
| `aot/` | 声明发现、离线编译、产物校验与加载 |

CMake 按模块将 CuTe 入口及变体链接为原生库。PCG 使用原生 cooperative launch，
`common/grid_sync.cu` 通过 CUDA cooperative groups 提供网格同步。
历史实验与调试证据归入 `docs/records/`，不构成备用生产路径。
