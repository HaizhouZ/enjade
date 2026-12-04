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

通用入口为 `Simulation` 和 `SolverSettings`。普通场景默认使用 BSR + PCG 和两轮 DAT，不要求模型具有关节。带关节的网格机器人与布料使用同一个生产预设：

```python
from vertex_lab.solver.runtime import Simulation, SolverSettings

settings = SolverSettings.mesh_hybrid(cloth_only_fb_offset=True)
sim = Simulation([model], dt=0.01, sweeps=5, solver_options=settings)
```

预设开启 ABD、线搜索、10 次 PCG、8 轮最大坐标 Jacobi、关节和点 DAT。预测不执行额外点投影，中间轮执行点投影，末轮联合求解完整 LP。默认坐标为 `unit`，目标为位移。仅在使用布料 FB 偏置的场景显式传入 `cloth_only_fb_offset=True`。当前网格路径支持单个 z=0 水平面、独立布点和刚体间的转动或移动关节。并发模式为每个 world 绑定独立求解器。

用 `sim.dat_report()` 查看路径，创建时传入 `record_dat_stats=True` 可读设备统计。通过 `sim.effective_pcg_options` 查看逐批实际配置。MPM 不支持 residual forwarding，会明确警告。仅做对照时使用 `SolverComparison`，例如 `SolverSettings.mesh_hybrid(comparison=SolverComparison(hybrid_final_ubt=True))`。全局 CCD 与 Hybrid DAT 互斥。

Hybrid DAT 使用 CuTeDSL，在计算图捕获前编译。启用 `cloth_only_fb_offset=True` 时，可用 `cmake --build build/cmake --target cloth_fb_kernels -j1` 从源码编译 `build/native/hybrid_dat/any.so` 和 `recovery.so`。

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
