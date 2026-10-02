# vertex_lab

TileLang VBD/AVBD 与原生 local PCG。PCG 使用 VBD 的 compact 材料遍历和接触基础设施；双状态以 trial 求解、以 DAT anchor 提交位置和速度。VBD 使用原生逐色 DAT；双状态 PCG 使用实际 trial-anchor 位移的动态半径 DAT。动态半径 DAT 在 `src/vertex_lab/retained_dat/`，旧独立 PCG、粗空间实验和历史测试产物已删除。

## 抓取

保留本机 `data/` 中的模型、运动输入和原始抓取快照；这些数据由 `.gitignore` 排除，不随源码提交。

```sh
# VBD
.venv/bin/python scripts/simulate_grasp.py --worlds 8 --sweeps 50 --substeps 1 --output results/vbd-grasp

# 当前双状态 local PCG：动态半径 DAT、RF、dt=1/120、20×5、204 帧
.venv/bin/python scripts/simulate_dual_local_pcg.py --worlds 8 --outer 20 --inner 5 --residual-forwarding --dt 0.008333333333333333 --frames 204 --cache-capacity 1048576 --output results/dual-grasp

# 渲染已保存的 anchor 轨迹
.venv/bin/python scripts/render_dual_state_grasp.py results/dual-grasp
```

RF 每帧清空、跨 outer 复用未完成方向；`inner=5` 包含一次复用方向的矩阵作用与四次普通 PCG。没有粗修正或跨帧 trial 持久化。省略 `--residual-forwarding` 关闭 RF；运行脚本保留输入模型的材料与长度单位，输出包含 anchor 和 trial。完成运行不代表抓取成功。

`scripts/build_core_soft_gripper.py` 和 `scripts/configure_grasp_cloth.py` 保留夹爪与布料输入构造；`scripts/render_grasp_iterations.py` 保留 VBD 抓取分析和渲染。

## 核心检查

```sh
.venv/bin/python tests/grasp/check_vbd_dat.py
.venv/bin/python tests/grasp/check_dual_local_pcg.py --worlds 8 --residual-forwarding --dt 0.008333333333333333 --output results/grasp-check.json
```

检查抓取状态归属、动态半径绑定、接触发布和 CUDA Graph 重放。性能计时只使用 Nsight。

需要 CUDA Torch、TileLang 0.1.14 和 nvcc。渲染需要 NumPy、Pillow、ffmpeg；交互查看需要可选的 viser。安装求解路径须在首次推进或图捕获之前完成；重置或替换模型后须重新安装。

[运行流程](docs/contracts/runtime.md) · [Local PCG](docs/contracts/local-only-pcg.md) · [双状态](docs/contracts/dual-state-local-pcg.md) · [动态半径 DAT](docs/contracts/dynamic-radius-dual-local-pcg-experiment.md) · [RF](docs/contracts/local-pcg-residual-forwarding.md) · [材料与接触数学](docs/math/per-color.md)

## 代码分工

- `compact_local.py`：原生材料遍历与接触装配。
- `compact_local_pcg.py`、`tile_local_pcg.py`：local PCG 与矩阵作用。
- `dual_state_local_pcg.py`：trial/anchor 生命周期。
- `retained_dat/`：动态半径 DAT 接入和实现。
- `local_residual_forwarding.py`、`tile_local_rf.py`：跨 outer 方向复用。
- `tests/grasp/`：抓取核心检查。

求解器源码位于 `src/vertex_lab/`；求解参数和材料模型不由清理操作改变。
