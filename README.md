# vertex_lab

TileLang VBD/AVBD baseline：**compact2 双线程 local＋slots 接触＋nonlocal 流水线**。只保留这一套实现；megakernel 和其他实验分支、对照开关及历史生成结果已删除。

每个子步执行预测、搜索、接触更新，以及逐色 local → DAT → apply；末色合并顶点完成，之后更新 self dual。材料在当前迭代位置非线性装配；FP16 参数存储、FP32 计算，各输入独立拥有材料与状态。各 kernel 直接使用参数化 TileLang 和共用 `T.macro`，拓扑规划只产生数据，无手写源码生成器。Newton/Moto 只提供历史参考，不参与运行。

## 运行

```sh
.venv/bin/python scripts/simulate.py --scene cloth --viser
.venv/bin/python scripts/simulate.py --scene tet --steps 180 --output results/tet
.venv/bin/python scripts/simulate_grasp.py --worlds 8 --sweeps 50 --output results/grasp
```

依赖 CUDA Torch、TileLang 0.1.14 和 nvcc；viser 为可选依赖。当前 GPU 后端为 CUDA，不声称 Metal/WebGPU 已可运行。已有场景输入保留在忽略目录 `data/`。

`Simulation(models, dt, sweeps, substeps)` 使用唯一 baseline。`World` 支持目标、外力、材料/接触参数编辑；`Simulation` 支持图捕获、reset 和拓扑替换。当前保留的流水线要求 self-contact 搜索拓扑；不会回退到已删除实现。容量溢出或非有限状态使子步失败。

## 检查与性能

```sh
.venv/bin/python scripts/guard_gpu_check.py --timeout 60 --setup-timeout 240 --min-available-gib 2.5 .venv/bin/python tests/check_baseline.py
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output=results/baseline/profile .venv/bin/python scripts/profile_baseline.py
```

`tests/check_baseline.py --lifecycle` 额外检查尾批次、无 plane、材料编辑和拓扑替换。

性能只用 Nsight。`profile_baseline.py` 的样本是连续动态子步，不是同状态恢复样本，不能直接与历史配对测试混用。

历史真实抓布帧、8×6603 顶点、dt=1/480、50 sweeps：完整 GPU 子步中位数 **25.769 ms**，3009 次 kernel 调用，合计约 **310.45 world-substeps/s**。这是清理前的 Nsight 记录，不是新测速，远未达到 8000 目标。一次子步通过不代表长程抓取保持。

[流程契约](docs/contracts/runtime.md) · [材料与接触数学](docs/math/per-color.md) · [历史 baseline 测量](docs/records/baseline-profile.json) · [清理记录](docs/records/full-pipeline-profile.md)
