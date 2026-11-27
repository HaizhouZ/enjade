# 回归与性能测量

从仓库根目录运行；先按[构建说明](../../docs/build.md)构建原生库。
源码默认使用 `build/native/`，wheel使用包内产物。缺失库直接报错，没有运行时编译。
测试中的NumPy/SciPy是独立参考计算；不进入生产GPU路径。

`python tests/check_cute_integer.py` 检查运行时高位整数的接触哈希与无符号排序，
包含非二次幂表容量和重复键。该诊断单独编译一个复用生产函数的小内核，
不改变生产 AOT 路径；输入从 GPU 张量加载，防止常量折叠掩盖符号错误。

## 发布检查

```sh
python tests/check_aot_build.py
python tests/check_docs.py
PYTHONPATH=src:. python tests/performance/check_native_runtime.py
PYTHONPATH=src:. python tests/performance/check_gpu_preparation.py
PYTHONPATH=src:. python tests/performance/check_model_preparation.py
PYTHONPATH=src:. python tests/performance/check_device_run.py
PYTHONPATH=src:. python tests/robot/check_joint_block_solver.py
PYTHONPATH=src:. python tests/robot/check_joint_block_normals.py
PYTHONPATH=src:. python tests/robot/check_joint_block_live.py
PYTHONPATH=src:. python tests/body/check_affine_primitive.py
PYTHONPATH=src:. python tests/motosim/check_dat_refine.py
PYTHONPATH=src:. python tests/motosim/check_relative_dat.py
PYTHONPATH=src:. python tests/performance/check_mixed_linesearch.py
```

这些测试使用仓库内夹具或现场构造输入。关节块LP与HiGHS、几何/FK和普通DAT
分别对照；还需检查完整场景，不能用内核通过替代抓取或运动质量验收。
安装包测试必须用独立虚拟环境，并去掉源码和产物覆盖变量：

```sh
env -u PYTHONPATH -u VERTEX_NATIVE_DIR -u VERTEX_KERNEL_LIBRARY \
  build/release-venv/bin/python tests/check_installed.py
```

`tests/grasp/check_input_profile.py` 等历史抓取诊断依赖本机 `data/`；
真实Franka保存输入和部分性能探针依赖 `results/`/`build/` 快照。
这些是显式外部测试数据，不属于干净安装的基本检查。

## 完整Franka成本

唯一维护入口：`production_cost.py`，20×5、RF、统一线搜索、关节块DAT、8轮最大传播。
默认读取本机保留的 `results/franka-double-fold/run1/`，可用 `--input` 提供另一份
同格式模型与运动输入。必须保证对照双方输入SHA相同。

```sh
PYTHONPATH=src:. python tests/performance/production_cost.py \
  --input results/franka-double-fold/run1 \
  --output results/production-cost/current.json
```

分别报告首次折叠1–600、第二次601–1260、密集释放1081–1260及全程。
一次完整预热后测三次；失败运行不排名。`--record` 单独保存轨迹，不与性能跑混用。
物理规则、接触轨迹或迭代预算不同，不能把整帧时间之差直接称作kernel开销。
最近验证及未解决项见[发布状态](../../docs/release.md)。

## 分项归因

安装 `.[profiling]` 获得NVTX阶段标签；Nsight另行安装。
`profile_scenes.py` 捕获真实工作流，可从同一完整状态恢复后反复测量：

```sh
PYTHONPATH=src:. nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=graph \
  --force-overwrite=true -o results/profile \
  python tests/performance/profile_scenes.py --case franka_cloth \
  --prefix 299 --frames 1 --repeats 40 --output results/profile-scene
```

命令行具体选项以 `--help` 为准。整图时间和节点归因分开采集；核时间和、
整帧墙钟、L2硬件计数器、候选数分别报告。核对完整调用数，避免NVTX结束时间
截掉尾部GPU工作。降低候选数不等于同比降低实际接触或L2流量。

### Zero-force soft assembly

`check_zero_force_assembly.py --output <report.json>` checks the exact contributing
corner subset in current mesh/analytic and area-weighted cases. It verifies
loaded → zero-force → loaded reactivation, history ownership, and poisoned
zero-force payload isolation. The retired pre-compaction binary and ABI adapter
are no longer required; this test does not claim old/new binary equivalence.
The full `production_cost.py` run remains necessary: reduced contact traversal alone
does not establish a whole-frame speedup.

Multiworld线搜索隔离、独立步长、并发图及reset对照：

```sh
PYTHONPATH=src:. python tests/performance/check_linesearch_multiworld.py
```
