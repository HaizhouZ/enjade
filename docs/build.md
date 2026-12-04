# 构建与运行

内核源码 → 内核旁的 `@variants` 声明 → CMake/Ninja → 原生库与生成的接口清单 → wheel。
模型、接触、装配和求解模块负责自己的场景数据；AOT 加载器只选择、校验和加载二进制。

## 构建

构建需要 Linux、Python 3.13+ 和 CUDA Toolkit 13+（含 nvcc）；运行已安装的
wheel 仍支持 Python 3.11+。CUDA 13.3 需要 Clang 22+，并需可用的 C++ 编译器、
CMake、Ninja 和 `taskset`。离线构建使用 `nvidia-cutlass-dsl==4.6.1`，依赖由
`pyproject.toml` 声明。默认目标为 `sm_89`，须与运行 GPU 架构一致；可用
`VERTEX_CLANGXX` 指定 Clang 22+ 的路径。

在已有构建依赖的 Python 3.13 虚拟环境中：

```sh
cmake -S . -B build/cmake -G Ninja \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" -DVERTEX_CUDA_ARCH=sm_89
cmake --build build/cmake --parallel 3
```

CMake 使用共享的三任务池处理编译、链接和生成命令，并将每个 CuTe 代码生成进程
分配到一个逻辑 CPU，优先调度耗时较长的模块。构建中的 Python 进程使用
`PYTHON_CPU_COUNT=2`，BLAS、OpenMP 和 MKL 线程数设为 1。单个 CuTe 进程实测
峰值为 4 个线程。当前机器清空产物、关闭 CuTe 缓存后，完整重编译并打包 wheel
实测 **89.43 秒**，27 个模块、399 个变体，编译进程合计峰值 **12 线程**。
包括 CMake/Ninja 等控制进程的整个子进程树峰值为 21 线程，两者分别统计；
此测量不代表其他硬件或 SDK 版本的结果。

已有构建依赖时生成 wheel：

```sh
CMAKE_BUILD_PARALLEL_LEVEL=3 .venv/bin/python -m build --wheel --no-isolation
```

若运行 `build` 的 Python 不是 3.13，须显式指定具备 CuTe 构建依赖的 3.13 解释器，避免打包工具将自身解释器传给 CMake：

```sh
CMAKE_BUILD_PARALLEL_LEVEL=3 .venv/bin/python -m build --wheel --no-isolation \
  -Ccmake.define.Python_EXECUTABLE=/path/to/python3.13 \
  -Ccmake.define.VERTEX_CLANGXX=/path/to/clang++-22
```

Clang 的共享库必须可由构建环境加载。

输出为 `dist/vertex_lab-*.whl`，编译产物位于 `build/cmake/` 和 `build/native/`。

Hybrid DAT 部分入口在捕获计算图前使用 CuTeDSL 编译，wheel 自带 `vertex_lab/solver/grid_sync.bc`，源码构建使用 `build/cmake/generated/grid_sync.bc`（可用 `VERTEX_GRID_SYNC_BC` 指定路径）。默认构建也编译 `build/native/hybrid_dat/any.so` 和 `recovery.so`，并为两者生成包含架构和哈希的清单；安装和加载时校验清单。可单独用 `cmake --build build/cmake --target cloth_fb_kernels -j1` 重建。
CMake 为每个模块用 `add_library` 聚合其 CuTe 入口和变体，并生成接口清单；
安装时校验所需模块、变体、架构与文件哈希。PCG 通过原生 cooperative launch 执行，
`common/grid_sync.cu` 使用 CUDA `cooperative_groups::this_grid().sync()` 实现网格同步。

## 运行

安装 wheel 后不需要 nvcc；运行时使用 NumPy、CUDA bindings、CuTe runtime 和兼容的
NVIDIA 驱动/GPU。源码运行默认使用 `build/native/`，也可用 `VERTEX_NATIVE_DIR`
指定完整构建；运行时不做 JIT 回退。张量通过 DLPack 描述符传入原生入口。

生产 Franka 测试使用 `tests/contact/fixtures/franka-combined-thickness/` 下随源码提供的冻结输入，需安装 `test` 可选依赖（SciPy）。具体入口和夹层先行的验收顺序见 `tests/contact/README.md`；测试使用源码检出和新输出目录，wheel 本身不包含测试夹具。

在独立进程里频繁启动仿真时，可用标准 `python -m venv .venv-run` 创建运行环境，
再用 `.venv-run/bin/python -m pip install dist/vertex_lab-*.whl` 安装已构建的 wheel。
CuTe 4.6.1 会在导入时探测已安装的 Torch 和 JAX。独立运行环境只安装项目依赖，
可省去这两项导入开销；具体分段计时见[实际仿真入口对照](records/cute-backend-performance.md)。

## 增加内核

在模块内用 `@cute.kernel` 定义设备核，以 `@cute.jit` 定义 launch 入口，并在入口上
用 `@variants` 声明真正需要的结构变体。提供 `aot_exports()` 和 `aot_arguments()`，
由 CMake 调用原生 CuTe AOT 编译并将模块内所有导出链接为一个库。场景尺寸、步长和
物理参数保持运行时参数，不加入变体。

产物架构必须与设备完全匹配；通用Linux wheel标签不编码GPU架构，不能将不同sm版本以相同文件名同时公开发布。当前公开发布前置条件见[发布状态](release.md)。

## 发布前验证

完成全部模块构建后，安装 wheel 并在源码目录外验证；安装器会检查原生清单和产物。
源码回归与性能测量见[测试说明](../tests/performance/README.md)。物理验收需按相应
场景单独执行，构建成功或单元检查通过不代表物理验收完成。

可选布料低频修正使用 CUDA Toolkit 的 cuBLAS 与 cuSOLVER。启用 `coarse_modes` 时，运行环境需要能加载这两个共享库。材料和稀疏算子由 CuTe AOT 构建，稠密代数集中在 `vertex_galerkin` CMake 目标。Franka 示例和回放通过 `--coarse-modes 64` 启用，添加 `--pd-cloth` 切换布料装配。
