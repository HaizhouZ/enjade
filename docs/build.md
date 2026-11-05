# 构建与运行

内核源码 → 内核旁的 `@variants` 声明 → CMake/Ninja → 原生库与生成的接口清单 → wheel。
模型、接触、装配和求解模块负责自己的场景数据；AOT 加载器只选择、校验和加载二进制。

## 构建

当前支持 Linux/CUDA，需要 Python 3.11+、CUDA Toolkit 13+（含 nvcc）及 C++ 编译器。默认目标 `sm_89`。
Python 构建依赖由 `pyproject.toml` 声明。TileLang 0.1.14 上游强制依赖 Torch 及其适配扩展，隔离构建会间接安装；项目自身没有 Torch 调用，也不单独声明它。普通 wheel 安装不包含这些编译器依赖。
CMake/Ninja 由构建后端按需提供。

```sh
python -m pip install build
python -m build --wheel
# 显式选择其他 GPU 架构：
python -m build --wheel -Ccmake.define.VERTEX_CUDA_ARCH=sm_XX
```

已有完整构建依赖的开发环境可以运行：

```sh
CMAKE_BUILD_PARALLEL_LEVEL=4 .venv/bin/python -m build --wheel --no-isolation
```

输出为 `dist/vertex_lab-*.whl`，编译缓存和产物在 `build/cmake/`、`build/native/`。
源码树不存储生成的 `.so` 或 manifest。原生 Tensor 元数据接口与 TileLang 内核由同一构建入口完成；PCG、BSR 数值装配及支撑维护均由 TileLang 编译。
TileLang 逐项核对 IR、编译策略、头文件及工具链指纹。
中断后的构建可复用已完成项目。缺少变体、库损坏或两类库目标架构不一致时，打包失败。

## 运行

安装 wheel 后不需要 Torch、TileLang 或 nvcc；使用随包原生 TVM runtime、tvm-ffi、NumPy 和兼容的 NVIDIA 驱动/GPU。NVTX 由独立 nvidia-nvtx 包提供。张量直接传给内核，不使用 DLPack 互操作；现有 Simulation 用户 API 保留。
源码运行默认使用 `build/native/`，也可通过 `VERTEX_NATIVE_DIR` 指向另一份完整构建。
`VERTEX_KERNEL_LIBRARY` 仅覆盖 TileLang 库位置，保留给已有对照工具。运行时没有 JIT 回退。

内核选择只在准备阶段调用 `aot.dispatch.kernel(operation, *choices)`。
可选项及默认值来自构建时对真实函数签名的读取，运行时不导入设备源码或维护另一套参数表。
需要的张量视图、布局偏移与工作量由调用模块准备；已有轻量调用适配位于 `common/launch.py`。

## 增加内核

在设备函数旁声明支持的固定变体，参数签名只写一次：

```python
from vertex_lab.aot.declarations import variants

@variants((128,), (256,))
def example_program(tile=128):
    # 原有 TileLang PrimFunc 定义。
    ...
```

场景规模、物理参数仍是运行时数据，不能加入编译变体。构建器自动发现带声明的模块，
生成变体与 GPU 参数清单；无 inventory、production.json 或 kernel_api 注册步骤。
编译策略需要特殊处理时在同一声明中指定 `policy`，不增加运行时分支。

产物架构必须与设备完全匹配；通用Linux wheel标签不编码GPU架构，不能将不同sm版本以相同文件名同时公开发布。当前公开发布前置条件见[发布状态](release.md)。

## 发布前验证

局部 `--only` 构建只更新选中的变体，不会自动检查或重建内联了所改宏的其他调用者。
发布或使用整套混合产物前，执行下列完整一致性检查；它只重新 lowering 并比较指纹，
不编译或写入产物。任何过期、缺失或多余变体均返回非零，并逐项列出；将相关变体
重新构建后再次检查。`--only` 也可用于缩小诊断范围，不能代替发布前完整检查。

```sh
PYTHONPATH=src python -m vertex_lab.aot.build --verify --output build/native/artifacts --architecture sm_89 --jobs 4
```

```sh
python -m build --sdist --no-isolation
CMAKE_BUILD_PARALLEL_LEVEL=4 python -m build --wheel --no-isolation
python tests/check_aot_build.py
python -m venv build/release-venv
build/release-venv/bin/pip install dist/vertex_lab-*.whl
env -u PYTHONPATH -u VERTEX_NATIVE_DIR -u VERTEX_KERNEL_LIBRARY \
  build/release-venv/bin/python tests/check_installed.py
```

安装测试会拒绝从源码目录导入，并封禁Torch及编译器模块。源码回归与完整Franka性能验收见[测试说明](../tests/performance/README.md)。
