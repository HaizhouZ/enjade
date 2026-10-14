# AOT 构建与运行解耦

2026-10-14。用户要求落实完整方案的前四步；第五步 conda/发布 CI、第六步干净环境及完整数值/性能验收明确延期。

- [x] 固定当前298项TileLang产物及三项CUDA产物的接口和源代码基线。
- [x] 内核旁维护唯一声明，删除重复注册、inventory与production选择清单。
- [x] 删除kernel_api，必要数据准备归所属模块，移除未用参数和旧ABI探测。
- [x] 统一CMake/scikit-build-core构建，产物写build目录，一条命令构建wheel。
- [x] 完成必要静态、声明/ABI和wheel完整性检查；不执行第五、六步。

依据：docs/contracts/precompiled-simulation-library.md；现有PCG、DAT、材料数学与调度不变。原文件和298项ABI清单保存在build/aot-migration，本次不重新占用已清理的results目录。

发现：kernel_api共1767行，103项手工注册、97个顶层函数，75个函数含249个未使用形参。setup.py在缺产物时可生成纯Python轮子；当前构建输出在src中，TileLang与CUDA分开构建。

## 落实结果

- 删除 1767 行 `aot/kernel_api.py`、`aot/inventory.py`、`configs/aot/production.json`、旧 `setup.py` 与独立 `build_pcg.py`。
- 97 个真实设备工厂就地声明 298 个变体。签名、默认值、设备参数清单均由构建生成；103 项旧手工注册不再存在。
- 展开 86 个转发工厂；14 个有实际准备/调度职责的函数或类归接触所有者。清除未使用形参和旧 ABI 检测，普通查询与 DAT 查询各自维护参数准备。原有轻量视图/标量适配归 `common/launch.py`，AOT 不接触场景数据。
- CMake/Ninja 同时构建 TileLang、live_assemble、live_assemble_analytic 和 pcg；scikit-build-core 生成平台 wheel。源目录中的产物迁至 `build/native/`。构建并行且可续跑；安装仅复制完整 manifest 引用的库并验证 SHA256。
- 清除未被生产调用的旧 `aggregate=False` 主机选择分支；实际使用的 warp/small 选择及其阈值不变。已发布的 298 个设备变体本身保留。

## 本次必要检查（不等于第六步验收）

设备函数与宏的 AST 对照改动前完全相同，298 项 GPU 参数清单相同；显式补齐真实函数默认值后，变体与编译策略集合完全相同。发现旧构建 manifest 中 292 项输入指纹与当前源码不符，统一构建已刷新；未将旧文件直接冒充新构建结果。三份 CUDA 源文件和数值编译选项未改动。

`python -m build --wheel --no-isolation` 成功，输出 `dist/vertex_lab-0.1.0-py3-none-linux_x86_64.whl`。再次增量构建复用全部 298 项 TileLang 产物。`tests/check_aot_build.py` 三项检查通过：全部变体的位置/关键字选择、拒绝不完整清单、wheel 文件集合和哈希完整性。生产模块导入与全部 298 个原生句柄加载/选择在禁止导入 TileLang/TVM 编译器的进程中通过，没有启动仿真。静态未定义名检查、编译语法检查通过。

构建证据与旧源码保存在忽略目录 `build/aot-migration/`，没有恢复已清理的 results。未运行完整 Franka/MPM 数值与性能验收，未创建 conda 配方或发布 CI。本次不更新先前性能结论或抓取验收状态。
