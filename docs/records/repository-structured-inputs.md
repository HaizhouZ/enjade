# 仓库结构化内核数据

2026-10-15 用户再次要求“完成所有”：继续原六项，不缩减为PCG或Morton。
本轮先完整迁移BSR发布/动态行/数值装配，消除原生参数结构与指针表；再接通
MPM的现有六面体及接触凝聚，并用全场景实际推进验收性能。所有尚未通过的项
维持open。冻结7fbc8c9 wheel、两个装配库和旧所有者于build/assembly-tilelang/reference。

## BSR 装配 TileLang 迁移验收（2026-10-15）

当前 PCG 与全部 BSR 支撑／数值装配均走预编译 TileLang。删除 assemble.cu、
contact_index.cuh、row_arena.cuh、生成材料头 fem_device.cuh，以及 Assembly / ContactIndex
ctypes 描述符和 native_args 设备指针表；PCG 所有者减少 211 行绑定／转发。
新 AssemblyData 在编译期间展开命名字段；主机只准备一次实际阶段所需的参数。
无兼容装配入口、无新全局矩阵、无浮点原子、无新增 grid 同步。
原 active 计数清零融合到已有 prefix，删除每轮 cudaMemset；正常阶段及累加顺序保留。

- 17 个新增装配变体编译成功；完整 wheel 393 个变体，构建 254.31s。
- RF/noRF 独立 PCG 参考相对误差 9.014e-8 / 9.679e-8；固定行、overflow/nonfinite、
  W8 纯刚体 eager/graph 逐位等价。证据 production-oracle.log。
- 普通／primitive 刚体独立 JᵀKJ、惯量能量梯度、交叉块及 solve 检查通过；
  冻结同一输入与旧装配矩阵、inverse、RHS 逐位相同。operator-compare2 / primitive-compare。
- 12 轮 births、retirement、same-slot reuse、dirty 内 clean 行、原位容量与有序源通过；
  另有 48233 次 GPU buddy 分配／回收／完全合并，对独立占用图参考通过。
  capacity2 覆盖 cap=3 非全图池及 cap=300 非二次幂容量、图恢复和溢出拒绝。
- 完整 Franka 2fold 1260 帧无错误；positions、poses、controls、joint_states、joint_errors
  与 7fbc8c9 逐位相同。body summary 最大差 7.63e-6N，归约诊断不影响轨迹。
- 无 Torch／编译器的已安装 wheel 完整 Franka420 与冻结轨迹逐位相同，封禁 DLPack；
  设备时钟、跨流、嵌套 outer、reset、失败停止通过。三个构建合同测试通过。

同频 SM1800 / memory8001，完整 1260 帧各预热一次、交替三次：旧 CUDA 装配均值
11.3107 ms/frame、中位 11.2485；TileLang 装配均值 11.3902、中位 11.2428。
均值相差 +0.70%，中位 -0.05%，样本范围重叠；证据不足以声称整场景加速，未观察
稳定退步。密集第301帧单独 node profile（不作全图绝对计时），全部装配／支撑核
每 outer 平均合计 136.87→114.32 us；其中材料因子 6.60→5.68、材料装配27.80→26.35、
接触30.65→25.39、刚体21.72→16.56、counts5.89→8.41。counts 是已知局部退步，
其余下降；不能掩盖为全部 kernel 更快。新接触72 regs/shared5680B，旧56/5424B；
新材料因子72 regs，旧92；新刚体85，旧48，Nsight localMemoryPerThread 均为0。
寄存器有所增加但该密集帧实际接触／刚体时间下降。pair / nodes / nodes-summary 为原始证据。

调试中 TileLang 0.1.14 的 int32/uint32 atomic_or 会硬编码 global PTX，shared 输入
触发 INVALID_ADDRESS_SPACE。使用集中后端 helper 保留 shared 指针调用原子指令，
不新增缓存、fence 或 kernel。测试另暴露 collision_vertex_count=0 的初始化零 grid
launch，已在 query plan 准备跳过空排序；低容量／无碰撞 oracle 验证修复。
逐调用 native 对照器不能直接用于错误状态／capture 生命周期：其主机读取和双重装配
会改变夹具边界，故完整回归使用真正单路径执行与冻结整条轨迹，不声称该对照器完整通过。

本项完成不表示 MPM、全场景 MPM timing 或 Morton 的明确加速目标已完成。

## 完整模型初始化 GPU 迁移（2026-10-15，进行中）

### 追加的六项交付（2026-10-15）

用户继续要求：

1. [x] 确保初始化计算全在 GPU、高效且 multiworld 复用，完成验收后 commit（4390c9c）。
2. [ ] 以 Franka 2fold 为后续基准，重新跑全部全场景 timing；保持输入、预算和场景范围一致，分离准备/运行/输出。
3. [ ] 在线 Morton 改善 BVH 查询，排序 overhead 最小，优先融合与复用。不能将 refit 或初始排序冒充在线排序。
4. [x] 用 TileLang 替换 PCG 及 BSR 装配 CUDA，消除冗余参数，以生成代码/内存访问/寄存器/同步和实测验证性能不退步。
5. [ ] 继续移除 CUDA-specific 数值实现；存储/图提交与算法代码的边界须明确，不以改名或外部源码注入冒充迁移。
6. [ ] 恢复并优化 MPM 的现有 BSR 耦合推进，材料及接触都纳入整场景计时，与普通 FEM 同规模对照。当前独立 MPM VBD 已删除、MPM–FEM 构造入口显式禁用；禁止为提速恢复旧 VBD/native PCG，也不能仅测孤立材料核。

执行顺序按用户六项；每阶段更新其组件合同再实现，分别保留基线/失败/修正证据。当前未全部完成，不以初始化或孤立测试关闭其余项。用户本次授权初始化验收后提交；提交信息写明实际变更、测试和遗留事项。

用户要求：“继续移动，我要求是除了 urdf 读取和基本的模型加载计算检查，不要保留任何在 cpu”。不将初始化排除出范围，不以 GPU 计算后回读重打包作为迁移完成。CPU 保留输入、检查、资源配置、绑定与命令提交；显式文件/诊断输出单独标记。

- [x] 参考矩阵、面积、hinge 拓扑/角度/长度、质量与物性映射由 GPU 生成。
- [x] 模型拼接、单位转换、表面/碰撞拓扑与特征、packed 输入/初始 incidence 在 GPU 生成，删除 CPU 数值构造。
- [x] 接触参考面积与连通标签 GPU 初始化，保留顺序。
- [x] 刚体初始旋转速率、顶点分工和关节初态/incidence GPU 初始化。
- [ ] 审计其余准备及应用路径，仅保留用户允许的加载/检查与显式输出边界。
- [x] 独立 NumPy oracle、非法/空/异构/单位输入、Franka 完整抓取、初始化 timing 和无框架 wheel。

依据：runtime、shell-material-api、contact-area、multi-rigid-body-proposal、robot-articulation、vocabulary；数学仍遵守 runtime、units、contact-area、robot-articulation，不更改物理定义。迁移前源文件冻结于 build/gpu-model-initialization，已有 421 帧源数据作为场景参考。各项仅通过验收后关闭；CPU01/02/03/09/10/11 未因此提前关闭。

2026-10-14 用户要求：消除大段平铺 Tensor 参数，把改进扩展到整个仓库，采用类似 OOP 的结构，节省代码并便于维护。

- [x] 公共结构同时定义成员、张量形状和设备参数名，支持编译期声明与主机准备，运行时不依赖 TileLang。
- [x] 首先替换用户指出的刚体装配/归约签名、内部展开传参和运行时重复绑定。
- [ ] 推广到模型、接触、装配和求解层，删除可合并的重复声明/参数组。
- [ ] 更新已有消费者并验证完整声明变体、运行时 ABI、抓取及性能。
- [x] 用户补充：不压行，保留正常排版；材料计算中的手写展开和重复准备也纳入清理。

依据：precompiled-simulation-library、contact-storage、pcg、dual-state-local-pcg、multi-rigid-body-proposal 及对应数学定义。授权是代码组织和接口重构；保持数值公式、计算次序、存储、内核阶段和迭代预算。沿用 mathematical-algorithm-development 工作流。旧的 contact 3000 行预算仍由 contact-source-budget 记录，本任务不能通过迁移接触逻辑规避该预算。

冻结本轮开始时所有声明变体到 build/structured-inputs/ir，后续按真实参数顺序核对 IR 和 ABI；不以结构相等代替场景回归。

## 已落实的结构化接口

`common/arguments.py` 提供 Tensor / Struct；组件分别在 model/data.py、solver/data.py、assembly/data.py 和 contact/arguments.py 拥有布局。构建声明和主机数据读取同一份字段定义。结构在 Python 准备／编译展开期间存在，设备没有新增指针表、打包、同步或 kernel。运行时参数按产物声明在准备阶段解析一次。

26 个原平铺入口已迁移，覆盖刚体装配／状态／表面、关节、软体状态及融合过渡、顶点完成／预测、积分、平面输入、材料表／历史、六个 MPM 设备入口以及部分接触入口。平铺 main 形式从 56 个、702 项下降到 30 个、333 项；这是源码接口的统计，不是 GPU 总参数数或性能收益。仍有入口待清理，不标记“全仓完成”。

主机侧 PCG、刚体、关节和双状态采用所属结构准备参数；删除重复绑定字典、每次调用的无用合并、无工作 refresh 及假 contact_prepare 阶段。通用数组／view 工具从 contact 迁至 common；接触数值逻辑未迁移出目录。

## model 的实际删除与材料共用

用户补充明确要求清理 model。刚体局部装配删除不被声明变体执行的旧 action、RF 和缓存分支，删除相应无用形参及运行时 RF dummy 视图。初始化继续写原 BSR 输入，实际 PCG/RF 不变。body_chunks 删除 ContactResponse 与仅用于推导尺寸的 PcgDirection，改为绑定 soft_n 标量；body_reduce 删除 PcgAction 及三个 RF 输入。对应三个变体 ABI 明确变化，无兼容层。

body_math 删除仓库内无调用的 point_direction、corner_direction、block_precondition；接触和地面接触的三处刚体 Jᵀf / JᵀKJ 累加共用 project_contact，保持原循环与浮点累加次序。body_local.py 671→447，body_math.py 260→201，两文件共减少 283 行（基线是 build/structured-inputs/before-model-src）。

材料表共用膜／四面体的系数归一化函数；材料状态与 prior 共用四面体准备。六项手写 prior 输出改为两个正常排版的固定循环，复用已校验的编码临时量。material_tables.py 在该项改动前后 469→369 行。正常格式化，不通过压行满足预算。MPM 的六个入口已接入 ParticleState / GridState；禁用的 MPM–FEM 耦合按之前用户要求保留，不把它重新启用。

生成式材料头文件 fem_device.cuh 本轮未改写；不能把表／prior 清理描述成全部材料代码均已消除重复。仍有平铺入口和布局重复需要继续处理。旧 contact 3000 行目标仍未达成，当前按文件逐行计数为 7760 行（包含参数声明正常展开），不能宣称达标。

## 验证与已发现错误

冻结本轮开始时全部 227 个 TileLang 变体。最终核对：222 个原始 IR 结构相同；5 个差异是两个材料 prior 变体及三个刚体初始化变体。后者 ABI 变化已明确审查；前者展开／简化后差异为编码局部变量分配与复用，算术和输出相同。没有参数 buffer 重名。合并三处刚体投影宏未再引入 IR 差异。

曾发现候选键错误复用了 slot 键布局（W,C,2 与 W,2,C），已由 IR 审查定位修正；平面局部变量与结构名冲突、漏迁移 view 导入亦已修复。保留这些失败证据，不把“结构化”当作自动正确。

AOT 最终增量构建成功：227 变体、5.74 s（缓存存在，非冷构建）。此前完成 16 项回归：无编译器预编译库／独立材料及关节 oracle、BSR、W8 多尺寸、mesh/primitive 刚体矩阵、生命周期、sand/liquid 材料、AL、身份、DAT、W8 episode、四组发布、bookkeeping、曲线、Franka 420 帧。最终宏共用后重跑同一组，16 项全部通过；Franka 整份报告与 build/contact-cleanup/franka-before.json 相等，仅代表报告记录的采样，不能推断未记录的全部状态逐位一致。证据在 build/structured-inputs/verification.json 与各 log。

## 性能问题保持开放

最初结构化后同一 frame144（Franka45、44 接触、20×5、RF）图计时出现 3.9%～6.6% 差距。node trace 两版均 1187 次 GPU 调用、843 次 TileLang 调用，寄存器、block/grid、shared/local 资源未变；差距也出现在未修改的原生 kernel。尚不能归因于结构封装，也不能未经复测就宣称无退化。原始图和 node trace 在 build/structured-inputs，后续用各自匹配的主机源码及产物配对复测。

刚体删除的专项配对（前后均为匹配的主机源码＋产物，两个相反顺序，各 21 次图回放）：5.441506→5.205310 ms；反向组旧版 4.990865、当前 5.199522 ms。两组方向相反，没有得到稳定加速或无退化的充分证据；性能问题保持开放，不能平均掩盖差异。首轮旧主机对照误由示例的 sys.path 导入当前源码，触发缺少旧 choices 错误，未产生有效 trace；改为复制示例、固定旧源码根后上述两组成功。文件为 model-before/after-frame144-0/1.*。

静态检查：ruff check src、compileall、git diff --check 通过。results 目录无修改。未提交为全仓清理或 3000 行目标已完成。

补充 model 主机清理：关节运行时删除 action 分派与恒定 init 的模式判断，仅准备并运行 initialize；独立 joint action 设备变体仍由已有矩阵 oracle 使用，不将其冒称生产 PCG 路径。该主机清理后重跑 420 帧抓取通过，整份报告仍与基线相等。材料额外检查 check_membrane_geometry 共 214 案例通过（common/math 共享公式的 FP64 能量／力／作用核对，非直接 native header 验证），输出在隔离工作目录，未改 results。

## 原生存储与流（2026-10-15）

用户最终范围：项目的源码、测试、示例、工具全部去掉 Torch，使用 TVM / TileLang，不允许 DLPack 互操作。用户随后明确接受 TileLang 上游必需的编译器依赖。保留 Model / Simulation 用户接口，不更改数值公式、计算顺序或 GPU 求解阶段；不构造另一套 GPU 算术库。

最初提出过 DLPack 共享方案，已被用户否决并完全作废。最终实现不进行 DLPack 导入／导出，直接把原生 ffi.Tensor 传给预编译入口。

- [x] 使用 AOT 随包的 TVM runtime 分配、复制和管理持久显存，运行时不导入 TileLang / TVM 编译器。
- [x] native Tensor::as_strided 元数据视图保留所有权，直接传原生 Tensor；仅离线增加视图、地址和显式流复制的 C++ 导出，不增加 GPU 计算 kernel。
- [x] 基本流由 TVM runtime 创建／同步／释放；已有 CUDA bindings 负责图捕获、回放、销毁和条件图。视图和图参数在准备阶段创建，保持生产 GPU 阶段。
- [x] src、examples、scripts、tests 中没有直接 Torch 导入或调用。测试夹具使用原生 Tensor；CPU 参考计算／断言使用 NumPy；输入快照从 .pt 改为 NPZ 数组与 JSON 元数据，不提供旧格式读取回退。
- [x] 项目的运行依赖和显式构建声明中移除 Torch 与 torch-c-dlpack-ext；TileLang 0.1.14 自身仍强制依赖两者，仅随离线编译器安装，未修改上游包或制造框架替身。
- [x] 无框架存储／流／图／别名生命周期检查、核心 oracle、完整 Franka420 及独立 wheel 安装运行验证。

原生 Tensor 类只增加存储视图与显式传输操作；不实现 GPU 算术、求导或高级索引。CPU 诊断导出 NumPy 后处理。普通连续 D2D 复制使用原生 Tensor::CopyFromTo 的显式流参数；TVM 的普通注册复制入口固定使用默认流，不能拿来替换图内复制。

迁移中发现并修复：本地上传辅助函数与模块名冲突；空的非连续视图被传入只接受连续张量的字节复制；编译器导入会覆盖 FFI 的 Python Tensor 类型注册，现对原生分配／视图确保类型；最新 nvidia-nvtx 的库布局已变，改从其发行包清单查找实际库。独立安装验证发现后者，不能由开发环境中恰好存在的旧库掩盖。

TVM-FFI 0.1.12 会探测可选 Torch。无框架测试用 ImportError 模拟该包不存在，并检查 sys.modules 没有 Torch；这不是生产导入拦截。最终另建真正未安装 Torch、TileLang、TVM 编译器的干净 venv，只安装 wheel 及其声明依赖和 robot 可选依赖，验证实际独立分发，不把开发环境的导入拦截当作安装验证。

验证证据在 build/native-storage：native-runtime、full-library、BSR、mesh/primitive 刚体矩阵 oracle、生命周期、W8 多尺寸及其他接触/DAT/oracle 日志。full-library 的 227 变体运行验证无编译器导入／子进程；W8 是八个独立 PCG batch，不宣称单个 PCG kernel 支持八世界。材料 sand/liquid 独立 oracle 通过，不重新启用用户要求删除的 MPM VBD 求解器。迁移旧测试的历史接口时，清理了已删除的 reset/响应 mask 调用，并对现有 batch 布局逐个检查生命周期。

wheel 构建成功，最新增量构建为 227 变体、5.92 s（已有缓存，非冷构建）。干净环境运行实际安装包的 Franka45，20×5+RF、420 帧完成，整份采样报告与 build/structured-inputs/franka.json 相等；所有 vertex_lab 模块和内核产物均来自 site-packages。运行中显式封禁 DLPack 导入／导出。证据：wheel-build-final.log、wheel-install.log、wheel-smoke.log、wheel-grasp.json 和 clean-wheel.py。

性能用同一进程交替执行冻结旧源码和当前原生存储源码，各 21 次，Franka45 第 144 帧、44 接触、20×5+RF：图执行中位数 5.211608 → 5.122327 ms；平均数 5.351989 → 5.292037 ms。测量前接受位置逐位相同。该工作负载未见退化，不据此宣称密集接触加速。paired.nsys-rep / paired.sqlite / paired.timing.json 保存原始依据。之后只修正原生存储类型／空视图及 NVTX 主机加载，未增加 GPU 阶段。

另一个已有测试 check_contact_identity_routes 仍在第一帧触发 PCG diagnostic [[1,0,0]]。已用迁移前冻结源码和当前源码分别运行相同独立夹具，二者在同一帧报相同错误；没有删除或放宽该检查，也不将全套测试宣称为全部通过。证据：route-before.log、route-current.log、route_fixture.py。该旧用例的动力学／求解诊断未在此次去除 Torch 的任务中修改。

源码清理的其他开放项（全仓结构化推广、contact 3000 行预算）仍按上文与 contact-source-budget 保留未完成状态，此处仅完成原生运行与去除项目自身 Torch 的范围。

## outer 数据流审计（2026-10-15）

针对用户担心 plan 在每个 outer 进行 CPU 往返，核对调用链：build_compact_static_plan 由 CompactLocal 构造调用，material_plan 由 PCG 构造调用；初始化／显式重建会执行，不在 outer 循环。每帧 material_prepare 是 GPU tables/prior 入口，不是 CPU material_plan。当前 CPU plan 存在初始化回读后再上传，不应将其描述为每轮 outer 的开销。

实际运行 Franka45、20×5+RF：初始化后封禁 Tensor.numpy/cpu/item/__array__、主机数据 copy_ 上传及三个静态 plan 构建入口。eager _advance、图预热／捕获及回放通过，未触发这些入口。该审计覆盖此初始帧执行，不代替完整场景所有分支覆盖。证据为 build/native-storage/audit_outer_transfers.py / audit_outer_transfers.log。公开 step 在 outer 全部结束后仍同步并回读状态；示例控制／显式导出还存在 CPU 处理，这些与 outer 内 GPU 求解应分开报告。

## 全仓 CPU 计算清点（2026-10-15）

用户追问 Morton 和其他残留 CPU 计算，授权本轮清点；不以清点代替此前已接受的 GPU 迁移。静态扫描 src/vertex_lab，24 个 Python 文件仍引用 np；此数包含类型、输入校验、主机分配及禁用路径，不等于 24 条热点或 24 个每帧算法。按职责将可运行主链及模型准备的 CPU 派生计算归并为下列 12 组，原始函数位置在 build/native-storage/host-inventory.json。未把所有 NumPy 词匹配当作设备回读。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| CPU01 | scope | 网格参考几何、质量、边拓扑仍 CPU 计算 | model/model.py:Model.mesh；model/cloth.py:area_lumped_mass/map_plate_bending | GPU 准备派生几何，保持参考值和拓扑编号 | done | |
| CPU02 | scope | URDF 固定链接合并、惯量及 primitive 静态几何仍 CPU 计算 | model/robot.py:load_urdf；model/primitive.py:bounds/pack_geometry | 文件解析留主机，派生几何按 GPU 准备接口迁移 | open | |
| CPU03 | scope | Morton 和可选顶点空间重排仍 CPU | contact/morton.py:morton_order；common/packing.py:reorder_model | GPU 排序，保留 ID 的稳定次序；color_spatial 不是当前默认路径 | done | |
| CPU04 | scope | 初始 BVH 中心、轴选择、递归建树和层次表仍 CPU | contact/morton.py:build_tree；solver/runtime.py:World.__init__ | GPU 初始构建；动态 refit/查询已经是 GPU，不混作此项 | done | |
| CPU05 | traffic | 查询编排、子树区间及父节点表仍 CPU，部分先下载 GPU 树再上传 | contact/morton.py:query_order/build_query_plan；contact/dat_search.py:GroupedCache.query/SearchCache.__init__ | 在 GPU 树上生成调度表 | done | |
| CPU06 | scope | 几何／材料去重、尺度和代表索引仍 CPU | assembly/plan.py:build_storage_plan/build_compact_static_plan | GPU 去重和缩放，明确初始化元数据和容量管理 | done | y |
| CPU07 | traffic | BSR 静态材料记录、邻接和贡献者索引仍 CPU，表先下载后上传 | assembly/plan.py:material_plan；solver/pcg.py:PCG.__init__ | 直接 GPU 生成现有装配输入，不改累加顺序 | done | y |
| CPU08 | scope | PCG 初始支撑位图、分配器状态和工作划分仍 CPU | solver/pcg.py:PCG.__init__ | GPU 初始化数据；主机保留发射所需尺寸／资源配置边界 | done | |
| CPU09 | scope | 接触参考面积、连通分组仍 CPU | contact/contact_state.py:build_contact_areas | GPU 面积和连通分量准备 | done | |
| CPU10 | scope | 刚体／关节初始变换、连接索引、初始关节几何仍 CPU | model/body_runtime.py:RigidBodies.__init__；model/joint_runtime.py:Joints.__init__ | GPU 初始化，保留状态定义 | done | |
| CPU11 | frame | 示例重力前馈以及部分 FK/IK/轨迹生成仍 CPU | examples/franka_cloth.py:gravity_efforts/targets；franka_fold.py；franka_pour.py | 动态反馈留 GPU；预生成轨迹与逐帧反馈分开标明 | open | y |
| CPU12 | frame | 导出、统计、显示及 step 状态解释仍 CPU | solver/runtime.py:*_snapshot/positions/step；common/viewer.py；示例统计 | 按需显式导出，GPU 先归约统计，统一错误状态边界 | open | y |

CPU01–CPU10 为初始化／模型更新工作，CPU11–CPU12 为应用调用或帧级工作，不是在每个 outer 执行。输入校验、dtype/shape 元数据及纯文件编解码另存在主机操作，不冒称 GPU 数值工作。保留但不能推进的 MPM 准备、表面细分、网格坐标和质量构造仍使用 NumPy，另列为禁用路径残留，不将其算作当前 Franka 稳态成本，也不借此重新启用 MPM。

本轮没有迁移或删除以上实现；前一阶段完成的是项目自身 Torch 依赖替换，不是全 GPU 准备链。已接受的四项迁移仍未完成，不标记完成。

补充在线 Morton 核对：当前并未实现在线 Morton 重排。contact/morton.py:morton_order 只用于初始化 query_order 和可选静态空间编排；World.__init__ 中的 build_tree 是最大跨度轴的稳定中位数递归划分，不是 Morton LBVH。SearchCache.refresh 的 force 分支仅 refit，其他分支 grow 后查询；均不修改树拓扑或重新生成 Morton key。不能将 GPU 动态包围盒更新描述成在线 Morton 重建。代码依据为 solver/runtime.py:World.__init__、contact/morton.py:build_tree/query_order、contact/dat_search.py:SearchCache.refresh。

Morton 实际作用验证：Franka45 的 2323 个碰撞查询顶点均有关联三角片，孤立点为 0。将 morton_order 替换成完全倒序的 IDs 后，query_order 最终输出仍逐项相同。原因是有关联顶点重新按叶序 rank / ID 排列，Morton 结果仅用于孤立点。故当前该场景的 Morton 计算是冗余初始化工作，既不是在线重排，也没有影响最终初始查询顺序。该发现细化 CPU03，仍为 open，未改生产实现。证据：build/native-storage/audit_morton_effect.py / audit_morton_effect.log。

## HPC GPU 计算迁移（2026-10-15，用户明确授权）

用户明确要求几乎所有计算移到 GPU，因为 HPC 的 CPU 资源极少。本项 supersedes 原来允许 CPU 计划构建的准备边界；不更改物理数学、RF、DAT、接触身份、累加顺序及外层预算。CPU 负责读取输入、分配／绑定／提交命令和显式结果输出。设备工作结果不得经 NumPy 计算后上传；初始化所需容量计数必须明确标记，不能混成每步状态回读。用户典型 HPC 顶点／世界规模已异步询问，未回复前继续处理与规模无关的基础设施。

- [x] 禁止 GPU Tensor 隐式转 NumPy；显式导出有明确边界，设备推进启动验收封禁主机转换。
- [x] GPU 生成几何／材料的去重、尺度与代表索引。
- [x] GPU 生成 BSR 初始材料记录、邻接与贡献者索引，消除设备表下载后上传。
- [x] GPU 初始化支撑位图、分配器状态及与数据规模相关的工作表。
- [ ] GPU 构建初始空间结构与查询编排；在线 Morton 重排必须真正驱动空间结构，不能仅计算无效键。
- [ ] GPU 准备网格参考几何／质量／拓扑、接触面积连通组及刚体／关节派生状态。
- [ ] GPU 执行依赖当前状态的控制／重力前馈，常规推进不读回姿态。
- [ ] GPU 归约运行统计、显式按需导出；保持错误锁存行为。
- [ ] 独立索引与矩阵 oracle、初始化／steady timing、完整抓取和实际无 Torch wheel 验证。

相关合同：runtime、precompiled-simulation-library、pcg、local-only-pcg、runtime-search、contact-area、multi-rigid-body-proposal、robot-articulation。数学依据为 runtime、membrane-tangent、dual-state-dat、robot-articulation；本项不授权修改物理方程。原 CPU 清点 CPU01–CPU12 保持 open，只有迁移及验证完成才闭合。

用户补充确认：不论 world 数，关键要求是 graph 启动后完全由 GPU 操作，先按 Franka 规模实现。优先验收单次发射的多步设备图，包括设备时钟、轨迹／重力控制、原物理子步链、错误锁存和退出；禁止每步 Python 循环、同步／回读／控制上传。初始化 GPU 迁移仍保留为另一项 open，不拿它替代运行期 CPU 工作清除。

设备多帧图补充验证发现嵌套 outer WHILE 的条件句柄只在整个 graph 发射时恢复默认值；上一物理帧退出为 0 后，下一帧原来的 outer 状态 reset 没有同步恢复该句柄，导致少做 outer。先记录并更新 runtime 合同，再修复为复用原 outer reset kernel 同时设置句柄；不增加 reset kernel，不改变停止条件。该问题由串行／并发双 world、每帧两个子步与原单帧 graph 的逐位轨迹对照触发，不能以放宽比较消除。

### HPC 设备运行已落地的范围

新增 `Simulation.capture_run` / `DeviceRun`：准备阶段复用原 `_advance` 捕获条件 WHILE；`launch(N)` 一次异步发射，设备累计帧号，依次执行控制、原物理子步链、错误锁存和循环退出。默认 record=0 不增加录制内核；启用 record=N 才增加设备轨迹与接触归约。所有具名绑定在准备时展开，运行图没有 Python 每帧分发、plan 重建或 CPU 状态判断。重复发射时设备时钟连续；跨流在 GPU 串接依赖；reset／重建／材料和预算变化拒绝旧图，普通 step 不可绕过设备时钟。图预热／捕获在 finally 中恢复原持久状态。

JointTrajectory 在 GPU 插值关键帧、计算有限差分目标速度和原来的树重力前馈，原始关键帧及质量只上传一次；后代次序由 GPU 生成。Franka cloth 示例改为一次发射，结束后显式导出，再生成离线报告。禁止 GPU Tensor 的隐式 NumPy 转换；显式 CPU Tensor 转换保留为已选定的输出边界，GPU Tensor 复制仍直接设备复制。

| 验收 | 结果 | 证据 |
| --- | --- | --- |
| 时钟连续、记录容量、reset 失效、非有限状态首帧停止、启动封禁回读／同步／主机物理与控制调用 | pass | tests/performance/check_device_run.py；build/gpu-prepare/device-validated.log |
| 双 world 串行／并发、每帧两子步、嵌套 outer WHILE、跨流连续启动，与单帧图逐位对照 | pass；修复条件句柄逐次 reset | 同上 |
| GPU 关键帧／速度／重力前馈独立 FP64 oracle、非法关键帧 GPU 检查 | pass | 同上 |
| Franka45，2323 总顶点、2025 布点，20×5+RF，420 帧一次发射，300–420 帧双指载荷／抬升 | pass | franka-final.json/.npz |
| 完整 CPU 控制旧例与设备控制：421 帧 q／pose | 逐位相同；控制最大差 5.33e-14 | franka-cpu/trajectory.npz；franka-example/trajectory.npz |
| 旧示例额外物理检查 | startup_rest、cloth_strain 在旧 CPU 和新 GPU 两版均失败；其他检查相同；未改阈值和动力学 | franka-cpu/report.json；franka-example/report.json |
| 既有 outer gate、BSR+RF／8 world 隔离、235 原生库查询／材料／关节 oracle、无框架原生存储 | pass | outer-gate-final.log、bsr.log、full-library.log、native-runtime.log |
| wheel 在真正未安装 Torch／TileLang／TVM 编译器的 venv，封禁 DLPack，GPU 多帧回归 | pass；实际安装包物理轨迹逐位一致，不以开发环境替代 | wheel-final-build.log、wheel-final-install.log、clean-wheel.py |

独立 GPU 接触摘要只用于记录，不反馈求解。它按 live slot 行做 FP32 归约，导出摘要不承诺逐位相同；完整物理位置／姿态／控制／关节状态必须逐位相同。无框架 wheel 与源码比对中，body load／force 全记录最大绝对差约 7.63e-6／1.53e-5 N，保举双指最大差约 5.96e-8 N；物理轨迹全帧逐位相同。增加末帧独立 NumPy 快照归约 oracle，不通过放宽物理轨迹断言掩盖摘要差异。

Nsight 单次完整 420 帧，初始化和最终导出不计入范围：

| 路径 | host 范围 ms（包含显式等待完成） | GPU graph 总 ms | 平均每帧 GPU ms | graph 发射 | 数据拷贝 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧 CPU 控制／逐帧 step | 3181.479 | 2719.321 | 6.475 | 420 | 840 次 D2H，122640 B |
| 设备循环，无录制 | 2574.558 | 2574.311 | 6.129 | 1 | 0 |
| 设备循环，含全轨迹与接触摘要 | 2616.210 | 2615.886 | 6.228 | 1 | 0 |

原路径还含 1680 次 stream sync、420 次 device sync；设备路径只有测试末尾主动执行的 1 次 device sync，启动前写步数的 1 次 memset。这里比较整段同一运动，不把稀疏与密集帧混称同一负载。单次测量不宣称普适加速，且并非把全部 CPU 初始化工作迁走。raw profile-{cpu,gpu,gpu-record}.nsys-rep/.sqlite、timing.json、profile_run.py 保存于 build/gpu-prepare。

状态：GPU Tensor 隐式下载防护、Franka 的运行期 CPU 控制和多帧 GPU 生命周期已完成；CPU01–CPU10 初始化 plan／BVH／参考几何迁移、在线 Morton、其他应用的 CPU FK/IK／控制仍 open。CPU12 中显式输出属于调用者选择；常规设备推进已不需要逐帧状态输出。contact 3000 行预算及全仓其他清理目标仍 open，不借本阶段完成关闭。

### 用户授权 plan / BVH 初始化迁移（2026-10-15）

用户明确要求将两者移到 GPU：先保持原有排序、树划分和材料／BSR 累加顺序，不更换空间算法或数学。准备阶段派生数组全部设备生成；不再下载材料／树／索引表后做 CPU 计算。允许构造器读取固定长度的容量／错误元数据用于现有精确分配和 ABI 尺寸，必须单独记录，不得混成物理状态回读；不以过量预留稀疏矩阵和逐轮空洞遍历换取无计数回读。

- [x] GPU 几何／材料去重、尺度、代表映射与元素记录。
- [x] GPU BSR 元素 ABI、静态邻接、贡献者及初始支撑／分配器数据，删除整表下载。
- [x] GPU 稳定中位数 BVH 构造、层级、父节点与查询编排，保持原始树逐项一致。
- [x] 独立 CPU 索引／树 oracle、空／重复／异构输入、完整 Franka 轨迹、初始化与稳态 timing、无框架 wheel。

GPU 初始化迁移实现核对：CPU04/05/06/07/08 的当前生产准备链已移到 GPU；固定中位数树形仍由输入叶数定义，最长轴和稳定排序在设备决定，节点／escape／层级／parents／VT/EE QueryPlan 均不读回。原 CPU spatial 实现及 plan 的 CPU 参考代码仅移至 tests/performance/preparation_oracle.py，用于独立对照；生产 contact/morton.py 已删除。build_storage_plan 中没有消费者的独立物性打包表一并删除，不在 GPU 重建冗余数据。

GPU 稳定字典序归并排序、分层前缀扫描、位模式去重与 compaction 共用 common/preparation。材料和 BSR 直接输出原 ABI，包括 FP32 重建舍入、种类／元素／顶点角点／块贡献者原顺序。CPU 不再下载 GeometryScale、MaterialScale、Geo/Mat、AllI、AllF 或 BVH 表构建计划。PCG 初始 bits/degrees、contact offsets/reserve、buddy arena、行区间和逐 DOF start/size/bounds 也由 GPU 生成；主机仅做形状／设备 SM／共享内存占用配置。每个 compact batch 有三次固定长度初始化元数据读取（10、3、3 个 int32，共 64 B），只用于紧凑分配、错误检查和原有容量公式；与物理图运行的零回读分开计量。BVH／parents／query plan 无结果回读。

独立初始化 oracle 已通过：稳定排序／扫描／unique（含空和 128 边界）、0–3000 叶的两种 primitive arity 的完整树／层级／parent、孤立 VT Morton／leaf 顺序与 EE 子树区间、三个物性不同 world 的代表／尺度／元素 ABI／CSR incidence／块来源、非有限材料拒绝，以及 buddy 状态与原 PCG 分块。封禁准备接口下载任何表，只允许上述固定长度 int32 元数据。命令：tests/performance/check_gpu_preparation.py。证据：build/gpu-initialization/preparation-final.log。

完整 Franka45 20×5+RF、420 帧一次设备发射通过。与迁移前保存的 franka-before.npz 比较，421 帧 positions/poses/controls/joint_states/joint_errors 全部逐位一致，未修改物理公式和求解阶段。时钟、错误停止、记录容量、reset、跨流、多 world 和嵌套 outer 回归通过。证据：device-final.log、franka-final.json/.npz。

此前 GPU 初始化初编译暴露了 TileLang 不接受 tuple 遍历、无符号索引简化和 fragment 归约布局约束；均在离线内核实现中修复，不添加运行时 JIT 或 CPU fallback。保留 build-*.log、compile-probe.log 等原始失败和后续通过证据。初始化／稳态 Nsight、完整既有 oracle 和实际 wheel 验证继续在下方记录后再关闭本轮清单。

本轮最终验收：

- [x] GPU 几何／材料去重、尺度、代表映射与元素记录。
- [x] GPU BSR 元素 ABI、静态邻接、贡献者、初始支撑／分配器／DOF 工作表，删除整表下载。
- [x] GPU 稳定中位数 BVH、层级、parents、VT/EE query plan；原始节点与排序不变。
- [x] 初始化独立 oracle、空／重复／异构物性／非法输入与 proxy 拒绝、完整 Franka 逐位轨迹、Nsight、既有回归与实际 wheel。

最终构建 281 个原生变体。preparation-final.log、bsr.log、full-library.log、native-runtime.log、outer-gate.log 和 wheel-device.log 通过；全仓 Ruff、compileall、git diff --check 通过，干净 venv 的 pip check 通过。wheel 中没有安装 Torch／TileLang／TVM 编译器，运行封禁 DLPack；所有 vertex_lab 模块来自 site-packages，完整物理轨迹与源码运行逐位一致。wheel-build.log、wheel-install.log、clean-wheel.py 保存证据。

Nsight 冷初始化（模型原始输入已构造，额外在测量组件末尾同步以确定归属）：三角／边 BVH 分别 281 次 GPU 发射，kernel 时间和 0.984／1.082 ms，主机范围 9.371／8.214 ms，回读均为 0；compact plan 为 90 次发射、GPU 0.339 ms、主机范围 4.135 ms、仅回读 40 B；BSR material plan 为 91 次发射、GPU 0.923 ms、主机范围 4.449 ms、仅回读 24 B。整个 Simulation 初始化主机范围 1506.414 ms，GPU kernel 时间和 3.446 ms；该整体还包含首次产物加载、输入／模型准备和绑定，不把它称作全 GPU 初始化或 GPU 启动速度。profile.nsys-rep/.sqlite、initialization-timing.json 保存原始依据。

稳态单次完整 420 帧 GPU 图 2677.041 ms（平均 6.374 ms/帧），不与先前不同测量条件直接相减宣称退化／加速。进一步在同一进程交替执行已冻结的旧 wheel（CPU 准备、GPU 多帧运行）和当前源码：均推进到相同 Franka45 第 144 帧，位置逐位一致，恢复同一冻结状态后各测 21 次。旧／新均值 5.543101／5.558283 ms，中位数 5.484542／5.577887 ms；均值差 +0.015182 ms（约 0.27%）。当前未增加任何每帧数值／准备阶段，不据此宣称稳态加速或密集帧 7 ms 达标。证据：paired.py、before-package（冻结旧 wheel）、paired.nsys-rep/.sqlite/.timing.json。

本轮仅完成上述 plan／BVH 及关联工作表的 GPU 准备；CPU01/02/09/10 的模型原始参考量／URDF／面积与刚体关节建模派生工作、可选物理顶点重排、其他应用控制和在线 Morton 仍 open。此前 contact 行数与物理诊断开放项不因此关闭。保留原数学、累计次序、原高速三角片／无 GJK primitive／BSR+PCG 主链；不新增生产 CPU fallback。

用户反馈“这部分工作变得非常慢，这不好”。继续本轮性能修正，不以 GPU kernel 时间和代替初始化延迟。已确认首版每棵 BVH 有 281 次准备发射：每层对全体 primitive 从单元素归并，且重复扫描节点生成 refit 层级。授权范围内减少准备发射：固定块内稳定排序作为归并起点，小子树在其原 CTA 内排序，refit 位置在建树时直接生成；保持最长轴、稳定 tie、原节点／查询次序和所有数值行为。并按旧 wheel / 当前代码同条件测初始化与运行，分离首次加载、输入准备和设备计算。

进一步核对完整初始化的 CUDA API：热初始化出现 109904 次 cuMemsetD32Async，主机 API 时间和约 399 ms，整体约 1.49 s；库加载仅约 53 ms（仅首次）。根因是原生 Tensor.fill_ 对非连续二维切片逐行递归：两棵 BVH 的上下界分别填充约 44348 行，以及 contact response_geometry[:,8:10] 的 65536 行。该既有存储行为不能归因于 GPU 物理算量。修正为对行内连续、行间有 pitch 的 32-bit 视图使用单次原生二维异步 memset；严格保留切片外数据、当前流、图捕获及原有位模式，不增加临时数组或数值 kernel。

### 初始化发射开销修正验收

采用固定 128 行块内稳定 bitonic 排序作为全局归并起点；BVH 子树的最大叶数不超过 128 时，在原建树 CTA 内完成排序。原叶位置直接写 leaf map，满 internal 层按 job 顺序写 refit map，最后 internal 层按 first-job 写紧凑位置；不再逐层扫描全树。树／refit／query oracle 和完整 421 帧物理输出保持逐位一致。每棵 Franka BVH 的准备发射从 281 次减到 64 次，compact plan 从 90 次减到 62 次，BSR material plan 从 91 次减到 63 次；全部初始化 GPU 发射从 770 次减到 273 次。主因仍是随后消除的逐行 storage.fill_ 主机循环，不把准备 kernel 减少冒称解决了全部 1.5 秒。

初始化 slow path 已修正：对行内连续、pitch 覆盖行宽的二维 32-bit 视图，用原生 cuMemsetD2D32Async 一次完成，不再对 109884 行分别调用 D32。原来的 109904 次 D32 变为 20 次 D32 + 5 次 D2D32，切片外数据、当前流和 graph capture 不变。原生 alias/捕获回放测试新增直接验证。

同输入 Franka45、模型原始输入预先构造，Nsight 测每进程三次 Simulation 构造，各组件末尾显式同步保证归属：

| 实现 | 第一次构造 ms | 后两次构造 ms | 两棵 BVH kernel 数 | compact / BSR plan kernel 数 |
| --- | ---: | ---: | ---: | ---: |
| 冻结旧 wheel：CPU plan/BVH，原逐行 fill | 2028.766 | 1881.807 / 1958.814 | 0 / 0 | 0 / 1 |
| 首版 GPU plan/BVH，原逐行 fill | 1506.414 | 未测 | 281 / 281 | 90 / 91 |
| 块排序／直接 refit map，原逐行 fill | 1569.219 | 1488.332 / 1491.125 | 64 / 64 | 62 / 63 |
| 块排序／直接 refit map，加 pitched fill | 140.889 | 80.411 / 77.000 | 64 / 64 | 62 / 63 |

最后一版首次内核库加载 45.198 ms。原生 CPU plan/BVH 是冻结的 before-package；纠正测量脚本先导入 fixture 导致 src 抢占旧包的错误后，使用 setup-before-correct.nsys-rep。最早误标 before 的 setup-before / setup-comparison.json 保留为失败测量，不用于结论；两个被测对象相同，不能作旧／新比较。最终有效证据为 setup-before-correct、setup-optimized、setup-final-comparison.json 和修正后的 profile_setup.py。warm 与 cold 区分，模型文件解析和原始模型构建不计入这里的 Simulation 构造范围。

最终构建为 280 个变体（删除两种旧 refit-map 扫描程序、增加一个共用块排序程序）。preparation-sort.log、native-pitched.log、full-library-optimized.log、bsr-optimized.log、outer-gate-optimized.log 通过；device-pitched.log 的完整 Franka420 通过，franka-pitched.npz 与迁移前 franka-before.npz 的 positions/poses/controls/joint_states/joint_errors 全部逐位相同。wheel-optimized-build.log / wheel-optimized-install.log 记录最新包，真实无 Torch／编译器 venv 的最终结果在 wheel-optimized-device.log。不把本次初始化降低解释成稳态密集帧加速；原 outer 工作链未增加数值阶段。

### 模型初始化与 multiworld 验收（2026-10-15）

CPU01/03/09/10 已移到 GPU：参考矩阵/面积、稳定 first-occurrence hinge 构造、四面体外表面、质量归集和 plate 系数、网格生成/物体拼接/平面与单位变换、incidence/碰撞特征/成员 mask、接触参考面积和连通分量、刚体旋转速率与分工、初始关节坐标和连接索引。连通分量用最小顶点代表；只改变标签编号，分量等价关系和下游仅基于等值的分区保持。可选物理空间排序保留原根与 Morton 顺序：根的顺序相关 union 在设备串行执行，编码/排序/重映射在设备并行；它不是在线 BVH 重建。CPU02 的 URDF 读取/固定链接及惯量、原始输入归一化/加载检查保留在用户新授权的加载边界；没有设备表下载后重算再上传。

准备事务 GPU 精确比较完整数值输入，复用不可变 packed 模板、BVH、compact material 和 BSR 静态计划，以及初始 query plan。packed 输入和 query plan 的可写使用者获得独立存储，接触 slot、矩阵值、求解向量、刚体和控制始终独立。同一材料 revision 数字不足以证明相同：update_material 后重新识别完整输入，两个 world 各自更新成不同材料不会误共享。事务结束清空模板持有引用；reset 再建事务。Franka W8 实测 inputs=1、BVH=2、compact-plan=1、material-plan=1、query-plan=2，不重复构建八次。

独立 model_preparation_oracle/check_model_preparation 通过：参考量与 hinge 顺序、质量及 plate 映射、连通面积、tet 边界、原 spatial permutation、多个物体/单位、非法输入、异构 world、共享只读计划/独立可写状态、同 revision 不同材料及 reset。准备封禁物理表导出，仅允许 1–10 个 int32 的容量/错误与一个显式质量摘要。迁移前后小曲面全部模型及 packed 字段、Franka45 全部模型及 packed 字段、多种解析体同体场景的 packed I/F 全部逐位相同。完整 Franka420（421 帧）positions/poses/controls/joint_states/joint_errors 与迁移前源数据逐位相同；单球/胶囊/圆柱和平放 box 双 world 的30帧、图 replay/reset 通过。

存储检查中一次未追踪运行出现旧循环引用的 CUDA 分配在捕获中释放，追踪运行不复现。Graph.capture 现在暂缓自动循环 GC 并恢复原设置，避免捕获中自动 cudaFree；原生存储测试核对该保护及 pitched device copy/fill、跨流、reset、并发 world。数值 kernel 和物理阶段未改变。

Nsight 完整初始化包含 URDF 加载（不是只测 Simulation）：旧快 wheel 两次 warm 为576.412/568.086 ms，其中模型495.956/487.624 ms、Simulation80.422/80.433 ms；初次 GPU 准备为102.241/102.308 ms；加完整输入鉴别和复用后的最终 W1 为116.097/115.561 ms（含测试显式 clone），模型55.126/61.685 ms、Simulation60.941/53.846 ms。W8 只构建一次模型/各类静态计划，完整381.335/511.608 ms，Simulation320.319/448.977 ms；保留两次差异，不宣称稳定成8倍加速。第一次加载 W1 496.666 ms、W8 750.837 ms。原始 report/sqlite 和 initialization-final-timing.json 在 build/gpu-model-initialization。当前主要剩余初始化成本是分配/逐 world 状态与绑定，不把它报告成物理推进成本。

model-final.log、preparation-final.log、native-reuse.log、bsr-reuse.log、outer-gate-final.log、device-reuse.log 和 full-library.log 通过。实际无 Torch/TileLang/TVM 编译器的 clean venv 运行 wheel，封禁 DLPack、全部模块必须来自 site-packages，模型准备/multiworld 和完整420帧验证通过（wheel-final-test.log）；随后同 revision 缓存保护的最终打包复验继续记录。保留旧的 startup_rest/cloth_strain 与 contact_identity_routes 已知问题，不以本次相同轨迹将它们标成已修复。

六项任务的第2–6项尚未完成。CPU11 中历史 fold 示例的在线二次规划/离线 IK 尚在旧工具中；后续 timing 从已保存的2fold输入加载参考轨迹，设备控制重放，不拿 CPU 规划耗时掺入 solver timing。保存/渲染/诊断为显式输出边界。禁用的 MPM–FEM 后置代码仍按此前“暂留”要求保留，不能宣称 MPM 已可推进；第6项必须重建现有BSR接口后验收。

最终打包复验：wheel-verified-build/install/test.log、wheel-pip-check.log 通过；352 个变体，真实无框架环境的同 revision 不同材料、多world隔离/reset及完整420帧源轨迹逐位对照通过。第1项的实现/验证完成，下一步提交；第2–6项维持 open。

初始化阶段已提交：4390c9c。第2项固定输入使用 results/franka-double-fold/run1/{model,motion}.npz 的1979几何顶点、1681布顶点、10刚体/9关节、1260帧、dt=1/120、20×5+RF；保存参考角度作为输入，原实际 trajectory 仅作独立诊断，不作为状态重放。新增逐帧设备控制避免每帧扫描1261个关键帧，不改变目标/有限差分/重力前馈定义。阶段1 wheel 冻结在 build/six-stage-baseline/initialization-4390c9c.whl。

### 全场景基线与在线 Morton（2026-10-15）

当前可运行的八个场景均通过完整设备推进，每例三次独立恢复初态运行；使用 Nsight graph trace，初始化/捕获/输出在测量范围外。固定物理预算，均开 RF。原始 report/sqlite、input/status/calls、whole-run timing 在 build/six-stage-baseline；表内每帧为完整运行均值除以总帧数，并非单帧 p95。

| 场景 | 帧数 | outer×inner | ms/帧 |
| --- | ---: | ---: | ---: |
| Franka 2fold（后续基准） | 1260 | 20×5 | 9.0343 |
| Franka cloth | 420 | 20×5 | 6.2430 |
| box_stacking | 40 | 20×5 | 4.4602 |
| two_gripper_grasping | 408 | 20×10 | 4.8345 |
| free_flyer_drop | 240 | 20×5 | 13.4940 |
| two_robot_contact | 120 | 20×5 | 2.2235 |
| cloth_sandwich | 100 | 20×10 | 10.6319 |
| cloth_ground_box | 120 | 20×5 | 7.7194 |

完整2fold设备记录1261帧有限，所有目标和目标有限差分速度逐项等于保存参考的FP32转换。MPM尚无推进器，未计入已完成范围。逐kernel node trace完整运行出现非法访存；单帧同方式通过，完整graph trace三次及无追踪记录运行通过。该差异尚未定位，不使用失败node trace报告分项。

在线Morton实现遵循新增搜索合同：每物理帧强制refit入口排序一次；叶子几何只算一次，复用scratch同时发布重排后的bound/primitive及EE查询身份，再跑既有内部节点refit。沿用平衡preorder拓扑，不冒称radix LBVH；VT保留初始邻接顺序。所有数据留GPU，排序scratch固定分配。当前实施与验证中，尚未证明性能收益，不能提前关闭第3项。

Morton平衡叶序首版：完整2fold 3次平均8.9972 ms/帧，对比9.0343，差异未越过波动；positions/poses/controls/joint_states/joint_errors全部逐位一致，接触摘要归约误差最多7.63e-6。不能据此关闭第3项。独立oracle通过所有叶子bounds/内部union、稳定身份、异构3world及VT/EE穷举覆盖。shared块排序只加载一次key，现有初始化排序/plan oracle通过。

用户补充强调驻留、寄存器/shared、L2、launch overhead和融合/局部复用，并特别要求Morton的查询/局部性证据。NCU不支持条件图逐节点；新增诊断在GPU真实前缀后的当前查询调用处克隆GPU输入，再单独测该查询。第300帧outer10的首轮短样本命中率出现102.6%，视为无效，不能据此证明L2命中改善；所有原始值保留balanced-morton-counters.json。需要更稳定的范围/重复采样。进一步实现真正radix LBVH：旧bounds作临时Karras拓扑，排序keys复用为到达计数，按preorder发布后第二子节点到达时逐级发布union，替代逐层refit。尚未验证、不可先报收益。

PCG TileLang候选独立RF/noRF oracle相对误差9.01e-8/9.68e-8，固定行、overflow/nonfinite、8world与eager/graph一致性通过。首版完整2fold 3次通过，8.9276 ms/帧（同Morton首版）；尚未生产替换。生成代码初版92寄存器，原因是TileLang默认launch_bounds(288,1)覆盖全局maxrregcount=72。使用其原生min_blocks_per_sm(3)提示后编译为72寄存器，与原版相同；两者24B stack、无编译器spill stores/loads，不能把stack称为无local流量。该候选仍需完整物理和性能复验及清理旧host绑定，装配CUDA尚未迁移。

用户追加要求：特别优化 LBVH，评价驻留、寄存器/shared、L2、launch 开销及局部复用；必须以查询收益扣除排序/建树成本后的完整2fold为准。真正radix LBVH初版已通过完整1260帧，positions/poses/controls/joint_states/joint_errors与基线逐位一致，接触数/地面载荷一致；刚体接触摘要并行归约最多差7.63e-6。新增独立oracle包含1/2/3/17/129叶VT/EE穷举、1025/4096叶、3个异构world、重复覆写重建及全部Morton码重合的稳定ID退化；测试通过。排序编码与首轮128项shared排序已融合；不再独立发布再读key。旧bounds暂存拓扑、keys暂存到达计数，无新持久索引。

性能纠正：早期9.0343 ms/帧不能作为当前同条件加速幅度。交错复测，静态树8.3465，LBVH最大子树拆分版两组8.2954/8.3034 ms/帧，差距仅约0.6%，不能宣传8%改善。均为三次完整1260帧，原始证据 static-subtree-2fold、lbvh-subtree-2fold{,-recheck}。等叶数森林区间版VT访问197253节点，对比旧树149414，虽然warp唯一bound sectors少，查询仍慢约10%；改为VT优先拆最大子树的8个独立空间子树，EE保留2个等叶数区间。无额外发布kernel、全局索引或bounds表。

第300帧node诊断（有instrumentation，不是生产帧延时）：原树refit27次0.0678ms；LBVH含排序/建树23次0.1495ms；所有42次query1.2004→1.1572ms，grow40次0.2104→0.2575ms。因此建树和更深祖先更新会抵消查询收益，不能只报独立重复query加速。继续验证dirty-only祖先去重：包围盒不扩张时使用现有0/1 dirty标记的atomic-max返回值，遇已标记祖先即结束；首个标记者继续到根；发生bounds扩张时仍独立完整走到根。不增加状态/同步/launch，也不在并发更新过程中偷读父bounds作剪枝。合同先行更新，完整bounds/dirty独立oracle、物理与性能复验尚待完成。

dirty-only atomic-max返回版本的精确bounds/flags W1/W8独立oracle通过，但第300帧grow0.2575→0.2793ms，完整2fold三次8.3799ms/帧，未提速，不予保留。改测relaxed atomic-load：已标记则跳过，未标记才OR并继续；并发重复首写只多做工作，全部祖先仍覆盖，独立oracle通过。该版尚待端到端验收。

查询布局独立诊断（128次连发、100组预热、同一真实frame300/outer0或10，单位us/查询，含相同计数重置）：128线程VT55.926/9.835、EE66.877/11.547；256线程VT61.160/10.013、EE66.630/11.510；64线程VT48.570/9.739、EE64.924/11.639。256线程未带来收益。接下来采用64线程候选做完整/多world验证，不将独立重复查询等同完整帧加速；同时把Morton和ID合成同一个64-bit排序字，归并时每线程缓存自己的key，减少间接重复读取。保留现有排序临时索引与scratch数量，新的key总字节数不变；非Morton初始化排序仍沿用原通用实现。

固定SM1800MHz/显存8001MHz、同一进程四个独立Simulation/初态snapshot、每种先完整预热1260帧，再交错/反向轮换3次完整推进：旧搜索11.30604 ms/帧，LBVH128线程11.32118、64线程11.24806、256线程11.29540。全部1260帧完成，最终全部物理顶点逐位一致；核心与显存频率在运行期间均核对，结束已恢复。证据lbvh-round-robin.{nsys-rep,sqlite,timing.json}/status/log。64线程仅0.51%净收益，不能称大幅加速。

有效NCU单pass、128次无条件query链/100组预热，原始计数与单位在lbvh-packed-traffic.json。64线程对旧查询：强制VT/EE的L2读分别+7.18%/+10.79%，dirty VT/EE分别+24.53%/+10.43%；L1全局请求分别-4.76%/-9.63%/-28.96%/+16.73%。候选数、真实Q/Delta/Physical/Dirty/Control及按物理ID排的leaf bounds全部逐位相同，实际unordered物理pair集合一致。不能说Morton改善了所有局部性。实际节点访问：强制VT149414→108018，EE250826→234251；dirty VT20966→16906，EE34704→73218。EE等叶数区间的森林遍历造成额外访问，旧radix根子树划分仅55252；故撤销EE等分，回到两个真实根子树。VT保留8子树按最大规模拆分。查询硬件布局按primitive固定：VT64线程、EE128线程，不开放并存的tile选择。继续完整验证与复测。

前一轮八场景对照的original诊断只恢复了旧force refit和旧query/large grow，没有恢复旧小树shared grow，所以小场景不能标注为完整旧快版对照。新的reference_search诊断直接加载4390c9c wheel中冻结的SearchCache/RetainedDAT和query/refit/grow原生程序，保留其真实小树调度，仅在build/下用于对照；不回流生产。

最终收尾采用VT64线程/最大子树拆分8区间、EE128线程/两个真实根子树；删除两个未提速的dirty祖先提前结束实验，grow仍完整更新祖先。没有新增持久索引或发布阶段。最终376变体构建、独立在线树oracle、无编译器完整库验证通过；完整1260帧的positions/poses/controls/joint_states/joint_errors与原基线逐位相同，接触数量与地面载荷相同，接触摘要归约误差最多7.63e-6 N。证据lbvh-space-{oracle,library,record}.log和lbvh-space-validation。

同进程、固定SM1800MHz/显存8001MHz、各自完整预热后交错3次完整2fold：旧搜索11.84745 ms/帧，最终LBVH11.74520 ms/帧，均值约0.86%差异；各次范围重叠，新版最慢的一次仍慢于旧版最慢的一次，因此没有证明稳定的明显净提速。结束恢复两个时钟锁定。原始依据lbvh-space-robin.{nsys-rep,sqlite,timing.json}/status/log。不再扩展LBVH实验，也不以独立query加速代替端到端收益。

最终EE单pass NCU链复测（同真实frame300，128次查询、相同计数重置）：强制/dirty查询L2读取分别-1.46%/-3.38%，全局L1请求分别-5.82%/+31.39%；节点访问250826→217176、34704→55252。GPU输入Q/Delta/Physical/Dirty/Control和按物理ID排的叶bounds逐位相同，物理pair集合相同（9568/12对）。VT实现与上轮相同，L2读取仍+7.18%/+24.53%；不能宣称整体局部性改善。证据lbvh-space-traffic.json及对应四份ncu-rep/npz。瓶颈是建树开销与深树后续更新抵消查询减少，同时dirty遍历和缓存事务没有一致改善。第3项功能/正确性已实现，但性能目标仍未达到；第4–6项仍开放。

### PCG生产替换（2026-10-15）

TileLang PCG已接入唯一生产求解路径，删除solver/pcg.cu及其CMake/native manifest/install目标。原生装配仍在，不把第4项整体标为完成。operator/workspace结构一次绑定，运行时直接调用预编译TileLang程序；删除三处重复cache参数、重复输出指针表、ctypes求解argv和四个未消费输出数组。设备元数据选择缓存/协作驻留，不再加载旧pcg.so查询新内核资源。保留288线程、双缓冲全局归约工作区、原有shared块系数缓存和RF预算；Franka仍24 CTA/cache2048。

生产独立RF/noRF算子oracle误差9.01e-8/9.68e-8，cache0/1/全容量、固定行、overflow/nonfinite、纯刚体W8与eager/graph通过（pcg-production-oracle.json/log）。完整2fold 1260帧无错误，positions/poses/controls/joint_states/joint_errors与旧CUDA求解器逐位一致，接触计数/地面载荷相同，摘要归约最大差7.63e-6 N（pcg-tilelang-validation）。编译驻留提示后72寄存器、24B stack、无编译器spill stores/loads；保留local流量，不称零spill成本。

同进程两个独立Simulation、相同当前LBVH/装配、固定SM1800MHz/显存8001MHz，各完整预热1260帧后交错3次完整2fold：CUDA求解器11.2250 ms/帧，TileLang11.1317 ms/帧（平均约0.83%差异）；最终全部物理顶点逐位一致。没有观察到端到端降速，也不宣称明显加速。时钟已恢复，原始pcg-pair.{nsys-rep,sqlite,timing.json}/status/log及冻结reference_pcg.py保留在build，仅诊断加载旧库。下一步仍是装配CUDA、其余设备专用入口和MPM，未以PCG替换冒称全部完成。

第300帧node trace确认TileLang求解20次、72寄存器、83696 B shared；Nsight的localMemoryPerThread字段为0，不能抹去ptxas报告的24 B stack。资源与分项记录于pcg-tilelang-node300.attribution.json，该有instrumentation的0.6391 ms不与完整图平均帧耗时混用。

进一步将接触warp投票/匹配/shuffle/同步、popcount和无符号64位support atomic_min改用TileLang原生接口；保持32位mask、原参与线程集合与relaxed顺序。CAS和向量packet桥仍保留，装配CUDA仍保留。T.clz替换失败：生成CUDA把分配器层级计算错误折叠为value=0，独立arena oracle立即报错；uint32显式转换仍失败，已撤销两处T.clz，恢复原__clz调用，没有放宽oracle或改变分配规则。失败代码生成证据arena-tilelang-clz.cu及verify-pcg-production{,-final}.log。另一首次构建失败因language.common未导出match_any_sync，改用完整language命名空间后修复。

最终376变体完整构建；pcg-native-library/preparation/oracle/episode/device/2fold全部通过，最终1260帧核心轨迹仍逐位相同；verify-pcg-production-accepted.log保存各结果。wheel重新构建，仅打包两个装配库和runtime支持，PCG来自TileLang manifest；无Torch/编译器/DLPack环境验收继续记录。

实际安装wheel的完整Franka420、设备生命周期/控制/多world/跨流/reset通过，与源码轨迹逐位一致，全部vertex_lab模块来自site-packages；显式禁止Torch/TileLang/TVM编译器与DLPack，测试通过（pcg-wheel-test.log）。三个构建/完整性/wheel内容测试通过（pcg-aot-test.log）。PCG局部行状态和归约状态也使用编译期记录，matrix_action从14个参数改为4个，sums从9个改为3个；源码428→371行，保持正常排版。旧/新完整PrimFunc经结构等价检查通过，只有变量名变化，不增加设备结构、指针表或运算。

局部记录清理后的生成CUDA与清理前逐字相同（pcg-generated-records.cu对pcg-generated-resident.cu）；最终wheel再次安装，完整420帧/设备生命周期/多world/跨流/reset与源码逐位对照通过（pcg-records-wheel-test.log），构建内容三个测试通过（pcg-records-aot-test.log）。因此没有为参数封装重跑相同的大范围性能实验；上方完整图和资源证据仍对应同一设备代码。

### 当前八个可运行场景完整计时

最终TileLang PCG+当前LBVH，固定SM1800MHz/显存8001MHz，每例独立进程、三次完整运行、GPU图总时间除以帧数；所有场景三次完成且error=0。不是密集单帧指标，也不能与上方自动频率的旧表直接相减。两种时钟锁定在finally中恢复。

| 场景 | 帧数 | outer×inner | ms/帧 |
| --- | ---: | ---: | ---: |
| Franka 2fold | 1260 | 20×5 | 11.1602 |
| Franka cloth | 420 | 20×5 | 7.9921 |
| box_stacking | 40 | 20×5 | 4.9664 |
| two_gripper_grasping | 408 | 20×10 | 6.1569 |
| free_flyer_drop | 240 | 20×5 | 17.5955 |
| two_robot_contact | 120 | 20×5 | 2.7381 |
| cloth_sandwich | 100 | 20×10 | 14.0624 |
| cloth_ground_box | 120 | 20×5 | 9.9961 |

原始report/sqlite、完整输入/预算/状态和timing.json在build/six-stage-baseline/pcg-current-scenes。MPM当前仍明确拒绝推进，未冒称全场景已覆盖；第2项的MPM部分、第3项明显端到端加速、第4项装配迁移、第5项剩余设备专用实现、第6项MPM完整恢复及性能保持开放。


2026-10-15 MPM 接入设计：在每步 P2C 后压紧有质量网格节点，几何中的固定网格
槽位保持现有 solver ABI；dependent surface 方向由 B 提升。源 BSR 在 local 边界
按 TᵀAT/Tᵀf 凝聚并加入六面体切线，PCG 不执行附加 matrix-free action。
先验证完整正确性，再优化占用单元切线、共享装配输入与支撑复用。全部为 open；
显式报告源矩阵与凝聚矩阵的显存成本，不以现有历史视频替代当前验收。


用户补充“mpmlite的内容也要到挪到gpu上，不要在cpu上”。逐项清点发现原材料
Lamé/alpha 属性、临时质量与 snapshot determinant 仍 CPU 计算；本轮将它们连同粒子
初始化融合到设备接口，保留原始配置有限性及范围检查，材料常数由后续 kernel 直接消费。

## 2026-10-15 MPM Lite 官方结构对照后的直接装配

用户“改”授权：遵循官方网格积分结构，保留唯一 BSR+PCG，删除代理点源矩阵及
凝聚；无粒子/代理独立求解行，运行计数与映射由 GPU 维护。官方代码参考固定为
f1shel/mpm-lite@3c0d06fa44efe93735f1dc2d21a8385c6604ae5a。

- [ ] 直接组装最终 BSR，复用现有材料、接触输入和刚体局部量。
- [ ] GPU 压紧实际自由度，剔除代理/空行，映射回原 DAT/刚体状态。
- [ ] 移除第二矩阵及无用支撑、辅助惯性相减；不恢复 matrix-free/VBD。
- [ ] 独立数学、GPU 生命周期、四场景和普通 FEM 回归。
- [ ] 同条件测量总时间/分项/实际节点与接触量，报告未满足项。

依据 contracts/mpm-fem-contact、mpm-lite、local-only-pcg 和 math/mpm-fem-contact。
数学投影保持 TᵀAT/Tᵀf；改变的是装配位置和变量编号，不修改材料/接触模型。
旧对称引用实验尚未验收；冻结于 build/mpm-direct/reference，仅作比较不作为正确性依据。

用户进一步明确验收必须接近**同等有效自由度的 FEM**；相对旧 MPM 加速不等于达标。
本轮继续开放该目标。新增 profile_mpm_fem.py：相同 dt=1/240、20×5、RF 关闭，
液袋第 20 步快照与普通 FEM 薄膜/三角片刚体接触对照，恢复完整状态后重复测一个完整步。
GPU 会在下一步重编号，故不能用前帧150网格节点误当被计时步的自由度；实测下一步
120网格+265壳节点、24固定点，共1083有效标量自由度。FEM385节点、24固定点及静态刚体
也是1083有效自由度。测试显式断言该数，不把预留容量或代理点算作独立自由度。
材料与接触拓扑并不相同，必须同时报告保留接触和BSR块数量，不作为物理等价测试。

当前直接装配通过矩阵/RHS独立oracle（1.58e-8/4.31e-8相对误差），设备生命周期、
动态刚体/关节/液袋、完整四例及普通Franka2fold1260帧验证。普通FEM的positions/poses/
controls/joint_states/joint_errors与ba36c40轨迹逐位一致。证据build/mpm-direct/final-*、
scatter-liquid.log、franka-compare.txt。旧基准倒水在514步出现error32，未作为完整1040步
有效速度基准。MPM原子归约不承诺逐位一致；设备复播按位移与dt*G比较，位移容差2e-6，
形变增量2e-5，未放宽独立矩阵oracle。旧raw-G绝对误差检验不具备一致时间量纲。

前20步node trace：support3.3826、numeric2.5038、contact0.8733、PCG2.3298 ms/步。
代理支撑按warp展开后support1.5668，整个装配7.0682→5.2303 ms/步；仍不达标。
该修改只改变整数OR调度、独立矩阵oracle通过。进一步在同一CTA中复用行梯度与材料切线
的乘积，将8×90+8×9 shared记录替换为8×36+8×9，3168→1440 B；公式和求解预算不变。
此缓存优化在当前直接装配合同范围内，仅改变乘法结合次序，必须重验oracle和完整例子。

行梯度投影缓存试验没有明确收益：numeric2.447→2.523 ms/步，寄存器111→114，
完整单步30次均值18.295→18.119ms处于自动频率差异内。撤回，不保留理论优化当结果。
同有效1083DOF：FEM11.6627ms/步、474接触/5696块；MPM18.1187ms/步、约407接触/13843块。
未达标。进一步在现有finish边界用BSR前缀平衡PCG分工（保持行上限和刚体对齐），
不新增kernel/表/CPU工作。验证结果待补。

本轮最终保留warp支撑展开与基于已有行前缀的PCG分工，撤回投影缓存。编译命令--only
为nargs，重复写--only会覆盖前项；已纠正并单独重建numeric，最终manifest与源码一致。
最终独立矩阵/RHS误差1.5785e-8/4.3078e-8；新增GPU极端行负载分工测试通过：连续覆盖、
每CTA≤288标量行、刚体6DOF不跨CTA。设备运行、动态刚体、关节、液袋回归通过；四完整
例elastic480/liquid480/pour1040/sand480均error0且最终状态finite。完整计时原始数据
accepted-full-timings.json；accepted前缀仅指本轮正确性回归，不表示FEM性能目标达标。

最终相同1083有效DOF的固定状态30次图计时：MPM15.3698、FEM11.6627ms/步，自动频率，
约慢31.8%；MPM27CTA各最多587块，全部落在1024块本地缓存容量内。矩阵13843对5696块，
接触406对474。独立node trace在同一第21步：MPM支撑3.5081、接触散写3.1755、numeric2.1535、
PCG2.6597ms；不能混用前20步平均的低接触阶段时间。性能目标仍开放，不以减少时长冒称达标。

用户进一步质疑“为什么会关联这么多？adapt有问题”：重新核对官方固定commit。
官方kernel_lite.py的lite_g2c_kernel将8网格角点平均到中心，lite_c2p_kernel再采样8中心；
组合覆盖27网格节点。**这是传输支撑，不等于官方要求在粒子上构造27点接触矩阵**。
官方boundary_utils.py和kernel_lite_implicit.py在网格节点施加边界速度/残差投影。
当前27点JᵀKJ是本项目为粒子/依赖表面双向FEM接触与DAT选用的适配；虽满足当前B/Bᵀ
数学oracle，但它扩大了接触耦合，是需重新审查的离散选择，不能作为MPM必然成本推脱。
本轮不因诊断问题直接更改粒子传输或裁掉权重；接触表示改动需同时保持加载后几何一致性、
不穿透和双向反力。记录此设计问题open，性能验收仍未达到。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MPM-CONTACT-27 | high | 将复合粒子传输支撑作为接触支撑，扩大矩阵耦合；非官方节点边界路径的必然成本 | math/mpm-fem-contact.md；model/mpm_fem.py:embedding_program；官方boundary_utils.py:boundary_projection_kernel；同DOF块数13843/5696 | 重审网格/单元层接触离散并验证加载后几何、双向功与DAT，不直接截断27权重 | open | 用户质疑adapt |

完整场景自动频率最终时长elastic6.3147、liquid17.3124、pour24.0990、sand82.7098ms/步。
相比此前scatter单次全程6.4204/25.2987/22.0593/65.7044，液袋改善而倒水/沙袋变慢。
不能据此宣称全场景性能保住：还需固定状态/频率拆分分工成本与浮点轨迹导致的工作量差异。
所有相关改动尚未commit；四场景通过仅指完成、无错误与finite，不关闭性能问题。

## 2026-10-15 单元层接触替换（八点提议已撤回）

用户在指出27点adapt问题后授权“做吧”；当时拟议八点Q1位置输运，后被用户的
四点表面要求取代。八点提议没有进入源码，其临时合同/数学修改也已撤回。
旧27点源码与AOT冻结于build/mpm-q1/reference，作为后续四点替换的对照。

用户随即明确“表面接触最多4角点”，取代8节点体内插值提议。8点方案尚未改源码；
本轮刚写入的Q1位置输运合同/数学修改已撤回，不改变粒子位置/速度传输。保留现有
未达标实现，先核验材料表面与背景单元面的几何差异，再落实真正的单元边界面接触。

### 2026-10-15 六面体表面与 DAT 覆盖范围核对

用户随后明确授权“做成4点表面接触，未来出问题再说，快点做”。当前实现范围：
既有表面采样位置绑定最近网格面的四角双线性位移，保留参考偏移，不新建体素外壳。
接触装配、提升、预测和 DAT 采用同一四点映射；材料及中心速度/历史传输保留。
- [x] 四点绑定、工作区及直接 BSR 替换，删除27点接触展开。
- [x] 四角共面/权重、虚功及独立 BSR 数值验证。
- [x] 液袋与刚体基本图运行回归、同口径性能对照。
不以本轮基本回归宣称完整轨迹/边界精度/性能目标均已通过。

用户提出直接用六面体表面接触并由 DAT 防穿透，允许讨论粗网格几何误差。
- [x] 核对当前粒子最终运动与 DAT 检查几何的对应关系；本轮仅解释，不修改生产算法。
- 当前 mpm_preparation.py:lift_solution 仍由27项生成依赖点位移；
  mpm_fem_contact.py:step 在 load 后把粒子位置复制为 DAT 接受的 surface_positions。
  mpm_kernels.py 的 load_centers/load 仍是节点到中心再到粒子的复合传输。
- 结论：封闭六面体碰撞代理可作为保守接触离散；防穿透结论须以粒子初始被代理包围、
  运动始终被代理覆盖、表面检查与实际推进一致为前提。当前复合传输不能直接推出
  粒子始终位于其单个所在单元内。网格重建还须验证代理初始可行性，DAT 步长限制
  不自动修复已存在的代理重叠。粗网格造成的提前接触属于可量化的代理几何误差。
  这些是待实现验证的条件，不是六面体表面路线不可用的结论；MPM-CONTACT-27仍open。

四点实现结果（上述外壳方案未实施，实际采用保留几何偏移的四角面绑定）：
- ids/weights/mapped 与支撑索引容量27→4；接触 CTA 临时条目108→16，线程128→32。
  支撑维护按4线程分组；bulk 网格的27邻接和刚体27字段是原有数学/ABI，不删除。
  没有新增阶段，普通 FEM 路径未修改。非线性摩擦/法向模型未改。
- `check_fem_contact.py`：四角共面、轴/面选取（含平面/边/角和等距情况）、权重、
  面内仿射场、虚功和bulk应力/PSD检查通过。
- `check_bsr_coupling.py`：独立矩阵相对误差2.2243e-8，RHS相对误差2.7111e-8；
  对称差2.8610e-6；实际GPU行分工容量/刚体对齐检查通过。
- `check_liquid_bag.py`、`check_coupled.py`、`check_device_run.py`、
  `check_articulated.py`通过，涵盖固定袋口、交叉块、反作用力/摩擦、图快照、
  sealed GPU多步执行/失败停止、刚体关节与矩阵对称性。
- 自动GPU频率，原27点与新4点分别推进到第20步，各自冻结状态重复第21步12次，
  CUDA event测完整GPU步：中位15.4071→7.4112ms（均值15.4219→7.5762ms）。
  均120活跃网格节点、385求解节点块；BSR块13843→6547；接触406→394。
  两版本轨迹已不同，不能称为完全相同物理状态下的单核比较；未测L2流量。
- 两版本均继续完成480步，error=0且最终粒子/几何finite。第22—480步完整图平均
  17.5238→8.0229ms/步，不把它称作整480步平均或严格几何包含性证明。
- 原始日志/数据在build/mpm-face4/，包括baseline27.json、face4.json、各测试日志。
  本轮没有重跑完整Franka倒水/沙袋或视频视觉验收；此前全场景性能事项仍开放。

### 2026-10-15 四点接触完整场景复测

用户要求“测试”。本轮只收集验证与性能证据，不改生产算法。沿用数学算法开发技能。
- [x] 重测 elastic480、liquid480、pour1040、sand480；记录倒水未稳定通过。
- [x] 重测同自由度 FEM 对照；区分拓扑不同，不宣称物理等价。
- [x] 检查完整沙袋包含性及倒水结果，记录未通过项。
相关合同：mpm-fem-contact、mpm-liquid-bag；数学：mpm-fem-contact、mpm-lite。

本轮复测：CUDA event 覆盖完整 device graph，初始化/导出排除；自动GPU频率，场景逐个运行。
- elastic480：4.8639 ms/步，error0，最终minJ=0.97443。
- liquid480：7.9035 ms/步，error0，最终minJ=0.94307。
- sand480：58.0525 ms/步，error0，最终minJ=0.96310，最终1568粒子全部在袋内。
  最终786活跃网格节点、1558求解节点块、38554矩阵块、2659接触。
- pour1040重复5次：3次完成（15.2687/16.2213/15.5278 ms/步）；2次分别在625/689步失败。
  失败运行不计为全程性能。第689步捕获mpm_status=2，PCG诊断全0；这是load位置域检查。
  最终canonical四点位置中粒子434的z=0.0123231569，小于传输有效域下界0.0125，超出0.176843mm。
  最终状态全finite；因此不能仅归咎于被覆写的临时位置检查，真正accepted位置也越域。
  此证据不是穿透容器的证明，未定位造成越域的上游运动。错误32是共享错误位，首个625步
  失败未导出mpm_status，不能自动归为同一原因。完整倒水稳定性不通过。
- 另做同1083有效DOF、第21步冻结状态各12次：FEM中位11.3787、均值11.4697ms；
  liquid中位7.5745、均值7.7901ms。材料与拓扑不同，只能说明此液袋速度量级已达标。
- 原始记录：build/mpm-face4/full-*、fem-retest.json、liquid-retest.json。
  无生产源码修改；没有对失败放宽阈值或调整物理参数。
- 旧examples/sealed_sand_bag.py CLI的诊断汇总还用sim.mass.sum()，当前GPU Tensor没有此方法，
  在推进前失败。改用独立测试驱动录制GPU轨迹，离线检测包含性；不把该CLI报错混为求解失败。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MPM-FACE4-DOMAIN | high | 完整倒水存在运行间差异及有效域越界失败，未稳定通过 | full-pour/status.json、full-pour-5/failure.json和domain-check.json；5次中2次失败 | 定位accepted四点位置越域的运动及网格边界处理，保持失败门禁 | open | 本轮仅要求测试 |
| MPM-DEMO-EXPORT | medium | 沙袋示例CLI元数据调用不存在的Tensor.sum | final-sand-cli.log：0帧启动/捕获/导出通过 | 已修正显式诊断汇总 | done | 用户要求清理并提交 |

额外GPU全程录制后离线包含性：沙袋、液袋均480步完成，每4步采样，共121帧，
每帧outside=0；不是每一个连续时刻的包含性证明。原始数据分别为
sand-containment-device/containment.json和liquid-containment-device/containment.json。
汇总build/mpm-face4/full-summary.json。测试任务完成，倒水稳定性与旧CLI接口问题保持open。

### 2026-10-15 越出网格原因核对
用户问“为什么会超出网格”，本轮只读检查。
- [x] 核对触发位置、场景障碍范围和网格边界语义。
网格25节点、h=.025，物理节点覆盖[0,.6]；中心传输完整支撑要求粒子位于
[.0125,.5875)。boundary=1只固定最外一层节点（z=0或.6），不等于在z=.0125
施加不可穿越碰撞面。四点插值可包含z=.025的自由节点，固定z=0节点不能保证
粒子始终高于中心传输下界。DAT现有几何中没有网格有效域边界碰撞面。
捕获粒子434最终x=.215625,z=.012323；桌面x范围[.24,.60]，粒子位于桌面左外侧，
不能假设桌面会托住它。最后速度z=-.062665。失败是中心传输所需的有效支撑域越界，
不是越过整个[0,.6]网格，更不是仅凭该证据就能断言穿桌/穿杯。
当前证据说明边界处理未保证有效域不变性；粒子此前为何离开倒水/承接区域仍未追溯。
未改代码、扩大网格、夹紧粒子或关闭检查。MPM-FACE4-DOMAIN继续open。

### 2026-10-15 官方网格边界实现核对
用户问官方如何做；只读本地固定commit 3c0d06f与GitHub main源文件。
- [x] 检查boundary_utils、sp_grid和kernel_lite的P2C/C2P。
官方通过paint_boundary/paint_hf_boundary给节点指定sticky/slippy条件，投影速度及求解增量。
网格块按粒子3×3×3支撑激活，但仍受固定grid_size限制，并非无限自动扩域。
关键差别：lite_p2c_kernel_1和lite_c2p_kernel对域外center执行continue；C2P仍按原权重累加，
没有重新归一化，最后ptc_x+=dt*v_pic。未设置本项目的半格有效域越界立即终止门禁。
因此官方不会在同一几何位置必然触发我们这个错误，但跳过支撑不能作为边界物理正确的证明；
截断P2C会丢失网格上的粒子质量贡献，C2P也不再完整复现常速度。此为代码数学推论。
官方snow示例将ramp网格体素化、paint sticky节点作为障碍；不是依靠有效域外缘自动碰撞。
来源：https://github.com/f1shel/mpm-lite/blob/main/engine/kernel/d3/kernel_lite.py
https://github.com/f1shel/mpm-lite/blob/main/engine/boundary_utils.py
https://github.com/f1shel/mpm-lite/blob/main/engine/sp_grid.py
无生产代码修改。

### 2026-10-15 四点版与冻结27点版失败归因
用户要求“查”：只诊断，不修改场景、门禁或生产算法。
- [x] 相同倒水输入，冻结27点源码/AOT重复运行，与四点版比较完成和失败类型。
- [x] 核对四点接触/位置推进与保留中心速度传输的差异，检查失败位置历史。
- [x] 区分已证实的旧版失败、新版差异及尚未建立的因果关系，记录未决项。
合同/mpm-fem-contact、math/mpm-fem-contact；沿用数学算法开发技能。

冻结比较结果（old27-pour-{1..5}）：确认加载reference包与27列ids，旧AOT单独目录。
5次中4次完成，1次936步error37/mpm_status256/PCG诊断0；dat_queries.py:432的
缓存溢出设置位5，finish把既有solver错误转成MPM位256，再传播位32，合计37。
它不是四点版本捕获的MPM位2越域。不能拿“旧版也失败”证明新越域是旧问题。
源码相比冻结27只有6个MPM文件改变；mpm_kernels.py（中心速度/F加载）逐字一致。

独立诊断在load前后仅复制GPU观测缓冲，GPU记录每步依赖点和刚体轨迹，不改算法。
- 27点额外诊断跑满1040步，最后一步accepted位置与中心加载位置最大差2.9951e-7m；
  对应速度差最大7.1882e-5m/s，属于FP32归约/位置相减量级。
- 四点诊断1跑满1040步，最后一步最大位置差1.6034e-4m（0.160mm）；
  四点诊断2在607步越域，最大位置差1.5364e-3m（1.536mm），速度差0.36874m/s。
  这些是各次自身同一步两条映射的差，不是把不同状态的性能/轨迹误差当成对照。
- 607步越域粒子167：上步z=.01263448，accepted z=.01240266，center advected
  z=.01236237。两者都越过.0125；该粒子本身最后一步两映射差仅0.0645mm（向量范数），
  不能用全粒子最大1.536mm冒充该粒子的偏差，也不能说只恢复最后一步中心位置即可修复。
- 该粒子每步轨迹：442步从源杯口离开（杯局部z=.051437>.05，半径.020166<.025），
  接收杯圆柱腔体诊断从未包含它；510步其接收杯半径.083614大于外半径.065，
  此时还略高于杯口。550/560步桌面上z=.045510/.045502（桌面z=.045，接触半径.0005）；
  570步x=.238355低于桌面左边界.24，随后下落到607步触发有效域门禁。
  当前逐步轨迹支持“出杯口、错过接杯、落桌滑出边缘”，不是直接穿杯底/桌面的证据。
- 已确认新增位置/速度映射不一致，但尚未通过受控消融建立它与向左运动/越域的因果关系。
  单次和5次样本不构成错误概率结论；不能断言27点永不越域，也不能归咎四点是唯一原因。
- 证据：causality-comparison.json、diagnostic4-2/history-analysis.json及trajectory.npz，
  diagnostic27-1/diagnostic.json。没有改生产代码、场景、阈值或加入补丁。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MPM-FACE4-KINEMATICS | high | 四点位置推进与保留的27点中心速度传输不一致 | final-liquid-oracle.log及final-check_liquid_bag.log：accepted位置和位移速度在现有load中一致写出；G/F独立oracle未变 | 已移除中心临时位置、其域检查和随后覆盖拷贝；更广的动量/材料离散等价性不在此关闭范围 | done | 用户授权修复后停止MPM改动并提交 |
| MPM-OLD27-DAT-CAPACITY | medium | 冻结27点版完整倒水仍会DAT缓存溢出 | old27-pour-1:936步error37，mpm_status256，dat_queries.py:432 | 单独保留为旧版鲁棒性问题，不能与新越域混为一谈 | open | 本轮仅要求查 |

### 2026-10-15 最后修复与提交
用户明确要求“改。然后就这样吧，不再改mpm了 清理暂存区然后提交”。
- [x] 修复四点位置/速度一致性，保持现有材料G/F更新，融合现有load，不新增阶段。
- [x] 独立加载oracle、GPU生命周期及相关完整场景回归；倒水重复越域仍记录为open。
- [x] 清理待提交源文件/文档/测试，排除build诊断和旧实验，详细提交并停止MPM扩展。
本轮授权：粒子接触模式直接发布accepted位置，v=(accepted-x_old)/dt；域检查针对
实际发布位置。显式弹性表面模式保留中心粒子传输，F/G仍用中心梯度。此修复仅消除
位置与平移速度矛盾，不声称恢复原Lite动量守恒、仿射再现或解决所有倒水问题。

最终实现/验证：
- load_program增加构建期particle_contacts选择（非运行时兼容分支）。液体/砂粒子模式
  在现有load内写accepted位置及位移/dt速度，域检查直接检查accepted位置；删除随后
  m.x.copy_(surface_positions)，因此比修复前少一次GPU拷贝，无新kernel/同步/每步CPU计算。
  弹性材料独立表面模式不改原粒子中心传输。F/G、正行列式检查和域门禁均保留。
- check_liquid新增独立oracle：中心速度故意令临时位置出域，accepted仍合法时必须通过；
  accepted真正出域仍置位2。两类材料加载均检查位置/速度一致性及原F/G更新。
  check_liquid_bag在已捕获图的多个物理步检查v*dt=delta_x（atol2e-9m）。
- check_liquid、check_liquid_bag、check_fem_contact、check_bsr_coupling、check_coupled、
  check_device_run、check_articulated、check_constitutive、check_sand、check_kinematic全部通过。
  普通BSR RF关/开、固定行、溢出/非有限值门禁、8world纯刚体eager/graph逐位回归通过。
- 完整首轮elastic480=4.8408、liquid480=7.8633、pour1040=14.5359、sand480=58.7422 ms/步；
  全部error0、finite、minJ>0。CUDA event，自动频率，初始化/导出排除。不是新旧相同轨迹。
- 沙袋和液袋另跑GPU全程录制，每4步采样，121帧全部outside=0。
- 倒水追加2次：一次637步mpm_status2越域，另一次1040步完成13.9319ms/步。
  总计本轮3次中2次完成、1次越域；一致性修复没有消除网格域边界问题。
  MPM-FACE4-DOMAIN继续open，不加地面、不扩大网格、不关闭门禁，按用户要求停止后续MPM改动。
- 暂存整理：将倒水261×9关节参考原样抽出为examples/assets/panda/franka_pour_targets.npy，
  不提交模拟轨迹，去掉示例对ignored results目录的依赖；去掉不可达运动学分支。
  沙袋质量汇总改为显式诊断导出；数学文档删除已删除VBD求解器的旧推导段。
- 全量AOT构建415变体完成（9.21s，复用缓存），清除部分构建manifest中残留旧签名。
  不删除旧不可变.so，保留冻结对照引用。AOT所有变体签名/不完整包拒绝两项检查通过。
  未构建发行wheel。全库ruff check通过；本次改动Python文件format检查通过；diff --check通过。
  全库format检查另有未修改examples/franka_fold.py的既存格式差异，本轮不改。
- 全部原始证据build/mpm-face4/final-*；build实验、旧版本、profile产物不进入暂存提交。
  沙袋同规模FEM性能目标、完整接触离散物理等价性、旧27点DAT容量与新网格域边界仍未解决，
  不把提交与用户停止进一步工作视为这些问题已经修复。

## 非 MPM 全场景慢项复核（2026-10-15）

用户要求解释全场景表为何比旧表慢，重点是 free_flyer_drop 与 cloth_sandwich。本轮仅取证，不修改生产算法。

- [x] 核对旧自动频率与新 SM1800MHz 表，以及同频旧搜索对照。
- [x] 在 ae0b26b 抽取两个场景单帧 node trace，定位主要 kernel。
- [x] 检查刚体接触支撑实际区间，区分真实负载与冗余扫描。
- [x] 修复发现的空接触区间不一致并验证（随后用户授权“修刚体”，见下方）。

参考：contracts/motosim-scenes.md、math/solver-cost-model.md。原始新报告位于 build/nonmpm-timing-audit。
同频历史旧搜索 vs PCG/LBVH 全场景表：Franka2fold 11.32360→11.1602，Franka cloth 8.01841→7.9921，自由落体17.55077→17.5955，夹层13.59087→14.0624 ms/帧。旧自动频率自由落体13.4940、夹层10.6319不能直接作为同频回归基准；夹层同频差约+3.47%，没有单独隔离具体改动的因果。

当前提交自动频率单帧 node trace：自由落体推进150帧后采样1帧；夹层推进70帧后采样1帧。均error=0。node插桩与完整锁频均值不同口径，不用其合计替代整场景表。自由落体 body_program 7.93148ms、body_chunks 0.79951ms、PCG0.320105ms；夹层 body_program7.8132ms、PCG2.6406ms、contact装配0.3108ms、material装配0.1499ms。

发现空mesh路径的具体不一致：自由落体仅1刚体、8几何点、6求解自由度，BodyRanges=[0,8]。运行后contact_offsets全0，contact_ends=[0,512,1024,1536,2048,2560,3072,3584]，导致每outer各顶点区间合计14336项，实际没有mesh接触。dat_accept.empty_refresh_program把起点归零，却没有同步原位分配的ends；body_program与body_chunks按此区间读取。这是失效区间读取，不能归为真实接触负载，结果正确性也需修复后验证。

夹层仅121布顶点+2个8顶点刚体；采样最终支撑区间合计1028项，其中两个刚体分别465/213项，均无负索引。numeric.body_program一个block处理一个body，先扫描其顶点接触并shared原子标记peer；交叉块的每个矩阵分量再次串行遍历该刚体的支撑，重复判peer、collect_lever和JᵀKJ。确定热点是该核；共享原子、重复读取/计算各自占比尚未用NCU隔离，不能将其全部称L2带宽瓶颈。

用户随后授权“修刚体”：修复空mesh区间，优化刚体块的接触重复读取和无用shared原子。保持BSR/PCG、物理参数、求和顺序；验证普通/解析刚体矩阵与RF oracle、空mesh故障回归、完整自由落体/夹层及Franka2fold性能与状态。生产改动前更新pcg/contact-storage合同。
- [x] 修复空mesh发布并增加独立空区间回归。
- [x] 去掉自身peer标记；真实body交叉块在原CTA内共享接触记录。
- [x] 普通/解析矩阵及完整场景同口径验证。

实现：空mesh发布保留分配起点并令ends=starts，已有发布kernel直接覆写，不增加阶段。刚体peer标记排除自身与下三角；每warp协作扫描一个顶点行。上三角body交叉块使用32接触/14浮点字段shared记录，合并后的权重/力臂/K供36个分量复用；保持顶点/角点/乘积顺序，关节贡献先于接触。MPM的既有逐块装配仍调用相同共享标量公式，编译期contact_terms默认保持其原路径；没有修改MPM源文件、数学或执行路径。全量415变体构建通过，输入hash对照仅2个body_program变体和empty_refresh改变，MPM产物hash未变。

验证：check_empty_support.py在保留非零起点并把未使用响应填NaN后，eager/graph/reset均通过，空行无消费且自由落体解析高度一致。BSR RF/noRF相对误差9.014e-8/9.679e-8，固定行与溢出/非有限失败门、W8纯刚体eager/graph逐位通过。check_operator普通/解析3接触和97接触的显式JᵀKJ、RHS、惯性梯度、有限预算PCG oracle通过；97接触跨共享tile，和旧body内核矩阵逐位相同。扩展97接触后，原测试5步PCG与精确解的比较不成立，改为同预算独立PCG参考，3接触精确解检查保持；未增加生产迭代预算。

AOT全量构建最初暴露MPM也调用body_coefficient，修复了共享宏接口而非删除该消费者。最终全量构建7.46s、415变体；两个构建合同测试通过，未构建新wheel。

新shared tile增加约1.9KiB shared/block；普通body寄存器85→72，Nsight local bytes仍0。当前夹层第71帧body核7.8132→1.1808ms/帧（20次），自由落体第151帧初版修复7.9315→0.0822ms，body_chunks0.7995→0.0602ms。node插桩仅定位，不作全场景均值。原每分量接触扫描在普通刚体装配中消除，MPM单独块消费者保持原实现；未测NCU L2字节，不声称具体流量比例。

最终同进程交替计时：RTX4060Laptop、自动频率（不是此前SM1800锁频表）、W1、RF、原20×5/20×10预算；新旧各完整预热一次，再交替/反向顺序各3次。旧基线为本轮改动前ae0b26b内核；全部运行完成/error=0。四场景最终全部物理顶点及body pose逐位相同；这是最终状态比较，不冒称记录了每帧逐位差。原始final-pair-*和final-summary.json在build/nonmpm-timing-audit。

| 场景 | 帧数 | 旧 ms/帧 | 新 ms/帧 | 降幅 |
| --- | ---: | ---: | ---: | ---: |
| franka_2fold | 1260 | 8.2358 | 8.0983 | 1.67% |
| cloth_sandwich | 100 | 13.5978 | 6.9039 | 49.23% |
| free_flyer_drop | 240 | 10.0980 | 1.0341 | 89.76% |
| two_robot_contact | 120 | 2.0422 | 2.0159 | 1.29% |

本次没有增加kernel、全局暂存/索引、浮点原子或grid同步，仍为既有BSR＋PCG路径。Franka约1.7%差异不宣称明显提速；两个慢场景的冗余装配开销显著下降。未修改MPM功能或其编译产物，未提交Git commit。


### 撤销在线 Morton/LBVH（2026-10-16）

用户明确要求“撤掉在线 Morton/LBVH，保留其他优化”。本次仅撤销在线排序与 radix 重建，恢复初始化中位数树的 refit 和按规模选择的 grow；不回退包含 TileLang PCG 的整个 7fbc8c9 提交，不修改后续装配、MPM 或 maximal 刚体优化。数学候选与 DAT 判据不变；依据 runtime-search 契约，保留初始化 GPU 构建、VT64/EE128 查询和共享数据准备。

- [x] 删除在线构建入口、专属内核、scratch、可变拓扑快照与专属测试；恢复静态树更新。
- [x] 重新生成完整 AOT 清单，确认在线内核不再发布，其他优化保留。
- [x] 验证 GPU 准备、大小树更新、候选覆盖、多 world 和完整 Franka 2fold。
- [x] 对照修改前后完整轨迹和 timing，记录差异与限制。

修改前源码为 0546071；本轮基线、测试和性能产物位于 build/search-rollback/。

实施：恢复固定中位数拓扑的逐层 refit；恢复原 shared 小树/独立祖先大树 grow 调度；保留 VT64/EE128、方向过滤、GPU 初始化、缓存/身份/装配/PCG。查询表恢复不可变共享，删除 OnlineMorton 及六类专属 AOT 操作（15 个变体）；419→404 变体，所有保留二进制 sha256 与撤回前完全相同（artifact-diff.json）。共用 Order 的 packed 排序仍被 MPM 使用，只删除在线编码专用 initializer 钩子，不回退公共排序优化。

完整 Franka2fold（1260帧、20×5、RF）修改前后 error=0。positions/poses/controls/joint_states/joint_errors/body_contacts/plane_load 全部逐位一致；body_loads/body_forces 的并行统计归约最大绝对差 7.62939453125e-6 N，不改变求解状态（trajectory-diff.json）。after/calls.json 中无 Morton/radix 调用。

验证命令：
- `PYTHONPATH=src .venv/bin/python tests/performance/check_grow_warp.py`：大小树独立 bounds/dirty oracle，1/17/512叶、W1/W8、异构节点映射、曲线与线性、部分/停用更新。
- `.venv/bin/python tests/performance/check_gpu_preparation.py`：排序、初始化中位数树/层级/parents、查询计划、异构物性/装配、分配器通过，禁止表回读。
- `.venv/bin/python tests/performance/check_precompiled_library.py build/native/artifacts`：404个原生变体加载，W1–16候选穷举及材料/平面/关节oracle通过，运行期无编译器或子进程。
- `.venv/bin/python tests/performance/profile_scenes.py --case franka_2fold --record --output build/search-rollback/after`：完整轨迹对照。

构建时首次误将输出目录写为 build/native，随后中止并删除误生成文件，改为 build/native/artifacts 完成构建。一次库检查也因同一路径错误未执行；已在正确目录重跑通过。此前初始化/grow测试使用原库；保留内核字节完全一致，最终仍重新核对当前库。

最终复验：新增 refit 独立 oracle 覆盖预测/outer、线性/曲线、W1/W8、1/17/512叶，所有叶/内部包围盒逐位一致且末层清零 query sizes；两种 grow 同样通过。当前完整库下重新执行初始化检查通过，Ruff/diff检查通过。

性能：同一进程两个独立Simulation，同一当前 maximal/装配/TileLang PCG，各完整预热1260帧后按AB/BA/AB交错三次，自动GPU频率，GPU graph总时间除以1260。LBVH均值8.08333、中位8.06932 ms/帧；恢复refit均值8.35579、中位8.40290 ms/帧。当前基线本次均值慢3.37%，不能复用旧基线的“无明显差异”作为本轮测量结论，也不宣传撤回提高速度。该撤回按用户明确指令保留；全部六次运行error=0。原始依据interleaved.{nsys-rep,sqlite,timing.json}、interleaved-status.json，诊断前版代码与库只留在build/search-rollback，不进入生产。未新增生产兼容开关，未提交。

### 2026-10-16 源码体积审计

用户指出代码由约18000行增至26000行。本轮只核对体积/增长与重复实现，
不修改数学、生产算法或删除功能，不压行。
- [x] 同口径统计当前src及可追溯提交。
- [x] 给出源码证据支持的重复实现位置。
- [ ] 对应用户所指18000行节点；当前尚未识别，不能伪造8000行来源分解。

口径：src下.py/.cc/.cpp/.cu/.cuh/.h物理行，含空行注释，不含测试/文档/build。
当前29036：model9870、contact7967、solver4282、assembly3512、common2723、
aot681及顶层1。4390c9c为26477，7fbc8c9为27195，ba36c40为27511，
ae0b26b为29010，HEAD0546071为29212。当前较最近提交净减少176行，
不等于长期复杂度问题已解决。9个preparation文件合计4325行；不能全部视为冗余。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|SIZE-01|P2|相同逐元素类型转换分别实现|model/preparation_kernels.py:16 cast_program、assembly/preparation_kernels.py:494 cast_ids_program|统一公共转换工厂，保留有限dtype变体和零长度语义，验证生成代码及调用数|done|y|
|SIZE-02|P2|一维整数gather是已有通用gather的特例，却单独实现|contact/preparation_kernels.py:145、model/preparation_kernels.py:855|统一公共索引读取实现，1D只使用元数据view，不增加搬运/同步|done|y|
|SIZE-03|P2|初始化序列重复实现|common/preparation_kernels.py:68 order_program、model/preparation_kernels.py:46 range_program|统一范围生成，反序为编译/运行参数，保留原launch语义|done|y|
|SIZE-04|P2|接触源码仍显著超过用户曾给出的3000行预算|当前contact7967物理行|单独列检测、DAT、身份维护等职责及共用几何，先证明可合并处；不能仅移动文件冒充达标|open||

这些是可确认的审查项，不证明全部增长都是重复，也不授权改物理或以降低性能换行数。

### 2026-10-16 执行common/aot/model删减
用户明确要求“就是common+aot/model增加的多 想办法大删”。授权删冗余实现和包装，
不删除物理功能、不压行、不挪到其他目录伪造下降，不改变GPU执行与20×5/RF预算。
- [x] 合并基础GPU准备操作及逐元素kernel重复启动结构，移除无消费者工具。
- [x] 收敛重复分配/绑定和模型准备代码；范围以实际净删减为准。
- [x] 对照原产物参数/线程布局、初始化oracle、完整Franka2fold和原口径性能。
- [x] 汇报各目录净行数和仍未合并内容。
基线源码及426变体产物保存在build/source-cleanup/before-{src,native}。
参考precompiled-simulation-library、vocabulary；本轮不改变数学公式。

本轮实际净删673物理行（含空行注释），29036→28363；不含测试/文档/build。

|目录|修改前|修改后|净删|
|---|---:|---:|---:|
|common|2723|2356|367|
|model|9870|9614|256|
|aot|681|675|6|
|其余生产目录|15762|15718|44|

- 删除无消费者的旧逐顶点tet/bending/membrane包装、旧elastic_action及inverse3，旧material_state_program及无人调用的运行入口；膜测试改为生产BSR的membrane_factors/factor_add/inverse_row，保留FP64能量/梯度、切向/法向及退化几何oracle。
- 33个工厂的逐元素启动模板共享编译期实现；转换/gather/range各只保留一套。无运行期结构体、设备分派、中间搬运或新同步。空结果由既有主机形状检查跳过；补齐gather零宽度的空结果处理。
- 删除CPU/GPU两套Model数值校验，GPU单一路径保留形状、二值mask、整数DAT组及代表元检查；原始文件的非标准整数/布尔数组按上传表示转换后在GPU校验。公共分配拼接复用，packed字段名从原ABI定义派生；映射与基线完全相等。
- 全库426→423变体。407个保留变体编译输入指纹不变；其余7个为scale/incidence的局部变量命名与validate二值检查。所有生产求解内核指纹不变。保留准备工厂除validate外PrimFunc结构等价；7个改归属工厂与原函数结构等价。

验证产物均在build/source-cleanup：model-test（包括新增host/device校验、multiworld共享/隔离）、gpu-test、native-test（禁止Torch/编译器/CUDA Python/DLPack）、precompiled-test（2 worlds）、mpm-test、storage-test（11dtype、空输出、尾部、重复索引、转换边界）、membrane-test（214组，含64组旋转共线）通过；Ruff及diff空白检查通过。

完整Franka2fold旧/新各1260帧，原20×5/RF、W1、error=0。positions/poses/controls/joint_states/joint_errors/body_contacts/plane_load逐位相等；body_loads/body_forces统计最大差7.62939453125e-6 N，不能宣称全部导出数组逐位一致。自动GPU频率，分别3次完整运行，Nsight graph总时长除1260：旧均值8.44169、新8.32184 ms/帧；中位8.48021→8.32388。分进程顺序测量，约1.4%差异不作为明确提速证据。未使用普通Franka第30/300帧混充此基准。

失败/调整记录：结构体声明放入逐元素宏会违反T.Arg顶层要求，该尝试已全部撤回；旧膜测试隐式np.asarray(GPU Tensor)失效，改为检查已有显式导出。直接调用零长range内核被编译器化简为零grid，测试改为验证实际公共API的跳过语义，未新增kernel修补路径。旧分配器测试在改前源码/库同样断言失败（根值0 vs3），用户明确要求删除；仅删除该段，保留PCG分工等其余测试。该断言差异未查明，不算修复生产分配器。

剩余限制：本轮没有把代码恢复到18000行，亦没有完成contact的3000行目标；GPU初始化/材料和物理实现仍占model主体。没有移动遗留实现到测试里伪造净减，没有修改物理参数或求解预算，未提交commit。

### 2026-10-16 清理并提交当前改动

用户要求“清理改动然后提交”。提交范围为当前已授权工作区：静态BVH恢复、无碰撞几何刚体与碰撞开关、TileLang/TVM运行后端整理、源码删减，以及对应测试、G1/OBB实验和记录。实验仍独立于生产；build/results等产物不入库。

- [x] 检查全部73个改动Python文件语法与Ruff，清理失效引用、构建依赖和空行。
- [x] 删除runtime_support对未使用CUDA driver库的构建依赖；保留实际使用的cudart依赖并重建通过。
- [x] 最终库检查423变体、无几何刚体/URDF开关、软体/刚体DAT开关回归通过；上一轮完整Franka2fold证据继续有效，未改数值实现。
- [x] 详细提交说明区分生产变更、独立实验和未解决问题；不把删除分配器测试称为修复，不把既有MPM oracle失败或G1精度问题称为通过。

## 2026-10-27 全仓深度清理

用户要求：“精简代码 全面彻底深度清理”。沿用本记录的结构化接口工作；不是新算法试验。

- [x] 审查全仓生产源码、工具和当前文档，删除确认无消费者的内部接口及冗余转发。
- [x] 合并重复参数声明和存储准备；不压行，不移动计算掩盖行数。
- [x] 保持唯一生产路径、数学、调度、浮点顺序和公开接口；比较全部 AOT 声明／IR／ABI。
- [x] 执行受影响初始化、接触、装配、DAT、线搜索、生命周期回归；更新验收表与清理证据。

依据：contracts/precompiled-simulation-library.md、production-cost.md、vocabulary.md；具体修改前核对各组件合同。源码与旧产物清单冻结在 build/deep-cleanup/。RS-1 和已有发布待办不因清理关闭。


### 实施范围与删除量

仅统计本轮开始冻结快照到当前代码，不能把既有未提交改动算入本轮。生产 Python 净减117行，测试／独立实验净减825行，合计942行；未压行。逐文件数字见 `build/deep-cleanup/line-counts.json`。

- 共用 `Tensor.extent`／`Struct.allocate`，DAT 与设备记录不再各自解析相同张量声明；派生维度仍归组件。
- `RuntimeBatch.stack_worlds` 统一批次分配及 world 视图绑定，接触和 plane 不再重复实现同一过程。
- `ContactSlots` 统一拥有历史、响应生产及发布；删除 `ResponseDedup` 镜像对象和初始化后立即被覆盖的 kernel 绑定。
- 接触参数直接复用已有字段描述；保留原参数次序与符号维度。`BodyPrior` 的独立符号维度不能与 `BodyPose` 合并。
- 删除 PCG 隐式 `__getattr__`、三层空转发、未用诊断接口及 `direct_contacts` 标记；装配操作直接由 `Assembly` 暴露。主循环不再把已绑定的整组张量传给不读取它们的材料／PCG方法，删除 `CompactLocal.__call__` 转发。
- 删除未采用的独立 DOBB 执行实现和专属测试（880行）；生产 BVH8／18-DOP 覆盖测试自持计时函数。历史实验记录保留为证据，不是生产选项。
- 审查其余源码引用：构建 postprocessor 通过注册回调使用；`shape_proxies`、`set_forces`、`update_contact` 属公开接口，不能仅因仓库内无消费者而删除。
- 修正两个测试自身问题：GPU断言显式导出，独立响应 oracle 分配自己的 NumericSlots，避免污染生产工作队列；持久化 Schur oracle 补齐现有 NumericSlots 参数，按参数名绑定并清空自己的工作区。未放宽容差或删除失败断言。

### 验证与边界

- 全部534项生成 IR文本、参数顺序、签名、编译策略与清理前逐项相同；增量构建复用所有核，二进制哈希不变。`before-ir/index.json`、`final-ir/index.json`、`before-manifest.json`、`final-wheel.log`。
- 24项回归20项通过；初始化、多world存储、设备循环、BSR、零力装配、outer gate、两类线搜索、关节块、两轮及多轮DAT、primitive episode、MPM设备推进、生产BVH覆盖、持久化、刚体／关节operator、法向／阻尼均执行。完整列表 `final-regressions.json`。
- wheel重新构建、6项构建／包清单检查通过；独立venv安装，禁止Torch／编译器导入后，W1线搜索与W2无搜索各10帧、reset重放通过。`final-package.log`、`final-installed.log`。
- 清理前后相同Franka输入／20×5＋RF＋8轮DAT＋线搜索，完整1260帧运行与捕获阶段数对照见 `trajectory-comparison.json` 和 `final-trajectory-comparison.json`。record运行不作timing；不以本轮删源码声称GPU提速。RS-1仍开放，单次成对一致不证明跨次确定性。 冻结旧版复跑也从第958帧出现同样49.868mm分叉；该旧版复跑与最终清理版的位置、姿态、控制、关节状态和误差逐位一致，诊断载荷最大差7.63e-6。见 `baseline-repeat-comparison.json`。
- 全仓 Ruff 与维护文档链接检查通过；用户已批准的10条验收决定保留。

### 仍未通过（DC-1，未关闭）

清理前冻结代码分别复现以下失败，保留检查，不能把清理宣称为发布通过，也不能仅凭旧版失败判断属于测试还是生产缺陷。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DC-1a | high | contact_identity：隔离oracle后第12次刷新、顶点1有序支撑不一致 | `identity-before-isolated.log` 与最终回归同一断言 | 对照支撑合同核查当前槽位迁移和测试参考；保留失败 | open | |
| DC-1b | high | contact_publication：area场景支撑位图2/27项不一致 | `publication-before.log` 与最终回归同样差异 | 核查area支撑图与独立参考 | open | |
| DC-1c | high | contact_sources：epoch1、row11的BSR支撑不一致 | `before-sources.log` 与最终回归同一断言 | 核查动态行维护与参考支撑 | open | |
| DC-1d | high | MPM矩阵oracle120/8100项超差，最大13 | `before-mpm.log` 与最终回归同样差异 | 对照当前MPM材料／耦合合同定位误差 | open | |

接触身份测试最初的PCG诊断失败会被测试自身复用 NumericSlots 污染；隔离后暴露上表支撑失败。持久化测试原先遗漏参数导致ABI错误，本轮已修复且完整寿命／Schur／摩擦oracle通过。两者不能混写成修复了生产物理。


## 2026-10-27 万行精简目标（继续）

用户要求：“完全不够 想办法删1w行”。沿用本清理任务；上一轮942行不能重复计入本轮。不得通过压行、隐藏源码或删除必需功能／测试掩盖问题凑数。正在确认1万行是否仅计生产src；先审查生产路径重复结构，并分列生产、测试、工具数字。

- [ ] 盘点可整块删除的旧实现和重复数据／算法结构，按实际可删除范围落实净减10000行目标。
- [ ] 复用结构与计算定义，避免新的运行时分派／打包／同步；保持公开模型接口、数学与生产预算。
- [ ] 逐项检查编译IR／ABI变化，执行相应数值、场景与安装回归；将任何无法等价的项撤回或列为未完成。
- [ ] 更新验收与精确行数；DC-1与RS-1保持开放。

冻结点：`build/ten-k-cleanup/baseline.json` 与 `before-source.tar.gz`；相关合同仍为precompiled-simulation-library、contact-storage、production-cost及各组件定义。不改数学以满足行数。

### 万行目标的第一次可删除性审查

冻结生产源码32035行（Python31832行），净减10000意味着保留22035行，即减少31.2%。本轮尚未实施生产代码删除，不能沿用前一轮942行作为进度。

| 模块 | 冻结行数 | 审查发现 |
| --- | ---: | --- |
| model | 10294 | GPU初始化、材料、刚体、关节、MPM均有生产消费者；四面体求解被PCG拒绝，但准备层仍保留tet材料表／prior分支，需区分可删除求解准备与仍公开的tet网格构造 |
| contact | 9193 | 接触缓存、身份、发布、多轮DAT与关节block都仍被运行时绑定；两个query grow工厂是现有调度使用的不同实现，不能当无引用函数删掉 |
| solver | 5840 | PCG、两类线搜索、dual-state与设备运行都有生产消费者；公共update_contact／replace_world不能以仓库内调用数为零删除 |
| assembly | 3639 | 刚体coefficient中contact_terms=False走普通BSR，True仍由MPM使用；不能把该分支当死代码删除 |
| common | 2375 | 参数结构、GPU数组接口、准备与运行支持为共享设施 |
| aot | 693 | 声明、构建、装载与包安装为当前发布路径 |
| 包入口 | 1 | — |

全库Python函数签名约2065行；即使将全部签名移除，也远小于10000且不构成有效实现。静态名称引用统计会漏掉AOT字符串绑定／工厂注册，只可提供检查候选，不能据此删除内核。未发现一整块可安全删除的万行旧生产实现；这不是证明后续结构化重构无法实现目标。

下一步需要把每个结构性合并的实际净减、IR／ABI及数值验证分别记账；没有经过这些验证，不能把模块总行数当成“可删行数”。不通过删除测试、文档、公开功能或压行凑齐目标。本轮目标仍未完成；已有发布问题保持open。

### 2026-10-27 实施授权

用户回复“处理”。开始执行上述结构性精简。第一批移除PCG已拒绝的tet材料准备链（表、prior、ID、缩放及存储），保留公开tet模型几何；保持膜／弯曲公式和生产求解预算。参考local-only-pcg、precompiled-simulation-library；同步更新准备ABI及独立oracle比较，不删除失败测试。

第二批：BSR材料已经从共享因子生成所有切线块，但旧局部材料接口仍计算无人读取的3×3 Hessian。删除该重复切线实现及调用端临时量，保留力的原浮点顺序；膜测试使用独立FP64对角参考，生产矩阵与法向／能量参考检查保持。

第三批：确认旧packed contact payload和独立AllLam／AllKs没有生产写入者，只被诊断先读后覆盖、health扫描。删除空镜像及相关传参；接触历史与有限性检查仍由slot拥有。删除无人消费的tet／edge旧邻接和tet prior打包，保留现有Field有效编号及公开snapshot字段。

第四批：统一编译期world切片与预测器；删除无操作drive核变体。移除无消费者的CompactLocal二次哈希／独立setup计时及仅服务于该二次哈希的get_kernel_source转发；AOT清单及NativeKernel.source_hash继续负责诊断身份。

### 本批结果与剩余目标

- 生产源码32035→31631，实际净减404；测试净增12；不计首轮清理或其它既有改动。逐文件账本 `build/ten-k-cleanup/line-counts.json`。10000目标仍未完成，剩余9596行；尚未找到可等价删除的完整范围，不能通过删除公开模型／运行功能或测试补齐。
- 新内部ABI为3；534个变体删除4个tet准备分支与1个空drive变体，现529。507项IR／ABI／编译策略相同，22项改变均在准备、材料力、world预测／状态视图和health范围；接触发布、普通及关节DAT、BSR数字装配、PCG与线搜索IR不变。见 `ir-comparison.json`。
- 16项定向回归全部通过：`regressions.json`。独立膜oracle214组通过：`membrane.log`。旧ABI拒绝、清单完整性、wheel字节、安装和sdist内容共7项检查通过；独立venv无Torch／TileLang／TVM编译器，W1线搜索与W2运行、reset重放通过。见 `package-checks.log`、`installed-check.log`。
- Franka清理前后1260帧均error=0。首次比较第958帧分叉，冻结旧版重跑复现同一分叉并与清理版位置、姿态、控制、关节状态和误差逐位一致，诊断载荷最大差7.63e-6。RS-1保持开放；不宣称全程确定性。记录运行不用于timing。
- 单独计时，相同20×5、RF、统一线搜索、8轮DAT、每版预热1次／实测3次：全程8.416→8.458ms，首次7.005→7.078ms，第二次9.668→9.728ms，密集释放11.972→11.928ms。阶段计数相同；本轮没有增加GPU阶段／同步，也没有足够证据声称提速。顺序运行的对照不是交替统计。
- 验收表保留此前用户批准的决定；未commit、未发布。轮次、数学和公开模型接口未改变。当前包检查不关闭已有DC-1或RS-1。

补测8项：outer gate、相对DAT、法向、阻尼通过；DC-1a/b/c/d四个既有失败在当前版本仍复现同一断言／差异（第12次刷新顶点1、area 2/27项、epoch1 row11、MPM 120/8100项最大13）。合计本轮24项回归20通过、4失败，见 `remaining-regressions.json`；未删除或放宽失败检查。

## 2026-10-27 对照HEAD删除旧链路与兼容代码

用户要求：“跟上个commit对比你增加的东西 删除旧链路 删除兼容代码”。基准HEAD为1bbf9a2；本轮修改前单独冻结在build/head-chain-cleanup。审阅包含未跟踪的新生产文件，不只统计git diff。

- [x] 对照HEAD逐项区分已采用新机制与旧实现／兼容调度。
- [x] 删除World.state旧手动阶段、groups/stages双登记与临时nonlocal占位；使用真实batch/PCG/dual owner。
- [x] 删除生产DAT中仅服务旧诊断的初始化／单独几何重算分支；测试直接验证当前生产数学与初始化。
- [x] 关节块接管接受时不再准备不用的普通传播工作区／调用。
- [x] 编译、数值与场景回归；保留既有失败和性能边界，更新验收表。

保留普通软体DAT、单体DAT、关节块DAT、两种几何的线搜索、MPM装配集成及资源容量特化；它们有现行生产消费者，并非兼容旧后端。数学、广相算法、预算及用户功能开关不变。

追加用户要求：彻底删除旧链路，仅保留生产链路；替换不能叠加造成源码增长。旧实验设计不再作为维护文档保存；删除archive及未采用的独立DAT研究说明，历史测量和开放问题记录保留。生产、测试、文档行数分别记账。


### 本轮替换结果

- HEAD `1bbf9a2` 生产源码28363行；本轮开始31631行，结束31510行：本轮净减121，相对HEAD仍净增3147。不能把本轮净减说成相对commit减少；新增主要为已采用关节块DAT、多轮细化、线搜索和BVH生产实现。测试净增4、工具净减3，文档删除另计。账本见 `build/head-chain-cleanup/line-counts.json`；冻结压缩包遗漏未改变的8行atomics.cuh，双方计数已补齐。
- 删除World.state及其3个内核变体，groups/stages重复登记、临时nonlocal占位、仅诊断使用的DAT初始化/几何重算和无Count的relax变体、无效的run_relative_dat旧包装。当前唯一生命周期由batch拥有complete、PCG和dual-state调度。没有兼容旧入口。
- 关节块DAT只执行公共几何准备和自己的接受调度，不再绑定或分配普通refinement。Franka W1/capacity262144/extent1989省22051924字节（21.03MiB），没有增加GPU阶段或同步；见workspace.json。
- ABI4，529→522变体；520项生成IR、ABI和编译配置相同，2个DAT传播签名替换原变体。关节块、BSR、PCG、线搜索和几何公式不变。旧ABI2/3显式拒绝，不提供fallback。
- 10项定向回归最终通过；moving-plane第一次发现测试调用漏Count及旧隐式GPU导出，修正调用后原数学/图重放断言通过。另device-run、relative-DAT、refine三项通过；多轮覆盖2/3/8/32、W1/W8。7项包检查、wheel/sdist构建、独立安装W1线搜索/W2运行及reset重放通过。Ruff、diff和57份维护文档链接检查通过。未重跑sdist冷构建，已有DC-1四项失败不关闭。
- Franka1260帧完成error0，图调用1566不变。与ten-k-cleanup/after-record首次对比于958帧分叉；与该目录before-record的位置、姿态、控制、关节状态和误差逐位一致（不是只看误差码）。已有RS-1分叉继续开放，未声称跨次确定性。
- 同输入20×5/RF/线搜索/8轮DAT，预热1次测3次，全程8.458→8.469ms；首次7.078→7.071；第二次9.728→9.738；密集释放11.928→11.870。对照是上轮已保存实测，非交替统计；没有足够证据声称速度改变。
- 已删除旧实验设计归档和3份未采用DAT研究说明；生产数学/回归oracle及未解决问题记录保留，不恢复任何实验执行链。用户先前批准的验收决定不改变。未commit、未发布。
