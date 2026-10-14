# 交接 — 当前状态更新于2026-10-14

2026-10-12 胶囊用例修复：实际接触胶囊的第二抓失败已解决。原抓取偏高，使布落到指尖下面；生产示例现按实际布块/指垫横向定位，并下探至现有地面接触间隙。普通、远置、接触三组完整1260帧均通过，远置与普通全程逐位一致；混合第二折漂移474.563→2.998mm。接触内核/物理参数/首600帧未改。详见 `results/capsule-contact-fix-20261012/report.md` 和性能记录的AUDIT-15（done）。这是该示例抓取规划修复，不代表全部历史物理问题已解决；用户已停止的C侧拱起研究未恢复。

2026-10-12 复核更新：本文件下方 primitive“接入/验收完成”仅指当时的几何、算子与指定回归，不代表 Franka 所有视觉问题已解决。最新原生生产前243帧全布与旧20×5基准一致，但之后轨迹不同；实际接触胶囊第二抓当时仍失败（已由上方几何修复解决）。此前围绕82号点的诊断误用了两指之间的部位，不能解释用户指定的单指后侧拱起。以[结论复核表](franka-coacd-performance.md)的 AUDIT-01–18 为当前范围说明。

2026-10-12 C/D外端复测：已按用户确认部位补跑18组FP32及1组当前FP64。持续交错求和、无条件DAT余量、关闭RF、若干阻尼配置和清切向历史均能在C区重现显著拱起；当前生产第一夹紧仍逐位匹配旧20×5。见性能记录文末的C/D对照表与完整首次抓取视频。这里只更新诊断，未改生产，接触胶囊第二抓在该次复测时仍失败，现已由上方修复解决。

## 当前目录（2026-10-14）

源码已归入 `common/`、`model/`、`contact/`、`assembly/`、`solver/`、`aot/`。PCG 统一使用 `solver/pcg.py` 与 `solver/pcg.cu`；对象专属实现归 `model/`。接触目录已收拢为26个实现文件，`retained_dat/`已展开；入口为`contact/dat.py`，接触状态为`contact/contact_state.py`。完整归属见 [README](../../README.md#源码目录)。下文历史实验中的旧名字只用于定位当时证据。

## 当前状态

- **PCG 是用户已接受的最佳性能路径**。误删代码已恢复，提交 `448c14d`；包含对称 BSR、indexed128 直接装配和融合回写。
- 普通 `Simulation` 是 VBD 入口；显式安装 local/dual-state PCG 后统一走 PCG，没有 native PCG 备选。
- 2026-10-13 用户要求只保留 PCG；现有 local/dual-state PCG 安装入口已直接创建 BSR，native PCG/RF 执行器与 resident native 备选已删除。当前动态接触入口在 `src/vertex_lab/solver/pcg.py`，验证入口为 `tests/performance/check_bsr_only.py`。历史 frozen 回放不是当前完整轨迹验收。
- 当前 BSR 材料范围是膜/弯曲及刚体；四面体、condensed MPM 尚未实现，不自动退回 native。多个 world 使用原有独立 batch 调度。完整轨迹与速度以 [性能记录](franka-coacd-performance.md) 为准。
- 预编译库分别在 `src/vertex_lab/aot/artifacts/`、`src/vertex_lab/aot/pcg_artifacts/`。本机为 sm_89，二进制未入 Git；改变 world 数无需重新编译。

## 当前验收（2026-10-14）

提交整理已移除旧冻结CSR/BSR、indexed和prepared assembly版本及其构建入口。生产PCG构建只有普通装配、解析装配、共用求解三份库；清理后保留kernel的GPU指令逐项一致，密集帧复测9.448ms。历史源码/实验仅留在忽略的results归档。

- 普通、近处胶囊、远处胶囊各1260帧完整折布；最终动态行更新与更新前 q、body pose、controller 逐位一致，零诊断、无提前脱手。
- 接触邻接稳定地址、BSR变化行更新、有效条目缓存读取已落实；没有新增kernel或grid同步。Franka额外持久存储约1.24MB。
- 稀疏/密集完整帧 kernel 时间和5.451/9.493ms；密集 CUDA event约9.43ms。密集维护0.952→0.789ms，整帧L2流量2118→1998MB；7ms目标未达。
- 验证/原始数据在 `results/contact-dynamic-rows-20261014/`；完整过程及未解决问题见[性能记录](franka-coacd-performance.md)。这些结果目录不进入Git。

## 历史验收（2026-10-11，非当前性能）

Franka 45×45、20×5、RF、dt=1/120：

- 原生路径：W1/W8 全程 420 帧抓取通过；最终 W1 Nsight 整步中位耗时 **8.03 ms**。
- BSR＋burst：W1/W8/W16 的 frame144 完整帧回放通过，包含搜索、DAT、AL；indexed128 与 BSR 对照结果逐位一致，重复运行一致，未覆盖接触数为零。
- 恢复后 W1 BSR＋burst 为 **6.42 ms**（CUDA event，5 次回放中位数）。测量口径与上述 Nsight 不同；本次没有重跑从第0帧全程使用 burst 的抓取。
- 详细数据、来源哈希见 [恢复记录](burst-recovery.md)；原生证据在 `results/production-validation/`，burst 证据在 `results/burst-recovery/recovery.json`。

## 运行

在仓库根目录执行：

```sh
# 离线构建当前三份 PCG 生产库
PYTHONPATH=src NVCC=/home/harper/miniconda3/bin/nvcc .venv/bin/python -m vertex_lab.aot.build_pcg
# 当前 BSR、动态行与容量检查
PYTHONPATH=src .venv/bin/python tests/performance/check_bsr_only.py --output results/bsr-only/contract.json
PYTHONPATH=src .venv/bin/python tests/performance/check_contact_sources.py
PYTHONPATH=src .venv/bin/python tests/performance/check_row_capacity.py
```

AOT构建、完整抓取和Nsight命令见 [测试说明](../../tests/performance/README.md)。

## 待接手

1. BSR＋burst 动态拓扑全程质量及本轮性能验收已完成，7ms目标仍未达；用户已要求停止优化、整理准备提交。已有ID重新出生的历史归属疑问保持open，未修改其物理语义。
2. Primitive 已在本轮按三点接入并验收，详见末尾本轮结果。旧独立 shape 路线未恢复；原三角片路径继续作为默认，形状输入启用几何特化。

## 备份

均位于 `/home/harper/Documents/`，不要覆盖解压到当前工作区：

- `vertex_lab-handoff-20261011.tar.gz`：清理前源码及旧 primitive 资产。
- `vertex_lab-burst-recovered-20261011.tar.gz`：找回的完整 burst 历史源码与生成器。

## 2026-10-11 重新接入前的代码审阅与方案

本节只记录审阅证据和建议，不定义生产算法，也不恢复旧合同的授权。
用户要求：阅读本交接；之前的 primitive 因冗余逻辑过多失败；重新接入时，
不引入计算距离等几何信息以及 DAT 特殊处理以外的代码；先审阅代码并给出方案。

- [x] 阅读交接及适用合同、数学定义。
- [x] 审阅当前搜索、候选几何、持久 slot、AL、刚体 Jacobian 和 DAT 接口。
- [x] 只读查看旧备份，定位应舍弃的独立流程与可审查复用的几何函数。
- [x] 给出限定改动边界的接入方案及验收顺序。
- [x] 实际接入、数值回归与性能验收（本轮完成；前次失败与撤回保留在历史记录中）。

按用户顺序先检查失败原因，再确定原管线接入位置，最后给出方案。
已读合同：runtime、runtime-search、contact-storage、multi-rigid-body-proposal、
dual-state-local-pcg、dual-state-dat-acceptance、vocabulary。
已读数学：runtime、multi-rigid-body-proposal、dual-state-dat。
旧备份的 convex-rigid-collision 合同和 morton-convex-collision 记录仅用于追溯。
审阅基线 HEAD 为 `448c14d`；开始时 README.md 和本记录已有用户未提交改动，保留。

### 发现与建议

下列 open 表示重新接入时尚未解决的接口问题；当前三角形路径不因这些限制而被判错。
archive 行号指 `vertex_lab-handoff-20261011.tar.gz` 内同名文件，通过 `tar -xOzf` 只读查看。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| PRIM-01 | P1 | 旧实现独立维护 shape 搜索和候选生命周期，不能整套恢复 | archive `shape_geometry.py:123–174,177–247` 自建树、bounds、pairs/count、distance/manifold 工作区并调度；archive `shape_contacts.py` 的 `retain_pairs/advance/discover` ；本轮验证：本轮仅新增纯几何宏/数据及原接口接线；无独立ShapeGeometry/ShapeContacts；stage-comparison.json各阶段调用数一致 | 舍弃 ShapeGeometry/ShapeContacts 及独立 query、pair retain 和几何发布流程；只审查复用纯几何函数 | done | y |
| PRIM-02 | P1 | 当前搜索缓存的身份编码、dirty 几何和队列消费只认识 VT/EE，单加距离分支不能发现 primitive | `runtime.py:173–195`；`retained_dat/grouped_cache.py:37–56,331–362`；`retained_dat/tile_grouped_cache.py:52–74`；`retained_dat/tile_search_cache.py:645–678` ；本轮验证：coverage.json：W8每world穷举5个近邻对均找齐，含三角片内部及独立点；rotation.json整形状旋转约束通过 | 在原几何域、叶子 AABB、查询输入及身份解码内接入 shape；使用原树维护、canonical/cache/queue 和 overflow，不旁挂 shape 队列 | done | y |
| PRIM-03 | P1 | 当前出生及旧 slot 刷新会把非 VT 当成 EE，且旧 slot 刷新直接排除 kind>=2 | `tile_contact_geometry.py:288–295`；`tile_contact_persistence.py:162`；`tile_runtime.py:129–170` ；本轮验证：coverage.json：接触退休/重新出生通过；sphere-plane-final.json：W8 reset/replay逐位一致 | 新生与 previous-live 刷新调用同一类型化几何求值，接入原 slot 身份/episode 生命周期；不另建 pair 历史 | done | y |
| PRIM-04 | P1 | 解析接触点不能用 CSR 路由顶点的位置替代；否则 prior slip、AL gap、力矩和 action 使用错误几何 | `tile_body_local.py:46–88,334–336`；`tile_contact_action.py:15–17,54–70`；`tile_contact_slots.py:158–180,258–267,561–571`；`results/primitive-geometry-attempt/attempt.json` 对称球落平面的错误力臂实测 ；本轮验证：operator.json、al.json、12个*-final.json：真实局部点的力/矩阵/AL及平面、形状对通过 | slot 只增加必需的刚体局部接触点与 owner 几何字段；原 force/AL/Jacobian 消费这些点，保留方程和装配流程 | done | y |
| PRIM-05 | P1 | DAT 当前约束 VT/EE 的跨侧端点，解析 shape 不能仅把最近点代入当成全形状约束 | `retained_dat/tile_contact_geometry.py:61–67,140–179`；`retained_dat/tile_relative_accept.py:22–61,520–595`；archive `tile_shape_motion.py:26–59,63–186` ；本轮验证：dat.json：120条整形状路径×51采样；rotation.json：40rad/s无渲染几何贴平面10帧无穿透；初始重叠明确拒绝 | 计算整个 shape 的 support gap、方向下界和旋转覆盖界，写入原 DAT 系数/活动集合，在原两 pass 内求 body 共同允许量 | done | y |
| PRIM-06 | P2 | 输入端已丢失解析形状语义；遗留 witnesses 参数也不代表功能可用 | `robot.py:223–253` 将 box/sphere/cylinder 转三角网格；`body_model.py:57–58` 要求表面；`contact_slots.py:21` 仅16通道；`tile_contact_slots.py:118–127` 留有未激活几何尾部写入 ；本轮验证：inputs.json：局部变换、单位、复合/混合输入、无渲染网格、保存加载和URDF选择均通过；默认URDF保留三角片 | 恢复最小形状参数/局部变换及单位、保存加载接线；逐个核对消费端，不能只开 witnesses 标志或恢复宽存储 | done | y |
| PRIM-07 | P2 | BSR/burst 也包含直接读取接触顶点的几何映射，不能仅更新 TileLang 消费端后宣称兼容 | `burst/common/assemble.cuh:33–120` 的接触系数及刚体交叉块 ；本轮验证：primitive_operator.cu独立调用生产C++装配；operator.json的BSR最大矩阵误差1.60e-4；原/analytic两组burst库离线构建通过 | 如接入此后端，只同步接触点/Jacobian 取值并做矩阵对照；不在 primitive 任务内重做 BSR/burst 逐帧调度 | done | y |
| PRIM-08 | P2 | 接手前HEAD已有无人使用的旧shape视图类型 | `git grep HEAD`确认`tile_types.py:167`的`ContactWitnesses`只有定义、无引用 ；本轮验证：ContactWitnesses定义已删除，src无残留引用 | 删除未使用类型；不随新接入恢复独立shape状态视图 | done | y |
| PRIM-09 | P2 | 旧witnesses开关仍贯穿接口和预编译选择，但True只会报错 | HEAD `kernel_api.py:38,51,115,605,645,749`；`tile_body_local.py:334`、`tile_body_action.py:15`、`tile_contact_action.py:15`；`aot/inventory.py:28–38`仅构建False ；本轮验证：失效witnesses开关已删除；实际几何选择与460个本机预编译产物一致；precompiled-primitive.log禁止编译器导入/进程仍全部通过 | 清理失效接口及关联预编译选择；必要的几何特化按实际实现绑定，离线构建与调用保持一致，不恢复旧shape调度 | done | y |
| PRIM-10 | P2 | 原发布器仍留有旧shape的未启用几何/材料参数分支 | HEAD `tile_contact_slots.py:107–126,172–186`；所有调用未传可选参数，`contact_slots.py:21`固定16通道 ；本轮验证：未使用材料覆盖参数及旧shape-plane slot诊断分支删除；局部点/prior实际消费由operator.json、al.json验证 | 将实际需要的接触点几何字段纳入统一接口并完整接通；删除最终仍无调用的参数/分支，不保留第二套发布路径 | done | y |

### 提议的最小接入边界

采用原有双状态刚体管线。几何输入暂按旧任务的 sphere/box/capsule/cylinder
及已有准备好的 convex piece 理解；本轮不启动资产分解、导入器重构或求解器迁移。

1. **输入与 broadphase 几何。** 仅保存类型、尺寸/凸体数据、body 局部变换和稳定
   shape ID。在原场景准备中扩展叶子/查询几何描述和身份解码；shape 进入原搜索域，
   原 refit/grow/query/filter 计算其完整扫掠 AABB。shape 查询任务放进已有查询任务域，
   不增加 shape 专属 BVH owner、query 调用链或候选数组。原 soft VT/EE 保留；
   替换的刚体渲染三角形不重复参与碰撞。必须覆盖 shape–soft triangle、shape–shape
   和独立 collision vertex；不能只查软体顶点而漏掉三角形内部。静态类型/ID/参数绑定
   属于几何接入的必要接线，具体 diff 仍逐项审查，不能借此扩建调度框架。
2. **距离与接触几何。** 在原候选消费 kernel 内按类型求距离、法向、双方接触点、
   soft 重心权重和稳定特征身份；平面/面接触需要的多接触点仍由该候选的几何求值产生。
   复用原 raw/geometry 发布阶段，不另建 distance→manifold→record 的整容量多 pass。
   旧 support、distance、manifold 宏可以逐个审查取用，不恢复其独立 program/manager。
3. **持久接触与消费。** 原 previous-live 遍历重新求解析特征几何；新候选在原发布点
   按完整特征身份匹配。原 warmstart、episode、retire/birth、排序/CSR 和 AL 时机继续拥有
   状态。局部接触点由 slot 唯一保存，刚体位置按指定姿态变换；prior、trial、Jacobian
   使用同一个冻结局部点。body 的路由顶点仅负责原 CSR 归属，不代替实际接触点。
   只改这些位置/Jacobian 的计算和必要参数传递，不新增 AL、响应或求解分支。
4. **DAT 特殊几何。** broadphase 覆盖整个 shape 的旋转路径；分离约束对全 shape
   support 区间成立。shape–triangle 覆盖三个软端点，shape–shape 对双方完整形状成立；
   shape–plane 上限在原传播前加入。沿原 coefficients/active/factors、两 pass 和单次
   anchor 发布处理，保留相对运动、每 body 共同系数、status32 和容量检查。
   不增 CCD、全局缩步、额外接受轮次或失败 fallback。

明确排除：ShapeContacts/ShapeGeometry、独立 shape cache/pairs/count/history、
第二套排序或 CSR、额外发布/修补 pass、private stream、运行时编译、求解器改造。
原 force slot 与 DAT 各自已有的工作区职责继续保留；“复用原队列”不代表用 AL 接触子集代替 DAT。
旧源码的几何中间量也不能不加审查整套保留；优先候选线程局部计算，持久字段只保存下一消费者必需的数据。

### 实施与验收顺序建议

先完成输入/统一候选几何接线，用穷举几何 oracle 检查候选覆盖、重复身份、dirty 更新及 overflow；
再完成新生与持久 slot 几何、prior/trial 接触点和 Jacobian；最后完成 whole-shape DAT。
这些改动只有全部通过后才构成可用 primitive 接入，不能以中途可运行的独立系统交付。
合同在后续实际实施前按被接受方案更新；本轮不修改合同或数学定义。

验收包含：

- 无 primitive 的原路径回归；相同输入下重复确定性、W1/W8/W16 world 隔离、空接触、
  容量不足、reset 和 graph；候选包含三角形内部、边与面接触、standalone vertex。
- 距离/法向/局部点及单位变换；虚功、作用反作用/力矩、显式矩阵 action/对角块对照，
  摩擦物理 prior 与 AL endpoint；存续、退役和同轮 slot 复用。
- DAT 共同平移、双向闭合、大旋转薄障碍、shape–plane、第三方限步、body 刚性和失败锁存。
- Franka 45×45、20×5、RF、dt=1/120，W1/W8 从第0帧完整420帧；保持输入和求解预算。
  用同次构建、同一测量口径的 Nsight 比较三角形/primitive 全步和子阶段；不以少几个 launch
  推断性能合格，也不把历史 CUDA event 与 Nsight 数值直接比较。覆盖已接受 BSR/burst 的对应
  矩阵/完整帧回放时，单独注明其逐帧入口仍未接入。

本轮仅静态审阅及备份只读检查，未运行 GPU 回归或新性能测量。历史7.35→12.23ms来自交接/
旧记录；已确认独立调度存在，未通过本轮实验分离距离算法、候选数量和调度各自的耗时贡献。

## 2026-10-11 实施

用户在上述方案后回复“试试吧”，授权按该边界尝试接入。PRIM-01至PRIM-07的建议已接受，
验证前保持open。先更新 primitive-geometry 合同及刚体合同接口；不改数学定义。
备份仅解压到 `/tmp/vertex-primitive-review` 供逐函数比对，未覆盖工作区。

### 实施尝试的结果（未完成）

尝试把 shape 身份放进原查询域，通过原 queue → geometry → slot 链路发布；
未恢复独立 ShapeGeometry/ShapeContacts。为让原消费者读取实际接触点，草稿还扩展了
slot 局部点、packed pose 绑定及若干 stride 参数。**这些运行时改动均已撤回**，
当前已有的生产源文件与本次实施前一致。README 和本交接开头的用户改动保留。
草稿仅保存在 `/tmp/primitive-rejected-integration.patch`，不是可应用的完成补丁。

证据位于 `results/primitive-geometry-attempt/`：

- `primitive-step.log`：两球、无平面、2 sweeps / 3 PCG 的一步测试产生了原 slot
  `[2,0,1]`，但只能说明这一个例子的基本接线可运行，不能作为全流程验收。
- `primitive-plane.log` / `attempt.json`：半径0.02、质心`(0,0,0.0205)`、零初速度、
  水平地面、竖直重力的球体，一步后横向位移约`(1.21456e-4,1.21456e-4)`，
  四元数x/y分量约`(-0.005073,0.005073)`。对称性要求没有这两个方向的运动。
  平面消费者仍读取路由网格角点，力臂错误，**验证失败**。
- 多接触点的几何特征、平面whole-shape DAT、BSR实际接触点尚未完成，
  不把单球对测试当成这些功能已经支持。没有进行Franka420帧或性能验收。
- 恢复后的小场景AOT smoke被现有安装库缺少
  `tile_dual_transition.dual_transition_program:["trial_step",64]`挡住；没有打开生产JIT、
  没有覆盖AOT库。另行使用显式development模式核查原源码，结果见下文。

最终仅保留不被Simulation调用的几何输入、support/距离函数和几何单测；
没有新增运行时owner、队列、历史、状态绑定或调度。它们是后续接入可用的几何组件，
**不等于primitive已经重新接入**。PRIM-01至PRIM-07继续open。

下一次接线必须先让刚体与平面消费者明确接受实际的冻结局部接触点，再接候选身份；
不能把routing ID传播到需要物理位置的接口。平面接触仍应复用原平面AL状态与流程。
对称球落平面、接触虚功以及显式矩阵对照必须在大场景前通过。

保留的几何检查：

```sh
PYTHONPATH=src .venv/bin/python tests/body/check_primitive_geometry.py
ruff check src/vertex_lab/primitive.py src/vertex_lab/convex.py src/vertex_lab/tile_shape.py tests/body/check_primitive_geometry.py
```

23个GPU案例通过，输出`results/primitive-geometry-attempt/geometry.json`。
覆盖sphere/box/capsule/cylinder/convex在0和0.7rad旋转、1和1000倍长度单位下的
已知距离、单位法向、双侧witness差值，并用CPU support独立检查分离平面证书；
另含sphere–triangle内部、sphere–独立点与sphere重叠状态。ruff检查通过。
这不是manifold、DAT或完整仿真的验证。

测试开发时，固定`2e-4`法向分量误差断言曾失败（最大误差约`6.15e-4`）。
GJK终止容差约束距离证书，并不直接约束法向分量；最终测试改为独立support
证书误差不超过`2e-7 * length_scale`，同时保留已知距离、单位法向和witness一致性。
未修改算法容差或增加失败fallback。

恢复检查完成：

```sh
PYTHONPATH=src VERTEX_KERNEL_MODE=development .venv/bin/python tests/body/check_rigid.py --worlds 1 --rf --frames 3 --output results/primitive-geometry-attempt/native-source-w1.json
```

原源码W1、RF、3帧通过，最大刚性误差`2.645581798077501e-08`。
这是显式development构建的源码smoke，不代表缺失AOT变体已经补齐，也不是420帧或性能验收。
现有生产源文件没有diff；新加的三个源文件仅含几何数据/计算，Simulation不引用它们。
主刚体合同也恢复为原来的生产状态描述；primitive-geometry独立文件明确标注目标尚未实现。
最终`git diff --check`及四个新增Python文件的ruff检查通过。

### 用户要求重新思考后：收敛实施顺序

用户指出本质是把三角片扩展为几何体，要求重新思考后续做法。
重新检查原代码：`tile_contact_slots.publish_geometry`已有`prior/markers/local_points`
几何参数，但`tile_body_local.body_contact`仍直接以`Q[v]`取力臂，
`tile_contact_action.contact_action_program`明确只支持三角形；平面DAT也直接读顶点。
这进一步定位PRIM-04为几何表示在消费端未接通；不需要借此增加求解或调度流程。
本次仅复查并记录，没有修改生产代码或合同。

修订建议：先明确并贯通原管线的几何表示，再接各形状的计算。
三角形接触点由原顶点权重确定；primitive接触点由物体自身坐标中的点及已有刚体
位置/姿态确定。所有接触位置和力臂消费者（包含平面）遵循相同取值规则。
直接传入已有刚体状态，不再次采用把位姿迁入packed标量缓冲、连带更改world stride
的草稿做法。随后在原搜索几何、原接触几何中扩展形状类型，并补whole-shape DAT。
球、盒等是这一个接口的几何实现和测试用例，不按形状分别建立接入流程。
原候选/slot生命周期、受力公式和DAT接受顺序继续由现有实现拥有。

### 接手前旧shape残留审阅

用户明确指出关注的是接手前已经提交的失败shape路线。本次用`git grep HEAD`核查，
确认PRIM-08至PRIM-10均已存在于接手基线`448c14d`，不是本轮新增。
所以撤销本轮diff不能代表旧残留已清完。旧残留已纳入本轮清理，完成情况见下方最终验收。
`dat-lock-primitives.json`实际是仍由`check_separating_plane.py`读取的VT/EE回归数据，
不是废弃shape队列；代码中的通用primitive字样也不能作为删除依据。

### 本轮明确授权：清理旧代码并完成三点接入

用户要求：1.清理旧失败shape代码；2.按三点接入；保持简洁，保护原高速三角片处理框架，
只能在框架内增加几何支持。先清理无调用类型/失效接口，再补几何点、类型化搜索与距离、
whole-shape DAT。PRIM-08至PRIM-10已按授权清理并完成验证。
使用现有刚体状态，禁止前次packed pose搬迁；原三角形按静态几何选择保留原算术路径。

### 本轮实施与已取得证据（2026-10-11）

已在原候选/previous-live、slot、平面、刚体 force/action 及 DAT 内接入几何，
没有恢复独立 shape manager、搜索队列、历史、CSR、调度或 pose 镜像。
清除了 ContactWitnesses、旧 witnesses 报错开关、未消费的材料覆盖参数，
以及旧 shape-plane slot 的诊断分支。原 native 类型采用编译期几何选择。

验证结果保存于 `results/primitive-geometry-attempt/`：
- `geometry.json`：sphere/box/capsule/cylinder/convex 及 triangle/point 共23组距离/支持面测试通过。
- `operator.json`：力、矩阵作用、预条件和PCG解与独立 JᵀKJ 对照通过；C++ BSR最大矩阵误差1.60e-4。
- `al.json`：8个不同world的 prior slip、摩擦投影、AL及episode对照通过，最大绝对误差4.30e-6。
- `dat.json`：120组whole-shape DAT，覆盖形状对和三角片、旋转和平移、长度缩放；每条路径51点无穿透。
- `coverage.json`：原搜索在W8均找齐5个近邻对，含大三角片内部、独立顶点与shape对。
- `inputs.json`：局部变换、复合形状、mesh混用、无渲染网格、单位、保存加载、URDF选择通过。
- sphere/box/capsule/cylinder的平面与同型形状对30帧均通过；胶囊平行线段距离已改为解析计算，修正通用距离法向引起的微小横向偏移。

验证期间修正无平面解析场景的空PlaneState宽度；离线构建还发现基线生产选择表
遗留的world_tile首参数顺序（material、PCG/RF vectors），按现有函数签名更正并去重。
这只是构建选择，不修改求解调度。输入测试夹具曾让独立点落在软三角片上，触发了
正确的非分离失败；修正夹具为分离输入后覆盖测试通过。
全程三角片回归、reset/replay及最终匹配性能测量已完成，结果见下方最终验收。

### 本轮最终验收

- 三点均已接通：实际接触点 → 原 force/AL/Jacobian；形状 bounds/distance/接触面 → 原搜索与slot；全形状运动界 → 原DAT两pass。
- sphere/box/capsule/cylinder/convex的平面和同型对，以及横置capsule/cylinder，共12个30帧场景通过。
- 最终预编译库运行上述场景、W8 reset/replay、混合搜索覆盖、退休/重生、容量和重叠失败检查、JᵀKJ及BSR对照，全程compiler imports=0、subprocesses=0。
- 40rad/s的偏置球、长盒、胶囊、圆柱近地旋转通过，最低间隙约0.002m；没有依赖渲染网格。胶囊平行最近线段取重叠中点；圆柱两端及胶囊端点的几何特征身份区分，避免端点切换沿用错误历史。
- 原三角片Franka 45×45、20×5 RF、dt=1/120，W1/W8均完成420帧；W1保持阶段高度与双指接触力对改动前逐位一致。
- 同机、相同frame144、5次恢复回放的Nsight整步中位数：W1 **7.563→7.244ms**，W8 **14.776→14.493ms**。没有观察到整步性能退化，不把小幅波动解释为加速。
- 独立逐阶段Nsight（W1 eager、3次恢复）：阶段调用数完全一致；GPU核函数耗时合计8.966→9.100ms（约1.5%波动），contact refresh 0.610→0.600ms，DAT 3.219→3.271ms，local PCG 3.926→4.000ms。此口径不同于CUDA graph整步时间。
- 原预编译材料/接触/查询/平面DAT/关节导数测试通过；43/45网格W8场景通过。实际测过的native内核指纹与最终安装产物逐项一致。
- 本轮仅补充和校正离线构建选择；world数仍是运行时尺寸，未重新引入运行时JIT。完整构建与增量补齐后本机库含460个产物，burst原/analytic变体均已构建。

证据索引：`results/primitive-geometry-attempt/validation.json`；原始Nsight及stage-comparison、
precompiled-primitive.log、precompiled-soft.log、precompiled-library.log在同目录。
数学独立宏测试显式使用development模式；生产端到端测试明确禁止导入编译器或启动子进程。
BSR/burst只同步接触点几何并验证矩阵，不改变交接中另列的通用逐帧接入任务。


## 2026-10-11：凸体包围盒收紧，验收尚未完成

用户明确限制的是冗余候选检查，保留20个CoACD凸体。已在原coverage guard内
计算并缓存整形体运动包围盒，由原refit/grow/query读取，没有新增搜索阶段。
frame144候选检查87204→3787；同普通PCG口径，W1整帧33.018→15.223ms，
W8整批65.145→25.157ms。原三角片W1/W8抓取采样与修改前完全一致；原BSR+
burst回放也通过。凸体W1现通过420帧，但W8后段掉布，不能标为全部验收。
运动包围盒、旋转缓存失效及抽查的77440对完整接触候选检查通过；这些检查不能
替代全轨迹失败原因定位。COACD-01/02保持open。详细记录与原始证据见
[CoACD性能记录](franka-coacd-performance.md)及`results/franka-coacd/tight-bounds/validation.json`。


## 2026-10-11 用户要求“收回”后的当前实现

凸体对接触已收回为原候选/持久slot流程中的几何分支：每个图元对一个最近点，
删除多点裁剪、特征编号及专用接触发布函数；平面采样也不再凭特征编号清除历史。
新生/续期/退役/去重/AL仍由原框架负责，保留紧扫掠包围盒、真实刚体接触点和整形状DAT。
GJK对完全等价的支撑顶点取几何平均，避免单点面接触偏在角落；无新增阈值。

最终原三角片W1/W8的420帧抓布逐项与此前结果一致；CoACD W1/W8均通过完整抓布。
原生持久化规则下的面→边接触身份/力历史、对称方块及平面接触回归通过。
性能仍未达目标：普通PCG/RF完整frame144，Nsight7次回放中位W1约14.63ms，
W8整批约24.59ms。不得与已接受的约6.5ms BSR/burst路径混称为性能验收完成。
详情和未完成性能项见franka-coacd-performance.md及results/franka-coacd/geometry-only/final/。


## 2026-10-12：Franka 脱手与远处 primitive 污染修正

旧20×5基准已从原source重新运行，1261个状态和1260个控制与归档逐位一致。此次确认并修正两处问题：解析body-plane分支必须沿用原mesh的平移加叉积运算；第二次抓取必须按当前布块范围对准真实夹持面，不能沿用第一次贴地抓取的指尖偏移。没有合入RF归约/接触缓存运算顺序实验，没有改摩擦、阻尼、材料、dt或20×5预算，没有新增kernel/调度。

最终普通、远处胶囊、实际接触胶囊均完成1260帧两次折叠，无计划张手之前的脱手；远处胶囊与普通轨迹全程逐位一致。证据、失败中间版本、原配置区别及性能口径见[性能与正确性记录](franka-coacd-performance.md)末节。视频为`results/franka-correctness-20261012/fold-verified-comparison.mp4`。

纯三角片BSR/burst完整frame144回放中位6.097ms，接触胶囊7.884ms。这不是连续burst折叠视频；无GJK直接几何与旧法向演示仍保留在各自已声明的隔离实验范围。生产安装产物只增量更新body-plane算术修正。

## 2026-10-12 首次夹紧异常拱起：当前修复与验收状态

用户确认异常发生在**第一次夹紧指头周围**，无胶囊也有；不能用第二次折叠IK、平均加速度或“没有脱手”掩盖。前述pad居中抓取补偿已删除，示例恢复原控制规划；IK固定底座实验已撤回。`examples/franka_fold.py`相对HEAD仅保留默认直接使用生产src。

用户明确要求的“旧法向＋新切向”已写入生产TileLang/prepared/burst消费者并通过独立膜单元检查、W1/W8普通抓取与完整帧burst回放。地面摩擦仍0.7，mesh摩擦1.6。

定位到旧基准与当前求解间三处有限精度差异的组合：RF种子求和顺序、先缓存K(Jp)再加权的接触action顺序、DAT在原gamma已留足舍入余量时仍额外减去固定间隙。恢复前两处原运算顺序，并只在gamma余量不足时保留原舍入扣除后，隔离版本前243帧q与旧视频逐位相同；第一次夹紧拱起消失。完整1260帧完成且两次抓取无提前释放，但从244帧开始仍有后续数值差异，不能宣称全程逐位一致。直接删除DAT舍入保护的实验在重复接近平面的第7步失败，已拒绝；条件扣除版本保留0.80094µm正间隙且status0。

生产代码已按上述最小修正写入，原kernel/队列/动作数不变；463项AOT离线重编译完成。实际生产入口的普通折叠`final-control`前243帧与旧基准逐位相同，1260帧两次抓取无提前释放。首次夹紧形态回归接受生产结果，拒绝旧错误结果。远处胶囊`final-far`全程布位置、刚体姿态和控制逐位相同。W1/W8普通抓取、独立native/primitive算子、RF和DAT正间隙回归通过；完整frame144 BSR/burst回放W1中位5.229ms。这不是连续burst折叠验收。

视频`results/production-old-normal-20261012/final-grip-comparison.mp4`依次为旧基准／错误版本／生产修正，首次夹紧局部拱起已消失。仍未解决：实际接触胶囊的`final-mixed`第二次抓取失败；隔离的pad居中和IK连续性补偿也失败，均未合入。VISUAL-03保持open，不沿用上文旧实验的“全部通过”结论。证据索引为同目录`verification-final.json`，详细范围见`docs/records/franka-coacd-performance.md`。
