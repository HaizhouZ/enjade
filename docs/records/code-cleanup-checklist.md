# 全仓逐文件清理验收表

状态基准：2026-10-29。本表按当前工作区实际存在的代码文件建账，包含未跟踪的新源码、示例、脚本和测试；不包含已删除文件、忽略的构建产物、缓存及实验输出。新增或删除源码时必须同步此表。

**所有单元格初始为 TODO。以前修改过、能导入或有旧测试记录，都不等于本轮通过。**

每个文件必须检查全部 10 项。只有明确不适用时可写 `N/A（具体理由）`，不能留空或跳过。通过写 `PASS（证据编号）`；待修改或待验证保持 `TODO`。文件完成需全部单元格为 PASS 或有理由的 N/A，并完成对应调用方清理。

不以删满某个行数作为正确性证明；也不能将一组展开转移为另一组转发后声称完成。保留 6D 刚体、ABD、FEM/四面体及用户要求保留的功能。用户手工禁用的代码不擅自恢复。

2026-10-30：关节 DAT 的实现已并入 `model/joint_block.py`，刚体装配方法已并入 `model/body_runtime.py`，MPM 矩阵实现已并入 `model/mpm_solver.py`；旧文件行已从清单移除。Franka 第 91 帧的 446 条刚柔约束单轮重放与记录逐位一致，但该帧没有软体自接触；31 自由度的 10 条真实几何约束独立求解与 HiGHS 一致，不代表历史轨迹通过。更广泛的生产轨迹和性能验证仍待完成。

PCG 矩阵与装配数据合并为 `AssemblyData` 后，受影响的 PCG/MPM AOT 核已重建；布料、双 6D 刚体关节、双 ABD 刚体关节的短程图执行各完成 2 帧，错误码为 0；MPM 与刚体接触完成 2 步，粒子坐标有限且状态码为 0。这些检查尚不覆盖完整抓取、密集接触及性能。

DAT 的 refinement 核由类中的核声明生成绑定，不再手写绑定清单；共同 native 配置和 trace 前缀在类中声明一次。生产产物已更新，5×5 布与运动刚体场景完成图捕获和一步，位置有限；尚未覆盖完整抓取及性能。

## 优化选项

| 编号 | 选项 | 必须检查的内容 | 状态 |
|---|---|---|---|
| C01 | 唯一链路 | 删除旧路径、废弃分支、兼容接口与无调用代码；保留用户明确要求的生产功能。 | TODO |
| C02 | 成员方法 | 计算直接写成所属类的方法；清除手写 program → main 工厂、同义转发与多层套壳。构建导出由现有 export_methods 处理。 | TODO |
| C03 | 原生声明 | 数据在所属类中使用原生 T.Tensor / IR 声明；不重造 TensorSpec、Annotated、field 元数据或参数描述语言。 | TODO |
| C04 | 唯一所有权 | 每份状态只有真实所有者；不再复制到临时 state、lifecycle、arguments、字典或对象，只为下一层展开。 | TODO |
| C05 | 继承复用 | 共同数据和行为提取到有实际语义的父类或容器；避免 Previous/Next、geometry、pair、acceptance 等重复声明与逐项拷贝。 | TODO |
| C06 | 直接绑定 | 删除 prepare_call、手工参数清单、变体条件展开和仅用于展开的参数包；运行时直接绑定已有 owner，禁止用同样长的属性转发表替代参数表。 | TODO |
| C07 | 静态访问 | 移除字符串 operation 分派、getattr/setattr 拼装、SimpleNamespace 及动态字段访问；流程用显式成员调用，外部文件格式与必要文本标识单独说明。 | TODO |
| C08 | 重复与文件合并 | 检查重复代码和手工展开；按职能合并职责紧密的文件，避免新增耦合；不得压行或把重复搬到别处。 | TODO |
| C09 | 资源所有权 | 删除重复分配、重复 view/拷贝、临时记录；缓冲区由所属对象长期持有、合理复用，不增加在线 CPU 工作和 GPU 数据往返。 | TODO |
| C10 | 构建一致 | 同步 AOT 导出、调用方、类型与文档；没有双 ABI、哈希选旧版本或兼容兜底，避免增加新的自制转发框架。 | TODO |

## 逐项执行细则（适用于每个 src 文件）

**静态类型声明硬性规则：** 每个 `self` 成员必须在真实所有者类中以 `成员名: 实际类型` 显式声明；真正共享的成员可由真实父类声明，子类专有成员只能声明并由其自身使用。仅在方法中赋值、依赖子类动态补充或用 `Any` 和动态属性冒充声明均不合格。运行时张量使用实际运行时类型，核内张量使用原生 `T.Tensor`。原有 PASS 需按新规则重新核对。

**类成员声明硬性规则：类方法只能访问其所在类明确声明或从真实父类继承的成员。禁止基类方法访问只由某个子类临时补出的 `batch`、`pcg` 或其他字段；应将方法移到声明并拥有这些成员的实际类中。逐方法核对 `self` 成员及继承关系，不得以动态补字段、别名或临时包装绕过。


**静态访问补充规则：** 不使用 `.find` / `.get` 进行节点或映射访问；按明确的结构、字段和子节点遍历实现。逐文件重新核对，旧记录不代表满足本条。

**全局硬性规则：凡方法能够通过所属对象、已有成员对象或其真实数据所有者直接访问的数据，一律不得再以外部参数重复传入。** 逐一核对方法签名、全部调用点和数据所有权；把数据先复制、别名、打包，再作为参数传递也不合格。局部索引、计算结果和对象确实不持有的算法输入可以作为参数，必须保留清楚的语义。TileLang 成员宏应通过绑定直接访问对象，不得手动重复传递对象或其已有字段。此规则适用于 `src/` 全部文件，原有 PASS 不能自动证明已符合新规则，必须重新核对。


按文件逐一完成 C01–C10，再处理下一个文件；为删除当前文件的转发，可同时修改直接调用方。只整理 `src/`。不按单个检查项跳遍全仓，不为每个文件重复运行整套测试。

- **C01 唯一链路**：追踪生产调用和 AOT 导出，删除不可达的旧 DAT、旧实现、兼容分支、未使用的工厂和死字段；保留 6D 刚体、ABD、FEM（含四面体）等现有生产功能，用户手动关闭的内容不恢复。
- **C02 成员方法**：找出依赖某一对象状态的模块级函数、宏及其调用方，收进真正拥有该状态的类；删除 `program → main`、仅改名的成员包装及套壳。成员方法不能继续原样接收该对象已经持有的整组字段。
- **C03 原生声明**：直接在实际数据类中声明 `T.Tensor` / IR 类型；禁止自制 `TensorSpec`、`Annotated`、`field` 描述和第二套参数语言。核对形状、类型和实际 buffer 所有者。
- **C04 唯一所有权**：逐项检查构造函数里的 `self.x = other.x`、字典装包、临时 state 和拆包；只保留真实拥有的数据或有明确生命周期的引用，不建立仅用于转发的副本。 编译期为生成内核构造符号对象本身不违反此项；只有额外复制、重复声明或无意义转发才需要清理。
- **C05 继承与组合**：仅在多个实现确有相同数据或行为时使用有意义的共同父类；删除只为了移动函数而新增、没有真实共享状态的 `Operations`/`Mixin` 基类。不能靠继承或别名隐藏重复赋值；不同对象应组合引用真实所有者。 同一类数据因维度、表示方式或配置不同而改变类型／形状时，应让真实数据类通过构造参数直接生成所需声明；禁止先创建默认成员，再由子类重复创建或覆盖。只有确实共享的数据与行为才使用该类模板。
- **C06 精简参数与绑定**：检查每个成员方法及其调用，删除可由 `self` 或既有 owner 获得的 tensor、配置与重复参数；不要先建临时参数对象再展开。删除 `prepare_call`、手动参数表、`property(lambda ...)` 属性转发表；调用阶段与导出阶段均直接绑定真实对象。
- **C07 静态流程**：移除内部字符串 operation、模式分派、`getattr`/`setattr`、`SimpleNamespace` 和按字段名拼接；使用明确成员、类型及控制流。外部格式中的字符串、日志文字及确有必要的外部协议不属于内部动态分派。
- **C08 合并重复**：逐段检查同义函数、结构相同的核、重复初始化和手工循环展开；可共享的计算统一到所属类或编译期循环。禁止压行、机械展开、只换名字或把重复搬到其他文件来制造净删行。同时按实际职能检查文件边界：可以共享依赖、职责紧密且合并后不增加耦合的模块尽量合并；独立层、不同依赖方向或合并会形成循环依赖的模块保持分离。新增此项前的 C08 通过记录仍需核查文件边界。
- **C09 数据与资源**：区分 Python 引用与 GPU 分配；消除重复分配、view、拷贝和写后再读的中间记录，让长生命周期 buffer 由其实际使用者持有。不能引入每 outer 的 CPU/GPU 往返或额外同步。
- **C10 AOT 一致性**：成员、变体、导出参数和运行时绑定一次改全；删除旧 ABI、旧自动绑定与兼容分支。核对生成的绑定字段和类声明；源码变更后，旧 AOT 产物不算验证通过。

TileLang 宏绑定以实际编译行为为准：已有成员宏可绑定对象，调用时不应再手动传入同一对象或复制其字段。旧 PASS 仅说明原证据覆盖范围，新增细则须重新核对后才能对该细则标通过。

## 文件矩阵

共 **315 个代码文件，3150 个检查项**。行数仅为本轮建表基线，不代表可删除量。

### examples

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [franka_cloth.py](../../examples/franka_cloth.py) | 398 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [franka_fold.py](../../examples/franka_fold.py) | 330 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [franka_pour.py](../../examples/franka_pour.py) | 363 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [franka_sand_bag.py](../../examples/franka_sand_bag.py) | 306 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [mpm_liquid_bag.py](../../examples/mpm_liquid_bag.py) | 214 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [mpm_lite_contact.py](../../examples/mpm_lite_contact.py) | 160 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [sealed_sand_bag.py](../../examples/sealed_sand_bag.py) | 197 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [two_franka_sand_bag.py](../../examples/two_franka_sand_bag.py) | 340 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### scripts

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [assess_dual_state_grasp.py](../../scripts/assess_dual_state_grasp.py) | 95 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [audit_grasp_determinism.py](../../scripts/audit_grasp_determinism.py) | 208 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [baseline_fixture.py](../../scripts/baseline_fixture.py) | 26 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [build_core_soft_gripper.py](../../scripts/build_core_soft_gripper.py) | 134 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [configure_grasp_cloth.py](../../scripts/configure_grasp_cloth.py) | 129 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [grasp_input.py](../../scripts/grasp_input.py) | 197 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [guard_gpu_check.py](../../scripts/guard_gpu_check.py) | 87 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [prepare_pour_visuals.py](../../scripts/prepare_pour_visuals.py) | 117 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [reconstruct_bag_liquid.py](../../scripts/reconstruct_bag_liquid.py) | 142 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [reconstruct_pour_liquid.py](../../scripts/reconstruct_pour_liquid.py) | 86 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_bag_studio.py](../../scripts/render_bag_studio.py) | 315 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_depth.py](../../scripts/render_depth.py) | 36 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_dual_state_grasp.py](../../scripts/render_dual_state_grasp.py) | 162 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_franka_pour.py](../../scripts/render_franka_pour.py) | 308 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_g1_comparison.py](../../scripts/render_g1_comparison.py) | 207 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_grasp_iterations.py](../../scripts/render_grasp_iterations.py) | 294 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_mpm_liquid_bag.py](../../scripts/render_mpm_liquid_bag.py) | 236 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_mpm_lite.py](../../scripts/render_mpm_lite.py) | 194 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_robot.py](../../scripts/render_robot.py) | 136 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_scene.py](../../scripts/render_scene.py) | 190 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_sealed_sand_bag.py](../../scripts/render_sealed_sand_bag.py) | 213 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [simulate.py](../../scripts/simulate.py) | 107 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [simulate_dual_local_pcg.py](../../scripts/simulate_dual_local_pcg.py) | 189 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [simulate_grasp.py](../../scripts/simulate_grasp.py) | 226 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [simulate_robot.py](../../scripts/simulate_robot.py) | 97 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### src/vertex_lab

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/__init__.py) | 1 | N/A（ROOT01：仅包说明，无生产链路） | N/A（ROOT02：无函数或类） | N/A（ROOT03：无成员或设备声明） | N/A（ROOT04：无状态） | N/A（ROOT05：无类） | N/A（ROOT06：无调用或绑定） | N/A（ROOT07：无动态访问） | N/A（ROOT08：仅包说明，无重复） | N/A（ROOT09：无缓冲） | N/A（ROOT10：无 AOT 内核） |

### src/vertex_lab/aot

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/aot/__init__.py) | 5 | ✅ PASS（AI01） | N/A（AI02：无函数或类） | N/A（AI03：无成员或设备声明） | N/A（AI04：无状态） | N/A（AI05：无类） | N/A（AI06：无调用或绑定） | ✅ PASS（AI07） | ✅ PASS（AI08） | N/A（AI09：无缓冲） | N/A（AI10：无 AOT 内核） |
| [backend.py](../../src/vertex_lab/aot/backend.py) | 87 | ✅ PASS（AB01） | ✅ PASS（AB02） | N/A（AB03：无类成员与设备参数声明） | N/A（AB04：无实例状态） | N/A（AB05：无类） | ✅ PASS（AB06） | ✅ PASS（AB07） | ✅ PASS（AB08） | N/A（AB09：不分配运行时缓冲） | ✅ PASS（AB10） |
| [bindings.py](../../src/vertex_lab/aot/bindings.py) | 160 | ✅ PASS（ABN01） | ✅ PASS（ABN02） | ✅ PASS（ABN03） | N/A（ABN04：仅构建期生成，无运行时状态） | N/A（ABN05：无类层次） | ✅ PASS（ABN06） | ✅ PASS（ABN07） | ✅ PASS（ABN08） | ✅ PASS（ABN09） | ✅ PASS（ABN10） |
| [build.py](../../src/vertex_lab/aot/build.py) | 258 | ✅ PASS（ABLD01） | ✅ PASS（ABLD02） | N/A（ABLD03：无类成员或设备声明） | N/A（ABLD04：无常驻实例） | N/A（ABLD05：无类） | ✅ PASS（ABLD06） | ✅ PASS（ABLD07） | ✅ PASS（ABLD08） | N/A（ABLD09：离线构建无仿真 GPU 缓冲） | ✅ PASS（ABLD10） |
| [build_runtime.py](../../src/vertex_lab/aot/build_runtime.py) | 65 | ✅ PASS（ABR01） | ✅ PASS（ABR02） | N/A（ABR03：无类成员与设备声明） | N/A（ABR04：无实例状态） | N/A（ABR05：无类） | ✅ PASS（ABR06） | ✅ PASS（ABR07） | ✅ PASS（ABR08） | N/A（ABR09：离线编译无仿真缓冲） | ✅ PASS（ABR10） |
| [declarations.py](../../src/vertex_lab/aot/declarations.py) | 177 | ✅ PASS（AD01） | ✅ PASS（AD02） | ✅ PASS（AD03） | ✅ PASS（AD04） | N/A（AD05：无需复用的类层次） | ✅ PASS（AD06） | ✅ PASS（AD07） | ✅ PASS（AD08） | N/A（AD09：离线声明无仿真 GPU 缓冲） | ✅ PASS（AD10） |
| [dispatch.py](../../src/vertex_lab/aot/dispatch.py) | 63 | ✅ PASS（ADS01） | ✅ PASS（ADS02） | N/A（ADS03：无类与设备声明） | ✅ PASS（ADS04） | N/A（ADS05：无类） | ✅ PASS（ADS06） | ✅ PASS（ADS07） | ✅ PASS（ADS08） | N/A（ADS09：不分配仿真 GPU 缓冲） | ✅ PASS（ADS10） |
| [install.py](../../src/vertex_lab/aot/install.py) | 98 | ✅ PASS（AIN01） | ✅ PASS（AIN02） | N/A（AIN03：无类成员或设备声明） | N/A（AIN04：无实例状态） | N/A（AIN05：无类） | ✅ PASS（AIN06） | ✅ PASS（AIN07） | ✅ PASS（AIN08） | N/A（AIN09：磁盘安装无 GPU 仿真缓冲） | ✅ PASS（AIN10） |
| [library.py](../../src/vertex_lab/aot/library.py) | 110 | ✅ PASS（AL01） | ✅ PASS（AL02） | ✅ PASS（AL03） | ✅ PASS（AL04） | N/A（AL05：接口与加载器职责独立） | ✅ PASS（AL06） | ✅ PASS（AL07） | ✅ PASS（AL08） | N/A（AL09：动态库加载无仿真 GPU 缓冲） | ✅ PASS（AL10） |

### src/vertex_lab/assembly

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/assembly/__init__.py) | 1 | N/A（AS01：仅包说明，无生产链路） | N/A（AS02：无函数或类） | N/A（AS03：无成员或设备声明） | N/A（AS04：无状态） | N/A（AS05：无类） | N/A（AS06：无调用或绑定） | N/A（AS07：无动态访问） | N/A（AS08：仅包说明，无重复） | N/A（AS09：无缓冲） | N/A（AS10：无 AOT 内核） |
| [data.py](../../src/vertex_lab/assembly/data.py) | 30 | ✅ PASS（ASD01） | ✅ PASS（ASD02） | ✅ PASS（ASD03） | ✅ PASS（ASD04） | ✅ PASS（ASD05） | ✅ PASS（ASD06） | ✅ PASS（ASD07） | ✅ PASS（ASD08） | N/A（ASD09：数据声明不分配运行时 GPU 缓冲） | ✅ PASS（ASD10） |
| [local.py](../../src/vertex_lab/assembly/local.py) | 319 | ✅ PASS（ASL01） | ✅ PASS（ASL02） | ✅ PASS（ASL03） | ✅ PASS（ASL04） | ✅ PASS（ASL05） | ✅ PASS（ASL06） | ✅ PASS（ASL07） | ✅ PASS（ASL08） | ✅ PASS（ASL09） | ✅ PASS（ASL10） |
| [preparation.py](../../src/vertex_lab/assembly/preparation.py) | 147 | ✅ PASS（APR01） | ✅ PASS（APR02） | ✅ PASS（APR03） | ✅ PASS（APR04） | ✅ PASS（APR05） | ✅ PASS（APR06） | ✅ PASS（APR07） | ✅ PASS（APR08） | ✅ PASS（APR09） | ✅ PASS（APR10） |
| [preparation_kernels.py](../../src/vertex_lab/assembly/preparation_kernels.py) | 646 | ✅ PASS（APK01） | ✅ PASS（APK02） | ✅ PASS（APK03） | ✅ PASS（APK04） | ✅ PASS（APK05） | ✅ PASS（APK06） | ✅ PASS（APK07） | ✅ PASS（APK08） | ✅ PASS（APK09） | ✅ PASS（APK10） |

### src/vertex_lab/assembly/bsr

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [affine.py](../../src/vertex_lab/assembly/bsr/affine.py) | 322 | ✅ PASS（ABA01） | ✅ PASS（ABA02） | ✅ PASS（ABA03） | ✅ PASS（ABA04） | ✅ PASS（ABA05） | ✅ PASS（ABA06） | ✅ PASS（ABA07） | ✅ PASS（ABA08） | ✅ PASS（ABA09） | ✅ PASS（ABA10） |
| [data.py（已并入 solver/data.py）](../../src/vertex_lab/solver/data.py) | 439 | ✅ PASS（ABD01） | N/A（纯数据声明） | ✅ PASS（ABD03） | ✅ PASS（ABD04） | ✅ PASS（ABD05） | ✅ PASS（ABD06） | ✅ PASS（ABD07） | ✅ PASS（ABD08） | ✅ PASS（ABD09） | ✅ PASS（ABD10，限生产代码） |
| [material.py](../../src/vertex_lab/assembly/bsr/material.py) | 310 | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（ABM05） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（ABM08） | ✅ PASS（ABM09） | ✅ PASS（A02） |
| [numeric.py](../../src/vertex_lab/assembly/bsr/numeric.py) | 1023 | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（ABN05） | ✅ PASS（A02） | ✅ PASS（A02） | ✅ PASS（ABN08） | ✅ PASS（ABN09） | ✅ PASS（A02） |
| [runtime.py](../../src/vertex_lab/assembly/bsr/runtime.py) | 358 | ✅ PASS（ABR01） | ✅ PASS（ABR02） | N/A（ABR03：运行时编排，无原生声明） | ✅ PASS（ABR04） | ✅ PASS（ABR05） | ✅ PASS（ABR06） | ✅ PASS（ABR07） | ✅ PASS（ABR08） | ✅ PASS（ABR09） | ✅ PASS（ABR10，限生产代码） |

### src/vertex_lab/common

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/common/__init__.py) | 1 | N/A（ACI01：仅包说明） | N/A（ACI02：仅包说明） | N/A（ACI03：仅包说明） | N/A（ACI04：仅包说明） | N/A（ACI05：仅包说明） | N/A（ACI06：仅包说明） | N/A（ACI07：仅包说明） | N/A（ACI08：仅包说明） | N/A（ACI09：仅包说明） | N/A（ACI10：仅包说明） |
| [device.py](../../src/vertex_lab/common/device.py) | 35 | ✅ PASS（ACD01） | N/A（ACD02） | N/A（ACD03） | N/A（ACD04） | N/A（ACD05） | ✅ PASS（ACD06） | ✅ PASS（ACD07） | ✅ PASS（ACD08） | ✅ PASS（ACD09） | ✅ PASS（ACD10） |
| [fields.py](../../src/vertex_lab/common/fields.py) | 78 | ✅ PASS（ACF01） | N/A（ACF02） | N/A（ACF03） | N/A（ACF04） | N/A（ACF05） | ✅ PASS（ACF06） | ✅ PASS（ACF07） | ✅ PASS（ACF08） | N/A（ACF09） | ✅ PASS（ACF10） |
| [math.py](../../src/vertex_lab/common/math.py) | 258 | ✅ PASS（ACM01） | ✅ PASS（ACM02） | N/A（ACM03） | N/A（ACM04） | N/A（ACM05） | ✅ PASS（ACM06） | ✅ PASS（ACM07） | ✅ PASS（ACM08） | N/A（ACM09） | ✅ PASS（ACM10，限生产代码） |
| packing.py（已删除） | 175 | ✅ PASS（ACP01） | ✅ PASS（ACP02） | N/A（ACP03：无设备声明） | ✅ PASS（ACP04） | N/A（ACP05：无同职能基类） | ✅ PASS（ACP06） | ✅ PASS（ACP07） | ✅ PASS（ACP08） | ✅ PASS（ACP09） | ✅ PASS（ACP10，限所测配置） |
| [preparation.py](../../src/vertex_lab/common/preparation.py) | 381 | ✅ PASS（ACP01） | ✅ PASS（ACP02） | ✅ PASS（ACP03） | ✅ PASS（ACP04） | N/A（ACP05：无同职能基类） | ✅ PASS（ACP06） | ✅ PASS（ACP07） | ✅ PASS（ACP08） | ✅ PASS（ACP09） | ✅ PASS（ACP10，限所测配置） |
| [preparation_kernels.py](../../src/vertex_lab/common/preparation_kernels.py) | 191 | ✅ PASS（ACPK01） | ✅ PASS（ACPK02） | ✅ PASS（ACPK03） | N/A（ACPK04） | N/A（ACPK05） | ✅ PASS（ACPK06） | ✅ PASS（ACPK07） | ✅ PASS（ACPK08） | ✅ PASS（ACPK09） | ✅ PASS（ACPK10） |
| [runtime.py](../../src/vertex_lab/common/runtime.py) | 551 | ✅ PASS（ACR01） | ✅ PASS（ACR02） | N/A（ACR03：无设备核声明） | ✅ PASS（ACR04） | ✅ PASS（ACR05） | ✅ PASS（ACR06） | ✅ PASS（ACR07） | ✅ PASS（ACR08） | ✅ PASS（ACR09） | ✅ PASS（ACR10，仅生产源码；旧测试待更新） |
| [storage_kernels.py](../../src/vertex_lab/common/storage_kernels.py) | 116 | ✅ PASS（ASK01） | ✅ PASS（ASK02） | ✅ PASS（ASK03） | N/A（ASK04） | N/A（ASK05） | ✅ PASS（ASK06） | ✅ PASS（ASK07） | ✅ PASS（ASK08） | ✅ PASS（ASK09） | ✅ PASS（ASK10） |
| types.py（已删除，接触类型归 [contact/views.py](../../src/vertex_lab/contact/views.py)） | 57 | ✅ PASS（ACT01） | N/A（ACT02：仅数据声明） | N/A（ACT03：仅引用已有原生缓冲） | ✅ PASS（ACT04） | ✅ PASS（ACT05） | ✅ PASS（ACT06） | ✅ PASS（ACT07） | ✅ PASS（ACT08） | ✅ PASS（ACT09） | ✅ PASS（ACT10） |
| [viewer.py](../../src/vertex_lab/common/viewer.py) | 227 | ✅ PASS（ACV01） | ✅ PASS（ACV02） | N/A（ACV03） | ✅ PASS（ACV04） | N/A（ACV05） | ✅ PASS（ACV06） | ✅ PASS（ACV07） | ✅ PASS（ACV08，文件净增21行） | ✅ PASS（ACV09） | ✅ PASS（ACV10，仅生产源码） |
| [views.py](../../src/vertex_lab/common/views.py) | 28 | ✅ PASS（AVW01） | N/A（AVW02） | N/A（AVW03） | N/A（AVW04） | ✅ PASS（AVW05） | ✅ PASS（AVW06） | ✅ PASS（AVW07） | ✅ PASS（AVW08） | ✅ PASS（AVW09） | ✅ PASS（AVW10） |

### src/vertex_lab/contact

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/contact/__init__.py) | 1 | N/A（ACI01：仅包说明） | N/A（ACI02：仅包说明） | N/A（ACI03：仅包说明） | N/A（ACI04：仅包说明） | N/A（ACI05：仅包说明） | N/A（ACI06：仅包说明） | N/A（ACI07：仅包说明） | N/A（ACI08：仅包说明） | N/A（ACI09：仅包说明） | N/A（ACI10：仅包说明） |
| [bvh.py](../../src/vertex_lab/contact/bvh.py) | 111 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [geometry.py](../../src/vertex_lab/contact/geometry.py) | 975 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [contact_area.py](../../src/vertex_lab/contact/contact_area.py) | 1387 | TODO | TODO | ✅ PASS（CA03） | TODO | TODO | TODO | ✅ PASS（CA07） | TODO | TODO | TODO |
| [dat_refine.py](../../src/vertex_lab/contact/dat_refine.py) | 1344 | ✅ PASS（DM01） | ✅ PASS（DM02） | ✅ PASS（DM03） | TODO | ✅ PASS（DM05） | TODO | ✅ PASS（DM07） | TODO | TODO | TODO |
| [dat_search.py](../../src/vertex_lab/contact/dat_search.py) | 1874 | ✅ PASS（DS01） | ✅ PASS（DS02） | ✅ PASS（DS03） | ✅ PASS（DS04） | ✅ PASS（DS05） | ✅ PASS（DS06） | ✅ PASS（DS07） | ✅ PASS（DS08） | ✅ PASS（DS09） | ✅ PASS（DS10） |
| [data.py](../../src/vertex_lab/contact/data.py) | 83 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [preparation_kernels.py](../../src/vertex_lab/contact/preparation_kernels.py) | 337 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [response.py](../../src/vertex_lab/contact/response.py) | 60 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [views.py](../../src/vertex_lab/contact/views.py) | 615 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### src/vertex_lab/model

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/model/__init__.py) | 1 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [affine.py](../../src/vertex_lab/model/affine.py) | 382 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [affine_runtime.py](../../src/vertex_lab/model/affine_runtime.py) | 121 | ✅ PASS（A01） | ✅ PASS（A02） | ✅ PASS（A03） | ✅ PASS（A04） | ✅ PASS（A05） | ✅ PASS（A06） | ✅ PASS（A07） | TODO（文件边界待重查） | ✅ PASS（A09） | ✅ PASS（A10） |
| [affine_state.py](../../src/vertex_lab/model/affine_state.py) | 201 | ✅ PASS（S01） | ✅ PASS（S02） | ✅ PASS（S03） | ✅ PASS（S04） | ✅ PASS（S05） | ✅ PASS（S06） | ✅ PASS（S07） | TODO（文件边界待重查） | ✅ PASS（S09） | ✅ PASS（S10） |
| [body_dat.py](../../src/vertex_lab/model/body_dat.py) | 24 | ✅ PASS（D01） | ✅ PASS（D02） | N/A（无成员声明） | N/A（无状态所有权） | N/A（无类或继承） | ✅ PASS（D06） | ✅ PASS（D07） | TODO（文件边界待重查） | ✅ PASS（D09） | ✅ PASS（D10） |
| [body_math.py](../../src/vertex_lab/model/body_math.py) | 200 | ✅ PASS（M01） | ✅ PASS（M02） | N/A（纯数学宏，无成员类型或原生状态声明） | N/A（纯数学宏，无持久状态所有权） | N/A（纯数学宏，无数据类或继承） | ✅ PASS（M06） | ✅ PASS（M07） | TODO（文件边界待重查） | ✅ PASS（M09） | ✅ PASS（M10） |
| [body_model.py](../../src/vertex_lab/model/body_model.py) | 166 | ✅ PASS（BM01） | ✅ PASS（BM02） | ✅ PASS（BM03） | ✅ PASS（BM04） | N/A（模型无重复父类） | ✅ PASS（BM06） | ✅ PASS（BM07） | TODO（文件边界待重查） | ✅ PASS（BM09） | ✅ PASS（BM10） |
| [body_runtime.py](../../src/vertex_lab/model/body_runtime.py) | 268 | ✅ PASS（R01） | ✅ PASS（R02） | N/A（运行时对象，无 IR 声明） | ✅ PASS（R04） | ✅ PASS（R05） | ✅ PASS（R06） | ✅ PASS（R07） | TODO（文件边界待重查） | ✅ PASS（R09） | ✅ PASS（R10） |
| [body_state.py](../../src/vertex_lab/model/body_state.py) | 393 | ✅ PASS（B01） | ✅ PASS（B02） | ✅ PASS（B03） | ✅ PASS（B04） | ✅ PASS（B05） | ✅ PASS（B06） | ✅ PASS（B07） | TODO（文件边界待重查） | ✅ PASS（B09） | ✅ PASS（B10） |
| [cloth.py](../../src/vertex_lab/model/cloth.py) | 19 | ✅ PASS（CLO01） | ✅ PASS（CLO02） | N/A（无成员声明） | N/A（无状态所有权） | N/A（无类或继承） | ✅ PASS（CLO06） | ✅ PASS（CLO07） | TODO（文件边界待重查） | ✅ PASS（CLO09） | ✅ PASS（CLO10） |
| [control.py](../../src/vertex_lab/model/control.py) | 495 | ✅ PASS（CT01） | ✅ PASS（CT02） | ✅ PASS（CT03） | ✅ PASS（CT04） | ✅ PASS（CT05） | ✅ PASS（CT06） | ✅ PASS（CT07） | TODO（文件边界待重查） | ✅ PASS（CT09） | ✅ PASS（CT10） |
| [data.py](../../src/vertex_lab/model/data.py) | 252 | ✅ PASS（MD01） | N/A（无方法） | N/A（无张量声明） | N/A（无状态所有权） | N/A（无类层次） | N/A（无方法或绑定） | ✅ PASS（MD07） | TODO（文件边界待重查） | N/A（无缓冲） | ✅ PASS（MD10） |
| [joint_block.py](../../src/vertex_lab/model/joint_block.py) | 237 | ✅ PASS（JB01） | ✅ PASS（JB02） | ✅ PASS（JB03） | ✅ PASS（JB04） | ✅ PASS（JB05） | ✅ PASS（JB06） | ✅ PASS（JB07） | TODO（文件边界待重查） | ✅ PASS（JB09） | ✅ PASS（JB10） |
| [joint_model.py](../../src/vertex_lab/model/joint_model.py) | 204 | ✅ PASS（JM01） | ✅ PASS（JM02） | ✅ PASS（JM03） | ✅ PASS（JM04） | N/A（无共享类层次） | ✅ PASS（JM06） | ✅ PASS（JM07） | TODO（文件边界待重查） | ✅ PASS（JM09） | ✅ PASS（JM10） |
| [joint_runtime.py](../../src/vertex_lab/model/joint_runtime.py) | 564 | ✅ PASS（JR01） | ✅ PASS（JR02） | ✅ PASS（JR03） | ✅ PASS（JR04） | ✅ PASS（JR05） | ✅ PASS（JR06） | ✅ PASS（JR07） | TODO（文件边界待重查） | ✅ PASS（JR09） | ✅ PASS（JR10） |
| [materials.py](../../src/vertex_lab/model/materials.py) | 177 | ✅ PASS（MA01） | ✅ PASS（MA02） | ✅ PASS（MA03） | ✅ PASS（MA04） | ✅ PASS（MA05） | ✅ PASS（MA06） | ✅ PASS（MA07） | ✅ PASS（MA08） | ✅ PASS（MA09） | N/A（无 AOT 核） |
| [model.py](../../src/vertex_lab/model/model.py) | 431 | ✅ PASS（MOD01） | ✅ PASS（MOD02） | ✅ PASS（MOD03） | ✅ PASS（MOD04） | ✅ PASS（MOD05） | ✅ PASS（MOD06） | ✅ PASS（MOD07） | ✅ PASS（MOD08） | ✅ PASS（MOD09） | N/A（无 AOT 核） |
| [modeling.py](../../src/vertex_lab/model/modeling.py) | 157 | ✅ PASS（SG01） | ✅ PASS（SG02） | ✅ PASS（SG03） | ✅ PASS（SG04） | ✅ PASS（SG05） | ✅ PASS（SG06） | ✅ PASS（SG07） | ✅ PASS（SG08） | ✅ PASS（SG09） | N/A（无 AOT 核） |
| [mpm_data.py](../../src/vertex_lab/model/mpm_data.py) | 130 | ✅ PASS（MD01） | N/A（纯数据类，无方法或转发核） | ✅ PASS（MD03） | ✅ PASS（MD04） | ✅ PASS（MD05） | N/A（纯数据类，没有方法参数或手工调用绑定。） | ✅ PASS（MD07） | ✅ PASS（MD08） | ✅ PASS（MD09） | ✅ PASS（MD10） |
| [mpm_fem_contact.py](../../src/vertex_lab/model/mpm_fem_contact.py) | 309 | ✅ PASS（MFC01） | ✅ PASS（MFC02） | ✅ PASS（MFC03） | ✅ PASS（MFC04） | ✅ PASS（MFC05） | ✅ PASS（MFC06） | ✅ PASS（MFC07） | ✅ PASS（MFC08） | TODO | TODO |
| [mpm_lite.py](../../src/vertex_lab/model/mpm_lite.py) | 778 | ✅ PASS（ML01） | ✅ PASS（ML02） | ✅ PASS（ML03） | ✅ PASS（ML04） | ✅ PASS（ML05） | ✅ PASS（ML06） | ✅ PASS（ML07） | ✅ PASS（ML08） | ✅ PASS（ML09） | ✅ PASS（ML10） |
| [mpm_solver.py](../../src/vertex_lab/model/mpm_solver.py) | 874 | ✅ PASS（MS01） | ✅ PASS（MS02） | ✅ PASS（MS03） | ✅ PASS（MS04） | ✅ PASS（MS05） | ✅ PASS（MS06） | ✅ PASS（MS07） | ✅ PASS（MS08） | ✅ PASS（MS09） | ✅ PASS（MS10） |
| [preparation.py](../../src/vertex_lab/model/preparation.py) | 450 | ✅ PASS（MPR01） | ✅ PASS（MPR02） | ✅ PASS（MPR03） | ✅ PASS（MPR04） | ✅ PASS（MPR05） | ✅ PASS（MPR06） | ✅ PASS（MPR07） | ✅ PASS（MPR08） | ✅ PASS（MPR09） | ✅ PASS（MPR10） |
| [preparation_kernels.py](../../src/vertex_lab/model/preparation_kernels.py) | 1504 | ✅ PASS（MPK01） | ✅ PASS（MPK02） | ✅ PASS（MPK03） | ✅ PASS（MPK04） | ✅ PASS（MPK05） | ✅ PASS（MPK06） | ✅ PASS（MPK07） | ✅ PASS（MPK08） | ✅ PASS（MPK09） | ✅ PASS（MPK10） |
| [primitive.py](../../src/vertex_lab/model/primitive.py) | 485 | ✅ PASS（MPRIM01） | ✅ PASS（MPRIM02） | ✅ PASS（MPRIM03） | ✅ PASS（MPRIM04） | N/A（解析 primitive 持有尺寸和刚体变换，凸体持有顶点与面；没有共同存储可安全抽成父类，保持独立对象并提供同名形状操作。） | ✅ PASS（MPRIM06） | ✅ PASS（MPRIM07） | ✅ PASS（MPRIM08） | ✅ PASS（MPRIM09） | ✅ PASS（MPRIM10） |
| [robot.py](../../src/vertex_lab/model/robot.py) | 377 | PASS（MROB01） | PASS（MROB02） | N/A（无核内 Tensor 声明） | PASS（MROB04） | N/A（无同类状态需继承） | PASS（MROB06） | PASS（MROB07） | PASS（MROB08） | PASS（MROB09） | PASS（MROB10） |

### src/vertex_lab/solver

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [__init__.py](../../src/vertex_lab/solver/__init__.py) | 1 | N/A（仅包标识，无实现链路） | N/A（无函数或类） | N/A（无数据声明） | N/A（无状态） | N/A（无类） | N/A（无调用） | N/A（无动态访问） | N/A（仅包说明，无重复） | N/A（无资源） | N/A（无 AOT 内核） |
| [data.py](../../src/vertex_lab/solver/data.py) | 118 | ✅ PASS（SD01） | ✅ PASS（SD02） | ✅ PASS（SD03） | ✅ PASS（SD04） | ✅ PASS（SD05） | ✅ PASS（SD06） | ✅ PASS（SD07） | ✅ PASS（SD08） | ✅ PASS（SD09） | ✅ PASS（SD10） |
| [dual_state_local_pcg.py](../../src/vertex_lab/solver/dual_state_local_pcg.py) | 607 | ✅ PASS（DSL01） | ✅ PASS（DSL02） | ✅ PASS（DSL03） | ✅ PASS（DSL04） | ✅ PASS（DSL05） | ✅ PASS（DSL06） | ✅ PASS（DSL07） | ✅ PASS（DSL08） | ✅ PASS（DSL09） | ✅ PASS（DSL10） |
| [integration.py → vertex_kernels.py](../../src/vertex_lab/solver/vertex_kernels.py) | 573 | ✅ PASS（SI01） | ✅ PASS（SI02） | ✅ PASS（SI03） | ✅ PASS（SI04） | ✅ PASS（SI05） | ✅ PASS（SI06） | ✅ PASS（SI07） | ✅ PASS（SI08） | ✅ PASS（SI09） | ✅ PASS（SI10） |
| [outer_gate.py](../../src/vertex_lab/solver/outer_gate.py) | 403 | ✅ PASS（SOG01） | ✅ PASS（SOG02） | ✅ PASS（SOG03） | ✅ PASS（SOG04） | ✅ PASS（SOG05） | ✅ PASS（SOG06） | ✅ PASS（SOG07） | ✅ PASS（SOG08） | ✅ PASS（SOG09） | ✅ PASS（SOG10） |
| [pcg.py](../../src/vertex_lab/solver/pcg.py) | 897 | ✅ PASS（SP01） | ✅ PASS（SP02） | ✅ PASS（SP03） | ✅ PASS（SP04） | ✅ PASS（SP05） | ✅ PASS（SP06） | ✅ PASS（SP07） | ✅ PASS（SP08） | ✅ PASS（SP09） | ✅ PASS（SP10，src 范围） |
| [run.py](../../src/vertex_lab/solver/run.py) | 220 | ✅ PASS（SR01） | ✅ PASS（SR02） | ✅ PASS（SR03） | ✅ PASS（SR04） | ✅ PASS（SR05） | ✅ PASS（SR06） | ✅ PASS（SR07） | ✅ PASS（SR08） | ✅ PASS（SR09） | ✅ PASS（SR10） |
| [run_kernels.py](../../src/vertex_lab/solver/run_kernels.py) | 240 | ✅ PASS（SRK01） | ✅ PASS（SRK02） | ✅ PASS（SRK03） | ✅ PASS（SRK04） | ✅ PASS（SRK05） | ✅ PASS（SRK06） | ✅ PASS（SRK07） | ✅ PASS（SRK08） | ✅ PASS（SRK09） | ✅ PASS（SRK10） |
| [runtime.py](../../src/vertex_lab/solver/runtime.py) | 757 | ✅ PASS（SRT01） | ✅ PASS（SRT02） | N/A（SRT03） | ✅ PASS（SRT04） | ✅ PASS（SRT05） | ✅ PASS（SRT06） | ✅ PASS（SRT07） | ✅ PASS（SRT08） | TODO | TODO |
| [runtime_batch.py](../../src/vertex_lab/solver/runtime_batch.py) | 152 | ✅ PASS（SRB01） | ✅ PASS（SRB02） | ✅ PASS（SRB03） | ✅ PASS（SRB04） | N/A（单一批次类，无共同父类需要提取。） | ✅ PASS（SRB06） | ✅ PASS（SRB07） | ✅ PASS（SRB08） | ✅ PASS（SRB09） | ✅ PASS（SRB10，src 范围） |
| [soft_linesearch.py](../../src/vertex_lab/solver/soft_linesearch.py) | 1323 | ✅ PASS（SSL01） | ✅ PASS（SSL02） | ✅ PASS（SSL03） | ✅ PASS（SSL04） | ✅ PASS（SSL05） | ✅ PASS（SSL06） | ✅ PASS（SSL07） | ✅ PASS（SSL08） | ✅ PASS（SSL09） | ✅ PASS（SSL10） |
| [vertex_kernels.py](../../src/vertex_lab/solver/vertex_kernels.py) | 629 | ✅ PASS（VK01） | ✅ PASS（V01） | ✅ PASS（V01） | ✅ PASS（VK04） | ✅ PASS（V01） | ✅ PASS（V01） | ✅ PASS（V01） | ✅ PASS（VK08） | ✅ PASS（VK09） | ✅ PASS（VK10） |

### tests/body

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [box_oracle.py](../../tests/body/box_oracle.py) | 16 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine.py](../../tests/body/check_affine.py) | 137 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_bsr.py](../../tests/body/check_affine_bsr.py) | 313 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_contact.py](../../tests/body/check_affine_contact.py) | 156 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_control.py](../../tests/body/check_affine_control.py) | 89 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_dat.py](../../tests/body/check_affine_dat.py) | 193 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_live.py](../../tests/body/check_affine_live.py) | 81 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_material.py](../../tests/body/check_affine_material.py) | 89 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_primitive.py](../../tests/body/check_affine_primitive.py) | 95 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_reset.py](../../tests/body/check_affine_reset.py) | 57 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_runtime.py](../../tests/body/check_affine_runtime.py) | 100 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_search.py](../../tests/body/check_affine_search.py) | 107 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_affine_system.py](../../tests/body/check_affine_system.py) | 891 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_cloth_grasp.py](../../tests/body/check_cloth_grasp.py) | 273 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_collision.py](../../tests/body/check_collision.py) | 140 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_identity_geometry.py](../../tests/body/check_contact_identity_geometry.py) | 221 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_curve.py](../../tests/body/check_curve.py) | 96 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_empty_support.py](../../tests/body/check_empty_support.py) | 57 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_grasp.py](../../tests/body/check_grasp.py) | 138 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_lifecycle.py](../../tests/body/check_lifecycle.py) | 49 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_model.py](../../tests/body/check_model.py) | 80 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_motion.py](../../tests/body/check_motion.py) | 95 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_operator.py](../../tests/body/check_operator.py) | 281 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_al.py](../../tests/body/check_primitive_al.py) | 156 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_bounds.py](../../tests/body/check_primitive_bounds.py) | 206 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_coverage.py](../../tests/body/check_primitive_coverage.py) | 132 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_dat.py](../../tests/body/check_primitive_dat.py) | 233 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_direct.py](../../tests/body/check_primitive_direct.py) | 292 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_episode.py](../../tests/body/check_primitive_episode.py) | 152 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_geometry.py](../../tests/body/check_primitive_geometry.py) | 237 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_inactive.py](../../tests/body/check_primitive_inactive.py) | 120 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_inputs.py](../../tests/body/check_primitive_inputs.py) | 108 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_integration.py](../../tests/body/check_primitive_integration.py) | 142 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_primitive_rotation.py](../../tests/body/check_primitive_rotation.py) | 70 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_rf_convergence.py](../../tests/body/check_rf_convergence.py) | 80 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_rigid.py](../../tests/body/check_rigid.py) | 121 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_rotation_contact.py](../../tests/body/check_rotation_contact.py) | 79 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_separating_plane.py](../../tests/body/check_separating_plane.py) | 92 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [nsight_report.py](../../tests/body/nsight_report.py) | 107 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [profile_bodies.py](../../tests/body/profile_bodies.py) | 147 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render_cloth_grasp.py](../../tests/body/render_cloth_grasp.py) | 140 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [check_aot_build.py](../../tests/check_aot_build.py) | 185 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_cloth_refinement.py](../../tests/check_cloth_refinement.py) | 176 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_area.py](../../tests/check_contact_area.py) | 306 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_damping.py](../../tests/check_contact_damping.py) | 112 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_normal.py](../../tests/check_contact_normal.py) | 98 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_docs.py](../../tests/check_docs.py) | 24 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_installed.py](../../tests/check_installed.py) | 73 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_material_api.py](../../tests/check_material_api.py) | 198 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [native.py](../../tests/native.py) | 52 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests/grasp

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [check_input_profile.py](../../tests/grasp/check_input_profile.py) | 99 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [state_snapshot.py](../../tests/grasp/state_snapshot.py) | 46 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests/motosim

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [audit.py](../../tests/motosim/audit.py) | 90 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [audit_contact_update.py](../../tests/motosim/audit_contact_update.py) | 239 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_persistence.py](../../tests/motosim/check_contact_persistence.py) | 248 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_dat_modes.py](../../tests/motosim/check_dat_modes.py) | 68 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_dat_prepare.py](../../tests/motosim/check_dat_prepare.py) | 135 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_dat_publication.py](../../tests/motosim/check_dat_publication.py) | 24 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_dat_refine.py](../../tests/motosim/check_dat_refine.py) | 260 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_inputs.py](../../tests/motosim/check_inputs.py) | 95 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_membrane_geometry.py](../../tests/motosim/check_membrane_geometry.py) | 302 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_moving_plane.py](../../tests/motosim/check_moving_plane.py) | 255 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_outer_transitions.py](../../tests/motosim/check_outer_transitions.py) | 140 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_plane_dat.py](../../tests/motosim/check_plane_dat.py) | 142 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_relative_dat.py](../../tests/motosim/check_relative_dat.py) | 243 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_rigid_dat_switch.py](../../tests/motosim/check_rigid_dat_switch.py) | 72 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_small_tree_grow.py](../../tests/motosim/check_small_tree_grow.py) | 140 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_warp_contacts.py](../../tests/motosim/check_warp_contacts.py) | 51 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [dat_fixture.py](../../tests/motosim/dat_fixture.py) | 79 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [probe_dat_grasp_cause.py](../../tests/motosim/probe_dat_grasp_cause.py) | 94 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [probe_dual_state_stall.py](../../tests/motosim/probe_dual_state_stall.py) | 156 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [probe_grasp_dat_stall.py](../../tests/motosim/probe_grasp_dat_stall.py) | 343 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [reference_dat_bounds.py](../../tests/motosim/reference_dat_bounds.py) | 207 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [render.py](../../tests/motosim/render.py) | 10 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [run.py](../../tests/motosim/run.py) | 255 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [run_dat_clamp_wall.py](../../tests/motosim/run_dat_clamp_wall.py) | 124 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [scenes.py](../../tests/motosim/scenes.py) | 274 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [suite.py](../../tests/motosim/suite.py) | 72 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests/mpm

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [check_constitutive.py](../../tests/mpm/check_constitutive.py) | 79 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_device_run.py](../../tests/mpm/check_device_run.py) | 129 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_liquid.py](../../tests/mpm/check_liquid.py) | 137 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_sand.py](../../tests/mpm/check_sand.py) | 81 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [operator_oracle.py](../../tests/mpm/operator_oracle.py) | 29 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests/performance

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [analyze_bvh.py](../../tests/performance/analyze_bvh.py) | 125 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [capture.py](../../tests/performance/capture.py) | 26 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_bsr_only.py](../../tests/performance/check_bsr_only.py) | 239 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_bvh_captured.py](../../tests/performance/check_bvh_captured.py) | 269 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_bvh_dop.py](../../tests/performance/check_bvh_dop.py) | 191 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_cache_dependency_mask.py](../../tests/performance/check_cache_dependency_mask.py) | 51 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_cache_publication.py](../../tests/performance/check_cache_publication.py) | 101 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_dofs.py](../../tests/performance/check_contact_dofs.py) | 34 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_identity.py](../../tests/performance/check_contact_identity.py) | 247 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_identity_index.py](../../tests/performance/check_contact_identity_index.py) | 109 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_identity_routes.py](../../tests/performance/check_contact_identity_routes.py) | 114 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_publication.py](../../tests/performance/check_contact_publication.py) | 138 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_contact_sources.py](../../tests/performance/check_contact_sources.py) | 258 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_dat_bookkeeping.py](../../tests/performance/check_dat_bookkeeping.py) | 135 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_device_run.py](../../tests/performance/check_device_run.py) | 276 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_g1_mjwarp.py](../../tests/performance/check_g1_mjwarp.py) | 257 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_gpu_preparation.py](../../tests/performance/check_gpu_preparation.py) | 308 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_grow_warp.py](../../tests/performance/check_grow_warp.py) | 309 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_linesearch_multiworld.py](../../tests/performance/check_linesearch_multiworld.py) | 215 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_mixed_linesearch.py](../../tests/performance/check_mixed_linesearch.py) | 243 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_model_preparation.py](../../tests/performance/check_model_preparation.py) | 259 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_morton.py](../../tests/performance/check_morton.py) | 48 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_native_runtime.py](../../tests/performance/check_native_runtime.py) | 195 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_obb_candidates.py](../../tests/performance/check_obb_candidates.py) | 266 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_outer_gate.py](../../tests/performance/check_outer_gate.py) | 159 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_outer_mixed.py](../../tests/performance/check_outer_mixed.py) | 31 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_pcg_balance.py](../../tests/performance/check_pcg_balance.py) | 111 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_precompiled_library.py](../../tests/performance/check_precompiled_library.py) | 117 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_precompiled_simulation.py](../../tests/performance/check_precompiled_simulation.py) | 78 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_query_plan.py](../../tests/performance/check_query_plan.py) | 78 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_row_arena.py](../../tests/performance/check_row_arena.py) | 91 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_row_capacity.py](../../tests/performance/check_row_capacity.py) | 86 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_shared_atomic.py](../../tests/performance/check_shared_atomic.py) | 61 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_state_ownership.py](../../tests/performance/check_state_ownership.py) | 65 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_storage_kernels.py](../../tests/performance/check_storage_kernels.py) | 189 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_surface_contact.py](../../tests/performance/check_surface_contact.py) | 138 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_trial_linesearch.py](../../tests/performance/check_trial_linesearch.py) | 84 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_trial_linesearch_work.py](../../tests/performance/check_trial_linesearch_work.py) | 222 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_zero_force_assembly.py](../../tests/performance/check_zero_force_assembly.py) | 160 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [contact_response_reference.py](../../tests/performance/contact_response_reference.py) | 86 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [dat_refine_cost.py](../../tests/performance/dat_refine_cost.py) | 126 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [diagnose_franka.py](../../tests/performance/diagnose_franka.py) | 108 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [franka_coacd.py](../../tests/performance/franka_coacd.py) | 167 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [material_oracle.py](../../tests/performance/material_oracle.py) | 110 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [model_preparation_oracle.py](../../tests/performance/model_preparation_oracle.py) | 219 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [nsys_graph_times.py](../../tests/performance/nsys_graph_times.py) | 68 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [nsys_node_times.py](../../tests/performance/nsys_node_times.py) | 76 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [nsys_operation_times.py](../../tests/performance/nsys_operation_times.py) | 83 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [preparation_oracle.py](../../tests/performance/preparation_oracle.py) | 471 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [production_cost.py](../../tests/performance/production_cost.py) | 204 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [profile_bvh.py](../../tests/performance/profile_bvh.py) | 150 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [profile_franka.py](../../tests/performance/profile_franka.py) | 113 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [profile_mpm_fem.py](../../tests/performance/profile_mpm_fem.py) | 170 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [profile_scenes.py](../../tests/performance/profile_scenes.py) | 282 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [query_oracle.py](../../tests/performance/query_oracle.py) | 370 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [run_precompiled.py](../../tests/performance/run_precompiled.py) | 37 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### tests/robot

| 文件 | 基线行数 | C01 | C02 | C03 | C04 | C05 | C06 | C07 | C08 | C09 | C10 |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| [check_chain.py](../../tests/robot/check_chain.py) | 123 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_cloth_grasp.py](../../tests/robot/check_cloth_grasp.py) | 209 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_collision_options.py](../../tests/robot/check_collision_options.py) | 83 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_floating.py](../../tests/robot/check_floating.py) | 79 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_fold_transport.py](../../tests/robot/check_fold_transport.py) | 80 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_franka.py](../../tests/robot/check_franka.py) | 49 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_franka_grasp.py](../../tests/robot/check_franka_grasp.py) | 105 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_franka_prediction.py](../../tests/robot/check_franka_prediction.py) | 57 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_gripper.py](../../tests/robot/check_gripper.py) | 138 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joint_block_live.py](../../tests/robot/check_joint_block_live.py) | 83 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joint_block_normals.py](../../tests/robot/check_joint_block_normals.py) | 91 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joint_block_precision.py](../../tests/robot/check_joint_block_precision.py) | 64 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joint_block_solver.py](../../tests/robot/check_joint_block_solver.py) | 357 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joint_operator.py](../../tests/robot/check_joint_operator.py) | 128 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_joints.py](../../tests/robot/check_joints.py) | 189 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_model.py](../../tests/robot/check_model.py) | 75 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_parallel_updates.py](../../tests/robot/check_parallel_updates.py) | 92 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [check_rigid_linesearch.py](../../tests/robot/check_rigid_linesearch.py) | 130 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| [joint_block_reference.py](../../tests/robot/joint_block_reference.py) | 58 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## 验收证据

**R04 — `src/vertex_lab/model/body_runtime.py` / C04：** 删除刚体/关节临时转发包、重力与局部姿态重复引用；下游直接引用真实所有者，图捕获从对象成员自动收集张量。相关核 IR 生成通过；AOT 待批量重建。

**R02 — `src/vertex_lab/model/body_runtime.py` / C02：** 初始化、状态绑定和表面调度为实际持有数据对象的方法；子类调用包含自身归约绑定，无独立 program/main 工厂或同义转发。其数据包和字符串调度在后续相应项目处理。

**R01 — `src/vertex_lab/model/body_runtime.py` / C01：** 核对生产调用、6D 与 ABD 两种必要实现及无关节输入；删除旧 AOT 接口遗留的 `dt_offset`。该项仅覆盖旧链路与死字段，不代表其余重构完成。

**B10（已过期，C10 待重新构建） — `src/vertex_lab/model/body_state.py`：** 原有 74 个变体曾重建并核对；后续重力数据改为直接使用 batch 状态，AOT 参数再次变化，需批量重建后复核。

**B09 — `src/vertex_lab/model/body_state.py` / C09：** 核查无重复 GPU 分配、拷贝或 CPU 往返；表面核按阶段省略不使用的 trial/anchor、motion 和 curve 绑定。6D/ABD 三阶段 IR 生成通过；寄存器与性能未实测。

**B08 — `src/vertex_lab/model/body_state.py` / C08：** 合并 6D/ABD 重复的姿态、速度和运动声明，以编译期维度区分；检查状态和表面计算的循环展开。6D、ABD 状态核及双状态核抽样 IR 生成通过，性能尚未测试。

**B07 — `src/vertex_lab/model/body_state.py` / C07：** 静态搜索并核对代码：状态和表面阶段由枚举选择，文件中无字符串 operation 分派、`getattr`、`setattr`、`SimpleNamespace` 或属性转发。仅覆盖本文件。

**B06 — `src/vertex_lab/model/body_state.py` / C06：** 状态核及表面核直接绑定刚体和已有状态所有者；双状态核采用同一方式，删除调用方多组属性转发及无用 BodyAccess。相关双状态变体的 IR 生成通过；构建和运行未验证。

**B05 — `src/vertex_lab/model/body_state.py` / C05：** 6D 和 ABD 状态核共用刚体原生声明，表面更新在 `BodyPoints` 中共享；删除双状态子类重复的点和曲线声明及无实质用途的旧基类。内联双状态核 IR 生成通过；尚未运行仿真或完整构建。

**B04 — `src/vertex_lab/model/body_state.py` / C04：** 刚体表面输出直接读取共享软体状态的 trial/anchor；删除刚体对象上的两份转发引用以及双状态临时 SoftState。表面核和内联双状态核 IR 生成通过；尚未验证完整构建或运行。

**B03 — `src/vertex_lab/model/body_state.py` / C03：** 状态和缓冲区以原生 `T.Tensor` 声明；删除只用于旧 ABD 核的临时状态类，将 ABD 状态核改为绑定真实刚体对象。6D、ABD 状态核和表面核 IR 生成通过，AOT 完整构建和仿真尚未执行。

**B02 — `src/vertex_lab/model/body_state.py` / C02：** 状态更新、旋转、表面更新与批量更新均为所属类方法；状态、PCG、姿态、输出和布局直接从已有对象读取，不再由调用方逐项传入。状态核及 6D/ABD 表面核的 IR 生成通过；未做 AOT 完整构建和仿真。

**B01 — `src/vertex_lab/model/body_state.py` / C01：** 检查类、成员和 AOT 导出的生产调用；保留 6D、ABD、表面更新及对应状态阶段，未发现独立旧路径。已删除无使用者的 `BodyDiagnostic` 基类及调用方无用导入。此项仅证明旧链路核查，不代表构建、行为或性能已通过。

全仓验收仍在进行，以下记录只支持对应单元格。

### V01 — vertex 成员数据与导出

- 文件：`src/vertex_lab/solver/vertex_kernels.py`；删除手写 program/main 工厂、17 个刚体别名属性与 7 个软体别名属性。设备方法直接访问 `bodies`、`state`、`integration` 成员对象，运行时绑定同一所有者。`VertexComplete` 不再继承旧 BodyAccess 别名层。
- AOT 导出递归展开原生数据成员，仅生成直接成员访问语句；没有在线字符串字段查找。已重建全部 14 个 vertex 变体。
- `build/production-cleanup/vertex-members/ir.log`：14/14 变体在按 ABI 对齐参数并忽略导出函数名后，TIR 结构相等，覆盖 6D/ABD/软体/解析接触。
- `build/production-cleanup/vertex-members/bindings.log`：24 种运行时配置、72 项生成绑定检查通过。
- 本文件尚保留平面计算的局部语义记录；C04/C08/C09 需继续审查。不能据此标记全仓完成。

### S01 — BSR support

- `assembly/bsr/support.py` 删除按字符串分派的旧入口、重复条件签名与中间参数包；9 个阶段直接作为成员方法，使用装配数据成员。
- `build/production-cleanup/support-members/ir.log`：23/23 个旧变体的计算 IR 相同；AOT 构建 23 个变体成功。`assembly-batch/bindings.log`：96 种装配配置的阶段顺序、输入绑定和池参数通过。
- 深层 device 计算按编译器的嵌套深度限制拆为成员宏。性能与全文件重复计算审查保留 TODO。

### A02 — BSR 数值及材料装配

- `assembly/bsr/numeric.py`、`material.py` 使用原生数据成员与计算方法，删除手写工厂、临时数据包；`runtime.py` 删除逐字段属性转发，并修复数据初始化中的无效调用。该初始化涉及既有布局和接触历史，仍需真实 GPU 场景核验，不能视为整文件验收通过。
- `build/production-cleanup/assembly-batch/ir.log`：15 个变体的计算 IR 对照通过；AOT 统一构建 15 个变体成功。`bindings.log`：96 种组合的绑定通过；`constructor.log` 是模拟缓冲区上的初始化检查，不代表 GPU 全场景测试。MPM 共用材料阶段的缓冲区绑定已单独核对，尚未跑 MPM 场景。
- 性能、局部共享声明的进一步复用与全仓重复审查仍为 TODO。

**R05 — `src/vertex_lab/model/body_runtime.py` / C05：** 6D 和 ABD 共用实际的状态、表面与生命周期；删除逐类捕获清单；从对象成员自动收集张量，父类不读取子类专有字段。已核对类声明和 `self` 引用。

**R06 — `src/vertex_lab/model/body_runtime.py` / C06：** 阶段核直接绑定实际所有者；删除仅展开初始化参数的转发函数，初始化核保留一次性姿态、角速度和实际输出参数。已核对调用点和语法；相关 AOT 尚待合批核对。

**R07 — `src/vertex_lab/model/body_runtime.py` / C07：** 关节阶段使用声明的成员调用，刚体输入直接访问 `model.bodies`，旋转率显式声明并赋值；核对当前文件及直接调用点，不再按字符串访问成员或派发。

**R08 — `src/vertex_lab/model/body_runtime.py` / C08：** 6D 和 ABD 共用模式初始化；其余表面阶段分别对应 trial、anchor 和 curve，不是重复计算。已核对 dtype、设备和调用。

**R09 — `src/vertex_lab/model/body_runtime.py` / C09：** 核对刚体缓冲的生成和消费；`mass_matrix` 由局部装配写入并由 BSR 使用，表面与逆矩阵缓冲也各有消费方。状态张量由真实对象持有，不再建立捕获专用重复列表。

**R10 / B10 — `body_runtime.py`、`body_state.py` / C10：** 重建生产目录中 body state、surface、chunks、reduce 的 17 个变体；核对有／无关节 reduce 的实际绑定清单。未做性能验收。

**B03 重查：** 新增的所有 `self` 成员显式类型声明准则使原核内声明检查不再充分，尚未重审，不视为通过。

**B03 重查完成：** 核内成员以实际的 `tvm.tirx.Buffer` 和所属对象类型声明；按变体初始化的成员也有类型。11 个导出变体的缓冲名称与生产清单逐项一致。

**A01 — `src/vertex_lab/model/affine_runtime.py` / C01：** 保留当前 ABD 生产路径，删除仅兼容 6D 命名的 `params` 别名；核对调用方，ABD 使用 `parameters`，6D 线搜索的 `params` 不进入 ABD 分支。

**A02 — `src/vertex_lab/model/affine_runtime.py` / C02：** 初始化和装配核改为实际数据类方法并由已有导出机制绑定；删除 `program → main` 和运行时手写参数转发。有、无关节两种变体重建，双 world 同输入输出对照通过。

**A03 — `src/vertex_lab/model/affine_runtime.py` / C03：** ABD 独有成员使用实际 `gpu.Tensor` 类型声明，公共成员由真实父类声明；核对成员引用无未声明字段。

**A04 — `src/vertex_lab/model/affine_runtime.py` / C04：** 删除 6D 参数别名；参数直接创建于 ABD 所有者，初始化输入只在初始化阶段持有，不再创建转发包或逐字段副本。

**A05 — `src/vertex_lab/model/affine_runtime.py` / C05：** `BodyRuntime` 真实共享表面缓冲、关节与生命周期；ABD 子类只声明自身的状态和装配数据。

**A06 — `src/vertex_lab/model/affine_runtime.py` / C06：** 初始化和装配通过生成绑定直接使用所有者字段，无 `partial` 手工参数展开；PCG 为首次绑定时由调用方提供的实际对象。

**A07 — `src/vertex_lab/model/affine_runtime.py` / C07：** 刚体模型直接使用 `body_values`；核使用静态生成的成员访问，不再使用字符串选择、动态属性或键值转发。

**A08 — `src/vertex_lab/model/affine_runtime.py` / C08：** 同形状态继承实际张量的形状、类型和设备分配；初始化及装配的重复参数表已删除。

**A09 — `src/vertex_lab/model/affine_runtime.py` / C09：** 核对 ABD 各缓冲的生产和消费；basis、diagonal、rhs、direction 均供 BSR、PCG 或线搜索使用。移除冗余别名和重复转换，保留独立状态缓冲。

**A10 — `src/vertex_lab/model/affine_runtime.py` / C10：** 初始化及装配新 AOT 已重建，生成绑定与调用同步；装配双 world 有／无关节同输入对照通过。未进行全场景及性能测试。

**S01 — `src/vertex_lab/model/affine_state.py` / C01：** 核对导出与调用：ABD 初始化和状态转换均由生产路径使用；旧 initialization_program 已删除，保留这两条必要计算。

**S02 — `src/vertex_lab/model/affine_state.py` / C02：** 公共刚体状态的 ABD 转换归入真实状态所有者；两个调用位置直接调用成员，不再传递已拥有的位移、状态和时间步。5 个状态变体已降低为 IR。

**S03 — `src/vertex_lab/model/affine_state.py` / C03：** 初始化原生字段以 `Buffer` / `Var` 声明，转换字段继承真实状态类；核对导出字段均有类型声明。

**S04 — `src/vertex_lab/model/affine_state.py` / C04：** 运行阶段直接操作所属状态；初始化输入和输出由真实运行时对象绑定，不通过临时转发包复制状态。

**S05 — `src/vertex_lab/model/affine_state.py` / C05：** 初始化与状态转换共用 `BodyStateStorage`；按自由度一次生成 6D 或 ABD 形状，不再先创建再覆盖。

**S06 — `src/vertex_lab/model/affine_state.py` / C06：** 初始化自动绑定实际成员；状态方法只接受阶段、世界及刚体索引，原有位移、诊断、状态、时间步等重复参数已删除。

**S07 — `src/vertex_lab/model/affine_state.py` / C07：** 核对代码无字符串操作分派、动态属性或字符串成员访问；构建期沿用已有的类方法自动导出。

**S08 — `src/vertex_lab/model/affine_state.py` / C08：** 初始化与转换共用状态声明，重复传参和工厂已删除；初始化中多份写入对应不同持久状态，并非重复计算。

**S09 — `src/vertex_lab/model/affine_state.py` / C09：** 所有设备缓冲由运行时所有者分配并复用；核内局部变量用于姿态计算，没有新增全局分配或 CPU 往返。

**S10 — `src/vertex_lab/model/affine_state.py` / C10：** 重建状态、初始化、并行转换、顶点完成及平面预测的 37 个直接相关 AOT 变体，生成绑定已同步；未进行全场景或性能验收。

**L01 — `src/vertex_lab/model/body_local.py` / C01：** 核对接触、地面、惯性和归约的生产调用；保留 6D、ABD、解析几何和有无关节变体，删除重复的不可达条件。

**L02 — `src/vertex_lab/model/body_local.py` / C02：** 接触、地面、惯性和发布宏移入对应数据所有者；删除所属缓冲及配置的重复传参，6 个核变体已降低为 IR。

**L03 — `src/vertex_lab/model/body_local.py` / C03：** 原生字段按实际 Buffer、Var 和对象类型声明；逐类核对 self/this 成员无未声明引用。

**L04 — `src/vertex_lab/model/body_local.py` / C04：** 每个变体按实际配置一次创建原生状态，不再先建默认对象和缓冲再覆盖；四个变体形状与 IR 已核对。

**L05 — `src/vertex_lab/model/body_local.py` / C05：** 接触与归约的共同 integration 声明合并为按维度构造的数据类；analytic 和 6D/ABD 形状按配置直接生成，六种核变体可降低。

**L06 — `src/vertex_lab/model/body_local.py` / C06：** 接触、地面、惯性和发布直接读取所属缓冲，仅传局部索引、累加量和编译期配置；不存在 prepare_call 或字符串参数包。

**L07 — `src/vertex_lab/model/body_local.py` / C07：** 已核对无字符串操作分派、动态属性或字符串成员访问。

**L08 — `src/vertex_lab/model/body_local.py` / C08：** 合并地面接触两个分支中的重复点 Jacobian 计算，统一按配置生成声明；保留数学所需的维度循环。

**L09 — `src/vertex_lab/model/body_local.py` / C09：** ABD 不再计算或分配仅 6D 使用的接触 Jacobian；变体只创建需要的符号数据，未新增设备内存或 CPU 往返。

**L10 — `src/vertex_lab/model/body_local.py` / C10：** 4 个接触装配和 2 个归约 AOT 变体已重建，核对 6D/ABD 及有无关节的生成绑定字段；未进行全场景或性能验收。

**M01 — `src/vertex_lab/model/body_math.py` / C01：** 逐一追踪十个宏的生产调用；均被检测、DAT、状态更新、接触装配或线搜索使用。

**M02 — `src/vertex_lab/model/body_math.py` / C02：** DAT 参考几何归入其状态所有者，直接读取成员；其余为跨多个场景使用的无状态数学宏。四个 DAT 几何变体已降低为 IR。

**M06 — `src/vertex_lab/model/body_math.py` / C06：** 已移除 DAT 数据的重复传参；其余数学宏只接收实际输入及输出，供多个所有者共享。

**M07 — `src/vertex_lab/model/body_math.py` / C07：** 无字符串分派或动态属性访问。

**M08 — `src/vertex_lab/model/body_math.py` / C08：** 核对同名 Jacobian：ABD 的十二列基变换与 6D 刚体 Jacobian 不同；其余通用运算均为共用实现。

**M09 — `src/vertex_lab/model/body_math.py` / C09：** 同一接触的四个角点复用局部位置缓冲；其余局部矩阵用于实际运算，无持久分配。

**M10 — `src/vertex_lab/model/body_math.py` / C10：** 重建 DAT 几何、接触发布和收敛测量共 8 个直接相关变体；修复收敛核仍依赖已删除描述接口导致的构建错误。

**BM01 — `src/vertex_lab/model/body_model.py` / C01：** 核对模型创建、加载、姿态变换、缩放及序列化调用，保留机器人和碰撞几何需要的生产接口。

**BM02 — `src/vertex_lab/model/body_model.py` / C02：** 校验、变换、缩放和导出均归 BodyModel；四元数旋转为机器人、关节共享的无状态函数。

**BM03 — `src/vertex_lab/model/body_model.py` / C03：** 所有模型成员显式声明实际类型，凸体和 primitive 序列有元素类型，默认数组按实例初始化；核对无未声明 self 字段。

**BM04 — `src/vertex_lab/model/body_model.py` / C04：** 模型拥有独立的可变数组和几何；输入复制用于隔离后续缩放，不是转发副本。

**BM06 — `src/vertex_lab/model/body_model.py` / C06：** 成员方法直接读取模型数据；缩放系数为调用者输入，无中间转发包。

**BM07 — `src/vertex_lab/model/body_model.py` / C07：** 删除按字符串 `getattr` / `setattr` 的成员访问；模型自动从 dataclass 导出，保留外部格式键。模型与 primitive 的序列化往返已核对。

**BM08 — `src/vertex_lab/model/body_model.py` / C08：** 旋转计算跨模型共用，几何序列化由 dataclass 自动导出；不同形状的成员转换保持显式静态访问。

**BM09 — `src/vertex_lab/model/body_model.py` / C09：** 数组归模型独占，转换与序列化限于模型加载和导出，不参与每帧 GPU 路径。

**BM10 — `src/vertex_lab/model/body_model.py` / C10：** 无 AOT 声明；核对生产构造和序列化调用，含 primitive 的模型往返通过。

**D01 — `src/vertex_lab/model/body_dat.py` / C01：** 生产调用：dual_state 与 DAT 接受阶段均使用曲率截断。

**D02 — `src/vertex_lab/model/body_dat.py` / C02：** 纯数学宏，两个所有者共用。

**D03 — `src/vertex_lab/model/body_dat.py` / C03：** 无类成员或原生存储。

**D04 — `src/vertex_lab/model/body_dat.py` / C04：** 无持久数据。

**D05 — `src/vertex_lab/model/body_dat.py` / C05：** 无重复数据类。

**D06 — `src/vertex_lab/model/body_dat.py` / C06：** 参数都是局部输入及输出。

**D07 — `src/vertex_lab/model/body_dat.py` / C07：** 无字符串分派或动态成员访问。

**D08 — `src/vertex_lab/model/body_dat.py` / C08：** 曲率截断只有此一份实现。

**D09 — `src/vertex_lab/model/body_dat.py` / C09：** 只使用标量局部量，没有持久内存分配。

**D10 — `src/vertex_lab/model/body_dat.py` / C10：** 无独立 AOT 导出，直接调用方保留现有变体。

**CLO01 — `src/vertex_lab/model/cloth.py` / C01：** 公开网格创建接口被 Franka 示例和模型构建使用。

**CLO02 — `src/vertex_lab/model/cloth.py` / C02：** 无状态输入校验与 GPU 网格生成，无多层转发。

**CLO03 — `src/vertex_lab/model/cloth.py` / C03：** 无数据类或原生成员。

**CLO04 — `src/vertex_lab/model/cloth.py` / C04：** 无持久对象。

**CLO05 — `src/vertex_lab/model/cloth.py` / C05：** 无重复数据类。

**CLO06 — `src/vertex_lab/model/cloth.py` / C06：** 仅接收生成网格所需输入。

**CLO07 — `src/vertex_lab/model/cloth.py` / C07：** 无动态字符串成员访问。

**CLO08 — `src/vertex_lab/model/cloth.py` / C08：** 调用现有网格生成实现，未复制计算。

**CLO09 — `src/vertex_lab/model/cloth.py` / C09：** CPU 仅做初始化参数检查，网格计算在设备端。

**CLO10 — `src/vertex_lab/model/cloth.py` / C10：** 无独立 AOT，调用现有 GPU 网格生成接口。

**CT01 — `src/vertex_lab/model/control.py` / C01：** 保留关节关键帧、记录轨迹和运动学驱动；移除依赖类文档字符串判断轨迹类型的错误旧分支。

**CT02 — `src/vertex_lab/model/control.py` / C02：** 三种轨迹的校验和绑定属于实际轨迹类；核工厂位于直接依赖文件，仍须随绑定清理，不视作本项覆盖。

**CT03 — `src/vertex_lab/model/control.py` / C03：** 轨迹成员声明为实际 GPU Tensor 和配置类型，记录轨迹显式声明无关键帧时刻。

**CT04 — `src/vertex_lab/model/control.py` / C04：** 删除仅为展开而创建的 JointDrive、JointState 和字典；数据从实际轨迹、刚体和关节所有者读取。

**CT05 — `src/vertex_lab/model/control.py` / C05：** 普通及记录轨迹共用初始化；关节与运动学控制共用实际批次、刚体、时钟和时间步所有者，删除重复赋值。

**CT06 — `src/vertex_lab/model/control.py` / C06：** 控制核绑定实际 per-batch 控制所有者及刚体、关节数据，删除全部手工参数清单和临时 JointDrive 类；18 个核变体重建，6D/ABD 关键帧与记录轨迹的最小调用通过。

**CT07 — `src/vertex_lab/model/control.py` / C07：** 改为生成的静态核成员与已声明对象字段，移除字符串选核、getattr 和按文档字符串分支。

**CT08 — `src/vertex_lab/model/control.py` / C08：** 两类控制共享真实公共状态；轨迹输入校验和状态初始化不再复制。

**CT09 — `src/vertex_lab/model/control.py` / C09：** 禁用重力补偿时不创建后代、质量或重力缓冲，也不启动后代搜索；启用时 scratch 仅初始化阶段保留，运行阶段复用控制输入。

**CT10 — `src/vertex_lab/model/control.py` / C10：** 18 个控制核变体已构建并更新静态绑定；6D、ABD 的关键帧／记录轨迹以及运动学关节最小调用通过。

**CK01 — `src/vertex_lab/model/control_kernels.py` / C01：** 仅保留后代建立、关节驱动和运动学驱动生产核；旧 JointDrive/AffineDrive 转发类型已删除。

**CK02 — `src/vertex_lab/model/control_kernels.py` / C02：** 三个控制核及采样计算归真实数据类，删除 program/main 工厂；现有导出机制生成绑定。

**CK03 — `src/vertex_lab/model/control_kernels.py` / C03：** 原生字段声明实际 Buffer、Var 和所有者类型；静态检查类成员均已声明。

**CK04 — `src/vertex_lab/model/control_kernels.py` / C04：** 数据由控制与刚体实际对象持有；后代建立只导出必需的 ids、scratch、descendants 三个缓冲。

**CK05 — `src/vertex_lab/model/control_kernels.py` / C05：** 合并重复的后代关节和刚体声明，通过配置只生成该阶段需要的成员；6D 和 ABD 的类型由同一控制类参数化。

**CK06 — `src/vertex_lab/model/control_kernels.py` / C06：** 采样方法只接收关节、时间和输出；其余从真实所有者绑定。

**CK07 — `src/vertex_lab/model/control_kernels.py` / C07：** 核使用静态字段及编译期配置，无字符串操作分派。

**CK08 — `src/vertex_lab/model/control_kernels.py` / C08：** 关节与运动学计算复用状态声明和四元数运算，保留各自不同的物理计算。

**CK09 — `src/vertex_lab/model/control_kernels.py` / C09：** 仅 ABD 重力补偿分支创建其局部矩阵；禁用重力补偿时不绑定后代、质量和重力缓冲。

**CK10 — `src/vertex_lab/model/control_kernels.py` / C10：** 控制相关 18 个 AOT 变体重建，生成绑定同步；先前的关键帧、记录轨迹和运动学最小调用通过。

**CK10 更新：** 调整绑定后重新构建 16 个关节驱动变体；6D/ABD 各自启用与禁用重力补偿的最小调用通过。

**MD01 — `src/vertex_lab/model/data.py` / C01：** 删除无调用的 ContactBody、MaterialHistory、ParticleState、GridState；材料表删除临时 MaterialData／MaterialSource 和只为转发而构建的对象，关节临时状态删去未读取的字段。材料核重建，10 个关节变体编译结果不变。

**MD02 — `src/vertex_lab/model/data.py` / C02：** 文件仅保留枚举和数据声明，不包含计算函数或方法，标记不适用。

**MD03 — `src/vertex_lab/model/data.py` / C03：** 只剩枚举和映射，已删除无类型 JointState；关节核的 10 个变体编译通过。

**MD04 — `src/vertex_lab/model/data.py` / C04：** 文件不再存储或转发状态。

**MD05 — `src/vertex_lab/model/data.py` / C05：** 仅剩枚举和映射，没有需要共享的类数据或行为。

**MD06 — `src/vertex_lab/model/data.py` / C06：** 文件没有方法、核调用或参数绑定。

**MD07 — `src/vertex_lab/model/data.py` / C07：** 采用 TransitionPhase 数值枚举替代 BODY_MODES 字符串映射，并同步软体与刚体转换调用。

**MD08 — `src/vertex_lab/model/data.py` / C08：** 共享阶段枚举被 model 和 solver 使用，保留在公共数据文件以避免跨层依赖和循环引用；本文件无重复计算。

**MD09 — `src/vertex_lab/model/data.py` / C09：** 仅声明阶段枚举，不分配或复制运行时缓冲。

**MD10 — `src/vertex_lab/model/data.py` / C10：** 重建 37 个状态转换变体；枚举对应的软体、内联及 6D/ABD 并行转换核可通过生成绑定解析。

**JN01 — `src/vertex_lab/model/joint.py` / C01：** 保留初始化、begin、prepare、dual、commit 的 6D/ABD 生产变体；删除无用途的维度字典和字段列表。

**JN02 — `src/vertex_lab/model/joint.py` / C02：** 关节几何与状态更新在 JointKernel 的成员方法内，删除 program/main 工厂；10 个 6D/ABD 变体重建。

**JN03 — `src/vertex_lab/model/joint.py` / C03：** 核使用原生 T.Tensor 和 Var 声明，所有成员有 Buffer 或 Var 静态类型，并按阶段仅生成所需参数。

**JN04 — `src/vertex_lab/model/joint.py` / C04：** 关节核不再构造 JointState 临时参数对象；直接读取已声明的核字段。

**JN05 — `src/vertex_lab/model/joint.py` / C05：** 6D 与 ABD 共用实际关节核，通过 body_dofs 直接生成形状；按阶段直接声明所需缓冲，无先建默认值再覆盖。

**JN06 进行中 — `src/vertex_lab/model/joint.py` / C06：** 已删除 10 个关节字段的同义属性，以及姿态的临时成员；核按阶段直接绑定 `bodies.committed`、`bodies.trial` 或 `bodies.anchor`，10 个变体已重建并核对绑定。F、Status、dt_offset 和 Diagnostic 的转发仍待处理，暂不通过。

**JN06 — `src/vertex_lab/model/joint.py` / C06：** 删除字段属性映射、临时姿态和重复的 PCG 参数；直接从 bodies、batch.integration 与 bodies.pcg 绑定，初始化诊断由关节拥有。10 个核已构建并检查绑定；dt 由原有整数布局读取。

**JN07 — `src/vertex_lab/model/joint.py` / C07：** 关节阶段由 JointPhase 数值枚举表示，内核和运行时选择均不使用字符串模式；10 个变体编译及绑定解析通过。

**JN08 — `src/vertex_lab/model/joint.py` / C08：** 刚体和 ABD 的几何使用不同状态表示；ABD 几何复用 affine 模块。关节核与运行时、DAT 块所属层不同，合并会增加依赖，保留分离。

**JN09 — `src/vertex_lab/model/joint.py` / C09：** 共享行、权重和力仅在 prepare 阶段分配；其他阶段使用局部数组，没有新增跨核状态缓冲。

**JN10 — `src/vertex_lab/model/joint.py` / C10：** 6D 和 ABD 共 10 个枚举阶段变体已重建并通过生成绑定解析；尚未跑物理场景或性能回归。

**JB01 — `src/vertex_lab/model/joint_block.py` / C01：** 保留唯一 JointBlockAcceptance 生产调用及树约束检查，删除没有使用者的 passes 和 row_capacity 成员。

**JB02 — `src/vertex_lab/model/joint_block.py` / C02：** 合并只服务于 JointBlockAcceptance 且访问子类字段的 BlockPropagation 基类；初始化方法直接读取自身 owner，删除重复传参。

**JB03 — `src/vertex_lab/model/joint_block.py` / C03：** 为实际运行时所有者的张量、配置和调用成员添加静态类型；模块导入通过。属性转发尚待 C06 删除。

**JB04 — `src/vertex_lab/model/joint_block.py` / C04：** 本对象持有传播双缓冲、块求解工作区和 owner 引用；未为传参逐项拷贝其他对象的状态。属性转发仍在 C06 清理。

**JB05 — `src/vertex_lab/model/joint_block.py` / C05：** 去掉只服务单个类且依赖子类字段的 BlockPropagation 基类；传播状态由实际所有者持有。

**JB06 进行中 — `src/vertex_lab/model/joint_block.py` / C06：** 发布核原先将同一个 anchor 同时作为 State 和 Anchor 传入，改为原位读写；Fractions 改为直接绑定 JointPrevious，删除这两个属性转发，发布核已重建。其他转发仍待处理。

**JB06 进行中（双缓冲） — `src/vertex_lab/model/joint_block.py` / C06：** 传播软体与运行标志改为两个直接拥有的缓冲，parity 作为编译期选择，删除四个属性及绑定时修改 self.parity。受影响 DAT 核正在重建，其他转发待处理。

**JB06 进行中（传播调用） — `src/vertex_lab/model/joint_block.py` / C06：** 删除只转发 handle 的局部函数，直接预绑定核并在普通路径传入 0；条件捕捉继续传入实际 handle。全量相关 AOT 重建仍在进行。

**JB06 进行中（参数） — `src/vertex_lab/model/joint_block.py` / C06：** 传播绑定从本类 Local.shape 读取自由度数量，删除重复传入的 nq。

**JB06 双缓冲构建结果：** 188 个受影响 AOT 变体构建完成；抽查 1、9、31 自由度及两种 parity 的传播／完成绑定，handle 仍为最后参数。尚未完成其余属性转发。

**JB06 进行中（无用输出） — `src/vertex_lab/model/joint_block.py` / C06：** 经 src 调用点核对，Stats 没有读取者；删除其 GPU 缓冲、核参数及写入，失败仍通过 Status 上报。finish 变体正在重建。

**JB06 进行中（重复输出） — `src/vertex_lab/model/joint_block.py` / C06：** FinalSoft 与正式 Factors 同时写入且无其他读取，Output 仅写无读取；删除二者的 GPU 分配、finish 参数和写入，软体双缓冲按真实顶点数直接创建。上一轮 finish 构建因本次 ABI 合并而取消，现按最终接口重建。

**JB06 进行中（调用所有权） — `src/vertex_lab/model/joint_block.py` / C06：** path、publish、coverage、rows 仅用于构建 steps；删除对象上重复保存的四个成员，绑定后的调用仍由 steps 持有。

**JB06 输出清理构建结果：** 62 个 finish 变体重建完成；抽查 1、9、31 自由度和两种缓冲顺序，Stats、Output、FinalSoft、ColumnOffset 均不再出现在 finish 绑定中。

**JB06 进行中（初始化） — `src/vertex_lab/model/joint_block.py` / C06：** 合并只调用一次的 `_configure_affine` 到构造函数，复用已经校验过的 batch、bodies、model、parents、joints 和 order，删除重复解包与参数传递。

**JB06 进行中（刚体绑定） — `src/vertex_lab/model/joint_block.py` / C06：** Path、Primitive、Publish 的 AOT 声明沿真实 owner.bodies 访问 anchor/trial；删除 State 和 Trial 属性转发。复用 BodyStateStorage 按需生成姿态声明，无额外 GPU 缓冲；四个核变体重建并检查绑定。

**JB06 进行中（关节帧） — `src/vertex_lab/model/joint_block.py` / C06：** Path 核直接绑定 `owner.bodies.joints.frames`，删除 Frames 转发；声明由 Joints 提供，两个 Path 变体已重建并核对绑定。

**JB06 进行中（软体状态） — `src/vertex_lab/model/joint_block.py` / C06：** 改为从真实 owner.soft_state 直接绑定 status、scalars、positions、displacement、factors，删除 Status、F、Q、D、FinalFactors 属性；相关 DAT 核变体正在合并重建。

**JB06 软体状态构建修复：** 首次构建发现 `solve_joint_block` 仍读取旧的 s.F，已改为直接读取 s.owner.soft_state.scalars，当前重新构建；未通过之前仍不标记 C06。

**JB06 软体状态绑定核对：** 发现新的 owner 字段使 propagate 的 handle 不再位于末尾；已调整声明顺序，AOT 元数据检查确认 handle 为最后参数。取消上一轮不完整构建后，现使用修正接口统一重建。

**JB06 软体状态中间核对：** 构建进度中的 path、rows、primitive、coverage、publish 五类核均已输出 owner.soft_state 的直接绑定；传播与完成核仍在重建。

**JB06 软体与刚体点绑定核对：** 192 个相关 AOT 变体构建完成，抽查传播与完成核的状态绑定及 handle 顺序。rows、coverage 核随后直接改为 owner.bodies.points，删除 BodyPoints 转发，两核重建并核对绑定。

**JB06 进行中（DAT 所有权） — `src/vertex_lab/model/joint_block.py` / C06：** 候选、系数、几何、截断上限、曲线、平面表和覆盖缓冲改为直接绑定实际 owner；文件中的 property 转发已全部删除。重构 Refinement 的原生声明以按需生成数据，代表性六类核 lowering 已通过；相关 AOT 批量重建中，完成前不打钩。

**JB06 静态核对：** JointBlockAcceptance 的 self 成员均有类声明，文件内 property 转发为零。传播绑定仍通过截取已绑定参数来留出 handle，需继续处理；C06 尚未通过。

**JB06 静态所有权补充：** 为被直接访问的 DualStateLocalPCG、PlaneStore、VertexComplete、SearchCache 和 Refinement 成员添加声明，避免类方法依赖未声明字段；批量 AOT 构建继续。

**JB06 传播 handle 调研：** TileLang 成员核可直接声明运行时标量参数，已用最小原生核验证；将扩展现有自动导出以保留此类参数，删除截取 partial.args 的手动绑定。

**JB06 传播标量接入：** handle 现在是 TileLang 原生运行时标量；现有自动导出保留成员绑定后的运行时参数，删除 JointBlockAcceptance.handle 和 partial.args 截取。9 自由度代表核 lowering 确认标量位于原生成参数之后；传播变体重建中。

**JB06 — `src/vertex_lab/model/joint_block.py` / C06：** 属性转发和临时参数拆包已删除；核直接绑定实际 owner，handle 为原生运行时标量。124 个传播变体构建完成，抽查六组绑定均只留下 handle 未绑定。

**JB07 — `src/vertex_lab/model/joint_block.py` / C07：** 移除动态扫描和字符串键注册；图条件使用 ConditionalMode.IF，后端协议字符串仅在运行时边界转换。模型格式字段与追踪标签保留。核对模拟对象持有 joint_acceptance，tensor_members 可遍历其实际 GPU 缓冲。

**JB08 — `src/vertex_lab/model/joint_block.py` / C08：** 关节块运行时属于调度层，DAT 约束核与直接求解分别在检测和求解层；合并会增加层间耦合。传播逻辑已归并到唯一运行时类。

**JB09 — `src/vertex_lab/model/joint_block.py` / C09：** 删除 Stats、Output 和重复的 FinalSoft，保留求解与双缓冲必要数据；缓冲归关节块持有并由对象图捕获。尚未测性能。

**JB10 — `src/vertex_lab/model/joint_block.py` / C10：** 195 个 DAT／refinement 变体及 124 个传播变体已构建；核对 path、rows、primitive、coverage、publish、finish、propagate 的直接绑定和 handle。未运行完整物理场景。

**JM01 — `src/vertex_lab/model/joint_model.py` / C01：** JointModel 用于机器人和模型加载，两个关节残差接口由 runtime 诊断调用，skew 为几何计算依赖；没有可安全删除的旧链路。

**JM02 — `src/vertex_lab/model/joint_model.py` / C02：** 将依赖关节属性的两种诊断几何归入 JointModel；调用方直接使用成员方法，不再传递 joint 对象。

**JM03 — `src/vertex_lab/model/joint_model.py` / C03：** 关节字段直接静态声明输入类型和不可变默认值；移除 field 与动态字段赋值，初始化时生成独立数组。

**JM04 — `src/vertex_lab/model/joint_model.py` / C04：** JointModel 拥有关节框架和配置；构造时复制用户输入以避免外部修改与 rescale 互相污染，不存在临时状态转发。

**JM05 — `src/vertex_lab/model/joint_model.py` / C05：** 只有一个实际关节模型类，无重复父类或需要共享的类数据。

**JM06 — `src/vertex_lab/model/joint_model.py` / C06：** 几何方法直接读取关节成员；传入的 poses、states、bodies 和缩放值均为对象不持有的输入。

**JM07 — `src/vertex_lab/model/joint_model.py` / C07：** 移除 getattr/setattr 和字符串拼接读取；关节类型在输入边界转换为 JointKind，内部使用枚举。四类关节的 6D 诊断与上个 commit 对比一致，仿射恒等姿态与 6D 结果一致。

**JM08 — `src/vertex_lab/model/joint_model.py` / C08：** 关节模型和刚体模型职责分离；6D 与仿射诊断采用不同姿态表示，合并文件或强制合并几何计算会引入额外耦合。

**JM09 — `src/vertex_lab/model/joint_model.py` / C09：** 仅在模型加载时复制用户提供的四个小型框架数组，防止后续原地缩放修改外部数据；求解循环不调用这些 CPU 诊断。

**JM10 — `src/vertex_lab/model/joint_model.py` / C10：** 该文件无 AOT 导出；运行时调用点已改为 JointModel 成员方法，四类关节诊断做了定向对照。

**JR01 — `src/vertex_lab/model/joint_runtime.py` / C01：** 关节运行时仅保留生产用状态和阶段；删除无读取者 worlds 成员，保留控制使用的 count。

**JR02 — `src/vertex_lab/model/joint_runtime.py` / C02：** 关节生命周期和阶段绑定由实际 Joints 类负责；原生关节帧使用同一类的参数化构造，移除 __new__ 的临时对象工厂。

**JR03 — `src/vertex_lab/model/joint_runtime.py` / C03：** 为 Joints 的实际 GPU 状态、索引、诊断、配置及调用成员声明静态类型；frames 同时覆盖运行时张量与编译期原生 Buffer。

**JR04 — `src/vertex_lab/model/joint_runtime.py` / C04：** 删除向 local.values 和 batch.storage 的关节状态转发；BSR 与索引准备直接读取实际 Joints 所有者。6D、ABD 最小场景初始化通过。

**JR05 — `src/vertex_lab/model/joint_runtime.py` / C05：** 6D、ABD 和原生帧声明复用唯一 Joints 类，按实际配置分配，不创建默认缓冲后覆盖。

**JR06 — `src/vertex_lab/model/joint_runtime.py` / C06：** 移除全部同义属性和手写关节参数转发；阶段自动绑定实际成员，初始化原始输入仅用于构造阶段。

**JR07 — `src/vertex_lab/model/joint_runtime.py` / C07：** 直接读取 world.model.joints，删除字符串组件选择和反射式缓冲注册；阶段通过 JointPhase 和静态生成接口绑定。

**JR08 — `src/vertex_lab/model/joint_runtime.py` / C08：** 运行时关节数据、模型定义和 TileLang 核分别属于不同依赖层；合并会把 GPU 编译依赖带入模型或运行时，不合并。

**JR09 — `src/vertex_lab/model/joint_runtime.py` / C09：** 6D/ABD 共用状态分配；ABD 初始化诊断在同步检查后释放，不再持有多余 GPU 缓冲。

**JR10 — `src/vertex_lab/model/joint_runtime.py` / C10：** 关节核的直接成员绑定与调用方已同步；两刚体 6D 和 ABD 场景各初始化并执行一步成功。

**MT01 — `src/vertex_lab/model/material_tables.py` / C01：** 保留材料表和 prior 两条实际生产计算；删除 prior 未读取的 AllQ 参数及无用维度字典，并同步调用方。

**MT02 — `src/vertex_lab/model/material_tables.py` / C02：** 材料表与 prior 改为成员核，通过真实材料对象自动绑定；删除旧 program/main 与手工参数转发。三个 AOT 变体已构建，6D 关节场景初始化与单步通过。

**MT03 — `src/vertex_lab/model/material_tables.py` / C03：** 材料核和实际持有对象的成员均有类型声明；材料计划使用明确的类型和成员，替换字符串键访问。核对成员声明并验证 6D 场景单步。

**MT04 — `src/vertex_lab/model/material_tables.py` / C04：** 几何与材料尺度直接读取真实材料计划，删除材料对象上重复保存的引用；自动绑定按所属路径访问。相关三个 AOT 变体重建，6D 单步通过。

**MT05 — `src/vertex_lab/model/material_tables.py` / C05：** 表和 prior 使用同一个材料核类与共享数据声明，按编译变体直接生成对应缓冲；没有仅用于转发的基类或重复创建后覆盖。

**MT06 — `src/vertex_lab/model/material_tables.py` / C06：** 两个核由真实材料对象自动绑定；核内读取其成员和材料计划，未保留手写参数表或 prepare_call。宏调用的显式 this 是 TileLang 宏展开方式。

**MT07 — `src/vertex_lab/model/material_tables.py` / C07：** 内部使用显式成员与布尔索引宽度，删除类型字符串分派；调用方去掉动态 getattr 分配。TileLang 的 dtype 文本保留为编译接口要求。6D 单步通过。

**MT08 — `src/vertex_lab/model/material_tables.py` / C08：** 合并同一膜度量的两次循环；保留材料核与 assembly 初始化文件的边界：前者声明 TileLang 计算，后者管理运行时计划，合并会让运行时承担编译依赖。

**MT09 — `src/vertex_lab/model/material_tables.py` / C09：** 直接复用材料计划生成的四组代表索引，删除重复 GPU 缓冲和拷贝；空数组保留必要的最小缓冲。空材料和含三角片场景单步通过。

**MT10 — `src/vertex_lab/model/material_tables.py` / C10：** 材料表和 16/32 位 prior 三个变体已重建；生成绑定直接指向材料计划与实际对象字段，空材料与布料单步通过。未运行全场景性能测试。

**MA01 — `src/vertex_lab/model/materials.py` / C01：** 核对生产及公开创建接口；保留 ABD 材料、布料参数、模型创建和物理验证，未发现独立旧计算链路。模型名称是外部配置格式，保留输入验证。

**MA02 — `src/vertex_lab/model/materials.py` / C02：** 材料验证、派生物理量和对象构造均属于各自材料类；to_dict 服务外部序列化，没有 program/main 或仅改名套壳。

**MA03 — `src/vertex_lab/model/materials.py` / C03：** 两个材料类均以原生 dataclass 显式声明类型；删除冻结对象按字符串动态赋值，正交能量直接验证实数。

**MA04 — `src/vertex_lab/model/materials.py` / C04：** 验证直接读取材料成员，不再先创建并拆解 asdict 副本；对外 to_dict 保留用于序列化。

**MA05 — `src/vertex_lab/model/materials.py` / C05：** ABD 正交能和壳材料没有共享状态或共同物理行为，保留各自数据类；不引入无意义父类。

**MA06 — `src/vertex_lab/model/materials.py` / C06：** 构造方法直接读取材料参数，外部参数仅包含对象几何与质量等创建输入；未发现参数展开包或 prepare_call。

**MA07 — `src/vertex_lab/model/materials.py` / C07：** 移除内部按字符串读取 particle_mass，直接校验已计算的 mass；model 名称和 dtype 是外部输入与设备接口约定。

**MA08 — `src/vertex_lab/model/materials.py` / C08：** 两种材料定义已按职能集中，物理计算和编译期材料表分层；合并后者会把 TileLang 编译依赖引入用户材料接口。

**MA09 — `src/vertex_lab/model/materials.py` / C09：** 缓冲仅用于创建模型和必要几何、质量验证，无每 outer 复制或设备往返；contact 深拷贝用于隔离调用方可变设置。

**MA10 — `src/vertex_lab/model/materials.py` / C10：** 文件仅定义材料输入与创建接口，无直接 AOT 导出；物理参数、ABD 转换及序列化往返检查通过。

**MD01 — `src/vertex_lab/model/model.py` / C01：** 移除模型加载中对旧元数据的默认值兼容；保留布料、四面体、刚体、关节及模型存取功能。当前格式的保存和加载字段一致。

**MD02 — `src/vertex_lab/model/model.py` / C02：** 模型验证、碰撞范围、接触自由度和碰撞表面计算收回 Model，删除 preparation 中对应的整对象转发函数；小布料模型验证与查询通过。

**MD03 — `src/vertex_lab/model/model.py` / C03：** 模型和接触设置均显式声明成员类型，关节列表使用 JointModel 类型；删除 field 默认工厂，模型初始化显式创建独立默认值。

**MD04 — `src/vertex_lab/model/model.py` / C04：** 模型状态由 Model 直接持有；构建新模型时 clone 是为隔离调用方，临时数组用于实际拓扑合并而非参数转发。

**MD05 — `src/vertex_lab/model/model.py` / C05：** 模型通过组合直接持有 ContactSettings、BodyModel 和 JointModel；这些对象职责不同，没有共享状态可抽取为继承层。

**MD06 — `src/vertex_lab/model/model.py` / C06：** 碰撞与验证方法已直接读取 Model 成员，外部参数只保留新建模型、几何和单位等必要输入；核调用参数直接用于设备计算。

**MD07 — `src/vertex_lab/model/model.py` / C07：** 模型数组改为明确类型的 ModelData 成员，模型验证、缩放和几何准备不再按字符串访问或选择字段；字典仅用于文件/打包边界。刚体与布料保存加载及单步通过。其他文件的动态访问仍需在其各自清理项处理。

**MD08 — `src/vertex_lab/model/model.py` / C08：** 模型、模型数据与接触设置按共同所有权集中；通用 GPU 几何准备和独立材料物理接口保持分离，避免引入循环依赖。碰撞表面成对计算已在直接调用方复用。

**MD09 — `src/vertex_lab/model/model.py` / C09：** 无刚体时验证直接复用已有 rest 缓冲；碰撞表面复用和按需创建默认数据避免了重复 GPU 工作。克隆保留以隔离输入模型。

**MD10 — `src/vertex_lab/model/model.py` / C10：** 本文件无 AOT 导出；模型数据、网格几何及直接调用方同步为类型成员。刚体、单块布料、双布料构建和单步通过；MPM 未测试。

**SG01 — `src/vertex_lab/model/modeling.py` / C01：** 保留场景中材料、网格、物体和地面的创建与组装路径；未发现独立旧生产链路。

**SG02 — `src/vertex_lab/model/modeling.py` / C02：** 场景直接接收 ShellMaterial 对象，删除逐项重复声明和转发材料参数；建模行为在真实 SceneBuilder 成员方法中。

**SG03 — `src/vertex_lab/model/modeling.py` / C03：** 为 SceneBuilder 实际持有的材料、网格、物体和地面容器声明静态类型；固定顶点索引也使用具体类型。

**SG04 — `src/vertex_lab/model/modeling.py` / C04：** 场景直接持有 ShellMaterial，避免参数字典往返；网格复制和联系设置复制用于隔离外部可变输入。

**SG05 — `src/vertex_lab/model/modeling.py` / C05：** 场景对象与材料、网格、地面职责不同，以组合持有；无需无共享语义的基类或模板。

**SG06 — `src/vertex_lab/model/modeling.py` / C06：** 材料对象直接传入场景，场景建模读取自己持有的资产；调用参数仅为名称、几何及实例姿态等新输入。

**SG07 — `src/vertex_lab/model/modeling.py` / C07：** 模型数据的偏移和合并改为类型化 ModelData 成员操作，删除 vars 和字符串字段选择；场景命名字符串保留为用户输入。双布料构建通过。

**SG08 — `src/vertex_lab/model/modeling.py` / C08：** 拓扑偏移和类型化数据合并集中到 ModelData；场景命名和资产管理与底层模型对象职责不同，保持文件分离。

**SG09 — `src/vertex_lab/model/modeling.py` / C09：** 单对象场景直接复用已构建模型，避免重新合并所有缓冲；首对象不再执行零偏移索引复制。单、双对象构建均通过。

**SG10 — `src/vertex_lab/model/modeling.py` / C10：** src 内无旧材料参数调用；单、双对象场景已验证。本文件没有 AOT 导出。仓库外层示例仍使用旧接口，不在本轮 src 范围，须迁移后才能运行。

**MB01 — `src/vertex_lab/model/mpm_bsr.py` / C01：** 核对六个导出阶段均由 MPM 求解路径绑定：support、columns、work、numeric、contact、finish；保留现有计算，未发现可直接删除的旧阶段。

**MB02 — `src/vertex_lab/model/mpm_bsr.py` / C02：** 六个阶段及支持、材料、体积、接触计算均改为成员核；删去 program/main、临时装配、参数和 BSR 转发对象。四个数值和接触变体已编译；MPM 运行核对受运行时模块重复注册错误阻塞，未声称仿真通过。

**MB03 — `src/vertex_lab/model/mpm_bsr.py` / C03：** 共享内存块和全部核成员使用 Buffer/Var 明确声明，实际 MpmBSR 所有者成员补齐类型；AST 核对各类 self 赋值均有声明。共享 AssemblyData 自身将在其文件中继续清理。

**MB04 — `src/vertex_lab/model/mpm_bsr.py` / C04：** 六个阶段统一直接绑定 MpmBSR 的网格、装配和 BSR 真正所有者，删除本文件扁平转发字段；所涉 8 个 AOT 变体重建通过。其他 MPM 文件的旧属性转发仍待其自身条目处理。

**MB05 — `src/vertex_lab/model/mpm_bsr.py` / C05：** support、numeric、finish 通过真实共享的网格状态和 geometry_row 复用共同逻辑，删除三份重复实现；四个相关 AOT 变体 unchanged。

**MB06 — `src/vertex_lab/model/mpm_bsr.py` / C06：** 阶段核绑定实际网格、装配和矩阵对象，移除手工参数表和临时参数包；方法参数保留迭代索引、局部 shared tile 与编译变体等必要输入。

**MB07 — `src/vertex_lab/model/mpm_bsr.py` / C07：** 删除维度字符串字典和拼接访问，直接声明原生动态维度；本文件无内部字符串分派、动态属性或参数名转发。4 个相关 AOT 变体 unchanged。

**MB08 — `src/vertex_lab/model/mpm_bsr.py` / C08：** 体积力和刚度共用内联形函数梯度，几何行映射已统一；装配核与运行时调度分别依赖编译器和执行对象，保持文件分离以避免循环耦合。两个数值变体重建通过。

**MB09 — `src/vertex_lab/model/mpm_bsr.py` / C09：** 数值及接触核删除 9 项未使用缓冲绑定，保留实际 shared tile；核数据由真实所有者持有。4 个 AOT 变体重建通过，尚无性能实测。

**MB10 — `src/vertex_lab/model/mpm_bsr.py` / C10：** 八个 AOT 变体及生成绑定已核对，所有绑定路径对应真实所有者声明。独立问题未关闭：运行路径同时加载两份 TVM runtime 导致重复注册，MPM 单步尚未验证。

**MG01 — `src/vertex_lab/model/mpm_data.py` / C01：** 删除已无调用的 MpmParameters 和 named_values 字符串转发表，保留网格、表面数据及仍在使用的维度定义。

**MG02 — `src/vertex_lab/model/mpm_data.py` / C02：** 删除仅转发动态维度的工厂；调用方使用原生动态维度，数据文件仅保留真实数据类。

**MG03 — `src/vertex_lab/model/mpm_data.py` / C03：** 网格及表面缓冲全部声明为运行时 Tensor 或编译期 Buffer 的明确类型，移除 Any；编译器类型只在类型检查时导入。

**MG04 — `src/vertex_lab/model/mpm_data.py` / C04：** 删除网格对象中重复引用的四项装配数据以及未使用 prior；装配数据继续由实际 Assembly 持有。

**MG05 — `src/vertex_lab/model/mpm_data.py` / C05：** 网格计算状态与表面细分临时数据各自拥有不同生命周期；同名字段并非同一所有者，不引入无共享语义的继承。

**MT07 — `src/vertex_lab/model/material_tables.py` / C07：** 已核查无字符串分派、动态属性访问、SimpleNamespace 或 prepare_call；仅覆盖静态访问。

**MT01、MT03 — `src/vertex_lab/model/material_tables.py`：** 检查未发现旧材料表核或无调用入口；材料表声明由真实装配对象及编译端共同继承，AOT 三个变体构建通过。其余项目尚未验收。

**MT04、MT05、MT09 — `src/vertex_lab/model/material_tables.py`：** 运行时装配对象与编译声明继承同一材料表字段；实际缓冲由装配对象创建并绑定，材料计划直接持有索引和尺度。核对未发现重复 GPU 分配或拷贝；编译期符号张量不是运行时分配。本项未覆盖性能实测。

**MT02、MT08、MT10 — `src/vertex_lab/model/material_tables.py`：** 材料计算在成员核中；材料核和运行时装配分文件避免运行时加载 TileLang，表和 prior 复用同一数据声明。核对三种 AOT 变体及其绑定字段，构建通过；未进行全场景运行或性能测试。

**MT06（重查） — `src/vertex_lab/model/material_tables.py` / C06：** 将编译期材料计划声明放回 `CompactMaterialPlan`，不再人工构造空计数和列表；运行时按真实对象自动绑定。核对三个变体的导出字段并重建 AOT。

**MA01（重查） — `src/vertex_lab/model/materials.py` / C01：** 保留壳材料和 ABD 参数接口；model 字段对应现有场景文件，不是内部调度分支。

**MA02（重查） — `src/vertex_lab/model/materials.py` / C02：** 验证、派生系数和创建逻辑属于材料对象；to_dict 是场景序列化接口。

**MA03（重查） — `src/vertex_lab/model/materials.py` / C03：** 材料字段均由两个 dataclass 静态声明。

**MA04（重查） — `src/vertex_lab/model/materials.py` / C04：** 参数直接从材料对象读取；传给模型的 contact 深拷贝用于模型独立所有权。

**MA05（重查） — `src/vertex_lab/model/materials.py` / C05：** 壳材料和 ABD 正交能没有共同字段或物理行为，不引入空基类。

**MA06（重查） — `src/vertex_lab/model/materials.py` / C06：** 创建方法的几何、惯量和场景选项来自调用方；对象已有材料参数直接读取。

**MA07（重查） — `src/vertex_lab/model/materials.py` / C07：** 保留外部配置的 model 值校验，核对无内部 operation 字符串派发或动态成员访问。

**MA08（重查） — `src/vertex_lab/model/materials.py` / C08：** 两个材料类按物理职责共处本文件；序列化入口共用 dataclass 原生实现。

**MA09（重查） — `src/vertex_lab/model/materials.py` / C09：** GPU 几何与质量在模型初始化计算，不在 outer 求解循环分配或传输。

**MA10（重查） — `src/vertex_lab/model/materials.py` / C10：** 纯 Python 材料输入和模型创建文件，无 AOT 核或导出。

**MA09（补充） — `src/vertex_lab/model/materials.py`：** 删除第二次 `validate_array(mass)`；`shell_mass` 内已有相同校验，避免重复设备核和读回。

**MOD03 — `src/vertex_lab/model/model.py` / C03：** `Model`、接触设置和 `ModelData` 显式声明成员类型，网格几何字段由 `MeshGeometry` 继承；核对 `ModelData` 的 19 个字段。

**MOD02 — `src/vertex_lab/model/model.py` / C02：** 模型的几何、约束、校验和构造操作均在实际所属类中；删除手写初始化的 Model 上无作用的 dataclass 装饰。

**MOD07 — `src/vertex_lab/model/model.py` / C07：** 核对模型计算路径没有 operation 字符串分派或 getattr/setattr；save/load 使用文件格式字段名。

**MOD01 — `src/vertex_lab/model/model.py` / C01：** 核对当前模型创建、读取、碰撞几何和四面体入口；生产调用已统一使用 collision_surfaces，保留四面体功能。

**MOD10 — `src/vertex_lab/model/model.py` / C10：** 本文件不定义 AOT kernel；三角片 Model.mesh 与 prepare_inputs 冒烟运行通过。

**MOD04 — `src/vertex_lab/model/model.py` / C04：** 网格几何直接由 ModelData 所有并原位生成，不再建立几何结果后逐项转交；对象克隆仅用于公开的独立模型操作。 三角片、四面体及文件保存加载冒烟检查通过。

**MOD05 — `src/vertex_lab/model/model.py` / C05：** ModelData 继承真实几何状态和计算方法，三角形及四面体索引由几何类持有。 三角片、四面体及文件保存加载冒烟检查通过。

**MOD06 — `src/vertex_lab/model/model.py` / C06：** prepare 直接读取对象的三角形与四面体索引；Model.mesh 只传入未由数据对象持有的顶点位置。 三角片、四面体及文件保存加载冒烟检查通过。

**MOD09 — `src/vertex_lab/model/model.py` / C09：** world 使用模型所属的单份碰撞几何快照；接触自由度只按需计算并复用于容量计算，无显式掩码时省略全 1 数组与一次核调用。克隆清除几何快照；核对三角片、解析球体、容量及克隆行为。未测整场景性能。

**MOD08 — `src/vertex_lab/model/model.py` / C08：** 网格数据共同继承几何结构；场景与 MPM 模型拼接统一使用 `ModelData.concatenate`，删除 MPM 字符串遍历和独立索引偏移链路。三角面、四面体及负哨兵偏移对照通过。`model.py` 与 GPU 准备模块保留职责边界。

**SG01（重查） — `src/vertex_lab/model/modeling.py` / C01：** 保留命名材质、网格、对象及地面场景创建的一条路径，恢复现有 Franka 调用的材质参数接口。

**SG02（重查） — `src/vertex_lab/model/modeling.py` / C02：** 场景注册及构建均由 SceneBuilder 成员方法直接完成，无 program/main 或同义转发。

**SG03（重查） — `src/vertex_lab/model/modeling.py` / C03：** 场景的材质、网格、对象和地面容器以及对象字段均有静态类型声明。

**SG04（重查） — `src/vertex_lab/model/modeling.py` / C04：** 注册数据由 SceneBuilder 持有；建模结果拥有独立数据，单对象直接复用其模型。

**SG05（重查） — `src/vertex_lab/model/modeling.py` / C05：** 对象绑定仅有一个独立数据类型，无适合复用的重复基类。

**SG06（重查） — `src/vertex_lab/model/modeling.py` / C06：** 网格、位置和材质参数为调用方输入；模型数据拼接使用真实 ModelData。

**SG07（重查） — `src/vertex_lab/model/modeling.py` / C07：** 名称和材质参数来自外部场景格式；内部无 operation 字符串分派、动态成员访问或 prepare_call。

**SG08（重查） — `src/vertex_lab/model/modeling.py` / C08：** 多模型的偏移与拼接复用 ModelData 实现；场景装配与材料计算按职责分离。

**SG09（重查） — `src/vertex_lab/model/modeling.py` / C09：** 网格注册仅复制一次以隔离外部修改；多对象合并按需分配，不涉及求解 outer 往返。

**SG10（重查） — `src/vertex_lab/model/modeling.py` / C10：** 纯 Python 场景构建，无 AOT 核；现有公开材质参数调用已核对。

**MB01（重查） — `src/vertex_lab/model/mpm_bsr.py` / C01：** support、columns、work、numeric、contact、finish 均由 MPM 生产求解器调用；核对所有局部宏均有调用。

**MB02（重查） — `src/vertex_lab/model/mpm_bsr.py` / C02：** 装配核与辅助几何计算均为类方法，使用统一 export_methods，无手写 program/main 工厂。

**MB03（重查） — `src/vertex_lab/model/mpm_bsr.py` / C03：** 本文件及继承成员具备明确类型；BSR operator 和 assembly data 不再使用 Any。

**MB07（重查） — `src/vertex_lab/model/mpm_bsr.py` / C07：** 核对无 getattr、setattr、SimpleNamespace、prepare_call 或字符串 operation 分派。

**MB10（重查） — `src/vertex_lab/model/mpm_bsr.py` / C10：** columns、work、numeric、contact、finish 的七个 AOT 变体构建通过，编译产物均未变化；未运行全场景仿真。

**MB04 — `src/vertex_lab/model/mpm_bsr.py` / C04：** 核对各阶段声明：MpmGrid、Assembly 和 BsrOperator 分别代表实际数据所有者的 IR 绑定；BulkTile 是核内共享缓存，不复制运行时状态。

**MB05 — `src/vertex_lab/model/mpm_bsr.py` / C05：** MpmGeometry 只共享实际使用的 geometry_row；各核数据声明按访问范围配置，不增加空泛基类。

**MB06 — `src/vertex_lab/model/mpm_bsr.py` / C06：** 核对宏参数：对象状态直接通过所属实例读取；保留的参数是线程局部索引、输出和核内共享缓存，无运行时参数转发包。

**MB08 — `src/vertex_lab/model/mpm_bsr.py` / C08：** 核对 Q1 材料块、接触与稀疏结构各阶段，移除 123 处冗余成员访问括号；相关宏只有一份实现。与预处理和数据定义分属不同职责，合并会增加耦合。

**MB09 — `src/vertex_lab/model/mpm_bsr.py` / C09：** 核对各 T.alloc_local/T.alloc_shared 均为核内工作区；未发现重复设备分配、跨设备往返或仅为转发的数据拷贝。

**MD01 — `src/vertex_lab/model/mpm_data.py` / C01：** 核对全部成员及引用，未发现无引用字段或旧路径；保留网格与表面数据。

**MD02 — `src/vertex_lab/model/mpm_data.py` / C02：** 纯数据类，无方法或转发核

**MD03 — `src/vertex_lab/model/mpm_data.py` / C03：** 成员静态标注 Tensor 或 TileLang Buffer；可选成员对应各核不同的实际输入集合。

**mpm_data.py / C04 进行中：** PCG 工作区及 world、MPM 和 bridge 持有的 11 项状态已改为直接读取原对象，清除重复引用；其余借用的状态仍待检查。

**MB10 — 工作区绑定更新：** 六个受影响 BSR 变体已重新构建，生成的绑定直接读取 workspace。

**mpm_data.py / C04 进行中：** 刚体 RHS 改为读取装配已有 residual；修复误删的 MpmSurface.positions。

**MB10 — 装配残差绑定更新：** 两个 numeric 变体已重建，生成的绑定直接读取 indices.data.residual。

**mpm_data.py / C04 进行中：** 三份扫描结果改为直接绑定 Scan / Order 所有者，删除网格内重复引用。

**MB10 — 扫描结果绑定：** 三个相关变体已重建，导出绑定指向 Scan / Order 的 result。

**MF01 — `src/vertex_lab/model/mpm_fem.py` / C01：** 核对四个设备核及 PSD 材料宏的生产调用，均有调用者；保留六面体和表面插值功能。

**MF02 — `src/vertex_lab/model/mpm_fem.py` / C02：** 四个设备核均已改为实际插值或 MpmBSR 数据所有者的成员方法，删除工厂 main 和调用端手动参数绑定；构建及生成绑定已核对。

**MF03 — `src/vertex_lab/model/mpm_fem.py` / C03：** 各核使用原生 T.Tensor 和 Var 声明，成员绑定对应既有 MpmBSR、MPM 和插值对象；未引入自制参数描述。

**MF04 — `src/vertex_lab/model/mpm_fem.py` / C04：** 插值数据由长期持有的 MpmEmbedding 管理，材料及求解状态从真实 MPM、MpmBSR 和 batch 直接读取；核内局部量按线程持有。

**MF05 — `src/vertex_lab/model/mpm_fem.py` / C05：** 嵌入核复用插值数据类；三个体积核复用实际 MpmBSR 所有者，不建立中间参数包。

**MF06 — `src/vertex_lab/model/mpm_fem.py` / C06：** 四个核均由生成绑定读取真实成员；原调用端手动参数清单已移除，剩余数学宏参数为局部计算量。

**MF07 — `src/vertex_lab/model/mpm_fem.py` / C07：** 移除动态字段写入；嵌入核从已声明的 solver 成员读取参数，文件中无 getattr、setattr、字符串操作分派或 SimpleNamespace。

**MF08 — `src/vertex_lab/model/mpm_fem.py` / C08：** 合并切线与步长核中重复的 Q1 梯度计算，两个核复用同一成员宏；插值、六面体材料与求解准备各有不同依赖，保留文件边界。

**MF09 — `src/vertex_lab/model/mpm_fem.py` / C09：** 核查工作区：只使用线程局部矩阵及已有缓存，插值状态长期持有；未新增设备分配或主机往返。

**MF10 — `src/vertex_lab/model/mpm_fem.py` / C10：** 四个核已重建并核对生成绑定；嵌入、切线、步长和缩放均绑定真实所有者字段。

**MFC01 — `src/vertex_lab/model/mpm_fem_contact.py` / C01：** 检查接触桥、表面细分、粒子路径及公开数据的生产调用；当前字段均有调用或对外用途。

**MFC02 — `src/vertex_lab/model/mpm_fem_contact.py` / C02：** 桥对象直接负责装配和步进；表面细分处理外部输入，无仅改名转发函数或 program/main 工厂。

**MFC03 — `src/vertex_lab/model/mpm_fem_contact.py` / C03：** 为桥对象及插值对象的所有实例成员补全静态类型；设备核的原生张量声明位于对应计算类。

**MFC04 — `src/vertex_lab/model/mpm_fem_contact.py` / C04：** 桥持有接触、插值和可视化实际使用的数据；world、pcg 和视图为现有公开状态，插值资源由 MpmEmbedding 持有。

**MFC05 — `src/vertex_lab/model/mpm_fem_contact.py` / C05：** 插值资源与接触桥职责不同，核声明复用 MpmEmbedding；未添加无共享行为的中间基类。

**MFC06 — `src/vertex_lab/model/mpm_fem_contact.py` / C06：** 普通与接触粒子加载共用粒子对象的成员核，生成绑定直接读取真实状态；删除手工参数列表和临时 particle_inputs 字典。

**MFC07 — `src/vertex_lab/model/mpm_fem_contact.py` / C07：** 粒子加载及状态调度均直接绑定和调用已声明成员，删除操作名称字符串字典。

**MFC08 — `src/vertex_lab/model/mpm_fem_contact.py` / C08：** 粒子加载共用单一核实现；细分流程与 GPU 核声明依赖不同，分离可避免将运行时 Simulation 与离线核相互耦合。

**mpm_fem_contact.py / C09 进行中：** 表面细分的每轮两次元数据读取合并为一次；实际几何数量仍在初始化时读取至 CPU，尚未满足 GPU 初始化目标。

**mpm_fem_contact.py / C09 进行中：** GPU 表面筛查同时检查非法及重复顶点索引，删除初始化中独立的索引检查同步；细分动态大小仍需读取 CPU。

**mpm_fem_contact.py / C09 进行中：** 表面边生成直接绑定 MpmSurface，删除原通用入口要求的空缓冲和未使用输出；边键计算与通用路径共用。GPU 动态几何数量仍待处理。

**mpm_fem_contact.py / C09 进行中：** 已验证闭合三角流形的边数由 3×三角片数/2 确定，细分输出分配不再读取 GPU 几何数量；是否继续细分及错误状态仍需初始化时读回。

**mpm_fem_contact.py / C09 进行中：** 首次推算轮数的方案因浮点中点舍入可能漏掉边界超限而撤回；已恢复逐轮检查，同时复用 GPU 元数据缓冲。仍有逐轮初始化状态读回。

**mpm_fem_contact.py / C09 进行中：** 顶点范围与非有限值检查合入表面核，输入校验与每轮细分检查共享状态读回；逐轮 CPU 读取仍待解决。

**MK01 — `src/vertex_lab/model/mpm_kernels.py` / C01：** 核对全部粒子传输、材料松弛及数学宏均有生产调用，删除无副作用的临时字典构造。

**mpm_kernels.py / C02 进行中：** 松弛核改为 MPMLite 成员并删除调用端手工绑定；四个粒子及网格转移核仍待处理。

**mpm_fem_contact.py / C09 跳过：** 流形检查融合进排序结果发布，去掉边计数缓冲与独立核；初始化仍逐轮读回状态。闭合及非闭合网格的针对性检查通过。

**ML01 — `src/vertex_lab/model/mpm_lite.py` / C01：** 检查生产调用并删除不再使用的网格、材料和重力临时参数项；保留对外接口。

**ML02 — `src/vertex_lab/model/mpm_lite.py` / C02：** 删除仅转发的 _step，图捕获与普通步进直接调用接触求解对象；保留入口检查。

**MK02 — `src/vertex_lab/model/mpm_kernels.py` / C02：** 六个转移与松弛核改为 MPMLite 成员核；使用自动导出直接绑定真实对象，删除手写核工厂和调用端参数清单。各核变体已重建。

**MK03 — `src/vertex_lab/model/mpm_kernels.py` / C03：** 六个核使用 TileLang 原生张量及 TVM 标量声明；对应运行时成员已在 MPMLite 显式标注。

**MK04 — `src/vertex_lab/model/mpm_kernels.py` / C04：** 核参数直接绑定 MPMLite 及其 settings、接触嵌入的真实成员；本文件中的张量声明仅供 AOT 表达式使用，不创建运行时状态副本。

**MK05 — `src/vertex_lab/model/mpm_kernels.py` / C05：** 粒子读取和写回共用 MpmTransferKernel 的位置到网格坐标计算；直接读取已有粒子及网格配置，两个核均已生成 IR。

**MK06 — `src/vertex_lab/model/mpm_kernels.py` / C06：** 粒子定位不再传入已有位置和间距；六个核由生成绑定直接读取 MPMLite 成员，余下参数为局部索引、临时数组及编译变体。

**MK07 — `src/vertex_lab/model/mpm_kernels.py` / C07：** 核对文件内无字符串操作分派、动态属性或参数名查表；自动导出由构建工具完成。

**MK08 — `src/vertex_lab/model/mpm_kernels.py` / C08：** 共享粒子定位计算并合并六处导出声明，清除多余成员括号；设备计算与运行时管理依赖方向不同，保留文件边界。

**MK09 — `src/vertex_lab/model/mpm_kernels.py` / C09：** 核中仅保留局部坐标、插值和矩阵工作区；没有额外设备分配、CPU 往返或为绑定而进行的数据拷贝。

**MK10 — `src/vertex_lab/model/mpm_kernels.py` / C10：** 松弛、网格及粒子核的 AOT 产物和生成绑定已核对；粒子转移修改后的五个变体均重建成功。未运行全场景仿真。

**ML03 — `src/vertex_lab/model/mpm_lite.py` / C03：** MPMLite 的粒子、网格、核绑定、接触和运行状态均在真实类中声明类型；显式初始化 device_run。

**ML04 — `src/vertex_lab/model/mpm_lite.py` / C04：** 粒子初始化和报告直接绑定真实 MPMLite 成员，删除临时参数字典、两套手工展开及非沙材料空缓冲；三个 AOT 变体已重建。

**ML05 — `src/vertex_lab/model/mpm_lite.py` / C05：** 删除访问子类未声明成员的材料基类；材料数据由粒子对象按实际材料类型初始化，沙材料保留有意义的固体材料继承。

**ML06 — `src/vertex_lab/model/mpm_lite.py` / C06：** 粒子初始化、报告、材料和网格操作均由生成绑定直接读取所属对象；删去手写参数清单。材料和粒子各三个 AOT 变体已重建。

**ML07 — `src/vertex_lab/model/mpm_lite.py` / C07：** device_run 改为显式声明与访问；内部没有 getattr、字符串操作分派或按名称展开参数，snapshot 字段名属于外部导出格式。

**ML08 — `src/vertex_lab/model/mpm_lite.py` / C08：** 材料参数验证直接读取声明字段，删除 asdict 临时转换；设备核与粒子生命周期分离以避免构建期和运行期相互耦合。

**ML09 — `src/vertex_lab/model/mpm_lite.py` / C09：** 默认零速度直接作为自有缓冲，删除重复克隆；输入拷贝用于持有独立状态，CPU 状态读取限于初始化检查和显式检查或导出。

**ML10 — `src/vertex_lab/model/mpm_lite.py` / C10：** 更新生成导出的 model.mpm 绑定名称；粒子及材料核已重建，固体、液体、沙材料的初始化和状态导出均通过针对性核对。

**MP01 — `src/vertex_lab/model/mpm_preparation.py` / C01：** 核对网格、状态、表面、材料及粒子入口；删除生成阶段中无作用的字符串字典与 split。

**MP02 — `src/vertex_lab/model/mpm_preparation.py` / C02：** 六个网格阶段及状态核已改为真实数据所有者的成员核，移除 grid 和 state 的 program/main 与字符串分派；八个相关 AOT 变体重建成功。

**MP03 — `src/vertex_lab/model/mpm_preparation.py` / C03：** 各核使用原生 TileLang 张量与 TVM 标量声明，继承 MpmBSR、MpmSurface 或 MPMLite 的已声明成员；状态数据通过真实所有者结构绑定。

**MP04 — `src/vertex_lab/model/mpm_preparation.py` / C04：** 设备核直接读取 MpmGrid、粒子、求解器、world 和接触批次的现有成员；声明期对象只描述对应缓冲，不创建在线副本。

**MP05 — `src/vertex_lab/model/mpm_preparation.py` / C05：** 网格标记和压缩核复用 MpmGridMass 的真实网格质量与所有者声明；表面检查及细分复用 SurfaceKernels，按阶段声明各自需要的数据。

**MP06 — `src/vertex_lab/model/mpm_preparation.py` / C06：** 网格坐标和边界计算改为共享成员宏，直接读取网格尺寸与边界；调用方及六个相关 AOT 变体已核对。通用三角边计算仍作为跨所有者的纯数学宏。

**MP07 — `src/vertex_lab/model/mpm_preparation.py` / C07：** 网格阶段显式调用各成员核；本文件无字符串模式分派、getattr/setattr 或按名称拆包。

**MP08 — `src/vertex_lab/model/mpm_preparation.py` / C08：** 复用网格坐标、粒子和表面计算，合并自动导出及重复导入；按核保留不同的原生状态声明以避免绑定无用缓冲。替换后此文件较旧 commit 仍增行，需在后续调用方清理时继续核对整体代码量。

**MP09 — `src/vertex_lab/model/mpm_preparation.py` / C09：** 粒子初始化不再声明报告专用矩阵；报告和状态变体仅绑定自身使用的字段。该文件无在线 CPU 往返或重复设备分配。

**MP10 — `src/vertex_lab/model/mpm_preparation.py` / C10：** 网格、状态、表面、材料和粒子核的生成绑定及类型存根已核对；旧 grid 分派不再导出，变更过的 AOT 变体已重建。未运行全场景仿真。

**MS01 — `src/vertex_lab/model/mpm_solver.py` / C01：** 核对生产调用及生成绑定，删除 46 个无引用的旧属性转发；保留仍由生成接口使用的项目待后续条目处理。

**MS02 — `src/vertex_lab/model/mpm_solver.py` / C02：** 把局部 solve_and_finish 闭包改成真实求解所有者的方法；该方法完成求解及域处理两项工作，不是单纯改名转发。

**MS03 — `src/vertex_lab/model/mpm_solver.py` / C03：** 逐类核对实际实例成员，并为 MpmDeviceRun.mpm 和 PCG 回调补齐明确类型。

**MS04 — `src/vertex_lab/model/mpm_solver.py` / C04：** MpmBSR 直接继承 Assembly，删除 indices、retire、refresh 转发；网格、PCG、嵌入和状态分别由实际对象持有。Assembly 自身的通用缓存将在其文件审查。

**MS05 — `src/vertex_lab/model/mpm_solver.py` / C05：** MpmBSR 直接继承真实 Assembly，共用装配数据、历史、接触更新和生命周期；MpmDeviceRun 继承通用设备运行框架。

**MS06 — `src/vertex_lab/model/mpm_solver.py` / C06：** PCG 核改为绑定 PCG 的矩阵与工作区，删除普通及 MPM 调用端两份手工参数表；6D 与 ABD 核已重建并验证绑定，数值算法未改。

**MS07 — `src/vertex_lab/model/mpm_solver.py` / C07：** 装配缓冲直接写入 AssemblyData，删除本文件中的字符串键装包、取值和 storage 注册；保留公开结果中的 completed 字段。单帧构造和步进仅在预加载 TileLang 条件下通过，默认导入存在 TVM 重复注册。

**MS08 — `src/vertex_lab/model/mpm_solver.py` / C08：** 删除 72 个属性转发、两份 PCG 手工参数表和装配临时字典；运行时生命周期与编译期网格核保持分离以避免引入 TileLang 运行时耦合。文件较旧 commit 减少约 72 行。

**MS09 — `src/vertex_lab/model/mpm_solver.py` / C09：** 删除重复的张量清单及字符串 storage 注册，快照直接遍历实际对象；针对性检查覆盖网格、装配、矩阵和工作区，并完成一帧。

**MS10 — `src/vertex_lab/model/mpm_solver.py` / C10：** 核对生成绑定与调用方；加载器在已安装 TileLang 时复用哈希一致的原运行时，避免重复注册，不匹配时明确报错。默认导入顺序下的 MPM 单帧通过；未跑全场景。

**MD04 — `src/vertex_lab/model/mpm_data.py` / C04：** 删除网格中已迁回 world、嵌入和粒子实际所有者的 6 个成员，以及表面数据无引用的 counts；不再保存重复引用。

**MD05 — `src/vertex_lab/model/mpm_data.py` / C05：** 网格求解状态和模型表面细分状态生命周期与含义不同；同名键缓冲不属于共享所有者，不引入无实际意义的基类。

**MD06 — `src/vertex_lab/model/mpm_data.py` / C06：** 纯数据类，没有方法参数或手工调用绑定。

**MD07 — `src/vertex_lab/model/mpm_data.py` / C07：** 全部字段静态声明，无字符串分派、动态字段访问或转发。

**MD08 — `src/vertex_lab/model/mpm_data.py` / C08：** 删除过期重复字段后文件为 39 行，较旧 commit 的 83 行减少 44 行；纯数据定义供运行时和 AOT 共用，独立放置避免引入编译器依赖。

**MD09 — `src/vertex_lab/model/mpm_data.py` / C09：** 数据类不执行分配、拷贝或设备往返；仅持有对应网格与表面状态。

**MD10 — `src/vertex_lab/model/mpm_data.py` / C10：** 核对 29 个 MPM AOT 声明及现有产物绑定字段，删除字段未改变 ABI；本项未运行全场景测试。

**MPR01 — `src/vertex_lab/model/preparation.py` / C01：** 核对生产、示例和测试引用；sum_value 虽在 src 内无调用，但被现有示例使用，予以保留。

**MPR02 — `src/vertex_lab/model/preparation.py` / C02：** 关节初始化、接触面积、板弯曲及刚体设备点计算收归实际所有者；保留接收独立输入的通用数组操作。刚体设备点针对性检查通过。

**MPR03 — `src/vertex_lab/model/preparation.py` / C03：** MeshGeometry 的输入和结果均已显式标注为实际数组类型；无自制 TensorSpec 或动态成员。

**MPR04 — `src/vertex_lab/model/preparation.py` / C04：** 删除边构建和四面体边界中仅供展开的参数元组，阶段直接使用真实局部缓冲；四面体边界针对性检查通过。

**MPR05 — `src/vertex_lab/model/preparation.py` / C05：** ModelData 直接继承 MeshGeometry，共用三角面、四面体和边数据；通用数组计算不依赖模型状态，不引入额外基类。

**MPR06 — `src/vertex_lab/model/preparation.py` / C06：** 索引、边构建、四面体边界和地面变体仅传递实际使用的缓冲，删除占位 GPU 分配；相关 AOT 变体已重建。

**MPR07 — `src/vertex_lab/model/preparation.py` / C07：** 转换与 gather 使用静态类型绑定，移除字符串 kernel 分派；类型分支直接调用生成接口。

**MPR08 — `src/vertex_lab/model/preparation.py` / C08：** 逐项核对数组、几何及网格初始化；三角边键由普通网格和 MPM 表面共用，重复实现已删除。GPU 工具与模型准备目前存在双向引用，强行合并会增加耦合，暂保持边界。

**MPR09 — `src/vertex_lab/model/preparation.py` / C09：** 无三角面时不再分配边键及分组元数据；等价 dtype 直接复用原 Tensor。几何准备中的计数读取发生在初始化，未引入逐 outer 的 CPU 往返。

**MPR10 — `src/vertex_lab/model/preparation.py` / C10：** 边、索引、四面体边界与地面相关 9 个 AOT 变体已按当前签名重建；调用方与生成接口一致，定向 GPU 检查通过。

**MPK01 — `src/vertex_lab/model/preparation_kernels.py` / C01：** 逐一搜索本文件的 43 个 kernel 导出及 SurfaceEdgeKernel，均可在 src 找到用途；四面体、6D/ABD 与 MPM 相关功能均保留。

**MPK02 — `src/vertex_lab/model/preparation_kernels.py` / C02：** 已移除全部 program→main 工厂；刚体与关节初始化绑定其已有状态，网格参考量、弯曲和接触面积绑定对应 ModelData。剩余独立核处理临时排序、筛选、拓扑与外部输入，不引入临时转发对象。

**MPK03 — `src/vertex_lab/model/preparation_kernels.py` / C03：** 全部核使用 TileLang 原生 Tensor、handle 和 match_buffer 声明；模型相关字段继承真实数据类的静态声明，无自定义 TensorSpec 或字段元数据。

**MPK04 — `src/vertex_lab/model/preparation_kernels.py` / C04：** 核的符号张量由真实几何或模型数据类型声明；运行时直接绑定既有 owner，独立临时数组保留原作用域，无 state/arguments 中转拷贝。

**MPK05 — `src/vertex_lab/model/preparation_kernels.py` / C05：** 网格参考、连通分量、接触面积及弯曲核继承实际 MeshGeometry／ModelData；表面边键使用 SurfaceTopology。其余处理局部数组的核未引入无意义的基类。

**MPK06 — `src/vertex_lab/model/preparation_kernels.py` / C06：** 删除局部参数包及占位参数，关节、刚体与模型已有字段直接绑定；单次使用的三角边键宏改为所属成员计算，重编译结果未变。

**MPK07 — `src/vertex_lab/model/preparation_kernels.py` / C07：** 核内没有字符串操作分派、动态属性访问或参数名查表；dtype 字符串仅作为 TileLang 原生类型与构建期变体。

**MPK08 — `src/vertex_lab/model/preparation_kernels.py` / C08：** 三角边键由网格和 MPM 共用；类型变体共用单份核实现，成员标记拆成职责明确的阶段。形状参数上传后由多边形准备直接复用，删除重复 pack_shapes 与重复校验。网格、刚体和独立数组核依赖不同，未强行合并文件。

**MPK09 — `src/vertex_lab/model/preparation_kernels.py` / C09：** 表面掩码不再分配 DAT 占位缓冲；索引、四面体边界、地面与形状路由去除无用 GPU 输入。模型准备复用已上传的形状数组，未增加在线 CPU 往返。

**MPK10 — `src/vertex_lab/model/preparation_kernels.py` / C10：** 已重建或核对本轮受影响的所有核及关节、刚体变体；manifest 与现有声明精确一致，无缺项或旧条目，生成绑定使用真实 owner 字段。

**MPRIM01 — `src/vertex_lab/model/primitive.py` / C01：** 核对解析形状、凸体及所有模型准备调用；保留公开几何查询和四面体／夹爪生产功能，无旧 DAT 或重复生产链路。

**MPRIM02 — `src/vertex_lab/model/primitive.py` / C02：** 形状采样数归各形状；刚体几何准备归 BodyModel；形状、多边形与路由归 Model；世界打包归 World。删除原自由函数和转发调用，局部输入继续作为参数。

**MPRIM03 — `src/vertex_lab/model/primitive.py` / C03：** 形状字段均使用静态类型声明；移除 field 默认工厂，默认姿态在初始化时独立创建并核对不共享状态。

**MPRIM04 — `src/vertex_lab/model/primitive.py` / C04：** 形状自身持有尺寸与变换；缩放直接更新并验证原对象，异常时恢复，删除只用于转发验证的临时 Primitive。构造时复制外部数组以保证所有权。

**MPRIM05 — `src/vertex_lab/model/primitive.py` / C05：** 解析 primitive 持有尺寸和刚体变换，凸体持有顶点与面；没有共同存储可安全抽成父类，保持独立对象并提供同名形状操作。

**MPRIM06 — `src/vertex_lab/model/primitive.py` / C06：** 形状方法直接使用自身数据；构造器显式声明 translation 和 rotation，删除 **transform 动态参数转发。

**MPRIM07 — `src/vertex_lab/model/primitive.py` / C07：** 内部形状分支改用 PrimitiveKind 枚举并消除 getattr；外部模型读写仍使用 sphere、box、capsule、cylinder 文本。

**MPRIM08 — `src/vertex_lab/model/primitive.py` / C08：** 形状支持、变换和校验各有独立数学职责；已合并重复形状打包与校验，解析形状和凸多面体的数据布局不同，不引入空泛公共基类。

**MPRIM09 — `src/vertex_lab/model/primitive.py` / C09：** 默认姿态直接以 FP32 创建，删除默认值的多余转换与拷贝；形状参数按实际对象独立拥有，不在迭代路径增加 CPU/GPU 往返。

**MPRIM10 — `src/vertex_lab/model/primitive.py` / C10：** 该文件无 AOT 核声明；形状打包仍输出原有整数编码，box 多边形准备及文本序列化定向核对通过，调用方同步使用枚举和对象方法。

**MTS01 — `src/vertex_lab/model/trial_search.py` / C01：** 软体／混合及纯刚体线搜索均由 DualStateLocalPCG 选择并用于生产；保留 G1、FEM 和 ABD 的实际路径。

**MTS02 — `src/vertex_lab/model/trial_search.py` / C02：** 线搜索持有真实 DualStateLocalPCG 所有者；准备和刚体校验成员直接从该所有者取数据，删除重复 owner 传参。

**robot.py 重审：** 原 MROB 标记撤销；上次仅核对运行和局部状态，未完成逐项结构审查。

**MROB01 — `src/vertex_lab/model/robot.py` / C01：** 生产入口为 URDF 加载和模型生成；未发现旧求解路径或兼容分支，保留固定链合并及无碰撞 link。

**MROB02 — `src/vertex_lab/model/robot.py` / C02：** 关节坐标生成子链变换由拥有轴、类型和坐标的 JointSpec 直接完成；URDF 读取是实际入口，纯向量及矩阵辅助函数不依赖对象状态。

**MROB03 — `src/vertex_lab/model/robot.py` / C03：** 本文件负责 URDF 模型读取，不含 TileLang 核内张量或 IR 声明；RobotModel 和 JointSpec 的数据成员均有实际类型。

**MROB04 — `src/vertex_lab/model/robot.py` / C04：** 关节数据由 JointSpec 持有；URDF 树、世界变换及质量中心是构建时各自的数据，body_R/body_t 保存关节坐标计算所需的双精度结果，不是调用参数包装。

**MROB05 — `src/vertex_lab/model/robot.py` / C05：** JointSpec 记录 URDF 关节，RobotModel 持有构建结果，两者没有相同的状态或行为需要共同父类。

**MROB06 — `src/vertex_lab/model/robot.py` / C06：** JointSpec.transform 从自身读取关节状态，仅接收外部父链变换；模型转换直接读取 RobotModel，未使用参数包或字段转发表。

**MROB07 — `src/vertex_lab/model/robot.py` / C07：** 内部关节逻辑使用 JointKind；保留 URDF XML 标签、外部资源路径和惯量字段名作为文件格式协议。




**MROB07 补充 — `src/vertex_lab/model/robot.py`：** URDF 子节点直接遍历；可选 XML 属性及关节坐标使用明确索引和存在性判断，本文件不再调用 `.find` 或 `.get`。

**MROB08 — `src/vertex_lab/model/robot.py` / C08：** 改用 yourdfpy 读取 URDF 的关节、惯量和几何，删除手写 XML 节点、属性及坐标解析；保留固定链合并及模型构建。

**MROB09 — `src/vertex_lab/model/robot.py` / C09：** yourdfpy 禁用场景图和网格载入，碰撞网格仅由现有模型路径构建；初始化不增加仿真阶段 CPU/GPU 往返。

**MROB10 — `src/vertex_lab/model/robot.py` / C10：** 本文件没有 AOT 内核；`robot` 可选依赖已声明 yourdfpy，Franka 的 10 个刚体、9 个关节及模型数据与替换前一致。

**MTS03 — `src/vertex_lab/model/trial_search.py` / C03：** 搜索自身成员已声明实际类型；核输入使用真实 PCG、接触、地面及刚体/关节对象的原生 Tensor 声明，无手工字段转发表。

**MTS04 — `src/vertex_lab/model/trial_search.py` / C04：** 删除 20 余个仅用于绑定的张量别名；核直接引用 PCG、地面、接触、刚体及关节所有者。无关节时专用变体不再构造空张量，剩余两个标量是核所需的初始时间步和位置偏移。

**MTS05 — `src/vertex_lab/model/trial_search.py` / C05：** 线搜索实际所有者被两类核声明复用；刚体、PCG、接触和地面数据由现有实体组合持有，没有新建仅为转发的运行时父类。

**MTS06 — `src/vertex_lab/model/trial_search.py` / C06：** 核通过真实 owner 自动绑定，不再手动展开或复制 PCG、接触、地面、刚体及关节输入；零关节变体无需占位参数。

**MTS07 — `src/vertex_lab/model/trial_search.py` / C07：** 关节和刚体模式分别使用 JointKind、BodyMode；不使用动态字段访问、operation、find 或 get。dtype 和追踪名称仅传给运行库。

**MTS08 — `src/vertex_lab/model/trial_search.py` / C08：** 删除搜索输入转发字段与核内两组临时参数容器，点方向作为所属核对象方法；两份线搜索源码合计比本次改造前减少 44 行。

**MTS09 — `src/vertex_lab/model/trial_search.py` / C09：** 取消无关节时五个空占位张量；work 的每个元素在归约前由 terms 核覆写，使用未初始化分配，避免额外清零。

**MTS10 — `src/vertex_lab/model/trial_search.py` / C10：** 增量重建全部四个 terms 变体；现有 manifest 只保留 terms 和 finish。刚柔混合两种接触定向测试、ABD 有/无关节各一帧通过。

**SINIT — `src/vertex_lab/solver/__init__.py` / C01–C10：** 文件仅含包文档，无实现、数据、调用、资源或 AOT 导出；各项不适用。

**SBA01 — `src/vertex_lab/solver/block_acceptance.py` / C01：** 唯一入口 solve_joint_block 由关节 DAT 调用；内部宏均由该入口使用，符合 ABD 关节块合同。

**SBA-MERGE — `src/vertex_lab/solver/block_acceptance.py`：** 合并至 `contact/joint_dat.py` 的 Propagate，原文件删除；nq=2、9 的传播 IR 与合并前逐字一致。合并后的文件仍须逐项核对。

**JD01 — `src/vertex_lab/contact/joint_dat.py` / C01：** 传播与验收由关节 DAT 生产调度直接调用；合并的局部单纯形与所有辅助宏均有生产调用。

**JD02 — `src/vertex_lab/contact/joint_dat.py` / C02：** 局部单纯形与行生成分别归 Propagate 和 JointIteration；行生成不再重复传递同一对象。两个 affine 行生成核及 nq=2、9 传播核的 IR 与重构前逐字一致。

**JD03 — `src/vertex_lab/contact/joint_dat.py` / C03：** 传播共同缓冲在真实共同基类中以原生 Tensor/Var 声明；已重建 186 个变体，nq=2、9 的计算体与原版一致，仅传播核参数顺序改变。

**JD04 — `src/vertex_lab/contact/joint_dat.py` / C04：** 所有持久行、基和双缓冲均绑定现有关节块；核内共享数组仅用于当前局部求解，不复制持久状态作为转发对象。

**JD05 — `src/vertex_lab/contact/joint_dat.py` / C05：** JointRows 统一三个局部行 Tensor 声明和行生成；JointPropagation 统一传播双缓冲及任务数。传播 IR 未变，两种行生成核已同步重建。

**JD06 — `src/vertex_lab/contact/joint_dat.py` / C06：** 核方法直接访问其 owner；剩余参数为线程索引、编译期维度及核内共享缓存。行数传局部已加载值，避免重复 GPU 读取；TileLang 宏对象参数是调用要求。

**JD07 — `src/vertex_lab/contact/joint_dat.py` / C07：** 无 operation 字符串分派、动态字段访问、find/get 或动态命名属性；变体由数值维度和布尔配置选择。

**JD08 — `src/vertex_lab/contact/joint_dat.py` / C08：** 合并局部求解文件；Local、双缓冲分别由实际共同所有者声明一次，行生成与传播共享；传播 IR 未改变，行生成核已重建。

**JD09 — `src/vertex_lab/contact/joint_dat.py` / C09：** 基矩阵及局部向量驻留核内共享存储；跨轮缓冲由关节块持有，单块无后续传播时不保存基。无新增 CPU 回读或全局同步。

**JD10 — `src/vertex_lab/contact/joint_dat.py` / C10：** 重建 186 个传播与完成变体及两个行生成核；代表性传播计算体保持一致，ABD 关节和地面接触一帧图运行成功。

**SC01 — `src/vertex_lab/solver/convergence.py` / C01：** 三个入口分别由生产 outer 完成阶段与显式收敛门控使用，未发现旧求解分支；保留现有外层状态契约。

**SC02 — `src/vertex_lab/solver/convergence.py` / C02：** 三个外层核均为真实所有者成员导出；删除 outer_finish 工厂、CompletionInputs 和手工参数展开，接触完成逻辑由 ContactSlots 成员复用。重建 20 个相关 AOT 变体，软体与刚柔混合各执行一帧通过。

**SC02 继续 — `src/vertex_lab/solver/convergence.py`：** outer_metrics 改为从 PCG、状态、接触、地面及关节所属对象自动绑定，去掉手工展开和无关节占位；6 个 AOT 变体构建完成，软体、ABD 有/无关节各一帧通过。

**SC03 — `src/vertex_lab/solver/convergence.py` / C03：** 状态、接触历史和地面记录的共用 Tensor 声明移至各自原生数据类型，补齐相关所属成员类型；常见软体、刚体、关节变体已完成 TileLang 展开检查。

**SC04 — `src/vertex_lab/solver/convergence.py` / C04：** 三个核直接绑定 OuterGate、DualStateLocalPCG、RuntimeBatch 持有的状态、地面及接触历史；删除仅供转发的 CompletionInputs，局部别名仅用于编译期访问，不分配或复制 GPU 状态。

**SC05 — `src/vertex_lab/solver/convergence.py` / C05：** 地面数据类型复用 PlaneHistory 的真实继承；接触状态声明统一由 ContactHistory 提供，接触完成逻辑在 ContactSlots 所有者内复用。

**SC06 — `src/vertex_lab/solver/convergence.py` / C06：** 完成阶段和收敛门控通过真实状态对象绑定，地面完成宏归入状态类并复用其已有数据；地面和姿态属于独立对象，局部顶点和归约参数为实际计算输入。软体和刚体变体完成 IR 展开检查。

**SC07 — `src/vertex_lab/solver/convergence.py` / C07：** 无 getattr/setattr、字符串分派或映射 .get/.find；字符串仅用于 TileLang 类型和动态尺寸声明。

**SC08 — `src/vertex_lab/solver/convergence.py` / C08：** 删除重复的接触力投影，复用生产接触响应；5,000 组 FP32 随机输入结果一致。外层门控运行时与核构建职责不同，保持两个文件。

**SC09 — `src/vertex_lab/solver/convergence.py` / C09：** 完成阶段直接读写现有状态，保持原有共享缓冲；接触投影原地复用滑移临时量，不增加全局分配、数据搬运或同步。

**SC10 — `src/vertex_lab/solver/convergence.py` / C10：** 重建完成核、收敛度量核和原顶点完成核的全部关联 AOT 变体，生成绑定与类型声明；软体/刚柔两种图执行及顶点完成调用通过。

**SD01 — `src/vertex_lab/solver/data.py` / C01：** 删除无生产读取的 SolverVectors 及其 PCG 初始化，删除无调用的 named_values 字符串映射；其余类型均有生产调用。

**SD02 — `src/vertex_lab/solver/data.py` / C02：** 原生声明与按 world 取视图均为实际数据类型成员；无 program/main 工厂及模块级状态转发函数。

**SD03 — `src/vertex_lab/solver/data.py` / C03：** 求解器与录制状态明确声明 Tensor / Buffer 或标量类型，移除 Any；内核数据使用所属类型的原生 T.Tensor 声明。

**SD04 进行中 — `src/vertex_lab/solver/data.py` / C04：** 已将积分、软体及几何包装合并到单个 IntegrationState，删除逐字段复制和 GeometryBuffers；重建 20 个相关变体，软体/刚柔单帧通过。PCG 工作区及录制数据仍须继续核对，C04 保持 TODO。

**SD04 继续 — `src/vertex_lab/solver/data.py` / C04：** 删除 IntegrationState.world 及其临时逐字段切片；预测直接访问统一状态。相关 AOT 已重建，刚柔单帧通过；工作区和录制所有权尚未完成，C04 仍为 TODO。

**SD04 继续 — `src/vertex_lab/solver/data.py` / C04：** 录制结果直接保留 RunRecording，删除 vars(record) 与录制输入字典；PCG 软体输出仅保留 soft_result，删除工作区重复 view。两种刚柔配置单帧录制通过，C04 中其余工作区视图仍待处理。录制调用方需使用成员访问；遵照只改 src 的要求未修改 examples/tests。

**SD04 继续 — `src/vertex_lab/solver/data.py` / C04：** PCG 历史向量及诊断直接归 PCG 持有，删除 PcgWorkspace 对应的重复视图；MPM 编译绑定同步改为同一所有者。相关变体重建完成，软体/刚柔单帧通过。solution、residual 和 soft 的所有权仍待处理，C04 保持 TODO。

**SD04 — `src/vertex_lab/solver/data.py` / C04：** 合并积分/软体/几何状态，录制结果由类型化对象持有；PCG 历史、诊断与软体输出直接使用所有者，移除多余展平视图。求解结果与几何位移在普通场景共享原缓冲，在 MPM 中为真实独立网格缓冲；相关变体已重建并完成单帧检查。

**SD05 — `src/vertex_lab/solver/data.py` / C05：** IntegrationState 继承实际共用的 SoftState 与 WorldBuffers；BSR 矩阵、PCG 工作区及录制结果职责不同，无需强行合并。

**SD06 — `src/vertex_lab/solver/data.py` / C06：** 删除 named_values 和临时 world 包装；其余 native 类方法只接受创建新对象必需的形状与可选数据，现有状态通过成员绑定。

**SD07 — `src/vertex_lab/solver/data.py` / C07：** 无字符串分派、动态属性访问或 .get/.find；字符串仅为原生 Tensor 数据类型。

**SD08 — `src/vertex_lab/solver/data.py` / C08：** 删除无用类型和映射，合并软体与积分共同字段；该文件集中声明求解器状态，与内核实现分离可避免引入运行时编译依赖。

**SD09 — `src/vertex_lab/solver/data.py` / C09：** 删除求解结果和残差的运行时展平视图，复用原缓冲；内核内形状转换为编译期视图，无新增 GPU 分配、同步或 CPU 往返。

**SD10 — `src/vertex_lab/solver/data.py` / C10：** 已重建 PCG、线搜索、完成核、预测及 MPM 受影响 AOT 变体，生成绑定已移除旧字段；软体和刚柔图执行与录制单帧通过，未运行全套测试。

**DS01 — `src/vertex_lab/solver/dual_state.py` / C01：** 核对软体、单块混合与并行混合状态转换均为生产调用；删除无用 soft_n 和 mode 别名。

**DS02 — `src/vertex_lab/solver/dual_state.py` / C02：** 状态逐点更新归入 TransitionState 成员并由三条生产调度复用；修正刚体原生存储缺少曲率/表面点声明，三种调度均完成 IR 展开。

**DS03 — `src/vertex_lab/solver/dual_state.py` / C03：** 转换状态与其实际使用的原生 T.Tensor、Var 均显式声明类型；三类调度代表变体 IR 展开通过。

**DS04 — `src/vertex_lab/solver/dual_state.py` / C04：** 删除 TransitionCompletion、TransitionBodyBatch、TransitionPlane 和 TransitionComplete；软体、刚体表面及 DAT 均直接使用 RuntimeBatch.integration，去掉 soft_state 别名和重复缓冲声明。相关代表变体已展开；完整 AOT 重建在 C10 核对。

**DS05 — `src/vertex_lab/solver/dual_state.py` / C05：** 转换状态复用 IntegrationState，软体/混合调度共享真实 DualStateLocalPCG 成员；刚体表面与刚体状态沿用各自有实际语义的父类。

**DS06 — `src/vertex_lab/solver/dual_state.py` / C06：** 逐点更新直接从状态成员构造编译期布局视图，删除三处重复转发；其余输入是调度模式、地面数量及局部索引。代表变体已展开。

**DS07 — `src/vertex_lab/solver/dual_state.py` / C07：** 无字符串分派、动态属性访问或 .get/.find；模式采用枚举，字符串仅用于原生 Tensor 类型和尺寸。

**DS08 — `src/vertex_lab/solver/dual_state.py` / C08：** 三种调度复用同一逐点状态更新；软体/刚体状态实现分层独立，合并到模型文件会引入反向依赖。

**DS09 — `src/vertex_lab/solver/dual_state.py` / C09：** 沿用原有局部变量及同步，状态统一绑定现有 GPU 缓冲；布局视图仅在编译期构造，无新增分配、搬运或 CPU/GPU 同步。

**DS10 — `src/vertex_lab/solver/dual_state.py` / C10：** 相关转换、接触、关节 DAT 及表面核变体均已重建，绑定不再引用 soft_state 或旧包装；6D 与 ABD 关节单帧图执行通过。

**DSL01 待解决 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C01：** 生产求解显式拒绝四面体；`assembly/preparation.py` 同样拒绝，且当前 BSR 材料装配只处理三角片和弯曲边。上一提交已有 PCG 拒绝路径；不能只删除检查，C01 保持 TODO。

**DSL01 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C01：** 已核对生产入口、软刚体调度、关节 DAT 与线搜索均有实际调用，删除只在初始化使用的冗余成员；没有恢复已废弃 VBD 或旧 DAT。四面体 BSR 不支持是既有独立缺口，见前述待解决记录，未删除模型数据也未将拒绝伪装为支持。

**DSL02 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C02：** 安装及重建流程归 Simulation，接触对判断归 World，删除模块级包装；软体单帧图执行通过。现有 src 外部旧导入需改用 Simulation.install_pcg，未修改 examples/tests。

**DSL03 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C03：** 显式声明双状态、各阶段调用及可选门控的真实类型；AST 核对 self 成员无未声明字段，原生缓冲由实际数据类型声明。

**DSL04 进行中 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C04：** 删除 q 和 complete 的重复成员，通过 batch 的真实状态及地面所有者直接访问；删除只用于转发的 native_plane，相关 affine DAT 变体重建并完成 ABD 关节单帧检查。刚体与 trial/anchor 引用仍待清理，C04 保持 TODO。

**DSL04 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C04：** 删除 q、complete、trial、anchor、bodies、mesh_contacts 的重复成员及捕获状态字典；数据直接由 RuntimeBatch、积分状态和真实对象持有。核对采集覆盖 DAT 所有张量，6D/ABD 关节和线搜索单帧通过。

**DSL05 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C05：** 合并 native_body/native_state 的重复构造逻辑为同一类模板；按真实可选刚体、关节、DAT 和地面数据生成，无重复中转类。

**DSL06 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C06：** 顶点与接触初始化从真实所有者直接读取状态，去除重复参数；DAT 调度改为明确的 accept/advance 成员流程，删除 partial 转发；6D 和 ABD 关节单帧通过。

**DSL07 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C07：** 删除 getattr、hasattr、vars 及动态缓存登记；状态切换使用枚举，字符串仅保留 GPU trace 标签。

**DSL08 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C08：** 合并重复 native 构造并删除安装/重建转发和接触对包装；与 TileLang 转换核保持文件分离，避免运行时引入编译依赖。

**DSL09 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C09：** trial/anchor 仍各分配一次，直接归积分状态；删除捕获中重复登记与额外对象视图，DAT 缓冲通过真实对象图覆盖，未新增 GPU 计算、同步或数据往返。

**DSL10 — `src/vertex_lab/solver/dual_state_local_pcg.py` / C10：** 受影响双状态、刚体、线搜索、关节 DAT 和顶点完成 AOT 变体与绑定已更新；软体、6D、ABD 关节图执行定向检查通过。四面体 BSR 既有限制单独记录。

**SI01 — `src/vertex_lab/solver/integration.py` / C01：** 健康检查被生产批次完成阶段调用；已删除的逐轴预测由状态成员承担，无旧求解路径。

**SI02 — `src/vertex_lab/solver/integration.py` / C02：** 健康检查改为 RuntimeBatch 成员核，删除 program/main 工厂与手工绑定；TileLang IR 展开通过。

**SI03 — `src/vertex_lab/solver/integration.py` / C03：** 使用 IntegrationState 的实际 Tensor 成员和原生 T.Tensor，HealthKernel 继承已声明 integration 的 RuntimeBatch。

**SI04 — `src/vertex_lab/solver/integration.py` / C04：** 直接读取 batch.integration 的位置、速度及状态，无临时运行时记录或重复状态引用。

**SI05 — `src/vertex_lab/solver/integration.py` / C05：** 健康检查继承真实 RuntimeBatch；无其余同类数据或行为需要额外基类。

**SI06 — `src/vertex_lab/solver/integration.py` / C06：** 调用方直接绑定批次，移除字符串 kernel 查询和三项手工参数清单；tile 是编译配置。

**SI07 — `src/vertex_lab/solver/integration.py` / C07：** 无字符串分派、动态成员或 .get/.find；字符串仅用于原生尺寸和数据类型。

**SI08 — `src/vertex_lab/solver/integration.py` / C08：** 健康检查合并到同层的 vertex_kernels，删除单核源文件；不引入新的依赖方向。

**SI09 — `src/vertex_lab/solver/integration.py` / C09：** 原地检查已有积分缓冲，无新分配、同步或 CPU/GPU 往返。

**SI10 — `src/vertex_lab/solver/integration.py` / C10：** 健康核已按合并后路径重建 AOT，旧路径已移除；软体图执行单帧通过。

**SL01 — `src/vertex_lab/solver/line_search.py` / C01：** 接受判据由软体与刚体生产线搜索共同调用，无旧路径。

**SL06 — `src/vertex_lab/solver/line_search.py` / C06：** 所有参数都是不同接触的局部数值，不能由固定所有者获取。

**SL07 — `src/vertex_lab/solver/line_search.py` / C07：** 无字符串分派或动态字段。

**SL08 — `src/vertex_lab/solver/line_search.py` / C08：** 软体和刚体共享纯数值判据，独立模块避免相互依赖。

**SL09 — `src/vertex_lab/solver/line_search.py` / C09：** 纯标量计算，无存储分配与同步。

**SL10 — `src/vertex_lab/solver/line_search.py` / C10：** 两条调用路径的 AOT 已在前序构建更新。

**SOG01 — `src/vertex_lab/solver/outer_gate.py` / C01：** 外层门控仅在设置容差时从生产 Simulation 调用，捕获与非捕获分别执行同一门控逻辑；未发现旧求解路径。

**SOG02 — `src/vertex_lab/solver/outer_gate.py` / C02：** 删除只转发控制核的 control 方法，调度直接调用已绑定核；条件图回调仅适配句柄。

**SOG03 — `src/vertex_lab/solver/outer_gate.py` / C03：** 所有 self 数据成员均有实际类型声明；本文件不自行构造原生 IR，原生缓冲由 convergence 成员核声明。

**SOG04 — `src/vertex_lab/solver/outer_gate.py` / C04：** 删除状态的重复存储登记及仅拷贝已有调用的 prepare/finish 元组，流程从所有者直接执行；核对图捕获能发现门控缓冲。

**SOG05 — `src/vertex_lab/solver/outer_gate.py` / C05：** convergence 原生门控及度量核复用真实 OuterGate 类型，运行时无额外中转父类。

**SOG06 — `src/vertex_lab/solver/outer_gate.py` / C06：** 门控直接访问所属 owner 和已绑定核；容差、最大轮数及条件图句柄是调用时真实输入。

**SOG07 — `src/vertex_lab/solver/outer_gate.py` / C07：** 无字符串分派、动态属性或 .get/.find；条件图模式使用枚举。

**SOG08 — `src/vertex_lab/solver/outer_gate.py` / C08：** 共用 prepare/finish 实际流程；与数值核文件分离以避免运行时引入编译器依赖及循环导入。

**SOG09 — `src/vertex_lab/solver/outer_gate.py` / C09：** 图捕获分支保持设备条件执行，状态不再重复登记；非捕获调用仍通过 .item() 同步读取，属于既有显式执行模式。

**SOG10 — `src/vertex_lab/solver/outer_gate.py` / C10：** 已绑定现有 convergence AOT；删除主机包装不改变核 ABI，条件图单帧检查通过。

**SP01 — `src/vertex_lab/solver/pcg.py` / C01：** 普通 BSR 与 MPM 装配均使用同一 PCG；未发现旧 PCG/VBD 求解分支。四面体材料限制另行记录。

**SP02 — `src/vertex_lab/solver/pcg.py` / C02：** 删除只负责创建并登记缓冲的局部 array 包装；计算与调度保留在 PCG 中，核通过既有 AOT 绑定。字符串字典及重复所有权分别留待 C04、C07。

**SP03 — `src/vertex_lab/solver/pcg.py` / C03：** 补全 PCG 实际持有的运行时对象、缓冲及配置的类型声明，刚体所有者按共同 BodyRuntime 类型声明；本文件无核内 Tensor 声明。AST 核对无未声明的 self 赋值。

**SP04 进行中 — `src/vertex_lab/solver/pcg.py` / C04：** 删除 PCG 向 local.values 和 batch.storage 重复登记的向量、矩阵缓冲，以及 MPM 对 history 的重复登记；图快照从 Simulation → RuntimeBatch → CompactLocal → PCG 对象图取得实际所有者。删除 integration 别名，MPM 判断直接使用实际装配类型。`arrays` 与 AssemblyData 的重复持有仍待移除，C04 保持 TODO。

**SP04 继续 — `src/vertex_lab/solver/pcg.py` / C04：** 移除 PCG 对 batch.worlds 和 batch.compact_local 的重复引用，调用方直接访问 batch；刚体对象由 batch 创建，不再同时挂到 CompactLocal，PCG 仍保留 AOT 绑定所需的 body_owner。装配字典与 AssemblyData 仍需统一，C04 未通过。

**SP04 继续 — `src/vertex_lab/solver/pcg.py` / C04：** 删除未使用的 n、dofs、capacity 实例成员，相关计算改用初始化局部值；核对 src 无调用者。装配缓冲字典仍未清除，本项保持 TODO。

**SP04 继续 — `src/vertex_lab/solver/pcg.py` / C04：** 删除按字符串维护的 `arrays` 字典；装配缓冲直接存入 AssemblyData，装配初始化后 PCG 与 Assembly 指向同一数据对象，求解专属缓冲交给 BsrOperator / PcgWorkspace。单帧布料检查通过。AssemblyData.reshape 仍创建临时对象，且其他状态引用仍需核对，C04 保持 TODO。

**SP04 — `src/vertex_lab/solver/pcg.py` / C04：** 装配缓冲由单个 AssemblyData 持有，原位整理视图；删除字典和临时副本，刚体从 batch 直接访问。更新 PCG 两个 AOT 变体，单帧布料和 ABD 刚体检查通过。

**SP05 — `src/vertex_lab/solver/pcg.py` / C05：** AssemblyData 复用 BsrOperator 的真实字段与行为，普通 PCG 直接使用同一装配对象作为算子，移除重复字段声明和逐项拷贝；MPM 保留独立的网格算子。单帧布料与对象身份检查通过。

**SP06 进行中 — `src/vertex_lab/solver/pcg.py` / C06：** 工作分块核改为直接绑定 PCG 算子及软体数量，删除手工传入 bounds/start/size 的旧核；两个 AOT 变体已重建，布料单帧通过。support、arena、intervals 初始化核仍有显式传参，C06 保持 TODO。

**SP06 继续 — `src/vertex_lab/solver/pcg.py` / C06：** support 的位集和度数核直接绑定装配数据；删除原手写七项参数的 support 核，重建 4 个 AOT 变体，布料单帧通过。arena 与 intervals 仍待处理，C06 保持 TODO。

**SP06 — `src/vertex_lab/solver/pcg.py` / C06：** support、arena、intervals、work-plan 与 PCG 核直接绑定真实数据所有者；仅即时计算的预留量和模式作为标量传入，旧手写参数核已删除。AOT 变体重建，普通布料单帧通过；MPM 调用已同步，尚未单独运行。

**SP07 — `src/vertex_lab/solver/pcg.py` / C07：** 状态从 batch 的具名成员读取，材料计划使用有类型的专用缓存；无关节时的必要空缓冲直接由装配数据持有，不再通过字符串字典转发。核对无 .get/.find 或字符串字段访问；软体、ABD、关节各一帧通过。

**SP08 — `src/vertex_lab/solver/pcg.py` / C08：** 普通与 MPM 装配共用接触池、预留容量计算；运行时 PCG 与依赖 TileLang 的编译核保留分层，避免运行时引入编译器。核对两处不再重复计算，语法检查通过。

**SP09 进行中 — `src/vertex_lab/solver/pcg.py` / C09：** MPM 分支不再先分配随后被覆盖的 history，也不再重复创建空关节缓冲；普通路径保持原有分配。材料计划初始化仍有 metadata.numpy() 主机同步，尚未满足此前 GPU 初始化要求，C09 保持 TODO。

**SP09 继续 — `src/vertex_lab/solver/pcg.py` / C09：** 无刚体的普通场景不再创建空的关节矩阵和局部项；MPM 的必需空张量由其自身创建一次。已定位材料计划的主机同步用于确定压缩后的材料、拓扑计数和 BSR 容量；去除同步需同时改为 GPU 管理动态有效长度，不能仅扩大数组后让在线阶段处理填充项。该同步仍未移除，C09 维持 TODO。

**SP09 继续 — `src/vertex_lab/solver/pcg.py` / C09：** 无刚体时复用静态拓扑的零偏移，并用同一空张量提供关节 ID 和索引视图，去掉两次多余分配；软体单帧检查通过。材料计划 GPU 动态长度仍未完成，C09 保持 TODO。

**SP09 继续 — `src/vertex_lab/solver/pcg.py` / C09：** 材料拓扑的唯一化与来源发布共用同一次 GPU 排序，删除第二次排序及其临时缓冲；保持原有精确数组长度，软体单帧通过。主机读取计数仍存在，C09 保持 TODO。

**SP09 继续 — `src/vertex_lab/solver/pcg.py` / C09：** 材料拓扑去重返回的代表索引在使用后直接复用为来源筛选标记，删除一次同尺寸临时分配；并删除仅用于展开的参数元组。拓扑计数的主机同步仍未移除，C09 保持 TODO。

**SP09 继续 — `src/vertex_lab/solver/pcg.py` / C09：** 相同 dtype 的 Tensor.view 直接返回原张量，装配视图整理不再为无变化的类型转换创建中间句柄；保留原有连续性检查。6D 刚体单帧通过；材料计划的计数回读仍待解决，本项保持 TODO。

**SP09 — `src/vertex_lab/solver/pcg.py` / C09：** 按本项原文核对，缓冲由实际所有者持有；删除重复初始化、空缓冲、冗余视图与拓扑重复排序，在线调用无新增主机同步或数据往返。独立未完成事项：上游材料计划初始化仍有计数回读，不代表全 GPU 初始化已完成。

**SP10 进行中 — `src/vertex_lab/solver/pcg.py` / C10：** 已核对新 PCG/support/arena/interval/work-plan 共 11 个 AOT 变体存在，旧初始化核未登记；软体、ABD、关节及 MPM 耦合均已做单帧检查。调用方仍有未同步问题：examples/franka_cloth.py、examples/franka_fold.py、docs/robot-usage.md 及部分 tests 引用已删除接口或旧 pcg.arrays；由于当前限定只改 src，不能宣称构建和调用方完全一致，C10 保持 TODO。

**SP10 继续 — `src/vertex_lab/solver/pcg.py` / C10：** 核对全部 685 个 AOT 声明后发现 ABD 状态核 6 个变体的成员顺序与旧清单不一致；已重建对应变体，并再次核对所有原生成员绑定，差异为零。src 外的示例、文档及测试仍未同步，C10 保持 TODO。

**SP10 继续 — `src/vertex_lab/solver/pcg.py` / C10：** 比较相关 11 个 AOT 变体的当前 IR、编译选项及架构指纹，均与已生成产物一致；src 外调用方仍受只修改 src 的范围限制，C10 保持 TODO。

**SP10 继续 — `src/vertex_lab/solver/pcg.py` / C10：** 修正 BSR 运行时模块说明文字位置引发的导入顺序错误；对 PCG 及本轮直接关联的 6 个 src 文件执行静态检查，全部通过。src 外示例和文档仍未同步，C10 保持 TODO。

**SP10 继续 — `src/vertex_lab/solver/pcg.py` / C10：** 核验 AOT 清单中 685 个库文件，均存在且 SHA-256 与清单一致。src 外调用方仍未同步，C10 保持 TODO。

**SP10 — `src/vertex_lab/solver/pcg.py` / C10（仅 src 范围）：** src 内调用、AOT 导出和类型存根已同步；685 个产物清单和绑定检查通过。范围外示例、文档、测试仍引用旧接口，未修改、未验收，须另行同步。

**SPK01 — `src/vertex_lab/solver/pcg_kernels.py` / C01：** 核对 PCG、support、arena、intervals、work-plan 均由生产调用，packed_read 为 BSR 数值装配复用；未发现旧 PCG 求解分支。

**SPK02 进行中 — `src/vertex_lab/solver/pcg_kernels.py` / C02：** 实测 TileLang 0.1.14 的 T.macro 不是 Python 描述符，直接将归约改为 reduction.sums(count, values) 会在 AOT 编译时报缺少 self；失败尝试已撤销，未用额外包装器或重复传 self 冒充完成。需寻找不增加转发的实现，C02 保持 TODO。

**SPK02 继续 — `src/vertex_lab/solver/pcg_kernels.py` / C02：** 验证对已绑定的 Python 实例方法调用 T.macro，生成器仍丢失实例绑定并在 AOT 报缺少参数；试验已撤回，保持生产核可构建。C02 仍未完成。

**SPK02 — `src/vertex_lab/solver/pcg_kernels.py` / C02：** 归约和矩阵行运算移入真实数据类，TileLang 宏通过类调用传入一次实例，不重复传成员；无 program/main 工厂。两种 PCG 变体重新生成时 IR 指纹未变。

**SPK03 — `src/vertex_lab/solver/pcg_kernels.py` / C03：** 归约与矩阵行局部状态使用 TVM Buffer / PrimExpr 明确声明，移除 Any；核参数仍使用原生 T.Tensor，无 TensorSpec 或字段元数据框架。静态检查通过。

**SPK04 进行中 — `src/vertex_lab/solver/pcg_kernels.py` / C04：** 归约共享内存和局部状态直接由 ReductionState 创建，work 从实际 PCG 所有者访问，不再复制局部别名；两种 AOT 变体重建、布料单帧通过。矩阵行状态仍重复引用局部数据，C04 保持 TODO；寄存器/性能尚未重新测量。

**SPK04 — `src/vertex_lab/solver/pcg_kernels.py` / C04：** ReductionState 和 MatrixRow 直接创建并持有各自局部缓存，不再将已创建的缓存逐项复制到状态；PCG 工作区从真实所有者访问。两变体重建，旧核与新核同输入布料 5 帧的位置、位移和残差逐位一致；寄存器及运行时间仍待 C09 核查。

**SPK05 — `src/vertex_lab/solver/pcg_kernels.py` / C05：** 删除 support、arena、interval 与工作分块初始化核对完整 PCG 的无关继承，显式声明各自使用的数据；主 PCG 核保留真实求解器继承。核对 9 个变体重建时 IR 指纹均未变。

**SPK06 — `src/vertex_lab/solver/pcg_kernels.py` / C06：** 矩阵行直接从 PCG 算子读取 BSR 数据，预条件直接使用行自身的逆矩阵和索引；仅向方法传入真正变化的向量及输出。两种变体重建，旧核同输入布料 5 帧的位置、位移、残差逐位一致。

**SPK07 — `src/vertex_lab/solver/pcg_kernels.py` / C07：** 扫描未发现字符串字段访问、getattr/setattr、.get/.find 或字符串分派；globals().update 仅用于用户要求的 export_methods 自动导出。

**SPK08 — `src/vertex_lab/solver/pcg_kernels.py` / C08：** PCG 和工作分块核复用 BsrOperator 原生类型构造，消除重复的张量声明；同一核模块已有相关初始化与求解实现，避免把 TileLang 编译依赖并入运行时。4 个变体 IR 指纹均未变。

**SPK09 — `src/vertex_lab/solver/pcg_kernels.py` / C09：** Nsight 同输入各 50 次：普通 PCG 新/旧 16.17/16.03 µs、72 寄存器、shared 26800 B、local 0；ABD 新/旧 14.83/14.94 µs、72 寄存器、shared 8560 B、local 0。ABD 5 帧位置、位移、残差逐位相同；样本为小场景，非 Franka 全程性能结论。

**SPK10 — `src/vertex_lab/solver/pcg_kernels.py` / C10（仅 src 范围）：** 11 个核变体已构建，运行时绑定与当前原生声明全部一致；静态存根和 src 调用已同步。此前记录的范围外测试、示例和文档仍未同步，不计入通过。

**SRL01 — `src/vertex_lab/solver/rigid_linesearch.py` / C01：** 由 TrialLineSearch 的纯刚体生产路径绑定；旋转与归约宏均由该核调用，未发现旧核或兼容求解分支。合同见 rigid-trial-linesearch.md。

**SRL02 — `src/vertex_lab/solver/rigid_linesearch.py` / C02：** 线搜索主体是真实 TrialLineSearch 类型的成员核，自动导出；两个纯局部数值宏只接收当前变化的局部缓冲和参数，无 program/main 或同义转发。

**SRL03 — `src/vertex_lab/solver/rigid_linesearch.py` / C03：** 原生核数据使用实际所有者的声明及 T.Tensor，未使用 Any、TensorSpec、Annotated 或 field 元数据；构造中的重复引用待 C04 处理。

**SRL04 — `src/vertex_lab/solver/rigid_linesearch.py` / C04：** 原生张量仅按 owner→batch→rigid/plane/pcg 的实际绑定路径各声明一次；body、batch 是构造局部引用，不持有额外状态。无 arguments 字典或转发副本。

**SRL05 进行中 — `src/vertex_lab/solver/rigid_linesearch.py` / C05：** 刚体和软体线搜索中相同的五项关节原生声明已移到 Joints 的参数化构造，两个调用方直接复用；相关 AOT 变体重建。刚体状态及其他重复声明仍待核对，C05 保持 TODO。

**SRL05 — `src/vertex_lab/solver/rigid_linesearch.py` / C05：** 关节、刚体 trial/prior、地面历史和积分数据复用真实类型的参数化原生声明，软硬两路线共用；5 个 AOT 变体已重建。

**SRL06 — `src/vertex_lab/solver/rigid_linesearch.py` / C06：** 核直接访问 TrialLineSearch 及真实 owner 的字段；旋转与归约宏的参数均为当次积分点、方向、局部计算缓冲，不存在 prepare_call 或仅作展开的参数包。

**SRL07 — `src/vertex_lab/solver/rigid_linesearch.py` / C07：** 未发现字符串成员访问、反射或字符串分派；自动导出使用已有 export_methods。

**SRL08 — `src/vertex_lab/solver/rigid_linesearch.py` / C08：** 公共的关节、刚体和地面原生声明复用所属类型；纯刚体和混合线搜索采用不同的做功评价流程及精度，保留独立核避免引入无关依赖。

**SRL09 — `src/vertex_lab/solver/rigid_linesearch.py` / C09：** 同输入两刚体关节 5 帧，线搜索核各 25 次，旧/新均值 14.63/14.60 µs，均 94 寄存器、10016 B shared、local 0；姿态、位移、线搜索统计逐位一致。样本非 G1 全程。

**SRL10 — `src/vertex_lab/solver/rigid_linesearch.py` / C10（仅 src 范围）：** 核对刚体与混合线搜索共 5 个已重建变体，原生字段绑定无差异；相关 src 调用方及类型声明已同步。范围外示例与测试仍按先前待办处理。

**SR01 — `src/vertex_lab/solver/run.py` / C01：** DeviceRun 为 Simulation 与 MPM 的生产图执行器；自定义 advance 和额外状态用于 MpmDeviceRun，未发现独立旧执行路径。

**SR02 进行中 — `src/vertex_lab/solver/run.py` / C02：** 图循环 begin/finish 改为 DeviceRun 成员核并直接绑定 state、request、capacity，删除字符串模式分派；两个 AOT 变体重建，带记录的两帧图运行通过。latch 和 recording 仍使用旧核及 partial，C02 保持 TODO。

**SR02 继续 — `src/vertex_lab/solver/run.py` / C02：** 帧流程直接顺序执行，删除帧阶段的 partial 与 begin 转发；错误锁存改为绑定 DeviceRun 状态的成员核，使用 batch 的 integration.status。已重建该核，带记录的两帧设备图运行通过。记录核的手工参数绑定和旧 program 仍未清理，C02 保持 TODO。

**SR02 — `src/vertex_lab/solver/run.py` / C02：** 轨迹和接触摘要内核通过 RunRecording 及其真实 batch/run 所有者绑定；删除 program/main 工厂、手工参数表、partial 和 begin 转发。4 个录制/摘要 AOT 变体已重建；软体和双刚体关节各两帧设备图通过。

**SR03 — `src/vertex_lab/solver/run.py` / C03：** 不适用。该文件负责 GPU 图调度和运行时分配，不声明 TileLang 原生张量；录制核的原生声明位于对应编译模块。

**SR04 — `src/vertex_lab/solver/run.py` / C04：** DeviceRun 仅拥有图状态、图及录制结果；batch、simulation 和 MPM 张量是实际所有者引用，batches/revisions/settings 是失效检查快照。

**SR05 — `src/vertex_lab/solver/run.py` / C05：** MpmDeviceRun 实际复用图循环并为 MPM 扩展 advance 与状态快照，无仅转发用的继承层。

**SR06 — `src/vertex_lab/solver/run.py` / C06：** 控制、锁存、录制及摘要都绑定实际所有者；每批次传入的状态和初始帧标志是运行时变化输入，无手工张量展开。

**SR07 — `src/vertex_lab/solver/run.py` / C07：** 该文件无字符串分派、getattr/setattr、.get/.find 或动态字段访问；字符串仅用于运行时错误及公开结果字段。

**SR08 — `src/vertex_lab/solver/run.py` / C08：** 记录分配使用 GPU 默认类型与设备，删除重复声明；run.py 负责运行时而 run_kernels.py 引入 TileLang，合并会使生产运行时依赖编译器，保留边界。

**SR09 — `src/vertex_lab/solver/run.py` / C09：** 录制缓冲各有明确用途，已删除无刚体/关节时的四个占位分配；图捕获的状态快照用于恢复预运行，保留。

**SR10 — `src/vertex_lab/solver/run.py` / C10：** 原有三个手工核导出已从 src 和当前 AOT 清单消失；五个成员核已构建，软体与双刚体关节录制各运行两帧。仅核对 src，仓外旧调用未改。

**SRK01 — `src/vertex_lab/solver/run_kernels.py` / C01：** 核对全部成员导出及 src 调用；旧 begin/finish/latch、录制及摘要工厂已删除，均为设备图生产路径。

**SRK02 — `src/vertex_lab/solver/run_kernels.py` / C02：** 所有状态相关设备计算均为 DeviceRun 或 RunRecording 的原生成员；record_row 是只使用传入局部量的通用 TileLang 宏，无 program/main 转发工厂。

**SRK03 — `src/vertex_lab/solver/run_kernels.py` / C03：** 将原生 Tensor/Var 声明迁至实际拥有数据的 DeviceRun 和 RunRecording，由变体复用对应声明；相关七个 AOT 变体重建后均 unchanged。

**SRK04 — `src/vertex_lab/solver/run_kernels.py` / C04：** 各核绑定 RunRecording、DeviceRun 及其 batch 的真实缓冲；原生声明中的对象仅在 AOT 构建时生成符号，不创建运行期缓冲副本。

**SRK05 — `src/vertex_lab/solver/run_kernels.py` / C05：** 删除单独的 DeviceLatch 和 SummaryKernel 类；两个实际所有者的编译类分别归并，复用 variants 已有 state 声明选择本核所需字段。七个 AOT 变体 unchanged，未给核增加无用参数。

**SRK06 — `src/vertex_lab/solver/run_kernels.py` / C06：** 每个核直接使用 DeviceRun 或 RunRecording 的所有者数据；锁存的批次计数、记录帧标志及 record_row 的通用局部输入是随调用变化的量，无手工张量绑定表。

**SRK07 — `src/vertex_lab/solver/run_kernels.py` / C07：** 该文件无运行时字符串分派、getattr/setattr、.get/.find；字符串仅为 TileLang 类型和动态形状名。

**SRK08 — `src/vertex_lab/solver/run_kernels.py` / C08：** 同一所有者的核已各自合并到一个类型；移除冗余局部量及表达式括号。编译核与运行时文件分离，以免运行时导入 TileLang。

**SRK09 — `src/vertex_lab/solver/run_kernels.py` / C09：** 核内仅使用计算所需局部 fragment 与直接绑定的现有张量，无新增运行时缓存、拷贝或同步；各核仅绑定各自用到的字段。

**SRK10 — `src/vertex_lab/solver/run_kernels.py` / C10：** 七个相关变体及其绑定已重建并显示 unchanged；核对 src 无旧导出与旧调用。导出器沿用已有 variants 的 state 参数，未引入第二套绑定接口。

**SRT01 — `src/vertex_lab/solver/runtime.py` / C01：** 核对 Simulation 与 World 的生产入口；删除没有任何读取方的旧 pipeline 字符串状态，保留图执行、MPM 调用与用户接口。

**SRT02 — `src/vertex_lab/solver/runtime.py` / C02：** World 与 Simulation 的运行、状态更新及图执行均直接由实际所有者方法完成；pack_geometry 的两个局部函数分别负责追加整数及浮点数据并更新偏移，不是转发壳。

**SRT03 — `src/vertex_lab/solver/runtime.py` / C03：** 不适用。该文件负责运行时状态与调度，不声明 TileLang 内核张量。

**SRT04 — `src/vertex_lab/solver/runtime.py` / C04：** World 与 Simulation 成员已显式声明；接触和地面快照直接读取唯一的 contact_history/plane_history，删除不存在的旧 slot 别名与动态查询。实测 23 个活跃地面接触均被快照导出。

**SRT05 — `src/vertex_lab/solver/runtime.py` / C05：** World 管理单场景状态，Simulation 管理多个 World 的调度；二者职责不同，不引入无共享状态的继承层。

**SRT06 — `src/vertex_lab/solver/runtime.py` / C06：** 成员方法直接访问 World 和 Simulation 自有状态；pack_geometry 的整数/浮点打包结果是同次调用的临时输入，其余位置、材料和控制量来自外部用户输入。

**SRT07 进行中 — `src/vertex_lab/solver/runtime.py` / C07：** 材料及接触更新改成明确的关键字字段，调用方 Viewer 同步改为直接访问成员；图状态就绪检查改用已声明的可空成员，初始化 inputs 使用专属缓存。两 world 复用一次构建及更新接口已核对。`prepare_inputs` 仍使用字符串字典及通用 pack，C07 保持 TODO。

**SRT07 — `src/vertex_lab/solver/runtime.py` / C07：** 删除内部字符串字段分派和动态成员查询；输入打包直接从 World/ModelData 成员读取，删除旧字典式 pack。软体及含 primitive 刚体的整数、浮点和 header 打包结果均与修改前逐元素一致。

**SRT08 — `src/vertex_lab/solver/runtime.py` / C08：** 删除旧打包函数遗留的 INT/FLOAT 字符串映射，简化固定单 world 的重复分组循环；运行时调度与 TileLang 声明分属不同依赖层，保留文件边界。

**SRT08 复核 — `src/vertex_lab/solver/runtime.py` / C08：** 撤销通过：虽然删除了旧打包映射，材料更新仍有重复分支，且相关源码整体净增行数，须继续精简。

**SRT08 继续 — `src/vertex_lab/solver/runtime.py` / C08：** 几何打包的两组闭包和逐项调用改成按原顺序写入；primitive 刚体的整数、浮点和 header 与旧基线逐元素一致。材料更新与打包仍较长，源码净增问题尚未解决，C08 保持 TODO。

**SRT08 继续 — `src/vertex_lab/solver/runtime.py` / C08：** header 的 DAT 开关与计数改为在 CPU/GPU 打包时一次写入，去掉打包后重复覆写与重复导入；软体及 primitive 刚体打包与旧基线逐元素相同。源码净增仍未解决，C08 保持 TODO。

**SR03 复核 — `src/vertex_lab/solver/run.py` / C03：** 原生 clock 和 latch 字段声明已移回 DeviceRun；此前标为不适用已过时，改为通过，相关 AOT 变体经重建确认。

**SRT08 继续 — `src/vertex_lab/solver/runtime.py` / C08：** 状态错误处理合并成一处，保留原位掩码优先级和异常类型；状态读取改为实际 integration.status 成员。一帧软体运行通过。C08 仍待继续清理净增代码。

**SRT08 继续 — `src/vertex_lab/solver/runtime.py` / C08：** 三处顶点输入的类型转换、形状和有限值检查统一为 World 的实际校验方法，保留各接口错误信息；不增加字段映射或转发类。C08 仍待解决总体净增代码。

**SRT08 继续 — `src/vertex_lab/solver/runtime.py` / C08：** 核对 PCG、dual 和 outer gate 只依赖所属 batch 后，合并三次批次构造遍历；两个 world 初始化成功，输入准备仍复用一次。总体代码净增尚未解决，C08 保持 TODO。

**SRT08 完成 — `src/vertex_lab/solver/runtime.py` / C08：** 复核基线发现，几何打包原在 model/primitive.py，已整体迁入 World；仅对比 runtime 与 packing 错把迁入代码算作新增。纳入原来源 primitive.py 后，三个文件相对 HEAD 合计减少 115 行。重复验证、状态处理和批次遍历已合并；C08 通过不代表全仓达到删行目标。

**SRT09 进行中 — `src/vertex_lab/solver/runtime.py` / C09：** 无显式碰撞掩码时不再分配全一数组及调用掩码合并核；删除 src 中没有读取方的旧 DAT 顶点列表、相应 scan 和打包写入。两帧布状态与修改前逐位一致。碰撞顶点计数仍需 GPU→CPU 读回，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 核对 DAT 几何、关节与 affine 访问均使用 Refinement.I，且其候选区已独立分配并将偏移设为 world.ni；删除 World 整数打包中重复的 5×capacity 候选区，不改 broadphase。两帧布状态与修改前逐位一致；示例 world 整数区为 5148，DAT 候选从 5148 开始。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 补充核对：** 含地面双刚体 ABD 关节 DAT 单步通过；不含地面时遇到 joint DAT primitive 核零网格启动。恢复旧候选区后同一用例仍以相同错误失败，说明候选区删除不是此失败的触发条件；该问题尚未修复。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 核对 DAT mask 在 src 中仅有清零写入、没有读取方后，初始化改用已有的纯几何 membership 核；删除仅为旧 mask 初始化而分配的 5×capacity 临时零候选。两帧布状态与修改前逐位一致。碰撞顶点计数仍需 CPU 读回，C09 未通过。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 删除没有读取方的旧 DAT mask 分配和三个逐顶点清零点；几何初始化直接使用既有 membership_initialize_geometry。相关 31 个 AOT 变体已重建，两帧布料与修改前逐位一致。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 三角形 incidence 仅供可选接触面积计算使用；面积关闭时不再构造和打包它。两帧布料逐位一致，面积开启用例也运行两帧；示例整数区由 5148 降至 5001。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** CompactLocal 和 VertexComplete 构造时只接收真实 batch，直接读取其已有的 world、状态及接触/地面对象；删除构造时重复转发的五组参数和无读取方的 contact_slots 别名。两个 world、两帧布料与基线逐位一致。计数读回仍未解决，C09 保持 TODO。

**SRT06 复核 — `src/vertex_lab/solver/runtime.py` / C06：** SolverSettings 是持久配置和同配置复用判断的实际所有者；删除 Simulation.install_pcg 重复列举并重新创建配置的参数表。Simulation 与 MPM 直接传入 SolverSettings；相同配置复用原 batch、单步通过。src 外旧的字典配置调用尚未修改。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 既有分组每 batch 只有一个 world，四组整数/浮点/位移/系数改为直接 batch 视图，不再单元素 stack 拷贝；位置仍复制，确保独立于目标和参考数据。两个 world 的缓冲不别名，运行两帧与基线逐位一致。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 将解析几何直接写进一次性整数、浮点打包，删除先整体打包、再为几何各整体复制一次的两次 concatenate；消除 pack_geometry 调用及中间完整缓冲。primitive 打包数据与修改前逐元素相同，布料两帧逐位一致，含地面 ABD 关节 DAT 单步通过。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 碰撞顶点计数核必定写入使用的首元素，取消计数缓冲的预清零，并只读回该元素；空顶点场景不再分配和读回计数缓冲。25 顶点布模型计数核对通过。计数仍在 CPU 决定查询计划长度，C09 继续 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 关联表使用 GPU offsets 限定有效区间，负索引在排序末尾且无法通过 offsets 访问；取消 incidence 为裁剪尾部而读回 GPU 计数。核对了含 -1 的关节式索引和开启接触面积的布单步。碰撞顶点查询计划计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 接触面积构造已生成三角形关联表，打包直接复用该结果，不再第二次排序、扫描和分配；开启面积的布料两帧与修改前逐位一致。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SRT09 继续 — `src/vertex_lab/solver/runtime.py` / C09：** 单 world batch 的独占状态直接建立 batch 视图，去除原有的逐字段单元素 stack 分配；外部可能共享的初值、速度、重力、参考和地面数据仍由 World 复制持有。两 world 状态与原基线逐位一致，验证了目标/参考/外部重力不别名。碰撞顶点计数仍回读 CPU，C09 保持 TODO。

**SolverSettings 归并：** 配置及其校验归入 `solver/runtime.py`，删除独立 settings 文件；MPM 直接引用同一类型。未核对的运行时检查项继续保留 TODO。

**SRT09 继续核对：** 单 world 批次的接触历史与地面历史直接使用原存储的视图，避免 stack 重新分配和拷贝；两 world 历史隔离、重建保留和单步运行通过。初始化碰撞顶点计数仍有一次 GPU 到 CPU 的读取，C09 保持 TODO。

**SRT09 自碰撞树：** 单 world 批次直接复用初始化的树节点、包围盒和层级索引，删除构建批次时的复制；自碰撞布料单步验证通过。碰撞顶点计数读回尚未处理，C09 仍为 TODO。

**SRT09 模板头部：** 初始化模板直接保存头部，不再动态附着在 Tensor 上，也不再复制两次；双 world 模板复用和单步验证通过。GPU 计数读回仍待处理，C09 未完成。

**SRT09 GPU 计数：** 碰撞顶点计数保留在 GPU；查询计划按顶点总数预留并跳过无效项。已重建 11 个相关 AOT 变体；全量、部分和空掩码的计数及单步、查询计划有效集合通过。额外预留及稀疏掩码下的查询开销尚未量化，其他初始化读回仍需核查，C09 保持 TODO。

**SRT09 快照：** Tensor.numpy 已分配独立 host 数组，刚体和关节快照删除了 9 次紧随其后的冗余 copy；核对导出数组修改不影响 GPU 源。初始化去重的 GPU 比较仍会读回，以及碰撞查询预留成本尚待核对，C09 保持 TODO。

**SRT09 初始速度：** 默认零速度直接作为初始快照持有，删除一次 GPU 克隆；运行速度仍独立，修改后 reset 恢复为零。`step()` 的状态读取属于同步调用，`capture_run()` 的多步执行路径不逐步读取；初始化去重的结果读回仍待处理，C09 保持 TODO。

**SRT08 追加核对：** `World.prepare_inputs` 原样重复实现模型的碰撞顶点掩码构造；改为直接使用 `Model.collision_vertex_mask`，删除重复 kernel 调度逻辑。部分掩码及自碰撞单步通过。初始化去重仍需处理，C09 保持 TODO。

**SRT09 场景输入：** rest 和 planes 直接分配并复制到 GPU，移除上传后再 clone；gravity 仅在输入本身已是同 dtype GPU tensor 时复制，避免别名。已验证两 world 和外部 gravity 的数据隔离以及单步。初始化去重比较读回未解决，C09 仍为 TODO。

**SRT09 默认刚体初始化：** 未指定顶点初始位置/速度时，分别直接采用已知的 rest/零速度语义，跳过两次 GPU 数组相等性检查及结果读回；显式传入时仍执行原检查。已核对默认路径不调用 equal，非法显式刚体状态仍被拒绝。初始化去重读回仍需处理，C09 保持 TODO。

**SRT09 空接触快照：** 没有 mesh 接触时不再下载完整接触表、状态及参数；没有地面接触时不再下载地面状态和参数。核对空接触及只有地面接触（含面积加权）的结果。初始化去重读回仍未处理，C09 保持 TODO。

**SRB01 — 唯一生产链路：** RuntimeBatch 在 src 唯一构造点每个 batch 只包含一个 world；删除不可达的多 world 拼接分支和无调用的 model_values，独立 world 的并行调度保留。

**SRB02 — 成员方法：** 删除 callback 转发的 body_values；共享姿态构造归 BodyRuntime，其他刚体输入直接从所属模型读取。源码调用已核对，编译语法通过。

**SRB03 — 原生声明：** native_material 直接使用 TileLang T.Tensor 声明整数和标量 buffer；核对 material_tables 唯一调用。

**SRB04：** 删除 storage 重复状态表；由 World、IntegrationState、PlaneStore 和 ContactSlots 持有。

**SRB05：** 单一批次类，无共同父类需要提取。

**SRB06：** 删除重复 core_args 和 body_values 转发，由真实 world 和 body owner 提供数据。

**SRB07：** 批次不再按字符串读写字段，不使用 getattr/setattr。

**SRB08：** 删除未使用多 world 拼接；批次类与 runtime 合并会造成 AOT 依赖耦合，保留文件边界。

**SRB09：** 批次使用 world 状态视图，positions 仅在创建 world 时复制，不在重建 solver 时重复分配。

**SRB10：** native_material 的原生声明未变；已核对 src 调用与绑定，6D、ABD、布料自接触和两 world 单步通过。src 外旧调用不在本轮修改范围。

**SSL01 — 唯一链路：** 核对 TrialLineSearch 的实际 terms/finish 调用、全部七个可达变体和五个局部宏调用；未发现旧线搜索实现。剩余代码结构问题继续按后续准则处理。

**SSL02：** 线搜索五个专属宏收归 TrialSearchTermsKernel 成员；TileLang 要求调用宏时显式传 this。四个 terms AOT 变体重新 lower 后指纹不变；公式和计算顺序不变。

**SSL03：** 两个核直接复用 DualStateLocalPCG.native 的真实 owner 声明；terms 在创建时注入 IntegrationState，finish 删除无用 workspace。7 个 AOT 变体均重新 lower 并与前一版指纹一致。

**SSL04：** 检查 terms/finish 使用的状态归真实 TrialLineSearch、PCG、接触与平面持有；核内 make_tensor 是指针视图。取消运行时 work 先置空再覆盖，只有刚体路径设置空值。

**SSL05：** 两个核继承真实 TrialLineSearch 的 owner、work 和 stats 声明；重复 owner 初始化改为共用真实类型的 native 构造，没有新增转发基类。

**SSL06：** 点方向直接读取 PCG 成员，点位置直接读取刚体 trial/prior；删除重复传入张量。局部接触几何仍是计算中间值，作为宏输入保留。四个 AOT 变体重建，6D 与 ABD 混合线搜索单步通过；生成代码资源成本待 C10 验证。

**SSL07：** 逐项检索动态属性、字符串分派、get/find、SimpleNamespace 和参数转发器；仅保留 TileLang 必需的 dtype 字符串。

**SSL08：** 删除接触切分数组的重复初始化、重复 body 读取及重复零力判断；对称索引复用 sym_index。网格/地面几何取数不同，保留各自取数并复用同一 prepare_contact/score_chunk；不合并不同依赖层。四个 terms 变体已重建；生成代码资源和实际性能待 C10。

**SSL09：** work/stats 由 TrialLineSearch 持久持有；核内临时量为局部或 shared，无 CPU 回读。比较 C06 前后四变体 cuobjdump：寄存器 117→117、112→113、115→112、115→112；最后一项 stack 均 40 bytes，其余均为 0。shared 报告为静态值 0，不代表动态 shared；运行时间待 C10。

**SSL10：** 七个 AOT 变体已重建并检查绑定；与 C06 前核同输入对照，小型布料、布+6D、布+ABD 的 work 数组逐位一致。200 次 graph replay 含主机提交的单次估算 old/new 分别约 5.18/4.29、4.30/4.30、3.82/3.84 μs；这是小场景核微测，不代表完整场景性能。最初故意将刚体与布重叠的试验触发 DAT 拒绝，未用于上述对比。

**SSL08 复查：** 按用户指出的文件仍过长，重新打开 C08–C10；正在删除接触系数与切分点的重复临时数组和复制。

**SSL08 再清理：** 接触系数和切分点直接写入已有 payload，候选评价直接读取 coefficients，删除两套局部数组及拷贝。四变体重建；三个小场景 work 对照逐位一致，graph 核微测约 4.28/4.29/3.75 μs。文件仍长，C08–C10 保持 TODO，继续核对更大规模的结构重复。

**SSL08 地面力复用：** 删除线搜索里与 `contact.response.projected_force` 重复的法向、切向及摩擦投影计算，直接复用生产力律并保留原阻尼及 Hessian；文件从 914 行减至 888 行。四变体重建。25 个地面点活动、设置切向及向下速度的软体/6D/ABD 小场景中 work 数组与修改前逐位一致；200 次 graph 微测旧/新分别约 8.01/7.79、8.45/8.39、7.78/7.78 μs。该对照不覆盖完整场景，C08–C10 保持 TODO。

**SSL08 刚体点变换复用：** 删除线搜索中独立的刚体/ABD 点变换，改用接触层已有 transform_point；四变体重建。三种混合变体寄存器分别保持 113、112、112，stack 分别保持 0、0、40 字节。旋转球体触地的 6D/ABD 小场景 work 与先前逐位一致，6D 确认有一个活动地面点；尚不能由此推断所有旋转条件下数值完全一致。C08–C10 保持 TODO。

**SSL08 再次复用：** 删除 `local_point` 的纯转发成员，调用点直接使用共享的 transform_point。四个 terms AOT 变体重新 lower 均与上次指纹一致；该项尚未完成，C08–C10 继续 TODO。

**SSL08 切分点复用：** 把多次相同的 [0,1] 限幅归并为一个数值宏，并复用两处分母相同的切分点偏移；原限幅运算顺序保持不变。文件从 870 行减至 848 行，四个 AOT 变体重建，活动地面滑动小场景 work 与原始版本逐位一致；C08–C10 保持 TODO。

**SSL08 积分去重：** 区间滑动功的两个对数分支共用一次 log 计算，保留符号、保护项与算式；四变体 AOT 重建，四组寄存器及 stack 均与修改前相同。活动地面滑动小场景 work 与原始版本逐位一致。文件 844 行，C08–C10 仍为 TODO。

**SSL08 缓冲视图：** 线搜索的手工 access_ptr/make_tensor 及重复 dtype 声明改用既有 view，仍是零拷贝视图；七个 AOT 变体重建，四种 terms 的寄存器与 stack 未变，活动地面滑动小场景 work 与原始版本逐位一致。文件 839 行；C08–C10 保持 TODO。

**SSL08 材料点复用：** 地面和 mesh 分支共用刚体材料点读取；移除点方向计算中实际调用不到的材料点读取分支。四个 terms AOT 变体重建通过；ABD 活动地面滑动小场景的 work 与旧版本逐位一致（该检查不覆盖所有接触）。当前文件 832 行，AOT 配置构造仍需清理，C08–C10 保持 TODO。

**SSL08 配置复查：** 合并 terms 配置中反复访问的 batch、PCG 和 contact slots 引用；四个 terms 变体生成结果均未变化。此项只消除重复访问，尚未消除 AOT 构造临时对象，C08–C10 继续待办。

**SSL08 生成器变量核对：** 摩擦锥切分改用独立系数名，消除 TileLang 对不可变系数重复赋值的警告；四个 terms 变体编译通过，ABD 地面滑动小场景 work 与旧版本逐位一致。构建期对象构造仍待整理，C08–C10 保持 TODO。

**SSL08 完成核对：** 当前文件从基线 961 行减至 827 行；共享地面接触力、点变换及材料点读取，去掉接触局部数组重复拷贝，并把两处相同 PCG 所属对象的构建合并到真实 owner 的 native 构造中。重扫当前源码后逐项核对，剩余的地面与 mesh 取数及软体/刚体线搜索具有不同输入和依赖，不为合并而新增耦合。七个变体均可 lower；资源复核和 AOT 产物重建分别留在 C09、C10。

**SSL09 完成核对：** work/stats 由线搜索实例初始化时持有并跨调用复用；不复制生产输入，也无 per-outer 主机读取。payload 是逐接触局部计算结果，shared parameters 供线程协作评分，coefficients 是评分线程对同一参数的局部缓存，不能视作跨 kernel GPU 分配；此前已删除多余系数和切分数组。符号 T.Tensor 仅用于 AOT 声明，不是运行时分配。实际占用与速度的有限对照见前述 SSL09 和 SSL08 记录，不宣称覆盖所有场景。

**SSL10 完成核对：** soft_linesearch 的 terms 4 个、finish 3 个 AOT 变体重新 lower 并执行构建，构建器确认全部产物 unchanged；本次 owner 构造合并未改变 ABI。之前软体、6D、ABD 及活动地面小场景的针对性验证记录见上；未重新跑完整场景或全套测试。

**VC01 — vertex_complete.py / 唯一链路：** 检查所有 VertexComplete、配置、预测和完成阶段的引用；这些入口由 RuntimeBatch/双状态生产路径直接使用，未发现旧实现或兼容分支。

**VC02 — 成员方法：** 本文件的方法直接负责选择预测核与绑定完成核；未发现 program/main 二次套壳或仅转发的同义方法。

**VC03 — 静态声明：** 为 VertexComplete 的真实成员补充类型声明；设备内核使用 vertex_kernels 的原生声明，未引入 TensorSpec、字符串字段描述或运行时参数表。语法检查通过；改动涉及的 AOT 构建留待 C10。

**VC04 — 真实所有权：** 删除 VertexComplete 上 batch 成员的 local、plane、integration、state 和 bodies 别名；预测与完成核直接访问 batch 的现有对象。Q32 字符串槽改为由 integration 直接持有 aligned，plane table 由 PlaneStore 创建时绑定；删除被正式 anchor 克隆覆盖的临时引用。18 个核变体已 lower；AOT 重建留待 C10。

**VC05 — 继承：** VertexComplete 是唯一的调度所有者，没有共同数据需要引入父类；N/A。

**VC06 — 直接绑定：** 删除初始化时的无刚体版本预绑定和随后重复绑定；双状态完成刚体配置后一次绑定预测及完成核。无 prepare_call、参数记录或手工展开表；AOT 构建留待 C10。

**VC07 — 静态访问：** Q32 的字符串字典访问已删除；本文件无 getattr、setattr、SimpleNamespace、.get/.find 或字符串分派。

**VC08 — 重复与文件边界：** 去除重复绑定及成员别名；当前源码 jscpd（4 行、25 token）未报告该文件的重复片段。运行时调度与 TileLang 构建保留不同文件，避免导入编译器到运行时路径。

**VC09 — 资源：** aligned 只分配一次并由 integration 持有；删除被后续 anchor 分配覆盖的临时别名，运行时不新增 GPU 分配、主机读回或同步。

**VC10 — AOT 一致性：** 12 个 vertex_complete 和 6 个 predict_planes 变体已按 batch 的真实所有权重新构建；软体、6D、ABD 各执行一个小场景单步通过。未运行全套场景或性能基准。

**VK01 — 唯一链路：** 预测、完成和 health 三个导出分别由 VertexComplete 与 RuntimeBatch 的生产调度使用；接触状态方法还被 convergence 使用，未把它误删。

**VK04 — 数据所有权：** 预测和完成核通过唯一 batch 访问 integration、plane_store、compact_local 与 rigid_bodies；删除只做单字段赋值的 RigidCompletion 基类。成员 batch 明确声明类型；AOT 重建留待后续核对。

**VK08 — 重复扫描：** 删除未使用的 pose/prior 符号声明；其余命中为共享导入及预测/运动两个不同 phase 直接调用 update_block，不增加一层转发。运行时调度与内核保持分离，避免运行时依赖 TileLang。

**VK09 — 资源：** 内核复用 batch 现有 buffer；局部 position/encoded、接触几何和计数归约分别承载不同计算，不增加外部 GPU 数组或主机往返。aligned 不再通过字符串容器转交，直接使用 integration 持有的现有缓冲区。

**VK10 — AOT：** 预测 6、完成 12、health 1 共 19 个变体重新构建，构建器确认生成产物 unchanged；此前已进行软体、6D、ABD 小场景单步，未重复全套测试。

**ROOT01–10 — `src/vertex_lab/__init__.py`：** 仅包含包说明，无代码、状态、调用、缓冲或 AOT；十项逐项核对均不适用。

**AI01–10 — `src/vertex_lab/aot/__init__.py`：** 保留 Library 的公开导入（现有 precompiled library 检查依赖），删除无必要的 __all__ 字符串列表；无其他函数、状态、缓冲或内核，逐项核对。

**AB01 — 入口核查：** 设备 CAS、warp 归约、图条件和驻留注解均有生产调用；模板修复由注册器在编译时调用。jit 被多项现存独立参考测试调用，保留其测试支持，不作为生产运行路径。

**AB02 — 无效包装：** 删除唯一调用的 pcg_residency 一行宏，PCG 内核直接调用 TileLang 注解；CAS、warp 归约与图条件保留为后端能力边界，供生产调用。

**AB03–09：** 纯后端设备辅助函数与编译选项，无对象成员、继承或运行时 buffer；无需参数中转。字符串仅为 TileLang/CUDA 的编译指令、外部设备函数和上游模板定位，未用于运行业务分派。重复扫描无命中；与构建调度层保持分离。

**AB10 — 构建：** 受影响的 6 与 12 自由度 PCG AOT 变体已重建核对，生成产物均 unchanged；无 ABI 变更。

**ABN01 — 入口核查：** generate、stub 和 write 均由离线构建或其调用链使用；生成的类型接口与绑定由 runtime 加载。当前 manifest 有 233 项缺少 runtime_arguments，不能假定所有已构建产物都有该字段。

**ABN02 — 绑定生成：** 将生成代码中每个内核的 operation/choices 运行时字符串解析，改为按构建期确定的索引直接引用加载后的内核；成员参数绑定仍由统一生成器自动生成。语法生成与软体小场景单步通过；其余 ABI 和构建验证留待 C10。

**ABN03–06：** 类型 stub 和设备绑定由同一清单生成；本文件只持有构建时临时结构，没有 GPU 缓冲或运行时类层次。每种已有成员布局只生成一份直接成员绑定，调用端无需手工参数列表。

**ABN07 — 静态访问：** 补建原先缺 runtime_arguments 的 233 个变体后，删除默认回退和 .get；生成代码使用固定索引，不在运行时按 operation/choices 字符串解析。清单与源码生成中的文本仅属于离线文件格式和代码生成。

**ABN08–09：** jscpd 未命中本文件；统一生成逻辑复用相同字段布局。内核对象只保存在 Library.kernels，名称映射保存索引，不再重复保存内核引用；生成器无 GPU 数据分配或同步。

**ABN10 — 构建与绑定：** 为缺元数据的 233 个变体更新产物后，完整清单 687 项均有 runtime_arguments；重新生成绑定。逐项核对 687 个 artifact/variant 与索引对应，软体及 ABD 小场景单步通过；未运行完整场景或全测试。

**ABLD01 — 唯一构建入口：** main 负责离线构建；清单写入、依赖戳、worker 初始化和编译均由该流程调用，未发现另一套生产构建入口。

**ABLD02–06：** 此文件是进程级离线构建入口，函数分别执行编译、依赖校验和原子清单写入，无 program/main 转发包装、实例、继承或手动设备参数展开。

**ABLD07 — 清单结构：** 清单按照固定字段读取；无旧内核记录使用 None，不再使用 .get 默认回退。所有 687 个变体均确认有 global_symbol；全新单变体构建和现有清单增量构建通过。清单中的文本键和命令行名称是构建输入格式，不参与仿真运行时分派。

**ABLD08 — 重复：** jscpd 指出两个构建入口重复写入清单；两者现共用 build_runtime.write_manifest，保留原子替换行为。构建编排和 runtime 动态库构建职责不同，文件不强行合并。

**ABLD09 — 资源：** 该文件仅负责离线编译和磁盘产物，不分配仿真 GPU 数据；GPU 缓冲复用不适用。

**ABLD10 — 构建核对：** 新目录单变体构建、原清单增量构建及两种 PCG 变体复用均通过；687 个变体均可 lower 且具有 global_symbol。未做全场景测试。

**ABR01 — 入口：** CMake 直接执行该文件构建唯一 native runtime；保留编译、原子发布与清单生成，无第二生产路径。

**ABR02–09：** 构建直接使用 TileLang 编译工具，无转发包装、对象状态或 GPU 缓冲；无 .get/.find 和动态分派。清单原子写入与主构建共享，编译 C++ 支持库的职责独立。

**ABR10 — 构建：** CMake runtime_support 按生产命令成功重建 native runtime，主构建增量编译也通过；共享清单函数位于 CMake 已追踪的 build_runtime.py。

**AD01 — 唯一声明路径：** variants、native_fields、export_methods 和 entries 均被设备声明或离线构建使用；Entry 负责实际 lower 和构建元信息，未发现废弃导出。

**AD02 — 导出：** 自动导出直接使用设备方法；将状态索引统一为实际编译签名，删除 raw/normalized 两套键，避免重复建立兼容入口。687 个变体的标准化键均能找到状态。

**AD03 — 原生成员：** 删除向业务 owner 动态注入 _buffer_names/_buffers；lower 和构建清单直接从声明成员导出。687 个变体全部 lower 并逐项对比既有绑定字段顺序，无差异。

**AD04–06：** 删除向实际 owner 写入隐藏的绑定清单；构建期直接导出其原生成员，没有额外 GPU 状态或手工参数表。Entry 是独立的构建条目，无可抽取的类层次。

**AD07 — 静态访问：** Entry 直接持有工厂，构建 worker 按声明顺序的整数索引取得本进程工厂，删除 operation 字符串 import/属性查找；去掉 hasattr 字符串成员探测，改为直接访问声明属性。operation 文本只作为离线清单标识。687 个声明状态键核对通过；完整构建核对留待 C10。

**AD08–09：** 当前短重复扫描未命中；两次 IR 命名分别发生在宏展开前后，后一次用于恢复 ABI 名称，不是可直接删除的重复。此文件只处理构建期声明，不分配仿真 GPU 缓冲。

**AD10 — AOT：** 四进程跨关节 DAT、PCG、线搜索与顶点健康检查重建 131 个变体，全部复用既有生成产物；687 个变体声明的参数顺序已核对。只验证构建及 ABI，未重跑全场景。

**ADS01 — 唯一调用路径：** 生产使用的 sort/scan/unique、cast、fill/copy 改为类型化内核入口；删除 kernel 字符串入口及 Library.select/resolve 旧分派。旧测试和性能脚本仍引用已删除接口，受只改 src 的范围限制未改，不能视为全套测试通过。11 种类型的非连续 fill/copy 与 ABD 单步已验证。

**ADS02–07：** 删除字符串选核转发，构建用序列化键移到声明模块；运行时只加载一次类型化导出与唯一 Library。无类或设备成员声明，环境变量和清单字段只用于外部文件定位；无 .get/.find、getattr/setattr 或 operation 分派。

**ADS08–09：** 短重复扫描未命中；路径/单例加载与 native Library 文件的动态库装载职责分离，避免循环导入。文件不分配仿真 GPU buffer。

**ADS10 — 调用与构建：** 重生成类型绑定并增量核对两种 PCG 变体；11 种 dtype 的非连续 fill/copy 与 ABD 小场景单步通过。tests/scripts 中的旧字符串接口调用尚未迁移（只改 src 的范围），这些测试不可称为已通过。

**AIN01 — 唯一安装路径：** CMake 直接调用 install；artifact_path 同时用于安装与运行时校验，无旧安装分支。

**AIN02–06：** install 与 artifact_path 分别执行安装和 hash 校验，没有转发包装、类状态、继承或设备参数绑定。

**AIN07 — 静态访问：** 删除 runtime_libraries 的 .get 默认回退和按目录名选择处理链；两个已知清单显式构造输入。缺少 binding 仍给出明确错误；文本是文件格式字段，不用于业务操作分派。小型安装夹具通过。

**AIN08–09：** 目前重复扫描未命中；安装与运行时装载职责分离。该流程只处理离线磁盘文件，无仿真 GPU 分配或同步。

**AIN10 — 安装：** 小型完整安装夹具通过；现有 687 个内核及运行库和绑定文件的清单 hash 核对通过。未运行整套场景。

**AL01 — 唯一路径：** NativeKernel 与 Library 服务类型化生产绑定；删除仅供旧诊断脚本访问的 argument_names/source_hash 和此前字符串分派。那些旧脚本受 src-only 限制未迁移。

**AL02 — 直接调用：** TVM FFI Function 可直接持有 bind；删除 NativeKernel.__call__ 转发对象，生成绑定直接引用原生 Function。NativeKernel 仅作为静态 Protocol 描述接口。ABD 小场景单步通过。

**AL03 — 成员声明：** Library 的路径、清单、原生模块、运行库和内核列表均显式标注类型；生成导出的内核调用和 bind 由静态 Protocol 描述，不再定义设备缓冲包装。

**AL04–09：** 原生模块和函数各持有一份，模块列表用于保证库生命周期；不再维护名称到函数的重复字典或选核链路。自动绑定直接指向函数；无动态 operation 分派或 GPU 仿真 buffer。加载与离线安装职责分离。

**AL10 — 生成与运行：** 重新生成绑定后，PCG 6/12 变体 unchanged，ABD 小场景单步通过；旧诊断脚本仍依赖删除的元信息和字符串入口，因只改 src 未迁移。

**AS01–10 — `assembly/__init__.py`：** 仅包说明，无实现、类、状态、资源或 AOT；十项逐项核对不适用。

**ASD01 — 调用检查：** PlaneHistory、PlaneState、PlanePoint 都有生产调用；接触点记录是否仅作临时转发留待后续所有权项处理。

**ASD02 — 成员方法：** native 构造方法直接声明对应 plane 状态；无 program/main 转发方法。

**ASD03 — 静态类型：** PlanePoint 的 Any 字段改为真实 PrimExpr 和 Buffer 类型；PlaneHistory/PlaneState 使用真实 Tensor/Buffer 声明。语法检查通过，设备声明验证留待 C10。

**ASD04 — 真实所有权：** 删除仅将逐点局部量转给两个单次调用宏的 PlanePoint；两段计算移入真实接触处理方法，直接使用其局部量，删除两个旧宏。软体/6D/ABD 地面小场景的状态逐位一致；一个 ABD 完成核的寄存器 120、stack 0，前后未变。

**ASD05–07：** PlaneState 继承 PlaneHistory 的真实公共状态与原生构造；native 的参数决定新建缓冲形状，没有从本类重复传递成员。无动态字符串访问或额外参数包。

**ASD08–10：** 扫描唯一命中为不同数据类的相同导入和装饰器，不引入无关继承；运行时 buffer 由实际状态持有。12 个完成核重建，三种地面小场景的状态逐位一致；一个 ABD 完成核寄存器和 stack 不变。未运行全场景。

**ASL01 — 旧链路：** 删除 local.values 字符串中转、地面和接触的 bind 转发及未使用的 BodyPlaneTangent 分配；BSR 装配改直接读取 batch 的 integration、接触历史和地面状态。软体/6D/ABD 小场景单步的状态对照一致。

**ASL02 — 方法：** 删除仅向 local 字典转发的 PlaneStore.bind / ContactSlots.bind；prepare 保留真实错误清零和材料表更新，native_table 保留原生声明。

**ASL03 — 成员类型：** 补齐 PlaneStore 的 integration、layout、偏移和两个调用成员的类型，table/counts 同时声明运行时 Tensor 和构建 Buffer；CompactLocal 的赋值成员在本类或真实父类均有声明。

**ASL04 — 唯一地面状态：** PlaneStore 不再复制 history、table、counts、integration、planes/settings 成员到多个容器；表和计数由 PlaneState 持有，输入由 batch 持有。双状态和 DAT 调用已接入同一表，70 个受影响变体重建；软体、6D、ABD 单步状态对照一致。

**ASL05 — 继承：** MaterialTableData 的字段同时由 CompactLocal 和材料设备方法实际使用，保留共同父类；PlaneState 继承唯一的地面历史声明，不再重复构造历史容器。

**ASL06 — 直接绑定：** 接触、地面和装配不再创建 local 字符串参数表；AOT 调用直接绑定现有对象。构建所需 shape 参数留在真实 native 构造方法。

**ASL07 — 静态访问：** 删除 local 中的字符串数据容器、vars(model.data) 和 .get 缓存调用；材质计划按 world/model 的实际成员读取，使用专属 compact_plan 缓存。软体、6D 和 ABD 单步状态对照一致。

**ASL08 — 重复：** 删除两个参数转发表、地面历史/表/计数的重复成员及临时 payload 字典；当前 jscpd 扫描未命中该文件。PlaneStore 与 CompactLocal 都是局部装配运行时所有者，保留同文件。

**ASL09 待处理：** 已删除冗余占位分配和地面状态重复引用，但其直接调用的 build_compact_static_plan 仍通过 metadata.numpy() 读取动态尺寸，初始化存在 GPU→CPU 同步，不能将 C09 标记为通过。该路径和 solver/runtime.py 还明确拒绝四面体材料，当前没有证据表明四面体 FEM 生产链路可用；此项需恢复，不能算作已保留。

**ASL09 部分优化：** 无三角片及边材料时，几何/材料记录数恒为零；孤立软体节点的 pair 数为节点数，材料 CSR 非零列为零、容量为 8×节点数。直接使用这些精确尺寸，跳过 3 次材质计划计数读回及一次容量核；6D/ABD 无材料刚体及 3 个孤立软点各完成单步，孤立点得到 3 个 pair、0 列、容量 24。存在材料时仍有 3 次计数读回，C09 保持 TODO。

**ASL09 计数复用：** 已将材料表所需 3×2 计数由 records 核直接写入计划持有的 GPU buffer，删除每个 CompactLocal 根据 CPU 计数创建并上传同一数组；等价 world 共享该 buffer。相关 5 个 AOT 变体重建，软体/6D/ABD 单步状态对照一致；两 world 验证共享计划及计数。紧凑数组的动态尺寸仍需 CPU 读回，C09 保持 TODO。

**ASL09 单 world 视图：** batch 只有一个 world 时，原 world 的地面历史本来就与 batch 状态共享存储；不再重新构造 4 个 world 视图。多 world 真实堆叠后仍重建对应视图。两 world 逐批单步验证共享指针和状态一致。有材料的动态计数读回尚未移除，C09 保持 TODO。

**ASL09 输入形状：** maxima 核直接接收已知三角片/边数量标量，删除每次初始化为了两个计数创建并上传 GPU tensor。相关 AOT 变体重建，布料单步状态与修改前逐位一致；有材料的去重与 BSR 动态尺寸读回仍在，C09 继续 TODO。

**ASL09 — 文件内核对：** local.py 自身的重复地面视图、占位 buffer、计数上传及临时数据容器已删除；复用原有 GPU 计数，没有新增逐步 CPU 往返。紧凑计划实现位于 assembly/preparation.py，那里有材料时的 3 次初始化读回仍未解决，明确保留该文件 C09 TODO，不视为全 GPU 初始化完成。

**ASL10 — AOT：** 同步地面所有权与 GPU 计数相关绑定，分别重建 70、5、1 个相关变体；软体、6D、ABD 单步及双 world 小场景通过。四面体生产路径尚不支持，紧凑计划初始化读回仍待 assembly/preparation.py 处理，未进行全场景验证。

**APS01 — 生产入口：** plane_force 用于刚体装配，plane_prediction_point 用于顶点预测，表与计数核由 PlaneStore 调度；先前仅调用一次的两个接触点宏已经移除。


**APS02–APS10 — plane_store.py：** 单次使用的预测与接触力计算分别回归实际调用方，删除 LocalSystem、PlaneContacts 临时传参容器；表与计数保留独立真实 kernel，使用原生类型和 PlaneState，未引入无共享语义的基类或动态分派。检查重复计算、缓冲区与 AOT 绑定；重建 12 个相关变体，软体、6D、ABD 和球体接触四个小场景前后状态逐项一致。


**APR02 — 成员方法：** 两个装配计划的构建逻辑分别移入其所属的 CompactMaterialPlan.build 和 MaterialPlan.build，直接使用现有 batch 或 local；移除模块级构建入口及展开 batch 字段的调用。C01 的四面体支持和 C09 的初始化读回仍未解决。


**APR03 — 类型声明：** CompactMaterialPlan、MaterialPlan 的成员均有静态类型；GPU 与编译期缓冲区使用原生 Tensor/Buffer，native 仅声明内核需要的字段。


**APR04 — 所有权：** 已删去 MaterialPlan 对 records 的重复引用，PCG 直接读取 CompactMaterialPlan 的 records；两种计划分别持有材料压缩数据与 BSR 拓扑，未再复制该输入。


**APR05 — 继承与组合：** 材料去重计划与 BSR 拓扑计划职责和成员不同，不建立仅用于转发的基类；由构建阶段直接读取已有 local/plan。


**APR06 — 核对：** 直接绑定现有 batch/local 数据，软体顶点数从所属模型读取，删除 PCG 到计划构建的重复传参；各构建过程复用同一组已绑定内核，内核实参为实际输入输出，未新增参数打包或 prepare_call。


**APR07 — 核对：** 文件内无 getattr、字符串 operation 分派或动态字段转发；内核枚举使用数值变体。


**APR08 — 核对：** 两种材料的键、去重和记录构造已共用循环；拓扑构造依赖与本文件职责相同，未发现适合合并的独立文件。


**APR10 — 构建一致：** 更新调用方到两个构建类方法；3 个 material_tables AOT 变体核验无变化，软体地面小场景运行通过。四面体支持和 GPU 初始化读回仍为独立待办。


**APR09 进行中 — 资源复用：** 零条目代表索引共用一个只读 GPU 占位缓冲，避免最多四次重复分配；软体与 6D 接触小场景状态一致。非空材料仍有三次初始化元数据读回，C09 保持 TODO。


**APR09 继续 — 空材料初始化：** 无三角片和边时跳过 10 个最大值计算 block，直接初始化零最大值，后续 scale 保持一致；三孤立顶点小场景通过。非空材料三次元数据读回仍未消除。


**APR09 继续 — 空材料记录：** 将标记缓冲区分配移入非空分支，避免空材料类型的无用分配。三次读回依次决定紧凑记录长度、BSR 唯一块数和 CSR 容量，当前下游以这些长度分配和调度；仍须改造消费端，C09 保持 TODO。


**APR01 四面体核对：** 模型侧仍生成 tet_poses 和 tet_materials，但当前 preparation_kernels 只编译膜/弯曲两种记录，BSR Material.factors 也只分派这两类；solver/runtime.py 与本文件均显式拒绝四面体。历史 f43c68d 的 numerics.cuh 存在 tet 力/切线实现，但属于旧求解路径，不能简单移除拒绝条件。需将四面体记录、材料因子及 BSR 块装配接入当前生产路径后才能勾选。


**APR01 四面体装配复用核对：** BSR 拓扑键支持四角点、10 个上三角顶点对；现有因子只编码膜和弯曲，旧 tet 力及对角切线不能直接作为四角点之间的完整 3×3 块，需要补充四面体完整因子与跨顶点块。不能把旧逐顶点对角切线当成完整 BSR。


**APR09 读回依赖核对：** BSR 的 pair 数同时决定 destinations、系数地址布局和 numeric/support 的任务范围；CSR 列数参与内存容量和 PCG 驻留分块。改为 GPU 有效计数时，这些消费端必须同步改造，不能只保留最大长度并当作有效数量。


**APR09 继续 — 空去重：** 对零长度键直接复用原 GPU 存储的空 int32 视图，避免每次 unique 创建两个空缓冲；非空流程不变。初始化读回仍存在，C09 不勾选。


**APR09 继续 — 逆映射生命周期：** 紧凑材料计划只保留后续实际使用的弯曲几何逆映射，不再持有三角片逆映射；后者生成记录后即可释放。非空初始化的三次读回仍未消除。


**APR08 重开 — 代码瘦身：** 先前只核查重复未对照行数，误标通过。当前文件仍比 HEAD 长；代表索引已改为两组静态元组并同步内核，但必须继续删除重复代码，C08 保持 TODO。


**APR08 继续 — 删除重复尺寸：** 从 CompactMaterialPlan 移除 element_counts、geometry_counts、material_counts；构建方分别从模型和实际代表数组读取尺寸，避免计划重复保存。软体和无材料小场景核对通过；该文件继续瘦身，C08 仍为 TODO。


**APR08 继续 — 接触支撑索引生成：** 将 source 标记与发布拆成实际独立内核，删除字符串模式与 program/main 工厂；标记只接收 order、codes、flags，删除 5 个无用张量参数。重建两个变体，软体小场景状态逐项一致。C08 仍待全文件瘦身核对。


**APR08 继续 — 容量核：** 删除不读取的 CSR 列数组参数及其冗余动态维度，去掉该核 program/main 工厂；重建 AOT，软体场景状态逐项一致。


**APR08 继续 — 拓扑内核：** 三个实际调用的拓扑键、方向键与 CSR 构建内核改为直接声明，删除各自 program/main 工厂；三个 AOT 变体重建，软体场景状态逐项一致。


**APR08 继续 — 材料归一化：** 最大值和尺度两个内核直接声明，删除 program/main 工厂；相关 AOT 已重建，软体小场景状态逐项一致。该文件 C08 仍为 TODO。


**APR08 继续 — 变体内核：** 材料键、记录筛选、记录发布、单元生成直接声明为内核，删除最后四处 program/main 工厂；10 个变体重建，软体小场景状态逐项一致。T.match_buffer 只用于由编译期材料种类决定的形状。


**APR09 继续 — 材料来源缓冲：** 按三角片每项 6 个、弯曲边每项 10 个直接分配 source，不再按 10×全部单元加软体顶点上界分配后切片；发布核接收真实容量。软体场景与基准状态一致，零材料场景通过；GPU 计数读回仍为 TODO。


**APR09 继续 — 紧凑拓扑键：** 三角片只产生 6 个键，弯曲边产生 10 个键，不再为每个三角片生成 4 个哨兵键；排序及关联临时缓冲随之缩小。重建 AOT，膜与弯曲同时存在的软体场景状态与基准逐项一致，空材料场景通过；CPU 计数读回仍未移除。


**APR09 继续 — 紧凑角点键：** 三角片只生成 3 个角点键，弯曲边生成 4 个，保留原 element×4+corner 编码；去掉哨兵占位并减少排序输入。AOT 重建，软体场景状态与基准逐项一致。


**APR09 继续 — 对角占位来源：** 来源编码仅分配给真实单元键；软体对角占位由排序索引范围判定，不再写入和读取 -1 来源编码。膜+弯曲和零材料小场景通过，读回仍待解决。


**APR08 继续 — 清理哨兵：** 紧凑键仅包含有效单元键和软体对角键，删除每键的哨兵预写与去重时的哨兵排除；重建 AOT，软体场景状态逐项一致。


**APR09 融合核对：** 现有 pair 去重 publish 生成 group 映射后，单独遍历排序结果生成来源有效标记。两者同用 order，可合并；但通用 unique 的 Representatives 输出在其他调用中必须保留，直接覆写会破坏材料和模型去重。需要单独类型安全的输出方案，不能在通用路径无条件覆写。


**APR09 继续 — 分组与有效标记融合：** 材料索引分组同时生成来源有效标记，删除单独 pair_source_flags 调用；通用去重拆为真实 flags/publish 内核，删除 mode 字符串和临时参数包，保留代表索引与 require_pairs 检查。3 个 AOT 内核重建，软体状态与基准一致，并核对重复键及 require_pairs。CPU 计数读回仍未移除，C09 仍为 TODO。


**APR08 继续 — 去重哨兵分支：** 核查 src 无调用方使用 exclude_sentinel 后删除该选项和内核参数；AOT 重建，软体场景状态逐项一致。


**APR08 继续 — 顶点对索引：** 用上三角行偏移直接求角点对，删除四角点双层枚举和逐对分支；穷举核对 3 点与 4 点全部组合，AOT 重建后软体状态与基准一致。


**APR09 继续 — 无材料拓扑：** 零贡献对角键保留供顶点装配；无材料时直接复用已按顶点排序的对角键和空 CSR，跳过键排序、去重、扫描与方向键构建。三孤立顶点的对角键及空贡献正确；含材料软体状态与基准一致。非空材料读回仍为 TODO。


**APR09 继续 — 初始化提交顺序：** 来源前缀扫描不依赖 pair 数，移到计数读回之前提交；仍有同步读回，不能标记全 GPU 初始化。软体场景状态逐项一致。


**APR09 继续 — 计数所有权：** 复用材料 metadata 前 6 项作为内核计数视图，删除独立 counts_device 分配及记录核的重复计数复制；有效记录数和错误码保留在同一 metadata 中。相关 AOT 重建，软体场景状态与基准一致；三次初始化读回仍待消除。


**APR08/09 继续 — 材料键融合：** 每种单元的几何键与材料键合并在同一内核生成，替代原先 geometry 布尔变体的两次启动；两种材料变体 AOT 重建，膜＋弯曲软体场景状态与基准一致。未测多 world 场景耗时。


**APR08/09 继续 — 记录有效性融合：** 有效顶点检查移入材料键生成，删除独立记录标记内核及其调用；两种单元变体已重建，包含边界边的软体场景状态与基准一致。


**APR08/09 补充核对 — 材料键多 world：** 使用两个同拓扑、不同材料值的 world，分别核对膜和弯曲键；双 world 一次生成的各 world 片段与分别生成一致，标记一致。仅核对内核结果，非多 world 性能测量。


**APR08/09 继续 — 单元记录校验：** 将角点写入和刚体索引校验合并，使用局部索引而不是读回 Records；每条异常记录最多一次 atomic_or。相关 AOT 重建，软体场景状态与基准一致。


**APR09 无材料复用核对：** BSR 中单元 incidence 的 offsets 与材料列的 material_rows 都只作为读取范围使用；无材料时共同引用零偏移数组不会引入相互覆盖。


**APR09 生命周期核对：** 紧凑记录生成异步消费几何与材料逆映射；两个 kind 的临时列表目前保持输入存活至 metadata 同步。现有 TVM 分配接口未在仓库内声明异步释放语义，不能只删除引用并假定无同步或无竞态。


**APR09 继续 — 去除重复清零：** 非空拓扑的两个 CSR 行偏移和计数均由后续核完整写入，删除对应三次预清零；第一次计数读回只读取已写入的 pair 数。无材料分支仍保留零偏移初始化，软体场景状态与基准一致。


**APR09 继续 — 单元重复写：** 三角单元输出全部字段都会覆盖，移除预清零；弯曲单元只清零 5 个未覆盖字段，并取消第四角点的重复清零。两种记录和单元变体核验构建，软体状态与基准一致。


**MT02/MT06 修正 — 真实成员调用：** checked_float 原先是未绑定的 TileLang macro，十处调用手动重复传 this，先前通过记录漏检。改为直接使用对象数据的成员方法和原生 IR 条件，取消所有重复 this；AOT 重建，正常软体与基准一致，NaN 输入会设置错误标记；tables 核寄存器前后均为 40，stack 均为 0。


**APR01 继续 — 去除重复入口检查：** 生产路径先由 Simulation._rebuild_solver 检查全部 world，再调用 _group / CompactLocal / CompactMaterialPlan；删除计划构建中的重复四面体拒绝检查。求解器入口仍拒绝四面体，支持未恢复，APR01 继续 TODO。


**APR08/09 继续 — 合并膜几何：** 将膜面积写入现有几何表第五列，删除 geo0_tail 独立缓冲、Area 参数和弯曲分支伪造视图；5 个相关变体核验构建，软体状态与基准一致。材料表内核寄存器从 40 降至 38，stack 均为 0。


**APR08/09 继续 — 合并材料记录：** 将膜与弯曲附加系数和标记并入各自材料表，删除 mat0_tail、mat1_tail 独立缓冲、对应内核参数和重解释视图；AOT 重建，软体状态与基准一致，材料表内核寄存器维持 38、stack 为 0。


**APR08/09 继续 — 合并尺度：** 几何和材料尺度合并为同一真实缓冲，删除独立分配、字段与内核参数；8 个相关 AOT 变体重建，软体场景状态与基准一致。材料准备文件仍高于旧版行数，C08 保持 TODO。


**ASL09 补充 — 去除材料表清零：** 几何/材料表由 tables 完整写入有效行，历史量由 prior 完整写入，弯曲 ID 由 cast 写入；删除这 7 块缓冲的预清零。软体、6D 及零材料小场景通过；零条目占位行不被消费。


**APR09 继续 — 材料表生命周期：** 材料及参考几何变更由 material_revision 要求重建 PCG；tables 在材料计划创建或缓存复用时已写入，删除每个子步重复的 tables 启动，并删除只转发的 CompactLocal.prepare。error 在创建时初始化，出现错误后保持到 Simulation.reset 重建，避免清除初始化发现的错误。软体小场景状态与基准一致；非空初始化读回仍为 TODO。


**APR08 材料去重核对：** 材料表初始化后仅用于展开单元数据；可考虑直接从原始材料构建，但不能省略原有的尺度往返：浮点较小值在大尺度下可能被舍入为零。下一步若移除材料去重，必须保留除尺度再乘尺度及有限值检查，验证数值一致。


**APR08 — 材料去重删除完成：** 材料系数仅供初始化展开，现直接由原始材料和原尺度运算生成单元，删除材料键、两次材料排序/去重、材料代表索引和两张材料表；保留几何去重供弯曲历史使用。四个相关源码文件合计由 1040 行降至 1005 行；同输入的单元字节、BSR 索引逐项一致，异构材料覆盖 0 到 1e25；极端材料错误标记前后一致。10 个相关 AOT 变体已构建。初始化读回和四面体支持仍分别为 APR09、APR01 TODO。


**APR08 资源与轨迹核对：** 同输入三帧位置、速度和状态逐项一致；膜/弯曲单元生成核寄存器分别从 40/36 降至 32/30，stack 均为 0；几何键核从 72 降至 40。这里只比较资源，未声称完整场景耗时收益。


**APR08/09 继续 — 删除几何去重：** 直接从原始参考几何按原尺度运算生成单元；弯曲参考角按边预处理一次，移除几何键、两次几何去重、代表索引、压缩索引转换与几何表，删除旧 tables 生产入口。相关五文件从 1253 行降至 1184 行。异构材料和参考角的单元/历史值、三帧状态与旧版逐项一致；21×21 单次 prior 微基准两组分别为旧 3.78–3.80 µs、新 3.67–3.74 µs，寄存器 40→42、stack 均为 0；非全程 timing。CPU 元数据读回仍为 TODO。


**MT 重命名核对：** 表路径已删除，剩余历史计算改名 material_prior；同步静态字段所有者、AOT 导出与调用方，三帧位置/速度/状态与旧版一致。

**APR09 计数再清理：** 三角片与边的原始数量直接使用模型已有的值，不再通过 GPU 元数据写入和读取；元数据从 5 项减至 3 项。异质材料装配及三帧状态与旧基准逐位一致；历史计算微测 3.78 μs，和先前 3.67–3.80 μs 相当。有效记录数与 BSR 动态尺寸仍需初始化读回，C09 保持 TODO。

**APR09 分组缓冲清理：** 直接复用排序顺序的唯一分组前缀，删除按原始索引散写的额外分组缓冲与发布阶段的间接读取。两个相关 AOT 内核重建；异质材料装配与三帧状态对照旧基准逐位一致。动态尺寸读回仍在，C09 保持 TODO。

**APR09 条件简化核对：** 合并记录构建和 BSR 构建中的重复非空判断，空材料不创建标记缓冲；已做 Python 语法检查。三次初始化同步仍依赖精确的记录数、块数与容量，尚未完成，C09 不打钩。

**APR08 CSR 键融合：** 稳定排序保证同键的材料项先于后加的对角占位项；唯一块发布时直接生成双向 CSR 键，删除独立 directed_keys 核及其对 pairs/offsets 的重复读取。AOT 已重建；异质材料装配和三帧状态逐位一致，另核对材料与孤立对角混合的键。C08 保持通过；初始化读回未解决，C09 仍为 TODO。

**APR09 计数写回简化：** 直接读取已有分组前缀的最后一项，删除组标记核对 metadata 的计数写入和两个参数；容量 metadata 只保留实际使用的两项。相关 AOT 重建，异质材料装配与旧基准逐位一致。同步读回仍存在，C09 保持 TODO。

**APR09 三角片扫描删除：** World 创建时 model.validate 已验证三角片索引非负且在软体范围内，三角片记录直接按原始顺序写出，不再分配前缀结果或运行扫描；边界边仍按标记筛选。相关 AOT 变体已重建，异质材料的单元与 BSR 索引和旧基准逐位一致。同步读回仍存在，C09 保持 TODO。

**APR09 三角片标记核对：** 已验证去掉三角片标记后，当前 AOT 变体需要占位张量及额外计数参数；这与删除占位和转发的准则冲突，因此撤回该尝试并恢复相关 AOT。三角片扫描删除仍保留，C09 保持 TODO。

**APR09 三角片验证复用：** 复用 World 创建时的索引验证结果，三角片记录标记不再重复读取三个角点；边界边仍逐角点检查。相关 AOT 重建，异质材料单元及 BSR 索引与旧基准逐位一致；初始化读回尚未解决，C09 保持 TODO。

**APR09 三角片记录融合：** 将材料检查与三角片记录写入合并，删除三角片标记数组及一次 kernel；边继续使用标记、扫描和紧凑写入。共享材料检查保留为原生 TileLang 宏，未引入占位参数。AOT 已重建；异质材料装配与三帧状态逐位一致，极端材料错误标记一致。初始化读回尚未解决，C09 保持 TODO。

**APR09 原地前缀扫描：** 边标记和来源标记直接覆写为前缀，省去两个等长结果缓冲；边有效性由相邻前缀差得到，不再向记录核传标记。检查扫描核先加载至 shared 再写出；1 至 40000 项、含跨块及递归扫描的结果与参考一致，异质材料装配与旧基准逐位一致。初始化同步读回仍存在，C09 保持 TODO。

**APR09 递归扫描复用：** 每层块总和仅作为下一层前缀输入，递归时原地写回该缓冲，不再为每层另分配结果。两种输出模式和多层递归（最多 2097153 项）与参考前缀一致；初始化同步读回仍存在，C09 保持 TODO。

**APR08 分组标记融合：** 在同一次排序结果遍历中生成唯一块和材料来源标记，两者原地扫描，删除一次 kernel 启动；共用唯一键比较宏，未保留重复逻辑。相关 AOT 已重建，异质材料装配与三帧状态和旧基准逐位一致。初始化读回未解决，C09 保持 TODO。

**APR08 装配单元直写：** 材料初始化直接写最终单元，删除 5 整数中间记录及单独的单元转换核，求解器直接读取真实单元数和膜单元数。相关 AOT 已重建，异质材料、非均匀弯曲参考角及三帧状态与旧基准逐位一致，极端材料错误标记一致。单元缓冲按原始边数预留，极端情况下大量无效边会使保留空间大于精确分配；初始化读回仍在，C09 保持 TODO。

**APR09 空材料与多 world：** 无材料时所有尺度原本都为 1，直接初始化尺度，删除零最大值、元数据缓冲及缩放核启动。孤立点场景尺度和值检查及单步通过；三 world 核对同输入共享计划、不同材料不共享，三者单步状态均正常。初始化读回尚未解决，C09 保持 TODO。

**APR09 元数据删除失效项：** 三角片数已由模型提供，删除设备重复写入；模型创建已验证角点范围，装配内无刚体代理错误写入，删除失效的错误分支。材料元数据由三项缩为边数与实际错误位两项。相关 AOT 重建，异质材料装配和极端材料错误标记一致；同步读回仍未解决，C09 保持 TODO。

**APR04 计数所有权：** 弯曲单元数由最终单元长度减三角片数得到，删除 CompactMaterialPlan 上重复保存的数量字段。异质材料装配与旧基准逐位一致；C04 保持通过。

**检查表同步：** 核对全部 src 文件网页与本表的状态，发现 preparation.py 的 C09 与 C10 在网页中位置颠倒；已修正为 C09 TODO、C10 PASS。其余 src 行状态与本表一致。

**APR08 弯曲参考角融合：** 有效性检查中已计算归一化参考角，直接写入历史输入，删除独立参考角 kernel 和重复读取。相关 AOT 已重建；非均匀参考角的历史量、异质材料装配和极端材料错误标记与基准一致。当前生产 batch 每次处理一个 world；未评估多 world 合批时的性能。C08 保持通过，初始化读回仍为 C09 TODO。

**APR07 材料准备流程：** 三角片和边分别直接写出准备步骤，去掉循环内的类型分派、临时切片及前缀别名。异质材料装配与旧基准逐位一致；C07 保持通过。

**APR10 导出复核：** 删除的材料记录、单元转换、参考角及分组核没有残留在生成接口；AOT 声明与 manifest 均为 677 个变体，无缺失或多余项。同步修正设备准备文件说明，C10 保持通过。

**APR08 唯一键比较：** 唯一键比较时先读取当前和前一个排序索引，再逐字段比较，避免源码中每字段重复索引读取；通用去重和材料分组共用这一实现。两项 AOT 重建，异质材料装配与旧基准逐位一致；未单独测量性能。

**APR07 扫描依赖清理：** 删除字符串模式 `scan_program → main` 和调用列表拆包；Scan 直接持有输入、结果及递归块总和，显式调用局部扫描和偏移内核，偏移核不再接收未使用的输入。两个 AOT 已重建；原地与非原地、多层递归扫描及异质材料装配核对一致。当前文件 C07 保持通过；common 文件其他准则仍按各自检查表处理。

**APR07 排序依赖清理：** Order 直接持有待排序数据和两个排序缓冲，显式执行块排序和逐轮归并，删除预构造的调用列表与参数拆包；结果缓冲仍按归并轮数选定。单键和双键、跨块稳定排序与参考一致，未修改排序核。当前文件 C07 保持通过。

**APR02 排序内核依赖清理：** 删除两处返回 main 的内核工厂，按键类型直接声明排序和归并入口，共用原有排序/归并计算宏。为保持原生静态张量类型，入口声明比原工厂增加行数；无新运行时转发。4 个 AOT 内核重建，稳定排序及异质材料装配与基准一致。当前文件 C02 保持通过。

**APR09 单块排序资源：** 128 项及以下无需归并，Order 不再分配归并 scratch；超过一个块仍按原规则分配。0、1、128、129、257 项的稳定排序和 scratch 归属已核对；初始化同步读回仍未解决，C09 保持 TODO。

**APR04 排序缓冲所有权：** 排序结果始终由固定的 result 缓冲持有，按归并轮数选择起始缓冲；删除指向其中一块缓冲的 initial 别名。0 至 2049 项、奇偶归并轮次及重复调用的稳定排序已核对。C04 保持通过。

**APR04 装配单元类型：** MaterialPlan 直接持有已有二维 uint32 单元，去掉转字节、展平、再转回 uint32 的视图链；拓扑核也直接接收同一张量。相关 AOT 重建，异质材料单元字节、BSR 索引及三帧状态与旧基准一致。C04 保持通过。

**APR04 材料缓冲视图：** MaterialPlan 和 PCG 已按装配所需类型及形状持有材料索引、因子、力和 CSR 缓冲，删除装配入口重复 reshape 及四个仅用于这些转换的尺寸参数。软体三帧与旧基准逐位一致，孤立点单步状态正常；未运行 MPM 场景。C04 保持通过。

**APR04 PCG 缓冲视图：** 行、系数、逆块、工作区和其他由 PCG 按原生形状分配的缓冲不再重复 reshape，删除仅为这些转换传递的尺寸；保留批次维度确实需要转换的状态。软体与 6D/ABD 刚体混合单步状态均正常，未运行 MPM 场景。C04 保持通过。

**APR04 接触及关节缓冲视图：** 删除装配入口对已按目标形状持有的接触输入、索引切片、游标、计数和关节索引的重复 reshape，以及只为其传递的关节项数；保留有 world 维度的接触和关节数值张量转换。地面 25 点活动接触以及 6D、ABD 双刚体关节单步正常；C04 保持通过。

**APR04 刚体与位集视图：** 刚体 mode/ranges 原本就是目标形状，删除重复视图；PCG 支撑位集统一按 uint32 创建和访问，删除 int32→uint32 视图转换。4 个 AOT 变体重建；81 节点位集与 CSR 参考一致（覆盖第 31 位），软体三帧与旧基准逐位一致，6D/ABD 双刚体关节单步正常。C04 保持通过。

**APR06 装配入口直取：** 删除 AssemblyData 的集中 reshape 方法和全部尺寸转发；在取得真实 batch、接触、地面、刚体及关节数据时，仅对确有 world 维度的数据直接取世界视图，其余沿用原生形状。软体三帧与旧基准逐位一致，地面 25 个活动接触及 6D/ABD 双刚体关节单步正常；未运行 MPM 场景。当前文件 C06 保持通过，BSR 文件其他项仍按表逐项审核。

**APR04 单元唯一持有者：** MaterialPlan 不再保存 CompactMaterialPlan 已持有的单元张量；装配入口直接读取真实持有者，拓扑计划只保存自身生成的索引。软体三帧与旧基准逐位一致，两 world 同输入的计划共享与单步状态正常。C04 保持通过。

**APR09 材料计划去同步：** 有效边数在已有模型索引校验和读回中一并取得，材料归一化错误保留在 GPU 并复制到各 world 的独立错误状态；CompactMaterialPlan 不再读回。模型校验现在也拒绝转为 FP32 时溢出的 float64 输入。相关 5 个 AOT 内核重建；人工缺失角点计数、异质材料单元与索引、三帧状态和极端材料错误标记核对一致。模型校验对每个含缺失角点的边多一次原子计数，性能尚未单测；BSR 块数及容量仍有两次初始化读回，C09 保持 TODO。

**APR09 边校验代价：** 相同输入的 GPU graph 重放粗测，1240 条边、62 条缺角边时旧/新校验分别为 2.097/2.173 μs；19440 条边、972 条缺角边时为 2.553/2.743 μs。包含 graph 重放开销、每项仅一轮，不能视为完整初始化 timing；新增原子计数有可测代价，保留此记录。

**APR09 块归约实验：** 将缺角计数改为块内归约后再原子累加，同轮 graph 粗测两组旧/归约校验为 2.116/2.405 μs、3.051/3.320 μs，均未优于旧校验；直接原子版本此前对应增量为 0.076/0.190 μs，跨轮比较有噪声。已撤回归约并重建直接计数内核，不将实验视作优化完成。

**APR09 BSR 计数合并：** 在唯一材料块筛选时复用最终 CSR 行缓冲，统计每行有效列数；与唯一块数、补齐容量一起一次读回，随后原 CSR 核覆写行缓冲。BSR 初始化从两次读回减为一次；增加一次行缓冲清零和每个唯一块一至两次原子计数，不增加逐步求解工作。相关 AOT 重建，异质材料单元/索引和三帧状态逐位一致，混合孤立点的列数和容量与参考一致。完整 Simulation 初始化粗测，9×9 旧 12.46/12.93/13.43 ms、新 11.95/11.43/10.65 ms；21×21 旧 15.74/13.05/12.92 ms、新 13.72/11.71/13.29 ms；样本少且含其他初始化，不能作为精确加速比。仍有一次 BSR 读回，C09 保持 TODO。

**APR09 无材料错误状态：** 无三角片和边时，材料计划不再创建错误缓冲及复制；实际求解状态直接初始化为零。有材料时继续复制设备错误标记。孤立点单步及极端材料错误标记核对通过；BSR 读回仍为 TODO。

**APR11 — BSR 维度声明：** 删除 `assembly/bsr/data.py` 的字符串字典 `dimensions()`；材料、数值装配和支撑索引内核直接声明各自使用的 TileLang 动态维度。38 个受影响的 AOT 变体重新降低后均复用原产物，说明生成的 IR 指纹未变化。此项不代表这三个文件已经完成全部准则。`assembly/preparation.py` 的 C01、C09 仍未通过：四面体生产装配尚缺，精确 BSR 容量仍有一次初始化读回。

**APR09 有效边容量：** 单元缓冲直接按校验得到的有效边数分配，不再按全部边分配后截取；无有效边时跳过前缀扫描和单元写出，保留材料校验。5×5 布为 32 三角片、56 边、40 有效边，单元缓冲从 88 行减少到 72 行；全无效边时保留 8 个三角单元并跳过边写出。写出核的输入边数和输出容量分别声明，AOT 已重建。BSR 元数据仍有一次初始化读回，C09 保持 TODO。

**APR01 四面体历史核对：** `1bbf9a2` 的 PCG 已明确拒绝四面体；更早 `f43c68d` 的 VBD `tet` 计算单顶点力和对角块，没有当前 BSR 所需的跨顶点块，不能直接接回或只删除拒绝检查。当前项仍为 TODO。

**APR04/APR06 材料数量与空缓冲：** 历史量内核直接使用实际历史张量的形状确定三角片和边数；删除计划中只为该内核转发的边数及两个重复的 AOT 标量绑定。材料历史和参考角按真实数量分配，空材料不再占用占位行。相关 AOT 已重建，布料与无材料单点各运行一步。空材料仍发起一个空 block；当最大材料数量恰好是 128 的倍数时，为避免零网格的计算增加一个空 block，尚未测量该代价。BSR 初始化读回与四面体支持仍未完成，C09 和 C01 保持 TODO。

**APR09 精确列缓冲：** 已知有效列数时直接按该数量分配 CSR 列数组，删除按双倍块数分配后再截取的缓冲和视图；排序和发布流程不变。5×5 布核对生成的 CSR 与材料块逐项一致，列缓冲从 242 项减至 217 项。一次初始化读回仍存在，C09 保持 TODO。

**APR09 空材料启动：** 无材料时不绑定也不启动材料历史内核；有材料时按原来的 `ceildiv(count, 128)` 启动，撤销上一条为零网格添加的空 block。布料和无材料单点各运行一步通过；C09 仍待消除 BSR 初始化读回。

**APR09 初始化读回依赖：** 唯一块数控制每 outer 的装配网格和目标索引大小；有效列数及补齐容量控制 BSR 存储。直接以候选上界代替实际块数，会让先前 21×21 测例的装配任务由 2841 增至 16841，约 5.93 倍。因此该读回尚不能在不改变在线调度的前提下安全删除，C09 保持 TODO。

**APR09 空材料索引复用：** 空材料时顶点偏移和块贡献偏移均为长度 soft+1 的全零只读数组，现共用同一缓冲，去掉一次 GPU 分配及清零；无材料单点场景确认共用并运行一步。初始化读回仍待处理，C09 保持 TODO。

**APR01 四面体单元准备（未完成）：** 四面体角点及类型写入现有紧凑单元格式，后续可沿用四角点拓扑；单四面体核对角点和类型正确。求解器仍拒绝四面体，材料力、完整跨顶点刚度及相应验证尚未接入，C01 继续 TODO；不得将此记录视为功能已恢复。

**APR01 四面体材料装配（未完成）：** 在现有材料因子和 BSR 块计算中加入四面体力、跨角点块及阻尼项，沿用旧四面体材料模型；相关 5 个 AOT 变体已构建。单四面体静止状态核对力为零，普通布料单步可运行。生产拒绝检查仍保留；非静止力、块矩阵、接触场景及对原有材料内核的资源和性能影响尚未验证，C01 不通过。

**APR01 四面体编译期分支：** 不含四面体的材料因子和 BSR 装配变体，与 2026-10-29 保存的对应库 SHA-256 完全一致；四面体代码不进入这些变体。MPM 的两个装配变体降低结果未变，未运行 MPM。单四面体非静止无阻尼力与独立公式的最大绝对误差 1.10e-5，最大力 12.68。跨角点块、阻尼、完整场景与四面体性能仍未验证，拒绝检查保留，C01 仍 TODO。

**APR01 四面体生产验证（仍未完成）：** 四面体跨角点块（含阻尼）与独立公式核对，6 个非对角块最大绝对误差 1.52e-4；非静止阻尼力最大绝对误差 1.10e-5。单四面体经生产入口落地 90 帧，位置有限且最低高度约 0.002 m；两个共面点组的四面体运行 60 帧未报错。真实旧软夹爪模型文件包含已删除的 particle_colors，当前 Model.load 不能直接读取；手工按现有 ModelData 重建后，原容量 16384 首步出现接触/缓存溢出及 PCG 诊断，容量 65536 时直接用生产组件计算一步无错误。四面体拒绝检查已删除，但旧软夹爪文件加载与完整抓取尚未验证，C01 暂不通过。

**APR01 四面体无阻尼访存：** 无阻尼的四面体不再读取上一帧位置或计算旧形变；有阻尼时保留原计算。无四面体 AOT 因子变体未变化；两种阻尼设置各完成单步，相关 AOT 已重建。四面体软夹爪完整抓取与旧输入文件加载仍未验证，C01 保持 TODO。

**APR01 软夹爪模型加载与受驱动检查：** 模型读取按当前 ModelData 声明选择文件字段，文件里额外的旧颜色数据不进入运行时；缺少刚体或关节列表时按空列表读取。原软夹爪文件可加载（6603 顶点、4096 四面体）。按记录的第 1 帧驱动、3 outer、接触及缓存容量 65536 运行时状态为 21（接触/缓存溢出及 PCG 诊断），不能宣称受驱动抓取通过；C01 保持 TODO。未修改 broadphase。

**APR01 容量对照修正：** 上述直接组件单步使用 RuntimeBatch 默认 slack 0.001 cm；Simulation 按长度单位设置默认 slack 0.1 cm，两者并非同一输入，不能据此认定容量 65536 在生产设置下足够。生产设置下第 1 帧两个目标位移均为零，1 和 3 outer 均触发状态 21，搜索写入计数达到 65536；PCG 同时报告一次诊断，尚不能推断二者因果。C01 保持 TODO。

**APR01 自接触消融：** 原软夹爪输入、生产默认搜索 slack、容量 65536、3 outer/10 inner；关闭自接触后首步通过，开启时搜索缓存写入达到容量并报状态 21。此对照表明失败与自接触路径有关，但不能单独证明 PCG 诊断完全由溢出引起；未修改 broadphase，C01 仍 TODO。

**APR01 软夹爪短程：** 通过实际模型加载和已记录的目标轨迹，在接触与缓存容量 65536、slack 0.001 cm、3 outer/10 inner 下运行前 12 帧（含第 10 帧开始的目标变化）无错误；第 12 帧目标最大位移 0.0382 cm。该 slack 不同于生产默认 0.1 cm，不能用于证明默认设置或完整抓取通过，C01 保持 TODO。

**APR08 四面体阻尼复用：** 每单元六个阻尼应变率由各角点、坐标分量重复计算改为一次计算并复用；普通布料的 AOT 变体未变化。非静止阻尼力与独立公式的最大绝对误差为 8.59e-6；未测四面体寄存器及耗时。材料文件尚未完成逐项审查，不改变其 C08 状态。

**APR05 材料参考所有权：** 尺度和边参考角提取为真实共享的 MaterialReference；运行时 CompactMaterialPlan 继承它，材料历史内核直接声明该类型，删除对不完整 CompactMaterialPlan 的 `__new__` 手工拼装。关联 AOT 重新降低后未变化，C05 保持通过；C01 与 C09 未改变。

**APR01 当前文件唯一链路核对：** 材料单元准备统一处理三角片、弯曲边和四面体，四面体复用现有四角点拓扑与 BSR 生产装配；无旧 VBD、旧 DAT 或兼容装配分支。四面体静态力、非静止含阻尼力、跨角点块、落地和原软夹爪短程检查见上；本文件 C01 标为通过。原软夹爪在默认搜索余量下缓存溢出，属于仍未关闭的接触搜索问题，不由此记录宣称完整抓取通过。

**APR09 前缀和工作区复用：** 材料块分组和来源计数的两个同长度原地扫描复用一个 Scan 及递归工作区，删除第二套临时 GPU 分配；扫描核与串行顺序保持不变。0、127、129、17000 项分别与整数前缀和核对通过。此项不消除最终一次初始化读回，C09 保持 TODO。

**APR09 单块扫描：** 长度不超过 128 的扫描及多层扫描的最后一层不再分配或写入未使用的块总和；多块扫描仍使用原有递归工作区。相关 AOT 已重建，0、1、127、128、129、17000 项的原地和工作区复用结果通过核对。BSR 初始化仍有一次读回，C09 继续 TODO。

**APR08/APR09 合并前缀扫描：** 材料块分组和来源标记现在直接写入同一二维缓冲，按行独立扫描；原来的两个标记分配、两次扫描调用合为一次，避免重复内核启动，不依赖编码或压缩计数。通用扫描保留一维输入，并支持二维各行；5 个相关 AOT 已重建。一维、二维、空行、128 边界及多层扫描与整数前缀和一致，布料和四面体的 CSR 与材料块核对一致。耗时尚未测量，初始化读回仍在，C09 保持 TODO。

**APR09 扫描局部耗时：** 同 GPU、graph 重放、每图 128 次局部扫描、交替采样 7 次取中位数（μs/次）：128 项原一行 1.224、新一行 1.252；两行原两次 2.412、新一次 1.261。16384 项原一行 1.466、新一行 1.521；两行原两次 2.894、新一次 1.762。这是局部核数据，含图重放开销；不代表完整扫描或整帧耗时。一维小幅变慢，二维局部核更快；C09 的初始化读回仍未解决。

**APR09 一维扫描恢复：** 一维和多行使用各自的原生启动方式，共用同一扫描计算宏；避免多行支持改变一维调用网格。相关 AOT 已重建，扫描边界和布料 CSR/单步核对通过。同 GPU graph 交替采样局部核中位数（μs/次）：128 项旧/新 1.224/1.224，16384 项 1.475/1.484；样本有限，不代表整帧性能。一次 BSR 初始化读回仍未处理，C09 保持 TODO。

**APR08/APR09 材料列直接写入：** 材料列仅由两个位集构造核消费，不依赖顺序；复用已有行计数与一次前缀和，通过每行游标直接写列，删除双向候选记录、该记录的完整排序及第二次 CSR 转换。新增一个每行游标缓冲及每个有效方向一次原子计数，列顺序不再保证；后续位集及排序后的 BSR 不受该顺序影响。布料、四面体和孤立点的列集合核对及单步通过。相同输入、交替运行、各 4 次取中位数的材料计划完整初始化粗测：9×9 旧/新 0.569/0.530 ms，21×21 1.080/0.732 ms，含 Python、分配及同步；不代表逐帧加速。一次 BSR 初始化读回仍在，C09 保持 TODO。

**APR09 行游标原位复用：** 行计数缓冲保留两个前导零，扫描后以原子递增的返回值直接作为列位置；写完后缓冲对应位置即为最终 CSR 行边界。删除单独的行游标 GPU 分配、清零和每次写列读取行起点；仅保留一个最终行范围视图，没有新增同步。相关 AOT 已重建；布料、四面体、含孤立点网格及单孤立点的列集合和单步核对通过。耗时尚未单测；一次初始化读回仍在，C09 保持 TODO。

**APR08/APR09 角点关联复用块排序：** 材料块的对角项与单元角点一一对应，直接在块分组发布时写出顶点关联及偏移；删除独立角点记录、独立排序和专用 CSR 转换核。增加一行标记及其并行扫描，角点关联顺序与原定义一致。布料、四面体、含孤立点和单孤立点与独立角点参考逐项一致，单步通过。相同输入、交替各 4 次中位数的材料计划初始化粗测：9×9 旧/新 0.508/0.414 ms，21×21 0.629/0.525 ms，含 Python、分配与同步，仅反映初始化。一次 BSR 初始化读回仍在，C09 保持 TODO。

**APR10 导出一致性：** 删除角点 CSR 核后核对当前 AOT 清单与声明，均为 684 个变体，无缺失或过时条目；C10 保持通过。

**APR08/APR09 来源前缀去重：** 块键排序为每个顶点包含一条对角占位，且同键材料项排在占位项之前；利用排序位置与已经过的占位数直接计算材料来源前缀，删除一行标记及其扫描。布料、四面体、乱序三角形和孤立顶点的块、来源顺序、偏移及角点关联与独立参考逐项一致。9×9 旧/新初始化中位数 0.416/0.419 ms，21×21 0.510/0.505 ms，各 4 次、含分配及同步，差距在粗测范围内；减少一行标记内存和扫描工作，但未证明整体提速。初始化读回仍在，C09 保持 TODO。

**APR09 空材料源缓冲：** 无材料单元时，零长度来源编码与零长度角点关联共用同一缓冲；拓扑核对空来源不写入，避免另一次 GPU 分配。仅调整初始化所有权，无内核或逐轮路径变更。初始化读回仍在，C09 保持 TODO。

**APR09 元数据原地复用：** 计数产生时角点关联缓冲尚未写入，暂用其前三项保存计数，读回后由关联发布覆盖；删除独立计数 GPU 分配，不新增 kernel 或同步。单三角形与布料的最终关联逐项核对通过；CPU 读回本身仍在，C09 保持 TODO。

**APR08 容量取整：** 初始化中每行容量由逐次倍增循环改为设备整数位运算，仍取不小于 8 的最小二次幂；相关 AOT 已重建，0、1、7、8、9、15、16、17、255–257、1023–1025、65535 等边界值与参考一致。未测耗时；C08/C10 保持通过，C09 的初始化读回仍待处理。

**APR09 空材料尺度：** 无三角片和弯曲边时，材料历史计算不绑定也不启动，尺度缓冲没有消费者；不再分配和填充 16 项占位尺度。单孤立点与普通布料各运行一步通过。初始化读回仍在，C09 保持 TODO。

**APR09 拓扑与行计数清零融合：** 已有拓扑核同时初始化行缓冲，删除单独的 GPU 清零启动；无材料时行偏移直接复用该缓冲。单点、含孤立点网格、布料、纯刚体的行形状与单步通过。相同输入交替各 4 次中位数的材料计划初始化粗测：9×9 旧/新 0.379/0.367 ms，21×21 0.477/0.473 ms，差距较小，含分配和同步；不能视为逐帧提速。CPU 读回仍在，C09 保持 TODO。

**APR09 四面体单元写出：** 四面体单元仅被读取角点、类型和原单元编号，不再清零其余 11 个未使用字段；生产四面体单步通过、AOT 已重建。MPM 的材料计算尚不支持四面体耦合，明确拒绝该组合以避免静默误算；未扩展 MPM 功能。一次 BSR 初始化读回仍在，C09 保持 TODO。

**APR09 行缓冲复用：** 材料拓扑的 CSR 行边界与角点关联偏移改为同一 GPU 分配的互不重叠区域，省去一次分配；空材料路径仍只分配原有行缓冲。5×5 布料的行边界、角点偏移及一步仿真核对通过。初始化拓扑计数读回仍存在，C09 保持 TODO。

**APR09 来源索引去中间缓存：** 拓扑生成不再写入临时来源码数组，发布时从排序前的记录序号和元素顶点恢复来源码；删除一个 GPU 分配及整次数组写入，代价是发布时重新计算索引并读取顶点，初始化耗时尚未测量。5×5 布料所有材料块来源码与独立枚举一致，单步通过；四面体未单独验证。初始化计数读回仍在，C09 保持 TODO。

**APR09 四角点来源核对：** 包含逆序顶点的三角片、弯曲边及四面体混合输入，所有材料块来源码和角点关联与独立枚举一致。发布阶段利用已读取的排序键判定角点方向，每个来源少读取一个顶点。相关 AOT 已重建；计数初始化读回与初始化耗时对照尚未完成，C09 继续 TODO。

**APR09 材料来源与角点关联共用分配：** 两个长期数组写入同一 GPU 缓冲的互不重叠区域，删除一次分配；三角片、弯曲边、四面体混合输入的全部来源和关联与独立枚举一致。初始化计数仍需读回，C09 保持 TODO。

**APR09 发布参数合并：** 来源码和角点关联共用的缓冲直接传入发布核，删除两个分离缓冲参数，核内按实际容量划分；删除已无引用的 topology_sources 符号。AOT 已重建，三角片、弯曲边、四面体混合输入的来源和关联核对通过。拓扑计数读回尚在，C09 继续 TODO。

**APR09 材料对输出共用分配：** 材料对、贡献偏移和列索引改为同一 GPU 缓冲，发布核直接写入该缓冲；减少两次分配及两个缓冲参数。三角片、弯曲边、四面体混合拓扑的来源、角点关联和列集合核对通过，5×5 布单步通过，AOT 已重建。拓扑计数读回未解决，C09 仍为 TODO。

**APR09 尺度准备合并：** 材料尺度从单个 GPU kernel 直接计算，删除中间 maxima 缓冲及独立 scales 发布调用；需要组合的两项最大值在同一 block 分别求归约。16 项尺度与原公式一致，5×5 布单步通过，AOT 已重建。此改动未测初始化性能；拓扑计数读回仍在，C09 继续 TODO。

**APR06 复核：** preparation.py 仍手动将多组自有缓冲逐项传给尺度、拓扑与发布内核，不符合直接绑定真实所有者的准则；撤销此前通过标记，须进一步重构。

**APR09 尺度局部对照：** 同一 21×21 布数据，graph 各含 128 次调用、交替采样各 7 次取中位数，旧两核 12.365 μs/次，新单核 12.300 μs/次；输出逐项相等。样本有限，该数字不代表整帧速度。

**APR06 尺度内核直接绑定：** CompactMaterialPlan 保存其真实 batch、尺度和三角/边计数，尺度计算作为该数据类型的设备方法，通过已有 AOT 导出直接绑定 plan；移除手写的五项调用参数。AOT 已重建、5×5 布单步通过；元素准备和拓扑发布仍有手写参数，C06 保持 TODO。

**APR06 元素准备直接绑定：** 三角片、弯曲边和四面体内核绑定真实 CompactMaterialPlan，使用其 batch、材料和元素缓冲；不再逐项传递数组或为写入切分元素视图。材料校验及元素写入宏也直接访问 plan；弯曲边扫描缓冲完成后释放。四项 AOT 重建，宏改写后二进制未变；布和四面体初始化及单步通过。拓扑准备仍手动传参，C06 保持 TODO。

**APR06 拓扑直接绑定完成：** MaterialPlan 是拓扑和工作区的真实所有者，引用原有材料拓扑；四个拓扑阶段直接绑定它，删除手写数组及尺寸参数。尺度与所有元素准备也已直接绑定，相关 AOT 已重建；布和四面体的拓扑边界与单步通过。C06 标为通过；初始化计数读回仍在，C09 继续 TODO。

**APR08 材料设备实现合并：** 尺度和元素准备共用同一 MaterialPreparation 类与 batch 原生声明，删除重复的设备类与 batch 声明；均继续绑定真实 CompactMaterialPlan。相关 AOT 已重建，布初始化及单步通过；当前文件 C08 保持通过，C09 初始化计数读回仍待解决。

**APR02/APR06 材料计算归属：** 材料校验和元素写入宏移入实际拥有材料计算的 MaterialPreparation 类，直接访问材料 plan；原三个受影响的 AOT 产物重新检查后字节未变。当前文件 C02、C06 保持通过，C09 的初始化计数读回仍待解决。

**APR09 初始化引用释放：** CompactMaterialPlan 完成准备后不再持有仅供初始化内核绑定的 batch；MaterialPlan 发布完成后释放对材料输入的引用，保留其真正拥有的拓扑输出。布单步及 scratch 生命周期已核对；初始化计数读回仍在，C09 保持 TODO。

**APR02 材料 plan 直接构造：** 删除 CompactMaterialPlan.build 工厂及先局部分配、再转存到 plan 的重复过程；资源由真实对象构造函数创建并直接绑定，调用方改为直接构造。当前 preparation.py 为 130 行，5×5 布初始化及单步通过；C02 保持通过，C09 读回仍待解决。

**APR06 拓扑输出直接访问：** 撤回先前材料对输出合并缓冲：材料对、贡献偏移和列索引按实际数据成员直接创建和写入，删除手工拼接、切片与内核偏移计算；由自动绑定传递，无手写参数表。代价是初始化多两次独立分配，内存总量基本不变，未测初始化耗时；AOT 已重建，布料拓扑边界与单步通过。之前 APR09 的“材料对输出共用分配”记录已失效；计数读回仍在，C09 保持 TODO。

**APR09 范围复核：** 按表中 C09 的具体条件，资源分配与临时引用已清理，拓扑计数读回仅在初始化且原来已有，运行及 graph 不增加 CPU 工作或 GPU 往返，因此本项标为通过。此前把“消除所有初始化读回”作为 C09 的额外条件过严；该独立的全 GPU 初始化要求仍未完成，见下一项，不能据此宣称全 GPU 初始化已完成。

**全 GPU 初始化待办：** assembly/preparation.py 仍将 GPU 生成的三个拓扑计数读回 CPU，用于按精确大小分配并确定装配任务。需要重新设计动态分配和调度，且不得将候选上限变为每帧计算量。此项未完成。

**APK01 唯一链路：** preparation_kernels.py 的尺度、三角、弯曲边、四面体、拓扑与刚体支撑均有当前调用；无旧计算路线，删除两个不再引用的拓扑尺寸符号。C01 通过，其他项目尚未检查。

**APK02 成员方法：** 材料校验、元素写入、尺度计算归 MaterialPreparation；材料对索引归 MaterialTopologyKernels 并直接访问自身材料；共享的刚体支撑位计算由两处共用，保留为通用宏。无 program → main 工厂；3 个受影响 AOT 变体重新核对字节未变。C02 通过。

**APK03 原生声明：** 所有设备缓冲和动态标量使用 TileLang 原生 T.Tensor 与 TVM Var；实际所有者的成员类型补充 Buffer、Var 联合类型，未引入包装类型或字段描述。C03 通过。

**APK04 所有权：** 材料准备直接引用 CompactMaterialPlan 的真实 batch 与材料成员；拓扑准备直接引用 MaterialPlan 的真实输出及初始化工作区。内核未复制成 arguments/state 中转对象，工作区初始化后释放；C04 通过。

**APK05 继承复用：** 材料准备与拓扑准备分别继承真实的 CompactMaterialPlan、MaterialPlan；尺度、角点、拓扑行和排序字段的原生声明由各自所有者复用，各 kernel 只声明实际使用的数据。涉及的九个 AOT 变体已核对；最终重建均未变化（其中两项在字段顺序调整后重建并通过布单步）。C05 通过。

**APK06 直接绑定：** 所有材料和拓扑内核直接使用真实所有者；共享刚体支撑宏直接使用已有数据对象，删除对关节数组的逐项传递。涉及 5 个 AOT 变体核对字节未变。C06 通过。

**APK07 静态访问：** 未发现字符串操作分派、getattr/setattr、SimpleNamespace、.get/.find 或 prepare_call；保留的字符串用于原生 dtype 与符号名。C07 通过。

**APK08 去重与边界：** 局部 jscpd（5 行、35 token）对全 src 扫描，本文件仅两处 6 行重复，分别是两个边准备内核和两个拓扑阶段的启动与边界检查；两组中间均依赖前缀扫描，不能消除一次启动而保持流程。共享刚体支撑宏已移到 BSR 支撑层，五个关联 AOT 产物字节未变；本文件约 495 行，基线 646 行。C08 通过。

**APK09 设备资源：** 所有缓冲直接由材料/拓扑所有者提供，尺度计算删除独立 maxima 中间分配与一次调用；未引入在线 CPU 计算或 GPU 往返。21×21 尺度局部计时见 APR09；外层初始化三个拓扑计数读回的全 GPU 待办仍未关闭。C09 按资源与在线往返准则通过。

**APK10 构建一致：** 9 个材料/拓扑设备入口采用自动导出，相关调用方和刚体支撑导入已同步；声明与构建清单均为 683 项，无缺失或残留，近期相关 AOT 已重新构建。无双 ABI 或兼容回退，C10 通过。外层全 GPU 初始化读回仍是独立待办。

**ABA01 唯一链路：** affine assemble 是 ABD 的现行装配入口；有无关节均为生产配置，strain_entry 在内部使用，contact_diagonal 被刚体接触调用。未发现旧求解路线或无调用函数；保留 6D 路径不在本文件。C01 通过。

**ABA02 成员方法：** AffineAssembly 继承真实 AffineBodies，局部应变计算归其成员；共享接触计算保留共用宏。两种关节配置的 AOT 产物核对字节未变。C02 通过；临时 native 数据类型仍需在 C03/C04 清理。

**ABA03 原生声明：** 删除 4 个仅用于编译的 batch/PCG/关节占位类型；真实 RuntimeBatch、PCG、Joints 以参数化构造生成所需原生 T.Tensor，实际成员类型包含 Buffer。受影响 8 个 AOT 变体核对字节未变。C03 通过。

**ABA04 所有权与视图：** 删除 8 个对既有成员的 make_tensor 重解释，按真实 batch/body 维度直接访问；inverse 按声明的 [body,row,column,world] 布局写入。现有生产 PCG 是单 world；单 world 动态与固定刚体的旧/新 ABD 输出一致（1e-6），其他 world 布局未作为已支持路径验收。两种 AOT 已重建。旧 check_affine_bsr.py 因引用已删除的 common.launch 无法运行。C04 通过。

**ABA05 真实类型继承：** 将 ABD 原生状态声明移入实际 AffineBodies 的参数化构造，AffineAssembly 继承并复用，不再在装配文件重建这些成员。两种 AOT 已重建；真实 ABD 刚体生产绑定及单步通过。C05 通过。

**ABA06 直接绑定：** ABD 装配由实际 AffineBodies 直接绑定，状态、batch、PCG 和关节字段均由真实成员访问；共享接触宏只接收调用处产生的局部数值和工作区。真实生产绑定单步通过，C06 通过。

**ABA07 静态访问：** 本文件无字符串分派、getattr/setattr、SimpleNamespace、.get/.find 或 prepare_call；dtype 字符串为 TileLang 原生类型声明。C07 通过。

**ABA08 去重：** jscpd 检出力和刚度两套相同的刚体/关节部分累加，合并为成员宏，保留求和顺序；其余命中是不同矩阵阶段的线程索引或导入，阶段间存在依赖及 warp 同步。含/不含关节的旧新输出在单 world 合成输入下 1e-6 内一致，AOT 重建；文件现 283 行，C08 通过。

**ABA09 共享缓冲复用：** 变换基在分解完成后不再使用，其共享内存原位承载逆因子，减少 4×12×12 个 float（2304 字节）；保留原同步。尝试同时复用 external/factor 时含关节样本从 23.533 增至 25.907 μs，已撤销该复用。仅复用基时同输入 graph（128 次、各 10 样本中位数）无关节旧/新 21.566/20.235 μs，含关节 22.902/22.902 μs，输出 1e-6 内一致；属局部合成样本而非整场景结论。C09 通过。

**ABA10 构建一致：** 两种关节配置 AOT 已重建，真实 ABD 调用方绑定；全部声明与清单为 683/683，无缺失或残留。旧 check_affine_bsr.py 依赖已删除 common.launch，未运行通过，单独记录为旧测试问题；未以该测试作为通过依据。C10 通过。

**ABD01 唯一链路：** AssemblyData 及 MaterialHistory 均被当前 BSR 装配、PCG 或保留的 MPM 调用，逐字段交叉核对包含材料宏；未发现无引用字段。C01 通过；字段归属和重复转存仍按后续项目处理。

**ABD02 成员方法：** 此文件只有数据声明，没有计算函数或 program/main 包装，C02 不适用。

**ABD03 类型声明：** 所有数据成员静态声明为运行时 Tensor 或原生 TVM Buffer；没有 TensorSpec、Annotated、field 元数据或动态成员补丁。C03 通过。

**ABD04 材料历史去中转：** CompactLocal 继承真实 MaterialHistory，装配直接持有该实际对象；删除另外创建的 MaterialHistoryData 和历史张量展平视图。PCG 明确限制单 world，设备核按 [element,0,component] 访问原始历史。相关 AOT 重建、布初始化和单步通过，MPM 未重测。AssemblyData 中仍有大量从 batch/接触/刚体逐项转存，C04 保持 TODO。

**ABD04 地面状态去转存：** BSR 装配直接引用 batch 真实 PlaneState；删除 AssemblyData 中四个镜像字段和四个切片视图，设备核按真实单 world 布局读取。材料/接触 12 个 AOT 变体已重建，布料有/无地面各三步通过；未测耗时、未重测 MPM。其他 batch/接触/刚体字段仍转存，C04 保持 TODO。

**ABD04 材料连接去转存：** MaterialPlan 继承真实 MaterialConnectivity，装配、支撑和 MPM 内核直接引用该对象；从 AssemblyData 删除 offsets、incidence、pairs、contributions、sources 五个镜像及赋值。16 个 AOT 变体已重建；含地面布与 6D/ABD 刚体各两步通过，MPM 仅构建未运行。其余字段仍需清理，C04 保持 TODO。

**ABD04 材料行列去转存：** MaterialConnectivity 直接持有 CSR 行列，BSR、PCG 和 MPM 支撑阶段直接访问同一材料连接对象；删除 AssemblyData 两个镜像字段及四处重复转存。符号维度更名避免与绑定名冲突；8 个相关 AOT 变体重建，布+6D/ABD 刚体各两步通过。MPM 仅构建未运行，其他 batch/接触/刚体字段仍需清理，C04 保持 TODO。

**ABD04 材料单元去转存：** 材料力/刚度及 MPM 数值内核从真实 CompactLocal.plan 读取单元拓扑，删除 AssemblyData.elements 镜像与赋值；材料历史和拓扑通过同一个实际所有者提供。5 个相关 AOT 变体已重建，带地面布和四面体各两步通过；MPM 仅构建未运行。其他 batch/接触/刚体字段仍需清理，C04 保持 TODO。

**ABD04 材料 batch 去转存：** 材料内核直接使用 CompactLocal.batch.integration 中的 aligned、integers、scalars，删除 aligned 的 AssemblyData 镜像和视图，以及材料内核专用的整数/标量声明。两个 AOT 变体重建，地面布与含阻尼四面体各单步通过。其他装配阶段仍有 batch 等字段镜像，C04 保持 TODO。

**ABD04 位置去转存：** 装配与 MPM 数值内核直接读取真实 IntegrationState.positions，删除 AssemblyData.positions 和重复切片；删掉 Assembly 无调用的 native_data 构造分支。相关 20 个 AOT 变体构建完成，地面布加 6D / ABD 刚体各两步通过；MPM 已构建但未运行，未测性能。其他接触和刚体字段仍转存，C04 保持 TODO。

**ABD04 接触和地面去转存：** 删除 AssemblyData 中 contact_data、contact_rows 和 plane_counts；内核分别读取原有 ContactHistory 和 PlaneState。相关 AOT 变体构建完成，地面布单步通过；MPM 只构建未运行，未测性能。接触和刚体仍有其他字段转存，C04 保持 TODO。

**ABD04 接触身份与权重去转存：** 删除 AssemblyData.ids / weights 和运行时切片，装配、支撑及 MPM 直接读取 ContactHistory；共享缓存路径保留局部数据。19 个相关 AOT 变体构建完成，地面布单步通过；MPM 未运行，未测性能。其他接触与刚体字段仍有转存，C04 保持 TODO。

**ABD04 接触槽位与历史去转存：** 删除 AssemblyData 的 numeric_slots、numeric_counts、keys、rank、seen、previous、free 和 free_count；对应装配核直接访问 ContactHistory。17 个相关 AOT 变体构建完成；本批未运行场景或测速。其余字段仍需核对，C04 保持 TODO。

**ABD04 控制去转存：** 删除 AssemblyData.control 和只承载该字段的 SupportControl 基类；装配及 MPM 支撑直接访问 ContactHistory.control。25 个相关 AOT 变体构建完成；未运行场景或测速。其余字段仍需核对，C04 保持 TODO。

**ABD04 装配输入去转存：** 删除 AssemblyData.inputs 和 PCG、MPM 中的切片绑定，装配内核直接读取 ContactSlots.inputs。12 个相关 AOT 变体构建完成，布料加 6D / ABD 刚体各单步通过；MPM 未运行，未测性能。其他字段仍需核对，C04 保持 TODO。

**ABD04 排序工作区去转存：** 删除 AssemblyData.corner_work / old_offsets 及 PCG、MPM 对其展平切片；接触历史直接持有所用的一维工作区和 2n 偏移数组。11 个 AOT 变体构建完成，地面布单步通过；MPM 未运行，未测性能。其他字段仍需核对，C04 保持 TODO。

**ABD04 状态计数去转存：** 删除 AssemblyData.counts / corner_counts，支撑内核直接读取 IntegrationState.status 和 RuntimeBatch.degrees。14 个相关 AOT 变体构建完成，地面布单步通过；未测 MPM 和性能。其他字段仍需核对，C04 保持 TODO。

**ABD04 游标去转存：** 删除 AssemblyData.cursor 和 PCG、MPM 的展平视图，支撑内核直接访问 RuntimeBatch.cursor。9 个相关 AOT 变体构建完成，本批未运行场景或测速；其他字段仍需核对，C04 保持 TODO。

**ABD04 仿射刚体去转存：** 删除 AssemblyData 中 body_basis、body_points、body_diagonal、body_rhs，直接读取实际刚体对象；原有 6D 分支保留。10 个 AOT 变体核对完成，布料加 6D / ABD 刚体各单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 整数与标量去转存：** 删除 AssemblyData.integers / scalars 和装配层切片，BSR 支撑、数值装配及 MPM 内核直接访问 IntegrationState。31 个相关 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 残差去转存：** 删除 AssemblyData.residual 展平视图，数值装配直接访问 PCG 原残差；删除因此变成空壳的 PublishAssemblyData。8 个相关 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 右端向量去转存：** 删除 AssemblyData.rhs，PCG 工作区唯一持有右端向量，材料、接触、刚体和发布内核直接访问。18 个相关 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 诊断去转存：** 删除 AssemblyData.error 和诊断数组切片，装配与 MPM 内核直接访问 PCG.diagnostic；删除不被当前构造路径使用的错误状态兜底。30 个 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 接触索引去转存：** 删除 AssemblyData.contact_offsets / births 及 PCG、MPM 分别创建的切片，改由 CompactLocal 持有并复用；按内核实际需要声明索引，核对 AOT 参数没有带入未使用的视图。36 个相关 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其余字段仍需核对，C04 保持 TODO。

**ABD04 本地对象去重：** 装配、材料和 MPM 数值路径统一使用同一个 local 对象，删除指向同一对象的 history 转发。核对 MPM 专用装配分支在普通工作区分配前返回，故保留其工作区分配。4 个相关 AOT 变体构建完成，地面布单步通过；MPM 和性能未测。其他字段仍需核对，C04 保持 TODO。

**ABD04 材料历史归属：** 删除 BSR 数据文件中仅供材料使用的 MaterialHistory 基类，将其两个字段直接归入 MaterialPriorData。核对数据字段和继承关系未变；未运行场景。刚体与关节字段仍有转存，C04 保持 TODO。

**ABD04 关节拓扑去转存：** 删除 AssemblyData.joint_ids / joint_offsets / joint_entries；求解器直接持有实际 Joints，零关节使用同类型的空拓扑，支撑与数值装配直接读取。13 个相关 AOT 变体构建完成；无刚体、含关节的 6D / ABD 各单步通过，MPM 和性能未测。关节数值块与刚体字段仍需核对，C04 保持 TODO。

**ABD04 关节数值去转存：** 删除 AssemblyData.joint_cross / joint_partial 及单 world 切片，直接读取 Joints 的数值块；无关节时维持原有缓冲区大小，MPM 零刚体分支也写入同一对象。6 个相关 AOT 变体构建完成；6D / ABD 有关节及无关节场景各单步通过，MPM 和性能未测。刚体字段仍需核对，C04 保持 TODO。

**ABD04 完成：** 刚体姿态、质量、逆块、模式、范围和局部贡献由刚体对象持有；无刚体的空姿态也由该对象直接持有。接触来源和末端数组由装配对象直接持有，删除 PCG 重复视图及相应转发。逐字段核对剩余 AssemblyData 字段：均为其实际分配的装配 / BSR 工作区，求解器与装配引用同一对象。相关 AOT 重建；布料、6D / ABD 关节、接触面积、MPM 有 / 无刚体各单步通过。未测性能。C04 通过。

**ABD05 继承复用：** 此文件仅保留 AssemblyData，直接继承 BsrOperator；核对 dataclass 字段集合，子类与父类没有重复声明。C05 通过。

**ABD06 直接绑定：** AssemblyData 仅持有所分配的装配工作区，PCG 的 operator 与其为同一对象；装配与 MPM 阶段直接绑定实际 owner。核对本文件及调用处没有 prepare_call、参数转发包或字段映射表；相关路径已完成单步核对。C06 通过。

**ABD07 静态访问：** 检查此文件的语法树，不存在 getattr / setattr、SimpleNamespace 或字符串键分派，字段均静态声明。C07 通过。

**ABD08 文件合并：** AssemblyData 与其 BsrOperator 基类归属同一 BSR 存储职责，已并入 solver/data.py，删除独立的 assembly/bsr/data.py；更新所有生产引用，未保留兼容转发。字段和导入核对通过。C08 通过，C09 / C10 继续核对合并后的类。

**ABD09 资源所有权：** 逐项核对普通 PCG 与 MPM 专用分支的工作区分配；它们分别在不同构造分支首次分配，数组由 AssemblyData 持有，求解器使用同一对象。已删除转存视图，本类不做设备分配或 CPU 往返，在线路径没有新增往返。C09 通过；初始化中已有的拓扑计数读回仍是独立待办，未因此宣称全 GPU 初始化完成。

**ABD10 构建一致（生产代码范围）：** src 内所有 AssemblyData 导入已改为 solver.data，旧文件及兼容转发已删除；20 个相关 AOT 变体核对完成、地面布单步通过。按仅修改 src 的要求，tests/motosim/check_membrane_geometry.py 仍引用旧模块和此前删除的 MaterialHistory，未修改且不属于本次生产代码验证。C10 在生产代码范围通过，不代表该旧测试可运行。

**ABM05 继承与数据复用：** 删除仅重复声明 factors / forces 的 MaterialData，材料阶段直接使用真实 AssemblyData；膜、弯曲、四面体是不同材料计算，未为了形式上的继承合并。两个相关 AOT 变体生成结果不变。C05 通过。

**ABM08 重复计算：** 弯曲装配移除重复的 4×3 临时梯度和传给力计算前的逐角点拷贝；四面体余子式复用公共实现。复核膜、弯曲、四面体和因子展开各有不同职责；与 numeric 合并会混合材料求值与 BSR 装配职责。两个 AOT 变体构建成功，布料单步的膜与弯曲有效因子和力逐位一致。四面体实际运行和性能尚未核对，不据此声称已验证。

**ABM09 资源所有权：** 删除膜、弯曲计算中仅用于转发的临时对象与单一调用函数；直接读取膜几何，去除多组局部复制及法向副本。输出因子、力和材料历史由已有对象持有；剩余局部张量用于计算而非重复持久分配。两个 AOT 变体编译成功，布料单步有效因子和力逐位一致；四面体运行及性能尚未核对。

**ABN05 继承与数据复用：** 删除材料、接触、刚体及发布阶段四套重复声明的数据类型，使用实际 AssemblyData 声明所需字段。6D/ABD、解析接触与四面体组合抽样 8 个 IR 构建成功；未进行性能测试。

**ABN08 重复检查：** 核对整个 src 后，保留 MPM 使用的接触交叉分支及公共接触点计算；该分支的 6D 雅可比统一使用既有 body_jacobian。删除 ContactCorner 引用包、复用公共余子式；刚体 4 个和 MPM 材料 2 个 AOT 变体编译成功，性能未测。

**ABN09 资源核对：** 地面项直接更新材料局部矩阵，删除每行临时数组及两次逐元素拷贝。接触力臂由 ContactLever 自有类型声明和计算，消除外部打包函数；接触共享 tile 与同步用于线程间复用。材料和接触 12 个变体、接触和刚体 8 个变体分别编译通过，布料单步运行通过；性能尚未测量。

**ABR01 唯一路径：** 已核查 FEM 使用常规装配；MPM 子类确实使用 indices_only 与延迟绑定，不属于过时路径，保留两者。未发现额外的旧装配实现。

**ABR02 成员流程：** `bind_stages` 执行实际 AOT 阶段绑定，`__call__` 执行实际装配序列，MPM 子类依赖延迟绑定；不是纯转发包装。

**ABR03 原生声明：** 本文件仅进行运行时编排，不声明 GPU IR 张量；原生张量声明属于相应设备核。

**ABR04 阶段记录：** 删除构造中的无用临时别名和三角片数量副本；材料核直接绑定 local.plan.tri_count，8 个 AOT 变体编译成功、布料单步通过。软体节点数、任务数和两类索引池容量改为直接由求解器提供，删除运行时多次切换 pool 的临时成员；相关 AOT 变体编译，FEM 布料和 MPM 各单步通过。材料连接数据改为直接读取 solver.material，MPM 使用 bridge.pcg.material；FEM 与 MPM 相关 AOT 共 20 个变体编译，单步通过。积分状态改为直接读取 batch.integration，45 个相关 AOT 变体编译，FEM 和 MPM 各单步通过。局部接触与材料历史改为直接读取 batch.compact_local，37 个相关 AOT 变体编译，FEM 和 MPM 各单步通过。装配数据改为直接使用 solver.data，MPM 设备核也只声明一个求解器；46 个相关 AOT 变体编译，FEM 和 MPM 各单步通过。刚体状态改为直接使用 solver.body，13 个相关 AOT 变体编译；无动态刚体场景单步通过。带动态刚体的 MPM 示例单步报 status=256、接触状态 32；同输入临时恢复刚体引用改动前代码和 AOT 后得到相同状态，说明该次改动未引入此异常，但异常本身尚未解决。地面状态改为直接读取 batch.plane_store.data；15 个相关 AOT 变体编译，地面布料和 MPM 各单步通过。接触槽和历史改为直接使用 batch.contact_slots，36 个相关 AOT 变体编译，地面布料与 MPM 各单步通过。批次改为直接通过 solver.batch 访问，48 个相关 AOT 变体编译，地面布料与 MPM 各单步通过；dt 随后已按完成记录处理。

**ABR04 所有权核对完成：** 装配对象只保留求解器及已绑定调用，不再复制 batch、刚体、材料、地面、接触、索引池和 dt。AOT 支持直接绑定 world 列表中的标量，dt 不增加 GPU 读取；相关 12 个变体编译，地面布料和 MPM 单步通过。动态 MPM 的既有 status=256 异常与刚体引用重构前一致。

**ABR05 继承：** MpmBSR 继承并复用相同索引构建，独有网格处理保留子类；装配对象无重复数据类。FEM 与 MPM 单步已通过。

**ABR06 直接绑定：** 原生阶段直接绑定 Assembly 的 solver；字段由设备声明自动导出，不再逐字段维护参数清单或 prepare_call。已重建受影响 AOT，FEM 和 MPM 单步通过。

**ABR07 静态访问：** 本文件无字符串驱动分派、getattr、setattr、SimpleNamespace 或反射；trace 名称仅用于计时标记，不控制分支。

**ABR08 重复和边界：** 文件只保留装配阶段顺序及真实 MPM 索引模式；多个显式阶段对应不同设备核及计时项，未引入字符串循环。与 PCG 合并会耦合网格 MPM 与求解器，保持独立。

**ABR09 资源：** 文件只持有一次绑定后的阶段调用，不分配或复制 GPU 张量，也不做在线主机往返；MPM 的延迟绑定保留用于其资源完成后绑定。

**ABR10 构建一致性：** 重新生成受影响 AOT，检查 683 个声明均有产物，584 个具有原生状态的变体绑定字段及顺序与声明一致；修复 4 个材料准备绑定顺序。FEM 地面和静态 MPM 单步通过。旧测试中对已删除 assembly/bsr/data.py 的导入不在本次 src 范围，未修改。

**ABS08 重复与边界：** 删除 11 个重复数据类型并使用 AssemblyData；移除无用局部别名，SupportLayout 使用明确类型。核对扫描、列查找及支撑字由 FEM/MPM/PCG 共享；与其他计算层合并会增加耦合。23 个 AOT 变体编译，地面布料与 MPM 各单步通过；改动后的三个索引 IR 可生成。

**ABS09 资源核对：** 支撑索引状态来自 solver.data 和 contact_slots.history，设备声明无重复持久所有者；order_work 与 births 作为归并排序双缓冲，arena 与 row_arena 分别管理接触及 BSR 行，shared scan/bitset 在块内同步复用。未新增在线 CPU 往返；L2 流量与运行时间未测。

**ACI01 / C01：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI02 / C02：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI03 / C03：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI04 / C04：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI05 / C05：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI06 / C06：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI07 / C07：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI08 / C08：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI09 / C09：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACI10 / C10：** 文件只有包说明字符串，没有生产流程、数据、绑定或构建声明，该项不适用。

**ACD01 / C01：** 两项均有生产调用：warp_increment 用于 DAT，key_lower_bound 用于模型准备。

**ACD02 / C02：** 均为无状态设备级公共原语，没有所属数据类。

**ACD03 / C03：** 未声明全局原生张量；原语只接收调用方缓冲。

**ACD04 / C04：** 不持有持久状态或对象。

**ACD05 / C05：** 没有重复类或可继承的数据声明。

**ACD06 / C06：** 调用方直接传入数据；没有 prepare_call 或参数展开包。

**ACD07 / C07：** 没有字符串分派、反射或动态字段访问。

**ACD08 / C08：** 两个不同功能的原语分别被多处复用，保留公共层以避免反向耦合。

**ACD09 / C09：** 仅使用线程局部标量，原子计数和结果缓冲由调用方持有。

**ACD10 / C10：** 宏嵌入调用方设备核，无独立导出；现有调用方 AOT 产物已存在。

**ACF01 / C01：** 已按导入别名扫描 src：Field 48 项、ShapeField 19 项均有使用。

**ACF02 / C02：** 两类仅声明整型索引，没有可归属成员方法的运算。

**ACF03 / C03：** 此处没有设备张量声明，只定义常量索引。

**ACF04 / C04：** 静态整数不拥有运行时数据。

**ACF05 / C05：** 两类描述不同的打包头布局，不共享状态或实现。

**ACF06 / C06：** 调用方直接使用类常量，没有转发或参数展开。

**ACF07 / C07：** 均为静态类属性，无字符串分派和动态字段访问。

**ACF08 / C08：** 两组数值分别属于不同的头布局；索引虽可重号但不代表重复字段。

**ACF09 / C09：** 没有分配、视图或数据拷贝。

**ACF10 / C10：** 未改变已使用的打包索引；设备内核直接引用这些常量。

**ACM01 唯一路径：** 核查全部几何、膜、弯曲与矩阵辅助函数均被 src 内生产代码调用；之前无调用的材料力转发已删除。

**ACM02 成员方法：** 仅服务材料历史的两个函数移入 MaterialPrior，直接使用其 batch 积分状态，不再传入 I/F 视图；其余函数操作调用方提供的局部几何或通用矩阵，无自有持久成员。材料历史核编译通过，布料单步膜与弯曲历史逐位一致。

**ACM03 / C03：** 通用设备函数没有独立的全局张量声明。

**ACM04 / C04：** 几何及矩阵缓冲由调用方持有，本文件不持久保存状态。

**ACM05 / C05：** 剩余函数无共同对象状态，无需虚设继承层。

**ACM06 / C06：** 其余计算直接接收所需局部矩阵或向量，无准备调用、字段展开或转发对象。

**ACM07 / C07：** 无字符串分派、反射和动态字段访问。

**ACM08 / C08：** 膜几何和切向系数仅供材料装配使用，合并回该模块；通用 dot、叉乘、余子式、行列式和对称索引保留共享。补偿差积不替换为普通叉乘以保留精度。

**ACM09 / C09：** 剩余函数无持久分配或独立状态；局部矩阵由调用方持有。

**ACM10 / C10：** 材料和历史 3 个 AOT 变体已重建，布料单步材料因子、力、历史均逐位一致；旧 tests/motosim/check_membrane_geometry.py 仍从旧位置导入，按只改 src 范围未修改。

**ACP01 阶段记录：** topology 用于 world 初始化；tensor_members 与 snapshot_storages 用于图捕获的状态恢复及 MPM，均有实际调用，不按死代码删除。

**ACP02 成员方法：** 接触拓扑初始化移入 World，直接使用 self.n，删除二次张量转换；其余两个函数处理调用方提供的张量或图，尚需后续核查反射。地面布料创建及单步通过。

**ACP03 原生声明：** 剩余代码只处理运行时状态备份，没有设备 IR 或张量布局声明。

**ACP04 阶段记录：** StorageSnapshot 持有按底层存储去重的备份并负责恢复，三个图捕获流程不再重复写恢复循环；GPU 别名恢复抽查通过。备份与对象图反射随后已删除，见 ACP07。

**ACP05 继承：** StorageSnapshot 只有一种语义，不引入无共享行为的基类。

**ACP06 直接调用：** 状态备份与恢复直接通过 StorageSnapshot 构造和成员方法进行，不存在 prepare_call 或内核参数包；反射发现问题单列 C07。

**ACP07 静态访问：** AOT 设备图直接捕获，不预运行或回滚，删除整个对象图反射、StorageSnapshot 及仅为其传递的 MPM 状态接口；固定图和设备循环的布料/静态 MPM 测试中捕获前后抽查状态相同、各回放一帧成功。仅覆盖所测配置。

**ACP08 / C08：** 无重复路径：拓扑归 World；图捕获不再有备份、恢复及状态列表辅助文件。

**ACP09 / C09：** 去除图捕获前后的全部 GPU 状态克隆和恢复；捕获本身不执行图，未引入 CPU/GPU 状态往返。

**ACP10 / C10：** src 全量搜索无旧导入；固定图和设备循环分别在布料、静态 MPM 上验证捕获与单帧回放。布料捕获后回放一帧与普通执行逐位一致；其他场景与平台未验证。

**ACP01 / common/preparation.py：** Order、Scan、unique 和 Initialization 均有实际模型、接触或 MPM 调用；没有因名称相似而删除仍使用的 GPU 处理。

**ACP02 / common/preparation.py：** 删除按字符串和 lambda 转发的通用 get；树、查询计划和宽树分别由 Initialization 的明确成员方法及各自缓存管理。相同模型双 world 输入、树和计划复用正常，FEM 与静态 MPM 单步通过。

**ACP03 / common/preparation.py：** Order 和 Scan 的原生结果在真实类型中以 T.Tensor 声明，未引入另一个描述语言；运行时使用相同结果成员。

**ACP04 / common/preparation.py：** 明确声明输入模板、树、查询、宽树和材料计划各自的类型与所有权；各缓存只持有构建结果，求解器实时状态不放入共享缓存。

**ACP05 / common/preparation.py：** 排序、扫描和初始化缓存职责不同，未构造无共享行为的基类。

**ACP06 / common/preparation.py：** 排序和扫描直接执行实际设备核；单次入口创建必要工作区并返回结果，已删除缓存通用回调转发。初始化身份的动态反射单列 C07。

**ACP07 / common/preparation.py：** 初始化身份直接读取类型声明的模型与接触成员，删除 vars、asdict、hasattr 与字典 get；使用整数位置表示可选字段，dtype 使用类型对象。相同输入复用、接触参数及可选字段变化区分均验证，多 world 与静态 MPM 单步通过。统计名称和物理单位仍是数据，不用于操作分派。

**ACP08 / common/preparation.py：** 合并 Order 与 Scan 相同原生结果声明到共同基类；两种多轮流程各自保留。设备源码与运行时编排分离，避免运行时导入编译器。257 项扫描与排序抽查通过。

**ACP09 / common/preparation.py：** Scan 构造时建立扁平视图并复用前缀层已有视图，调用时不再反复创建视图；原位和非原位的一维、多行及多层扫描抽查通过。初始化缓存仅用于场景构建，不增加 outer 主机往返；性能未测。

**ACP10 / common/preparation.py：** 核对生产调用已使用明确缓存方法；相同模型 multiworld 复用，以及地面布料与静态 MPM 图捕获/单步通过。未跑全场景及性能测试。

**ACPK01：** 排序、扫描和唯一化入口均由 common.preparation 的真实工作流调用；packed 与 rows 对应不同数据类型和布局，保留。

**ACPK02：** 10 个无状态设备入口直接声明为 T.prim_func 并去掉 program 后缀，没有 program/main 双层；排序和扫描计算由共享设备宏实现。10 个 AOT 变体编译，257 项扫描和排序抽查通过。

**ACPK03：** 设备入口直接以 T.Tensor 声明，未引入自制张量描述。

**ACPK04：** 设备原语无持久对象或重复数据所有权。

**ACPK05：** 无状态设备入口没有可共用实例状态，无需虚设基类。

**ACPK06：** 设备入口直接调用共享宏，所传参数是实际输入输出和扫描宽度，不存在 prepare_call 或转发包。

**ACPK07：** 没有字符串驱动流程、反射或动态字段访问。

**ACPK08：** packed/rows 的排序合并共用宏；单行/多行扫描共用 tile，保留不同入口以匹配各自布局和参数。

**ACPK09：** 排序共享块、扫描共享块及输出由对应设备核或调用方持有，不创建持久重复数据；未测性能。

**ACPK10：** 10 个直接设备入口已重建并核对运行时调用；257 项扫描和排序通过，其他场景未全测。

**ACR01 / common/runtime.py：** 图捕获所需的整存储别名追踪已随旧备份链路删除；TVM tensor view 持有源存储，切片及重解释在源引用释放后仍可读取。保留实际生产使用的张量、流和设备图路径及性能诊断接口。

**ACR02 / common/runtime.py：** Graph 的捕获、结束、撤销和回放改为对应原生操作，删除 native Graph.call 的字符串 operation 分派；条件模式以枚举整数传递。重建 TVM 原生 runtime，固定图、条件循环和静态 MPM 图单步通过。

**ACR03 / common/runtime.py：** 此文件封装 TVM 运行时张量及设备流，无 TileLang 原生设备核声明；对应编译产物由 storage_kernels 等设备文件声明。

**ACR04 / common/runtime.py：** 张量视图直接由 TVM 持有源存储，不再创建 Python 根存储别名；Stream 与 Graph 成员显式声明类型。释放原始张量后的切片/重解释视图读取通过。

**ACR05 / common/runtime.py：** Tensor 直接继承 TVM 的真实张量类型；流、图、设备属性职责不同，没有人为创建重复基类。

**ACR06 / common/runtime.py：** 删除以名称和可变参数转发分配/视图的 `_tensor`，调用点直接使用 TVM 原生接口；删除 `globals()` 字符串查找设备。分配、切片、类型视图与设备属性已核对。TVM FFI 注册名称及动态 dtype 的使用属于下一项静态访问审查。

**ACR07 / common/runtime.py：** 已移除运行流程字符串分派及 `globals()` 动态成员查找；20 处 native 注册表查询均为 TVM FFI 必需的固定名称，不根据运行字符串选择流程。ContextVar.get 是实际上下文读取，不是字符串字段访问；dtype 映射仅按实际张量类型选对应设备核。

**ACR08 进行中 / common/runtime.py：** 设备转换统一为 `_device`，删除两处重复转换；zeros/ones 和对应 like 接口直接分配并填充，去除 `**options` 转发。复核 CUDA 设备及四种分配结果。文件相对 HEAD 仍净增 29 行，重复与整体瘦身尚需继续，C08 保持 TODO。

**ACR08 / common/runtime.py：** 检查分配、视图、流与图实现及相关文件：去掉设备转换重复和分配转发，其他操作分别对应不同功能。固定 dtype 映射取代原字符串核分派；与删除的 arguments.py、launch.py 及修改的 runtime.cc 一起，相对 HEAD 净减少 142 行；runtime.py 自身仍净增 29 行。未合并职责不同的文件。

**ACR09 / common/runtime.py：** 视图由 TVM 持有源存储，不复制；空张量复制和导出跳过无数据的设备同步/复制，保留形状检查。非空 `.numpy()` 和 CPU 输入复制是显式主机传输；clone、stack 和 cat 分配独立结果，不能以 view 替代。空复制、导出和不匹配输入已核对。

**ACR10 进行中 / common/runtime.py：** runtime_support 增量构建通过；src 已无旧快照调用。但 tests/performance/check_native_runtime.py 等仍引用已删除的 snapshot_storages 和 Tensor.allocation；当前只改 src 的范围下不能将调用方一致性标为通过。

**ACR10 继续 / common/runtime.py：** 加载时校验的 runtime.so 哈希通过；固定图捕获/回放通过，生产代码使用的 20 个 TVM FFI 名称均已注册。旧测试仍引用已删除的快照及 allocation 接口，C10 未通过。

**ACR10 / common/runtime.py：** 在用户限定的 src 范围内核对构建、生产调用和 FFI 注册通过；仓库外部旧测试仍依赖删除的快照接口，未被修复或验证。该项勾选仅覆盖生产源码及所测构建，不代表旧测试通过。

**ASK01 / common/storage_kernels.py：** fill/copy 由运行时张量使用；cast、range、gather 由模型和接触初始化调用；没有旧路径或未使用的核系列。具体变体仍需分别核对。

**ASK02 / common/storage_kernels.py：** fill、copy、cast、range、gather 删除 program→main 工厂，直接声明 TileLang prim_func；31 个变体已重建。非连续填充/复制、range、cast 和 gather 核对通过。

**ASK03 / common/storage_kernels.py：** 参数直接声明为 TileLang handle / Tensor 并用 match_buffer 建立原生缓冲区；无自制张量规格。

**ASK04 / common/storage_kernels.py：** 设备核无跨调用持久状态或数据容器。

**ASK05 / common/storage_kernels.py：** 无数据类或适合继承的重复所有者。

**ASK06 / common/storage_kernels.py：** 入口直接接收设备核参数；没有 prepare_call、展开参数包或字符串转发。

**ASK07 / common/storage_kernels.py：** dtype 是编译期类型选择，运行过程无字符串 operation 分派或动态成员访问。

**ASK08 / common/storage_kernels.py：** 删除五层工厂，文件 148→116 行；连续和非连续分支分别避免整除或支持步长，不应合并为较慢的单一路径。

**ASK09 / common/storage_kernels.py：** 核直接读写调用方缓冲区，无额外分配、CPU 往返或中间全局缓冲区。

**ASK10 / common/storage_kernels.py：** 31 个设备核变体重建；AOT 清单 683 项与声明一致，无旧名称；非连续复制/填充和 range、cast、gather 运行通过。

**ACT01 / common/types.py：** GeometryState、ContactPair、ContactModel 均有当前接触生产核调用；尚不能直接删除。是否存在临时打包以及成员类型不完整，在后续项目继续处理。

**ACT02 进行中 / common/types.py：** 接触发布直接复用 ContactPair，删除一次 ContactGeometry 临时创建与两组四元素局部拷贝；读取方只读取这些数组。相应两个 AOT 变体已重建。三个临时记录的所有权和成员方法仍需继续核对，C02 暂不勾选。

**ACT02 / common/types.py：** 本文件只声明数据，不包含设备核工厂或可迁移的计算方法。ContactPair 与 ContactGeometry 合并为继承关系，发布直接使用同一对象；6 个相关设备核重建时均复用原二进制。剩余临时对象和所有权归 C04 继续审查。

**ACT03 / common/types.py：** 两个剩余记录只引用已有 TileLang Buffer，不创建张量；清除所有 Any，记录 Buffer、可空缓冲和实际 response 四元组类型。接触对的表达式与缓冲类型在 contact/views.py 静态声明。

**ACT04 进行中 / common/types.py：** 删除 ContactModel：历史更新、响应发布、接触新建均直接访问实际 owner；删去历史核从未读取的 BodyPrior、重复传递同一 owner 的参数，以及为 response 组装的临时元组。涉及的 6 个 AOT 变体已重建。GeometryState 仍按 world 创建切片记录，C04 保持 TODO。

**ACT04 继续 / common/types.py：** 响应发布不再构造 GeometryState；剩余状态删去无读取方的 keys 切片及接触历史路径未使用的 dat_geometry 参数。涉及 10 个接触和 DAT 变体重建通过；其余路径仍使用 world 切片记录，C04 尚未完成。

**ACT04 继续 / common/types.py：** DAT 直接访问 owner.Geometry，GeometryState 不再转发几何缓冲；删除预测核中未读取的 Settings 缓冲及 world 切片，去除 PairAcceptance 的 I/F/gamma/n/bodies 转发属性。四个 DAT 变体已重建；其余几何切片对象仍待处理。

**ACT04 继续 / common/types.py：** GeometryState 复用已有 WorldBuffers 成员，不再重复声明整数、标量和位置；历史接触宏直接读取所属对象，删除四个重复缓冲参数和一个 owner 别名。8 个相关 AOT 变体与原编译结果一致并复用；world 临时记录仍存在，C04 继续 TODO。

**ACT04 继续 / common/types.py：** 最后一个类型 GeometryState 属于接触模块，归并到 contact/views.py，删除空转发文件；历史宏减少重复传入的四个缓冲与 owner 别名。8 个受影响核均复用原编译结果。GeometryState 仍是临时 world 记录，C04 不勾选。

**ACT04 继续 / common/types.py：** 响应几何直接从现有 owner 读取设置及输出缓冲，删除 GeometryState.settings 和响应缓冲二元组的临时转发；四个相关 AOT 变体已重建。world 切片记录仍存在，C04 未完成。

**ACT04 / common/types.py：** GeometryState 与 ContactModel 均已删除，接触及 DAT 核通过 owner 访问原有缓冲和 world 索引；没有复制状态用于下一层展开。

**ACT05 / common/types.py：** ContactPair 继承 ContactGeometry 复用几何数据；旧类型文件已删除。

**ACT06 / common/types.py：** 设备几何计算直接访问 owner，删除 ContactModel 和 GeometryState 参数包及相应转发。

**ACT07 / common/types.py：** 已删除类型文件；相关调用不使用字符串字段查询或字符串流程分派。

**ACT08 / common/types.py：** 删除空的 common/types.py，接触对公共数据归并至 contact/views.py；不是复制一套实现。

**ACT09 / common/types.py：** 原缓冲依旧由 owner 持有，world 采用原生视图，无新的设备缓冲或 CPU 数据传输。

**ACT10 / common/types.py：** 36 个受影响 AOT 变体已重建；布料及布料加解析球体图模式各运行一步。完整抓取与性能未在此次验证。

**ACV01 / common/viewer.py：** Viewer 是交互显示和驱动入口；serve 被 scripts/simulate.py 调用，保留真实入口。未发现独立旧实现；操作分派在后续项目处理。

**ACV02 / common/viewer.py：** 交互事件对应 Viewer 的实际成员方法，在仿真线程调用；serve 是 CLI 的生命周期入口。队列顺序和设置操作已核对。

**ACV03 / common/viewer.py：** 仅为主机端 Viser 交互，不声明 TileLang 设备核；Viewer 状态在初始化处标注实际类型。

**ACV04 / common/viewer.py：** 交互状态由 Viewer 自有；队列存放线程间待执行的成员方法，材料基准副本用于避免反复缩放叠乘。

**ACV05 / common/viewer.py：** 单个 Viewer 无同职能类或重复数据基类。

**ACV06 / common/viewer.py：** 直接调用 Viewer 成员和 AOT 核，没有 prepare_call 或用于解包的参数包。

**ACV07 / common/viewer.py：** 删除 run/step/reset 等字符串分派；回调入队成员方法，剩余字符串仅为界面文本和 Viser 路径。

**ACV08 进行中 / common/viewer.py：** 删除六个只在初始化时用于注册回调的控件成员，直接注册事件；Viser GUI 自身持有控件。当前 227 行，相对 HEAD 的 206 行仍增加 21 行，C08 暂不勾选。

**ACV08 继续 / common/viewer.py：** 拖拽所需 particle_flags 在初始化时取得 GPU 张量，后续直接复用，避免从 CPU 模型数据每次拖拽重复转换；单 world 标志核对与 Viewer 空闲更新通过。C08 的代码行数仍增加，继续待办。

**ACV08 继续 / common/viewer.py：** 拖拽标志改为 World 已有整数缓冲的零拷贝视图，删除额外的设备标志副本；已核对视图内容及 Viewer 空闲更新。材料基准仍需独立保存以抵御原数据原位修改。文件行数仍增加，C08 继续待办。

**ACV08 继续 / common/viewer.py：** 拖拽核直接读取 World 已有打包整数缓冲的粒子标志，删除 Viewer 的整组 flags 视图和字段转发；设备核已重建，单点拖拽力核对通过。初次重建因误改同文件另一签名失败，已恢复并重建成功。文件 227 行仍比 HEAD 多 21 行，C08 继续待办。

**ACV08 继续 / common/viewer.py：** graph 配置在 Viewer 创建时持有，不再每次 update 重复传入并赋值；src 中唯一调用方已同步。语法检查通过。仍比 HEAD 多 20 行，C08 保持 TODO。

**ACV08 / common/viewer.py：** 检查材料、选取、拖拽和主循环均有独立用途；已消除字符串分派、仅初始化使用的控件字段、重复配置转发及标志缓冲副本。该文件 226 行，较 HEAD 206 行净增 20 行，主要来自显式成员方法及类型，不把净增记为删行；全局瘦身目标尚未证明。

**ACV09 进行中 / common/viewer.py：** 材料缩放时跳过空材料的 clone、缩放和更新，保留有材料的独立基准；空四面体的布料缩放结果已核对。非空材料仍先复制缩放、再由 World.update_material 复制，重复数据流尚未消除，C09 继续待办。

**ACV09 / common/viewer.py：** World.update_material 在唯一一次所有权副本上直接缩放刚度；Viewer 传入原始材料基准，删去缩放前的临时 clone。空材料仍跳过；两次不同倍率、基准不变和非法更新不污染状态已核对。

**ACV10 / common/viewer.py：** CLI serve 入口保留；drag_force AOT 与生产调用同步，材料缩放及事件执行已作针对性检查。旧 tests/performance/check_model_preparation.py 仍使用早已删除的位置参数接口，不属于本轮 src 修改范围。未做完整 GUI 或性能回归。

**AVW01 / common/views.py：** GeometryState 删除后 WorldBuffers 仅剩 SoftState 一个子类，移除无复用价值的基类并将三个字段归入真实类型；其余三个视图/局部数组函数均有生产调用。SoftState 字段顺序和构造已核对。

**AVW02 / common/views.py：** 视图与局部数组是无状态的通用 TileLang 构造，不属于某个数据对象；无 program/main 工厂。

**AVW03 / common/views.py：** 无持有设备缓冲的类或设备核声明。

**AVW04 / common/views.py：** 无持久数据或状态所有权。

**AVW05 / common/views.py：** 移除仅有单一子类的 WorldBuffers，字段直接属于 SoftState。

**AVW06 / common/views.py：** 函数直接使用传入的缓冲和形状；无 prepare_call、参数包或字段转发表。

**AVW07 / common/views.py：** 无字符串操作分派或动态成员查询；dtype 是 TileLang 的类型输入。

**AVW08 / common/views.py：** 删除无复用基类；view 与 leading_slice 分别负责原生视图和批次切片，不复制实现。

**AVW09 / common/views.py：** 视图引用原缓冲而不分配或复制设备数据，local_arrays 按实际请求分配设备局部数组。

**AVW10 / common/views.py：** SoftState 的字段顺序和构造已核对；584 个 AOT 状态绑定字段顺序与清单一致，一个代表核成功解析。未运行全场景。

**ACI01–ACI10 / contact/__init__.py：** 仅有包说明，无代码、状态、设备核或构建接口。

**AAD01 / contact/affine_dat.py：** 五个设备核均由 ABD 关节 DAT 生产调度使用；path 仅使用 reset=True，删除从未调用的 False 变体和参数，调用方改为直接绑定。唯一变体已重建，类型导出同步。

**AAD02 / contact/affine_dat.py：** JointRows.store_row 绑定为真实成员方法，删除两处显式重复传入自身；两种行生成核的 AOT 指纹均不变。point_motion 是对全局和 shared 两种不同路径缓冲的无状态几何计算，保留为公共宏。

**AAD03 / contact/affine_dat.py：** 原生缓冲和标量直接通过 T.Tensor、Var 声明；owner 是具名 DualStateLocalPCG 类型，没有 TensorSpec、Annotated 或字段描述语言。临时 owner 的重复构建在 C04 继续核查。

**AAD04 进行中 / contact/affine_dat.py：** 核对五个生产核的绑定字段为 4–26 项；编译期 owner 由 DualStateLocalPCG.native 建立多层临时对象，仍是待消除的转发构建。shared 路径缓存是行计算实际复用的设备数据，不能按临时拷贝直接删除。C04 保持 TODO。

**AAD04 继续 / contact/affine_dat.py：** path 的唯一编译配置改为类中静态声明，删除每次导出重新构建 owner 的 _configure；AOT 变体已重建。DualStateLocalPCG.native 仍构造临时嵌套对象，C04 继续待办。

**AAD04 继续 / contact/affine_dat.py：** 删除 4 个没有引用的维度别名并清理 59 处冗余成员括号；5 个核的绑定字段与已有 AOT 清单一致。编译期临时 owner 嵌套构建仍存在，C04 未完成。

**AAD04 修正 / contact/affine_dat.py：** 上次机械去括号误将三处 T.serial 调用改坏；已恢复，五个核均成功解析，AOT 输入指纹与已构建产物一致。此前仅检查绑定字段不足以发现该错误；C04 仍待处理。

**AAD04 继续 / contact/affine_dat.py：** path 与 publish 使用同一 AffinePath 基类声明路径缓冲，删除一组重复的原生声明；两核绑定顺序变更后已重建。DualStateLocalPCG.native 的临时对象仍存在，C04 保持 TODO。

**AAD04 继续 / contact/affine_dat.py：** 五个核共用 AffinePath 的路径缓冲与维度声明，删除剩余三份重复定义。初次构建发现 nq 未绑定，统一到公共维度后 3 个受影响核重新构建通过。尚未做完整 ABD 场景或性能验证；临时 owner 构造仍在，C04 继续待办。

**AAD04 继续 / contact/affine_dat.py：** 对统一路径声明后的真实生产绑定做最小核对：两个关节相连 ABD，分别使用解析球体与三角网格、地面，图模式各运行一步成功。该检查不证明完整抓取、长程稳定或性能；编译期 owner 临时对象仍需清理。

**AAD04 继续 / contact/affine_dat.py：** 解析几何核只读取 shape_geometry、length_scale 和 dat_gamma 等模型整数，不使用 DAT 候选区；改用已有 batch.integration.integers，移除该核编译期 Refinement 对象及对应数据绑定。对两个关节球体核对两份共有整数并运行图一步通过；其余 owner 嵌套尚未清除，C04 继续 TODO。

**AAD04 继续 / contact/affine_dat.py：** coverage 直接绑定 batch 持有的 SearchCache 和模型整数，去除仅用于访问缓存的临时 Refinement 对象；删除 Refinement.native 的 coverage 变体。已重建并用双刚体关节网格场景运行图一步。其他核的编译期嵌套 owner 仍在，C04 未完成。

**AAD04 / contact/affine_dat.py：** 运行时 Path 和接触数据由 JointBlockAcceptance、batch 及搜索缓存各自持有，五核直接绑定已有缓冲；shared 缓存是核内实际复用。编译期 DualStateLocalPCG.native 符号对象仍待 C06 清理，此勾选不代表已删除它。

**AAD05 / contact/affine_dat.py：** 五个核共用 AffinePath 路径声明，行生成复用 JointRows 的行存储及写入方法；不再各自重复声明 Path。

**AAD06 进行中 / contact/affine_dat.py：** 五个生产核直接绑定 JointBlockAcceptance；但编译导出仍通过 5 处 DualStateLocalPCG.native 构造象征性的多层对象，并手动指定各字段子集。需要改掉这条编译期构造链，不能因运行时无复制而将 C06 勾选。

**AAD06 继续 / contact/affine_dat.py：** 三处手动重复的 world 切片形状、偏移和 dtype 改用已有 leading_slice；rows 与 primitive 的 AOT 指纹不变。DualStateLocalPCG.native 嵌套符号构造仍在，C06 继续 TODO。

**AAD06 继续 / contact/affine_dat.py：** path 与 publish 共用一份静态状态声明，避免重复构造同一个状态布局；两核 AOT 指纹均未变化。DualStateLocalPCG.native 的手工嵌套构造仍在，C06 继续 TODO。

**AAD06 修正 / contact/affine_dat.py：** 撤回共享 _status：它只是新增一层编译期占位引用，没有消除临时 owner 或减少运行时工作，不符合本次清理目标。两核生成指纹未变。C06 继续 TODO。

**AAD06 继续 / contact/affine_dat.py：** rows 的状态与 DAT 符号声明直接共用路径所属 world 维度，删除重复 _shape_worlds_0 别名；受影响核已重建。编译期 DualStateLocalPCG.native 仍需进一步处理。

**AAD06 继续 / contact/affine_dat.py：** 删除 rows 和 primitive 中 9 个只使用一次的维度别名，直接使用 TileLang 动态维度；两个 AOT 内核的指纹均未变化。编译期嵌套 native 对象仍在，C06 保持 TODO。

**AAD06 清理 / contact/affine_dat.py：** rows 与 primitive 的关节迭代状态初始化收归实际持有这些成员的 JointRows，删除两处重复写入；只传世界和线程索引。两个受影响的 AOT 内核已重建，尚未做运行或性能回归。嵌套 native 构造仍在，C06 保持 TODO。

**AAD06 核对 / contact/affine_dat.py：** 合并初始化后，球/胶囊与网格-布料两个关节 DAT 场景各执行一次 graph step；均未报错。原测试脚本仍使用已删除的导入及旧 SolverSettings/ModelData 接口，此核对直接使用其场景参数和当前接口，不代表完整轨迹或性能通过。C06 的编译期嵌套构造仍待处理。

**AAD06 继续 / contact/affine_dat.py：** 删除 path 和 rows 中各一处仅用于转交的维度别名；两核重建指纹未变。此项仍有编译期嵌套构造，保持 TODO。

**AAD06 参数核对 / contact/affine_dat.py：** 检查五个 AOT 导出的实际字段及核内访问；其 owner 分支中的状态、刚体、几何、平面和覆盖缓冲均有使用，不能仅通过删除参数解决嵌套对象问题。C06 保持 TODO。

**AAD06 继续 / contact/affine_dat.py：** 接触点运动宏直接返回标量，删除输出参数和 rows 路径的单元素临时缓冲；两个调用点按原来的运算顺序使用该值。两核已重建；未进行完整数值或性能回归，C06 的嵌套构造仍待处理。

**AAD06 继续 / contact/affine_dat.py：** 接触行原始系数改为直接使用局部标量，JointRows.store_row 不再接收单元素数组；清理两个调用点的临时缓冲。两核已重建；未完成数值及性能回归，C06 的编译期嵌套构造仍待处理。

**AAD06 核对 / contact/affine_dat.py：** 标量传参改动后，球/胶囊和网格-布料关节 DAT 各运行一次 graph step，均未报错；这不证明接触激活帧的数值一致性或完整轨迹。编译期对象链尚存，C06 保持 TODO。

**AAD06 继续 / contact/affine_dat.py：** 接触行生成直接复用 warp 已选出的两个顶点索引，删除重复的局部顶点数组及赋值；地面分支的第一个索引来自同一候选，第二区分支保持 -1。rows 内核已重建，尚未进行完整数值或性能回归；C06 的编译期对象链仍未完成。

**AAD06 继续 / contact/affine_dat.py：** coverage 删除仅转交一次的两个维度别名，保留被多处使用的顶点维度；AOT 内核指纹不变。编译期对象链仍在，C06 保持 TODO。

**AAD06 接触运行核对 / contact/affine_dat.py：** 以模型打包前设置的下落初速度运行 18 帧，球/胶囊场景最多生成 2 条关节接触行，网格-布料场景最多生成 219 条；两场景最终 status 第三项为 0。未与旧内核逐行对照或做性能回归，C06 仍未完成。

**AAD06 继续 / contact/affine_dat.py：** 对关节矩阵直接取已有局部数组的首片视图，删除两处 3×3 复制和临时矩阵；path 内核已重建，revolute 场景一步状态无错误。prismatic 路径、寄存器及性能尚未核对；编译期对象链仍在，C06 保持 TODO。

**AAD06 求逆核对 / contact/affine_dat.py：** 局部矩阵视图改动后，移动关节场景执行一次 graph step，错误状态为 0；尚未比较寄存器、性能或完整轨迹。C06 保持 TODO。

**AAD06 资源核对 / contact/affine_dat.py：** 从改动前后 AOT 产物提取内嵌 CUDA ELF，cuobjdump 显示 path_kernel 寄存器由 118 降至 112，双方 stack/shared/local 均为 0；未测执行时间。C06 的编译期对象链仍未完成。

**AAD06 继续 / contact/affine_dat.py：** 四元数旋转矩阵直接写入后续使用的局部数组视图，删去中间矩阵和拷贝。path 内核已重建，前后寄存器均为 112、stack/shared/local 均为 0；旋转和移动关节各一步错误状态为 0。完整数值及耗时仍未对照，C06 保持 TODO。

**AAD06 继续 / contact/affine_dat.py：** SearchCache 的 coverage 编译声明改由其参数化类型提供，删除原先用 `__new__` 伪造缓存实例的路径；运行时仍绑定现有的 search_cache.coverage。coverage AOT 构建指纹未变；对照现有 manifest 的 583 个变体，字段列表均一致。DualStateLocalPCG 等编译期对象仍未消除，C06 保持 TODO。

**AAD06 继续 / contact/affine_dat.py：** DualStateLocalPCG 的编译声明使用实际求解器和 batch 类型的子类型，删除原先通过 `__new__` 伪造求解器、batch、local 和 PCG 实例的代码；运行时调用仍绑定真实实例。五个 affine DAT 内核及 joint DAT 共 191 个变体的 AOT 指纹未变；另对照已有 manifest 的 583 个变体，绑定字段列表一致。SoftState 和 Refinement 的编译期对象及 native 构造仍待处理，C06 保持 TODO。

**AAD06 复审更正 / contact/affine_dat.py：** 撤回上述两个参数化子类改法：它们只是把编译期伪造实例换成仅供导出的子类，仍保留同样的临时状态和 native 转发，还增加类定义，不符合去包装和缩减代码要求。原有声明已恢复；C06 继续 TODO。

**AAD06 继续 / contact/affine_dat.py：** point_motion 收归 AffinePath；使用全局路径时直接读取成员，shared 缓存作为局部输入传入，未添加转发对象。rows 和 primitive 的 AOT 指纹均未变。编译期 native 对象链仍未删除，C06 保持 TODO。

**AAD04 复核 / contact/affine_dat.py：** 补齐本文件类内所有原生 Buffer、Var 和维度成员的静态类型标注；AST 核对本文件类内无未标注赋值。C06 的编译期对象链仍待处理。

**AAD04 撤销通过 / contact/affine_dat.py：** C04 禁止只为导出构造临时状态；五处编译期 owner 链仍存在，原勾选只核对了运行时，不符合完整准则。重新标记 TODO。

**AAD07 / contact/affine_dat.py：** 核对静态访问：未发现 getattr、setattr、hasattr、SimpleNamespace、字符串分派或按字段名拼接；保留的字符串是 TileLang 类型、符号、舍入模式和已有 AOT 构建策略。模块末尾由既有 export_methods 自动导出成员，不属于运行时字符串分派。C04 和 C06 的编译期临时对象仍未解决。

**AAD08 / contact/affine_dat.py：** 使用 jscpd 对当前 src 做 4 行、30 token 精确重复扫描；求逆及状态检查已合并，三维点积复用已有数学函数，路径初始化删除重复写入。剩余一处匹配是两种接触分支各自的一条地面 bound 表达式，整数表来源不同，额外函数只转发局部参数，保留原位。affine_dat 负责约束几何，joint_dat 负责局部 simplex 与传播，保留独立模块。AOT 和性能核验列入 C10，C04/C06 仍待处理。

**AAD09 / contact/affine_dat.py：** 核对全部局部、shared 分配及切片：shared Path 被每个 block 的接触行反复读取；局部矩阵、点与区间分别参与当前核的不同计算；leading_slice 是视图。已删除路径初始化重复写入并复用 coverage 读取，未新增在线 CPU 往返或同步。coverage 前后生成的 SASS 相同，均 40 寄存器、无 shared/local/stack；这不代表运行时间已测。构建与其他核资源核对仍属 C10。

**AAD08/AAD09 更正 / contact/affine_dat.py：** 路径初始化一次写出改动使寄存器数从 112 上升至 116，已撤回；保留合并求逆和删除不可达类型 3 分支。重新编译后为 106 寄存器，stack/shared/local 均为 0；未实测耗时。上方关于删除初始化重复写入的记录不再反映当前代码。

**AAD02/AAD03 撤销通过 / contact/affine_dat.py：** 复核发现 path、rows 等核方法和原生 Buffer 声明仍属于编译期 Path/Rows 等类，而真实运行时所有者是 JointBlockAcceptance；目前通过 AOT 绑定将两套类接起来，尚未满足在真实所有者上声明并直接实现的要求。C02、C03 重新标为 TODO；此前只核查静态类型与方法写法，范围不足。

**AAD05 补充 / contact/affine_dat.py：** 路径矩阵与关节行使用同一个 nq 形状变量，删除独立同名声明；五核 AOT 已重建，rows 与 primitive 寄存器/stack 不变，常量区各减少 4 字节。未测耗时。

**AAD05 补充 / contact/affine_dat.py：** Path.Rows 与 Publish.JointPrevious 复用关节行已有 Buffer 声明，字段名和形状保持一致；两项 AOT 构建指纹均未变化。

**AAD10 / contact/affine_dat.py：** 当前五个内核均已重新运行 AOT 构建，构建指纹与 manifest 一致；导出字段和运行时绑定字段逐项相同，产物由 manifest 指定和校验，无旧接口兜底。两刚体 primitive 最小场景 graph 完成 1 帧、错误码 0；未作完整轨迹或性能回归。编译期临时对象、方法与真实所有者未合并，仍分别记录在 C02/C03/C04/C06。

**AAD05 / 刚体状态归属：** 原 BodyStateStorage 与运行时 BodyRuntime 的共同字段合并为真实共享父类 BodyState；编译维度延迟创建，运行时不反向导入编译模块。刚体、关节和 affine 内核引用同一基类；583 个 AOT 变体绑定字段与现有 manifest 相同。仍存在编译期临时实例，C04/C06 未通过。

**AAD05 补充 / 关节块共享字段：** JointBlockAcceptance 与相关 DAT 内核继承同一个 JointBlockState，字段类型只声明一次；内核仍直接声明原生 Buffer。583 个现有变体的绑定字段一致，五个 affine DAT 内核和两个关节求解代表变体构建指纹不变。编译期临时 owner 与方法归属问题仍未完成。

**AAD02 继续 / 接触点路径计算：** point_motion 移入真实 JointBlockState，普通 Python 静态循环生成表达式，运行时类无需导入 TileLang；共享缓存仍是局部参数。rows 与 primitive 内核重新构建，寄存器/stack 相同，SASS 有变化；球体地面接触一帧产生 2 行且错误码为 0。完整数值与性能对比未做，其余核方法与临时 owner 仍在编译类中，C02 继续 TODO。

**AAD06 继续 / 关节块局部求解：** row_coefficient 返回标量，删除单元素输出缓冲和显式传入 this；solve_joint_block 也改为正常成员调用。124 个 propagate 变体构建完成；9 自由度代表变体寄存器和 stack 均不变；两刚体地面接触 graph 单帧生成 2 行、错误码 0。编译期 owner 链仍在，C06 保持 TODO。

**AAD02 继续 / 真实关节块发布：** publish 内核方法迁到真实 JointBlockState，方法内延迟导入 TileLang；现有导出器自动发现未被子类覆盖的继承方法。682 个变体名字与 583 个状态字段均与现有 manifest 一致；publish 构建指纹不变。其余内核方法与编译期临时 owner 仍待处理，C02/C04/C06 未通过。

**AAD02 继续 / 矩阵求逆：** checked_inverse 移入真实 JointBlockState，编译器与求逆宏在方法执行时加载，条件原子操作保持不变。Path 内核已重建，前后 SASS 完全相同，均 106 寄存器、无 stack/shared/local。其他内核方法和临时 owner 尚未迁移，C02/C04/C06 仍为 TODO。

**AAD02 继续 / 关节行初始化：** initialize_rows 迁到真实 JointBlockState，直接读取成员缓冲的形状；原编译子类初始化方法删除。rows 与 primitive 内核重新构建，前后 SASS 完全一致。其余核方法及临时 owner 未完成，C02/C04/C06 保持 TODO。

**AAD02 继续 / 关节行写出：** store_row 迁到真实 JointBlockState，沿用原 TileLang 宏，不再由编译专用 JointRows 持有；rows 和 primitive 的 AOT 指纹均不变。JointBlockState 模块现直接导入 TileLang；现有求解生产路径已依赖 TileLang，但这扩大了单独导入该模块的依赖范围。临时 owner 与其余核方法仍待处理，C02/C04/C06 保持 TODO。

**AAD02 补充 / 关节块原生宏：** 在现有 TileLang 依赖下，将 checked_inverse、initialize_rows 的显式底层 IR 写回简洁宏，并让 point_motion 采用原有 FP32 宏计算。相关三核重新构建；rows 与 primitive 相对迁移前的 SASS 完全一致，Path 恢复原宏实现。临时 owner 仍未移除。

**AAD06 继续 / 关节块运行流程：** 删除 before/finish 临时调用元组及相关转发，advance 显式执行成员内核与现有状态阶段；primitive 和 mesh 两条路径各运行一帧、错误码 0（mesh 路径已确认启用）。编译期临时 owner 仍在，C06 继续 TODO。

**AAD08 补充 / primitive 数据布局：** shape 与 data 的记录宽度统一放在 ShapeField；直接寻址与原视图共用常量，避免两处独立硬编码。583 个 AOT 状态字段与 manifest 一致。

**AAD06 继续 / affine DAT 访问链：** 四个计算方法直接使用已有 batch、body 和 DAT 的局部引用，消除方法内反复展开的成员访问；未创建或复制 GPU 数据。删除关节块中仅用于初始化的 analytic 成员和重复的 GPU 默认参数。四个内核 AOT 重新构建，产物指纹均不变；未测完整轨迹或性能。编译期伪造的 owner 链和编译类仍存在，C02/C03/C04/C06 保持 TODO。

**AAD02 / 真实关节块方法：** path、rows、primitive、coverage 从编译形状类迁到运行时 JointBlockAcceptance 继承的 JointBlockState；publish 已在该类。使用 Path 缓冲区形状代替仅编译类声明的维度，五个预编译内核指纹不变。形状类与方法目前通过显式函数引用配对，编译期临时 owner 仍存在；C03/C04/C06 未通过。代码主要是搬移而非净删除。

**AAD06 继续 / contact/affine_dat.py：** 合并五套编译形状类为一套，删除五个显式函数配对，自动导出真实关节块成员；构建时按内核实际访问筛选参数，并由同一筛选结果生成绑定元数据。五核 AOT 构建完成，参数个数分别为 9、26、20、6、4，与原构建一致。首次单帧发现参数元数据未同步，已修复并重建；双刚体 primitive 接触图执行 1 帧，error=0。未测 mesh 场景、全程性能或轨迹。合并仍使用一个编译期 owner，C03/C04/C06 保持 TODO。

**AAD06 补充 / contact/affine_dat.py：** 用 TVM 的 undefined_vars 分析替换上轮手写 IR 节点遍历；五个内核重新构建后指纹均不变。字段筛选和编译期临时 owner 仍存在，因此 C03/C04/C06 保持 TODO；这一修改没有完成用户要求的删除筛选。

**AAD06 补充 / 构建元数据：** 降低内核时直接返回同一次确定的成员集合给构建器，删除构建器再次遍历对象与重复筛选；有状态和无状态各选一项重建，指纹均不变。刚柔 mesh 接触图完成 1 帧、error=0。字段筛选和编译期临时 owner 仍未删除，C03/C04/C06 保持 TODO。

**AAD06 补充 / 构建成员遍历：** 移除单独的 used_native_fields 转发和第二次 native_fields 遍历；五个内核降低后的字段列表与现有 manifest 完全一致。编译期 owner 和按核筛选仍存在，C03/C04/C06 保持 TODO。

**AAD04 核对 / SearchCache 编译数据：** native_coverage 只用于 affine DAT，运行时真实 SearchCache 的 coverage 由构造函数创建。若将 T.Tensor 直接作为 SearchCache 类属性，会让本来只依赖 TVM runtime 的模块在导入时依赖可选的 TileLang 编译器；尚未找到同时避免临时对象和运行时新增编译依赖的实现。本项保持 TODO，未修改运行时模块。

**AAD03 继续 / 关节块原生声明归属：** 将关节行、软体系数和仿射路径的原生声明移到 JointBlockAcceptance 实际继承的数据类；joint_dat 和 affine_dat 复用同一声明，删除 affine_dat 中独立的路径、树、类型和标量声明。五个 affine 内核及一个 joint_dat 代表变体的重建指纹均不变。owner 内部的编译期临时对象仍存在，C03/C04/C06 保持 TODO。

**AAD03 继续 / 删除重复基类：** 删除 JointBlockState 的整套重复字段声明；关节迭代基类直接声明共享数据，五个内核与辅助计算方法移到实际关节块继承的 AffineJointState。五个内核降低后的成员列表与现有 manifest 一致；未重新跑完整场景。编译期 owner 与按核筛选仍存在，C03/C04/C06 保持 TODO。

**AAD03 核对 / contact/affine_dat.py：** 本文件所属的关节路径、树、类型、行与软体数据，均在运行时 JointBlockAcceptance 所继承的数据类中用带类型注解的原生 T.Tensor / Var 声明；没有 TensorSpec、Annotated 或字段元数据。AST 检查这些数据类和编译声明类的类级赋值均有类型注解，五核现有字段列表已核对。owner 的编译期构造仍不是运行时真实对象，归 C04/C06，不作为此项通过的证据。

**AAD04 规则更正与核对 / contact/affine_dat.py：** 用户明确编译期构造对象允许；之前仅因 DualStateLocalPCG.native 构造符号对象而撤销 C04 是错误扩大规则。运行时核直接绑定 JointBlockAcceptance 和其真实 owner，路径、行数据由关节块分配，搜索缓存、积分和刚体数据由原所有者持有；未发现为转发复制运行时状态。C04 恢复通过。按核字段筛选是否应保留及编译配置中的重复，继续在 C06 核查，不能因编译期有对象就判失败。

**ABA02/ABA06 复核 / assembly/bsr/affine.py：** 允许正常编译期类构造，不因构造符号对象判定违规；重新检查成员调用时发现两个宏仍显式重复传入 this，现改为绑定成员调用。两个 ABD 装配变体重建指纹均不变。该项修正的是重复传参，不是删除编译期构造。

**AAD06 规则更正与核对 / contact/affine_dat.py：** 编译期符号对象构造是允许的；此前仅以其存在判定失败是错误的。五个核的运行调用均直接 bind 真实 JointBlockAcceptance，源码无 prepare_call、手写逐字段参数表或属性转发表，成员由导出器自动收集；局部宏参数为线程索引、局部数据或 shared 路径。五核已重建且指纹不变。现有字段使用分析是编译期自动推导，不是运行时数据转发；是否进一步删去该编译优化仍是架构清理问题，不以其存在否定本项。

**成员调用纠正 / 批量复核：** 撤回“TileLang 宏必须显式传 this”的错误判断。装配、接触、刚体、MPM 和线搜索中已确认归属类的宏改为绑定成员调用，接触历史几何的计算收回 PersistentGeometry；调用处不再重复传对象。分批重建相关 AOT 变体，生成结果均与既有产物一致；这只证明本批改动，不能据此将其他文件或所有准则标记为通过。文件级 owner 宏等仍需逐项核对实际归属。

**CG01 / contact/contact_geometry.py：** 检查文件内四个辅助宏、持久化成员及其调用：响应发布和候选几何由 contact_identity 引用，持久化内核由 contact_state 绑定，未发现无调用的旧路径；成员归属与参数精简留待 C02/C06。

**CG02 / contact/contact_geometry.py：** 持久化几何计算归 PersistentGeometry；候选几何和响应发布的四个文件级宏迁入各自的 ResponseGeometry、ResponsePublishFused 成员，并直接读取所属成员。四个受影响变体已重新构建；候选两变体指纹不变，发布两变体重新生成，尚未测性能。

**CG03 / contact/contact_geometry.py：** 本文件的历史索引和调度维度直接声明为 Buffer 与 Var；其余几何及发布数据来自已有 AnchorGeometry、PublicationFields，没有自制 tensor 描述或第二套参数声明。

**CG04 / contact/contact_geometry.py：** 没有运行时构造、复制赋值或字典装包；接触槽与历史由绑定对象持有，局部数组只用于当前线程的几何计算。

**CG05 / contact/contact_geometry.py：** PersistentGeometry 继承共享的几何发布和历史数据，二者也供其他响应内核使用；没有新增仅转发的父类或重复创建成员。

**CG06 进行中 / contact/contact_geometry.py：** 响应暂存归共享的 AnchorGeometry 成员，直接读取其 I、Count、Heads 和 Geometry，不再由调用方打包传入；响应生成与历史刷新四个变体重建完成，指纹变化，尚未测性能。primitive_distance 仍接收整个几何所有者，C06 暂不通过。

**CG06 / contact/contact_geometry.py：** 基本体距离收归具备实际共享字段和计算的 PrimitiveGeometry；网格历史几何收归 PersistentGeometry；发布收归 AnchorGeometry。调用不再传入整个所有者或其已有缓冲，参数为索引和局部计算结果。三个相关内核的代表变体已重建；历史几何指纹变化，未测性能。

**CG07 / contact/contact_geometry.py：** 已核查没有字符串分派、动态属性、prepare_call、property 转发、SimpleNamespace 或 .find/.get。布尔项是编译变体，dtype 字符串由 TileLang 使用。

**CG08 / contact/contact_geometry.py：** 只保留历史几何及其内核；网格和基本体各走各自的几何计算，局部小维度使用编译循环。与 contact_identity 合并会引入 primitive_geometry/contact_slots 对 identity 的循环依赖，故保持边界。

**CG09 / contact/contact_geometry.py：** 长期历史和输出复用绑定对象的已有缓冲；本文件的向量是内核局部几何工作区，未新建在线 GPU 缓冲、CPU 往返或同步。本核寄存器和 L2 流量未单独测量。

**CG06–CG09 撤销通过：** 继续核对运行绑定发现 ContactSlots 使用 property(lambda ...) 转发历史和几何成员；此前只核对核源码，未覆盖真实绑定链。先修复转发并复核 C06，之后再依顺序核对后续项。

**CG06 继续 / contact/contact_geometry.py：** 持久化内核直接读取 ContactSlots.history 的索引、状态与响应缓冲，响应几何共用同一真实历史对象；ContactHistory.native 按需生成所需编译声明。四个受影响变体重建通过。运行时 I/F/Q 等仍经 ContactAccess 属性转发，C06 保持 TODO。

**CG06 继续 / contact/contact_geometry.py：** 接触状态和参数直接读取 batch.integration.status/settings；编译声明由 RuntimeBatch 参数化生成，响应发布保持其现有声明。六个相关 AOT 变体重建完成；I/F/Q 和刚体姿态仍存在属性别名，C06 未完成。

**CG06 继续 / contact/contact_geometry.py：** 基本体、网格和候选几何共用 batch.integration 的浮点状态与位置，删除几何声明中对应的重复扁平字段；DAT 保留自己的扩展整数缓冲。十个相关 AOT 变体重建通过，尚未测完整场景和性能。I 与刚体姿态的属性转发仍待处理，C06 保持 TODO。

**CG06 继续 / 属性转发：** 接触整数状态已直接读取 batch.integration.integers，DAT 的扩展整数缓冲仍由 DAT 持有；公共候选几何改为真实几何类的成员。删除 PredictionGeometry 的 Curve/Status 和 PairInvalidation 的 Dirty 转发。相应 AOT 变体已重建；contact_state、dat_refine、dat_search 仍有 property 转发，C06 未完成。

**CG 撤销 / contact/contact_geometry.py：** 按用户要求撤销近期重构并恢复可定位的快照；此前 CG01–CG09 的通过与进行记录不再作为当前状态的验收依据。用户指出目标版本应无属性转发且使用类方法，现有快照尚未证明是该版本。

**恢复方式更正：** 用户要求以 dat-inheritance-complete 为参考逐文件修整，而非整文件覆盖。已撤回整文件复制；DAT 搜索中删除 pairs 属性转发，直接使用 storage.Raw。其余转发和类归属尚未完成，不据此勾选整项。

**DAT 搜索转发清理进行中：** SearchTree 的 ArgAllTree/ArgAllBounds 属性删除，refit 直接绑定 Tree/Bounds；32 个 refit AOT 变体已重建。其余属性转发仍未处理，此记录不代表 dat_search 已通过。

**DAT 搜索批量绑定清理进行中：** 查询和 refit 直接访问 SearchCache 与 batch 的整数、位置、浮点状态、原始位置、接触状态、设置、脏标记和控制；Settings/Physical 复用同一真实缓冲。删除相应已无调用的 Keys、Rest、Settings、Physical 别名；26 个查询变体与 32 个 refit 变体已分别重建。搜索及其他接触文件仍有属性转发，尚不标记通过。

**DAT 搜索缓存绑定继续：** 查询核直接访问 SearchCache.storage.Raw、Queue、Counts 和 query_rows；删除 Cache、Axes、GroupOfRaw、QueryRows、QueryLeafPairs 转发及不再使用的 axes 视图。26 个查询 AOT 变体重建通过。其他 SearchInputs 转发仍在，未标通过。

**DAT 覆盖检查绑定清理进行中：** 覆盖核与发布核直接读取 SearchCache、SearchPages 和 batch.integration 的真实成员，删除对应已无调用的转发；七个 AOT 变体重建通过。搜索文件剩余属性转发仍未完成，本项未勾选。

**DS01 — `src/vertex_lab/contact/dat_search.py`：** 已追踪搜索、树、缓存与 AOT 调用；删除未被消费的树对象列表，保留持有实际核参数的调用。未发现旧搜索路径或仅作兼容的转发类；核参数绑定用当前真实对象。

**DS02 — `src/vertex_lab/contact/dat_search.py`：** 搜索与缓存流程由真实持有者的方法实现；删除 `bind` 中重复传入已持有的 DAT 对象，调用直接访问 `acceptance`。

**DS03 — `src/vertex_lab/contact/dat_search.py`：** 搜索页、搜索树、覆盖和缓存的实例成员均在真实所有者上声明，设备符号使用原生 `T.Tensor` / `Var`；静态扫描无未声明的 self 成员。

**DS04 — `src/vertex_lab/contact/dat_search.py`：** 删除查询树的运动缓冲别名和缓存的曲率重复引用，查询与接触几何直接访问真实持有者；查询容量和尺寸在无独立树时有意复用搜索页缓冲。

**DS05 — `src/vertex_lab/contact/dat_search.py`：** 搜索页由同一真实数据类按参数生成运行时或编译期缓冲；删除调用方对页缓冲的重复创建，没有只为转发而设的继承层。相关 AOT 13 个变体重建通过。

**DS06 — `src/vertex_lab/contact/dat_search.py`：** 删除属性转发表和页配置转发方法；DAT 与缓存关联在构造时建立，调用直接绑定真实所有者，搜索方法不再传入已持有的 DAT。

**DS07 — `src/vertex_lab/contact/dat_search.py`：** 未使用字符串操作分派、动态成员访问或 `.get` / `.find`；保留的字符串仅为性能追踪标签。

**DS08 — `src/vertex_lab/contact/dat_search.py`：** 合并同条件构造及重复编译期导入，消除重复视图；搜索所有权与设备查询核保持分离以避免循环依赖及将大型内核耦合进运行时对象。

**DS09 — `src/vertex_lab/contact/dat_search.py`：** 保留跨轮复用的搜索与树缓冲，删除未消费的树对象列表及重复 view；不新增仿真过程中的分配、CPU/GPU 往返或同步。

**DS10 — `src/vertex_lab/contact/dat_search.py`：** 搜索、树更新、缓存维护和覆盖发布的相关 AOT 变体重建；现有运行时绑定布料图成功执行一步。此检查不代表性能或长期轨迹回归。

**DR01 — `src/vertex_lab/contact/dat_refine.py`：** 删除仅由转发属性组成的 `Refinement` 子类，运行时和预编译共用同一实际 `Refinement` 实现；所有 20 个属性转发已移除，直接调用对应状态所有者。

**DR02 — `src/vertex_lab/contact/dat_refine.py`：** 设备核与运行时状态共用 `Refinement` 成员方法；删除仅转发构造参数的 `native` 包装，调用方使用真实类构造器。

**DR03 — `src/vertex_lab/contact/dat_refine.py`：** 实际拥有的成员均声明类型，核内缓冲采用 `T.Tensor`；清除未使用的形状符号。

**DR04 — `src/vertex_lab/contact/dat_refine.py`：** 积分、地面、刚体与搜索数据均由实际对象持有，删掉 20 个属性别名；DAT 整数缓冲独立持有追加候选的空间。

**DR05 — `src/vertex_lab/contact/dat_refine.py`：** 真实共享的 `Previous`、`Next`、`Caps` 由 `Propagation` 提供；同一 `Refinement` 按参数生成编译期声明或运行时缓冲，不再创建转发子类。

**DR06 — `src/vertex_lab/contact/dat_refine.py`：** 删除所有属性转发与无接触刷新内核的手工参数清单，刷新直接绑定真实 `Refinement`／batch 数据。空网格和自接触图均完成绑定验证。

**DR07 — `src/vertex_lab/contact/dat_refine.py`：** 无字符串操作分派、动态属性、`.get` 或 `.find`；标签字符串仅用于性能追踪。

**DR08 — `src/vertex_lab/contact/dat_refine.py`：** 合并原有设备核父类和运行时子类，删除重复转发；接触几何与接受逻辑由其他内核复用，保持模块边界以免形成循环依赖。

**DR09 — `src/vertex_lab/contact/dat_refine.py`：** 中间搜索和传播缓冲只在构造时分配并跨轮复用；候选写入需要独立追加空间，积分、接触、刚体状态不再额外复制。

**DR10 — `src/vertex_lab/contact/dat_refine.py`：** 重建接受、几何、传播和多刚体／仿射 DAT 的受影响 AOT 变体；空网格、自接触与仿射关节混合场景的图绑定各执行一步。此项不代表性能或长期轨迹验证。

**DG01 — `src/vertex_lab/contact/dat_geometry.py`：** 核对实际 `scan_geometry` 导出与调用；当前只保留一条几何扫描路径及其接触对处理，原参考版的旧函数链没有重新引入。

**DG02 — `src/vertex_lab/contact/dat_geometry.py`：** 将只由 DAT 接触对使用的 primitive 系数计算收进 `PairGeometry` 成员方法，移除重复传递 owner 与 world；核对关联调用并重建 4 个几何扫描变体。

**DG03 — `src/vertex_lab/contact/dat_geometry.py`：** 编译期使用原生 `T.Tensor` / `Var`，`batch` 与 `body` 在真实类中声明；共享接触上下文的 owner、world 和 analytic 在实际父类中声明。

**DG04 — `src/vertex_lab/contact/dat_geometry.py`：** DAT 几何核从 batch、搜索页和 body 的真实持有者直接读取；不再复制状态字段或通过属性别名展开。

**DG05 — `src/vertex_lab/contact/dat_geometry.py`：** 合并仅有一个子类的 `PairAcceptance` 到实际接触对类；保留多个内核共享的几何与迭代状态父类，四个扫描变体重建通过。

**DG06 — `src/vertex_lab/contact/dat_geometry.py`：** 接触对成员直接使用其 owner 和 world；预测开关由所属对象读取，响应路径的固定零预测由 canonical 模式决定，不再重复传参。

**DG07 — `src/vertex_lab/contact/dat_geometry.py`：** 无字符串操作分派、动态属性、`.get` 或 `.find`；字符串仅用于原生数据类型声明。

**DG08 — `src/vertex_lab/contact/dat_geometry.py`：** 将仅有一个使用者的接触接受类和 primitive 系数计算合并到接触对类；两种 reference 保留，因为局部坐标、退化法向与边缘 epsilon 的数值规则不同，不能机械合并。

**DG09 — `src/vertex_lab/contact/dat_geometry.py`：** 成员化不新增全局缓冲、同步或主机往返；局部计算数组与扫描使用的既有数据保持原有生命周期。

**DG10 — `src/vertex_lab/contact/dat_geometry.py`：** 重建 DAT 几何 4 个与响应几何 2 个相关变体，布料 DAT 图绑定执行一步；该项不代表性能或完整轨迹验证。

**DC01 — `src/vertex_lab/contact/dat_cache.py`：** 已核对五个组维护核均由 `SearchCache.bind` 使用；参考版的旧宏参数展开未恢复。

**DC02 — `src/vertex_lab/contact/dat_cache.py`：** 删除临时 PairInvalidation 对象，失效检查归入实际 `GroupCommit` 成员方法，直接使用该核的缓存数据；对应 AOT 已重建。

**DC03 — `src/vertex_lab/contact/dat_cache.py`：** 核参数以原生 `T.Tensor` / `Var` 声明，缓存对象在持有类中显式标注类型。

**DC04 — `src/vertex_lab/contact/dat_cache.py`：** 编译期缓存字段由真实 `SearchCache` 按类型和形状生成，删除调用端逐项补写；核直接使用实际缓存与积分数据。

**DC05 — `src/vertex_lab/contact/dat_cache.py`：** 页链、组索引、候选队列和可写页字段在多个内核之间按实际共享关系复用；缓存本体的符号字段由 `SearchCache` 构造。

**DC06 — `src/vertex_lab/contact/dat_cache.py`：** 删除逐字段绑定和临时失效对象；设备成员方法直接访问缓存，只接收线程局部索引与结果。

**DC07 — `src/vertex_lab/contact/dat_cache.py`：** 无字符串操作分派、动态属性、`.get` 或 `.find`；数据类型名称用于原生声明。

**DC08 — `src/vertex_lab/contact/dat_cache.py`：** 页重用由公共成员方法实现；五个核分别维护不同阶段，保持与搜索树、几何计算的独立边界。

**DC09 — `src/vertex_lab/contact/dat_cache.py`：** 按实际使用裁剪内核操作数并保留推导形状所需缓冲；六个变体参数由 23/17/17/18/21/18 降到 19/13/13/14/13/12，没有新增 GPU 数据读写。

**DC10 — `src/vertex_lab/contact/dat_cache.py`：** 六个受影响的缓存核重新生成并核对绑定字段，布料 DAT 图执行一步；没有进行性能或完整轨迹测试。

**DQ01 — `src/vertex_lab/contact/dat_queries.py`：** 核对查询、筛选和树增长导出及调用；small 与 warp 增长分别对应实际容量调度，均在现有路径使用，未发现旧并行链路。

**CS03 — `src/vertex_lab/contact/contact_state.py` / C03：** `Contact` 的全部实例成员均已声明实际类型；编译期张量由真实类使用原生 `T.Tensor` 构造。AST 核对实例赋值没有未声明成员。

**CS07 — `src/vertex_lab/contact/contact_state.py` / C07：** 接触流程使用明确的类成员和静态内核入口；已核对无字符串分派、动态属性、属性转发表或 `.get` / `.find`。

`contact_state.py`、`contact_identity.py`、`contact_slots.py`、`contact_geometry.py` 已并入 `contact_area.py`；原文件的检查项由合并后的文件继续逐项检查，不沿用原通过标记。

**CA03 / CA07 — `src/vertex_lab/contact/contact_area.py`：** 已核对 `Contact` 的实例赋值均有静态声明；模块已无外围函数，调用使用成员及静态字段，不存在字符串分派、动态属性或属性转发表。

**DA07 — `src/vertex_lab/contact/dat_accept.py` / C07：** 地面截断与因子发布已拆为明确成员入口，删除 `planes` / `publish` 字符串分派；无动态属性或属性转发表。28 个相关 AOT 变体已重建，场景单步通过。

**DA03 — `src/vertex_lab/contact/dat_accept.py` / C03：** 接受和传播状态由真实继承链声明，数据与缓冲区使用原生 Tensor 类型；不再创建 Vectors、Prepare、Header、Initialize、EmptyRefresh 临时类。

**DA02 — `src/vertex_lab/contact/dat_accept.py` / C02：** 接受与传播操作已成为 `Acceptance` / `Iterates` 成员，真实 `Refinement` 通过继承使用；外围计算函数与五个临时内核类已删除。AOT 对应变体已重建。

**DA01 / DA05 — `src/vertex_lab/contact/dat_accept.py`：** 已追踪六个生产入口；旧模式分派和变体临时类已删除。`Iterates`、`Propagation`、`Acceptance` 依次拥有迭代状态、上限和接受行为，运行时 `Refinement` 继承该链。

`dat_accept.py` 已并入 `dat_refine.py`；原两个文件的检查记录保留为历史证据，合并文件从头核对，不沿用旧通过标记。

**DM01 / DM02 / DM03 / DM05 / DM07 — `src/vertex_lab/contact/dat_refine.py`：** 接受与传播代码合并，六个初始化与发布入口及五个多轮传播入口都直接在继承链定义；无外围函数和字符串模式分派。实例成员已按继承链核对声明。37 个 AOT 变体重建，混合场景单步通过。

**DG02 / DG04（重构补充） — `src/vertex_lab/contact/dat_geometry.py`：** 删除逐 world 构造并转发 owner 的 `PairGeometry`；九个几何操作直接成为 `PredictionGeometry` 成员，仅传世界索引和局部计算结果。四个扫描内核变体的生成结果保持不变。

`dat_geometry.py` 已并入 `dat_refine.py`；其扫描与几何计算由运行时 `Refinement` 直接拥有，旧几何文件的记录保留作历史证据。相关变体已重建，混合场景单步通过。

`dat_cache.py` 已合并到 `dat_search.py` 的 `SearchPages`；历史 DC 记录保留作原文件证据。缓存相关 AOT 六个变体重建，混合刚柔场景执行三步。`dat_queries.py` 的叶节点脏标记、包围盒更新、层级归并和分离间隙移入所属类并减少成员参数；18 个受影响变体重建，混合场景执行三步。此证据不表示全部检查项已通过，也不代表性能或完整轨迹验证。

`search_guard.py` 的两个覆盖核已并入真正持有覆盖状态的 `SearchCoverage`，调用绑定直接使用该对象；七个 AOT 变体重建并以刚柔混合场景执行三步。`joint_dat.py` 的单纯形选择与归约辅助函数移入 `Propagate`，重建 2 与 9 自由度的两个核变体。上述结果不代表全部关节配置、完整轨迹或性能验证。

`SearchPages` 的运行期与 AOT 缓冲声明合并到构造函数；删除 `_cache_native`，符号阶段仅按需声明，运行期初始化值保持不变。6 个缓存核变体已重建，初始化值与刚柔混合 DAT 三步检查通过。

`ContactHistory.allocate` 统一接触历史符号声明和运行时 GPU 分配；接触发布与新生接触复用同一预编译构造。受影响的发布、出生、历史和结束共 8 个变体重建，刚柔混合执行 5 步；未完成长期轨迹与性能验证，其他准则维持原状态。

`spatial.py` 已移除：refit 内核合并到树的真实所有者 `SearchTree`，边方向筛选移入 `GroupPairFilter`，改为读取所属缓存与树，删除多项参数转发。refit 的 32 个变体及筛选的 4 个变体重建；refit 与筛选的刚柔混合场景运行 5 步；未覆盖完整轨迹和性能。

接触树构建、查询计划和宽树准备已移入持有缓存的 `common.preparation` 对象，删除 `contact/preparation.py`；父节点计算直接在 `SearchTree` 初始化。刚柔混合场景执行 5 步通过；未进行性能及完整轨迹比较。

`GroupQuery` 的查询核合并到实际拥有树与缓存的 `SearchTree`，去除独立核类；8 个查询变体重建，刚柔混合场景执行 5 步通过。未进行完整轨迹及性能测试。

`dat_queries.py` 已并入搜索树的实际拥有类；控制、MPM、顶点与线搜索外围文件按各自真实所有者合并，已删除的文件原通过记录仍保留作历史记录。model、solver 局部构建及刚柔混合五步验证通过；完整场景、性能及尚未核对的各项准则仍待验证。

`contact.py`、`shape.py` 与 `shape_bounds.py` 的共享几何计算合并为 `contact/geometry.py`；保留原有点/边/面最近特征与解析形状支撑的共用实现。相关 22 个 AOT 变体重建，刚柔混合加线搜索 5 步通过；尚未完成全量几何测试及性能比较。

primitive 特征解码已并入共享几何模块；MPM 网格和表面准备移入各自拥有者并删除 `mpm_preparation.py`；outer gate 与结束核已归实际 solver 对象并删除 `convergence.py`。并行 AOT 工作者改用内核稳定名称定位，针对性四变体构建通过；各模块的完整场景和性能仍需核验。

PCG 核与线搜索判断已合并至实际所有者，删除原 `pcg_kernels.py` 与 `line_search.py`；PCG 11 个变体二进制与原产物一致，线搜索定向图执行通过。删除文件的原验收记录保留为历史，不将上述结果扩大为全部场景验收。

材料 prior 内核与计算方法合并至真实拥有 prior 缓冲的 `CompactLocal`，删除 model/material_prior.py；相关 AOT 变体重建，刚柔布料混合场景运行 5 步通过；完整轨迹和性能待验证。
