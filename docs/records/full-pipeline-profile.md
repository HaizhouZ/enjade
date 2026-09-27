# Baseline 清理记录

## 2026-09-27

用户选定最近对照的 compact2 双线程 local＋slots＋nonlocal baseline，删除 megakernel、其他实验路径、文档和结果。清理提交 `5c97ab2`；当时 7 个生成 kernel 指纹保持，8×6603 顶点、50 sweeps GPU 完整子步和 capture 恢复通过，状态 0、根部误差 0、负体积 0。

历史 Nsight：dt=1/480，8×6603 顶点，50 sweeps，完整 GPU 子步中位数 25.769085 ms、3009 次 kernel，310.4495 world-substeps/s。原始 5 个样本见 [baseline-profile.json](baseline-profile.json)。没有重新测速；这不代表长期抓取成功或达到吞吐目标。

## 直接 TileLang，删除手写 codegen

用户进一步要求删除全部手写 codegen，并指出展开旧生成器导致代码冗长。本次保持原数值和调度，改用参数化 `@jit`、`@T.prim_func` 和共用 `T.macro`；拓扑规划只产生数据。依据 [local 契约](../contracts/compact-local.md) 和 [nonlocal 契约](../contracts/nonlocal-pipeline.md)，数学定义不变。

- [x] 删除四个 codegen 模块、运行时 AST/源码拼接/动态模块加载及废弃模板。
- [x] 共用材料解码、装配调用、接触遍历、归并和 3×3 求解；按组件归属保存直接源码，裁剪无用阶段和参数。
- [x] GPU 同状态对照原提交：真实抓布状态，第 0 色；FP16 几何/材料/prior 表逐位相同，D、ContactH、ContactPrevious、ContactResponse 最大绝对差均为 0。
- [x] 最终 8×6603、50 sweeps 完整子步通过：capture 恢复、有限性、容量状态 0、根部误差 0、负体积 0。
- [x] `tests/check_baseline.py --lifecycle`：无 plane、零 tet、2+1 尾批次、异构材料、材料编辑、拓扑替换、graph replay 全部通过。
- [x] 清理引用、文档与生成结果，提交当前分支。

同状态 oracle 使用仓库外的旧源码快照与 `/tmp/vertex_local_oracle.py`、`/tmp/vertex_native_compare.py`；不在生产路径保留旧实现。首次小场景检查期间修改了 TileLang 正在读取的源文件，导致内层函数解析失配；该次检查无效，冻结源码后重新执行。

验证入口：`tests/check_baseline.py`；`--lifecycle` 检查无 plane、零 tet、2+1 尾批次、异构材料、材料编辑、拓扑替换和图 replay。只做 GPU 正确性检查，没有 CPU 物理对照或计时插桩。

源码共 11,217 → 10,379 行（减少 838 行），未新增源码生成工具。小场景拓扑替换检查曾因测试指定的 256 候选容量不足而正常报错，替换模型改用默认容量后通过。

小批次编译出现共享内存同步分析告警；检查对应 uniform 生成代码：参数/坐标表与 partial 使用互不重叠的 shared 区域，装配前和归并前均有块级 barrier，装配区内 shared 只写每 worker 独立的 partial。没有通过不成立的 assume 或屏蔽告警绕过检查。

## 结构化接口与可维护源码

用户指出直接源码仍保留生成器式长参数链和重复展开。材料宏现为 `membrane/tet/bending(element, material, dt, system)`；单元、材料表、历史、局部方程和接触状态使用 [具名 dataclass](../../src/vertex_lab/tile_types.py)。只在 kernel ABI 边界展开 buffer，不增加设备打包。接触预测与 slot 发布共用几何计算；删除旧缓存模式、未使用梯度分支和重复加载/装配调用，不保留兼容层。

- [x] 同状态 GPU 对照：FP16 表逐位相同；D、ContactH、ContactPrevious、ContactResponse 最大差均为 0。
- [x] 8×6603、50 sweeps 完整 GPU 子步：capture 恢复、有限性、容量状态 0、根部误差 0、负体积 0。
- [x] GPU 生命周期：无 plane、零 tet、2+1 尾批次、异构材料、材料编辑、拓扑替换和 graph replay 通过。

材料公式 1304→380 行，local 954→700 行，接触几何 584→296 行，新增结构声明 141 行。绑定改用 kernel 入口 handle 名，避免 TileLang 宏内 buffer 别名改变外部绑定。公式和线程调度不变；没有 CPU 物理验证、计时插桩或新的性能结论。
