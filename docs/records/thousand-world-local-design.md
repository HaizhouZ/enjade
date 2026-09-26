# 千 world local：计算与硬件设计提案

2026-09-25。仅设计与源代码审阅；未实现、编译或运行 GPU 测试，未作 CPU 数值验证。依据 `contracts/runtime.md`、`contracts/vocabulary.md`、`math/per-color.md`、`math/runtime.md`。本记录不修改生产契约；吞吐目标仍未完成。

## 已核实的输入与上限

当前 RTX4060 Laptop 有24 SM。Ada 每 SM 有48 warp、65536个32位寄存器、100KiB共享内存；每 block 另有1KiB系统预留。旧8world/color0使用92寄存器、5 block/SM，issue-active20.45%，每调度器 eligible warp0.30；这些是旧实现证据，不能推算新方案速度。[NVIDIA Ada guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)、[已有计数器](local-warp-audit.md)。

只读取 native110/model NPZ 的索引、材料开关与 active flags，统计可进入计算的 incidence（未模拟变形或判断几何退化）：

|工作|每 world/sweep 的 incidence|active 顶点的 degree 中位数/最大值|
|---|---:|---:|
|membrane|32856|4 / 8|
|bending|65120|8 / 16|
|tet|15934|0 / 34|

6603顶点，6553 active，8色。tet计数未额外筛选材料刚度/几何分支；实际执行还取决于状态。仅当前坐标的逻辑读取：按每 incidence 读取各 corner 一次为5,073,408 B/world/sweep；保留目标顶点坐标后为3,706,488 B，加每 active 顶点一次12 B为3,785,124 B，约少25%。这不是实测 load 数或 DRAM 字节数；编译器和缓存可能已实现部分复用。其他邻点复用未计入。

计算模型：`F_sweep = N_m F_m + N_b F_b + N_t F_t + F_contact + F_inertia/solve`，FMA算2 FLOPs。另记整数地址指令、除法、sqrt、atan2及其展开；不能把 atan2 算1 FLOP再拿纯 FMA 峰值评价。当前 bending 的角度与法向计算含3个 sqrt 和 atan2，且有退化分支。

下限模型：`T_batch >= max(F/P_FP32, B_DRAM/BW_DRAM, B_L2/BW_L2, I_integer/P_integer, T_special)`；这只是必要下限，混合指令发射、数据依赖和同步会进一步限速。上述静态 incidence 数不足以给出真实执行 FLOPs、DRAM流量或百分比峰值；本次不伪造这些数。

1024world 的单份 FP32 Q 为81.14MB。旧资源记录为8,904,636B/world，简单复制1024份已达8.49GiB，且未计 graph/runtime；这是历史容量警示，不是本次最新内存测量。设计必须共享经确认相同的拓扑/系数、紧凑存储接触与 scratch，不能简单复制现有 world 对象。

## 唯一建议的首个实现方向

**跨 world 连续存储；每个执行通道拥有一个完整 vertex/world 更新；流水读取邻接输入，片上完成归并与3×3求解。** 不继续使用八个 incidence 通道对应一个输出的映射，也不使用四通道分拆 xyz 的失败方案。

数据布局：`Q[world_pack, component, vertex, world_in_pack]`，D、reference、inertia、prior等采用对应布局，首个 world pack 为32。材料可变值为 `[world_pack, field, element, world_in_pack]`。同拓扑组共享整数邻接/颜色/预展开 corner 描述；真正相同且未改变的材料值可共享，其余保留逐 world 数值。布局直接供 local、DAT、apply 和 runtime 使用，不能每色转置一次。

初始逻辑 tile 为4个目标顶点×32world，即128个独立输出。Ada执行模型按128线程估算，但数学代码只写 `T.Parallel(vertex, world)` / fragment / copy；world为连续维。TileLang默认128不是自动调参。若布局推导没有把 world 映射到连续通道，必须先解决生成布局，不能宣称源代码形状已经实现合并访问。

同一warp期望执行同一顶点、同一 incidence 的不同world：固定拓扑、corner角色和degree一致，32个float坐标构成连续128 B（对齐时4个32 B sector）。各world的材料开关、退化和接触分支仍可不同。每通道最终执行自己的3×3求解，消除原求解的1/8通道映射。更多串行邻接工作由海量独立 vertex/world 隐藏，不把长degree当成免费成本。

同色目标按材料类别与degree范围分组，同类连续4个目标组成tile；这只改变同色执行顺序。类别分支应尽量在块间一致，仍在同一local dispatch处理，避免每材料单独发射。1024world/color0的874顶点约产生219×32=7008个block；旧16顶点/block映射为55×1024=56320个block。block数减少不等于8倍加速，incidence工作量没有消失。

## 一个 local block 的流水线

1. 读取4个目标的邻接描述、degree、color-entry目标坐标；保留每个输出的力3项、完整Hessian9项累加器。
2. 每种材料的 incidence 流用 `T.Pipelined(..., num_stages=2)`。producer读取下一 incidence 的实际邻点坐标到shared；动态材料/prior数据读入有明确存储的下一阶段fragment，静态同值参数按组共享。consumer计算当前已就绪 incidence 并累加。不是只预取 corner ID，也不在发出复制后立刻等待它再计算。
3. 一个目标至多需要另外3个corner，坐标双缓冲为 `2×4×32×3×3×4=9216 B`。只缓冲当前/下一 incidence；不暂存全部邻域、全部材料消息或完整全局Hessian。跨不同材料循环复用scratch，排空旧流水后再使用。
4. 材料结束后在同一kernel执行原接触法则、惯性、原determinant分支和3×3 solve；材料临时变量必须在接触临时变量出现前结束生命周期。保留材料与接触累加的原合并位置。local输出D，Q仍为color-entry值。
5. 保留原 `local -> DAT -> apply -> 下一色`。禁止local提前覆盖接触可能读取的Q；禁止把DAT偷偷推迟到sweep末。

此方案将原8条stripe的树归并改为每输出有序串行归并：数学求和相同，浮点结合顺序不同，不能宣称bitwise等价。它不同于之前必须保持8条stripe的components契约；真正实现前要建立独立实验契约并显式规定GPU数值/分支验收。首版保留9项Hessian、不引入新的对称化或fast-math。

资源预算：坐标shared9KiB，总shared设计门槛≤13KiB/block（含自用辅助空间，不含系统预留）；64或80个**分配后**寄存器/thread为评审档位，不强制寄存器上限、不接受spill来凑数。128线程下，64寄存器与13KiB shared上限允许7block/SM、28warp即58.3%；80寄存器允许6block/SM、24warp即50%。若缓存更多逐world系数，必须重新计入shared/register预算，不能假定它们免费。此设计没有100%occupancy承诺。

同步：local内部没有跨block、跨world barrier，没有力/Hessian全局atomic。异步输入缓冲的等待/复用仍有block级同步，由编译器生成；并非零barrier。颜色之间继续用kernel完成作为必要发布边界。不能把oversubscribed grid自旋同步当作融合。

## TileLang 示例对应与限制

读取官方仓库固定提交 `356f309621e6e1113592368cd2661686a8a4a65f`；本机安装0.1.14，未升级。

|来源|采用的机制|不照搬的部分|
|---|---|---|
|[elementwise](https://github.com/tile-ai/tilelang/blob/356f309621e6e1113592368cd2661686a8a4a65f/examples/elementwise/example_elementwise_add.py)|二维tile、fragment、连续copy与Parallel|不为简单中间结果额外绕行shared/global|
|[GEMV / gemv_alloc_reducer](https://github.com/tile-ai/tilelang/blob/356f309621e6e1113592368cd2661686a8a4a65f/examples/gemv/example_gemv.py)|输入tile流与常驻输出累加器、Pipelined|不照搬split-K atomic/额外归并；已有大量world独立输出|
|[稀疏GQA](https://github.com/tile-ai/tilelang/blob/356f309621e6e1113592368cd2661686a8a4a65f/examples/blocksparse_attention/example_tilelang_sparse_gqa_decode_varlen_indice.py)|间接索引后复制连续数据块，再流水计算；world连续维提供类似数据块|不照搬Tensor Core GEMM、FP16、fast-math或split输出缓冲|
|[软件流水线文档](https://tilelang.com/programming_guides/software_pipeline.html)|copy/compute阶段与双缓冲；必要时显式stage/order|Python标量别名不是已预取的存储，可能在consumer重放|

官方示例证明这种表达机制存在，不证明本材料macro一定能推导出正确高效流水。先用推导流水；若失败，只依据实际producer/consumer依赖标注stage/order。不同时混用num_stages与显式stage。源码API含 `prefer_async`，但它是PTX提示，不能假称通用跨平台自动异步化。主算法不写shuffle、lane ID、PTX或Hopper TMA；Metal/WebGPU支持与性能本次均未验证。

## 接触、变化与成本边界

- 接触身份/邻点逐world不同，同一个slot并不代表同一个contact。真实contact CSR与有效degree仍独立；按vertex/world拥有者在同一local kernel读取和归并。当前/下一接触可作有界预取，但不宣称其坐标天然连续。不能增加每色“全量打包contact坐标”的搬运来制造漂亮local计时。
- 不把所有world padding到整组最大接触数；容量页/overflow都要保留完整数据及显式失败语义。接触分歧若成为主瓶颈需要单独量化，不能从材料优化推断全部local达到峰值。
- 相同拓扑只是经版本验证后可复用的优化条件。撕裂改变的world需要刷新其邻接/颜色/计划并迁移到适合的存储组，未变化world不重建；塑性改变的rest/材料数值保留逐world存储并按版本更新。不同拓扑/不同邻点映射不享有同样的合并访问保证。任意拓扑分歧情况下的高吞吐尚未解决。
- topology描述仅在变化时构造；已存在的physical-prior准备每substep一次；当前变形和contact每原定更新点重新读取。不能跨sweep冻结当前几何来省计算。
- 一次性布局转换成本、拓扑迁移和逐步准备成本必须单列并纳入对应完整吞吐。必须迁移各stage的消费者，否则每色转置会破坏设计。

## 开工与验收门槛（未执行）

先实现一个上述方案，不做参数网格搜索。编译后先检查：world方向合并访问；下一批坐标/数值读取确实先于当前批计算结束；缓冲版本/等待正确；没有lane-id分支、意外global消息缓冲和spill；报告真实寄存器、shared、整数指令与特殊函数展开。不满足则停在生成代码定位，不能用长benchmark掩盖。

后续若授权执行，仅做必要GPU原版颜色对照（含分支/DAT/动态接触），随后一次大批量吞吐检查；容量不能承载1024world就先解决内存，不用小batch外推。报告world-substeps/s、有效FLOPs及混合指令上限、DRAM/L2流量、issue、准备/DAT/search完整成本。接近FMA峰值既未证明，也不是这份设计的既成事实。全部性能目标保持open。
