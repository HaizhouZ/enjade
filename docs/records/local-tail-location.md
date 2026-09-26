# Local 长尾定位（2026-09-26）

用户要求重新用 Nsight 测量并给甘特图，随后要求定位具体工作。范围：probe_110、8 worlds、原16vertex×8world布局、原颜色顺序、同一解码FP16几何。独立诊断，不改变默认求解器。

- [x] 原 cubin 的 Nsight Systems 节点/整图追踪及 Nsight Compute 计数。
- [x] 定位 block/warp 对应 SM、顶点、材料条目、接触条目及阶段时间。
- [x] 时间戳版与各自原 cubin GPU 输出一致，寄存器/溢出不变。
- [ ] 消除长尾、完整动态场景吞吐达标：未实现。

**小表缩短材料路径，但高接触顶点的串行接触循环仍拖长尾；材料负载不均也仍存在。** Warp stall 百分比不能解释成整步耗时占比。

原版50轮交错 CUDA Event 中位数22.144→19.913ms。Nsight整图追踪26.227→24.718ms，逐节点32.420→29.567ms；追踪扰动明显，保留全部尖峰。400次local之间空隙总共约22μs。base-clock请求的NCU实测时钟仍有差别1.457/1.489GHz，不能叫严格同频。调度器无驻留warp周期42.54/42.71%；每轮指令12.907/13.684M，小表增加6.03%。不同分母的统计不相加成时间线。

独立时间戳诊断第一组、色4、block37、SM3：

| 关键 warp 1 | Direct | 小表 |
|---|---:|---:|
| 初始化＋材料装配 | 34.816μs | 30.720μs |
| 接触装配＋最终3×3求解 | 41.984μs | 41.984μs |
| 起止跨度 | 76.800μs | 72.704μs |

此warp负责顶点536/548/566/680，各自接触条目1/1/1/34，每顶点8个独立world。相邻warp0含顶点528，有31个条目；另外两个warp各顶点只有0–1个条目，材料结束后约2.048μs就完成。528/680的31/34项分别都是不同接触记录且关联权重非零，不是重复索引或零权重项。条目数不等于已激活接触力数。

三个重复均确认：direct色0→block10、色1→16、色4→37、色6→38最后完成；小表也相同，最重顶点分别有24/19/34/20个接触条目。不能把所有颜色归因接触：direct色2的最后block54约46.080μs在材料路径，后段约1.024μs；色7也有四面体材料长尾。

每色55个128线程block，24SM，启动时间差在时间戳0–1.024μs分辨范围内，全部任务已开始，后面没有未发出的block可接替。初始总计220warps，相对24×48硬件warp槽上限仅19.1%；这是本次8world布局，不外推到256/1000world。第一组色4后约40μs只有不超过半数SM还在运行；按block时间区间并集估计SM空置容量direct54.7%、小表52.8%，与NCU调度器统计不是同一指标。整个8色第一组约36.9/37.2% SM时间容量没有被测block覆盖。

源路径：world_pack_plan.topology_plan按三类材料incidence数排序，未纳入动态接触度；world_pack_direct.py:373与小表相应代码仍逐顶点串行遍历contact CSR。当前表只覆盖材料/几何；接触循环仍查询索引、4顶点当前/旧位置、权重、法向、乘子和刚度并逐项累计。时间戳不能把42μs再拆成纯加载与纯算术。

下一改动应针对高接触度顶点的接触项并行装配/归并和工作分配，保持每色使用最新Q与原接触律。归并方案与成本需在实施前更新独立实验契约。本次没有改颜色、接触集合、材料或生产内核。

证据与限制：

- 图：figures/small-table-block-gantt.png、figures/small-table-nsight-gantt.png。
- 原追踪：results/small-table-{global,table}-{timeline.nsys-rep,graph-timeline.nsys-rep,locked-audit.ncu-rep}。
- results/small-table-blocktrace{.npz,.json,-analysis.json,-vertices.csv}包含全部3次×8色×55block×4warp，不删慢样本。
- 三组诊断8色跨度和：direct430.080/619.520/430.080μs，小表407.552/559.104/404.480μs。存在运行波动；图固定展示第一组色4，不能替代普通性能中位数。
- trace_small_table_blocks.py在生成CUDA副本加每warp入口/材料结束/出口globaltimer与SM-ID，不改数值主体，不加同步；观察到1024ns量化步长。寄存器仍103/133，零spill。GPU AllD/Factors与各自原版逐项相等。阶段时间含插桩开销。
- 1500MiB/no-swap cgroup、2.5GiB hostreserve、30sGPU watchdog；两次串行诊断编译（入口/出口，随后补材料边界），无CPU物理验证或参数扫描。首轮end>start断言因空任务短于时钟量化失败，改为start>0、end>=start后通过；失败运行不作为性能数据。Ruff及shell语法检查通过。
