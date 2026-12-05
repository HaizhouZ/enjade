# Franka 第一折驻留优化 · 2026-12-04

- [x] 对齐生产第一折单世界和多个独立世界，检查每个世界搬运。
- [x] 按阶段测量 GPU 成本并优化驻留。
- [x] 同配置复测单世界延迟、多世界等效 world-steps/s。
- 保持 600 步、倾斜控制、每指 2 N、5×10、8 轮 Hybrid DAT 和完整 VT/EE。
- 依据 dual-state-local-pcg、local-only-pcg、robot-articulation 和 trial-linesearch 契约。运动方程与接触数学不变。

公开入口 run_franka_gpu.py --tilted-fold --first-fold-only --frame-timing 增加 --worlds N，独立倾斜反馈与运输检查。原版两世界 306.25 world-steps/s。Nsight 节点分析中积分 18.2%，驻留 PCG 6.6%，网格查询约 10%。第一版紧凑系数仅将每行 42 个槽位缩为 25，单世界 4.913 ms，没有明确提速。第二版将关节收紧初始化、发布并入已有内核。

用户追加目标：第一折争取达到 1,000 world-steps/s。按 600 × 世界数 / 墙钟秒数和 GPU 事件秒数分别报告。双世界紧凑线搜索 14 行版为 316.62，GPU 计时。扩大世界数前先按同一安装周期共享编译结果。

## 单卡并发容量
每个 world 独立分配 Jacobi 和最终 LP 共用的行存储。两阶段在同一 world 的流上串行，使用前重新写入有效行。存储按两阶段最大字节数分配，保留完整的每候选四行容量。支持 concurrent managed access 时，仅这块稀疏工作区采用按需分配。不同 world 不共用任何可写行。

|行存储|并发 world|GPU world-steps/s|含闭环控制 world-steps/s|
|---|---:|---:|---:|
|独立分配|7|470.3|287.2|
|阶段复用|9|481.8|294.1|
|阶段复用并按需分配|13|482.5|291.4|

以上均为 600 步第一折，每个 world 的搬运检查均通过。13 world 峰值整卡 7073 MiB，采样间隔 250 ms。各行对应不同并发数，不能据此推断同并发下的时间收益。旧四世界节点级分析曾遇到 CUDA 700，未确定原因。

关节 Jacobi 优化依次测量 9 个并发 world。合并收尾的 Raw 行扫描并改用 warp 投票后为 491.7 world-steps/s，共同压缩传播和收尾网格为 483.3，分开调度并在收紧达到固定点时终止内层传播为 493.1。最后两项同时变化，无法单独归因。各轨迹均按开指前搬运检查，原版并发 world 之间也存在轨迹差异，未验证逐点一致性。

## Hybrid DAT 轮间驻留
对 Hybrid DAT 的单个 world，用一个 1024 线程块执行关节与布点的 Jacobi 传播。每轮读取冻结的旧状态，所有报价完成后在块内同步，更新预算与下一轮布点比例，再同步。轮次上限和失活标记不变。完整 LP 仍单独调度。BVH 保留原先的 LIFO 遍历次序，下一节点由命中子节点中编号最高的 lane 直接广播，只有待访问的兄弟节点入栈。

9 world 逐项试验，BVH 为 493.3，连续驻留为 497.2，额外缓存 512 行并检查提前退出为 488.2 world-steps/s。后一版不保留。单 world 驻留为 4.291 ms。Nsight Systems 全程 node 采集在 4 world 再次发生 CUDA 700，无法从失败的追踪报告推断硬件驻留率或 L2 等待时间。

## 第一折控制与诊断回读
同模型同参考轨迹下，各 world 共用倾斜后的名义关节角及其正运动学结果。每个 world 仍根据自己的实测位置独立积分和求逆运动学。9 world 含控制吞吐由 298.5 提至 378.4 world-steps/s。控制器只需载荷诊断时不再构造深度与滑移。

在已有设备记录中同步归并每个刚体的三维接触合力、软体法向竖直分量和刚体对平面法向竖直分量。记录值为历史行力，采用面积权重的场景继续使用完整行快照。单 world 同一轨迹 89–196 帧逐帧核对 7 个读数，最大绝对差为 1.56e-5 N。保留控制器反馈路径的逐行统计。

使用设备记录的载荷后，9 个 world 全部通过，5400 个 world-step 的 GPU 时间 10.776 s，含闭环控制 12.135 s，分别为 501.1 和 445.0 world-steps/s。4 world 在 Nsight Systems node 追踪下，无论 serial 还是 concurrent 都触发 CUDA 700。尚不能把异常归因于跨 world 并发。

## 多 world 的 PCG 共享内存
Nsight Systems 只采集 89–144 帧，继续完成整次 600 步验证。9 world 共 2520 次 PCG。按同名内核运行区间并集计算，重叠占比为至少两个同名内核同时运行的时长占比，不能据此推断每个 SM 的 warp 占用率。未采集时的全程吞吐另测。

|每块共享内存|平均同时执行的 PCG 内核|重叠占比|GPU world-steps/s|含闭环控制 world-steps/s|
|---|---:|---:|---:|---:|
|82 KiB|1.01|0.74%|501.1|445.0|
|42 KiB|1.53|52.23%|548.2|483.9|

单用两个 world 分别编译与共享编译均能在全程 node 追踪下复现 700。采集闭指窗口时 9 个 world 全部通过，采集区间外也执行完整模拟。

在 9 world 上继续缩至约 32 KiB 后只有 522.1 GPU world-steps/s，保留 42 KiB。13 world 为 539.4 GPU 和 478.0 含控制。对比错峰时，9 world 同时启动为 551.7，按两条链在预测 DAT 前、后分别放行后继为 537.7、527.2。三组均保持到开指，未保留跨 world 等待。单 world 调度路径相同，两次耗时 4.236 和 4.536 ms。

线搜索按向量、平面、网格拆为三个内核后，单 world 4.644 ms，9 world 536.8 GPU world-steps/s。恢复融合内核后复测为 4.409 ms、531.9 GPU world-steps/s。9 world 同配置波动范围覆盖拆分结果，缺乏稳定加速证据。保留融合内核及跨 world 无额外等待的调度。

线搜索在九个步长的积分前复用每行的切向基和历史力投影。单 world 为 4.245 ms，9 world 为 551.1 GPU、486.5 含控制 world-steps/s。进一步将 BVH 每次访问节点的查询边界广播移到遍历前，分别为 4.183 ms、542.0 和 478.6。两版各 world 均完成第一折，差异仍在此前波动区间。缓存覆盖判据不变。

Nsight Compute 2025.3.1 的节点采集跳过条件图，整图采集返回 ERR_NVGPUCTRPERM。尚无 L2 流量和带宽饱和度的硬件计数，不能按耗时推断带宽饱和。

BVH 延后读取 VT 叶标签并在查询侧已失效时跳过子节点脏标记。lazy1 单 world 4.227 ms，lazy9 为 547.5 GPU world-steps/s，全部搬运通过。停止进一步调整 BVH。

经授权，Nsight Compute 整图采集成功。l2g1 的闭指前三个单帧图各重放六次，L2 读写合计 199.7、232.9、201.6 MB，L2 吞吐为峰值的 3.76%、2.55%、3.71%，long scoreboard 为 23.79%、19.82%、23.22%。仅代表单 world 下的整图采样，不能据此判断多 world 局部热点或将等待全部归因于 L2。禁止采用采集时的 GPU 耗时作为性能基线。

末轮 subset_front 在行掩码生成后独立扫描，不再等待最后一个 CTA 发布列计数。仍在打包前同步，并全量复核原约束。prefix1 为 4.317 ms，prefix9 为 556.5 GPU、490.0 含控制 world-steps/s，均通过搬运。单次测量不足以证明加速。旧闭指 trace 中 subset_front 每线程 168 寄存器，每块 27940 字节共享内存。pack_subset 只生成一组，component_simplex 的 SaveLoss 路径中只有第一个 CTA 参与换基，其余 CTA 在网格同步处等待。

末轮前处理按已有设备调度选择网格。NATIVE_DIRECT 的行数小于 4096，subset_front 用 4 CTA，其余前处理与完整回退仍用 16 CTA。行覆盖步长和失败归并随实际网格变化，筛选行数阈值保持 4096。对照 gridfour1/9 全部前处理固定 4 CTA 时为 4.129 ms 和 560.7 GPU world-steps/s。生产 routegrid1/9 为 4.212 ms 和 558.6 GPU、494.2 含控制 world-steps/s，全部保持至开指。相对 prefix9 的吞吐差异仅 0.37%，未证明稳定加速。

gridtrace9 闭指窗口中，subset_front 平均并发从 halftrace9 的 2.82 增至 5.18，核函数累计时间从 128.6 增至 146.9 ms，按同期并发均摊的时间从 29.58 降到 20.13 ms。两个版本之间还包含其他改动，均摊时间无法直接代替端到端收益。

线搜索归并复用已结束积分的系数共享内存，18 个线程分别归并九个步长的积分与误差，每项求和顺序保持不变。向量块直接写零误差。pair1 和 pair9 的 GPU 时间分别为 4.192 ms 和 15.960 ms/批。

闭环控制器按关节批量计算旋转并复用名义位姿对应的初始雅可比矩阵，反馈和后续 IK 逐 world 独立求解。100 组随机七关节输入对照的 FK、雅可比矩阵与 FP32 命令逐位一致。pair9 到 fk9 的 5400 步非 GPU 计时部分从 1.351 s 降至 0.959 s，含控制从 494.2 提高到 509.3 world-steps/s，GPU 从 563.9 到 560.0。fk1 为 4.063 ms，含控制 224.9 world-steps/s。均完成第一折。

同一次 launch 的所有控制器共享一次全局状态读取，每次 launch 后失效。status9 的非 GPU 计时部分为 0.897 s，端到端 510.2 world-steps/s。材料装配利用已排序上三角每个顶点恰有一条对角记录的性质，把对角和非对角任务从两端排入已有目标表，避免混合 warp 的顶点收尾分歧。400 组随机上三角验证索引为排列。order9 为 577.4 GPU world-steps/s，order1 为 4.184 ms。

gridtrace9 与 ordertrace9 的 2520 次材料装配各用 94 寄存器/线程，平均同时运行 1.66 和 2.36 个 world。累计内核时间从 143.5 增至 170.7 ms，按重叠均摊从 49.67 降至 32.56 ms，说明累计时间与并发下的实际占时需要分别比较。

线搜索复用归约屏障跳过整块无积分贡献的工作，并跳过空 warp 的原子加。skip1 4.147 ms，skip9 573.5 GPU world-steps/s，与 order1/9 的差异小于 1%，未证明整帧吞吐增加。

当前串行记录、并发仿真的 skip13 通过第一折，599.8 GPU、549.6 含控制 world-steps/s。尝试并发记录初始状态和帧内状态时 rec13 进程段错误，原因未定位。只并发帧内记录时 recbody9/13 分别 583.6/597.2 GPU 和 531.7/546.0 含控制，单 world 4.189 ms。所有 world 的 601 个位置与位姿、600 个指令均有限且无空帧，初始状态逐位相同。13 world 未见收益且首次崩溃原因未明，保留原串行记录。

BSR 最坏情况容量达到 2^20 时索引和系数改用按访问提交的分配，设备不支持并发托管内存时仍用普通分配。13 world 同版本对照 arenactl13/arena13 每 250 ms 采样，显存起点 750/746 MiB，峰值 7019/6796 MiB，扣除起点后节省 219 MiB。GPU 吞吐 587.5/588.8，含控制 538.2/539.2。arena1 为 4.033 ms，全部通过。保留此改动以降低多 world 显存压力。

DAT 候选容量达到 2^18 时按访问分配几何和打包数组，末轮 LP 最大行数达到 2^20 时同样处理列索引和右端项。容量、VT/EE 和原约束复核保持不变。sparsefront13 每 250 ms 采样峰值 6033 MiB，较 arena13 降低 763 MiB。sparsefront16 峰值 7134 MiB。单 world 4.103 ms，13/16 world GPU 吞吐分别 598.7/593.0，含控制 547.0/543.3。所有 world 均通过第一折。当前机器上增加至 16 world 未带来额外吞吐收益。

## 生产入口核验

旧 benchmark_fold 把输入轨迹的 20×5、1260 帧写入 run.json。实际 Simulation 使用 sweeps=5，report.json 中 inner=10。已修改入口，从实例导出 outer、inner、integration steps 和实际长度。旧输出不改写。

verified1 和 verified13 核验模型与参考输入、两个 AOT manifest、单子步 5×10、每指 2 N、8 轮中间 Jacobi、600 次末轮 dual、全部 601 个位置和姿态及 600 个指令有限、无提前脱手。单 world 4.150 ms，13 world 每批 21.869 ms，即 GPU 594.4、含控制 543.5 world-steps/s，最低抬升 0.1898 m。相同两 world 的 base2 到 finaltwo，GPU 306.2 到 381.2，含控制 212.5 到 345.1。1000 world-steps/s 尚未达到。

## 同并发比较

逐组比对 input_model_sha256、input_motion_sha256、finger_preload_n、dt、controller_mode、cache_capacity、worlds、execution 和 report.solver，各组内一致。每个 world 完成 600 步且搬运检查通过。早期记录的运行参数以入口和 report.solver 为准，不能从旧 run.json 的 outer/inner 标签推断。

| world 数 | 早期记录 → 当前记录 | GPU 吞吐变化 | 含控制吞吐变化 |
|---|---|---:|---:|
|1|fused1 → verified1|+15.83%|+37.29%|
|2|base2 → finaltwo|+24.48%|+62.45%|
|13|lazy13 → verified13|+23.21%|+86.53%|

单 world GPU 步耗时减少 13.67%。fused1 和 lazy13 为已有部分优化的中期对照，不能当作未优化提交。各行均为单次完整运行，未估算置信区间。含控制计时包含逐帧反馈与控制准备，不含编译、建图和最终轨迹导出。

## 第二阶段

4 world 的 l2four 在闭指起始三个整图上采集，L2 每 world-step 读写 259.3 MB，平均 L2 吞吐占峰值 9.68%，DRAM 4.67%，活跃 warp 占比 31.76%，每条 warp 指令执行线程数 22.78，long scoreboard 等待 23.57%。仅用于判断整图资源使用，不能推出个别内核带宽利用率。

末轮筛选的隐式基逆更新尝试对维数不超过 8、16 的块分别使用 8、16 线程处理一列，较大块保持 32。1 至 128 维的索引枚举无重复无遗漏。lanes13 为 573.6 GPU world-steps/s，lanes1 为 4.264 ms，两者均无收益，已撤回。

额外跳过线搜索空块和整块无贡献的末尾归并。分批边界及容量检查通过，empty13 为 586.4 GPU、537.0 含控制，empty1 为 4.175 ms，均通过但未提速。撤回并重建 AOT，重新核验 verified1/13 的 manifest 一致。

9 world l2check9 使用原频率、禁清缓存、整图重放。89/90 帧分别为 95336188/88255213 个总扇区，即 3.05/2.82 GB 每批。NCU 内部 62.62/35.38 ms 对应 48.7/79.8 GB/s，普通 skip9 10.97/26.73 ms。elapsed 吞吐 3.15/5.24%，active 吞吐 16.98/18.53%。重放显著改变时序，不能把这些百分比当作生产并发的带宽利用率。4 world 旧读写计数与总扇区计数口径不同。

widetrace 把只用于 wide 的三个数组在无 wide 的路径缩至占位，subset_front 从 27940 降到 24880 字节，寄存器仍为 168/线程。每块 128 线程，按 65536 寄存器/SM 仍上限三块，未证明驻留增加。

shortprice 只把每条筛选行前两项留在寄存器，剩余项从原表顺序读取，未截断项。Nsight 报告每线程 168→128 寄存器，局部内存仍为 0，块共享内存 24880 B，平均同时运行 4.93 个 world。进一步把筛选基逆缓存从 3072 减至 2944 个双精度槽，price13 为 583.4 GPU，price1 为 4.248 ms，随后原版 pricectl13 为 568.7 GPU。原版此前 594.4 GPU，波动超过改动收益。暂时恢复原版，未将理论驻留当作实测加速。

rangebytes2936895 在同一 Franka 第一折 9 world 并发、第 89–144 帧使用 NCU app-range 单遍统计 lts__t_sectors.sum，未锁频或清缓存。4,449,004,619 × 32 B = 142.37 GB，504 world-step。CUDA events 618.18 ms，合 230.3 GB/s。按 skip9 同段 585.04 ms 折算 243.3 GB/s。按 l2check9 的 16 个 LTS、每周期每分区 2 扇区、约 2.05 GHz 估计约 12% 理论扇区吞吐。频率非同期，估算仅用于整段平均，无法排除局部带宽饱和、依赖等待或分区偏斜。显存带宽不能作为 L2 分母。

nobar 在筛选后活动列为零时跳过打包后和求解后的两次网格同步，仍检查所有原行。nobar13 为 584.5 GPU、532.7 含控制，nobar1 为 4.331 ms，搬运均通过，未达到保留门槛，已撤回。

hitdram 同窗口 9 world，NCU app-range 两遍，L2 总扇区 4,437,003,011，读命中 87.82%，综合命中 91.34%。显存读 12.66 GB、写 11.89 GB。按普通 GPU 585.04 ms 折算 42.0 GB/s，约 256 GB/s 峰值的 16.4%。NCU 自身 elapsed DRAM 吞吐率 10.31%，其范围时间包含帧间控制等空隙，不能直接与 GPU events 等同。

完整 simplex 回退分布式基逆。rows8multi/rows8single 只减到 8 行副本，556.3 GPU、4.506 ms，未保留。stripe 取消每个 CTA 的 64×64 热区副本，沿用已有的双缓冲、逐行版本和定价屏障。第 a 行由全局 warp a mod 64 唯一更新，所有 CTA 从旧版本读，下一轮选行前完成同步。保留局部定价缓存和每 CTA 方向、比值计算，不增加同步。

9 world 第 89–144 帧 gridtrace9 → stripe9，90 次回退核调用，CTA 共享 79376→46096 B，寄存器 126→122，核重叠区间并集 19.525→7.724 ms，平均并发 1.85→2.69，均摊 18.82→7.01 ms。两次轨迹非逐位一致，不能视作同一换基序列。公开入口同配置第一折 600 帧，同期 stripecontrol1/13 对 stripe1/13b，单 world 4.288→4.217 ms，13 world 550.0→570.4 GPU，含控制 501.6→523.3，均通过搬运。stripe13 与另一个进程初始化重叠，排除。历史 verified13 为 594.4，尚未证明整折改善超出跨时段波动。

halfprice 仅在 NATIVE_DIRECT 用 8 CTA，覆盖 8×128×5=5120 缓存行，超过该分支原有 4096 行界限，选行、基逆分配按实际网格步幅，其他路径仍用 16 CTA。halfprice9 与 stripe9 同窗口 90 次，回退核并集 7.724→4.772 ms，平均并发 2.69→4.07，均摊 7.01→4.21 ms。半网格寄存器 122→128，局部内存 0。halfprice1/13 完成搬运，4.139 ms、563.9 GPU、515.5 含控制。相对 stripe13b 整折吞吐低 1.1%，未证实整折收益。保留直接路径缩网格以减少重复计算。

线搜索 grid32one/multi 为 4.409 ms、599.5 GPU，按并发数固定缩网格 schedls1/13 为 4.189 ms、582.3 GPU；按本轮任务数合并平面网格队列 tilels1/13 为 4.505 ms、583.6 GPU，全部撤回。lsclock 单 world 第一折临时在 19 列后附加 5 列 globaltimer 与行数统计。平面准备/压紧积分/收尾累计 CTA 秒 0.440/4.400/0.028，网格 0.353/5.673/0.055。网格列表非空时 323712 块次合计 1177410 条需积分或修正的行，平面 186000 块次 1162477 条。CTA 时间包含等待和重叠，不是 GPU 墙钟时间。已撤探针。

splitq 将最多 7 条有效行的块分为两半，同时执行 8 点与 4 点求积，复用空闲共享槽传递粗积分。1–128 行逐项枚举九个步长与十二个采样，覆盖无重复。splitq1 为 4.367 ms、splitq13 为 566.9 GPU、516.6 含控制。搬运均通过，单 world 未获益，撤回。

方向残差版以九个步长加起点替代每候选的分段积分，首次 dir1/13 为 3.983 ms、667.6 GPU、601.7 含控制，搬运通过。清理未用参数后 dirtrace9 闭指 terms 16.30 ms、finish 2.67 ms，旧 halfprice9 为 64.14/2.79 ms，均为同窗口按并发均摊。dirfinal1 为 3.895 ms，但 dirfinal13 搬运检查报第 333 帧相对漂移 155.84 mm，未验收。

slopeA、origA 通过 shared_scenes.py --production-impact 加载同一模型，公开 Simulation，5×10、ABD、8 pass，初始位置速度逐项相同，PCG manifest 相同。10 kg 上箱、5 kg 下板、100 kPa，200×10 ms。新旧最大边应变 3.17/4.37%，末 50 帧相对板面最大峰峰值 1.957/0.286 mm，布边持续振动。G1 100×20 ms，按胶囊端点及球心的仿射支撑函数计算，新旧最小地面净空 0.0051/0.0021 mm，关节原点最大偏差 0.0966/0.0996 mm，末 10 帧骨盆竖直峰峰值 1.30/0.41 mm。两者落姿不同。未使用 Franka 专用 Hybrid LP。已恢复方向残差版 AOT，不能据此宣称无退化。

2026-12-04 build/prod-work.wkg0. Endpoint work on production Franka first fold 5x10 passes 8. Nine-world profiler 89–144 concurrency-weighted terms/finish ms before 22.56/2.26 vs after 19.80/2.48 for shared row broadcasts, 96→118 registers/thread. Unprofiled single ms / 13-world GPU / wall: baseline 4.089/638.8/582.8, fast 4.223/620.3/563.1, compact 4.271/634.4/574.9. Warp variant validated sandwich only. Rolled back all three. DAT offers/commit grids from 24/24 to 4/14 via soft count (jobs1/13) 4.343/627.5/569.6, all transport passed, not bitwise identical. Rolled back. Each timing one run.

2026-12-04 build/prod-work.wkg0 indexed. model/joint_block.py groups eligible two-column rows by unordered pair in 256 shared buckets. Full directed keys checked including same-sign partners. Products and minimum unchanged. Head table costs 1024 B per CTA. Nsight Systems 9-world first-fold frames 89–144 before/indexed, 12888 propagation calls each, registers 64, mean kernel 13.62/7.98 us, concurrency-weighted 32.53/26.39 ms. No profile-based total speed claim. Unprofiled first-fold runs index1/index13 4.013 ms, 625.2 GPU, 567.1 end-to-end. Immediate reverse control matched13/matched1 613.3 GPU, 559.3 end-to-end, 4.259 ms. Earlier single/multi 4.089 ms and 638.8/582.8. All passed transport, trajectories not bitwise identical. Retain index for kernel savings; multiworld benefit unresolved. Rebuilt indexed production AOT.

2026-12-04 build/prod-work.wkg0, same public first fold 5x10. Onefront reduced direct subset from 4 CTAs to 1, 504 calls mean 398.8→486.86 us, rejected. Shortprice retained two coefficients per lane, streamed remaining terms without reordering, 168→128 registers, still 27940 B shared, 434.54 us, rejected alone. Fourcta combined with shared scratch removal for unreachable wide basis caching in SaveLoss. 128 registers, 24880 bytes, mean 382.56 us, concurrency-weighted 23.95 vs indexed 24.78 ms over frames 89–144 across nine worlds. Full first-fold four1 3.999 ms, four13 640.97 GPU and 579.28 end-to-end, no early release. Reports and sqlite copied from temporary RAM storage. Retained; timings overlap prior runs, no robust end-to-end gain established.

2026-12-04 build/prod-work.wkg0. First fold unchanged 5x10, 600 steps. Summary warp reduction preserves the binary tree, 40 registers, 5120→3840 B shared. Capture initial recording separately, replay only at first launch. 9-world closure 89–144 fourcta/warpsum/once summary 12.40/11.76/5.67 ms, 1008/1008/504 calls. Record 2.98→1.35 ms. Single ms and 13-world GPU/wall four1/13 3.999 641.0/579.3, ws1/13 4.003 626.0/568.1, once1/13 4.007 648.5/582.9. All worlds passed transport. Trajectories not bitwise identical across runs, including before release in some worlds. Single runs do not establish a throughput improvement.
2026-12-04 build/prod-work.wkg0 packmat. BSR destination table six to two int32 per task with direct destination load. Four 10 kg sandwich poses, 800 steps q/pose exact. Nine worlds closure 2520 material calls, registers 94→80, mean 65.61→72.73 us, weighted 32.66→32.40 ms. First fold 600 frames all transported. GPU 13 worlds 648.53→640.98 steps/s, single 4.007→4.094 ms. No GPU gain demonstrated, restored source and rebuilt assembly_bsr_runtime and manifest.
2026-12-04 GPU stride DAT trial build/prod-work.wkg0. 9 worlds closure same 12888 propagate calls, weighted 25.25→22.31 ms, mean 7.72→7.86 us. Finish 10998 calls mean 5.84→5.43 us, 56→64 regs. Single 4.007→3.871 ms, 13-world before/stride/restored 648.53/621.79/635.29 GPU steps/s. Per-world last 404 steps 710.62→749.64 ms, closure 117.20→114.04 ms. No full-fold throughput gain. Reverted and rebuilt model_joint_block and manifest.

2026-12-04 build/prod-work.wkg0 carryevents/carrycount. Optional VERTEX_PROFILE_TRANSPORT=1 splits the last 404 steps into seven 32 and six 30 step graph launches without changing controller feedback. stats also snapshots public DAT report after each segment. Default uninterrupted timing unchanged. Nsight Systems node capture starting at 197 returned CUDA 700 for 404, 16 and 1 step submissions. No kernel evidence from those attempts. Events only, 13 worlds passed, 640.27 GPU steps/s. Per-world ms 197–228 1.261, 389–420 1.870, 571–600 2.154. Separate stats run: all sampled routes NATIVE_DIRECT; median final_rows at 228 1967, at 324 2157, at all endpoints 388–600 1956. final_dual[1:3] are running maxima, not per-step counts. No causal attribution to simplex.
2026-12-04 clocks13 SM mean first/last segment 2139/2012 MHz at 50 W. carrylive 13/13 transported. Frame 228/420/600 median cloth live rows 1243/2717/4015, normal dot force >1e-6 N 16/312/440, mixed rows 40/14/0. GPU segment ms per world 1.38/1.97/2.15. Excludes plane rows. Observational, not kernel attribution. G-Watch not installed.
2026-12-04 Temporary timing probes removed, solver_run rebuilt. Same diagnostic segment and contact snapshot protocol carrylive/phases13/stages13 all 13 transported, GPU 625.43/621.66/609.58. Single runs, drift and probe effects confounded. 229–260 vs 571–600 per-world elapsed coarse assembly 3.36→6.19 ms, fine numerical contact 0.71→1.83 ms. Overlapping and perturbed, not exclusive costs or causal attribution. No production throughput claim.
2026-12-04 row32 one warp per soft contact row, 3072 B vs 6144 B, no cap. All 800 sandwich poses/vertices exact. Uninstrumented row321 3.900 ms, row3213 641.64 GPU, 13/13 transport. Prior reverse13 635.29 and once13 648.53, within variation. IKET default tracker and warp-trace both failed on SM89 before launch (getPreloadingModuleData err=2). Logs in build/prod-work.wkg0.
2026-12-04 ballot13 627.54 vs row3213 641.64 and restored row32return 626.80 GPU steps/s. Single 4.141 vs 3.900. All four sandwich trajectories bitwise matched. No gain above noise, restored row32 and rebuilt BSR and manifest.
2026-12-04 rank13/1 warp ranking for short contact lists. 800 sandwich steps exact, 13/13 transported. GPU 632.44 vs row32 626.80–641.64, last 404 1.8006 vs 1.7468–1.8231 ms. Single 4.059 vs 3.900 ms. No gain established. Reverted and rebuilt.
2026-12-04 lazyrow13 627.66 vs restored control row32return 626.80 GPU steps/s, single 4.018 ms. All four impact controls exact. No reliable gain. Restored original material access and rebuilt BSR including original ABI.
2026-12-04 IKET tracker and warp failed to load sm89. Forced final search without reuse slack: 633.88 world-steps/s (13), 4.057 ms (1), no clear gain. Direct queue passed four sandwich trajectory checks but failed first-fold transport (173.3 mm drift vs 26.2 mm patch diameter). Reverted both changes. Reports in build/prod-work.wkg0.
2026-12-04 Restored row32 production AOT, restored16 24.5554 ms per batch, 651.59 GPU world-steps/s. Direct queue failed transport and raw GPU throughput 632.23, so no further pursuit.
2026-12-04 ref3216 one warp per references row, dynamic stride. 800 impact steps exact. 657.12 vs 651.59 GPU steps/s, single 3.908 vs 3.900 ms. Transport passed. Difference within run noise.
2026-12-04 unroll416/1 exact sandwich and transported, 656.31 vs 657.12 GPU, single 3.905 vs 3.908. Restored smaller graph.
2026-12-04 soa128w16/1. Destination storage 16*ceil(tasks/32)*32 bytes vs 24*tasks. 800 impact steps exact. 658.43 GPU steps/s vs ref3216 657.12. Single 3.860 vs 3.908 ms. No statistically established speedup. Kept for smaller footprint.
2026-12-04 div32w16 AOT assumed_align 128 and dynamic stride divisibility 32, padded factors and forces. All 800 sandwich steps exact. 662.06 vs 658.43 GPU steps/s. Single 4.045 and 3.966 ms vs soa128w1/soa128return1 3.860 and 3.812. Rejected combined change and rebuilt. No attribution to alignment alone.
2026-12-04 vec4w16/w1. CuTe autovec_copy of aligned float4 membrane vertex. nvdisasm prevec4/vec4: scalar LDG.E 169 to 115, LDG.E.128 0 to 18 (static). All four sandwich controls exact, first fold 16/16 and 1/1. GPU 660.61 vs 658.43, wall 599.72 vs 597.85. Single 3.978 vs 3.812–3.860 ms. Reverted as no convincing overall gain.
2026-12-04 Final checks (build/prod-work.wkg0). late9run, 571–600 only, nsys concurrency-weighted share of kernel-active time: contact 5.63%, material 4.23%, terms 6.09%, PCG 10.78%. Not exclusive or projected savings. lsvec16/1 and lswide16/1 647.98/650.45 GPU steps/s, single 4.013/3.828 ms. Explicit divisible offset produced four LDG.E.128 instead of 16 scalar loads. No throughput gain, restored and rebuilt.
joinlast16/1 retains one independent chain on caller, one less fork/join. run.json and solver equal respective soa128w16/w1 controls. Single unchanged code path 3.932 ms. 16 concurrent 667.34 GPU and 602.38 wall world-steps/s vs 658.43/597.85. One run per configuration, small difference within observed variability. All 16 and single completed 600 steps and passed transport. Four sandwich controls exact. Stop per user request. 1000 GPU world-steps/s not reached.
2026-12-04 Contact incidence compaction trials, unchanged PCG BSR. ordcoo16/1 ordered ballot filtering 658.03 steps/s, 4.057 ms. flagcoo16/1 per-slot flags 654.90, 3.934 ms. joinlast16/1 667.34, 3.932 ms, restored cooctrl16 667.31. Four sandwich poses exact for each version. Reverted and rebuilt both modules. This tests assembly alone, not a BCOO SpMV.
2026-12-04 New residency trials. splitpt16/1 split point CTA 256 plus 1024 joint, 637.06 GPU and 4.274 ms vs restored retjoint16/1 620.73 and 4.191. Mixed, reverted. Mesh delayed loads alone 168 registers unchanged. min_blocks_per_mp=4 lowered to 128 with 32 B stack, 8 static local loads and 8 stores. mesh128w16/1 628.44 and 4.097 vs restored retmesh16/1 628.46 and 4.095. Both variants passed four exact sandwich comparisons and transport. Original modules rebuilt.

### GPU concurrency sweep, contact-count dispatch

Production impact replay, 5×10, original dt and full recording. At 16/32/64 concurrent worlds the 10 kg sandwich measured 3142/3494/3448 world-steps/s and ABD G1 1572/1761/1712. All q and pose arrays matched native across all worlds. One run each. In a separate node trace, G1 at four worlds spent 18.1% of overlap-weighted kernel time in simplex, 9.2% in run_components, 5.5% in full_prepare, 11.6% in propagate and 7.5% in body_chunks. Sandwich at one world spent 27.7% in PCG. Node tracing failed with CUDA 700 on larger runs including a sandwich dense control. Cause unresolved. Do not extrapolate node percentages to 32 worlds. Results and hashes in build/prod-work.wkg0/scale-results.

### Live grid sizing

The concurrent replay path captures CUDA graph SWITCH nodes with 1, 2, 4, ... CTAs up to the existing ceiling. Mesh response and BSR emit use 128 rows/CTA, line search 16, point propagation 1024 candidates, point refinement 128 candidates and pricing 128 retained rows. Direct eager launches and tensors with multiple worlds in one launch retain the full grid. Empty mesh chunks bypass warp reduction while preserving the lane-zero plane contribution. Grid selection changes neither contact coverage nor solver budgets.

At 32 worlds the 10 kg sandwich reached 3889.5 and 3806.3 steps/s, G1 1867.9, versus 3494.1 and 1761.3 before the assembly and pricing changes. G1 with the two-level policy reached 1946.3. All replay q and pose arrays matched. Four sandwich postures matched for 800 frames. Franka 5x10, 600 frames, 16 worlds reached 671.6 vs two-level 673.9 steps/s, single 4.257 vs 4.245 ms. No early releases. Small differences are inconclusive. See build/prod-work.wkg0/scale-results/stair*.

### Queue dispatch and Wuji

Paired second wave after prediction measured 677 vs 672 steps/s on Franka. Removed additional dependencies. Scheduling persistent geometry, scatter, page filtering, pair filters and narrow phase from current counts measured 681.37 Franka steps/s. Sharing a switch for both narrow phase grids using the larger queue gave 681.36, 4.522 ms single (slower than 4.257), 16/16 and 1/1 no early release. The 32-world sandwich and G1 rates were 3897 and 1960, all q and pose arrays matched. Four single sandwich poses exact. Single sandwich node trace before merging switches recorded 1.98 average bounds blocks vs 128 and 8.17/10.47 VT/EE blocks vs 128. Timings do not establish improvement in single-world latency.

Wuji stiff-64 dynamic drives, 490 steps at 5 ms, 5x10 joint DAT, no final LP as in the original hand setup. Public recorded position targets with velocity updates. Switching every tested grid to its current maximum in a staged Python runtime gave 973.48 / 942.64 steps/s at 16 / 32 worlds. This is a maximum-grid ablation, not a historical baseline. Dynamic grids gave 1079.01 / 1061.30. handCtrl16 actually imported the dynamic checkout, so its 1107.59 is a dynamic repeat. Both ablations and all worlds matched handB1 q/pose exactly. Hold minimum ball clearance 93.011 mm (frames 290–330), final 0.499 mm. Artifact metadata in build/prod-work.wkg0/scale-results.

### Single stream latency

Same-binary maximum-grid control maxGridFrB1 4.025 ms, fully dynamic liveRepeat1 4.503 ms. Combined queue selection bundlefr1 4.335 ms. Switching only repeated sweeps latencyA1 4.120 ms, limiting ordinary grids to two CTAs per SM wavesFr1 4.392 ms. Serial/single now captures the direct full grids; only concurrent world batches use count switches. Final directFr1 4.061 ms, directFr16 678.16 GPU steps/s. Four native sandwich poses exact, 600-frame first folds completed without early release. Single-run differences under 1% are unresolved. Concurrent queue dispatch now selects scatter, page filtering and both scans together from live prefix counts; all grid-stride coverage retained.

### Scratch reuse and serial regression check

Full simplex now uses implicit row identity, retaining explicit subset indices. Final endpoint indices reuse raw scatter scratch after its last read. Four sandwich poses match exactly. aliasFr1 3.968 ms vs maximum-grid 4.025 and fully switched 4.503. aliasFr16 677.21 world-steps/s, all 16 first folds completed without early release. aliasM 32-world sandwich 4115.08 and G1 1990.19 world-steps/s, zero q/pose differences. These runs retain the direct serial dispatch. No independent speedup attributed to scratch reuse. The earlier 18-world trial was interrupted under memory pressure and has no valid timing. Rejected line-search minBlocks6 (644.73 at 16, 4.165 ms single).

Rejected query-sized direct filter grid. qcapFr1 3.998 ms vs aliasFr1 3.968 ms. Four sandwich poses exact, first fold no early release. No measurable gain, removed the extra dispatch option.

### Live geometry dispatch control

Using max(VT,EE) at 64 pairs/CTA for response_geometry gave 696.73 and 698.80 Franka GPU steps/s, but switching back immediately gave 703.71 at 16 worlds. All first folds completed without early release. The apparent increase over aliasFr16 is not attributable to this switch. Dynamic variant gave sandwich/G1 4069.76/1965.95 at 32, Wuji 1093.83 at 16, zero trajectory discrepancies vs native references. Four serial sandwich poses exact. Removed the extra switch. Metadata under scale-results/geom*.

### Outer graph and overlap analysis

Carrying the final refresh into the end of the repeated CUDA graph body removes the nested IF for Hybrid DAT. Four sandwich trajectories exact, carryFr16 700.31 vs geomOff16 703.71, all 16 transported. Reverted. Late 30-frame trace mean per-world wait at frame join 0.217 ms. Using dt divided among concurrent kernels (not SM counters), 56.4% of group_query's weighted time overlapped no other kernel family, versus 14.9% for pcg_12 and 6.7% for material. 65.6% of group_query's weighted time coincided with another group_query. This identifies a same-family scheduling concentration, not proof of contention. See build/prod-work.wkg0/overlap.py and scale-results/overlap.txt.

Three-group stagger (phaseThree16) released each follower stream after the leader's first contact refresh. Four serial poses exact, 32 sandwich worlds exact at 3874.94 steps/s vs 4115.08 independent. Franka 675.49 vs 703.71 independent, 16 transports. Reverted cross-stream edges. These timings do not establish whether overlap increased.

Query stack pitch 88 vs 80 separates same-depth subgroup accesses but costs 512 extra shared bytes per CTA. bankFr16 682.61 world-steps/s, all transported, four sandwich trajectories exact. No reliable improvement vs 677–704 range. Reverted, rebuilt contact_dat_search and hybrid_dat_kernels plus manifest, bankRestore four trajectories exact.

### Matched dispatch audit

Current production auditLive16 685.37 vs verifiedMax16 652.63 GPU world-steps/s (+5.02%). GPU totals 14007.07/14709.75 ms. Identical run.json (including both AOT hashes, controller and 2 N preload) and report solver, 5x10, 8 intermediate sweeps, 600 frames, 16/16 transported each. Four verifiedFF poses exact. The fixed control used sitecustomize to preload the staged runtime and logged AUDIT_FIXED_GRID during binding only. Discard auditMax16 as a fixed control: entry-point source precedence gave production (683.66). Historical maxGridFrB1 and handFixed16 logs independently confirm staged imports. No statistical confidence interval from one verified pair. Reports under build/prod-work.wkg0/scale-results.

BSR active vertex switch activeFr16 687.28 vs auditLive16 685.37, 32 sandwich 3965.90 exact. Jacobi finish grid reuse finFr16 683.16, four poses exact and 16/16 transported both trials. Neither retained. Historical optional spatial_fem_dominance (9dc8979 parent, disabled by default) tested same-endpoint redundancy over the unit box. Removed in 9dc8979. Current subset masks and final certification are different operations. No evidence that the historic flag ran in the production timing controls.

Historical 0 mm Franka prewrite filter (outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/prewrite/zero-mm/counts.npy, sum six calls/frame): f1156 211109→70067, f1178 214239→74564, 59.57% removed overall. Marker counts, not measured dynamics assembly savings. Restored DAT prewrite trial writeFr1/16, 4.050 ms and 667.36 GPU world-steps/s with 1/1 and 16/16 transported. Four sandwich poses exact. Prior auditLive16 685.37, follow-up off run terminated before reporting. No demonstrated throughput gain. Reverted. DAT candidates do not feed contact response. Soft numeric assembly already excludes zero force and zero curvature via numeric_slots.
Rigid numeric skip rigidZ16 669.74 GPU world-steps/s, 16/16 transported and four exact impacts. No gain over auditLive16. Reverted. Response already performs static anchor AABB rejection before closest-feature geometry. Old swept DAT distance is not the new anchor distance.
Ordered incidence tile gather incGather16 695.74 vs immediate incCtrl16 688.76 (+1.01%). Four reference sandwich poses exact in both. Single pair within observed drift. Original source and AOT restored pending replication.
Direct finish by numeric count rejected on flat (frame 13). Moving ordered material RHS alone passed all four exact cases but 690.87 vs 688.76 steps/s did not establish a speedup. Both reverted.
xyzFr16 single-pass free vertex RHS 713.72 GPU world-steps/s in one replay. Not replicated, reverted before production cleanup. Selected timing manifests retained in build/prod-work.wkg0/scale-results. Other temporary builds and full traces retired.
