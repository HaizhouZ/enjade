# Shared 材料表实验

8worlds、原始8色顺序、16vertex×8world逻辑tile。只将PreparedMaterials从全局查询改成block入口一次载入shared。各world材料值独立，材料/接触方程、即时非线性装配、累加顺序和逐色DAT不变。默认未采用。

|指标|Global|Shared|
|---|---:|---:|
|每轮local中位时间|419.64 μs|426.17 μs|
|L1接收到的global读取请求|91.611 MB|85.685 MB|
|L2读取量|43.705 MB|50.640 MB|
|L2命中率|99.22%|99.25%|
|long scoreboard|43.13%|41.08%|
|short scoreboard|2.27%|3.22%|
|barrier|0.000%|0.136%|
|寄存器/线程|103|105|
|shared/block|0|9472 B|
|资源允许驻留blocks/SM|4|4|

一次逐色GPU检查中8色proposal、DATfactor和位置差均为0，非有限值0。无spill。生成代码中PreparedMaterials只在入口出现一次加载循环，其后全部使用CachedMaterials，只有一个__syncthreads；无手写warp角色或寄存器上限。表加载9472×55×8=4.168MB/轮（逻辑量，已包含于实际local计时）。Shared读取bank-conflicts计数22250/轮，原版0；不能从计数直接换算损失时间。

五组交错50轮local计时中位20.98176→21.30842ms，shared慢1.56%，样本波动显著，结论为没有证明收益。两边profile时钟1.740/1.820GHz，不能拿profile耗时当配对速度比较。总global请求减少6.47%，L2读取增加15.87%；全局依赖等待仅下降2.05个百分点，同时shared依赖等待增加0.95个百分点。全局请求的减少没有转化为实际L2流量减少；尚未独立归因L1容量/访问调度变化，不能断言全部由shared挤占L1导致。

范围：相同固定Q的50×8local图，计时包含填表和同步，排除编译/恢复/诊断。GPU对照另含一次实际位置更新的local/DAT/apply遍历。不是完整物理子步或抓取验证；不据此认证总体加速。未继续扩大试验或做参数扫描。

复现：scripts/build_shared_material.sh；PYTHONPATH=src .venv/bin/python scripts/guard_gpu_check.py --min-available-gib 2.5 --timeout 30 .venv/bin/python scripts/probe_shared_material.py；scripts/profile_shared_material.sh global/shared。解析使用Nsight extras/python下的ncu_report运行scripts/analyze_shared_material.py。原始结果results/shared-material-check.json、shared-material-analysis.json和两份-counters.ncu-rep。

用户追问“到底在等待什么、从哪到哪”：对当前 shared 二进制补采一次8色 native PC（已编译、无算法修改），报告 `results/shared-material-native-pc.ncu-rep`，提取 `results/shared-material-native-pc-analysis.json`。同一1500MiB/2.5GiB余量保护，45s执行超时；8 kernels完成。

|等待处：producer → consumer PC|数据来源及用途|占本次未发射long-scoreboard样本|
|---|---|---:|
|2650 → 2660|Descriptors全局读取 → 单元有效性判断|9.42%|
|2680 → 2700|Descriptors全局读取 → 材料ID数组地址|9.79%|
|2740 → 2750|MaterialIds全局读取 → shared材料表地址|6.37%|
|2780 → 2a80|Descriptors全局读取 → Prior数组地址|7.33%|
|2c40/2a60 → 2c90|AllQ邻点坐标全局读取 → 当前边向量相减|9.43%|
|0f80 → 1030|Geometry逆静止矩阵全局读取 → 当前变形乘法|4.07%|

核对生成代码434/448/480/253行与SASS寄存器生产者。表中是消费者定位，不将同一scoreboard组的所有等待唯一归给某一load，也不把样本比例当墙钟占比。连续range的L2命中99.25%不能用于断言每个PC均命中L2；大部分L2读取命中，而不是每次读取显存。材料系数本身已经shared → 寄存器，但索引/材料ID仍经全局缓存路径 → 寄存器后才能确定shared地址。静态Geometry、子步内不变Prior也仍逐incidence读取；这不是它们每色都变了。材料表搬入shared没有完成整个输入工作集的片上化；当前结果不证明净加速。

用户问完整片上输入方案的流量预算。拓扑计数结果 `results/shared-input-traffic-budget.json`，未运行GPU/CPU物理、未实现或认证新的kernel。原direct16vertex×8world分组下，128邻点窗口共有110663次唯一邻点装载，FP32八world共10.624MB/轮；原活动incidence坐标读取31.785MB。材料表每block一次入口填充4.168MB，原源级系数读取12.774MB；静止几何/历史/体积仍20.562MB。三项逻辑读取合计65.121→35.353MB（−45.71%）。64邻点窗口则合计46.903MB（−27.98%）。新邻点计数含非活动目标的邻点，预算偏保守。

这只是装配数值输入子集，不是全local实测流量：未含拓扑/材料ID/valid、接触、中心/惯性、factor重置与proposal读写，更不含DAT/apply/dual/检测。需要在分窗暂存几何/历史时保持对应Q窗口驻留，才能实现该复用计数；材料/Q已占21760B，其他workspace另计。单纯搬移加载位置不会减少唯一几何/历史的字节量。不能拿35.353MB与实测91.611MB全局sector请求或43.705MB L2读取作直接百分比比较。全套硬件流量仍待实现后测量。
