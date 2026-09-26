# 小表与单整数索引

2026-09-26。8worlds、6603顶点/world、原8色、16vertex×8world tile。独立实验，默认未切换。

材料和静止几何分开去重，一个int32的低6位选几何行、高位选材料行；均查shared。几何按原storage的二次幂缩放存FP16，材料/历史/体积/计算仍FP32。每个world独立存数值，等价类别必须逐world成立。窗口最多64条几何、16条材料；原incidence与颜色顺序不变。模板随材料/rest/塑性/拓扑编辑失效，不每sweep重建。

|表示成本|先前联合FP32表|本版|
|---|---:|---:|
|表分配大小，8world合计|2.931 MB|0.549 MB|
|每轮逻辑填表量|12.040 MB|2.757 MB|
|关联项int32索引分配|0.524 MB|0.524 MB|
|窗口/行号元数据分配|0.175 MB|0.144 MB|
|shared/block|32 KiB|20 KiB|

几何模板141/492/1473条，材料2/34/1条（膜/弯曲/tet）。1109窗口/轮、每窗口两次block同步；不宣称跨kernel驻留。每轮填表＋索引＋窗口元数据的逻辑预算约3.426MB，另有逐tetFP32体积、历史/valid、位置、拓扑及接触，不能把3.426MB称为全部local流量。不同原FP32tet即使量化后几何相同，体积仍按各自原值读取。表构造约0.177s是CPU静态表示构建，不是CPU物理解算；频繁编辑的增量重建仍未接入生产。

|同一解码FP16几何下的实测|direct|小表|
|---|---:|---:|
|local/sweep中位时间|442.88 μs|398.25 μs|
|50轮中位时间|22.144 ms|19.913 ms|
|全局读sector请求|91.611 MB/轮|60.875 MB/轮|
|L2读取|43.722 MB/轮|30.133 MB/轮|
|DRAM读取|1.772 MB/轮|1.596 MB/轮|
|long scoreboard|43.34%|33.00%|
|short scoreboard|2.27%|3.22%|
|barrier|0.00%|3.41%|
|寄存器/线程|103|133|
|资源允许驻留blocks/SM|4|3|

五组交错计时；小表计入一次GPU表准备/50sweeps及每窗口填表/同步，排除编译、恢复和诊断。中位local耗时下降10.08%，L2读量下降31.08%。NCU与普通计时分别采集，时钟未锁定；第一组计时显著较慢，保留全部原始样本。等待百分比是active-warp统计，不是墙钟时间；不能声称省掉44.63μs的纯读取等待。无spill；共享读bank conflict138410/轮（不是耗时），新窗口与转换增加指令/同步，仍有明显剩余成本。

一次逐色GPU对照：与**同一解码FP16几何**的direct比较，8色proposal、DATfactor、位置差全部0，非有限值0。另对原FP32几何测舍入影响：8色最大位置差2.42982μm、proposal差2.42982μm、DATfactor差0.00311828，零模式差0。未检查所有内部物理分支或完整动态抓取，不据此声称长期运动等价。

代码：`small_table_plan.py`（表示/窗口），`small_table_prepare.py`（GPU准备/解码），`world_pack_small_table.py`（数值local）。生成代码只有入口读取GeometryTable/MaterialTemplates；关联项消费一个TemplateIds，无逐元素MaterialIds/原Geometry读取。位置/历史/体积/接触的全局读取尚在。未手调线程数/warp角色/寄存器上限，沿用原128-thread基线和TileLang代码生成。

复现：`scripts/build_small_table.sh`；在原1500MiB cgroup、2.5GiB主机保留及30s执行watchdog下运行`probe_small_table.py`，再单独运行其`--fp32-reference`；`profile_small_table.sh global/table`；Nsight Python API运行`analyze_small_table.py`。原始数据`results/small-table-{check,fp32-reference,analysis}.json`及两份`-counters.ncu-rep`。最初编译因主机余量不足被保护中止，余量回升后同一保护配置编译通过。无参数扫描或CPU物理验证。

本版完成参数压缩/索引路径及有限GPU验证；没有完成全输入片上化、动态验证或总体吞吐目标。
