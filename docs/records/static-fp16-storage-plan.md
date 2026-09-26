# 静态规划＋FP16向量存储预算

2026-09-26。当前probe_110、8world、6603顶点/world、50sweep/substep。用户授权重新设计存储；此处只有设计及静态计量，未改数值kernel或默认实现，未编译/运行GPU，未做CPU物理验证。

实验定义：`docs/contracts/static-schedule-storage-experiment.md`。数据：`static-fp16-storage-budget.json`；复现`python scripts/estimate_static_fp16_storage.py`，输入为上一轮`static-schedule-budget.json`。

## 推荐的完整数据路径

1. 拓扑规划生成常用32程序、邻点别名、有限槽覆盖顺序和物理binding；物理位置流保持邻接局部性，同类程序决定job顺序，避免运行时再做多级ID映射。数值每world独立。
2. rest延续已验证的FP16表示。材料五项采用half4主段＋half/原分支标志尾段（12B），弯曲材料half2＋标志（6B）；不填大记录、不在每关联项重算派生除法。prior直接在原substep准备阶段生成FP16 residual。
3. FP32主Q保持，另有half4材料Q读取副本。预测阶段初始化；原per-color DAT之后apply写回FP32最终位置时同时写half4。local的材料中心/邻点都读同一FP16状态，惯性与接触仍用FP32主Q。无额外逐sweep压缩/全图解压kernel。
4. Q记录为[physical_vertex,world_pack,world,half4]，同world的xyz连续，world连续排列；8B对齐，目标一次64bit向量读取。tet/rest等长记录分为对齐的64/128bit主体＋紧凑尾数组。整数binding用uint16，头/偏移用uint32，越界时在规划阶段选32bit格式。
5. 8个邻点槽先保存打包half4，优先直接FP16操作数、FP32结果/累加，不能直接表达的标量操作只在消费点转换；不提前展开整表/全部邻点。固定程序按首次/末次使用规划保留和覆盖，不引入运行时cache查询或producer warp。实际寄存器可能包含16个packed字＋6–9个解码临时float，不能保证一定比24个FP32坐标更少。所有H/RHS/3×3运算保持FP32。当前sm89支持混合精度MMA，不支持`fma.f32.f16`标量PTX；TileLang及公式适用范围的核实见`static-fp16-arithmetic-audit.md`，不能将矩阵支持等同于local无成本替换。

## 每sweep逻辑字节预算

|材料输入部分|当前基线|只加静态复用|静态复用＋FP16向量存储|
|---|---:|---:|---:|
|关联描述、参数绑定及向量尾部|3.656MB|2.399MB|1.417MB|
|材料/rest填表|2.757MB|3.025MB|2.874MB|
|邻点Q读取|32.141MB|19.590MB|13.060MB|
|prior/Valid与独有tet volume|6.283MB|6.283MB|4.711MB|
|新增材料中心Q16读取|0|0|0.423MB|
|读取子集合计|44.837MB|31.297MB|22.484MB|

最后一列含8B half4的真实padding；原来12B xyz只省1/3。tri prior由12→8B，弯曲prior＋Valid由5→4B；tet prior6half分8＋4B（本fixture tet阻尼关闭，不能把未执行的prior读也算作节省）。几何已经FP16，不再次减半。材料表五项20→12B，弯曲8→6B，包含原分支标志；细尾字段没有强行全部补成128bit。

整数ID的16bit编码加0.204MB保守向量尾部预算；这是假定每顶点两个binding流、每静态block两个row流各最多14B尾部，尚未生成最终地址布局。组头、窗口计数/偏移不按16bit减半。最终实现必须以实际padding替换预算。

额外维护：Q16分配0.423MB，apply每sweep多写0.423MB；预测融合初始化按50sweep摊销0.00845MB/sweep。编码使用浮动原点时，额外原点读取源级载荷上界0.634MB/sweep；固定零原点不需要这笔读取。读取子集加增量维护为22.915–23.549MB，对原44.837MB材料读取子集净字节节省约47.5–48.9%。原有apply/接触/惯性/DAT等共同流量均排除，因此不能称为整个sweep总流量下降一半。未计入编码/解码/舍入/标志的指令时间。

## 加载条数和剩余限制

邻点坐标源级标量load事件：当前8.035M次；只静态复用4.897M次；若每half4确实生成一次64bit载入，目标1.632M次。这个数是各world逻辑操作之和，不是NCU warp指令数，解码等额外指令尚未扣除。仅更改dtype不保证向量载入，TileLang生成代码必须核对。

若未来覆盖所有程序，8邻点槽的Q请求7.001MB可进一步变成4.667MB half4；当前32程序只对应13.060MB，不能借全覆盖数字宣称当前结果。当前严格同绑定分组的非空block仍415→864，未被存储改动解决。后端不能向量化或发生spill时，不能继续用理想载入次数预测性能。

Q16是新材料求值近似，不能沿用旧几何FP16的质量结论。当前设计保持FP32主状态、原接触/DAT力律；不意味着运动/抓取一定不变。既不加物理clamp，也不放宽材料刚度掩盖误差。下一实现门槛依次为生成代码资源/向量宽度、GPU同编码控制与原FP32误差、同预算动态/抓取及含维护成本计时。此次只完成规划，整体性能目标仍open。
