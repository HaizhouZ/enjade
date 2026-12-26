# 固体分支验收表

2026-12-24 · `feat/mpm-rod-fiber` · 调度对照 solid71、拓扑对照 solid76、干净构建 pkg78、旋转切断 solid82、断裂和夹具 solid88、自接触及生命周期 solid98、节点力 solid104、CUDA 回归 solid110、黏土二次切割 solid118、绳索与支撑面 solid121、接触准入 solid128、跨材料迁移 solid133、混合切割 solid136、首错处理 solid137、受压混合切割 solid140、仿射角动量 solid141、分层壳 solid145、界面力 solid149、统一入口 solid151 · mimserver GPU 3

按可复现结果更新状态。已验证只覆盖表中工况。分支实现、现场测量和不足分开记录。旧构建的速度不能与新构建的物理结果合并成一次测量。完整过程见[实验记录](solid-1224.md)。

| 优先级 | 验收项 | 当前证据 | 未通过或未覆盖 |
|---|---|---|---|
| P0 | MPM Lite 调度 | [MeshBudget](#meshbudget) 覆盖混合接触、局部 DAT、混合 PCG 乘积、支撑和传输策略。17,248 粒子三例步时变化均在 1% 内 | 65,536 粒子两刀后预留四场快 12.4%，按需扩容慢 1.9%。三轮不足以证明普遍加速 |
| P0 | 混合求解与局部截断 | [局部接触的准入规则](#局部接触的准入规则)覆盖默认与显式入口。高速板均达到 34.38° 和 125 mm | 仅覆盖六个网格算例，不外推到杆或解析代理 |
| P0 | 断面接触、分场与动量 | [五组同初态复跑](../../results/solid-1224/final/branches.json) 超过 1 µm 的重叠从 71 对次降至 0，再关闭为 71。[带载两刀](../../results/solid-1224/final/budget71-fields.json) 覆盖预留与扩容。[旋转黏土二次切割](#旋转黏土二次切割)逐块平衡，[开口时的仿射角动量](#开口时的仿射角动量)含仿射项的相对误差低于 5 × 10⁻⁹ | [旋转材料](#旋转材料的力臂)正开口损失约 4.04% 平动动能。[受压切割](#受压切割与计时)新生断面最大重叠 0.074 mm。任意载荷下的动量及能量闭合未证明 |
| P0 | 切割和状态迁移 | [统一切割与迁移](#跨材料切割与状态迁移)覆盖杆、壳、四面体和 MPM，断绳两段的质心速度误差均低于 0.001 mm/s。[仅切右块](#切割时的接触与动量)时左块瞬移从 2.002 mm 降为 0。[切割点力](#材料节点上的外力)不再传给右片。[双试样受力断裂](#受力断裂与夹持边界)保持另一试样完整并消除夹具瞬移 | 协助匹配的几何信息仍需在 CPU 构建。约束使角动量校正不可行时会残留误差 |
| P0 | 混合动态拓扑 | [三种材料受压时切割](#三种材料受压时切割)、[同一世界的三种材料](#同一世界的三种材料)、[半切与补切](../../results/solid-1224/final/ligament-comparison.mp4)、[受力扩裂](../../results/solid-1224/final/failure-comparison.mp4) 、[直线扫刀测试](../../tests/test_solid_events.py)和[二次断裂](#自接触与二次断裂) | 在已接受构型上扫刀。刀具和材料同时运动的连续检测、带显式表皮 MPM 扫刀和任意交叉裂纹未覆盖。自接触 FEM 零开口会在提交前拒绝 |
| P0 | CUDA 稳定性 | [首错保护和分组验证](#cuda-首错跟踪)覆盖 13 个致命返回码。solid145 本机与远端各通过 449 项普通回归，远端 10 项界面定向显存检查通过 | **未解决**。mimserver 联合显存检查在不同用例报 716、719 和 700。本机测试收集阶段有 API 参数错误 |
| P1 | 黏土、雪、砂与普通 FEM | [材料对比](../../results/solid-1224/final/solid-comparison.mp4) 包含翻转、压痕、推雪、推砂及 J2 弯折 | 参数标定、分辨率收敛、轮胎压雪和雪球反复破裂 |
| P1 | 绳索、纸盒 | [断裂与撕裂记录](solid-1224.md#p1-与-p3-材料试验) 有[偏心断绳](#旋转绳索偏心切断)、[贴地切断](#贴地切绳与支撑距离)、预成绳结、纸盒压溃、连续撕裂及[完整三层盒逐层脱胶](#分层壳与混合切割) | 主动打结、夹爪缠绕摩擦、脱胶重复性和折痕寿命 |
| P2 | PCG 和混合吞吐 | [固定本构对照](../../results/solid-1224/final/mixed.json) 与[半切计时](../../results/solid-1224/final/ligament.json) | 局部 unit 额外成本和大规模高密度接触仍需优化。半切计时仅 3,072 粒子 |
| P3 | 共享场景、清理与可复现性 | 保留 ST-FLIP 场景与历史结果。[安装检查](../../results/solid-1224/final/pkg78/check.log)、[26 项专项测试](../../results/solid-1224/final/pkg78/smoke.log)和 [208 个包条目检查](../../results/solid-1224/final/pkg78/inspect.log)通过 | 从空目录构建并在两台机器安装验证。仅覆盖 sm_120，LLVM 链接 grid_sync.bc 时仍有数据布局告警 |

## 当前工作范围

固体扩展以复用求解器、材料状态迁移、跨材料编辑和运行成本为主。打结、夹爪缠绕、轮胎压雪、雪球破裂等独立演示不计入引擎功能缺口。折痕循环疲劳仍需材料模型验证。CUDA 内存问题由独立工作跟进，上表记录历史状态。保留共享实验和历史结果。

## 统一固体入口

solid151，mimserver GPU 3。[使用说明](../material-usage.md#one-solid-system)及[六项专项测试](../../tests/test_solid_system.py)。一个 `SolidSystem` 管理一个 SI 世界，接受独立 FEM、分层壳、Cosserat 杆束、MPM 和已有的显式表皮。每个世界只有一个独立 FEM 网格块、一个 MPM 域，杆束共用截面材料。各材料保留自己的塑性和破坏准则。沿用原有 Simulation、CudaRod 和 Topology，步进时自动装配界面力，编辑后重新定位材料区间并绑定界面历史。分层历史、重建与整体调度仍有主机参与。多世界和设备端连续步进不在该接口覆盖范围。

共享重力时，杆的截面预测已经计入受力。接触表面的预测速度扣除网格预测器即将加上的重力速度增量，避免重复施加。三材料自由落体测试使用 1 ms，连续 6 步后检查各材料平均位移与半隐式离散解之差，每个坐标容差 2 µm。另测分场后时钟、沿用当前拓扑复位、局部载荷、夹具和脱胶历史。更改了 rod 的原生参数，更新源码后需要重建对应的原生模块。

[本机](../../results/solid-1224/remote/solid151-local.log)和[远端](../../results/solid-1224/remote/solid151-qa.log)各通过 338 项相关回归。[三组原实验](../../results/solid-1224/remote/solid151-mixed.log)均跑完。核对 solid150 和 solid151 的 settings 完全一致，驱动及 3 组记录使用的 Python 源码散列可在[构建目录](../../results/solid-1224/remote/solid151-mixed/)核查。三层盒两版均走新入口，另两组在 solid151 迁移。这里验证配置和事件，不要求跨运行轨迹逐位相等。

* [三层盒](../../results/solid-1224/remote/solid151-mixed/layered_carton.json)第 216 步分为两个粒子场，切割时壳位置和峰值历史保持一致。
* [带载切割](../../results/solid-1224/remote/solid151-mixed/loaded_bundle.json)第 70、90、110 步依次切开黏土、绳索和四面体。三种材料在三个事件中的最大质量变化为 1.17 × 10⁻¹⁰ kg 以下。
* [带显式表皮的混合切割](../../results/solid-1224/remote/solid151-mixed/bundle_cut.json)第 16、48、80 步分别命中 FEM、MPM 和杆。三次各选一个材料。

## 界面力 CUDA 与逐步载荷

solid149，mimserver GPU 3。[逐步记录与复跑差异](../../results/solid-1224/forces/carton-steps.json)和[前一版 CPU 复测](../../results/solid-1224/forces/ref/carton-steps.json)分别保存。下表只使用 solid149 的同版本数据。复用三层盒不可逆脱胶、绳索和黏土的同一工况，保持求解预算和材料参数。内置双线性界面用 FP64 计算面角力，按固定顺序汇入顶点，写回单精度力。切割重建时重新绑定。该版本由 CPU 负责拓扑迁移、可写历史和同步。下表中的 CPU 界面力后端仅用于当时的对照实验，当前版本已移除该后端和 Python 损伤回调。

0.5 ms，依次跑 CPU/CUDA、CUDA/CPU、CPU/CUDA 各一组。每次 480 步，包含初次分配和重绑定，计时从调用 `layer.step` 到返回，含同步、绳索和混合求解。夹具设置、切割事件本身和逐步读取接触在计时外。三轮各自步时中位数再取中位数，5.836 → 4.931 ms，减少 15.5%。全部步时均值 5.752 → 4.838 ms。该结果只覆盖此混合场景。远端[189 项相关回归](../../results/solid-1224/forces/solid149-qa.log)和[12 项界面显存检查](../../results/solid-1224/forces/solid149-san.log)通过。

| CUDA 步长 | 次数 | 黏土逐步峰值 N | 每 2 ms 抽样峰值 N | 2 ms 窗口平均值的峰值 N | 黏土合力的冲量模 mN·s |
|---|---:|---:|---:|---:|---:|
| 0.5 ms | 3 | 10.40–10.46 | 1.04–1.32 | 3.29–3.31 | 29.47–29.72 |
| 0.25 ms | 2 | 17.76–17.89 | 1.16–1.45 | 3.13–3.17 | 30.11–30.17 |
| 0.125 ms | 2 | 25.45–25.50 | 1.77–2.30 | 2.99–3.00 | 27.98–29.63 |
| 0.0625 ms | 1 | 55.03 | 0.99 | 3.03 | 29.63 |

逐步载荷在每个已接受步之后、切割重建之前读取。前三个力指标按各接触行的材料力的模求和。冲量按行保留方向，先向量求和并积分再取模。2 ms 窗口对齐原视频的时间网格。力峰值随步长细化持续上升，不能据粗采样、窗口均值或冲量判为收敛。最细一档只跑一次。

固定输入的界面装配在穿面切割前后各重复三次，组内节点力逐位一致。完整 0.5 ms 轨迹的外侧损伤加权面积在 CUDA 三次复跑中最早于 18 ms 不同，CPU 为 24.5 ms，初差都小于 3 × 10⁻⁸ cm²。黏土和绳索向壳施加非零载荷始于 40.5 和 54 ms。CUDA 组首次完全失效面积分叉为 49.5 ms，内侧最终极差 12.61 cm²，CPU 组内侧极差 1.63 cm²。0.125 ms 两次 CUDA 复跑最终面积一致，中间轨迹仍有差异。未确定最早的求解分叉来源，尚未解决粗步长重复性。

## 分层壳与混合切割

solid145，mimserver GPU 3。[同条件模型对照影片](../../results/solid-1224/compare145/layered_carton-comparison.mp4)取 0.125 ms 的一对真实轨迹。[统计、参数和构建散列](../../results/solid-1224/compare145/carton.json)保留每次试验结果。左侧为不损伤的弹性界面，右侧为双线性不可逆损伤，初始刚度相同。两侧的壳、纤维和折痕都有同样的塑性。旧代码只支持平片，这里比较物理模型，不计作性能对照。

[界面模型](../math/shell-cohesion.md)供普通壳和正交增强壳共用。沿边撕裂保留原来面角。穿面切割沿用 FEM 子单元的父面和重心坐标，用两侧共同细分在原材料空间转移损伤，力按转置权重散回。绳索和粒子分场后用同一个材料区间重新定位壳节点。[专项测试](../../tests/test_cohesion.py)在普通壳与纤维壳分别做两次交叉斜切，检查迁移前后的界面面积与损伤积分，容差 10⁻¹¹。另测切后虚功、完全脱胶翻转、与独立壳的轨迹对照、混合场景连续切壳、黏土和绳索。视频里的刀只切黏土。

三层开口盒共 780 个顶点、1470 个三角形，中层 120 × 100 × 100 mm，每层厚 0.35 mm，层间中面间距 2 mm。界面刚度 10⁵ Pa/m，强度 200 Pa，断裂能 0.75 J/m²。底面固定，前缘中层夹持。0–80 ms 外层向外拉 32 mm，80–160 ms 内层向内拉 20 mm，170–240 ms 退回原位。19 截面 Cosserat 绳索在重力下落到盒沿，160 个 8 mm 黏土粒子以 (0, −0.35, −0.28) m/s 射向盒壁，108 ms 对黏土做零开口分场。盒子和黏土不加重力。每 2 ms 保存一次，共 121 帧。影片在两次加载峰值和结尾额外停留。

按完全失效的积分点累计参考面积，每个角取中面三角形面积的三分之一。包含夹持点，另报剔除夹持的面积。位移差是两模型自由壳节点同一时刻的最大距离。接触载荷以各接触乘子的模乘材料权重绝对值求和，采样峰值不是冲量。

| 步长与复跑 | 内 / 中 cm² | 中 / 外 cm² | 最大差 mm | 卸载结束差 mm | 黏土 / 绳索峰值 N |
|---|---:|---:|---:|---:|---:|
| 0.5 ms ① | 47.75 | 56.54 | 19.77 | 6.96 | 1.18 / 0.65 |
| 0.5 ms ② | 37.69 | 67.25 | 18.36 | 7.04 | 1.37 / 0.66 |
| 0.5 ms ③ | 37.69 | 67.25 | 18.34 | 7.08 | 1.10 / 0.65 |
| 0.25 ms | 53.07 | 56.54 | 19.76 | 7.18 | 1.33 / 0.67 |
| 0.125 ms | 53.07 | 56.54 | 19.73 | 7.11 | 2.06 / 0.63 |

同一版本同一初态，0.5 ms 三次复跑出现两种完全脱胶面积。不能把粗细步长间的全部差异归因于步长。两档细步长各一组，尚未测量复跑分散度。

0.125 ms 时剔除夹持点后两处完全脱胶面积为 49.08、53.25 cm²。外侧首次记录到完全脱胶为 26 ms，内侧为 114 ms。0.25 和 0.125 ms 的损伤加权面积分别为 55.03 / 78.22 和 55.10 / 77.55 cm²。即使完全失效面积相同，局部接触峰值仍有差异。当前只能说明该工况的两档细步长有相近的最终损伤面积，不能据此认定接触力、网格或材料参数已收敛。solid145 的界面在主机显式更新，后续见[界面力 CUDA 与逐步载荷](#界面力-cuda-与逐步载荷)。没有验证完全 GPU 驻留、多世界、任意近退化切片或真实纸板标定。

本机与远端各通过 [449 项相关回归](../../results/solid-1224/remote/solid145-qa.log)，远端 [10 项定向 memcheck](../../results/solid-1224/remote/solid145-san.log) 零错误。早先联合检查的 CUDA 错误仍然保留。使用新输出目录复现如下。

## 开口时的仿射角动量

solid140 → solid141，mimserver GPU 3。[同条件影片](../../results/solid-1224/compare141/eccentric-comparison.mp4)和[三轮六个样本的分项记录](../../results/solid-1224/compare141/eccentric.json)。沿用偏心二次切割的两个黏土块，640 粒子、2 ms、8 轮外迭代、PCG 预算 5。30 ms 时同时切开两块，开口 12 mm，200 ms 结束。三轮对照的运行顺序为旧新、新旧、旧新。每次都另跑第二刀零开口对照。两版共用同一个驱动、原生库、初始状态和求解设置。视频取第一轮，切前、切后同一时刻的轨迹均保留，停留帧不用于统计。

| 量 | solid140 | solid141 |
|---|---:|---:|
| 开口瞬间含仿射项的角动量相对误差 | 0.5893–0.5894% | ≤ 4.72 × 10⁻⁹ |
| 开口瞬间轨道角动量相对误差 | ≤ 5.16 × 10⁻⁹ | ≤ 6.07 × 10⁻⁹ |
| 各子块线动量变化模的最大值 | 1.22 × 10⁻¹¹ kg·m/s 以下 | 1.27 × 10⁻¹¹ kg·m/s 以下 |
| 平动动能损失 | 4.04% | 4.04% |
| 含仿射项的汇集前动能损失 | 3.99% | 3.67% |
| 切后至终点的轨道角动量漂移 | 2.88–2.94% | 3.43–3.51% |
| 切后至终点含仿射项的角动量漂移 | 0.218–0.277% | 0.232–0.316% |
| 切前至终点含仿射项的角动量变化 | 0.315–0.374% | 0.232–0.316% |

表中误差按切前的两个材料块分别计算。开口瞬间和最后一行以切前为基准，其余漂移以开口后的状态为基准。网格角动量按粒子状态和传递权重解析重建。汇集前动能指粒子对各网格节点贡献的动能，未计入节点平均、接触或材料做功。开口瞬间的角动量偏差消除到浮点精度，后续漂移有增加。零开口对照在事件两侧的位置、速度、梯度逐位相同。两版对照轨迹的最大粒子距离为 0.0112 mm，同版重复的最大距离为 0.0120 mm。

原实现复制整个速度梯度。开口改变了粒子对网格的二阶矩。[改动](../../src/enjade/model/momentum.py)对移动的每个点独立传递自旋角动量，只更新速度梯度的反对称部分。三轮中对称应变率的最大分量变化为 5.83 × 10⁻¹¹ s⁻¹ 以下。正开口的编辑需要一次额外的梯度读回和写入，常规物理步未增加工作。没有本轮性能加速结论。

[网格实测](../../tests/test_mpm_coupling.py)直接用节点质量和速度求角动量，交叉覆盖排序与非排序传递、预留与扩容。四项在[修改前](../../results/solid-1224/remote/solid141-before-local.log)均失败。改后[本机](../../results/solid-1224/remote/solid141-local.log)与 [mimserver](../../results/solid-1224/remote/solid141-qa.log)各通过 440 项，[18 项定向显存检查](../../results/solid-1224/remote/solid141-san.log)通过。旧测试对正开口的断言由整张梯度逐位相同改为直接枚举中心和角点，独立检查各点的角动量和对称应变率。未移动粒子、梯度对角项、重置状态仍逐位检查。定向检查不能排除联合显存检查中的 CUDA 700。

### 零开口的既有压缩

[受压三刀复核](../../results/solid-1224/compare141/loaded_bundle.json)先比较零开口分场前后的粒子位置、速度和梯度，两版均逐位不变。检查两个场间全部 28,224 对粒子，逐对扣除分场前已经存在的半径重叠。在线性连接相邻已接受位置的每个时间段上取最近距离，按原有半径测量。solid140 与 solid141 初始最大重叠为 113.41、112.65 µm，最大新增重叠均低于 0.009 µm。分别在 11 步、10 步后持续低于 1 µm，终点均为零。该例不触发正开口的梯度传递，恢复速度的差异不能归因于本次修改。线性扫掠不覆盖每步内的迭代路径。

## 三种材料受压时切割

solid137 → solid140，mimserver GPU 3。[同条件视频](../../results/solid-1224/compare140/loaded_bundle-comparison.mp4)和[逐刀状态、开口测量及不切割对照](../../results/solid-1224/compare140/loaded_bundle.json)。使用同一驱动、原生库、场景初态与迭代设置。时间步 2 ms，161 个实测状态，片中只在切割和结束帧停留。25 截面 Cosserat 绳索自由落下，压在 336 个黏土粒子和 216 mm 长的两端固定 J2 梁上。仅绳索受重力。140 ms 黏土零缝分场，180 ms 切绳，220 ms 切梁。后两次开口各 4 mm。两版都开启截面投影和局部网格截断。视频展示的是指定切割，未使用应力阈值自动断裂。

| 测量 | solid137 | solid140 |
|---|---:|---:|
| 梁开口瞬间最大主伸长变化 | 11.17% | 1.86% |
| 开口位移梯度的体积加权均方根 | 4.54% | 1.85% |
| 开口相对变形的最小行列式 | 0.8883 | 0.9814 |
| 开口后梁最大节点速度 | 0.625 m/s | 0.308 m/s |
| 最大等效塑性应变 | 2.72% | 0 |
| 两个粒子场之间最大名义半径重叠 | 0.112 mm | 0.114 mm |

在相同子四面体上比较插值后的未开口构型和实际开口构型。对每个单元取相对变形梯度奇异值与 1 的最大绝对差，图中横轴是未开口时的单元中心。这个量隔离了开口本身的影响。两组不切割对照和两版切梁前，梁的等效塑性应变都为零。不切割对照全程的最大坐标差为梁 0.029 mm、黏土 0.088 mm、绳中心线 0.321 mm、接触管 0.481 mm。初值相同，轨迹没有逐位重现。

开口使用同一组质量加权的边界位移。普通壳、纤维壳、四面体按材料坐标求调和延拓。杆以参考弧长解析求解。均匀和非均匀直试样都检查线性剖面、质心和开口宽度。对向夹持的网格需要在切割事件中执行 CPU 稀疏求解。MPM 按原有粒子分区平移，不构造虚拟网格连接。新版本三次切割前后，各材料质心坐标变化的最大绝对值为 1.09 nm，线动量分量变化低于 3e-13 kg·m/s。这里未测量外力做功或总能量守恒。

[扫掠检查](../../src/enjade/model/opening.py)统一了粒子和网格两种移动方向的候选筛选和相对间隙检测。边缘斜掠算例的最近距离为 √0.02 m。总半径 0.13 m 应放行，0.15 m 应拒绝。旧网格路径把粒子扩成退化三角形，误拒前者。新测试还覆盖非刚性面扫过静止粒子、薄墙和反向运动。切绳时支点背后的静止截面保留原接触采样和历史，移位的特征在下一步重新检测。新版本切梁前黏土到梁的竖向接触力绝对值之和为 0.393 N，迁移后记录为 0，下一步为 0.580 N。接触力不保证连续。逐帧粒子与绳管、梁的最小几何间隙分别为 0.00081 mm、0.449 mm。该测量不覆盖帧间运动，粒子场间仍有重叠。

## 同一世界的三种材料

solid133 → solid136，mimserver GPU 3。[三刀对照视频](../../results/solid-1224/compare136/bundle_cut-comparison.mp4)、[控制量和命中记录](../../results/solid-1224/compare136/bundle_cut.json)、[连通分量复核](../../results/solid-1224/compare136/connectivity.json)。同一驱动、原生库、初始几何、载荷和 2 ms 步长。三把半径 40 mm 的圆盘依次作用于不同材料，开口 8 mm。每个版本另跑一组关闭刀具的对照。视频按顺序播放 121 个状态，在切割步和末帧停留，不补算运动。

| 时刻 | 命令 | 旧版 FEM / MPM / 绳索块数 | 新版 FEM / MPM / 绳索块数 |
|---|---|---|---|
| 0 ms | 初态 | 1 / 1 / 1 | 1 / 1 / 1 |
| 32 ms | 四面体梁 | 1 / 1 / 1 | 2 / 1 / 1 |
| 96 ms | 带封闭表皮的黏土 | 1 / 1 / 1 | 2 / 2 / 1 |
| 160 ms | Cosserat 绳索 | 1 / 1 / 2 | 2 / 2 / 2 |
| 240 ms | 继续求解 | 1 / 1 / 2 | 2 / 2 / 2 |

两边的 FEM 和 MPM 表面逐帧检查封闭性、定向和连通性。只统计被表面引用的顶点。绳索读取分段索引。禁用切割的全程对照中，绳索位置及截面转动完全一致，梁顶点、黏土表面和粒子的最大坐标差分别为 2.161、3.099 和 3.040 µm。旧版只求交绳索，前两刀实际返回空。三个试样在空间上分开，视频验证材料选择、重建和继续求解，不能证明相互挤压或任意切口的接触稳定性。

[材料路由](../../src/enjade/model/topology.py)在求交前解析材料，FEM 排除接触管和 MPM 前缀。绳索图的拥有者统一发布替换。表皮和 FEM 共用[单形切割](../../src/enjade/model/cut_geometry.py)与开口检查。MPM 分场和支撑投影保留截面约束，配置阶段拒绝关闭局部网格接触的混合网格。预留及扩容两条路径均检查两侧黏土相向运动。独立力学状态仍分别由截面转动、FEM 材料度量和粒子场表示。

[封闭表皮](../../src/enjade/model/mpm_skin.py)按父区域和刀面侧别分场。混合场景只接受贯通切。局部细分超长边，约束断面三角化并检测过窄单元，保持共面几何、连接关系和载荷节点。早期开发版在两次交叉切割后全局加密到 3,464 个顶点，[接触缓存溢出](../../results/solid-1224/remote/solid135-e-local.log)。同一测试几何采用局部加密后观测到 294 个顶点。该数字仅描述表皮规模。未改变迭代数或放宽缓存限制。表皮拉长 60% 后切其他材料，测试了新增边中点的分区、速度、目标和总载荷。刀经过受力顶点时，两侧按代理质量分担原节点力。

[本机](../../results/solid-1224/remote/solid136-local.log)和 [mimserver](../../results/solid-1224/remote/solid136-qa.log)各 406 项通过。[混合场景显存检查](../../results/solid-1224/remote/solid136c-san.log)15 项通过，0 个错误。solid136 的两次联合显存检查均失败，见下方首错记录。

## 跨材料切割与状态迁移

solid128 → solid133，mimserver GPU 3。[偏心断绳视频](../../results/solid-1224/compare133/spin-comparison.mp4)与[逐项审计](../../results/solid-1224/compare133/spin.json)使用相同驱动、AOT、初始位置、速度和截面。步长 2 ms，8 次迭代，从静止空间中的自由旋转开始，72 ms 时在第 10 段的 35% 处切断，开口 3 mm，追踪至 360 ms。未切对照和两版切前轨迹逐项一致。速度偏差按段质量加权，以原节点和插值得到的新端点速度为基准。

| 断开瞬间 | 整体校正 | 分段约束 |
|---|---:|---:|
| 短段质心速度偏差 | 6.331 mm/s | < 0.001 mm/s |
| 长段质心速度偏差 | 2.221 mm/s | < 0.001 mm/s |
| 整体角动量相对误差 | < 10⁻¹² % | < 10⁻¹² % |
| 动能变化 | −1.888% | −1.894% |

旧版整体守恒掩盖了两段之间大小相等方向相反的冲量。[同一组测试](../../tests/test_solid_events.py)覆盖四面体、普通三角壳、纤维壳、Cosserat 杆和 MPM 粒子。修复前[四项失败](../../results/solid-1224/remote/split131-before-local.log)，原先的 MPM 粒子项通过。现在共用[分片动量校正](../../src/enjade/model/momentum.py)，另有闭合 MPM 表皮旋转开口测试。FEM 按切后真实连通性分组，部分撕裂时仍连接的两侧属于同组。每个子块保留自己继承的线动量，校正原连通体可表示的角动量。固定点、单点和共线支撑可能使部分转动无法恢复。该步骤没有耗散能标定。

- [三角壳与纤维纸](../../results/solid-1224/remote/paper129-before-local.log)拉长 20% 后再切两次，原先全部 16 个子三角形的面积多计了 20%。单三角形切割还会出现弯曲刚度为零的新边，单条弱折痕可把相邻新边的刚度降低 90%。现在子边继承原折痕，新增对角线从所属三角形的三条边估计未折弯的局部系数，不能从多条已损伤边唯一反推原始参数。
- [四面体](../../results/solid-1224/remote/tet132-before-local.log)非均匀拉伸、切割、保存并重载再切，原先 39 个节点中有 25 个质量分配错误，偏差最大 15.3%。壳和体共用独立的 FEM 材料坐标，新快照保存这些坐标。早期快照缺失这一字段时仅能以保存的几何为起点。
- [绳与塑性壳](../../results/solid-1224/remote/rod132-before-local.log)原先断绳后立即读出的历史正确，重置会回退。现在换绳和 MPM 分场扩容共用 GPU 上的 FEM 参考状态迁移。刚体、关节、支撑面和未受影响的接触由[同一入口](../../src/enjade/contact/remap.py)恢复，保留粒子前缀平移的快速路径。

[本机](../../results/solid-1224/remote/solid133-local.log)与 [mimserver](../../results/solid-1224/remote/solid133-qa.log)各 351 项通过。[显存检查](../../results/solid-1224/remote/solid133-san.log)28 项通过，0 个错误。覆盖范围限于所选测试。旋转板和 MPM 计时未作为本轮新增成果。

## 局部接触的准入规则

高速板属于同一个验收项。[历史记录](solid-1224.md#混合网格局部截断与旋转刚板)的 31.56° 和[后续的 32.44°](../../results/solid-1224/final/grids-comparison.mp4)都来自显式 unit。两个版本的远端位移已达到 125 mm。以下是 mimserver GPU 3 上相同驱动、初态、AOT 和预算的[三版对照](../../results/solid-1224/compare125/dispatch.json)。速度 10 m/s，步长 1/240 s，3 步，每步 3 轮外迭代，每轮 5 次 PCG，目标 0.6 rad。[视频](../../results/solid-1224/compare126/dispatch-comparison.mp4)先比较显式 unit，再比较默认 auto，后半段复核慢速。使用 solid121 和 solid124 的真实帧。

| 实现 | 显式 unit 的转角与远端位移 | 默认 auto 的转角与远端位移 |
|---|---|---|
| solid121，面插值 | 32.44° / 125 mm | 14.23° / 45.44 mm |
| solid122，粒子改为四面体插值 | 34.38° / 125 mm | 14.12° / 39.72 mm |
| solid124，自动选择局部接触 | 34.38° / 125 mm | 34.38° / 125 mm |
| solid128，禁止不兼容的配置 | 34.38° / 125 mm | 34.38° / 125 mm |

早期 mixed124 数据因示例模块覆盖导入目录而作废。后续驱动校验源码和原生库根目录并记录哈希。solid128 在[六种几何和运动](../../results/solid-1224/compare128/dispatch.json)下只接受两种有效请求，两者均解析为 unit，逐帧坐标分量最大差为 0.00147 mm 以内，采样间隙为正。禁止旧路线的改动不计为新增物理改进。

[MeshBudget](../../src/enjade/solver/_schedule/policy.py)按接触拓扑判定哪些网格必须逐节点处理。支持的混合网格接触拒绝关闭 local_dat、标量验证和旧对数本构。粒子接触拒绝面插值。闭合表皮保留原来的默认插值，独立粒子、仅平面、杆和解析代理仍有各自的适用条件。[改动前检查](../../results/solid-1224/remote/solid127-before-local.log)有 10 项未拒绝、2 项因另一条规则拒绝。[回归测试](../../tests/test_mpm_stable.py)覆盖显式和自动路径、运行时选项修改、世界替换失败后的原图、无网格与有网格之间的切换、双世界切割后重绑定。切割不能改变另一世界的求解器。

### 旋转材料的力臂

[视频](../../results/solid-1224/compare122/embedding-comparison.mp4)和[三轮记录](../../results/solid-1224/compare122/embedding.json)覆盖两组原始材料。共 640 个点，步长 2 ms，第二刀在 30 ms，终点在 200 ms。轨道角动量按每组自身质心计算。下表是终点相对第二刀刚结束时的变化，区间覆盖两组、三轮。含仿射项的数值由[卸载二阶矩](../math/mpm-lite.md#angular-momentum-at-grid-transfer)重建，并与 GPU 节点动量核对。

| 第二刀 | 轨道角动量变化 | 含仿射项的角动量变化 |
|---|---|---|
| 零开口 | 14.36–15.38% → 0.18–0.20% | 14.37–15.20% → 0.34–0.37% |
| 12 mm | 4.55–5.87% → 2.88–2.92% | 7.93–9.23% → 0.22–0.26% |

历史对照仅恢复面插值后，零开口的轨道变化回到 14.33–15.37%。开口瞬间另算，12 mm 时粒子平动动能损失仍为 4.04%，含仿射项的瞬时角动量偏差从约 0.53% 增至 0.59%。开口改变了网格相位。上述读数不能证明任意切割守恒。

### 受压切割与计时

[两刀对比视频](../../results/solid-1224/compare124/fields-comparison.mp4)显示预留四场首轮。[三轮记录](../../results/solid-1224/compare124/fields.json)比较 solid121 和 solid124，65,536 粒子、FEM 支撑、运动压板，2 ms，80 步，第 24 和 40 步零开口分场。按三轮中位数，预留四场的整段步时加两次切割从 691.59 降到 580.54 ms，按需扩容从 793.59 降到 670.40 ms。预留组第一刀后每步从 6.80 增到 7.23 ms，第二刀后从 11.38 降到 8.67 ms。接触轨迹也变了，无法单独归因于内核加速。受压时第二刀刚生成的最大采样重叠从 0.031 增至 0.074 mm，末帧小于 0.001 mm。全套原始帧保存在 mimserver 的 `~/projects/haizhou/mpm-1223-IXDB/rec124-{121,124}-{1,2,3}/`，本地仅保留视频用的两组大轨迹与全部测量记录。

## 贴地切绳与支撑距离

[并排视频](../../results/solid-1224/compare121/support-comparison.mp4)对比 solid118 和 solid121。[三版逐帧读数](../../results/solid-1224/compare121/support.json)保留中间版 solid120。mimserver GPU 3，杆长 100 mm，半径 2 mm，初始底端高度 0.5 mm，横向初速 0.12 m/s，重力为零，时间步 2 ms。在 30 ms 时切开第 5 段中点，开口 6 mm。三版脚本、原生库和切割前全部接触顶点轨迹逐项相同。视频直接画接触三角形，包含同一时刻开口前后的原帧和底端放大。所有高度均从几何地面量到最低接触顶点。

| 实现 | 切前 | 开口后 | 再过 2 ms | 160 ms |
|---|---:|---:|---:|---:|
| 原版 | 0.594 mm | −2.706 mm | −2.706 mm | −2.706 mm |
| 仅计外皮厚度 | 0.594 mm | 0.040 mm | 0.535 mm | 10.213 mm |
| 外皮厚度加有效平面半径 | 0.594 mm | 0.540 mm | 0.548 mm | 1.039 mm |

首次修复只计 0.040 mm 的外皮厚度，仍落在平面接触力的作用范围内。统一后沿用装配中的 0.500 mm 接触半径，切后第一步底端高度增量从 0.495 mm 降到 0.008 mm。仍有向上运动。短时、无重力试验无法证明堆叠稳定或能量守恒。

- [旧版失败用例](../../results/solid-1224/remote/solid119-before-local.log)覆盖静止竖绳穿地、夹具阻挡和穿过另一股绳。[零开口](../../results/solid-1224/remote/solid120-before-local.log)会让两个自接触端盖重合。现在先检查开口，受阻时保留原图、原状态和事件记录。非接触杆仍可零开口。
- [半径回归](../../results/solid-1224/remote/solid121-before-local.log)中旧版 7 项有 5 项失败。绳索、四面体、壳和 MPM 粒子现共用[支撑面和扫掠检查](../../src/enjade/model/opening.py)中的平面平移计算。测试覆盖继承半径、显式零值与非默认半径。带夹具的杆需要整体平移时保守拒绝。几何检查在 CPU 执行，未覆盖任意曲线刀轨和解析刚体代理。

## 旋转黏土二次切割

[同条件对照视频](../../results/solid-1224/compare118/eccentric-comparison.mp4)与[三轮数据](../../results/solid-1224/compare118/eccentric.json)来自 mimserver GPU 3。旧版 solid110 和新版 solid118 共用同一实验脚本、原生库、初始位置及速度，每轮另跑零开口对照。两块错位的黏土共 640 个粒子，初始绕各自质心转动，角速度 −3 rad/s，沿 y 方向相背运动，各 0.11 m/s。关闭重力，粒子间距 6 mm，网格间距 12 mm，时间步 2 ms，8 轮外迭代，PCG 预算 5。初始沿 y 法向切开，30 ms 时沿 x 法向同时切两块，开口 12 mm。视频选两版各自第一轮，在同一时刻的切前、切后原帧上停留。颜色和质心跟踪第一次切割后的两组材料。

| 每组独立测量，三轮共六个样本 | 旧版 | 新版 |
|---|---:|---:|
| 开口瞬间质心跳变 | 3.6000 mm | 约 0.000006 mm |
| 开口瞬间质心系轨道角动量相对变化 | 11.82–11.86% | ≤ 9.10 × 10⁻⁹ |
| 子块线动量变化的模 | 0 | ≤ 9.66 × 10⁻¹² kg·m/s |
| 开口瞬间平移动能损失，按粒子求和 | 0 | 4.73–4.85% |
| 开口后至 200 ms 轨道角动量相对漂移 | 3.09–3.32% | 4.52–5.85% |

旧版用全部粒子的平均开口位移，两组相反的质心误差抵消。新版按切前连通块独立计算开口和速度修正，给每个子块保留各自的线动量。两组都移动时也检查相对扫掠。见[算法和边界条件](../contracts/mpm-fem-contact.md#particle-opening-and-momentum)。角动量仅计粒子位置与速度的叉积，未计 APIC 仿射项。非零开口有外加位移，动能及后续动力学仍有偏差。零开口对照在切割前后位置、速度各自逐位相等，独立运行全程最大粒子位置差跨版 0.068 mm，同版重复 0.088 mm。

局部切割还会重新绑定粒子接触样本。[两条旧路径](../../results/solid-1224/remote/solid118-before-local.log)在网格预留足够或需要扩容时均会丢失未切组的目标，最大差 5 mm。现在保留未切样本的待执行位置、速度和目标，开口组的目标随材料位移平移。物质点状态和接触样本分开检查。

## 材料节点上的外力

[同条件对照视频](../../results/solid-1224/compare104/loads-comparison.mp4)来自 mimserver GPU 3，加载 solid103 和 solid104 的模型及求解器。两版使用同一驱动和原生库。每组试样长 140 mm，宽 80 mm，FEM 厚 40 mm。初始静止，重力为零。在中心截面左边 10 mm 的一列原节点施加恒力，方向沿负 x 轴。第一次求解前切开，开口 4 mm。切后不再写入外力。每步 2 ms，8 轮外迭代，保存 0 至 240 ms 共 121 帧。未下刀的两组对照所有数组逐项相同。solid110 用同一驱动复跑，[四个轨迹文件](../../results/solid-1224/remote/load110)解包后和 solid104 一致。

| 试样 | 右片分到的外力比例，旧 → 新 | 右片质心最大位移，旧 → 新 |
|---|---:|---:|
| [四面体](../../results/solid-1224/compare104/tet_load.json) | 12.29% → 0 | 7.4212 → 0.000002 mm |
| [纤维壳](../../results/solid-1224/compare104/sheet_load.json) | 12.50% → 0 | 7.9474 → 0.000668 mm |

位移从开口后计。表中用三维范数，画面标记横向分量。旧版把点力按单元质量的积分规则分给了切口插值点，[零开口测试](../../results/solid-1224/remote/load104-virtual-before.log)中合力不变而力矩改变。[统一迁移](../../src/enjade/model/momentum.py)在原材料点保留外力，重复点按子质量分配，新增插值点不继承点力。绳索的截面力矩也遵循这一规则。若 A 为位移插值矩阵，迁移后满足 Aᵀ f_new = f_old。对真正移动过的加载点，开口仍会改变力臂。这套规则只针对持久节点力，随动压力仍需按新表面重新积分。

## 自接触与二次断裂

[脆性冲击对比视频](../../results/solid-1224/final/impact99.mp4)及[逐事件数据](../../results/solid-1224/compare99/brittle.json)使用 mimserver GPU 3，[旧版 solid88](../../results/solid-1224/remote/impact95-old/python.json) 与[新版 solid98](../../results/solid-1224/remote/chain99-1-98/python.json) 使用同一份驱动和原生库。网格为 6 × 3 × 3 个顶点，间距 22 mm，材料密度 1200 kg/m³，杨氏模量 1.2 MPa。初速为 (0.14, 0, −2.3) m/s，步长 2 ms，每步 8 轮外迭代。对数应变阈值为 0.01，最小裂纹跨度 22 mm。关闭断裂后 151 帧的位置、速度、单元及质量逐元素一致。开启断裂后两版在首次断裂前均与各自对照逐元素一致。

- 两版均在第 13 步发生第一次断裂。旧版第 14 步因另一碎片阻挡开口而中止，视频左侧停在最后一个有效帧。新版检查超阈值位置是否能按指定间隙张开，受阻时继续按驱动力排序检查其余候选。第 18 步发生第二次断裂，至 300 ms 共 151 个保存状态，末帧有 3 块。
- 两次事件的质量绝对误差最多 3.06 × 10⁻¹⁰ kg，线动量误差最多 4.47 × 10⁻⁹ kg·m/s，角动量误差最多 1.33 × 10⁻¹⁰ kg·m²/s。保存状态中最小有向单元体积 1.91 × 10⁻⁹ m³。两次事件的节点动能分别降低 0.0476% 和 0.1600%。尚未建立包含弹性储能和断裂耗散的能量平衡。
- [折回纸条的旧版失败](../../results/solid-1224/remote/fold89-before.log)覆盖正反两个切割方向。新增[自接触检查](../../src/enjade/model/opening.py)按原连通块分组，检查不共享顶点的点面和边边组合。即使两面相邻，也检查不相连的特征。拓扑映射识别同源切口，只允许其从零间隙向外分离。对于零厚度且各片只做平移的情况，若投影区间在起点有序、终点严格分离，可一次证明线性运动期间的分离。其余情形保留逐对检查。[测试](../../tests/test_fracture.py)还覆盖仅边相交、吸附后的斜边、夹持冲突和多个受力试样。显式刀具遇到冲突仍报错。保守检查可能拒绝安全路径，不包括运动障碍和任意多裂纹的连续演化。

### 切割开销与对象生命周期

- [独立运行的三组、各三轮](../../results/solid-1224/perf96.json)使用同一带载支撑切割。solid88 未检查原连通块内的自接触，切割事件中位数 48.96 ms。solid95 逐对检查为 86.28 ms。solid96 按投影区间先检查整块后为 48.51 ms。两版几何检查的[逐对分析](../../results/solid-1224/remote/iso95-profile.log)和[整块分析](../../results/solid-1224/remote/iso96-profile.log)分别约 37 ms、1 ms。九次除计时外的保存状态逐字节一致。
- 同一进程依次运行关闭断裂的冲击、开启断裂的冲击、拉伸、带载支撑切割、撕纸盒。[回收观察脚本](../../results/solid-1224/remote/series97.py)显示[初始 251 ms](../../results/solid-1224/remote/series97-long.log)中约 198 ms 用于循环回收。[旧版生命周期测试](../../results/solid-1224/remote/ret98-before.log)确认新旧世界、求解器及存储仍有引用。修订了搜索、接触、PCG 及诊断回调的所有权，见[计算图生命周期](refill.md)。[同一观察脚本](../../results/solid-1224/remote/series98-long.log)测得 48.6 ms。生产代码没有手动调用或禁用循环回收。
- [无观察脚本的交错三轮](../../results/solid-1224/chain99.json)中，切割事件中位数由 solid96 的 239.61 ms 降至 solid98 的 46.26 ms。五个场景的非计时数组、驱动及原生清单完全一致。提前释放旧对象改变了回收成本发生的时间，没有证明端到端吞吐有相同比例的提升。未改 MeshBudget、PCG 预算或材料参数。

### CUDA 首错跟踪

- solid140 [本机](../../results/solid-1224/remote/solid140-local.log)与 [mimserver](../../results/solid-1224/remote/solid140-qa.log)各通过 436 项普通回归。[受压三刀完整仿真](../../results/solid-1224/remote/solid140-loaded-san.log)独立显存检查 0 错误。[35 项联合检查](../../results/solid-1224/remote/solid140-san.log)第 18 项显式表皮的 FEM 扫掠测试，在切割完成后步进读回状态时首次报告 CUDA 700。后续释放报错具有粘滞性，不能按 2,480 个独立错误计数。尚未识别触发内核。
- [solid138 首次报告](../../results/solid-1224/remote/solid138-san.log)在带内支点的杆上，BSR 装配内核 `_contact+0x5a10` 报告 4 字节非法读取。对照同一原生库的指令，位置位于按关联表读取单元力的第三个分量。12 个打印地址全部落在报告所列 28,320 字节范围内。该尺寸对应切割前的 590 列、12 行 float32 单元力数组。[单独检查](../../results/solid-1224/remote/solid138-rod.log)未复现。扩展 [graph_storage_probe](../../tests/graph_storage_probe.py) 记录杆图和单元力的地址、尺寸和分配标识。[同序插桩检查](../../results/solid-1224/remote/solid139-storage.log)23 项通过，未观察到重绑。插桩可能影响时序，不能解释原故障。
- solid137 [本机](../../results/solid-1224/remote/solid137-local.log)与 [mimserver](../../results/solid-1224/remote/solid137-qa.log)各通过 420 项普通测试，含 14 项故障返回码及绑定保护测试。[mimserver 联合显存检查](../../results/solid-1224/remote/solid137-san.log)在第 11 项 `test_rod_cut_plastic_shell` 切割前的图重放首次报告 700，共享所有者保留了首错。将[绳索落地](../../results/solid-1224/remote/solid137-test_rod_plane_transfer.log)、[纤维壳](../../results/solid-1224/remote/solid137-test_recut_keeps_sheet_metric_under_plastic_stretch.log)、[绳索与塑性壳](../../results/solid-1224/remote/solid137-test_rod_cut_plastic_shell.log)和[新增混合组](../../results/solid-1224/remote/solid137-mixed_bundle.log)放到独立进程，前三项和混合组 15 项显存检查均为 0 错误。独立进程未复现不能替代联合验证。
- [本机同序检查](../../results/solid-1224/remote/solid137-local-san.log)的 43 项测试断言通过，但显存检查有 22 个 API 错误。[只收集测试](../../results/solid-1224/remote/solid137-collect.log)也得到 22 个 `cuGetProcAddress_v2` 参数错误。本机 Compute Sanitizer 2025.3.1，mimserver 2026.1.1。两者均不能报告联合显存检查通过。

- solid136 在 mimserver [首轮显存检查](../../results/solid-1224/remote/solid136-san.log)第 9 项 `test_rod_plane_transfer` 的切割前步进中，`cudaGraphLaunch` 首报 716。随后释放阶段为级联错误。[同序复跑](../../results/solid-1224/remote/solid136b-san.log)第 3 项 `test_recut_keeps_sheet_metric_under_plastic_stretch` 的第一次步进报告 `_empty_refresh` 读取异常，状态读回报 719。报告中的首地址相对最近分配偏移 380 字节，分配共 16,956 字节。两次首错均在实际编辑之前，尚不能确定致错内核或内存生命周期。
- [故障注入对照](../../results/solid-1224/remote/solid137-before-local.log)显示共享的 CUDA 首错路径原先只认 700 和 719，716 被当作普通异常。solid137 按 CUDA 头文件列出的进程重启条件识别致命错误。错误会阻止同一组所有者继续重放、读写或切割。测试注入 API 返回码，独立验证保护机制，不能说明实际设备首错已经消失。

- [solid124 首次检查](../../results/solid-1224/remote/solid124-san.log)在第 18 项替换世界测试读回状态时首次报告 CUDA 700。后续释放错误不能独立计数。[单独 16 次](../../results/solid-1224/remote/isolated125.log)和[原顺序 46 项复跑](../../results/solid-1224/remote/solid125-san.log)通过。solid128 已禁止测试中原先关闭局部接触的配置，改测独立粒子与混合网格之间的切换，因此新一轮 memcheck 不能替代对旧故障的归因。

- 在 solid116 上对同一纤维壳撕裂测试只插桩 BSR [前缀内核](../../results/solid-1224/remote/prefix117-only.log)时 96 次通过。[对其余内核插桩](../../results/solid-1224/remote/prefix117-others.log)时第 49 次在设备读回报 700。两者都执行完整求解，只改变显存检查的覆盖范围。排除该内核的插桩仍可复现，不能据此定位或排除致错内核。故障后的级联报错不重复计数。

- solid96 的[首轮 memcheck](../../results/solid-1224/remote/solid96-san.log)在对向夹具切割后读取状态时报 719。BSR `_prefix` 读取的地址在检查器列出的 12 字节分配内，偏移 8。此轮 9 项通过，15 项失败，后续分配阶段的故障可能由首错引发。缩小到同顺序的前七项后，13.2 工具下[三轮之一](../../results/solid-1224/remote/seven97-normal1.log)与[增加分配填充的实验](../../results/solid-1224/remote/seven97-padding.log)均通过。13.1 工具下有一次[同一用例的 700](../../results/solid-1224/remote/seven97-previous.log)。两种工具都出现过失败。
- solid98 的[本机](../../results/solid-1224/remote/solid98-local.log)和 [mimserver](../../results/solid-1224/remote/solid98-qa.log)各通过 385 项和 17 项子测试。另有[本机附加测试](../../results/solid-1224/remote/solid98-extra-local.log) 24 项和[远端同进程重复测试](../../results/solid-1224/remote/solid98-loop.log) 90 项。远端打开 API 报告的[定向显存检查首轮](../../results/solid-1224/remote/solid98-san.log)在 7 项通过后遇到刚体障碍物用例的 700，已在首次失败时停止。首个报错接口是设备到主机的状态拷贝，没有给出致错内核。
- [本机同组](../../results/solid-1224/remote/solid98-local-san.log)和[远端重跑](../../results/solid-1224/remote/solid98-san2.log)各 24 项通过，0 个错误。[可选诊断插件](../../tests/graph_storage_probe.py)在捕获后和提交前查验驱动分配编号及地址范围。[带探针的远端检查](../../results/solid-1224/remote/solid98-probe.log)有 44 次捕获、214 次提交，未检测到状态及 BSR active 存储变化。探针改变时序，未在失败那次获得分配编号，不能排除地址失效或确定 CUDA 根因。保留该 P0。
- [四种执行方式的轨迹](../../results/solid-1224/remote/track101.log)以默认图为基准，分别展开固定外迭代、串行记录独立分支或逐步提交。203 步的位置、速度、状态、标志和迭代设置逐项一致。轨迹读回与显存检查分进程进行。显存检查下 [J2 再切割](../../results/solid-1224/remote/native101.log)在第 19 项遇到 700，[串行记录](../../results/solid-1224/remote/short102-serial.log)在第 43 项的纤维壳撕裂后遇到 700。[孤立 BSR 测试](../../tests/prefix_replay_probe.py)的三种方式每种调用 9,216 次，两台机器均未复现。
- 修复了两个可确定复现的运行时问题。第一，[注入 700/719 返回码](../../results/solid-1224/remote/fault103-before.log)时，旧版失败后仍允许使用原绑定。新版本记下首次报告错误的接口和操作，阻止同一组持有者继续提交。五组实景与 1,015 个状态数组的[对照检查](../../results/solid-1224/remote/verify103.log)均通过。第二，[拷贝及预绑定内核](../../results/solid-1224/remote/graph107-before.log)在捕获后释放源视图会导致图里留下已释放的地址。现由图持有底层存储，取消捕获会释放引用。[回归](../../tests/test_runtime_ownership.py)在重放前先检查弱引用。另在本机临时移除图的存储引用，[1,143 次完整重放](../../results/solid-1224/remote/life107.log)观察到的输入在提交前都有效。上述修复不足以解释整套实验的间歇错误。
- **仍在跟踪**。对同一纤维壳撕裂测试，mimserver [普通图](../../results/solid-1224/remote/plain108-native.log)和[展开固定迭代](../../results/solid-1224/remote/plain108-inline.log)在无检查器时各通过 192 次。在显存检查下，[默认图](../../results/solid-1224/remote/stress107-native.log)第 31 次读回遇到 700，首次报告已正确保留。[展开迭代](../../results/solid-1224/remote/stress107-inline.log)在第 20 次 cuGraphLaunch 内进程崩溃。退出码 11，检查器的 0 errors 不能计为通过。将 cudaGraphUpload 提前至捕获结束的[实验](../../results/solid-1224/remote/stress109-inline.log)仍崩溃，已撤销。[逐步提交](../../results/solid-1224/remote/stress110-eager.log) 64 次通过。没有切换生产路径。
- [独立 CUDA 程序](../../tests/cuda_graph_probe.cu)在两个小缓冲内逐项累加并核对结果。mimserver [1,024 个普通节点](../../results/solid-1224/remote/direct110.log)和 [512 个节点、每 16 个一个 IF](../../results/solid-1224/remote/direct111.log)各自创建、执行和释放 256 个图，无错误。加入两条分别写入不同地址的分支并在末尾合并后，[本机 128 轮](../../results/solid-1224/remote/direct114-local.log)和 [mimserver 192 轮](../../results/solid-1224/remote/direct114.log)通过。该对照没有求解器及嵌套 DAT 决策，不能排除驱动、插桩或应用错误。
- 启用故障转储后，[默认图 128 轮](../../results/solid-1224/remote/core112.log)通过，[展开固定迭代](../../results/solid-1224/remote/core113.log)第 19 次在状态读回期间生成转储。GPU 3 另有其他计算任务。[内核日志和转储节表](../../results/solid-1224/remote/core113-info.log)中存在 Xid 13 和 31，加载进程号与 Xid 31 匹配。转储的网格表和 188 个线程块表均为空。[CUDA-GDB 13.2](../../results/solid-1224/remote/debug113.log)和 [13.1](../../results/solid-1224/remote/debug113b.log)均在打开文件时中止。保留原始转储在 mimserver 的 core113 目录。当前无法区分运行时、检查工具和设备内核问题。

```sh
export PYTHONPATH="$PWD/tests:$PYTHONPATH"
# 选择 native、inline、serial 或 eager。各方式使用相同选择条件与独立输出目录。
python -m pytest -p graph_replay_probe --mesh-replay "$mode" --mesh-track "$out/$mode" tests/test_fracture.py -k "unloaded_j2 or cut_keeps_loaded or failure_is_local or one_sided_clamp or cut_between_opposing or cannot_pass_through_another_surface"
python tests/graph_replay_probe.py "$out/native" "$out/inline" "$out/serial" "$out/eager"
compute-sanitizer --tool memcheck --report-api-errors all --error-exitcode 99 --print-limit 16 python -m pytest -x -v --tb=short -p graph_replay_probe --mesh-replay "$mode" --keep-duplicates $(yes tests/test_fracture.py | head -64) -k "failure_is_local and True"
nvcc -arch=sm_120 -O2 tests/cuda_graph_probe.cu -o "$out/probe"
compute-sanitizer --tool memcheck --report-api-errors all --error-exitcode 99 "$out/probe" 256 1024
compute-sanitizer --tool memcheck --report-api-errors all --error-exitcode 99 "$out/probe" 256 512 16
compute-sanitizer --tool memcheck --report-api-errors all --error-exitcode 99 "$out/probe" 192 512 16 1
```

## 受力断裂与夹持边界

[同条件视频](../../results/solid-1224/final/fracture88.mp4)先展示两个四面体试样，再展示纸盒。mimserver GPU 3 上使用同一驱动脚本和原生库。两边 [solid82](../../results/solid-1224/remote/pair88-old/python.json) 和 [solid88](../../results/solid-1224/remote/pair88-new/python.json) 的 Python 源码清单只有 `model/topology.py` 和 `model/opening.py` 有差异。步长 2 ms，8 轮外迭代。视频播放每个保存状态，断裂帧延长显示，不插值。

[拉伸轨迹统计](../../results/solid-1224/compare88/tensile_pair.json)使用两根独立试样，尺寸均为 165 × 45 × 30 mm。两根试样中间一层四面体的拉伸对数应变阈值为 0.075，其余为 0.30。仅下方试样两端受拉。记录首次超阈值事件并允许 3 mm 开口。关闭断裂后两版 161 帧位置逐元素相同。开启断裂后第 51 次推进结束时触发，仿真时间 102 ms。表中块数由四面体连通性计算。

| 断裂瞬间 | solid82 | solid88 |
| --- | ---: | ---: |
| 受拉试样块数 | 2 | 2 |
| 未加载试样块数 | 2 | 1 |
| 未加载试样最大节点位移 | 1.573 mm | 0.0000021 mm |
| 受拉端最大夹具偏移 | 1.568 mm | 0 mm |

旧实现将起裂面当成全场刀具，又对每个受影响物体进行自由平移。现在由应变或塑性历史触发的 FEM 断裂与壳撕裂只作用于起裂单元所属的原连通块。显式刀具仍可一次切开多个物体。混合自由和固定节点的物体保持固定点的位置和目标。单侧夹持时由另一半承担全部开口。双侧夹持时自由节点分担位移，夹持区域的应变可以变化。完全由外部驱动的物体保留随目标一起开口的约定。

[纸盒轨迹统计](../../results/solid-1224/compare88/rip.json)来自原各向异性纤维增强壳实验。两版均发生 13 次撕裂，事件步序相同。按初始底面节点编号计算，最大位移从 0.515 µm 降至 0。这个量级对整体画面影响很小。未验证显式纤维网络和层间剥离。另跑带载支撑切割，两版均保持未切块零瞬移，见[旧版](../../results/solid-1224/remote/pair88-old.log)和[新版](../../results/solid-1224/remote/pair88-new.log)。

[旧版五个失败用例](../../results/solid-1224/remote/clamp85-before.log)覆盖误切和夹具漂移。[另两个失败用例](../../results/solid-1224/remote/sweep86-before.log)中碎片穿过障碍物后终点已分离。新增的[开口检查](../../src/enjade/model/opening.py)在发布世界前对其他原连通块、刚体三角形、MPM 粒子接触球和显式表皮检查整个线性位移。宽阶段按扫过的包围盒筛选。窄阶段在同一方向检验两个时刻的所有顶点对投影，覆盖面法线、边对边和共面情形。无法证明间隙时抛出异常，保留原世界和计算图。保守检查可能拒绝安全运动。solid88 的检查不覆盖同一原连通块内部的所有自穿透、解析刚体、刀具和障碍同时运动，也不保证断裂能闭合。

[本机](../../results/solid-1224/remote/solid88-local.log)和 [mimserver](../../results/solid-1224/remote/solid88-qa.log)各通过 231 项及 17 项子测试。[定向 memcheck](../../results/solid-1224/remote/solid88-san.log)通过 15 项，0 个错误。该轮关闭了 CUDA API 错误报告，不能据此关闭此前的 719 问题。

## 旋转绳索偏心切断

[同条件视频](../../results/solid-1224/final/spin82.mp4)和[事件数据](../../results/solid-1224/final/spin82.json)来自 mimserver GPU 3 的 solid81、solid82。两个版本核对了驱动脚本 SHA-256、Python 源文件清单、原生库清单和设置。两条自由绳长度 0.36 m，半径 4.5 mm，37 个截面，初始角速度 5 rad/s。无重力和外载，开启 Hybrid DAT 自接触，步长 2 ms，杆内迭代 8 次。第 36 步切第 10 段的 35% 处，规定开口 3 mm。第 36 步的切前与切后都保留原始帧。两版各自的不切割对照在全部帧逐项一致。切前位置、截面旋转、速度和角速度也逐项匹配对照。

| 指标 | solid81 | solid82 |
|---|---:|---:|
| 事件质心偏移 | 0.72083 mm | 2.64 × 10⁻¹⁴ mm |
| 相对角动量变化 | 0.95629% | 4.73 × 10⁻¹⁴% |
| 动能变化 | −0.00292% | −1.88817% |
| 360 ms 时与不切割对照的质心距离 | 0.72052 mm | 0.00024 mm |

审计从原始段长、切分比例和初始总质量重建节点质量，再由截面轴向量独立计算转动惯量，逐帧核对两版共 364 组质量、一阶矩、线动量、角动量和动能。两版开口均为 3 mm，弹性能变化量的绝对值小于 10⁻²¹ J。新开口按两段自由质量分配，夹持点保持原位。FEM 和 Cosserat 共用[连通块角动量校正](../../src/enjade/model/momentum.py)，绳索额外计入各截面的惯性张量和自转。校正只涉及被切绳索。几何开口改变了转动惯量，动能没有守恒。该能量差尚无实测断裂功标定。[原始七项失败](../../results/solid-1224/remote/rod82-before.log)覆盖段内切、节点切、零开口、固定边界和不可行的夹持点开口。

另加[连续四次偏心切断及夹持点保护](../../tests/test_cosserat.py)，分别在[本机](../../results/solid-1224/remote/multicut84-local.log)与 [mimserver](../../results/solid-1224/remote/multicut84-qa.log)验证。用非均匀段长、扭转、速度和两端固定的输入，检查每次切割的母段积分，切后再核对五段的总量。过大的几何开口会使夹持段反向时，切割在修改原绳之前失败。这两项是 321 项回归之外的 CPU 测试。

## CUDA 计算图与跨流访问

[改动前的三项失败](../../results/solid-1224/remote/guard81-baseline.log)记录了旧计算图直接提交和两种绳索跨流访问。测试用替身记录旧图是否到达原生提交入口，避免实际执行失效地址。更新后检查图的当前所有者、配置和存储代次。绳索、拓扑编辑和接触世界共用访问顺序。无接触绳索自行记录最后访问流。双流交替加载、推进、切断的截面状态和静止应变与单流基准逐元素一致。固液耦合器检测到绳索替换世界后，推进、查询和重置均在写入前拒绝旧绑定，调用方仍需重新绑定。见[生命周期](refill.md)、[测试](../../tests/test_runtime_ownership.py)及[混合世界替换](../../tests/test_stflip.py)。

- solid81 的[本机](../../results/solid-1224/remote/solid81-local.log)和[远端](../../results/solid-1224/remote/solid81-qa.log)各 314 项通过，[定向 memcheck](../../results/solid-1224/remote/solid81-san.log) 36 项通过，0 错误。solid82 的[本机](../../results/solid-1224/remote/solid82-local.log)和[远端](../../results/solid-1224/remote/solid82-qa.log)各 321 项通过，含新增绳索测试。不同轮次有重叠。
- **仍有首错**。solid82 在 mimserver 使用隔离的 cuda-bindings 13.2.0、打开 API 错误报告，[扩大检查的首轮](../../results/solid-1224/remote/solid82-san.log) 42 项通过，3 项失败。首错在 test_unloaded_j2_residual_and_recut 的 shear(None)，处于普通弹性对照，还未切割。BSR 的 [_prefix](../../src/enjade/assembly/bsr/runtime.py) 报告 4 字节写入，地址与检查器所列 20 字节分配的起点相同，随后 4 字节读取位于 12 字节分配的偏移 8。读回时报 719。后两项在分配阶段也报告 719，不能算作三个独立的首错。地址在所列范围内不足以证明对应分配在执行时有效。
- [远端按原顺序复跑](../../results/solid-1224/remote/solid82-san2.log)与[本机同组 13.2.0](../../results/solid-1224/remote/solid82-local-san2.log)均通过 45 项，0 个错误。另有[本机默认 13.5.0](../../results/solid-1224/remote/solid82-local-san.log)通过 45 项，报告 22 条 cuGetProcAddress_v2 API 错误。版本匹配并未消除远端偶发的 719。当前没有证据表明旧图提交和这起故障同源。
- [单独一轮](../../results/solid-1224/remote/solid82-probe83.log)通过。诊断插件首次用于整组测试时假定所有装配器都有 active 字段，在无该字段的路径中止。修订的[地址记录插件](../../results/solid-1224/remote/trace84.py)只在提交前读取已有指针。[同进程复测](../../results/solid-1224/remote/solid82-repeat84.log)在原 45 条用例之后追加[五轮 FEM 对照及重切](../../results/solid-1224/remote/repeat83.py)，共 50 项通过，0 个错误。追加五轮各记录 194 次提交，重切前后 active 分配为 20、44、68 字节。观测改变了时序，首错原因仍未确认。

## 切割时的接触与动量

[两块四面体网格的同条件视频](../../results/solid-1224/final/isolated76.mp4)和[三轮数据](../../results/solid-1224/final/isolated76.json)使用 mimserver GPU 3。solid76ctl 使用 solid72 求解器和原生库，solid76 带有公共接触迁移和按连通分量平衡的实现。两边使用同一驱动。两块独立的弹性体落到刚性支撑上，第 60 步只切右块，几何开口为 8 mm。步长 2 ms，8 轮外迭代，每轮 5 次 PCG。另有每版三次不切割对照，所有 121 帧位置逐元素一致。切割实验的切前位置和速度也与对照一致。

| 左侧未切块或求解开销 | solid76ctl | solid76 |
|---|---:|---:|
| 切割瞬间最大节点位移 | 2.002 mm | 0 mm |
| 最大节点速度突变 | 3.73 × 10⁻⁶ m/s | 0 m/s |
| 左块保留的接触 | 0 / 36 | 36 / 36 |
| 后续 60 步相对不切割对照的最大节点偏差 | 2.0035 mm | 0.0022 mm |
| 单次拓扑重建中位数 | 61.50 ms | 65.52 ms |
| 切后每步中位数 | 1.836 ms | 1.842 ms |

改动后左块每条接触的力、法向、刚度与权重均逐项相等。瞬间不跳动并不意味着后续轨迹完全相同。整套线性系统仍有有限次 PCG 迭代，两边网格也不同。时间包含 CPU 端的特征匹配，事件重建开销仍高。

[共享迁移代码](../../src/enjade/contact/remap.py)和 [CuTe 实现](../../src/enjade/contact/remap_kernels.py)只复制有效接触，使用 MeshBudget 的响应宽度。FEM 按拓扑匹配唯一、未移动的原始几何特征。MPM 重建时按求解网格前缀变化量直接平移接触编号。开口后按移动掩码筛除需要重新检测的行。Cosserat 绳束重建时保留未切绳索和独立材料的匹配接触。切到的绳索重建表面并重新搜索。见[状态传递约定](../contracts/mpm-fem-contact.md#contact-state-across-a-topology-event)。

[原 MPM 回归失败](../../results/solid-1224/remote/history73-before.log)中，扩容后 144 条接触全部丢失。新测试核对所有 144 条接触及原始几何编号、空闲槽和另一个世界的绑定。[原绳束测试](../../results/solid-1224/remote/rod77-before.log)中，未切绳索丢失 8 条支撑接触，新版保留 8 条。[非均匀质量测试](../../tests/test_fracture.py)同时切两个不同质量和速度的四面体，第三个未被切到。逐块检查质量、一阶矩、线动量与角动量。

[65,536 粒子三轮中间构建对照](../../results/solid-1224/final/history75.json)中，solid72 到 solid75 按需扩容末段为 8.170 → 7.783 ms/步，预留四场为 8.305 → 7.609 ms/步。预留路径没有触发迁移也有同量级变化，因此未将步时差归因于迁移。按需扩容的两次事件中位数分别从 64.77、57.08 ms 变为 68.24、65.54 ms。solid76 把迁移从单独的 MPM 模块移到共享运行库。这组计时仅代表中间构建。

[切割耗时追踪](../../results/solid-1224/remote/event77-profile.log)在 mimserver GPU 3 上运行 solid77 的 mixed_recut，65,536 个粒子，步长 2 ms。按需扩容和预留各切两次。四次 _cut_mpm 累计 226 ms，其中两次 replace_world 占 161 ms，约 71%，两次 _migrate_particle_state 合计 2 ms。cProfile 会影响运行时间，这里只用于定位开销。

[绑定对照视频](../../results/solid-1224/final/bind80.mp4)和[三轮原始统计](../../results/solid-1224/final/bind80.json)比较 solid77 与 solid79。相同原生库、相同试验驱动，不同 Python 视图绑定。首次 bind79 两组均加载 solid79，已排除。重跑 bind80 在每次运行前记录实际 Python 来源，审计核对来源路径、哈希及设置。按需扩容的两次事件合计中位数 118.01 → 100.09 ms。预留四场为 0.678 → 0.689 ms。扩容后末段步时 8.371 → 8.418 ms，预留末段 7.581 → 7.853 ms。最大配对质心差 0.215 mm，末帧最大单粒子差 6.316 mm。只观察到重建时间下降。独立追踪里两次 replace_world 的 from_dlpack 调用从 [1,906](../../results/solid-1224/remote/profile79.log) 降到 [646](../../results/solid-1224/remote/profile80.log)。调度继续使用 MeshBudget。

### CUDA 复查

在同一个 solid72 构建上用[循环诊断](../../results/solid-1224/remote/solid73_probe.py)重复五种切割和重放操作。mimserver 的默认 cuda-bindings 13.5.0 在显存检查下报告了高于驱动 13.2 的 API 查询版本。[原始路径](../../results/solid-1224/remote/probe73-native.log)第 2 轮遇到 CUDA 719。[只替换托管内存分配的诊断](../../results/solid-1224/remote/probe73-resident.log)完成 6 轮，但仍有 API 错误。此替换仅用于诊断，未进入产品。另用独立目录加载 cuda-bindings 13.2.0，保留 API 错误报告，[生产分配](../../results/solid-1224/remote/probe74-native.log)和[诊断分配](../../results/solid-1224/remote/probe74-resident.log)各完成 6 轮、每轮 5 项，均报告 0 个错误。另有 [solid75](../../results/solid-1224/remote/solid75-san.log) 79 项及 [solid76](../../results/solid-1224/remote/solid76-san.log) 86 项显存检查通过。版本差异能解释 API 查询告警，不能据此认定它也解释了非法内存访问。未改变项目依赖范围。

[solid77 显存检查](../../results/solid-1224/remote/solid77-san.log)用独立的 cuda-bindings 13.2.0，保持 API 错误报告开启，88 项通过，0 个错误。

[干净构建](../../results/solid-1224/final/pkg78/wheel.log)从空的 CMake 和 native 输出目录生成 sm_120 的 wheel，全套 92 步完成。SHA-256 为 `f76b5b138f444c71e6b574c4a833313ed4e6a5fa1824b875a1978cbb1e9aeda1`。除上表本机检查外，mimserver 独立环境从同一个 wheel 加载，完成[安装检查](../../results/solid-1224/remote/pkg78-check.log)和 [26 项专项测试](../../results/solid-1224/remote/pkg78-smoke.log)。构建日志保留了 LLVM 的数据布局告警。

## MeshBudget

对照使用 mimserver GPU 3，RTX PRO 6000 Blackwell Max-Q。同一场景驱动分别加载 solid69 的求解器及二进制文件（solid71ctl）和 solid71。运行顺序为旧新、新旧、旧新。solid72 只更新了双世界切割测试的扩容条件。两边都采用 2 ms 步长、显式 unit、8 轮外迭代和每轮 5 次 PCG。每轮先取步时中位数，再取三轮中位数。下面的计时不含切割重建、读回和渲染。

| 工况 | 原调度 ms/步 | MeshBudget ms/步 | 步时变化 |
|---|---:|---:|---:|
| 黏土压印 | 1.912 | 1.912 | +0.03% |
| 雪压实 | 1.982 | 1.962 | −0.98% |
| 推雪 | 2.967 | 2.958 | −0.28% |
| 两刀后，按需扩容 | 7.650 | 7.794 | +1.88% |
| 两刀后，预留四场 | 8.007 | 7.013 | −12.41% |

[压印和推雪视频](../../results/solid-1224/final/budget71-press.mp4)和[三轮数据](../../results/solid-1224/final/budget71-press.json)覆盖 17,248 粒子，第 10 至 340 步。三例最大配对质心差 0.030 mm，改动后各保存帧最小工具和地面间隙分别为 0.466 和 0.474 mm。早期 [solid28 至 solid66 对照](../../results/solid-1224/final/press-comparison.mp4)使用自动路径，不能将其加速归因于本次统一调度。

[两刀视频](../../results/solid-1224/final/budget71-fields.mp4)左右都预留四场。[两种分配策略的三轮数据](../../results/solid-1224/final/budget71-fields.json)覆盖 65,536 粒子，按第 10 至 24、25 至 40 和 41 至 80 步统计。两轮切割后，按需扩容与预留的末段结果方向不同。不同构建最大配对质心差 0.284 mm，最大单粒子差 5.494 mm。改动后保存帧的工具和支撑最小间隙分别为 0.000785 和 0.0759 mm。第 40 步切开时断面最大重叠 20.13 µm，第 80 步低于 0.004 µm。保存帧检查不提供步间无穿透证明。

[调度实现](../../src/enjade/solver/_schedule/policy.py)按设备和并发世界分配线程块。以[黏土压印](../../results/solid-1224/remote/budget71-solid71-0/clay.schedule.json)为例，排除 11,408 个无碰撞资格的求解网格节点后，接触宽度为 136 块，支撑和乘积仍各为 2,256 块。预算只约束可循环领取工作量的内核。单块压力测试核对超过 128 行时的接触键、约束数和位置。双世界测试检查切割后的预算重绑和未切世界复用。[测试代码](../../tests/test_mpm_stable.py)与[调度说明](throughput.md)给出具体范围。

## 新增对照

[半切与补切数据](../../results/solid-1224/final/ligament.json) 由三轮配对得到。3072 粒子，直径 3 mm，1 ms，8 轮外迭代，每轮 5 次 PCG，显式 unit，固定远端 FEM 四面体。初始两侧分别以 0.18 m/s 向外运动，切割不施加开口。前两组原生对照由 solid62 求解器运行，没有伪造旧版半切轨迹。

| 工况 | 上端间距变化，60 ms | 下端间距变化，60 ms | solid63 → solid64，ms/步 |
|---|---:|---:|---:|
| 未切 | −0.054 mm | −0.051 mm | 1.471 → 1.464 |
| 贯穿 | 21.600 mm | 21.600 mm | 1.736 → 1.560 |
| 半切 | 10.248 mm | −0.020 mm | 2.236 → 2.061 |
| 半切后 15 ms 补切 | 14.542 mm | 0.859 mm | 1.998 → 1.812 |

间距变化按初始相邻两排粒子在横轴的间距减去初始直径，上下端各平均四行。负数表示横向压缩。步时统计第 21 至 60 步，取三轮中位数，不含读回和切割事件。solid63 增加远端网格存在但无实际接触时的动量校正，solid64 合并网格遍历并按同场线程束归约。原始 solid62 贯穿为 1.508 ms/步，solid64 比该值仍慢约 3.5%。solid64 与 solid63 半切轨迹最大单粒子差 0.041 mm，同构建重复最大差 0.042 mm。

[受力断裂数据](../../results/solid-1224/final/failure.json) 来自 solid66。初始半切后没有第二刀。三轮都从 765 条连接开始，关闭断裂时全部保留，5% 拉伸对数应变阈值在 60 ms 时保留 680 条，2% 阈值在 6 ms 时全部断开。每步根据轨迹和原始连接独立重算阈值、断裂数和释放的弹性能量。各轮平均求解与检查合计耗时的中位数分别为 2.098、2.319 和 1.907 ms。断开后工作量下降，不能据此比较求解器速度。材料阈值为对照参数，尚无实物标定。
