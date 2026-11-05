# 机器人接触与性能核对

### 2026-10-19 用户要求megakernel分块并行优化

- [ ] 借鉴BLASFEO panel-major，用小面板加速Cholesky和三角回代，增加块内有效并行工作。
- [ ] 并行化残差/RHS等长串行点积，复用数据并减少重复操作和归约。
- [ ] 同精度数学oracle、固定输入、2000步重放、配对完整求解计时、分项与资源核查。

合同先更新gpu-direct-dat-experiment.md。用户要求沿稠密路线，保持已验证的gap尺度精度与安全证书；不恢复树路线。只改独立实验，不触碰现有生产脏改动，不引入CPU BLASFEO依赖。参考官方https://blasfeo.syscop.de/docs/api/blasfeoapi/与Frison2018论文：借鉴panel-major/微核/数据复用，而非假定CPU相对Eigen倍速能移植到GPU。

### 2026-10-19 降低至检测gap以下的求解精度

- [x] 确认G1 radius=2mm、搜索margin=10mm；以2mm为更严格的尺度，实验容差0.2mm/1mm。
- [x] 实现米制停止候选，区分优化精度与连续安全证书，不混用无量纲残差。
- [x] 同输入高精度参考比较支撑点误差、目标、迭代数、完整GPU耗时；0.2mm停止尺度完成2000步自有anchor重放。

用户授权修改数值精度；先更新gpu-direct-dat-experiment.md，仍不改生产路径。单步更新小仅是早停候选，独立误差比较不能省略。

实现：dense_gap_kernel.py使用每控制的保守支撑点位移系数，未乘fraction-to-boundary的corrector方向位移界<=停止尺度；max(s*lambda)<=1e-4，替代原1e-9互补门槛。原0.9*g预算允许误差min(停止尺度,0.1*g)，最终核验仍保持完整连续几何下界>=margin（舍入余量沿用原值）、原盒界和有限值；没有允许按2mm穿透。数学说明dat-gap-accuracy-experiment.md。192个随机有限位移对验证了长度界；12固定输入的0.02/0.2/1mm停止尺度均通过独立HPIPM点位置比较，最终0.2mm固定输入最大误差0.02121mm。

失败保留：只看已接受更新大小，在frame29 outer17实际误差0.21826mm超停止尺度0.2mm；改成未缩步Newton方向仍有此样本。按用户2mm实际误差要求继续诊断，在frame67 outer13的1轮早停误差2.1893mm，互补仍0.14698。该无互补门槛版本失败，不采用。最后增加宽松1e-4互补门槛，避免仍在高障碍参数阶段方向小的误停；不把该归一化残差称为米。

最终0.2mm停止尺度：gap-accuracy-replay.json，2000/2000步每步独立HPIPM高精度参考；最大支撑点误差0.0477379mm，所有步实际误差也低于0.2mm，更低于用户2mm尺度；连续间距下界8.0008702e-7m，实际最小间距8.0091256e-7m，最大关节位置误差9.3819e-16m，物理位姿目标增加0步，未用零运动/共同缩放掩盖失败。1042步直接接受，958步进入IPM，后者迭代中位9、最大16。原0.9预算最小-7.8704e-7m，但仍满足上述放宽预算及连续无碰撞证书。重放是保存trial、自有anchor，非闭环；误差验收是有限场景证据，不是普遍误差定理。1mm尺度仅完成固定输入验证，未宣称全程采用。

gap-accuracy-paired.json同进程交错GPU计时、自动频率，不含几何/上传：30接触原16轮747.77us→0.2mm的12轮580.36us；38接触15轮788.08us→14轮750.26us；54接触16轮832.72us→12轮609.92us；8world困难批量775.43→600.96us。1mm短例分别9/13/12轮，445.48/695.59/650.35us，8world601.85us。0.2mm精度放宽已落实并验证，但每次100us预算仍未达到。没有生产采用、没有commit。新增实验文件ruff format与compileall通过，删除已过时一次性生成器，保留失败证据。

### 2026-10-19 每次完整接受求解100us预算的瓶颈核查

- [x] 稠密版分项计时：初始化、残差、装配、Cholesky、两个RHS/回代、dual恢复、步长更新及最终证书。
- [x] 对比插桩与原核输出、总耗时，标明测量扰动；按100us预算报告瓶颈，不改变精度/停止条件。

用户要求的是每outer内一次完整求解100us，不是单次Newton或20outer平均。仅诊断独立实验，生产不变。

证据：profile_dense_phases.py从direct_dual_kernel.py生成独立clock64诊断，在既有同步后的阶段边界采样，9个shared计数器；dense-phases.json。54接触、16轮Newton更新，原核777.626us、插桩778.457us，输出及Stats逐位相同。30接触同样逐位相同但该段原核806.5us/插桩778.9us受频率影响，因此以下仅用稳定54接触样本。相位cycle比例依次为初始化2.44%、残差及停止18.00%、装配及平衡17.60%、Cholesky17.52%、RHS构建9.44%、两次三角回代17.46%、dual恢复8.83%、步长归约及更新7.74%、最终证书和剩余循环0.96%。按原核总时折算约19、140、137、136、73、136、69、60、7.5us；折算不是独立阶段event计时或硬件stall归因。

源码瓶颈：一world仅1CTA/4warp，分解、回代、驻点残差和RHS大段只有1warp参与；rd每线程串行遍历32目标项和64接触，两个RHS各串行遍历64接触；回代与这些累加仍FP64。每轮4次残差归约+predictor4次+corrector3次共11个独立block_reduce，每个含2次block同步；16轮仅这些归约就352次同步，另有数据阶段屏障及最后残差检查。Gram对完整32×32矩阵各元素单独串行扫描active接触，未用对称性或矩阵tile复用。J/WJ及各中间向量多次shared发布；同一s+δλ分母在ratio、两轮weighted及两轮dl中重复除法。每次solve从x=.5冷启动。以上是代码事实，尚无硬件计数把FP64/依赖/shared分别定量归因。

排除一个容易误判的布局因素：独立仅将Base shared行距32→33，12固定输入输出/Stats逐位相同，54接触配对776.499→776.736us，无收益；不能把Base bank冲突说成已证实主瓶颈。证据check_dense_bank_layout.py、dense-bank-layout.json。没有生产改动，100us目标未完成。

### 2026-10-19 选择稠密路线与计时口径

- [x] 用户指出CPU约0.1ms且GPU成本不可接受：核验hpipm-reduced-replay.json中位75.99us、p95 276.64us，历史均值112.2us；54约束固定输入HPIPM297.6us，对应GPU固定输入777.3us，约2.61倍但非同进程配对且求解配置/停止门不同。不能以CPU全程均值对GPU困难输入声称整体慢7倍，也不能因稠密胜过树版就称性能达标。当前15.55ms仅20次等成本困难调用估算，非整帧实测。

- [x] 用户选择后续采用稠密版，不继续树版性能优化；本次未声称已接入生产。
- [x] 核对0.777ms计时口径：compare_dual_mixed.py每graph包含10次完整独立IPM调用，计时除10，16组取中位数；54接触输入实际16轮Newton更新。该数字是一次接受子问题完整求解，不是一次Newton分解，也不是含20次outer的整帧。排除几何准备与传输；20次等成本调用线性估算15.55ms，非完整帧实测。

### 2026-10-19 资源对照与实际分解的 KKT

- [x] 用户澄清每阶段决策变量只有1维：核对合同与实现，非根控制u_i及pivot均标量，8维是传播状态而非独立控制；根仍合并两个控制为2×2，不能称所有阶段已严格1维。纠正此前“31变量扩成8维局部状态”可能混淆决策维数的表述；资源问题在消息表示与通信，不是每关节新增8个控制。

- [x] 回答用户为何当前Riccati版本仍不及稠密：核对实际状态维数、缓存、warp/block通信与残留全局工作；不归咎于稀疏算法本身。

源码核对：riccati_ipm_dual_mixed.py保留points×32的FP64 A/K全局约束表示，同时增加30×8×8的Message、局部Rows/Maps/B及树拓扑缓存；尚不是全局表示被局部表示彻底替代。单个Message数组1920元素，稠密31×31有效矩阵961元素，此为存储元素对比，不是FLOP计数。树每层通过shared传消息并block同步，稠密32阶Cholesky在一个warp的寄存器行中用shuffle更新。两者均有串行依赖，差别在具体通信范围。树FP32非正主元的精确误差来源未定位；Schur相减及尺度差仅为待验证解释，不能断言为树算法固有不稳定。

- [x] 用户要求资源区别对比：补测同归约复用、同FP32因子/FP64回代及残差、同dual δ=1e-6的稠密版。
- [x] 给出完整正则化Newton系统、消元后的SPD矩阵，以及树节点Schur消元块；不把完整KKT说成实际直接分解对象。

Nsight Systems各120次solver启动：dense-dual-resources.json为128线程、230regs/thread、85504字节shared、0报告localMemoryPerThread；riccati-dual-mixed-resources.json为128线程、255regs/thread、63024字节shared、0报告local。树版shared少26.29%，寄存器/线程多10.87%，二者当前shared容量均只允许1 CTA/SM；L2未测。FP64融合参考为128线程、255regs、76688字节shared。不能声称树版所有资源都下降。

riccati-dual-mixed-paired.json同进程预热交错计时：54接触W1树1013.435us、同δ稠密777.337us，只含驻留IPM，不含几何/上传。FP32树仍未通过完整重放（frame18 outer3非正主元），资源统计不等于算法验收。

FP64融合参考riccati-fused-ipm-replay.json完成2000步原米制可行性检查，连续下界8.000918630399808e-7m，最大关节误差1.2836203549616569e-15m，目标增加0步；独立16段×257点FK复核误差1.33e-15m。该验证不是闭环或每步严格KKT收敛，FP32及G1-DROP-01仍open。

### 2026-10-19 用户指定 dual regularization

- [x] 核对本机HPIPM reg_dual实际位置，推导本实验不等式dual块的对应扰动。
- [x] 同步修改权重、RHS、ds/dlambda恢复；独立KKT恒等式检查。
- [ ] FP32固定输入、frame13失败段和2000步重放，资源与同精度稠密配对计时。

证据：本机HPIPM dense_qp/x_dense_qp_kkt.c 763/799/1111/1177等处对ne维等式Schur块DIARE(reg_dual)。本实验对不等式dual方向作对应扰动，全部ratio、weighted、ds/dlambda一致改动，60个独立完整KKT系统检查最大相对残差6.45e-13。δ=1e-6的12固定输入通过，原frame13 outer3不再失败，但纯FP32回代在frame14 outer20停滞；δ=1e-8在frame15 outer2非正主元，δ=1e-7在frame13 outer9停滞。均未放宽接受阈值、未计为成功。

进一步将回代累加改成与稠密混合版相同FP64（矩阵因子仍FP32），δ=1e-6至frame18 outer3才报非正主元，δ=1e-4至frame20 outer5未收敛/盒界越限。局部状态对角平衡经144个H/J恒等式测试通过（相对误差<5e-16），但该版本仍在frame18 outer3失败。Joseph+对称化+平衡+FP64回代的组合在frame16 outer2仍停滞（raw budget约-2.08e-14m，scaled primal停止门未通过）。保持FP64原安全路径，FP32尚未通过2000步重放。原始失败日志保留于build/riccati-dat/riccati-*-replay.log。

### 2026-10-19 首右端融合与资源复用

用户授权修改：首个右端上行与树消元融合；稀疏资源应减少；稠密也存在串行依赖。随后再次要求停止用树依赖解释更慢，并建议使用FP32。继续依数学算法开发技能，更新独立实验合同，生产不变。

- [x] 融合predictor载荷与矩阵上行，保持同Newton方程。
- [x] 复用互斥工作区，核查编译器归约临时shared及寄存器。
- [ ] 同输入/2000步重放验证，配对计时并与稠密资源比较。

新增FP32要求：独立实现FP32局部块/消息/gain/回代、FP64残差与安全证书；方向正则对齐稠密混合版1e-6 diag(M)。12固定输入原始FP32版通过，但自有anchor重放在frame13 outer3的第14次方向构建报根2×2非正，raw budget约-4.3e-15m，未当成功接受。仅根升FP64仍在同点失败，说明不能仅归因于2×2求逆精度。Joseph更新以及对称化试验仍有固定输入500失败（raw budget约-2.6e-10m），未采用。不能把FP32短例速度报告为已完成全程的版本。

资源核查：原归约8份2KiB临时shared共16KiB，合并成一个warp部分和区；Load/State互斥复用。256线程融合版shared76720字节，128线程版76688字节；两者255regs/thread、无报告local memory。寄存器策略level10→5没有改变生成资源或固定输入结果。禁止长循环展开可降至128regs，单独禁止接触行循环展开降至164regs，但短测慢于保留展开；未作为最终快版。

稠密Cholesky/两次三角回代本身也串行，当前它们在单warp寄存器中推进。树实现跨体经过shared/块同步；这是具体实现差别，不是稀疏必须慢的理由。FP64稠密对照因独立归约工作区超shared限制，已施加同样归约复用后可启动；接下来精度相同对照不再混淆FP64树与FP32稠密。

### 2026-10-19 Riccati 替换全局分解

用户要求直接分解换成 Riccati recursion，固定半平面、利用树结构，如 cABA。依数学算法开发技能，独立合同 riccati-newton-dat-experiment.md，生产不变。

- [x] 局部状态表达保留原位姿目标和完整曲率界，与原稠密方程逐项对照。
- [x] 实现解析向上消元和向下恢复，predictor/corrector 复用，不增加内层线性迭代。
- [x] 同输入检验原约束、目标、残差；测 GPU 开销并明确未验证边界。

本轮中途用户两次质疑“稀疏不应慢”，又澄清“每线程DOF”指IPM Schur计算而非FK。核查发现：局部接触行按列重复读、共享消息stride bank conflict、关节分母重复FP64除法、固定稀疏map按8×8密集存储/运算，以及两版分开短预热导致计时不可直接比较。均不得解释为稀疏的固有失败。方向核经过寄存器拥有、小块线程映射、缓存复用与倒数复用；持续预热交替测，同FP64树方向约38.1us、稠密39.7us（riccati-dense-paired.json），此前63/51us独立测量撤回为方法比较依据。

单线程逐层前向的隔离对照约41.5us、分组版38.1us；没有保留前者。用户澄清后，优先改成全体局部Schur同时计算、每线程一行、原地覆写消息，并进入完整驻留IPM检验。旧通用树版已经2000/2000自有anchor重放通过，连续下界8.000918630460523e-7m、关节1.58e-15m、目标增加0步；不是闭环。新并行Schur版12固定输入、2000步重放和配对计时已完成，证据如下。

本轮最终结果（build/riccati-dat/riccati-parallel-ipm*.json）：12固定输入通过；2000/2000步自有anchor重放通过原米制约束，连续最小下界8.000918630482207e-7m，关节位置失配最大1.3882123939089717e-15m，物理目标增加0步。16个难段各257点的独立FK采样最小间距8.009188549318313e-7m，FK差2.33e-15m。不是闭环动力学；最大驻点残差7.0683e-4，状态5仅是可行候选，严格KKT与原G1问题仍未全部解决。

完整驻留IPM配对计时（持续预热、同进程交错、排除几何/上传；riccati-resident-paired.json），单位ms：

| 输入 | 旧树FP64 | 并行Schur树FP64 | 稠密混合精度 |
| --- | ---: | ---: | ---: |
| 30接触 W1 | 1.838 | 1.210 | 0.819 |
| 38接触 W1 | 1.692 | 1.129 | 0.754 |
| 54接触 W1 | 1.764 | 1.170 | 0.836 |
| 54接触 W8（批量耗时） | 1.790 | 1.198 | 0.840 |

相对旧树版减少33%–34%，尚未超过混合精度稠密版。两种最终版本固定难例迭代数均16/15/16/11，不是迭代数增加。FP64方向核的旧配对结果只代表该修订，不能当作当前完整IPM的精度相同对照。benchmark旧缓冲区在graph捕获中析构会触发CUDA错误，已保留各case资源至计时结束，四组现均完整。

Nsight Systems最终内核：256线程、255寄存器/线程、94944字节shared、0报告localMemoryPerThread，120次直接启动；原混合稠密版128线程、232寄存器、93648字节shared。两者shared均限制每SM一个CTA，不能声称仅树版独有驻留限制。L2硬件流量未测，不能归因为L2。

隔离clock诊断（riccati-parallel-phases.json，插桩会影响资源，比例不是硬件stall归因）：Schur及对角准备6.0%，树消元24.9%，两次树RHS恢复29.7%，残差/停止13.4%，RHS准备及predictor更新16.1%，其余9.8%。当前主要时间已不在局部Schur装配；树的11层消元及两次上下行需逐层同步，当前层最多4体，未占满8个warp。FP64成本与同步各自的精确贡献尚未分离。下一步若继续，应处理递推与RHS复用，而不是声称继续加速6%的装配即可消除全部差距。

最终隔离源码为riccati_ipm_parallel.py，检查check_riccati_parallel.py、replay_riccati_parallel.py、verify_riccati_parallel.py；删除已过时的一次性生成器，保留旧核只作配对基线。生产源码未因本轮实验修改，G1-DROP-01保持open。

前一直接分解实验收尾：AL 在399停滞；标准IPM CPU参考12项通过；GPU混合版12项与2000步自有anchor重放可行，958步状态5表示未证明KKT收敛。硬输入单kernel约0.72–1.0ms，尚慢于HPIPM。最终混合版232寄存器、93648字节shared、无报告local memory；FP64最终布局106448字节shared超过可启动限制，先前FP64结果不能代表最终版本。L2硬件计数无权限。用户要求改树求解，不再优化稠密版。详见build/riccati-dat/direct-kernel-float32-primal.json、gpu-direct-replay.json、direct-resources.json。G1-DROP-01仍open。


### 2026-10-19 GPU 直接分解接受器实验

用户明确只考虑直接分解并要求试验。沿用数学算法开发流程；独立实验，不改生产。

- [ ] 建立同安全域、同位姿目标的AL直接分解参考并核对HPIPM。
- [ ] 用TileLang实现驻留kernel，含直接分解、迭代与线搜索，不使用内层PCG。
- [ ] 核验原约束/目标/故障状态，报告W1/W8计时、迭代/分解次数及资源；明确几何准备和闭环边界。

合同为gpu-direct-dat-experiment.md，参考hpipm-dat-experiment.md及本轮既有HPIPM固定输入；G1-DROP-01保持open。

### 2026-10-19 Megakernel、AL 与隐式 IPM 讨论

用户提出单megakernel覆盖求解、分解和线搜索，并考虑AL替代IPM，提供arXiv:2604.00364。本轮为论文核对与设计分析，未授权/执行生产改动。

- [x] 阅读论文公式13/15/18、实验与限制，区分AL、隐式IPM及GPU实现。
- [x] 分析当前31维固定运动基QCQP的block内驻留、二次约束线搜索复用与可行性验收。

来源：https://arxiv.org/pdf/2604.00364，作者Julia仓库https://github.com/jonarriza96/i2pd.jl。论文采用b_mu(v)=(v+sqrt(v²+4mu))/2，lambda=b_mu(v)、s=b_mu(-v)，构造扰动互补lambda*s=mu；仍需解原可行性残差。固定QP的隐式KKT中只有有界对角B变化，公式18检查是否可复用旧分解，不能说一次分解永久有效。特征值不发散不等于最小奇异值远离零；退化约束不能据此排除。其线性求解FP32实验保留FP64线搜索，未给GPU megakernel性能。QP固定A结论不能直接推广到本项目含曲率的QCQP；隐式KKT一般不定，不能直接使用现有SPD PCG。

建议：GPU驻留方式与IPM/AL算法选择分开比较。当前小QCQP可将紧凑约束、矩阵、分解、迭代变量留在单CTA shared，迭代及回溯只块内同步；候选检测仍原并行生产，跨CTA不通过普通barrier假装发布完成。AL使用不等式正部增广拉格朗日，有限预算并不保证可行；仅原始完整安全界通过后发布，不把优化乘子写入物理接触历史。AL Hessian在固定正部活动集合、固定rho且线性约束时可复用；QCQP或活动集合变化则不能无条件复用。单world一个CTA的并行度和长尾需实测，不承诺铺满GPU。

沿固定方向d，约束g_c(alpha+t*d)=g_c(alpha)+t*grad(g_c)^T*d+(t²/2)*d^T*Q_c*d；每条预先归约三个标量，后续回溯只评估标量二次式，AL正部平方为分段四次式，无需重跑几何/FK。此等式只适用当前冻结QCQP，不适用于任意重新线性化的完整SE3路径。接受仍以含浮点余量的原始连续界核验。测试优先比较相同安全域、投影质量和进展下的总时间、迭代/分解/回溯次数及寄存器/shared/spill。未作新GPU性能测试，G1-DROP-01仍open。


### 2026-10-19 PCG 与几何接受的复用设计讨论

用户要求从几何半空间与关节耦合的角度，区分PCG重复工作与必须的可行性计算，并提出GPU复用方案。本轮仅分析，不修改合同或生产。

- [x] 核对现有BSR、关节prepare与DAT接受的数据所有权和状态点。
- [x] 区分可行性证书与目标最优性，说明有限旋转与浮点边界。
- [x] 提出紧凑约束、局部度量复用及GPU驻留方案，明确跨分支接触和数值分解不可直接复用的限制。

证据：assembly/bsr/data.py已有body_inverse、joint_partial/cross及关节incidence；model/joint.py的prepare在shared形成J后发布加权块，未持久化原始J；contact/dat_accept.py从冻结anchor与proposal计算限制，dual-state-dat-acceptance.md明确状态变化后不能复用旧几何。PCG合同已实现原接触记录与shared BSR缓存的复用，不能把这些计作新收益。HPIPM官方QCQP论文Frison2022用于核对IPM系统结构。

建议而非授权：PCG继续给动力学trial，DAT只做几何可行修正，降低位姿目标精度而不放宽完整安全约束；关节沿FK路径精确满足需安全闭合anchor及连续几何界。目标先用已有质量/惯量局部块；当前PCG块预条件器可作为候选修正度量或预条件器，但不是完整逆，且包含罚项，效果要验证。静态拓扑/局部特征可复用，姿态依赖的J/法向必须同状态点才可数值复用。不得再次求材料/摩擦力，或把BSR接触Gram当作完整DAT半空间。IPM只累加紧凑约束的秩一与对角贡献，不构建每点稠密曲率矩阵；权重改变后不能原样使用旧数值分解或PCG共轭方向。G1的31维接受子问题可先比较单CTA驻留的紧凑小稠密实现，再与树消元比；不预言GPU速度。跨机器人、软刚接触与跨分支边必须保留，独立树解不能宣称全系统安全。最优性可提前停止但候选必须另有完整可行证书；无已验证进展时不能声称固定迭代保证非零进展。没有新性能测试，G1-DROP-01仍open。


### 2026-10-19 HPIPM 成本与接入方式审计

用户质疑上轮0.35–0.72ms成本可能来自实现问题。继续使用已有HPIPM安装，先做受控诊断，不改生产。

- [x] 核对稠密二次约束展开、盒界代替、初始化、精度和Python/原生计时边界。
- [x] 对照同输入、同精度的等价约束精简；统计全部比例盒内必不触发的点约束，不能仅按当前接触剔除。
- [x] 验证原完整约束/KKT和有限几何结果，量化各项成本，明确未测树结构及GPU部分。

证据基于hpipm-dat-experiment.md、hpipm_local.py、本机HPIPM源码及已有位姿目标2000步重放。G1-DROP-01保持open。

**审计结论：原接入确实放大了成本。** 64个点约束无条件进入dense QCQP，每条本来只有31个对角曲率系数，却写成31×31矩阵。曲率矩阵共492032字节（480.5KiB），而对角系数只需15872字节（15.5KiB）。本机HPIPM每次迭代对每条二次约束执行稠密矩阵加法/矩阵向量乘，故负担并非只有31阶分解；这是源码与布局结论，没有实测L2计数。没有触发可能的约束也承担了这份成本。

**同输入对照。** 从原位姿重放取12个固定输入，保留所有原约束作为核验基准，冷启动、相同停止阈值，每配置3×50次solve。下表为12个输入各自重复测量中位数的中位数，单位微秒，仅solve调用，包含Python调用边界，不含筛选和打包。

| 处理 | solve中位 | 最慢代表输入 |
|---|---:|---:|
| 原64条约束、C=I盒界、balance | 480.1 | 557.7 |
| 仅剔除全比例盒内必不触发的约束 | 72.3 | 404.6 |
| 再恢复原生盒界并用t0_init=0 | 46.0 | 370.8 |
| 再使用speed模式、保持停止精度 | 35.6 | 297.6 |

12个输入保留数为0、0、0、30、0、38、0、54、0、1、0、1。最难的54约束输入原457.6→297.6微秒，只改善约1.54倍，不能把中位13.5倍推广到密集接触。全部配置目标差最大7.15e-10、原米制预算违反最大3.00e-14m、驻点残差最大1.19e-11、互补残差最大9.92e-11。初始化独立对照（仍C=I）中位64.7微秒，已与盒界收益分开。当前Python wrapper没有t0_init setter，诊断通过与已安装公开头文件完全匹配、sizeof和关键字段校验后的参数结构设置；只改实例，不修改安装。该桥接尚不是可移植生产接口。库为Release -O3、HPIPM GENERIC/BLASFEO HASWELL，不是debug构建。

**全程重放。** 精简版与直接接受版各2000/2000通过。后者先检查alpha=1的原完整约束和同容差驻点条件，1042次（52.1%）已是可接受最优解，无须调用IPM；其余958次才调用。不能把跳过步骤的0耗时称为IPM性能。精简版solve均值112.2微秒、中位76.0、p95 276.6；带直接接受版按全部步骤平均78.9微秒，调用IPM的步骤中位152.0、p95 337.6、最大625.7微秒。重放与固定输入批测存在主机负载/调度差异，不作逐项因果比较。

直接接受版的Python适配全过程（筛选、首次缓存工作区、目标及约束写入、求解、读取与残差检查）均值219.8微秒、p95 604.3微秒。20outer/帧的平均累计solve为1.58ms，适配全过程约4.40ms，均不含方向、包络、位姿目标构建和FK；完整离线Python重放31.81s，不能宣称GPU整帧已达标。纯精简版适配均值329.8微秒，说明Python周边成本仍显著。已复用按约束数量缓存的工作区，没有每步新建求解器。

直接接受版连续下界最小8.000918852e-7m，终点gap最小8.009188517e-7m，关节点误差最大7.515e-16m；原米制预算最差-1.821e-13m、驻点最大9.842e-10、互补9.994e-11。有限位姿目标增加0步，未放宽安全阈值，未修改动力学。两版另各16个困难段×257点独立齐次FK核验通过，位置重建误差分别1.388e-15和9.437e-16m；采样用于交叉检查，连续安全依赖原曲率界。

**剩余瓶颈及边界。** 困难步骤仍有大量有效约束，dense接口仍展开对角曲率；Python几何、数据写入和核验依旧昂贵。尚未测结构化树求解、紧凑曲率接口、GPU或闭环；不把固定方向31维QCQP冒称完整自由关节OCP。新增audit_hpipm.py、hpipm-audit.json、hpipm-reduced-replay及hpipm-direct-replay的json/npz/log、hpipm-audit-independent-check.json均在ignored build/riccati-dat。实验脚本ruff format与compileall通过；没有改生产代码，G1-DROP-01仍open。

### 2026-10-19 HPIPM 快速可行性与成本验证

用户接受 IPM 迭代，要求使用 HPIPM 快速验证。继续数学算法开发流程，仅独立实验，生产不变。

- [x] 核对 HPIPM 原生 dense/tree OCP QCQP 支持和凸性边界。
- [x] 用真实 G1 安全包络验证求解、约束残差、进展及独立目标对照；区分凸子问题与原非线性 SE(3) OCP。
- [x] 报告现有 Python 接口 solve 及数据写入成本、IPM 迭代次数；重放保持自己的 anchor，不当闭环动力学。

依据为 convex-tree-dat-experiment.md、joint-compatible-dat-frameworks.md、既有 replay 数据及 HPIPM 官方代码/论文。新增独立 HPIPM 实验合同先行；G1-DROP-01 保持 open。

**安装与范围。** 按用户追加指示，最终直接 import `/home/harper/Apps/acados/external/hpipm/interfaces/python/hpipm_python`，加载 `/home/harper/Apps/acados/lib/libhpipm.so`；对应本机源码 HEAD `d68a37959a1845d49329fb865fdc0cb6c422563e`。没有改安装或增加生产依赖。最初另下载/构建库及 C 适配器属多余，已删除该轮自己创建的 vendor 和适配器；其 preliminary tree/dense 结果不用于最终性能结论。本机 Python 包没有 tree QCQP wrapper，最终只验证 dense 接口。官方论文 https://publications.syscop.de/Frison2022.pdf 与仓库确认原生 dense、OCP、tree QCQP 支持。凸问题的理论复杂度不等于 HPIPM 对原始非线性 SE(3) OCP 有全局保证。

**本机旧版初始化问题。** 直接导入后，2变量、1二次约束加盒界的最小例在 `d_dense_qcqp_init_var` 崩溃，官方不带盒界的例子通过。现有源码盒界初始化在 `idxb0=idxb[ii]` 前读取该索引，且上界 mask 索引漏 nq。实验将盒界等价写为 C=I、0≤C alpha≤1，全部使用已有 Python API，数学域不变，没有改上游安装。

**第一轮接受比例目标。** 31变量、64地面支撑点，21真实包络全部 status=0；与独立 SLSQP 的目标差最大1.052e-9，手工原单位KKT驻点残差最大5.37e-13、互补残差7.67e-11。tol_ineq=1e-9，tol_stat=1e-9，tol_comp=1e-10。五个固定包络冷启动各5×100次solve中位235.6–407.0微秒（含Python调用），约束写入54.6–87.9微秒。20ms、100帧×20outer的独立anchor重放2000/2000通过，连续下界最小8.135464386e-7m、最大关节误差1.422e-15m；该替代目标仍有126步真实位姿目标增加，不以接受比例目标当位姿质量。

**位姿目标对照。** 用户建议非线性成本必要时考虑ABD；本轮先沿用刚体SE(3)，以精确位姿梯度/Gauss–Newton Hessian限制到固定运动方向，再用HPIPM解凸子问题。14个代表状态的方向导数差分最大误差3.064e-12，独立SLSQP目标差最大3.558e-8。初次重放在第14帧outer2原米制预算残差-2.491e-11m超过实验门槛（不是实际穿地）；将tol_ineq收紧至1e-12后从初始态重跑，无放宽安全阈值或结果回退。

最终位姿目标重放2000/2000通过：连续下界最小8.000918852e-7m，真实终点gap最小8.009188518e-7m，关节位置误差最大1.242e-15m，刚体旋转奇异值误差8.882e-16，盒界无违反，米制预算最差-7.447e-14m。原单位手工KKT驻点残差最大5.592e-10、互补9.892e-11。**真实有限位姿目标增加0步**，无全部平移/关节角<1e-8的停滞步；不等于物理能量或闭环稳定性。与相同anchor/target上的旧两遍截断逐步比较，目标总和1.1819973对2.7629136（降低57.22%）；3步略差，最大仅1.837e-12 kg·m²。第26帧outer1位姿目标0.04160448→0.02994712，旧两遍同输入为0.04652121；连续下界0.199616mm。接受器始终在固定方向中截断，并未求自由关节角/完整SE(3) OCP。

**最终计时。** Ryzen9 7945HX，现有CPU库，OPENBLAS_NUM_THREADS=1，冷启动、未锁频。位姿重放每次IPM迭代中位16、最多23；solve中位470.2微秒、p95 704.1微秒（该重放含主机其他工作影响）。另对5个实际位姿包络各5×100次独立重复，solve中位345.9–720.5微秒，约束填充/写入87.9–108.0微秒、目标矩阵写入20.2–24.9微秒；仅solve可折算20outer约6.9–14.4ms，不能宣称实时性能已达标。不含方向、包络、目标构建、FK及检测，也不是GPU计时。离线Python完整重放33.47s不能换算生产GPU速度。

**独立验证与产物。** 两组各16个困难段×257采样点，独立4×4齐次变换重建FK，路径全部高于保守界；位姿组位置误差最大2.644e-15m。采样为交叉核对，连续性依据原曲率界。脚本均在ignored build/riccati-dat：hpipm_local.py、replay_hpipm.py、check_hpipm_pose.py、benchmark_hpipm_pose.py、verify_hpipm.py；数据为hpipm-local-check.json、hpipm-local-replay.json/npz、hpipm-pose-replay.json/npz、hpipm-pose-check.json、hpipm-pose-timing.json、hpipm-independent-check.json。ruff format与compileall核验完成。没有采用ABD、没有树版Python/GPU或闭环验证，生产源文件未改，G1-DROP-01仍open。

### 2026-10-19 用户明确离散 OCP / MDP 抽象

用户要求按沿关节树的阶段决策理解：决策为关节角或 SE(3)，代价为目标位姿误差，约束为点接触及关节关系；关节坐标通过 FK 隐含满足关节约束。本轮只澄清数学表述，不改实验、生产或已有数学参考。

- [x] 将阶段解释为空间关节层级；状态为父/本体位姿，控制为边上的关节角，转移为 FK。根位姿可独立优化，不固定浮动根。
- [x] 给出局部接触下的树 Bellman 递推和向下策略恢复，区分精确动态规划与二次值函数的 Riccati 特例。
- [x] 保留 DAT 整条接受路径安全要求：仅终点位姿约束不够；若安全证书依赖祖先路径信息，须将充分信息并入状态。跨分支相对接触不能直接作为单体局部限制。

结论：用户的 OCP 抽象成立，之前比例凸化只是其中一种受限参数化，不应替代原始问题。只有关节角而没有父体位姿不能表达世界坐标接触的 Markov 状态；以 SE(3) 为状态、关节角为控制即可。树结构局部问题可精确写为 V_i(X_i)=ell_i(X_i)+I_Ci(X_i)+sum_children min_qj V_j(X_i T_j(q_j))。该递推本身并不保证每个 min 有廉价闭式解；未知活动接触和有限旋转使值函数不一定是单个二次型。核对 MIT Underactuated Robotics 的离散 Bellman/LQR 讲义 https://underactuated.mit.edu/dp.html。没有新运行或性能结论，G1-DROP-01继续open。

### 2026-10-18 解析框架抽象与文献核查

用户要求“把这一套抽象成一个数学问题，看能套入什么解析框架”。本轮只做数学抽象、框架适用性核查和必要的代数验证，不修改当前实验或生产算法。

- [x] 区分原始关节流形/连续碰撞问题、当前接受比例凸内近似、可选目标函数；保留零运动与已闭合安全anchor前提。
- [x] 核对QCQP/SOCP、Riccati/树动态规划、显式参数优化、可分离资源分配等框架的解析边界，不把求解器名称当一次sweep证明。
- [x] 给出最值得继续的结构化消元方向及明确未解决的消息表示/接触耦合条件。

依据为convex-tree-dat-experiment.md、dual-state-dat.md、robot-articulation.md，以及用户提供的constrainedABA作者论文。G1-DROP-01继续open。

结论及推导保存在 `../math/joint-compatible-dat-frameworks.md`。当前问题是固定关节兼容运动基上的凸 QCQP 可行性；添加凸二次进展目标后仍可转 SOCP，但通用解法不是一次解析 sweep。对角曲率可用区间割线上界得到含零点的安全多面体，继而用 Fourier–Motzkin/树可行集消元和反向恢复，不需收敛迭代。关键是向上传条件可行范围而非独立最大 alpha：alpha_down≤alpha_lift 允许 (1,1)，但包含零点的独立安全盒会强制 u_down=0。

尚未解决的是消息大小：每次 p 个下界与 q 个上界可能生成 p*q 条约束，祖先关联和跨分支接触扩大边界维数；未证明 ABA 级复杂度，也未测试多面体额外保守性。论文 constrainedABA 的近端迭代、显式参数 QP 的固定矩阵条件和图消元边界均已核对。10000 个随机标量代数样本通过割线上界恒等式及上下界成对消元/恢复检查；只是公式交叉核验，不是 G1、新 solver 或 GPU 实验。生产和既有实验代码均未修改。

### 2026-10-18 方法本质解释与交互示意

用户要求说明新方法本质、解决的问题并可视化。仅解释当前独立实验，不修改生产或算法合同。

- [x] 核对convex.py与实验合同：动力学仍maximal；一次树响应确定固定运动基，根/关节接受比例构成凸二次安全内近似，固定两遍解析预算截断，FK保持关节。
- [x] 制作双连杆原理示意和二维接受比例安全域，明确不是G1实测视频、不是旧生产DAT逐位复现。示意旧方法采用逐刚体质心/角度插值及保守独立截断，新方法使用同合同的两遍预算公式。
- [x] 静态HTML/JS检查及无浏览器DOM桩单元检查通过，覆盖进度、四种阶段、手动比例、恢复状态与320/360/736宽度的有限坐标；数值显示示意终态旧方法关节点分离42cm，新方法为零，二者离地均正。该放大量只用于机制解释。
- [ ] 浏览器视觉预览未完成：cua拒绝file协议，未通过HTTP或另一浏览器绕过限制；未声称截图布局验收通过。

可视化片段位于线程可视化目录joint-compatible-dat.html；本地验证脚本build/riccati-dat/check_visualization.js。解释必须保留边界：比例空间凸，不是全部有限姿态凸；不保证最近点/物理能量；完整组合sweep融合、一般接触及闭环尚未验证。G1-DROP-01状态不变。

### 2026-10-18 当前任务：凸运动范围、固定次数树/DAT传播

用户要求“你解决一下”：逐接触truncation形成凸范围，保留100%截断回到旧安全状态；禁止上一版nested求解，目标为ABA类似的固定次数组合sweep。继续使用数学算法开发技能，独立合同convex-tree-dat-experiment.md先行。

- [x] 推导有限旋转的凸二次安全内近似，证明零运动和固定两次传播的安全性；仅精确算术，不冒充FP32舍入证书。
- [x] 独立实现；无QP、接触响应矩阵、迭代恢复或共同alpha兜底。
- [x] 数学核验、G1保存提议重放、保守程度及关联数量核验；GPU只测截断小核，完整GPU访存/驻留仍未测。
- [ ] 完整生产接入及闭环尚未授权/验证；不得宣称整体问题解决，G1-DROP-01保持open。

拟测路径为一次无接触树响应确定运动方向、固定两次DAT归约、一次FK。它满足无嵌套求解，但并非整个流程严格一对ABA扫描，祖先接触关联成本需明确报告。生产文件不动。

**实际实现。** `build/riccati-dat/convex.py` 从旧闭合anchor构建一次质量/惯量目标，调用一次TreeProjection.solve确定根平移/旋转及关节角提议。每个运动只乘自己的接受量，既不更改trial，也不把截断误差当物理反力。采用同步关节插值+FK路径，所有路径位置保持关节及刚体形状。全部64个支撑点参与，31个接受变量，实际非零拓扑关联485个、每点最多12个。原型为了核验仍存64×31稠密系数；没有声称485-entry紧凑GPU布局已实现。拓扑预处理是离线CPU准备，生产GPU准备未接入。

**线性界失败及修正。** 首先将有限旋转二阶余项线性化成对接受量的一次惩罚，20ms全outer虽2000次安全，但末态根z=.185680m，对应trial=.0797693m，整体关节接受比例中位仅.02122，明显过度保守。没有把“安全”当验收完成。最终保留可分离二次余项：g+sum(l*alpha-kappa*alpha²/2)>=0，为凸内近似。将每项拆成单调开启收益p与单调闭合代价m，使用解析二次正根分配预算，固定两遍，从零启动。无QP、active-set迭代、线搜索或见证补救。旋转曲率仅用于几何安全界，不是零力接触Hessian/刚度，不写PCG。

**同余量重放。** 下表使用真实gap减0.8微米作为截断预算，保持与前一参考相同余量。最终版本使用quadratic bounds，所有目标仍是旧GPU仿真保存值；新anchor不反馈重算动力学，不能宣称完整跌落已解决。

| 输入 | 接受步数 | 最小连续计算下界(m) | 最大关节点距离(m) | 中位关节接受比例 |
|---|---:|---:|---:|---:|
| 1ms，每帧最后outer | 2000/2000 | 1.0110464e-6 | 1.7439e-15 | 1.000 |
| 5ms，每帧最后outer | 400/400 | 4.4193131e-5 | 8.2304e-16 | .938 |
| 10ms，每帧最后outer | 200/200 | 3.9657068e-5 | 6.5813e-16 | 1.000 |
| 20ms，每帧最后outer | 100/100 | 1.6397969e-4 | 4.5523e-16 | .900 |
| 20ms，每帧全部20 outer | 2000/2000 | 8.0135421e-7 | 9.9168e-16 | 1.000 |

每组源序列均为2s。20ms全outer的端点最小gap=.801943微米；77.15%的运动分量完整接受，无全部body平移及关节角均低于1e-8的停滞步；末态根z=.0797706252m，对应trial=.0797692612m。旧失败第26帧outer1通过，连续下界1.06369mm，端点gap3.33485mm。两种接受器到该目标时的anchor已不同，因此不是完全同输入单步对照。形状奇异值误差<1.12e-15；源FP32关节框架导致的轴角残差约7.35e-8rad未掩盖。

**目标/能量边界。** 固定截断不是最近点投影：20ms全outer有121/2000步质量/惯量目标增加（绝对阈值1e-12），最大增加.0472390 kg·m²，发生在第20帧outer5；第26帧outer1由.0416045增到.0465212。没有加线搜索或共同缩放隐藏这一点。该目标不是物理能量；完整速度/惯性/AL反馈未重算，不能宣称没有能量注入或长期稳定。最大单次body平移.092885m、关节角.488917rad均记录在原始JSON。

**独立核验。** `check_convex.py` 在60组随机树姿态/有限运动、初始最小gap约1e-7至1e-1m上检查解析导数、曲率界和随机截断：最大方向导数差3.18e-10；30720个点/路径参数无下界违反；两次截断单调性、零运动逐位返回、负gap拒绝、开启量解锁闭合量测试通过。`verify_convex.py` 不调用接受器FK，使用独立4×4齐次变换重建各组13–17段最紧/最大运动/最大目标增加路径，每段257点；最小真实采样gap不低于计算下界，FK位置差<2.73e-15m。采样只作交叉验证，连续安全来自二阶界，不冒充定向舍入证书。

**GPU局部原型。** `convex_kernel.py` 仅实现已生成系数上的固定两遍截断：TileLang、每world一个128线程block、64×32填充系数、block内共享alpha，无跨block同步，输入系数只加载一次后在寄存器复用；编译布局/驻留尚未优化。21个实际包络与CPU FP64比较，FP64最大alpha差1.11e-16、FP32差1.27e-7，原始FP64预算检查通过；不等于整个FP32接受器已获得严格舍入安全。RTX4060 Laptop，预热后graph中100次调用、10轮host同步计时：FP32 W1/8/21总batch每调用中位13.87/10.81/10.80微秒；FP64为71.36/76.21/71.50微秒。包含graph调度间隙、未锁频，W1/W8不能用于精确伸缩结论。**不含树分解/回代、系数生成、FK、接触检测，不是完整接受器或每帧耗时。** 完整GPU寄存器/shared/L2、稀疏布局、与生产融合均未测。

**状态与产物。** 数学构造和有限转动几何重放通过；用户希望的整个过程严格一对组合sweep/生产融合尚未完成，不能以固定两遍DAT冒充完整ABA成本。一般VT/EE、移动双边接触、软刚耦合及候选覆盖未实现；不得把静态地面结果推广成通用DAT完成。生产源文件本轮未改，G1-DROP-01保持open。产物：convex-check.json、*-convex-margin.{json,npz}、convex-independent-check.json、convex-kernel-float{32,64}-check.json。运行命令为check_convex.py、replay_convex.py --name tight{1,5,10,20} --frames 2000、replay_convex.py --all-outers、verify_convex.py、check_convex_kernel.py --dtype float{32,64}；ruff format和compileall通过。

2026-10-16 用户在撤销 ABD 与在线 Morton/LBVH 后提出六项任务。保留当前撤回以及其他既有优化，不提交未经实测的性能结论。采用数学算法开发流程，生产修改先更新对应契约；OBB 只作为独立实验。

## 用户要求与验收

- [x] 核对双夹爪夹取的异常布边动作是否仍存在；用完整轨迹和对应视角，不以 runner 成功代替视觉验收。
- [x] 解释当前 complementarity 的实现和保障边界，核对实际法向、摩擦、AL 与 DAT。
- [ ] 清理剩余 CUDA 专属代码；优先 TileLang 原生接口，检查原子/向量访问与定向舍入语义、生成代码和性能；不可静默去掉 DAT 保守性或 GPU graph 控制。
- [x] 允许 URDF 中无 collision 几何但有合法惯量的运动 link；加入自碰撞及刚体 DAT 开关，验证保存/加载、空几何与混合几何、GPU graph。
- [ ] 核对 G1 运动效率并与 MJWarp 比较；同物理模型/步长/驱动条件，分别测单 world 与批量，高速关节误差、力/力矩精度，说明接触模型差异。已测数据见下，但后续渲染核查发现固定链接合并惯量不等价，严格同模型对照未完成。
- [ ] 独立 OBB 实验，阅读用户提供 DOBB-BVH 论文，测候选、正确性、构建/更新/查询/总成本以及局部性；不直接采纳光线追踪的速度结论。

相关契约：runtime-search、robot-articulation、multi-rigid-body-proposal、contact-storage、motosim-scenes、dual-state-local-pcg、dynamic-radius-dual-local-pcg-experiment。对应 math 文档是公式依据，不由诊断结果改写。

初始证据：BodyModel.validate 和 load_urdf 拒绝无表面动态 link；已有 ContactSettings.self_contact 是整个 mesh 接触总开关，不能冒充按机器人关闭内部碰撞。已有 contact_identity.cuh 包含 uint64 CAS 与 float4 PTX 访问；其余定向舍入、warp 操作和 CUDA graph 控制分布于 Python 设备代码及运行时。

参考：
- DOBB-BVH: https://arxiv.org/html/2506.22849v1
- MJWarp: https://github.com/google-deepmind/mujoco_warp
- 本机已有 mujoco/mujoco_warp/warp，以及 Unitree G1 URDF 与 Menagerie MJCF，可做本机对照。

所有测试产物放在 build/robot-contact-followup/，不覆盖保留视频。

## 进展与证据

- 双夹爪当前 408 帧完整跑通。`gripper/edge-check.json`：第180帧 44–55–66 转角174.097°，54–65–76 转角174.247°，尖折仍在；5–6–7 的316→317帧仅2.079→2.582°，旧37°突跳本次未复现。完整新视频与曲线保存在任务产物中，不覆盖旧视频。视觉审阅尚未全部结束。
- 无几何刚体：GPU graph 10步自由落体 z=0.9625328m，解析半隐式参考0.96253125m；两world、URDF空碰撞关节、保存加载及过滤表检查通过 `tests/robot/check_collision_options.py`。空几何不能使用融合surface更新的非空维度假设，改用已有body状态核；正常非空路径不变。G1 URDF固定关节的零axis被正确忽略（固定关节不使用运动轴）。
- `load_urdf(self_collision=False)` 经 `RobotModel.to_model` 写出实例内部排除对，复用现有过滤机制；`ContactSettings.rigid_dat=False` 关闭涉及刚体的DAT约束，软体之间与软体/平面不变。开关行为的独立几何测试待完成。
- TileLang原生IEEE舍入、位操作、128位全局读写已编译；404个AOT变体通过无编译器运行测试及几何/关节/材料独立oracle。Franka 2fold全1260帧与撤回LBVH后的基线位置/姿态/关节/接触数量逐位一致，汇总载荷差7.63e-6N。没有改变接触本构。
- G1相同29DOF URDF、固定基座、无碰撞、零重力、初速max约2rad/s、dt=1ms、20×10RF：100步后关节平移残差2.9895m，实际失稳。加诊断表面且禁用接触后结果相同，排除本次空几何支持导致。该问题未解决，不能宣称maximal高速可靠。继续更充分内解和独立关节力装配核对。

## 当前 complementarity 的实际边界

接触响应不是严格互补求解器。每次响应计算把法向试值截断为非负：
`fn = max(0, lambda_n + kn * eff)`；这里 `eff` 是当前冻结接触几何与
穿透修正对应的量，不可直接冒充真实非线性表面间隙。切向力投影到半径
`mu * fn` 的 Coulomb 圆盘，因此响应非拉力和摩擦圆盘约束由投影直接满足。
历史力、刚度与AL更新在固定outer预算内推进；没有在提交前检查真实间隙
乘法向力是否为零。因此有限迭代不保证 `g >= 0, lambda_n >= 0,
g * lambda_n = 0` 三者同时精确成立。DAT控制anchor几何接受，既不是
互补残差收敛证明，也不是关节约束收敛证明。关闭rigid_dat还会主动移除
涉及刚体的连续不穿透约束。核对来源：contact_slots.endpoint_response /
response_point、plane_store以及dat_accept；本轮不改变力学定义。

## G1 对照与力核对

同一LAFAN G1 29DOF URDF，固定基座，去除碰撞和关节限位/阻尼；后续核查发现
两个导入器的固定链接合并惯量不等价，不能把同URDF视为同物理模型。
零重力，初始速度为各关节 `speed*sin(i+1)`。两端相同步长1ms。
VertexLab使用174个maximal未知数、20×10RF；MJWarp使用29个广义速度。
CPU MuJoCo作独立参考，MJWarp慢速100步的坐标差约1.22e-7rad。

单次图计时（自动频率，仅局部基准，不是接触场景/稳态吞吐承诺）：

| 条件 | VertexLab ms/物理帧（整个batch） | MJWarp ms/物理帧（整个batch） |
|---|---:|---:|
| 1 world，20步，约2rad/s | 3.306 | 0.586 |
| 8 worlds，串行，20步 | 21.053 | 0.619 |
| 8 worlds，并发stream，20步 | 9.514 | 0.560 |

W1有诊断记录开销，W8没有；两边都无逐步主机驱动，但VertexLab为设备while图、
MJWarp为展开步数的图，不能把差距全部归因于坐标表示。并发只隐藏部分延迟；
当前BSR+PCG仍按独立world解算，不是MJWarp同一个kernel内的大批量调度。

20步慢速运行已产生最大15.35um关节平移误差，坐标对MuJoCo偏差0.01536rad。
100步慢速误差增至2.9895m；约20rad/s时100步平移误差407.53m，物理失败。
关闭RF和inner=80仍失败；给相同惯量补诊断表面并禁用碰撞，轨迹与空几何
完全相同，排除本轮空几何路径。未将“增加迭代可解决”写成结论。

29个G1关节在第20帧姿态、随机历史乘子与非零驱动下，GPU装配对独立FP64
残差/Jacobian：最大力误差0.0024529N，力矩0.00017723Nm，交叉块最大差
0.0017834。既有正反body排列BSR耦合oracle也通过。这只核对装配，不证明
失稳轨迹的真实关节反力可信。可复现脚本及输出：g1_force.py、g1-force/result.json；
场景对照工具为tests/performance/check_g1_mjwarp.py。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-1 | P1 | G1无接触慢速亦会失稳 | g1-slow、g1-surface、g1-no-rf、g1-inner80、g1-fast | 单独定位关节/惯性时间推进稳定性，未授权切换坐标或改物理定义 | open | |
| G1-2 | P1 | 巨大关节漂移仍返回error=0 | g1-fast/result.json | 增加明确的关节接受/失败契约后实现物理失效检测 | open | |

## OBB 首阶段实验

实现位于tests/performance/check_obb_candidates.py，只做独立GPU叶子筛选。
13个离散轴、8个角，加identity；每图元选105个候选中表面积最小的朝向。
不是论文的最大面积子节点启发式/26-DOP传播/硬件ray traversal完整移植。
读取真实GPU查询输入的Q、Delta、曲率包络、margin和retained slack；投影时
保留曲率与padding，所有对照通过独立FP64投影检查，没有错删重叠包络。

| Franka帧 / 类型 | 原AABB候选 | 重新收紧AABB | OBB保留 | 减少 |
|---|---:|---:|---:|---:|
| 30 / VT | 3202 | 3202 | 2333 | 27.14% |
| 30 / EE | 7784 | 7784 | 3219 | 58.65% |
| 300 / VT | 3502 | 3502 | 2045 | 41.60% |
| 300 / EE | 9568 | 9568 | 3510 | 63.32% |

GPU离线图重复测量，OBB准备约0.034–0.044ms，筛选0.0024–0.0041ms/种类；
两个类型合计约0.08ms。重新收紧AABB准备约0.0016ms/种类，朝向选择有明显成本。
额外OBB数据约264KiB（VT+EE，各包含旋转表）；未引入生产分支。
当前实验没有改变树遍历，所以不能报告BVH节点访问、查询加速或完整帧提速。
下一步是否移植完整DOBB层次应由端到端收益决定，而不是候选减少比例决定。
NCU尝试返回ERR_NVGPUCTRPERM，L2流量/硬件寄存器统计未测得；ncu-ee300.csv
保存错误。不使用受profiler干扰的时间覆盖正常计时结果。

## 使用与清理范围

```python
robot = load_urdf(path, self_collision=False)
model = robot.to_model()  # 无collision的运动link仍保留质量、惯量、关节
model.contact.rigid_dat = False  # 在创建Simulation之前设置；默认True
simulation = Simulation([model])
```

空几何与混合几何（空body在前/在后）、双world自由落体、URDF保存加载已测。
DAT开关通过soft-only、mixed pair与W1/W8 plane独立接受量测试。胶囊pair30帧
及graph/reset回归通过。原版Franka默认开关保持轨迹。

设备数值代码的CUDA定向舍入/位操作与float4 PTX已替换为TileLang原生接口。
仅后端保留目前TileLang 0.1.14缺失或上游有问题的四类适配：CAS、masked warp
OR、shared atomicOr、CUDA graph条件；64-bit CAS保留8行头文件aot/atomics.cuh。
common/runtime.cc仍是存储/stream/graph的CUDA后端。不能宣称仓库无CUDA。

最终验证：全部404个AOT变体构建通过，Ruff及diff whitespace检查通过。最终清理后再跑Franka1260帧，位置/姿态/关节状态/接触数仍逐位一致。相同refit运行所有者、旧/新设备库同进程AB/BA/AB三组完整轨迹计时：旧均值8.123292，新8.228394 ms/帧，变化+1.29%。这是当前可复现的小幅退步，不能宣称零性能代价；测量无其他GPU任务，自动频率，原始数据runtime-timing.json。调用列表一致=True，未增加运行阶段。

## 2026-10-16 追问：间隙残力、graph 后端、G1 视频、论文范围

用户要求按 2/3/5/6 回答并继续清理可等价替换的 CUDA 调用。

- [x] 核对超过接触半径后的力更新，不改物理定义。
- [x] 检查当前安装的 TVM/TileLang graph 和剩余 intrinsic 能力。
- [ ] 完全移除 graph/CUDA 专属后端：当前上游缺少等价接口，未完成，不以转移源码位置冒充完成。
- [x] 输出 G1 低速/高速完整 100 步录像；只用已记录独立刚体姿态。
- [x] 明确 OBB 已测叶子筛选与论文完整层次树的区别。

### 正间隙仍有残力

`contact_slots.py` 的历史更新与响应均使用
`depth = rho - dot(n, x)`，`depth < 0` 时 `eff = depth`，
所以冻结接触几何的正间隙 `g = -depth` 对应
`fn = max(0, oldn - kn*g)`。投影消除拉力，但不立刻清除全部正间隙残力；
当 `oldn > kn*g` 时仍有排斥力，摩擦限额 `mu*fn` 也仍非零。
此处不是用吸力缩短距离，也不是严格互补条件的即时实现。
真实曲面距离与冻结几何间隙可能不同，不能用此公式宣称提交后的真实互补已满足。

### CUDA 清理审计结果

核对本机 TileLang 0.1.14 随带 TVM 源码，并查询实际加载的 FFI 注册表：
`runtime.Device_StreamCreate`、`runtime.Device_StreamSync`、
`vm.builtin.cuda_graph.run_or_capture` 均存在。

| 剩余项 | 上游实情 | 本轮处理 |
|---|---|---|
| graph 捕获/回放、条件 WHILE/IF | TVM `src/runtime/vm/cuda/cuda_graph_builtin.cc` 的入口需要 Relax VirtualMachine/closure；捕获前自动执行 warmup。没有条件句柄创建/子图捕获接口，内部本身仍调用 CUDA Graph | 保留现有 GPU 条件图；未迁入 VM，也未新增一个调用 CUDA 的 C++ 壳。上一轮不能声称 graph 已迁移到 TVM |
| shared atomic OR | TileLang `src/tl_templates/cuda/atomic.h:975` 的原生 AtomicOr 对 int32/uint32 的 relaxed 等分支硬编码 global PTX，不能直接作用于 shared；seq_cst 分支虽走 atomic_ref，却加强内存序，不能当作同成本替换 | 保留 shared workaround |
| CAS | 本机 TileLang language/TVM TIR Python 未提供对应的原生 CAS 接口 | 保留单条设备 CAS，uint64 薄包装仍在 |
| masked warp OR | 原生 warp_reduce_bitor 不接受参与线程 mask；DAT 当前按 match_any 得到子组掩码 | 保留 masked reduce，不能改成全 warp |
| 填充/带 pitch 复制、设备全局同步 | TVM 原生张量复制与流同步并不等价于现有 pitched memset/copy 和 device-wide sync | 未以逐行调用、额外 kernel 或单流同步冒充等价清理 |

本轮没有修改求解器/接触生产路径，没有性能变化可宣称。清理工作仍有明确上游接口缺口。

### G1 视频及新发现

复现脚本 `scripts/render_g1_comparison.py`，输出：
`g1-slow/comparison.mp4`、`g1-fast/comparison.mp4`。
每段101帧（初始帧+100步），dt=1ms，30fps，33.3倍慢放，固定镜头。
左侧直接使用 `vertex.npz/poses`；右侧使用已存 MuJoCo CPU 参考关节坐标。
原URDF visual网格仅为离线渲染简化，不反向参与物理，也不以FK覆盖左侧关节漂移。

渲染核查发现固定链接合并后的惯量不等价；此前只检查质量相同是不充分的。
初始 COM 对照的最大差为0.032921884m（右腕）；torso、左腕、右腕存在差异。
按世界坐标比较完整惯量张量，最大分量差分别约
0.001238289、0.000211948、0.000269415 kg m²。
初始COM速度也是由MuJoCo COM Jacobian映射，因此不能再宣称两端初始刚体状态完全物理等价。
已在 `check_g1_mjwarp.model_inputs` 加入COM和完整惯量检查，当前模型会在计时前
明确拒绝；不再生成错误的“严格同模型”性能/精度结论。
参考渲染用link坐标变换而不是不相同的合并COM，避免把导入差异画成额外网格偏移。
已有耗时保留为原始测量，但同模型比较资格撤回；Vertex自身关节平移残差与散开仍是独立成立的失败证据。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-3 | P1 | 同URDF的两个固定链接惯量合并结果不一致，原同模型对照声明不成立 | 已关闭参考端固定link融合；独立汇总质量/质心/惯量与初速检查通过；g1-fixed-slow/fast重跑完成 | 保持已验证等价输入和独立精度参考 | done | y |

Ruff检查通过；ffprobe确认完整101帧。已目视审阅初始/中段/末段，
失稳不是FK或镜头缩放造成。运行同模型校验预期拒绝了不等价输入。

### DOBB-BVH

已阅读 https://arxiv.org/html/2506.22849v1 的方法与实现章节。
论文对已有wide BVH做转换：同一父节点下子节点共用离散旋转、26-DOP代理
自底向上合并、7位旋转编码，并按面积启发式决定保留OBB或AABB。
当前实验是叶子105种朝向枚举+筛选，不包含上述完整层次转换与遍历。
密集VT 3502→2045、EE 9568→3510证明候选缩减，不证明完整树总耗时收益。

## 2026-10-16 修复已确认问题

用户授权“先把能解决的解决了”。延续数学算法开发流程，先修对照输入、再定位生产关节失稳；只对已证明原因修改，不增大迭代预算或改变坐标路线掩盖失败。

- [x] 修复G1等价参考输入并验证全惯量和初始速度。
- [ ] 定位并修复已复现的关节散开，重跑低速/高速及既有场景。
- [ ] 核对剩余CUDA调用，仅在等价接口存在时替换；不降低GPU控制能力。

独立检查：在MuJoCo URDF扩展中设置compiler fusestatic=false，按原URDF的固定连接组汇总各body质量、世界质心及平行轴惯量。全部组的质心与Vertex加载器相符（1e-7m内）；原默认fusion对torso和两腕的结果不同。参考保留固定body不增加关节自由度，采用未融合参考直接模拟，不覆写惯量或增加阻尼。

### 已完成：参考输入与精度口径修复

`check_g1_mjwarp.py` 生成的URDF显式关闭MuJoCo fixed-link fusion。
按原固定连接组汇总质量、世界质心、旋转后的惯量及平行轴项，逐体断言等价。
初始线速度在同一合并质心计算；另外用独立JointModel Jacobian检查
`J*v=0`以及自由关节速度等于参考初速。2rad/s及20rad/s均通过。
G1-3的输入不等价已在对照工具中解决；没有修改生产URDF加载器的正确合并算法。

默认Euler不能当高速精度真值：同一无外力模型0.1s后，1ms Euler动能为初始的
1.373581倍，关节坐标对10us RK4最大差4.818081rad；1ms RK4误差0.001219rad，
100us RK4误差7.55e-8rad。因此基准现在独立输出10倍细分RK4精度参考，
MJWarp仍以原Euler和1ms步长计时，另外核对其与同积分器CPU的差异。
没有把CPU参考计算放入生产图，也没有用参考状态覆盖Vertex轨迹。

### 已完成：G1测试配置中的跨帧发散

相同模型、dt=1ms、20×10RF、100步，单因素诊断：

| k | warmstart | 全程最大平移约束误差 m |
|---|---:|---:|
| 1e5 | 0.95 | 4.646168 |
| 1e5 | 0 | 1.16322e-5 |
| 1e6 | 0.95 | 1.48453e-5 |
| 1e7 | 0.95 | 2.38419e-7 |
| 1e8 | 0.95 | 2.38419e-7 |

这不是只凭试参下结论。初态完整BSR对独立FP64装配的相对差1.21e-7，
最小特征值119.23，交叉块与正定性正确。对线性化约束计算
`S=J*(M/h²)^(-1)*Jᵀ`，145个非零模态，最小特征值2.57518e-8。
每outer精确内解时，一个模态经过N轮后的剩余因子
`a=(1+k*s)^(-N)`。结合位置差分速度和跨帧warmstart w，其误差递推为
`e[t]=a*((2+w)*e[t-1]-(1+2*w)*e[t-2]+w*e[t-3])`。
因此即使内解精确，有限轮AL加跨帧乘子也可能不稳定。

| k | 最大剩余因子 a | 最大跨帧增长倍率 | 不稳定模态数 |
|---|---:|---:|---:|
| 1e5 | 0.949863 | 1.135062 | 9 |
| 1e6 | 0.601387 | 1.043198 | 1 |
| 1e7 | 0.010226 | 0.235074 | 0 |

1e6短录像看起来稳定但线性化仍有增长模态，未选为默认。
G1工具默认k改为1e7，保留0.95 warmstart和20×10RF；仅改变明确的基准数值配置，
未改JointModel通用默认值、物理惯量、关节力律、GPU阶段或迭代预算。
这解决已测G1配置的散架，不构成任意模型/预算都稳定的通用AL算法修复。

### 修复后结果与未解决项

| 条件，0.1s物理时间 | 全程最大平移约束误差 | 末帧关节坐标对细分RK4最大差 | Vertex ms/步 | MJWarp ms/步 |
|---|---:|---:|---:|---:|
| 初速2rad/s，dt1ms，k1e7 | 2.384e-7m | 0.003935rad | 3.198 | 0.831 |
| 初速20rad/s，dt1ms，k1e7 | 1.937e-7m | 2.443945rad | 2.934 | 0.813 |
| 初速20rad/s，dt0.1ms，k1e9，1000步（诊断） | 2.384e-7m | 0.852993rad | 2.535 | 0.938 |

计时均是单次自动频率图计时，不能把差值当作性能优化结果；W1含设备记录。
最后一行增加物理步数、改变dt/k，仅诊断精度，不作为“同成本修复”。
高速k1e7把inner从10增至80后，对旧Euler参考误差4.0188→4.0197rad，
且耗时增至15.26ms；没有采用此预算变更。高速运动精度仍未解决，不归罪于
接触（本场景没有接触），也不能因约束连接残差小而判定动力学已正确。

更新视频在 `g1-fixed-slow/comparison.mp4` 与 `g1-fixed-fast/comparison.mp4`；
右侧现为细分RK4参考，质量、质心、惯量、初始速度已验证。
保留旧视频以便对照，不覆写保留的正式results目录。

- [x] 修复G1等价参考输入并验证全惯量和初始速度。
- [x] 修复已测G1基准配置的散架；低速/高速100步均验证，不增加预算。
- [ ] 通用默认AL稳定性、高速动力学误差和关节残差失败门仍未解决。
- [x] 剩余CUDA等价接口审计完成；当前版本没有新的可直接等价替换项，生产后端本轮未改。

## 2026-10-16 TVM runtime封装

用户明确“用tvm隐藏也行”，授权扩展现有TVM FFI runtime。
- [x] 原生对象管理graph捕获/实例化/回放/销毁和异常生命周期。
- [x] 条件图、填充/复制、设备查询/同步及profiler接口移入原生后端，移除Python cuda-bindings依赖。
- [x] 验证原生存储、跨流、条件循环、错误锁存、多world与Franka轨迹。
只改主机接口所有权，不改GPU内核、预算或阶段顺序。

### TVM封装完成与验证

- `common/runtime.cc` 作为离线构建的TVM FFI扩展，持有graph原生资源。
  返回的TVM Function闭包拥有RAII graph；Python不再负责裸graph/executable销毁。
  begin/end/abort/launch与条件句柄/子图接口保持原捕获顺序。
- pitched memcpy、32位填充/清零、设备属性、设备同步、显存查询及profiler也经TVM FFI。
  1行的带stride FP64视图仍按contiguous处理，避免错误进入32位pitched填充分支。
- Python运行源、测试、示例和脚本已无cuda-bindings导入/调用，pyproject删除直接依赖。
  CMake显式使用CUDA13工具包，静态链接cudart且隐藏静态符号，保留系统driver依赖；
  运行不依赖本机编译器，也没有新增现场JIT。设备intrinsic仍属于AOT编译后端。
- 原有契约及README改为唯一TVM FFI主机路径，未保留旧Python CUDA后备分支。

验证：
1. `cmake --build build/cmake --target runtime_support`成功，manifest同步更新。
2. `check_native_runtime.py`在禁止torch/tilelang/tvm编译器/cuda Python导入与DLPack下通过。
   覆盖原生张量/alias、pitched复制填充、跨流、graph回放、reset、多world；新增
   未捕获graph拒绝回放、条件子图Python异常回滚、CUDA捕获失效后退出及重新捕获。
3. `check_device_run.py --franka .../runtime-franka.json`通过GPU时钟、连续发射、
   容量失败锁存、reset、嵌套outer、跨流、多world/子步及420帧双侧抓取保持。
4. `check_precompiled_library.py build/native/artifacts`通过404个产物的覆盖和独立oracle，
   compiler_imports=0、subprocesses=0。
5. `check_precompiled_simulation.py ... --grids 15 --worlds 2 --group-size 1`通过；
   测试初始化已移到禁止框架导入之后，避免TVM FFI在测试封锁之前探测可选Torch。
6. 完整Franka 2fold 1260帧成功，保存在tvm-runtime-franka。
   与franka-final相比，positions/poses/controls/joint_states/joint_errors/body_contacts/
   plane_load逐位一致；body_loads/body_forces汇总最大差7.6293945e-6N。
   汇总使用原子归约，不把这两个数组宣称逐位一致。原GPU调用清单完全一致，
   没有增加GPU阶段；本轮未重新给出性能提升或零耗时变化承诺。
7. Ruff及git diff --check通过。

- [x] 原生对象管理graph捕获/实例化/回放/销毁和异常生命周期。
- [x] 条件图、填充/复制、设备查询/同步及profiler接口移入原生后端，移除Python cuda-bindings依赖。
- [x] 验证原生存储、跨流、条件循环、错误锁存、多world与Franka轨迹。

这里完成的是用户本轮明确允许的TVM封装，底层仍使用CUDA；不再把上游没有
现成包装当作此目标不能实现的理由。没有修改上轮G1物理算法或OBB实验范围。

## 2026-10-16 优先复用 tilelang.contrib

用户要求“尽量走tilelang.contrib”。范围为已有上游能力的直接复用，保持现有
GPU条件循环、物理计算和离线编译边界；不引入CPU循环或新的运行时编译依赖。
依据契约：precompiled-simulation-library.md；本轮不改数学定义。

- [x] 检查已安装0.1.14的contrib接口：cc/nvcc/nvrtc/hipcc/rocm及工具辅助，
  没有graph捕获或条件节点接口。nvcc.have_cudagraph仅检查工具包版本。
- [x] 原生后端构建复用contrib共享库编译与工具包库目录查询，移除CMake直接编译命令。
- [x] 验证构建、增量构建及禁止编译器/框架导入时的运行回归。

实现：build_runtime.py替代仅写manifest的native_manifest.py，使用
`tilelang.contrib.cc.create_shared/get_cplus_compiler`和
`tilelang.contrib.nvcc.get_cuda_library_dirs`。CMake保留原编译器、CUDA13
版本/头文件发现与依赖关系，传入同一工具包根；构建输出和manifest原子发布。
保持-O2、C++17、静态cudart及隐藏静态符号设置；不改runtime.cc、运行接口、
设备kernel或graph阶段。AOT指纹直接从contrib.cc获取C++编译器。

验证产物位于build/robot-contact-followup/contrib-*：
- configure/build成功；第二次runtime_support构建为“no work to do”。
- readelf确认只保留系统driver、TVM FFI及标准运行库依赖，无动态cudart新增依赖。
- check_native_runtime.py通过，禁止Torch/TileLang/TVM编译器/cuda Python导入
  和DLPack；包含别名、pitched填充/复制、graph异常退出/重捕获与并行world。
- check_device_run.py通过设备时钟、失败锁存、嵌套outer、跨流、多world和
  GPU控制器；Franka完成420帧，error=0、抓取断言通过。
- Ruff、格式检查和git diff --check通过。

本轮只复用构建工具，不声称contrib提供graph管理，也不声称移除了底层CUDA
或带来性能提升；GPU程序未改，未重复跑完整1260帧timing。

## 2026-10-16 清理可直接替换的runtime接口

用户要求“先把能清理的清理，做不到的等我决定”。本轮依据
precompiled-simulation-library.md，仅直接复用现有TVM能力和去除必装诊断依赖，
不修改数学、GPU阶段、原子语义、内存布局或同步范围。

- [x] 常用设备属性直接走TVM；原生后端只补TVM缺失的三项驻留资源属性。
- [x] 显存查询改用TVM，删除自维护cudaMemGetInfo接口。
- [x] NVTX改为可选profiling依赖，验证缺少包元数据时模拟仍可运行。
- [x] 构建并验证属性一致、原生存储/graph/跨流回归和设备控制抓取。

待用户决定的边界：填充/带pitch复制换kernel、CAS/shared OR/子组归约替换、
graph条件控制和PCG驻留调度。当前TVM流同步只同步指定流，不能直接替代
全设备同步；TVM FFI 0.1.12 Python无as_strided/data_ptr入口，现有薄绑定
已经直接使用TVM C++，不是可删除的重复实现。profiler采集开关无已核对的
等价TVM接口，保留在现有后端，不增加新的诊断库或平台分支。

完成：删除vertex.memory_info和旧vertex.device_properties导出。常用属性及
显存查询通过runtime.GetDeviceAttr；vertex.device_residency只查询每SM线程数、
每SM共享内存和单block可选共享内存上限，不改变PCG资源判断。
pyproject不再强制nvidia-nvtx，profiling extra提供原NVTX标记；缺包时trace
不调用标记库，安装时标记功能正常。

证据均位于build/robot-contact-followup/runtime-cleanup-*：
- build成功。before/after JSON的8项设备属性与总显存一致；空闲显存即时查询，
  不缓存且不要求不同进程运行时相等。
- check_native_runtime.py通过，测试中模拟PackageNotFoundError并保持NVTX未加载，
  完成存储/别名、捕获异常恢复、跨流、reset及并行world回归。
  同时禁止Torch、编译器、CUDA Python bindings和DLPack。
- 独立进程验证已安装NVTX时可正常写标记；检查依赖清单中NVIDIA包只在可选项。
- check_device_run.py通过设备控制、嵌套循环、多world、跨流及420帧Franka抓取，
  completed=420、error=0、passed=true。
- Ruff与git diff --check通过。无数值kernel、预算或执行阶段改动，未声称完整
  跨平台已实现，未把其余需要取舍的接口替换为新算法。

## 2026-10-16 用户选择接口清理方案

用户“都听你的”接受表中推荐：1B预编译TileLang存储操作（性能通过再替换）、
2A保留CAS、3B修复/使用正确的TileLang shared原子接口、4A保留warp合并、
5B按完整流依赖改用TVM同步、6A保留动态graph、7A保留PCG驻留、8A保留profiler。
依照precompiled-simulation-library.md，物理定义和迭代预算不变。

- [x] 存储操作独立正确性与性能比较，通过后删除对应原生实现。
- [x] shared OR生成代码/并发正确性/装配性能验证，通过后删除外部调用。
- [x] 审核每个全设备等待调用，使用已有fork/join与最后发射流完成TVM等待。
- [x] 原生运行、多world/跨流、Franka抓取及稀疏/密集性能验收。
基线原生产产物及相关源文件保存在build/robot-contact-followup/portability。


完成实现：
- common/storage_kernels.py 提供11种dtype的有限预编译变体；维度、步长和
  填充值为运行参数。连续填充单独使用线性索引，避免每元素动态除法；跨步
  填充/复制一次launch覆盖整个二维view，不写padding，不分配临时设备存储。
  连续复制仍用TVM；高维非连续view沿用既有降维分派，未改动该接口语义。
- 删除runtime.cc的tensor_fill、tensor_copy_pitched、CUresult错误处理和
  cuda.h依赖，构建不再显式链接-lcuda。TVM FFI薄层仍包含已批准保留的graph、
  驻留属性、诊断同步/profiler等后端功能，不声称完全移除了CUDA。
- assembly/bsr及mpm_bsr的shared位图更新改为T.atomic_or。TileLang0.1.14的
  AtomicOr模板错误地对shared地址发出global指令；AOT CUDA postproc局部修正
  地址空间分派，不改安装包。relaxed shared仍生成ATOMS.OR，原block屏障保留。
  编译参数中版本标记使模板修正使缓存失效。CAS/warp OR/条件graph/PCG不变。
- Simulation批流已经join回调用流；step、capture等待调用流。DeviceRun.result
  等待previous_stream；连续跨流launch仍保留wait_stream。MPM捕获同样仅等待
  已完成子流join的调用流。显式诊断gpu.synchronize仍保持全设备语义。

验证产物均在build/robot-contact-followup/portability：
- full-build.log：426个变体完成（原404+存储22）；runtime-build.log构建成功。
  运行不导入Torch、TileLang/TVM编译器、CUDA Python bindings或DLPack。
- storage-final.log：11种dtype，跨步别名、padding、非整tile尾部、非对齐连续
  地址、1D跨步复制、整数极值、负零/NaN/Inf位模式和graph回放通过。
- atomic-oracle.log：int32/uint32、relaxed/seq_cst、shared/global并发OR通过。
  fixed-atomic-*.sass确认旧调用和T.atomic_or均发出ATOMS.OR，未增加fence。
- native-final/library-final/simulation-final/device-final.log全部通过：原生存储、
  图异常恢复、材料/查询/平面/关节oracle、两world、跨流、设备控制及420帧抓取。
  check_device_run现在全程禁止gpu.synchronize，验证生产依赖不借助全设备等待。
- franka-full完成1260帧，error=0。trajectory-comparison.json：位置、pose、
  控制、关节状态/误差、接触计数和地面载荷与旧完整记录逐位一致；body_loads及
  body_forces诊断最大差7.62939453125e-6，不能声称所有输出逐位相同。
- mpm-device-final.log通过初始化和设备控制/续跑/失败停止；MPM矩阵oracle
  的既存失败另列为open，不修改物理实现或放宽原测试容差。

性能：保持20 outer×5 PCG/RF预算。主机单帧计时明显波动，故最终使用Nsight
--cuda-graph-trace=graph，profile_scenes.py --case franka_cloth --frames 1
--repeats 40；prefix分别为29与299。保存旧runtime源码和原生产二进制隔离复跑，
没有重置工作区。gpu-timing.json及四份gpu-*.sqlite为原始证据。

|场景/操作|旧实现|新实现|结论|
|---|---:|---:|---|
|第30帧graph中位数|3.8616ms|3.6111ms|均值3.8556→3.7509ms；波动明显，不宣称稳定提速|
|第300帧graph中位数|6.4472ms|6.5135ms|均值6.6009→6.6231ms；差异小于样本波动|
|16MiB连续填充|24.224μs|24.065μs|持平|
|32768×26、pitch32填充|43.494μs|8.352μs|避免原生pitched操作开销|
|同布局复制|49.664μs|12.051μs|采用TileLang跨步复制|
|shared OR microkernel|约0.983μs|约0.983–0.985μs|保留原指令及同步语义|

最小操作多约0.05–0.16μs，并非每种尺寸均更快；未观察到明显整帧退化。
拒绝的实现：朴素连续填充包含动态除法，16MiB约53μs；强化内存序的shared OR
约1.4μs且增加指令。两者均未采用。主机计时探针仅保留在build证据目录，正式
性能测试复用已有profile_scenes.py，未新增重复场景计时框架。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|PORT-MPM-01|P2|既有MPM投影装配oracle失败，不能算全部数学回归通过|check_bsr_coupling.py新旧均120/8100项超容差、最大绝对差13；old/new-mpm-matrix.npz的actual/expected/rhs/force四数组分别逐位一致|单独核对该夹具的接触输入和当前装配契约；本轮不改MPM数学或放宽容差|open||

计时口径纠正：用户追问为何从原5/8ms变成3.6/6.5ms。本轮表格使用普通
franka_cloth的第30/300帧重复快照，不能替代此前franka_2fold基准。已核对
build/contact-cleanup/current-cleanup-confirm0-frame144.timing.json中的第144帧
中位5.05602ms，以及runtime-timing-summary.json中的完整2fold平均8.228394ms/帧。
最终答复未交代场景/帧选择差异，容易造成加速误解；撤销任何跨这些口径的提速
暗示。本轮仅支持所测同状态的新旧实现基本持平，未测本轮完整2fold前后耗时。
后续性能基准继续采用用户指定的Franka2fold及一致的采样/计时范围。

## 2026-10-16 G1性能定位（提交1bbf9a2之后）

用户认为无接触G1约3ms/步不可接受。先核对当前生产路径、统一计时口径并定位主耗时；保持maximal、k=1e7、warmstart=0.95、dt1ms、20×10RF，不以削减迭代或改物理换速度。
- [x] 当前版本G1无记录、预热、重复graph计时；记录开销单独对照。
- [x] 拆解关节/惯性装配、PCG、状态更新、空接触维护与kernel/graph开销。
- [x] 根据实测提出具体消除冗余或融合机会；数学/生产调度变更先更新契约，保留高速精度未解决的边界。
诊断输出放build/g1-performance，继续使用已验证等价的G1模型输入。

### 定位结果：刚体全连接零块造成显著浪费

统一口径：提交1bbf9a2，RTX4060 Laptop，自动频率；G1无碰撞/零重力，29刚体、29关节、174 maximal DOF；dt=1ms、20×10 RF、k=1e7、warmstart=.95不变。预热100步，恢复相同设备快照，重复5次每次100步；Nsight Systems graph-level GPU时间，排除初始化、录制下载和CPU墙钟。结果位于build/g1-performance。

| 条件 | 完整GPU ms/步（5次均值） |
|---|---:|
| 原版，2rad/s，无记录 | 2.401824 |
| 原版，2rad/s，设备记录 | 2.382205 |
| 稀疏支撑实验，2rad/s，设备记录 | 1.302234 |
| 原版，20rad/s，设备记录 | 2.346227 |
| 稀疏支撑实验，20rad/s，设备记录 | 1.343041 |
| 原版矩阵，仅改单block，2rad/s | 5.096514 |
| 稀疏支撑加单block，2rad/s | 1.328050 |

记录开销处在自动频率波动内，不能用旧3ms单次墙钟与新GPU计时推断已提速。真正A/B是同记录模式原版与稀疏支撑：慢速下降45.3%，高速下降42.8%。

来源：assembly/preparation_kernels.py的support_program初始化每个刚体行的所有刚体列；assembly/bsr/support.py reset在拓扑刷新时恢复全连接。G1实际自身和关节支撑仅324个3×3块，现行3364个块中3040个是结构性零块；数值装配逐个写出，PCG加载后在每次action反复遍历。可删除90.37%的遍历块，不改变非零块或预算。初始容量是上界没有问题，但当前错误地把上界同时当作有效支撑。

隔离脚本仅在图捕获前覆盖邻接bits/degrees，继续执行同一数值装配、列发布和PCG。所有有效列仍升序；未调整求解预算、物理参数、同步顺序或block分区。实验契约：contracts/g1-sparse-bsr-experiment.md。此诊断阶段生产代码未修改；后续GPU实现见本记录下节，不能把此CPU构造的静态测试支撑作为动态接触生产实现。

数值验证：慢速与高速各100帧的poses、controls、joint_states、joint_errors、body_loads、body_forces、body_contacts、plane_load逐位一致。高速末轮完整展开矩阵、RHS、inverse逐位一致，有效块数3364→324。单block改变归约树后慢速姿态最大差5.70e-5，关节状态最大差.005178；且没有额外速度收益，未采用。

独立node-level attribution（会插桩放大时间，不能与上述完整graph时间混算）：

| 每步归属 | 原版ms | 稀疏实验ms |
|---|---:|---:|
| PCG | 2.188046 | .918449 |
| 刚体矩阵数值装配 | .234248 | .163950 |
| 全部BSR装配阶段（含上一行） | .535385 | .465070 |

原版PCG72寄存器/线程、11056B shared/block、local spill=0；24个288线程block。单block反而使shared升至83696B并显著变慢，因此不能把“block多/全网格同步”直接判为主要可消除成本。当前证据确认无效矩阵遍历导致的大额成本，没有测L2硬件计数，不能声称L2带宽饱和或给出流量下降百分比。

- [x] 当前G1统一口径无记录/有记录、预热、重复graph计时。
- [x] 分项归属到PCG、装配、状态更新和空接触/调度；独立插桩口径明确。
- [x] 用同算子、同轨迹受控实验验证主要冗余和可实现的收益。
- [x] 生产GPU初始化及既有reset/emit覆盖自身、关节和当前接触；出生/退役、soft-rigid/rigid-rigid、graph/reset/multiworld与Franka验证见下节。大接触合成夹具的既存oracle失败另列，不视为通过。
- [ ] 高速动力学误差、通用AL稳定性与关节残差失败门仍未解决。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-PERF-1 | high | 刚体支撑把全连接容量作为有效矩阵，遍历大量结构性零块 | support初始化/reset与同轨迹3364→324块实验，2.382→1.302ms | 在既有GPU初始化和动态支撑发布中仅发出自身、关节和当前接触列；保留容量上界与数值公式 | done | 用户要求解决G1性能和block分配 |

## 2026-10-16 PCG block 分配

用户要求解决block分配问题，不能把铺满SM当作优化目标。
- [x] 在相同矩阵、20×10预算下扫描分区数量，包含稀疏与原全连接对照。
- [x] 分离有效行数、缓存容量和归约分区的影响，报告完整步耗时及数值差异。
- [x] 根据证据确定分配规则，避免G1硬编码、在线主机计算及新增调度阶段；未经验证的规则不作为生产默认。
沿用local-only-pcg/pcg/RF契约与solver-cost-model；不改数学公式或关节参数。

用户持续要求G1加速并明确要求解决block分配。本轮先更新pcg契约，落实GPU刚体稀疏支撑及统一资源分区；不采用较少warp的串行多标量归约实验，不改288线程及多block归约树。


### 最终统一分配与生产验证

用户明确拒绝“单block/多block二选一”。最终只有一套静态工作量、shared缓存及合作驻留预算约束，按完整软体/刚体单元等分；G1自然得到1块，普通Franka及2fold得到24块。没有场景名判断或小/大系统模式。初始化仅根据尺寸元数据计算资源预算，实际索引在GPU生成；不增加每outer的CPU参与或kernel。当前规则不是动态接触负载均衡，也不宣称全场景最优。

GPU支撑初始化/reset复用既有关节incidence构造自身与关节列，emit补上完整当前接触列，退役后去掉已消失的接触边。保留容量、系数地址及数值公式。PCG保持288线程；仅一个归约参与block时直接发布shared结果，省去跨block临时写读及grid barrier。相同单block分区下输出逐位一致，多block归约顺序不变。

|同口径G1 20×10 RF|GPU ms/步|
|---|---:|
|原版24块、全连接支撑|2.382205|
|稀疏支撑、24块|1.302234|
|稀疏支撑、1块、旧归约|1.328050|
|最终生产统一分配与局部归约|0.975814|

最后一项为final-g1.sqlite的5×100步；自动频率下不把各实验差值当精确独立成本。交替配对paired-2对照为稀疏24块1.368274ms与1块局部归约1.025697ms。原3364块减少至324块。最终PCG72寄存器/线程、15696B shared、零local spill；node插桩PCG约0.524722ms/步，不能与graph总时间直接拼成预算。未测L2硬件计数，不声称带宽饱和或具体流量降幅。

最终Franka证据accepted-franka：2次完整1260帧均error=0，graph平均8.212239ms/步。对同输入source-cleanup/after-record的全程positions、poses、controls、joint_states、joint_errors、body_contacts、plane_load逐位一致，覆盖第一次夹紧；body_loads/body_forces诊断最大差7.62939453125e-6。旧约8.23ms不是本轮配对计时，不宣称Franka提速。此前20块候选虽跑完但第一次夹紧差约1cm，已拒绝；最终按编译驻留缓存预算分配恢复24块，无场景分支。

测试：body默认3接触和primitive3接触的独立矩阵/RHS/action/解oracle及新增退役支撑检查；关节正反端点/重复关节oracle与新增断连刚体检查；BSR RF开关、固定行、坏曲率/非有限/容量失败、8world及eager/graph；empty-support；GPU设备执行/重置/跨流/独立world与普通Franka420帧；预编译库423变体且运行时编译器导入/子进程均0，均通过。最后host资源公式调整后重跑body-final、primitive-final、joint-final、bsr-final。final-fast的20rad/s100帧error=0，与同分区paired-20-local的记录逐位一致；这不是高速物理准确性证明。

拒绝项：较窄warp布局使多标量归约串行化，约1.4–1.6ms；单纯1/2/4/6/8/12/16/29块扫描约1.29–1.37ms，不能靠增加block解决。标量DOF等分候选破坏普通Franka抓取，已改为完整单元等分。独立实验文件仅留build，不进入生产或AOT额外变体。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-ORACLE-32 | P2 | 大接触合成刚体夹具RHS不符oracle，尚未定位 | check_operator --contacts 32/96失败；换回冻结原版全部BSR支撑kernels同样失败，old-support-32/96.log；只证明旧支撑也能复现，不声称完整旧版已验证 | 单独核对夹具与装配，不能放宽容差；不阻塞已有3接触/场景对照结论 | open | |

高速动力学误差、通用AL稳定性与关节残差失败门保持open。旧Franka基准和已拒绝20块候选均未通过第二折选定布片的transport诊断，夹具选片有效性尚未核对；最终轨迹与基准一致只证明无新增运动回归，不证明该历史诊断已解决。

## 2026-10-16 接触变化后的PCG工作均衡

用户授权“做”：实际有效行长度参与GPU分区，保持完整软体/刚体预条件单元；不增加每outer主机参与，计入分区、驻留和捕获图固定grid的成本。
- [x] 将工作估计、变化检测和分区融合进既有GPU发布阶段，无独立调度kernel。
- [ ] 解决允许接触增长时初始化仅按静态结构预留block不足；明确固定grid资源代价，不假装设备可直接改变捕获图launch尺寸。
- [x] 验证分区覆盖、单元完整、288自由度上限、接触出生/退役、同算子RF/PCG及graph/reset。
- [x] 对比不均匀软体与刚体矩阵、G1、Franka的完整性能和轨迹，记录拒绝方案与未解决问题。
契约：pcg/local-only-pcg/local-pcg-residual-forwarding；数学沿用solver-cost-model/residual-forwarding-experiment，不改物理公式和迭代预算。


### 保留的实现与验收范围

最终保留原初始化grid数，在既有BSR prefix内更新行边界。改变的设备数据只有边界和每单元整数工作前缀；不增加kernel、全局barrier、每outer CPU回读。soft3维/body6维单元完整，行范围连续、每块最多288自由度；系数/列和数值公式不变。有效行长度不变时跳过scan；单block跳过分区变化归约。先用平均工作量下界排除不可能达到12.5%改善的分区，再求候选并检验实际最大工作量。此下界筛选与未筛选版本的最终2fold位置/pose/control/joint等逐位一致。

初版漏把原只读bounds加入Simulation.capture_tensors的白名单，导致重复run没有恢复分区，第二次首夹紧形状改变。已加入bounds和partition_prefix；新增check_pcg_balance测试从快照恢复原边界再回放图，验证全部单元覆盖、对齐和每块容量；不能只检查batch.storage内有该数组。旧/新prefix同一缓冲区eager对照数值逐位一致，也用于排除数值装配改变。此实现缺陷已修复，错误录制franka目录不作为最终验收。

最终轨迹证据accepted：2次完整1260帧均error=0，平均8.068732ms/步。与此前accepted-franka相比，首次夹紧逐位一致，第一次差异在第982帧，后续布面最大位置差0.028192766m，pose最大差0.000127852；接触计数逐位一致。不得声称全程逐位不变或由预算未变推出轨迹不变。普通Franka420帧抓取通过。既有第二折transport选片诊断失败仍未解决，本轮没有修改或放宽该测试。

证据目录build/pcg-balance；nsys graph计时不含初始化与下载，自动频率。下面均同状态、相同预算；局部算子测试包含历史复位复制，不能替代完整场景耗时。

|对照|旧/均匀|新/均衡|说明|
|---|---:|---:|---|
|400软节点、固定5块、局部密集SPD算子，10次action|1.594696ms|1.464503ms|operator-final，6×100次；约8.2%改善，最大块工作21530→15562；行容量限制了进一步均衡|
|29刚体、原分配1块、同算子|0.062942ms|0.060538ms|同一分区/同一PCG，不认为波动是均衡收益|
|Franka2fold第30帧，同进程交替20次|均值3.461090ms，中位3.455413ms|均值3.475706ms，中位3.462789ms|paired-final，基本持平|
|Franka2fold第300帧，同进程交替20次|均值6.067233ms，中位6.024216ms|均值6.061229ms，中位6.037592ms|基本持平；实际各块工作620–775，原已均衡，避免无收益的边界搜索|

初版对第300帧额外耗时约0.09ms，来自在已均衡行上反复串行搜索候选；增加上述严格下界筛选后消除大部分。29刚体变化发布的初版微测增加约3.77μs、不变约0.07μs，包含相同复制；该数字只描述7块候选，不能当成最终保留1块的开销。PCG数值kernel未修改；Franka保持24块/2048缓存。最终prefix40寄存器/线程、144B动态shared、零local spill（nodes.sqlite）；工作前缀Franka6768B，29刚体120B；缓存按288自由度上界预留可能高于旧分区，已纳入测量。未测L2计数，不量化其流量收益。

算子oracle：最终5块软体相对FP64 RF参考误差均匀5.98e-6、均衡4.08e-7；29刚体1块7.84e-8。正式分区测试覆盖纯刚体、纯软体和混合体系及随机有效行长度、图重放、快照恢复。BSR RF开关/固定行/错误门/8world、普通和primitive刚体接触出生退役、关节独立oracle、空支撑及预编译423变体测试通过；最终host恢复原grid规则后再次运行retained-*。未重查既存大接触合成夹具失败。

### 拒绝的预留grid方案与未完成项

尝试按潜在支撑容量预留grid，29刚体得到7块、400软节点得到24块。24块软体的局部密集算子可从均匀1.193795ms降至均衡0.429051ms，但不能将该数字冒充最终保留5块的结果。29刚体相同算子，同次交替对照1块0.069638ms、7块约0.111–0.112ms，预留多块带来的跨块归约损失约60%，因此撤掉强制预留，保留原静态资源规则。该实验不成为第二生产模式。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-PARTITION-GRID | P2 | 已有block内部可动态均衡，但捕获grid不能随有效工作量从1扩到多个；每块288自由度也约束可移动边界 | 固定grid接口及reserve.sqlite对照；强制预留7块比1块慢约60%，已撤掉 | 后续需要设备可控制的launch/归约参与机制，并保留稀疏小系统性能；不能再次用大量空闲块冒充动态扩展 | open | 用户要求工作均衡 |

当前完成的是固定grid内均衡，运行中增减grid仍未完成；不能把这张票标done或声称密集多刚体问题已经全部解决。高速G1物理误差等原票保持open。

### 2026-10-16 关节强约束投影方向

用户希望采用类似minimal coordinate的投影方式强制满足关节约束，不依赖乘子持续累积。本轮核对设计边界，未改生产算法。

- [x] 核对当前关节更新：固定罚刚度，outer累积乘子，步首warmstart，无乘子限幅。
- [x] 明确线性切空间投影仅约束一阶位移，不能独立保证有限转动后的关节闭合。
- [ ] 实现并验证强约束求解、非线性姿态更新及DAT接受路径的一致性；保留既有接触和软体耦合。
- [ ] 对照G1约束误差、反力、长期受载和高速运动，以及Franka全程性能。

建议保留逐刚体BSR装配，以隐式关节映射约束求解方向；树形机器人由广义坐标更新和FK产生可行姿态。DAT也必须沿同一关节可行路径限步，不能沿各body独立插值后再投影；现有逐体截断不能直接宣称保持整条关节链闭合。树遍历、投影通信和曲线路径包络成本尚未测量，不承诺保留当前约1ms。闭环需要额外闭合约束，FK本身不保证闭环。

### 2026-10-16 关节反力方法检索

用户要求检索其他实现，重点是关节反力是否必须依靠增大罚刚度。本轮仅研究，未修改生产算法。

- [x] 区分树形坐标约束、速度层冲量约束、直接乘子求解和非线性位置约束。
- [x] 核对原始文献与引擎官方资料，记录对当前实现的适用边界。

当前joint.py使用固定k及累积lambda，不能把它描述成纯罚函数，也不能说AL在数学上必须把k推向无穷。有限预算下本实现的稳定性仍未解决。关节连接反力与电机驱动力矩是不同量。

| 来源 | 核对结果 |
|---|---|
| [ODE官方指南](https://www.ode.org/ode-latest-userguide.html) | 通过约束空间有效逆质量求解反力；CFM=0表示硬约束，ERP处理位置漂移。速度层硬约束不等于离散位置精确闭合。 |
| [PhysX普通关节](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/Joints.html) | 生成约束行，交给速度约束求解器；并非所有连接都依靠弹簧罚刚度。 |
| [PhysX articulation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/Articulations.html)、[MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html) | 树形连接采用reduced/generalized coordinates；不把MuJoCo额外equality的软约束模型混同为树内关节连接方式。 |
| [Chrono系统描述](https://api.chrono.projectchrono.org/classchrono_1_1_ch_system_descriptor.html) | 直接保留变量与约束乘子的KKT系统，或用Schur补；官方明确质量逆Schur接口对含刚度块系统有适用限制。 |
| [Baraff 1996](https://www.cs.cmu.edu/~baraff/papers/sig96.pdf) | maximal坐标下，无环成对约束可直接O(n)求解乘子；连续动力学解仍可能有积分漂移。不能将该复杂度直接套给当前含软体/接触刚度的全系统。 |
| [Brüdigam等2023](https://arxiv.org/html/2302.05979v2)、[Dojo](https://arxiv.org/abs/2203.00806) | maximal坐标中联合求下一步状态与约束反力/冲量；位置约束进入非线性系统，闭合程度由实际求解容差控制。利用图结构稀疏分解；不是末尾一次局部投影。 |

研究结论：值得评估保留maximal并直接求关节乘子，不把完整minimal改造当成唯一方案。KKT不定，不能原样交给当前SPD-PCG；消元或受约束PCG需要单独设计。非线性位置约束、DAT及软体接触耦合仍需一致处理，未实现或测量，不承诺现有约1ms。

用户随后指出直接约束系统可能奇异。核对joint_geometry_gpu及CPU oracle：当前12槽残差专为罚项表达，含零行及冗余旋转矩阵/轴差分。在关节闭合、未消除固定端列的局部Jacobian中，fixed有12个表达分量但秩6，revolute有6个表达分量但秩5，prismatic有11个表达分量但秩5，ball为3个表达分量且秩3；其余槽恒零。这是解析秩判断，未运行数值秩测试。不能原样将12槽作为硬约束乘子行。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| G1-HARD-JOINT-RANK | P1 | 当前AL残差包含零行和冗余行，直接升级为KKT会在可行姿态秩亏；这不是现有罚项实现本身的错误 | model/joint.py joint_geometry_gpu：初始化12行，fixed/prismatic使用9分量旋转轴差，revolute使用3分量轴差 | 若实施硬约束，使用每种关节的局部独立约束基，固定端消元；闭环及重复约束需要额外秩处理。不要用对角正则冒充精确硬约束 | open | 用户提出奇异风险 |

若H正定且消除固定变量后的J满行秩，则J H^-1 J^T正定；末端运动学Jacobian奇异不等于树形关节约束J秩亏。闭环退化、重复约束或固定两端会使该前提失效。冗余时乘子可能不唯一，不能直接断言运动或合反力也不唯一。本轮未实施新算法。

### 2026-10-16 Dojo奇异处理源码核对

只读检查Dojo.jl commit `be7b5183965e2408a176c162b2d08bf9a810de5e`（Project版本0.7.6），源码暂存于`/tmp/vertex-dojo-review-20261016`；未运行Dojo或修改本项目算法。

- [x] `src/joints/prototypes.jl`、`joint.jl`和`orthogonal.jl`：使用关节轴的正交基和constraint_mask；fixed=3+3、revolute=3+2、prismatic=2+3。轴SVD用于局部基构造，不是每步全局约束秩分解。
- [x] `src/Dojo.jl:4`设置`REG=1e-10::Float64`；`src/joints/joint.jl:33`在关节冲量对角Jacobian放入REG，`src/integrators/constraint.jl`也给body Jacobian加REG。
- [x] `constraint(joint)`仍计算下一步姿态的原始几何约束，不包含REG乘冲量项。`mehrotra.jl`对正则化线性系统做LDU、预测校正及线搜索，随后重新计算原残差；默认rtol=1e-6、max_iter=50，失败返回`:failed`。因此应纠正上一条泛化表述：仅正则Newton步不必等价于把最终物理约束改成柔性；改原残差才是另一回事。
- [x] 论文2302.05979v2第5.3节提供双四杆经过奇异构型的实验，不是任意秩亏可解或反力唯一的证明。源码所查关节/主求解路径未见全局rank-revealing去约束步骤；底层GraphBasedSystems分解未完整审计，不能声称存在通用奇异恢复保证。

源码链接：[关节原残差和正则Jacobian](https://github.com/dojo-sim/Dojo.jl/blob/be7b5183965e2408a176c162b2d08bf9a810de5e/src/joints/joint.jl)、[常数](https://github.com/dojo-sim/Dojo.jl/blob/be7b5183965e2408a176c162b2d08bf9a810de5e/src/Dojo.jl)、[求解主循环](https://github.com/dojo-sim/Dojo.jl/blob/be7b5183965e2408a176c162b2d08bf9a810de5e/src/solver/mehrotra.jl)。数值REG不可直接照搬到本项目FP32和不同单位尺度。

### 2026-10-16 maximal硬关节与DAT兼顾分析

用户要求思考兼顾方案；本轮仅分析，不变更生产合同或实现。已核对multi-rigid-body-proposal合同、dual-state-dat数学及robot-articulation数学。

- [x] 确认现有DAT系数绑定anchor及具体trial方向，投影改变方向后必须重算曲率/系数并保证候选覆盖；它不是可原地复用的任意方向安全域。
- [x] 区分物理步最终状态的关节可行性与数值迭代路径的关节可行性；后者可以放宽，但不能宣称得到连续时间关节闭合的运动曲线。
- [ ] 对受约束Newton与DAT安全线搜索进行独立数学设计、正确性和性能实验；当前仅为建议，不属于生产路径。

候选方向：保留maximal状态、逐body旋转路径与原BSR物理装配，用独立关节等式直接求反力；将DAT作为数值步的安全线搜索，缩步后的姿态必须回到下一轮关节线性化，而不是提交后补投影。固定物理步初值和惯性目标；只提交同时满足原非线性关节残差容差及DAT几何条件的状态。求解耦合组采用共同线搜索比例（接触相互依赖也须纳入）；不能对原逐体结果任意取min后声称仍安全，需按共同运动重新计算相对运动约束。

此法仍有树依赖、稀疏约束求解和安全线搜索成本，共同限步可能拖慢接触连通的大组；不能承诺原约1ms。只改变已注册的关节罚项仍不足以实现这一方案，必须改变trial/anchor反馈与接受合同。有限预算到期仍不满足关节残差时需显式失败，不能静默提交脱节姿态或冻结一帧冒充成功。要求整个连续插值轨迹也严格关节闭合则此方案不满足，仍需可行流形路径及新的DAT覆盖界。

### 2026-10-16 保持dual state的DAT接受器研究

用户明确禁止改变dual state；上一节anchor反馈动力学的建议撤回，不得实施。用户要求思考如何在DAT接受器内部寻找同时满足关节和碰撞的anchor。本轮为方案分析，未授权或实施生产变更。

- [x] 核对现有Geometry缓存保留分离法向及参考几何；Coefficients仅保存特定方向的gap/closing系数，不能供任意投影复用。
- [x] 提出待验证方向：从逐body一维缩步扩展为逐body六维位姿增量的受约束几何投影。目标靠近不可修改的trial，约束为关节端点闭合及DAT原理下的逐体保守扫掠安全条件；这是接受器内新增耦合求解，不冒充零成本。
- [ ] 推导并以独立oracle验证可复用安全域、非线性关节投影与完整候选覆盖。
- [ ] 衡量新增投影、几何重算/候选刷新和全场景性能，未承诺约1ms。

数学可行性观察（尚非生产数学定义）：以旧anchor固定每个body的平移增量和世界旋转向量，点运动的一阶项是增量的线性函数，旋转余项可用点到质心半径乘旋转向量模平方的一半保守界定。固定参考分离法向下，可写出对增量的保守二次安全不等式，而不限于原方向的标量alpha。联合此安全域与非线性关节等式寻找接近trial的anchor；不能将接触切平面的一阶投影冒充有限转动的安全证明。

复用候选要求所有修改后扫掠路径仍在已覆盖包络内；否则必须刷新相关搜索，不能只查当前active contacts。同关节链的修正可能传播到整条链，也可能使先前不活跃的碰撞约束变活跃。允许在接受器内部迭代，但不更新trial、AL历史或物理惯性目标。最终验收完整非线性关节误差及安全界；不承诺固定迭代数必然找到非零进展。目标仅为离散anchor闭合，不宣称逐体插值的整个过程都关节闭合。

### 2026-10-16 ABD方向重新讨论

用户询问ABD，未授权恢复此前撤回的实现。检索[ABD原论文摘要](https://arxiv.org/abs/2201.10022)：仿射坐标用刚性正交势换取分段线性顶点轨迹；不把原论文IPC的保证直接转移到本项目DAT。

本轮推导：点重合t_a+A_a p_a=t_b+A_b p_b，以及局部铰链轴A_a u_a=A_b u_b，都对仿射未知量线性；对应固定局部轴/点，可用两点重合定义hinge。若anchor和trial都满足同一线性关节等式，整条关节连通组按共同alpha仿射插值，则等式在整个插值段保持。不适用于未线性化的所有关节类型，尤其不能直接将任意prismatic或驱动角约束也说成线性。

此方向保持dual state数据流，但必须真正保留仿射状态及相应运动自由度，不能DAT后投回SO(3)或仅借用12维缓存却仍按独立SE(3)路径推进。DAT的alpha所有权需按关节连通组重新建立，接触侧相对运动系数按组归并后求解，不能事后对逐体alpha取min。共同限步可能锁住整链。

代价：一般仿射态12自由度/体、刚性近似及正交能条件数、组限步保守性。即使端点均为旋转矩阵，共同仿射插值也会暂时形变；绕同轴相差theta的两旋转中点在垂直轴平面缩放cos(theta/2)。接受中途状态会将该形变带入anchor，必须实际测量，不能声称正交势自动保证anchor近刚性。旧ABD性能撤回不构成本次线性关节+组DAT组合的测速证据；当前没有性能结论或新实现。

### 2026-10-16 G1落地及大dt实测

用户要求先测试G1跌落地面后关节约束、异常运动和收敛情况，特别关注大dt。使用当前生产maximal+AL与dual state，不实施上述候选算法。

- [x] 建立浮动基座G1被动跌落；按用户后续纠正使用已有collision primitive，固定初态、重力及材料设置。
- [x] 比较dt=1/5/10/20ms相同物理时长，保留20outer×10PCG、RF、k=1e7及warmstart=.95；不通过子步隐藏大dt。
- [x] 记录trial/accepted关节连接误差、轴偏差、乘子/反力、穿透与运动；明确诊断失败与物理失败区别。
- [x] 对最有代表性的冲击帧增加诊断预算并观察outer残差，验证是否收敛，不能用error=0冒充收敛。
- [x] 输出对照视频与结果，记录失败及范围限制。

依据：robot-articulation合同/数学、multi-rigid-body-proposal合同、dual-state-dat数学、plane-contact合同；输出build/g1-drop。所有CPU计算用于模型加载和离线诊断；模拟及逐帧记录在设备graph中。

#### 2026-10-16 按用户纠正改用已有 G1 collision primitive

用户明确要求“用g1已有的collision primitive”。全三角网格测试撤出正式结论，不再运行该路线；已完成的旧输出仅留在ignored build中标记为superseded，不能与本节混用。

- [x] 载入本机mjlab `src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` 的group=3几何：31 capsule、2 sphere；逐link转换到原URDF合并质心坐标，不重新拟合形状。URDF仍取LAFAN1的g1_29dof_rev_1_0；30浮动刚体、29被动hinge、总质量33.34114202kg，原质量/惯量/关节不变。
- [x] 初态所有关节角/速度为0、整体绕Y倾斜20°、最低primitive离地0.30m；重力9.81，摩擦0.5，接触半径2mm，k=1e7，warmstart=.95，20outer×10PCG/RF，单步无子步。每组目标物理时长2s。
- [x] 测试1/5/10/20ms，分别关闭和开启自碰撞；开启组沿用mjlab的4个explicit body exclusions及当前生产相邻关节排除。没有导入mjlab驱动、关节限位、armature、阻尼或接触参数；这是当前Vertex被动关节约束的测试，不是MuJoCo动力学等价对比。
- [x] 记录accepted/trial、独立几何误差、乘子及设备错误；重放同一物理步，增加outer/inner预算并记录rhs、增量、DAT比例。
- [x] 输出视频（实际body poses，不用FK重建）；完成静帧检查。异常未修复，下面ticket保持open。

**几何范围**：碰撞搜索只有33个primitive叶子，不是8080个三角面。4106个点/8080个面是primitive低精度显示网格及现有存储路由，所有body.collision_faces为空；不参与三角片碰撞。初次尝试纯空显示网格暴露现有prepare_body_geometry空scan和soft_faces零grid问题，因此测试输入保留了已有BodyModel支持的显示网格，未改生产路径。

**完整自碰撞组**，contact capacity统一32768，rigid DAT开启：

| dt(ms) | 完成物理时间(s) / 状态 | 最大accepted关节位置误差(mm) | 最大轴偏差(°) | 最大trial位置误差(mm) |
| --- | --- | --- | --- | --- |
| 1 | 2.000，error=0 | 11.6262 | 14.4875 | 0.04120 |
| 5 | 2.000，error=0 | 12.7834 | 11.5330 | 0.34092 |
| 10 | 第51步0.510s报错16；只接受至0.500s | 数值爆炸：最后accepted误差35048.7m | 165.721 | 21152.2m |
| 20 | 第42步0.840s报错16；只接受至0.820s | 数值爆炸：最后accepted误差1029.25m | 165.084 | 699.136m |

error16对应local PCG diagnostic[0]=1，本轮未进一步判定来自哪个逆/曲率检查；不能把它直接命名为“AL发散根因”或“矩阵奇异”。10/20ms的乘子平移范数分别达到2.5733e11/9.3737e9N，属于已经失效的数值状态，不是可信关节力。1/5ms最大乘子平移范数5308.87/4718.89N，也只作AL历史诊断，不等同独立验证的物理关节反力。

**关闭自碰撞的地面隔离组**，capacity4096：四组均完成2s，error=0。

| dt(ms) | 最大accepted位置误差(mm) | 最大accepted轴偏差(°) | 最大trial位置误差(mm) | 末帧accepted位置误差(mm) |
| --- | --- | --- | --- | --- |
| 1 | 11.6262 | 12.8549 | 0.01973 | 3.0829 |
| 5 | 19.4082 | 16.0757 | 2.39756 | 0.00219 |
| 10 | 75.7664 | 31.7662 | 0.16115 | 20.3348 |
| 20 | 82.0430 | 36.4445 | 43.67015 | 37.6371 |

最大值可能发生于不同时间和不同关节，不能将同一行各列组合成同一状态。primitive精确support计算的最小离地值均非负，但非穿透不代表关节满足。

**同一步预算检查**：1ms第255帧（0.255s），开启/关闭自碰撞的poses从初始至此逐位相同；从相同step254 GPU完整状态重放step255。

| outer×inner | accepted位置误差(mm) | trial位置误差(mm) | accepted最大轴偏差(°) |
| --- | --- | --- | --- |
| 20×10 | 11.626203 | 0.000170 | 5.88659 |
| 200×10 | 11.626150 | 0.000138 | 5.88654 |
| 200×40 | 11.626149 | 0.000109 | 5.88654 |

受限体是left/right_ankle_roll_link，DAT factor均为0，其他体为1；最大位置误差在right_ankle_roll_joint。20×10的trial平移增量最大0.241µm、转角增量2.84e-6rad；200×40仍无法修复accepted连接。这里可以排除“只需多迭代即可闭合anchor”，不能据此宣称整个非线性力残差严格为零（RHS仍有约数N、0.1–0.2Nm浮点/迭代残量）。

20ms第13帧（第一次明显冲击脱节）固定step12状态：20×10为accepted33.470mm/trial0.1739mm；200×10为0.0375/0.0375mm，但outer120时又达到1.8207mm，未单调稳定；200×40为2.9789/0.0416mm，最后一次增量仍2.961mm。增加inner不能被等同于非线性收敛，当前固定预算没有足够的收敛保证。

**1ms脚部DAT拒绝的局部原因已定位**：`contact/shape.py:shape_direction`使用整形状最坏法向位移（再减整体曲率界），`contact/dat_accept.py:plane_accept_point`把这个界乘到“整个形状的最小离地距离”，并以kappa=0调用curve_fraction；最小距离点与最坏位移点可以不同。左右脚中间capsule的真实起始gap约0.81099/0.80974µm，扣8e-7安全裕量只余约1e-8m，direction bound却为-17.591/-17.685mm，curve_fraction的root-1e-3分支将结果夹成0。

独立FP64几何oracle沿当前实现的平移线性+SO(3)最短旋转路径求每个capsule两端球心z(alpha)-radius的连续最小值：枚举端点与导数三角方程的全部区间内根。两脚整个提议路径的最小gap为0.81087/0.80968µm，均在alpha=0，终点gap为2.093/2.126mm；与1001点采样一致。该证据说明此帧是当前primitive plane界过于保守导致拒绝，并不证明所有primitive接触或关节DAT的完整性。FP64分析的near-rotation矩阵误差约1e-10m，仍远小于观测差距。不得用未经证明的新bound偷偷替换生产实现。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-01 | high | primitive plane DAT在可分离提议路径将脚部factor夹为0，accepted关节脱节，更多PCG/outer无效 | primitive-dt1-frame255/inner10.npz、inner40.npz、continuous-path-check.json、bound-check.json | 单独设计/验证更紧且保守的primitive-plane运动界，保持dual state；修改前另获算法授权 | open | |
| G1-DROP-02 | high | 开自碰撞的大dt发生数值爆炸，随后PCG错误退出 | primitive-self-dt10/result.json，primitive-self-largecap-dt20/result.json | 从首个放大帧检查接触装配/求解/接受状态，区分实现缺陷与非线性预算不足 | open | |
| G1-DROP-03 | medium | 纯primitive且无显示mesh的加载途径遇到空scan、零grid | run最初输入异常；model/primitive.py prepare_body_geometry及soft_faces调用 | 后续授权清理时修复空几何初始化，不用显示mesh作为长期依赖 | open | |

额外失败不得混淆：自碰撞capacity4096的20ms先在第13步报17；升到32768后该错误消失，但后续出现上述独立的16错误。全三角网格初次测试的容量错误不属于本组物理结论。

运行命令：`PYTHONPATH=src .venv/bin/python build/g1-drop/run.py --dt <seconds> --seconds 2 --capacity 32768 --output build/g1-drop/<case>`；地面隔离组加`--no-self --capacity 4096`。预算重放：`convergence.py --dt .001 --frame 255`与`--dt .02 --frame 13`。所有逐步模拟/记录都在GPU graph内，CPU只在建模及最终导出/几何oracle/渲染使用。

产物：`build/g1-drop/comparison.mp4`（自碰撞，失败面板显式停止）、`comparison-ground-only.mp4`（隔离地面）、各目录result.json/trajectory.npz、两个逐outer诊断目录。原run_contact_summary的plane_load仅统计软体，本例数值0无物理意义，已明确排除关节/地面反力结论。本轮没有改生产代码，没有提交；保留之前已有dirty优化。

### 2026-10-16 关闭刚体 DAT 的配对跌落测试

用户要求“对刚体关闭dat试试”。仅切换现有ContactSettings.rigid_dat=False，沿用前节33个primitive、自碰撞开启、capacity32768、固定初态与20×10/RF预算，不修改生产算法。继续按mathematical-algorithm-development记录实验。

- [x] 执行dt=1/5/10/20ms各目标2s，与前节DAT开启组对比；自碰撞组提前报错，未声称完整通过。
- [x] 核对关节位置/轴误差、错误门、primitive精确离地距离及穿地量；不把关闭DAT后的error=0等同碰撞安全。
- [x] 输出对照数据及实际body姿态视频；保留原未解决ticket。

仅实验脚本增加`--no-rigid-dat`，设置现有m.contact.rigid_dat=False。所有生产源文件与前轮状态相同。本轮不屏蔽错误位、不移除自碰撞接触响应、不修改接触几何或AL。

自碰撞开启的配对组均未完成2s，error=48（32：primitive几何/分离参考失效；16：local诊断）。停止前记录：

| dt(ms) | 报错步/时间(s) | 已接受帧最大关节位置误差(mm) | 最大轴偏差(°) | 最大地面穿透(mm) |
| --- | --- | --- | --- | --- |
| 1 | 330 / 0.330 | 0.147317 | 0.026833 | 7.3964 |
| 5 | 86 / 0.430 | 0.355474 | 0.112035 | 10.5221 |
| 10 | 35 / 0.350 | 0.373735 | 0.172654 | 12.4276 |
| 20 | 17 / 0.340 | 0.339630 | 0.106980 | 6.6560 |

不能将这些较短区间的最大误差直接当作完整2s性能/稳定性比较。error48不是前轮大dt数值爆炸后出现的单独error16，不能混为一谈。

代码证据：rigid_dat_disabled仅在dat_accept.py的accept_pair和plane_accept_point跳过接受限步；primitive_geometry.py仍要求primitive距离status==1，并构建/验证分离系数。shape.py:pair_distance在gap<=tolerance时输出status2、距离截到0、法向置0；接触生成和DAT几何都仍依赖分离态。这条实现当前不是可在重叠后继续返回完整有符号穿透响应的primitive接触路径。assembly/bsr/support.py:prefix会将已有count错误派生为pcg.error，因此48中的16本身不能证明PCG矩阵发散。本轮未逐kernel追踪具体首次写32的调用，禁止冒充已经定位到唯一写入点。

为获得同长轨迹，另做**地面隔离组**：自碰撞关闭，capacity4096，与上一节相同地面组配对，其余参数仍相同。四组均完整完成2s、error=0；不是更改主对照条件后冒充自碰撞通过。

| dt(ms) | DAT开：最大关节位置误差(mm) | DAT关：最大关节位置误差(mm) | DAT关：最大轴偏差(°) | DAT关：最大地面穿透(mm) |
| --- | --- | --- | --- | --- |
| 1 | 11.626203 | 0.147317 | 0.026833 | 9.8915 |
| 5 | 19.408158 | 0.355474 | 0.112035 | 10.5221 |
| 10 | 75.766440 | 0.287667 | 0.111378 | 17.1478 |
| 20 | 82.042980 | 0.718786 | 0.195499 | 14.5691 |

DAT关闭后accepted与trial pose各分量最大差均1.1921e-7（包含平移和四元数，非单一物理单位范数），证实开关确实取消了刚体接受截断。穿地由每帧实际pose下所有primitive的精确support计算，表中是已提交帧的峰值，不宣称覆盖帧间连续最大穿透。地面DAT开启组无负gap。

解释范围：配对地面测试支持当前DAT限步是大幅accepted关节偏差的重要来源，移除后关节明显改善；但失去防穿透保障，且当前自碰撞primitive路径不能容许重叠继续，故不能作为可用修复，也不能由此宣布接触与关节非线性问题全部解决。没有新增收敛容差或将error=0解释为收敛证书。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-04 | high | 关闭刚体DAT不能使当前primitive自碰撞路径在重叠后继续运行，仍触发分离错误；地面接触允许厘米级穿透 | primitive-nodat-dt*/result.json、primitive-nodat-ground-dt*/result.json，shape.py:pair_distance与primitive_geometry.py | 后续若要求无DAT接触，需要另行设计带穿透法向/有符号距离的完整响应；本轮只实验现有开关 | open | |

产物：`build/g1-drop/dat-off-summary.json`汇总；`primitive-nodat-dt{1,5,10,20}`自碰撞开启；`primitive-nodat-ground-dt{1,5,10,20}`地面隔离。命令：`run.py --no-rigid-dat --dt <seconds> --seconds 2 --capacity 32768 --output <case>`；隔离组额外`--no-self --capacity 4096`。视频`comparison-dat-on-off-ground.mp4`左右DAT开/关，上下1/20ms，明确标注地面隔离，显示真实body poses、关节误差及穿地量。生产默认仍为DAT开启。

### 2026-10-16 MJWarp同条件G1跌落实测

用户要求执行前轮提出的MJWarp同条件跌落比较。继续使用mathematical-algorithm-development技能，仅实验，不改生产算法。

- [x] 从已有Vertex G1模型构造等质量/惯量/初态/关节/primitive的MJCF并独立核对，保持被动关节、无关节限位、自碰撞及地面摩擦一致。
- [x] MJWarp GPU graph执行dt=1/5/10/20ms各2s，无隐藏子步，逐帧记录真实刚体位姿、穿透与数值状态。
- [x] 明确MuJoCo软接触参数与Vertex AL参数不等价；报告默认设置与必要的参数敏感性，不假装同一个接触定律。
- [x] 输出与Vertex相同定义的穿地指标、运行结论与可视化；不把CPU MuJoCo结果冒充MJWarp。

参考本记录G1跌落两节、robot-articulation合同/数学与plane-contact合同。全部模拟与记录在GPU，CPU仅初始构建核对及最终分析渲染。

实现为ignored `build/g1-drop/mjwarp_drop.py`，不是旧无碰撞基准脚本。直接从前节Vertex模型的30个COM刚体、29个hinge与33个primitive生成独立MJCF树：35速度自由度（6浮动基座+29hinge），同质量/完整惯量/局部关节点和轴/碰撞形状、同0.3m离地和20°倾斜。浮动坐标定义不同但初始世界几何相同。逐体CPU建模oracle验证：最大COM位置差1.033e-8m、geom中心差1.059e-8m；完整惯量最大绝对差3.728e-8kg·m²，逐项rtol1e-5/atol1e-9检查通过。GPU初帧位姿与四元数顺序亦核对，不能默认Warp一般四元数约定。全部关节无驱动、限位、阻尼、frictionloss或armature，与Vertex测试一致；这不是G1默认有驱动控制器的站立测试。

环境：mujoco-warp3.8.1、mujoco3.8.1、warp-lang1.15.0。MJWarp使用implicitfast、Newton默认最大100迭代、tolerance1e-8、默认pyramidal摩擦锥/condim3；主组solref=[.02,1]、solimp=[.9,.95,.001,.5,2]，friction滑动=.5，接触margin=.002m/gap=0与Vertex接触半径的激活距离对应。接触定律不等价，不声称把Vertex k/beta或20×10精确映射为MuJoCo设置。refsafe保留，正timeconst会被限制到至少2dt，因此20ms的有效timeconst=.04s，其余主组=.02s。代码依据安装包constraint.py:81–101。几何未缩放，重力仍9.81。

执行方式：先warmup编译并重新put_data恢复初态；首次外层capture_while失败，因为step有临时分配，条件子图不接受内存分配节点。随后使用固定n步的单GPU graph（n=2/dt），无每步host回读和隐藏子步。每步step后额外kinematics刷新xpos/xquat再GPU记录，避免用积分前的旧pose统计穿地。记录nacon/nefc/solver_niter和广义速度；最终一次导出。接触容量2048、约束容量8192，实测峰值远低于容量。这个含诊断/额外kinematics的执行时间不作为性能比较。

**自碰撞开启主组**，同前节Vertex过滤：

| dt(ms) | 最大地面穿透(mm) | 2s运行情况 | 有效轨迹最大关节位置误差(mm) | 最大Newton迭代 |
| --- | --- | --- | --- | --- |
| 1 | 25.4708 | 全程finite | 0.0001661 | 10 |
| 5 | 21.0920 | 全程finite | 0.0002471 | 10 |
| 10 | 29.1781 | 全程finite | 0.0001696 | 10 |
| 20 | 不列为正常穿透指标：已发散 | 第49帧0.980s首次nonfinite，之前已数值爆炸 | 失效，不能解释成正常关节误差 | 100 |

20ms有限前缀最深penetration565.7mm、广义速度达到4.686e12，均属失败状态而非正常接触性能；graph继续执行至2s但不能计为成功。finite仅表示数值未出现NaN/Inf，不能等同于完整收敛证书。前三组最大广义速度约36.5/48.8/49.0（平移/角速度分量混合，仅作异常幅值检查，不当作统一物理范数），视频未见类似20ms的爆炸。

**关闭自碰撞的同条件地面隔离组**，用于与前节Vertex地面2s组配对：

| dt(ms) | Vertex DAT关最大穿地(mm) | MJWarp主参数最大穿地(mm) | MJWarp运行情况 |
| --- | --- | --- | --- |
| 1 | 9.8915 | 42.9595 | 完成2s、finite |
| 5 | 10.5221 | 29.6109 | 完成2s、finite |
| 10 | 17.1478 | 48.0407 | 完成2s、finite |
| 20 | 14.5691 | 发散，不比较正常穿透量 | 0.740s首次nonfinite |

这些是相同几何/惯量/初态，但不同接触模型与求解设置的实测，不据此宣称某引擎普遍优劣。MJWarp树坐标在有效数值状态下将关节位置误差保持在亚微米；不能因此断言大dt必然稳定或无穿透。

文件：mjwarp-dt{1,5,10,20}（自碰撞），mjwarp-ground-dt{1,5,10,20}（地面隔离），各有model.xml、trajectory.npz、result.json；mjwarp-summary.json统一汇总并排除nonfinite后的数据。视频comparison-mjwarp.mp4显示实际GPU body poses，四格1/5/10/20ms，非有限后明确标注冻结的最后有限帧。没有用CPU MuJoCo stepping替代MJWarp。

**软接触参数敏感性**：保留所有主组设置，只将请求solref时间常数从.02改为.002（阻尼比仍1），自碰撞开启，分别重跑1/5ms完整2s。

| dt(ms) | 主组timeconst=.02最大穿地(mm) | 请求timeconst=.002最大穿地(mm) | 新组实际timeconst(s) | 状态 |
| --- | --- | --- | --- | --- |
| 1 | 25.4708 | 0（最小离地+0.24259mm） | .002 | 2s全程finite，最大关节位置误差0.000209mm |
| 5 | 21.0920 | 31.6278 | .010，由refsafe钳制 | 2s全程finite，最大关节位置误差0.000247mm |

因此不能将主组2–3cm穿地当作MJWarp不可避免的下限：1ms更硬接触已在全部输出帧未发现几何穿地（接触margin仍2mm）。也不能泛化为“参数调硬就一定改善”，5ms整段轨迹峰值反而更大；两条不同接触参数的非线性跌落轨迹不同，没有进行固定同状态单步oracle，不给出更细致的因果归因。10/20ms保留refsafe时有效正timeconst至少.02/.04，直接改请求值为.002不会降低该下限；没有伪造额外两组实测。

本轮所有穿地统计均为帧末精确primitive support，不是连续CCD证明；1ms的0不意味着任何dt/任何路径都绝对不穿透。2s物理步计数对应2000帧；FP32累计time在1ms组为2.000037s，未加子步或改变timestep。分离距误差和接触余量必须区分。

新产物：mjwarp-stiff-dt1、mjwarp-stiff-dt5，comparison-mjwarp-contact.mp4（左右请求timeconst20/2ms，上下dt1/5ms，字幕显示实际钳制后的timeconst）。命令`mjwarp_drop.py --dt .001 --timeconst .002 --output build/g1-drop/mjwarp-stiff-dt1`及对应.005。资料与代码未进入生产，既有G1-DROP-01/02/04问题不因本次对照而关闭。

### 2026-10-16 Vertex接触初始刚度对照

用户要求“对比”，对应前轮提出的初始接触刚度1e3/1e4/1e5扫描。只改ignored跌落脚本输入，不修改生产算法、默认参数、合同或数学。参考plane-contact与robot-articulation合同及关节数学；采用既有相同G1 primitive模型/初态。

- [x] 固定beta=1e5、20 outer×10 PCG、关节k=1e7；关闭刚体DAT及自碰撞，dt=1/5/10/20ms各2s。
- [x] 对比逐帧精确primitive平面支撑距离、关节位置/轴误差和失败状态，区分数值有限与收敛。
- [x] 保留原始结果及汇总，不将初始接触刚度误称为整个轨迹的固定刚度。

完整12组均重新运行，2s全部完成、error=0且全部输出pose有限。每组初态与既有地面隔离基准逐位相同；1e3四个步长的完整poses与旧基准逐位相同。finite/error=0不视为收敛证明。

每格为**最大地面穿透mm / 最大关节连接误差mm**，都是整段输出帧的峰值：

| dt(ms) | k0=1e3 | k0=1e4 | k0=1e5 |
| --- | --- | --- | --- |
| 1 | 9.8915 / 0.147317 | 9.4625 / 0.237864 | 0.8711 / 0.132413 |
| 5 | 10.5221 / 0.355474 | 9.4326 / 0.335417 | 45.2306 / 0.632117 |
| 10 | 17.1478 / 0.287667 | 38.2227 / 0.157021 | 6.5314 / 0.818042 |
| 20 | 14.5691 / 0.718786 | 17.3728 / 0.730817 | 11.6796 / 0.304031 |

1ms的初始刚度100倍使峰值穿透从9.8915降至0.8711mm（约91.2%改善），关节误差由0.1473降至0.1324mm；但5ms由10.5221增至45.2306mm，不能把“更硬”当作跨步长的充分解决方案。所有组最大关节误差小于0.82mm、最大轴偏差小于0.268°。本轮改变k0同时会改变非线性跌落轨迹、接触历史和各帧冲击状态，因此未钉死5ms恶化属于离散步长、迭代预算、几何响应还是其他机制；不从峰值直接归因。

没有改变beta、damping、关节罚刚度、预算或生产默认；stiffness是初值，随接触深度继续增长，不能用表中的k0假称每帧实际刚度。只测试地面隔离，不能宣称自碰撞重叠错误G1-DROP-04已修复；原有DAT和大步长问题仍开放。与前轮MJWarp自碰撞开启的调硬组不直接拼成公平对照表。

复现：`.venv/bin/python build/g1-drop/sweep_stiffness.py`；汇总：`.venv/bin/python build/g1-drop/summarize_stiffness.py`。原始数据`build/g1-drop/stiffness-{1e3,1e4,1e5}-dt{1,5,10,20}/`（result.json/trajectory.npz/geometry.npz），汇总`stiffness-summary.json`包含峰值发生时间、末帧穿透、位姿有限性与基准逐位重放校验。

### 2026-10-16 5ms高接触刚度穿透恶化诊断

用户要求“查”，仅诊断，不修改生产接触公式、dual state或默认参数。
- [x] 定位k0=1e5、dt=5ms的最深穿透所涉刚体及历史。
- [x] 从相同GPU完整状态重放关键步，记录outer级接触状态、几何、响应和位移，检验接触是否漏检/失活及求解是否跟上。
- [x] 用可复现数值证据区分原因与未证实推断，保留未解决问题。

参考plane-contact、robot-articulation合同及关节数学。初查最深穿透在第348帧1.740s，left_wrist_yaw_link（body28）；330至348帧从0.908mm逐步累积到45.231mm，并非单帧突然跨地。

**定位与同状态证据**：第340与348帧，分别从已跑339/347步的完整GPU storage快照开始重放，原始20×10的第20轮pose与原完整轨迹逐位相同。接触body28/shape31/plane vertex3862一直active=1，另一个capsule sample3863未激活；最近支撑点随姿态更新，没有漏掉地面接触。

第340步，20×10最终穿透16.7643mm；将同一步延长至200outer（inner10）仍16.574mm；inner40/200outer仍16.640mm。逐outer支撑点在约-7至-17mm间往返，并未仅仅缓慢接近解。inner200（80outer）且RF关闭仍同类往返。记录BSR并在CPU离线解同一个180×180线性系统作oracle（不参与模拟）：第20轮RF开inner200的真实相对线性残差约0.001368，手腕z位移GPU=-0.00430614m、FP64直接解=-0.00430658m；RF关为-0.00429453/-0.00429576m。线性误差非零，但其修正量不能解释毫米级下沉翻转，不能把“再加PCG”当作已证实修复。

**直接机制**：plane_store.py:52–58、200–206使用`fn=max(0,lambda_n+k*(depth-alpha*c0))`（depth>=0分支）。c0为同一局部接触点在物理prior姿态下相对于2mm接触半径的正深度，plane_refresh_point每次按刷新后的局部点重新计算。非零乘子的固定点对应depth≈alpha*c0，不是几何depth=0。关闭DAT后，prior本身已经深穿透；alpha=.95把这种深度带入响应目标。若DAT保持几何不穿透，地面场景c0<=2mm，移位目标仍在真实平面上方；此诊断说明不能将原参数/松弛原样视为无DAT硬接触。

第348步第19轮开始手腕支撑点z=-45.8149mm，c0=46.7124mm，有效目标平面z=-42.3768mm，实际k=700261（并非初始1e5），lambda_n=3030.45N，法向响应5438.02N；抬升后第20轮开始z=-39.3878mm，刷新c0=46.8779mm、目标z=-42.5340mm，lambda_n=909.47N，实际k=704396；有效深度为-3.1462mm，`max(0,...)`使fn=0。plane_force的active门也使该点接触刚度为0，Coulomb上限为0。随后本轮完整求解再次下沉，最终z=-45.2306mm。不是接触搜索失活；是仍穿地时相对松弛目标已分离，使响应与切线开关交替。20轮提交深分支，提交位移又按body_state.py:145–149计算下一帧速度，形成跨步反馈。

**分开alpha两项作用**：遵循独立诊断合同`docs/records/archive/contracts/g1-contact-response-probe.md`，仅ignored脚本在预测后GPU覆写平面表响应alpha，保持预测warmstart独立。两步原始组都逐位复现；表为第20轮手腕最低几何z(mm)，正值离地：

| 预测warmstart alpha | 响应depth松弛alpha | 第340步z(mm) | 第348步z(mm) |
| --- | --- | --- | --- |
| .95 | .95 | -16.7643 | -45.2306 |
| 0 | .95 | -11.9538 | -45.7225 |
| .95 | 0 | +1.9983 | +2.0173 |
| 0 | 0 | +1.9906 | +2.3773 |

因此仅清除历史乘子不能消除深穿透目标；保留原历史但移除depth松弛在相同状态/相同20×10预算下已恢复手腕到2mm接触半径附近。第348步“只移除松弛”最终最大关节误差0.1266mm（原始0.1210mm）。第340步移除warmstart后基本停在-11.95mm，正好接近由c0算出的-11.94mm移位目标，而非回到真实地面。这是目标偏移的独立证据。不同body的运动受耦合影响，表非全轨迹保证。

最后使用既有公开参数`contact.alpha=0`（同时关闭这两项alpha作用），不改算法，完整重跑同场景5ms/k0=1e5/20×10/2s：最大地面穿透1.7882mm（原45.2306），最大关节误差0.3835mm，最大轴偏差0.08330°，400步完成/error0/所有pose有限。此完整轨迹已不同，不能直接当作“仅去掉深度松弛”的全程实验，也未证明任意步长/自碰撞稳定。尚有1.79mm峰值，未宣称硬无穿透。

结论：本次恶化的已验证主要机制为**prior穿透深度松弛目标 + 接触响应/切线开关的outer往返 + 深分支提交后的惯性反馈**。初始刚度不是唯一问题；实际k到约7e5仍不能保证相对真实地面产生力。尚未逐事件追溯k0=1e3/1e5全程首次不同路径的所有因素，不把这一组结果泛化成所有接触异常根因。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-05 | high | 无DAT时prior深穿透进入alpha*c0松弛目标，仍穿地时法向响应和切线可归零；高刚度下outer往返并提交更深状态 | frame340/348同状态逐位复现、alpha作用拆分、完整alpha0对照；plane_store.py:52–58/200–206 | 后续单独设计无DAT时的接触深度松弛/恢复策略，保留dual state；须检验各dt、完整自碰撞和Franka回归后再采用，不能直接全局改alpha默认 | open | |

命令与产物：`trace_stiffness.py --dt .005 --frame 340 --output build/g1-drop/trace-stiff-frame340`；`trace_contact_modes.py`对应`trace-stiff-modes340`；`probe_contact_alpha.py --dt .005 --frame {340,348} --output build/g1-drop/probe-alpha{340,348}`；`run.py --no-rigid-dat --no-self --dt .005 --contact-stiffness 1e5 --contact-alpha 0 --output build/g1-drop/stiffness-1e5-alpha0-dt5`；`summarize_contact_probe.py`汇总至`contact-probe-summary.json`。所有模拟/状态记录与参数干预均GPU graph，最终CPU分析不回灌轨迹。没有生产改动。G1-DROP-01/02/04/05保持open，诊断完成不表示修复完成。

### 2026-10-16 AVBD松弛来源与参考实现核对

用户问“这是个什么机制？avbd里自带吗？”本轮仅文献/源码核对，不改算法。
- [x] 核对作者论文Eq18、Section3.6/6及官方3D参考实现。
- [x] 区分原算法机制与本地实现差异，修正前轮过强归因。

作者论文 https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf ，官方项目链接的参考实现 https://github.com/savant117/avbd-demo3d/blob/main/source/manifold.cpp 。论文Eq18明确C(x)=C*(x)-alpha*C*(x^t)，所有示例alpha=.95；Section3.6为防止已有硬约束误差在下一步一次纠正而注入过大动量。Section6称为类似Baumgarte stabilization的跨物理步误差纠正；alpha=1不纠正旧误差，可用额外不更新速度的post stabilization修正。故alpha=.95不是仓库自创或本身即实现bug，且AVBD本身不依赖DAT；前轮“关闭DAT不能照搬原松弛设置”仅是本地组合的实测建议，不应解释为AVBD要求DAT或alpha=0必然更正确。alpha=0完整测试改善穿透也不证明全场景稳定。

**新发现的重要实现差异**：论文Section3.2指出力截断时Hessian变零会妨碍优化，简单保守方案是力仍截断而Hessian不随截断清零。官方manifold.cpp:90–120中K由penalty构建，F法向被截断后仍无条件装配J^T K J。我们plane_store.py:70–85却用normal force>0门控整个接触Hessian（eta亦为0），这正对应前轮已观测的“法向力为0时刚度也为0”。因此深度松弛解释移位目标，但不能将outer两周期振荡直接归罪于AVBD本身；应先验证本地平面曲率门控与全局PCG组合。plane-contact主合同当前明确保留activity-gated curvature并拒绝过往constant零力曲率实验，未经用户授权不改变合同或生产。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-06 | high | 本地plane零法向力时清零曲率，与AVBD论文简单保守Hessian及官方3D参考实现不同；可能参与前轮outer开关振荡 | 论文3.2；官方manifold.cpp:90–120；本地plane_store.py:70–85；G1-DROP-05 trace | 在独立受控实验中只改曲率门控，保留alpha=.95，核验同状态振荡与完整场景；先记录与plane-contact现合同的差异，未授权不改生产 | open | |

### 2026-10-16 补齐零法向力分支的法向求解曲率

用户澄清：“我不是让你把稳定删掉 是让你把导数置0删掉”。前一消息被误读为删除深度松弛；该部分改动及临时AOT已撤回/重新构建，不能视作授权。
- [x] 仅删除零法向力时清零法向曲率的门控，覆盖平面宏和soft BSR装配。mesh/primitive已有保留法向曲率，不重复更改。
- [x] 保留深度稳定化、所有历史/持久化、法向/摩擦力公式、dual更新、残差及dual-state。
- [ ] 重建AOT，验证零力法向曲率与稳定化仍生效，G1跌落和Franka回归。

先更新plane-contact合同及runtime数学的求解曲率；不更改接触力或深度定义。既有G1/PCG未提交改动保持原状。

本轮误删已撤回，生产仅plane_store.py:plane_force和assembly/bsr/numeric.py:plane_diagonal两处：beta在零力分支保留kn，切向alpha与阻尼仍按力门控。旧深度/alpha参数/dual/收敛残差及其存储逐项恢复，mesh原有响应不改。没有新增kernel、buffer、同步或分支选项。

AOT423变体已重建。tests/check_contact_normal.py通过：斜法向、零力/非零力、mu=0/.5、alpha=0/.95、inactive行，独立公式核对力与求解曲率，证明稳定化仍生效；生产soft BSR的有/无活动plane差矩阵等于k nn^T（最大误差9.16e-5），无附加力。tests/body/check_operator.py --primitive及tests/performance/check_outer_gate.py通过。

相同G1地面隔离、DAT关、k0=1e5、alpha=.95、beta=1e5、20×10、各2s：

| dt(ms) | 修改前最大穿透mm | 修改后最大穿透mm | 修改后最大关节误差mm |
| --- | --- | --- | --- |
| 1 | 0.8711 | 0.9772 | 0.2130 |
| 5 | 45.2306 | 9.9386 | 0.7864 |
| 10 | 6.5314 | 0.2262 | 0.1814 |
| 20 | 11.6796 | 0.4113 | 0.2388 |

四组全部完成/error0；参数字典与修改前完全相同。此改变改善部分dt，不证明无穿透。

Franka 2fold固定保存输入、1260帧全部完成/error0/记录全有限，但**动作回归失败**：第340帧两指载荷均为0，后续第二次抓取也无载荷，第900帧布最高点仅9.05mm；历史pcg-balance/franka-final第900帧双指0.3845/0.7214N、最高103.99mm。不能将完整运行作为抓取成功。普通Franka45固定420帧输入，第303帧报17，completed302；复现count=[9369,774,17]、slotcap65536、search capacity262144，尚未定位具体容量错误来源。相同脚本进程内重建第二个Simulation复跑出现illegal memory access，属于失败诊断，未当作通过/未宣称扩大缓存已修复（262144原本也是自动值）。正在隔离构建改前仅两处不同的内核，核验是否为新增回归。

**隔离对照确认新增回归**：参考库`build/g1-drop/normal-reference`沿用当前完整manifest及所有未涉及的二进制，仅将assembly.bsr.numeric/model.body_local的10个变体替换为当前源码副本中这两处还原HEAD后的编译产物。其余既有PCG优化完全相同，ABI/参数签名不变。所需变体完成后停止了隔离全量编译；正式当前库此前已完整构建成功，不受影响。通过VERTEX_KERNEL_LIBRARY只对独立对照进程选择参考库，生产默认没有回退。

| 同版本同输入 | 改前 | 仅补零力法向曲率后 |
| --- | --- | --- |
| Franka cloth | 完成420帧，frame420左右指载荷0.3410/0.4763N | frame300两指0N，frame303 error17 |
| Franka 2fold | 完成1260帧，frame340左右指0.5457/0.3371N；frame900 0.3845/0.7214N | 完成1260帧但frame340及900两指0N，提前脱手/第二次未抓到 |

这证明当前修改对上述Franka回归有实际负面影响，不是仅仅与不同历史版本比较。未证明容量错误的具体写入点，也未证实脱手究竟由plane残留曲率阻碍运动、接触几何/历史分叉还是预算交互引起。没有私自关闭稳定化、增大预算、改变材料或加兼容分支掩盖失败。用户要求的门控删除已实现并留在工作区，未commit；生产可用性验收未通过。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-07 | high | 保留稳定化、仅去掉plane零力法向曲率门控后，G1部分dt改善，但Franka抓取退化、普通抓取error17 | old-normal-franka-cloth/old-normal-franka-2fold与normal-franka-*隔离同版本对照 | 在不改稳定化的前提下定位plane曲率对抓取位移/接触变化的影响及错误首次来源；当前不能宣布回归通过 | open | |

本轮最终生产源码仅plane_store.py、assembly/bsr/numeric.py两处门控（相对本轮入口）；tests/check_contact_normal.py新增针对性回归，plane-contact合同及runtime数学同步求解曲率。其余原有未提交改动保持不变。

### 2026-10-16 Franka零力法向曲率回归定位

用户要求“查原因”，保持稳定化；仅诊断，不改生产公式或合同。
- [ ] 隔离soft地面曲率与刚体地面曲率的贡献。
- [ ] 从相同物理状态重放，核验新增矩阵项、原有力、位移变化及脱手链路。
- [ ] 定位普通Franka error17的首次写入阶段，避免误称总接触容量不足。
依据plane-contact、local-only-pcg、pcg合同与runtime数学；G1-DROP-07保持open直到回归修复验证。

诊断结果（生产源码、稳定化、合同本轮均未修改）：

1. **soft plane曲率为此次抓取退化的主要来源。** 同输入前400帧的二因素消融：`hybrid-old-soft`只恢复旧soft BSR数值核、保留新body曲率，第340帧左右指0.43873/0.56377N，第一抓保持；`hybrid-old-body`只恢复旧body核、保留新soft曲率，第331帧起两指全零。全新曲率第333帧起全零。旧全参考300–399帧无两指同时零载荷。没有用400帧诊断冒称完整双折成功。
2. **同状态矩阵证据。** `replay_franka_normal.py`从旧参考库正常轨迹139帧末snapshot恢复，GPU捕获第140帧，分别替换old/new-soft/new内核函数；每组物理/历史/控制初态一致，20×5、RF、alpha=.95完全相同。首outer RHS、q、RF history逐位相同；完整有效稀疏矩阵差仅1279个soft z对角，每个增加1600N/m（FP32相加误差约1e-4），无非对角变化。某些不被当前行引用的系数槽存在差异，不将全buffer差异误解为有效算子变化。
3. **释放方向被近似曲率压低，不能归为内层PCG误差。** 1279个零法向力且PlaneActive存续的soft点，k=1600N/m，质量4.56e-6～1.83e-5kg、dt=1/120，k/(m/dt²)=6087～24349，中位12174。同一组点第一outer实际PCG正向z位移总和0.20514→0.012525mm。离线按生产BSR引用解码，独立SciPy FP64稀疏直接解，自由行残差5.76e-13/6.54e-13N；同组正向z位移总和仍0.38132→0.039207mm，下降89.7%。这些是1279点位移的总和，不是单顶点位移或整布抬升高度。有限20outer下该保守曲率抑制离面更新，改变夹持初态并最终提前脱手；不能说新加了实际地面吸引力，也不能说无限outer必然不收敛。plane检测存续margin1mm、接触radius0.5mm；零力曲率不仅适用于正载荷点，部分点因稳定化/投影零力也仍参与。这解释G1抑制往返有益、轻布料相同k却过硬的场景差异，未改变alpha或摩擦。
4. **error17不是总接触容量不足。** 对新库普通Franka完成302帧后捕获303帧，逐NativeKernel记录status。首bit1出现在`assembly.bsr.support.support_program('counts',False)`（trace index172），随后prefix置PCG error，再trial_step追加bit16。失败时角点条目总7158、plane774、pool524288、初始已留148672。顶点64需要65个条目，旧容量64，申请128失败；所有顶点仍仅64容量。分配树root为0，应该为15（至少可用262144连续块），有375616未占空间。并非65536接触cap被用完。
5. **已钉死独立的初始化编译错误。** 最小独立调用`operation('arena')(Tree,524288,8,148672)`无需任何模拟/接触，即得到root0，整棵树只有-1/0。`assembly/preparation_kernels.py:arena_program`源与TIR计算`31-clz(free)`，root应15；同编译设置生成CUDA把这项错误化简为`value=0`，且部分free区间表达式也错误化简。关闭TileLang cache重新编译仍复现，排除旧二进制/缓存污染。新曲率只改变轨迹并触发首次65条局部扩容；初始化缺陷早已存在，两者应分开修。尚未缩减到具体上游compiler pass，不能声称所有clz均有问题。

证据路径均在`build/g1-drop/`：`hybrid-old-soft/`、`hybrid-old-body/`、`replay-normal140/`（old/new-soft三组状态、首outer矩阵、FP64解）、`normal-failure-trace/`（labels.json/trace.npz/failed-allocation.npz/arena-tir.py/arena-generated.cu）、`inspect-arena-codegen.log`。复现脚本`diagnose_normal.py`、`replay_franka_normal.py`、`analyze_replay.py`、`solve_normal_matrix.py`、`trace_franka_failure.py`、`check_arena_init.py`、`inspect_arena_codegen.py`。生产运行与逐阶段采样全在GPU graph；SciPy仅作离线矩阵oracle，不回灌模拟。`git diff --check`通过。

- [x] 隔离soft/body曲率贡献。
- [x] 相同状态验证LHS/RHS、位移与抓取回归链路，另以FP64直接解排除纯内层PCG误差解释。
- [x] 定位error17首次来源并用独立初始化测试复现根因。

G1-DROP-07仍open：本轮完成原因定位，尚未设计/实施避免轻布料离面更新受抑制的修复，不把诊断当作修复通过。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-DROP-08 | high | 接触索引arena初始化被编译为错误的空闲等级0，空间充足仍无法首次扩容，引发1后继16 | 初始化独立oracle期望root15/实际0；禁用cache重编译源码/TIR与生成CUDA不一致；Franka303顶点64申请65条失败 | 用TileLang可正确生成的表达实现现有初始化语义，补独立容量/分配器及完整Franka回归；不扩容掩盖错误，不改变分配策略 | open | |

### 2026-10-16 按用户纠正继续定位真实脱手原因

前轮把线性更新受抑制直接解释为错误压住/主要脱手原因，因果结论过强，撤回该判断。曲率改变、同状态位移变化与消融结果仍是测量事实，但不证明新轨迹不物理；精确线性解不是非线性接触力平衡的验收。用户要求继续查。
- [ ] 记录脱手前真实接触几何、法向/切向力、摩擦限值与相对滑移。
- [ ] 核验冻结输入、装配及dual历史更新一致性，区分实现错误与现有模型下的滑脱。
- [ ] 给出可复现证据和仍未确定的边界。稳定化与生产公式保持不动。

本轮新增测量（不再把位移缩小本身当成错误）：

**记录与对照。** `trace_grasp_forces.py`使用新/旧隔离库，先GPU推进80帧，再捕获81–340帧每帧最后outer的装配前端状态与dual后端状态。记录live row对应的完整IDs/weights/history/geometry/packed inputs、trial/anchor、body pose、RHS/dx和physical prior。诊断记录上限4096，实测新124/旧144，未截断；轨迹与原新/旧录像记录一致。`trace_grasp_outer.py`从新轨迹331帧末记录332帧全部20outer，并记录材料贡献、惯性目标、plane状态。CPU只在图执行完后做独立分析。

**实际滑移，而非记录被删。** 第280→331帧，新轨迹左指刚体顶点1940对同一个布三角(42,83,82)的接触，在布料参考坐标中的位置移动2.6332mm；旧轨迹同一指顶点1940对持续三角(42,84,83)仅移动0.0240mm。这测的是材料坐标中的接触位置变化，不是把夹爪整体平移当滑动。新轨迹左指280及331帧仅一个有正法向载荷的接触，旧331帧8个。此数量与真实几何关联，不能仅凭数目判去重错误。夹持附近固定9顶点(41,42,43,82,83,84,123,124,125)的邻接三角，331帧最大主拉伸新1.3505/旧1.0840；是局部最大值，不是整布平均应变。

**真实摩擦限值。** 第300帧新轨迹两指法向载荷合计0.63579N，切向力模长合计1.01726N，恰好达到各点mu*fn上限总和1.01726N（mu1.6）；旧轨迹法向合计0.94024N、实际切向0.44816N、上限1.50439N。比较的是接触点切向模长之和，不是合力模长。已有实际滑动和局部饱和，不能解释成“完全漏算摩擦”。

**332帧失效链。**
- 第一outer左侧主接触同一身份仍在；继承法向lambda0.325761N，k1600N/m，冻结depth=-0.075602mm（已分离），响应法向约0.2048N，端点后该主接触lambda0.16798N，另一个左侧接触0.03404N。
- 第二outer主接触身份与lambda继续存在，没有清空历史；depth=-0.092592mm，lambda+k*depth约0.01984N，端点dual后左指全部零力。未以“力为零”直接删除slot。
- 右侧短暂承担更多力，随后法向载荷逐轮下降、切向饱和；第18轮端点只剩0.003103N，第19轮装配时由于分离gap约0.016655mm而响应归零。第19轮顶点82的向下RHS=-0.388869N，其中材料项-0.389097N、惯性项+0.000228N、接触项0；该处没有plane项。此次大向下更新有明确材料恢复力来源，不是凭空产生的向下接触力。
- 第20轮仅指尖边缘弱接触，右指合计0.03187N；333帧两指无载荷。这是失载与拉伸回缩的直接链路，不是某个发布阶段把整批接触直接删掉。

**装配核验。** 独立按材料incidence累加12分量贡献、按packed contact的四个权重散加力，加入相同状态的质量惯性和plane力，第332帧全部20outer所有soft RHS最大误差1.1128e-7N。冻结packed力相对FP64重算公式81–340帧最大差5.48e-5N；未发现接触力漏装或符号/权重错误。该核验验证装配对应生产材料力，未声称独立证明材料能量/所有非线性步骤物理准确。

**同状态反事实。** 保持新轨迹331帧末全部状态，只在下一帧换回旧10个曲率相关核，左指仍第2轮失载，右指20轮末仅0.01520N。说明不能将当轮脱手直接归为新增plane曲率；此前形成的夹持/滑移状态已很关键。完整从初始用旧曲率能保持抓取，不等于临时切回能挽救已滑动的状态。

**尚未证明的部分。** 新旧第一次夹紧形态已在约130–150帧分叉（140帧cloth最大z新0.57569mm/旧8.51585mm），随后出现不同接触支撑、滑动和拉伸。上述证据无法仅凭新轨迹脱手就断定其非物理；也不能仅凭公式/装配吻合就证明其为正确物理解。早期形态分叉中物理非线性与有限预算/近似切线的贡献未被独立分离，G1-DROP-07继续open。本轮不再把“k比惯性大”列为已证明的脱手错误根因。

**另一个数值敏感点，未作为本次根因。** 全程端点history对FP64公式最大差2.836mN发生在229帧contact(1944,44,85,84)：FP64 depth=-1.31e-10m，在0两侧可能因FP32舍入选择不同稳定化分支；k*alpha*c0=2.839mN，解释该差值量级。原稳定化按depth正负选择是否减alpha*c0，存在分支敏感性；这不等于已经证明新轨迹滑脱由此造成，也未修改用户要求保留的稳定化。332帧关键失载gap为数十微米，与这一近零分支案例分开。

产物：`build/g1-drop/forces-new/`、`forces-old/`、`forces-new332/`、`forces-new332-oldcurvature/`；分析脚本`analyze_grasp_forces.py`、`inspect_release.py`、`decompose_grasp.py`。首轮重捕获既有Graph对象被API拒绝，改为独立新Graph后全部完成；未把失败尝试算通过。除持久记录外本轮未改生产文件或合同，`git diff --check`通过。

- [x] 记录真实法向/切向力、摩擦限值与相对材料滑移。
- [x] 核验冻结输入、soft装配及关键端点history链路，无丢失力/直接清空历史证据；近零分支数值敏感点单独记录。
- [x] 明确直接失效链、同状态反事实和尚未确定的早期成因。

### 2026-10-16 系统性接触粘滞与持久化范围核查

用户要求查：旧零导数是否掩盖持久化问题、补回法向曲率后是否暴露系统性接触粘滞。沿用G1-DROP-07，仅诊断，不更改生产公式、稳定化或dual-state。
- [ ] 核对plane/mesh/primitive的历史保留、实际力、求解曲率、episode重置与退役条件。
- [ ] 构造全程严格分离且无接触力的物理等价对照，检查搜索范围内接触记录是否仍改变运动。
- [ ] 量化Franka已有轨迹中零力正间隙接触的曲率与寿命，区分明确缺陷与尚未证明的脱手因果。
依据plane-contact/contact-storage/local-only-pcg/pcg合同、runtime数学；不将诊断成功记为生产回归修复。

用户随后纠正：不以法向刚度归因；要求只在力非零时重置持久化系数，并测试排除未重新检出且已离开检测gap的历史接触。按此缩小本轮工作：法向刚度公式不变，实验单独隔离，生产不采用；实验合同contact-persistence-gap-experiment.md。
- [ ] 去掉几何刷新和endpoint近零gap续期，仅正法向力重置已有episode；新生仍初始化1。
- [ ] 历史几何超出原检测margin后不再仅凭episode保留，沿用现有发布/退役。
- [ ] 独立AOT验证寿命转换及Franka完整2fold，不把完成运行等同于抓取成功。

截至用户纠正前的隔离测量留作事实，不作为新一轮归因：9点悬空弹性片、mu/阻尼/重力0、20x5、dt1/120，初始距地5mm、接触radius2mm；第一帧20outer所有plane乘子/力为0，trial=anchor。中心弹性回缩无地面5.77047um、旧plane5.77047um、新plane1.86311um；同一新plane只把检测margin10mm改4mm即与无地面60帧逐位一致。静态mesh障碍第一帧20outer力全0、最小冻结gap2.99988mm，margin10mm回缩0.45449um、margin4mm5.77047um且恢复无障碍对照；29–53个零力记录episode全1。这不证明Franka脱手由刚度造成。试探性inner50额外诊断在第一帧error16失败，未作为有效轨迹/正确性证据；标准20x5六组全部error0。原始数据和脚本在build/g1-drop/separated-*、probe_separated_plane.py、summarize_separated.py。

Franka332帧同一身份(2140,7561)，四点(42,82,1939,1940)，20outer力一直0，gap0.02169–0.25928mm，每轮发布episode1→endpoint0.9→下轮发布1；证实范围内反复续期确实发生。340帧最后outer25个live记录全部零力且正gap0.0641–0.4950mm，episode全1。此机制在旧mesh/primitive中也存在，不是本轮才新增。

实验结果（两处生命周期规则；法向刚度/响应公式、稳定化、DAT、PCG预算未改）：

- 隔离源码`build/g1-drop/persistence-gap-experiment/src`，重建18个相关AOT变体，其余复用当前默认库；assembly.bsr.numeric/model.body_local/solver.pcg_kernels二进制SHA与当前默认完全相同。默认src与默认build/native/artifacts没有被实验替换。修改只有persistent_contact不再距离续期且超margin不保留，以及finish_slot_point仅fn>0续期。
- 对照`persistence-reset-experiment`仅做force-only renewal，保留原超margin按episode存续；用于区分用户两点的贡献。
- `check_persistence_gap.py`通过单world和8个独立world：首次warmstart k200→198；范围内刷新保持episode0.4而非1；正力恢复1；已分离但接近零gap且零力时0.02→0.018；GPU graph内4轮endpoint+refresh保持0.5×0.9^4且记录仍在；超margin即使episode1也直接退役，free_count恢复16/error0。8world的当前PCG分组为8个独立单world batch，未冒称一次W8 kernel覆盖。
- 实际Franka332帧20outer共596条endpoint样本（481条零力），episode逐条严格满足正力1、零力pre×0.9，最大误差0。输出`persistence-gap-forces332`。

| 相同保存输入/20x5 | 340帧左/右指载荷N | 340帧布最高点m | 900帧左/右指载荷N | 全程状态 |
| --- | --- | --- | --- | --- |
| 当前生产规则 | 0 / 0 | 0.103873（已脱手下落） | 0 / 0 | 1260/error0，但两次抓取失败 |
| 只改力非零才续期 | 0.590927 / 0.368244 | 0.152717 | 0 / 0 | 1260/error0；第一次不再提前脱手，第二次未成功 |
| 同上且超gap排除历史 | 0.610202 / 0.363735 | 0.152372 | 0 / 0 | 1260/error0；第一次不再提前脱手，第二次未成功 |
| 早前旧法向参考 | 0.545725 / 0.337114 | 0.153486 | 0.384506 / 0.721371 | 1260/error0，参考 |

两项实验在400帧仍有双指载荷：只改续期0.975894/0.490357N，两项一起1.081602/0.559541N。第一抓提前脱手能够通过仅改持久化续期消除，不能把本次改善归于调整法向刚度；超gap排除不是该改善的必要条件，是否在其他运动中必需未由本次对照证明。两项一起第140帧布最高0.554mm仍接近当前生产0.576mm，但第一抓已保持，故早期形态差本身不能当作提前脱手的充分解释。

第二次抓取仍未恢复，约500帧后的落布形态与旧参考不同；未进一步把它归因于刚度/材料/摩擦，亦未声称整个fold已修复。普通Franka cloth附加回归仅完成236帧，在237帧error17（当前生产303帧error17）；本次没有重新逐kernel定位237帧，不能未经核对把它直接等同于G1-DROP-08已知分配器根因。两项实验不能被视为生产验收通过。

产物：`persistence-gap-franka-2fold`、`persistence-reset-franka-2fold`、`persistence-gap-franka-cloth`、`persistence-gap-forces332`、`persistence-experiment-comparison.json`。命令：以VERTEX_KERNEL_LIBRARY指向对应隔离库运行`tests/performance/profile_scenes.py --case franka_2fold --record --output ...`；规则测试`build/g1-drop/check_persistence_gap.py`；汇总`build/g1-drop/summarize_persistence_experiment.py`。实验源码与库保存在build下，生产路径未加开关、kernel或buffer。

- [x] 核对plane/mesh/primitive历史、力、曲率及续期规则，记录观测；按用户纠正停止用刚度作为归因。
- [x] 独立严格分离对照与Franka零力续期测量已完成，未当作完整脱手根因证明。
- [x] 用户两项寿命规则已在隔离库实现并通过状态转换测试。
- [x] 完整2fold对照及额外普通cloth回归已跑，失败与未解决部分如上。
- [ ] G1-DROP-07仍open：第二抓及完整生产回归未修复；G1-DROP-08仍open。没有commit或默认切换。

### 2026-10-16 第二次抓取失败与初始化的关系

用户质疑“非得关掉初始化才能让第二次抓取成功”。前轮两项持久化实验均未关闭新生episode初始化或plane预测初值；不存在已经验证“关闭初始化是必要条件”的证据。仅诊断，保持两项实验及生产公式不变。
- [ ] 明确用户所指初始化；同时定位第二抓是否建立过实际接触与载荷。
- [ ] 比较同一保存控制下指头与布料空间位置，区分未抓到、夹紧后滑脱及历史/出生异常。
- [ ] 根据测量决定同状态对照点，不凭第二抓失败直接归因初始化。

用户已澄清“初始化”是笔误，实际指“持久化”。前轮force-only续期/超gap排除均保留持久化；本轮不关闭持久化。继续定位第二抓是否真正建立接触，不能将失败解读为必须关闭持久化。

诊断结论与对照（没有关闭持久化，也没有修改生产）：

1. **完整新轨迹的第二抓是未建立双侧夹持，不是已经夹稳再被持久化破坏。** 两项寿命修正轨迹700–849帧，只有736–739及741–745帧左指短暂受力（峰值31.4284N），右指始终零载荷；746帧后双指载荷均零。第780–840帧闭爪/保持阶段，按完整表面离线VT双向最近点与EE段距核验，距离约7.18–7.79mm，明显大于margin1mm/radius0.5mm。第800帧两指VT最小7.23367/7.25342mm、EE最小7.23924/7.24876mm；旧参考对应VT约0.50080/0.48773mm、EE约0.49540/0.51092mm。上述几何诊断测VT/EE距离，不冒称一般穿透网格的连续碰撞证明。
2. **位置差发生在先前落布和第二抓接近过程中。** 固定第二抓目标patch的9点在第500帧平均位置：旧(0.566464,-0.159296,0.016249)m，新(0.563795,-0.168539,0.007426)m；即尚未第二次接触时已不同。第800帧新局部最近布点z约0.503mm，手指最近表面z约7.754mm；旧fold布片仍折起位于手指可夹范围。新轨迹接近过程中左指曾单侧短暂触碰，不能写成“从未检测到任何接触”。固定保存的joint targets没有根据此次落布重新规划；这能解释直接抓空，却尚未解释落布差异的全部物理/数值成因。
3. **保留持久化可抓起的同状态反例。** 用既有旧法向参考生成第700帧，保存全部capture tensors及run.state；同一physical/history/controller状态分别用参考库和两项寿命修正实验库新捕获图，继续到1000帧。没有挪动布、重置历史、改控制、关闭持久化、改参数或预算。新实验库使用当前未门控的法向曲率。第810帧双指载荷参考0.510308/0.734529N、实验1.416576/1.293746N；第900帧参考0.384506/0.721371N、实验1.266553/1.276940N，布最高点分别103.991/109.914mm。实验1000帧仍0.493289/0.302583N且布最高157.966mm。两组都completed1000/error0。该反例证明第二抓并非必须关闭持久化才可成功；不代表实验从第0帧的整个双折回归已成功。

来源：`analyze_second_grasp.py`、`check_second_edges.py`与`second-grasp-geometry.json`、`second-grasp-edges.json`；同状态脚本`replay_second_grasp.py`，产物`replay-second700/{reference,persistence}.npz`与summary.json。运行前缀参考库命令`VERTEX_KERNEL_LIBRARY=$PWD/build/g1-drop/normal-reference PYTHONPATH=src .venv/bin/python build/g1-drop/replay_second_grasp.py --output build/g1-drop/replay-second700`。完整推进与采样仍GPU graph；CPU只作事后几何/数据分析。

- [x] 用户澄清实际指持久化，而非初始化。
- [x] 确定完整实验轨迹第二抓有单侧短触碰，但闭合时抓空；量化VT/EE距离与落布位置差。
- [x] 同一700帧前状态、保留完整历史与持久化、使用当前法向响应可以完成第二次夹持和抬升；否定“必须关闭持久化”的必要性判断。
- [ ] G1-DROP-07仍open：从头运行的落布/第二抓差异未修复；不能据此宣告完整fold通过。G1-DROP-08未改。

### 2026-10-16 状态驱动双折与当前回放用例审计

用户要求先查再回答：既然之前改成基于状态，为何依赖开环一致性？只审计，不修改控制路径。
- [x] 找到原状态规划的触发、输入及执行位置。
- [x] 核对近期测试的实际控制器、输入buffer与GPU读法。
- [x] 用保存的实际控制目标核验是否真的重新规划，纠正回归结论的适用范围。

**原功能存在，但最近测试没有接入。** `examples/franka_fold.py:258-266`在第601帧使用`positions[-1]`（本轮第600帧接受状态）调用`second_fold`。`:108-160`根据当前布料moving/receiving patch位置与grasp_offset重新计算抓取目标，再经FK/IK生成601帧以后的关节目标。这是阶段切换时基于状态重新规划，不是每帧连续跟踪布料。git blame定位该入口来自0a5c5707（2026-10-06）。旧函数仍是NumPy/SciPy/CPU规划，在当前仓库里保留但未接入GPU DeviceRun；本轮没有运行旧脚本或宣称它与现有Tensor API完全兼容。

**近期基准替换了入口。** `tests/performance/profile_scenes.py:30-46`加载保存的model.npz与motion.npz，直接构造`RecordedJointTrajectory`，根本不调用second_fold；该路径在7fbc8c9d（2026-10-15）已存在。`model/control.py:BoundTrajectory`只绑定时钟、预录目标、机器人pose和重力补偿资料，没有布料状态输入。`model/control_kernels.py:joint_drive_program`sampled分支只按clock索引targets[frame]。PD和实时重力补偿仍使用机器人状态，但不会按本轮布料位置更新抓取目标。不能把“GPU实时反馈/真实物理状态”混称“基于当前布料状态重新规划”。

**实际数据核验。** `old-normal-franka-2fold`与`persistence-gap-franka-2fold`的trajectory-0.npz中，601–1260帧controls[:,:,0]均逐位等于保存motion.npz的joint_targets转float32；最大差0。两条布料运动不同但目标完全同一份，确认不是只是源码看起来固定。700帧同状态重放也继续使用这份固定目标，不是状态规划功能测试。

纠正前轮结论口径：固定输入回放中“第二抓抓空”是事实，但它不能替代原先基于本轮600帧布料状态的双折功能验收；不能据此要求接触修复必须维持旧落布轨迹。G1-DROP-07的第二抓功能验收目前缺正确控制入口，应先恢复阶段状态规划再判断。固定输入回放仍可用于明确标注的性能/算子对照，不能冒称已执行状态驱动双折。建议将该规划以GPU实现接回DeviceRun，遵守既有HPC图执行不回CPU约束；这只是建议，本轮未授权实现/未改变生产。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| G1-FOLD-CONTROL | high | GPU双折基准绕开第600帧实际布料状态的第二折规划，复用旧目标导致新落布形状抓空；不能当作状态驱动任务验收 | examples/franka_fold.py:258与profile_scenes.py:30；两个近期轨迹601–1260控制目标逐位等于保存目标；新闭合时距离布7.2mm | 将原阶段状态规划接入GPU DeviceRun后重做完整功能验收，不靠关闭持久化或要求旧轨迹一致来迁就保存目标 | open | |

### 2026-10-16 跑原状态规划流程并生成视频

用户要求“跑原来的，生成视频看看”。本轮运行原examples/franka_fold.py的second_fold规划：第600帧读取本次实际接受布料状态，重新生成601帧以后目标。物理模型和第一折输入沿用保存基准，采用已测试的两项持久化修正隔离库、当前法向曲率、20x5与RF；不关闭持久化。原规划是一次CPU/SciPy阶段规划，此次复现原流程不冒称GPU规划已实现；两段物理推进各自由GPU图运行。
- [x] 从0跑到600，调用原second_fold；核对新目标确实来自本轮布料状态。
- [x] 持续同一仿真状态跑到1260，核验完整状态/第二抓载荷。
- [x] 用保存的真实轨迹生成完整双折视频，检查关键帧后交付。

已完成物理推进：`build/g1-drop/run_original_fold.py`加载保存的相同model及第一折输入，在同一Simulation/同一个GPU图完成前600帧，直接调用原examples/franka_fold.py的second_fold，原位上传更新后的目标后继续660帧。没有重置/替换物理或历史状态。前0–600帧与persistence-gap-franka-2fold逐位一致；601–1260帧实际控制目标逐位等于本轮新规划目标的float32值，不再等于旧目标。规划输入保存为planning-input.npz。

本轮第600帧source patch均值(0.563804,-0.168873,0.007722)m，重新生成hand target(0.564026,-0.170972,0.121244)m，IK最大残差2.57e-9。所有1260帧完成/error0/坐标全有限。第810帧两指4.059011/1.683924N；900帧0.518927/0.982011N、布最高98.652mm；1000帧1.367074/0.658310N、布最高146.320mm；1080帧释放开始时0.212395/0.025382N。完整输出results/franka-state-replan-20261016。本轮证明按当前状态规划后可以建立第二次夹持并抬升，不将其冒称所有材料/折叠质量指标已通过。

渲染初稿使用既有render_scene.py全景+固定近景；为覆盖两次不同位置的夹持，最终改用同一depth renderer与夹爪跟随近景的临时wrapper render_original_follow.py，仅重绘同一保存轨迹、不重跑或修改物理。曾试用Numba加速绘制，但环境NumPy2.3不兼容Numba，导入即失败，未改依赖；已使用原绘制实现。不存在生产计算改动。

最终video.mp4已生成并核验：H.264、1440×720、316帧、10.533333秒，物理时间播放，左侧全景/右侧夹爪跟随近景。已查看280、900、1260关键帧；第二次夹持抬升可见，最后释放后布落在台面。视频呈现真实轨迹，不据此宣告所有折叠质量验收通过；GPU规划接入与其他未决问题仍保持open。

### 2026-10-16 同材料恢复原导数归零视频对照

用户质疑抖动，要求核验材料并以同参数恢复旧导数归零跑一遍。只授权隔离实验，不改变生产。沿用上一视频的两项持久化修正、20×5 RF、dt=1/120与第600帧实际状态重规划；唯一算法变化为平面零法向力时的法向曲率恢复旧门控。网格/primitive历史及接触响应不变。参考合同：plane-contact.md、contact-persistence-gap-experiment.md；既有数学runtime.md。
- [x] 核验保存模型及材料参数与上一视频/旧双折基准一致。
- [x] 构建只恢复旧平面导数门控的隔离库并运行1260帧。
- [x] 生成相同视角完整视频并记录对照结果，不将外观变化直接归罪于材料。

核验：两视频及保存基准model.npz的SHA256均为3cfc487b729fdd7edaf0440d777bc07f9282415aa4e06f6b0f0b8eb54901c18f。E约1MPa、nu=0.25、厚度0.2mm、密度800kg/m³、膜阻尼时间6.6667e-7s、弯曲阻尼时间5e-6s，与configs/franka/fold-cloth.json一致；这是原双折专用半刚度配置，不冒称与所有历史视频材料相同。

隔离库build/g1-drop/persistence-gap-zero-derivative/artifacts从persistence-gap实验manifest起步，只替换normal-reference的10个assembly.bsr.numeric/model.body_local变体；其余条目含持久化内核不变。已核对normal-baseline源码与persistence-gap源码两处差异仅为平面beta的零力门控。没有修改生产或默认库。复用run_original_fold.py，输出results/franka-state-replan-zero-derivative-20261016，1260帧/error0/坐标全有限；第600帧实际状态重新规划，900帧双指1.988693/2.603068N，最高99.302mm。第一阶段实际位置目标完全一致；第二阶段按各自状态重规划，不能声称第二阶段目标相同。实际controls含实时重力补偿，不能对整个数组要求相同；初次全数组一致断言失败后改为核验位置目标字段。

全程视频1440×720/316帧/10.5333s，查看280/900/1260关键帧；comparison.mp4将两视频夹爪近景并排，左保留导数、右恢复旧零力门控。原始位置二阶时间差RMS（包含真实加速度、碰撞与振动，非纯振动指标）第一折180–419帧为0.290744→0.259318mm，第二夹紧804–839帧0.367944→0.426691mm，第二折840–1079帧0.472697→0.440788mm。因此不能声称归零让所有阶段波动消失，抖动原因仍未钉死。第二折旧组1000帧双指零载荷；上一视频1039–1058帧双指零载荷，完整夹持质量仍不能凭抽样成功宣布通过。comparison.json记录定义及原始数值。

### 2026-10-16 新旧视频抖动核查

用户要求解释当前视频为何相对旧成功视频抖动。沿用数学算法诊断流程，只收集证据，不更改生产或材料。
- [x] 对齐旧视频、轨迹、模型、控制和播放采样。
- [x] 用保存状态量区分真实布料/刚体运动与渲染/跟随相机效应，定位最早异常阶段。
- [x] 对有证据的可疑变化作隔离验证，报告确定原因与未确定部分。

用户强调目标是布料抖动。指标只统计1681布顶点，不包含机器人。旧网页franka-fold链接到franka-fold-old-normal/release-clearance，151帧/30fps/5.0333s，同为实际速度；其前600帧q/pose/control与franka-double-fold/run1一致。材料、首次抓取目标、dt、RF和20×5一致。固定相机三路对照build/franka-jitter-audit/fixed-camera-comparison.mp4（140–300每4帧；左历史、中旧门控、右保留导数）使用同一投影，无跟随。240帧静图及完整解码核验通过。

布顶点二阶时间差RMS，181–300中心帧：历史0.087910mm、新0.231771mm、恢复旧门控0.122056mm。包含真实加速度和碰撞，非纯振幅；不能称历史绝对零波动。

已确认机制：零力平面接触曲率拖延脱离，在检测margin处突然卸除。新轨迹顶点656在238帧z=1.643982mm、239帧6.326mm；历史同点230–238帧平滑从4.068mm抬升到20.444mm。238帧第2轮z=.5326mm、fn=0、active1、kn1600；第2–19轮多次dz仅.02–.05mm。第19轮z=.9923mm，第20轮z=1.032mm，超1mm检测margin使active0，dz突增.612mm。第一轮材料向上力+.087934N；最后一轮仍有材料+.063342N、惯性-.000081N、平面及mesh接触0，RHS+.063262N。这里是数值切线限制位移，不是接触产生了真实向下吸力；不归因摩擦漏算或建议单纯加刚度。

同状态干预：两组237帧以前positions/poses/controls逐位一致；238首轮pre q/pose、物理prior及完整RHS一致；按统一ID对齐后接触payload（含历史）逐位一致。只换旧平面门控，第2轮dz从-.0077变为1.0065mm，结束z从1.643982变为10.790038mm。说明同一已滞后状态下卸去无力曲率会立刻释放，不能将该单步更大位移冒称全程修复。无干预探针逐位复现视频至238；两组force探针也各自逐位复现视频至300。初次误对含post阶段的整包断言一致失败，另一次未对齐接触行的断言失败；最终核验pre阶段及按ID对齐数据，两项都通过。原始trace与causal-summary.json保存在build/franka-jitter-audit。

剩余差异的时间范围：10月12日fold-control-centered在181–299范围RMS=.125588mm，13日dynamic-rows-accepted-ordinary=.147341mm，本次旧门控=.122203mm，历史=.087656mm。三者材料、dt、预算和前300位置目标一致；模型NPZ数值数组相同，metadata差仅新增空primitive/convex_parts字段及13日capacity262144→0。剩余运动差早于本次持久化修改；这只是缩小范围，不证明旧改动根因。既有franka-coacd-performance记录里的舍入/DAT敏感性不能直接充当本次剩余抖动的因果证据。生产未改，修复及剩余根因仍open。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| FOLD-JITTER-01 | high | 零力plane曲率拖延布料脱离，检测边界突然解除产生跳动 | 同状态238帧顶点656，trace及causal-summary.json | 设计一致的单边活动状态/切线处理，保留历史；不靠检测margin决定无力约束 | open | |
| FOLD-JITTER-02 | medium | 恢复旧门控仍与历史布运动有差异 | 10月12/13日及当前同目标同材料轨迹；metrics.json | 继续定位既有接触/DAT/装配变化，不能调材料掩盖 | open | |

### 2026-10-16 区分假粘滞与zero gate全布抖动

用户明确两项独立现象：保留导数产生假粘滞；zero gate仍有布料整体往复。继续只诊断布料。
- [x] 量化zero gate布料的整体/空间分布运动，不能用单点弹起解释全部。
- [x] 对齐运动突变与接触合力、摩擦滑移，区分已证实和相关性。

zero gate保存轨迹264–269中心帧，|z二阶位移差|>.1mm的布点依次413、546、506、314、486、503个；平均z二阶差依次-.12321、-.15540、-.10869、+.01194、+.07689、+.12022mm。确认空间范围广且方向反转，不能用单个顶点离地事件代表全部。该阈值是诊断统计，不是误差标准。

同状态264帧对照：zero-frame264逐位复现此前视频至264。另一组从相同zero-gate库运行到263，只切换10个平面响应消费者为保留导数版本，再运行一帧。263以前positions/poses/controls逐位相同，首轮地面合力均.490384N。zero gate在20轮内9349次布点法向受力/零力切换，482点切换>=10次、单点最多15次；保留导数组总926次、>=10次的点0、最多7次。zero gate地面法向合力第14–18轮依次.223776、5.754497、.415853、5.694612、.454795N；保留组最后5轮.143025、.159632、.169245、.161886、.163643N。这里是每轮试探状态响应，不能当作跨物理帧真实外力脉冲或宣称单步实验已消除全程振动。原始数据zero-frame264两组trace/assembly和zero-gate-chattering.json。

已确认zero gate会出现地面接触受力状态反复开关；保留导数抑制这一数值切换，但前轮实验同时证明它会拖延脱离，故不是可接受的完整修复。264帧材料内力全布求和约0（独立重建RHS），不是材料凭空生成净外力；这不排除材料传波/阻尼参与。夹指同阶段存在摩擦饱和和相对滑移，尚未独立确定它与地面切换对全程可见振动各自贡献。不能把这两项观察升级为已找到所有抖动根因。生产未改。

FOLD-JITTER-02保持open，证据新增同状态zero gate的地面活动状态反复切换。应查单边响应与步长/接受位移的一致性，不能简单二选一或增大材料阻尼遮盖。

### 2026-10-16 核查衰减系数重置与布料抖动

用户要求核查衰减系数重置。
- [ ] 区分episode续期、新接触初始化与每步warmstart，核对现行视频实际规则。
- [ ] 追踪抖动帧的episode跳变，作同状态仅阻止已有episode回到1的隔离对照。
- [ ] 报告对地面活动状态反复切换及布运动的影响，保留因果范围。

上述重置核查结果（隔离诊断，生产未改）：
- [x] 区分三个入口：旧几何近距离续期、endpoint续期、新生初始化；与每物理步AVBD warmstart系数分开。当前视频隔离库已经删除几何续期、endpoint仅fn>0续期，未删除出生episode=1。plane没有此episode。
- [x] 同状态264帧只阻止已有episode的endpoint回到1：70次续期变0，plane高频切换顶点482→476，总切换9349→9165；布二阶位移差RMS .106954→.098682mm。基准探针逐位复现视频，干预前263帧逐位一致。
- [x] 从240帧相同状态连续抑制至300：241–300布二阶差RMS .145949→.151762mm，没有总体改善；该指标含真实加速度，非纯振幅。只否定“阻止受力续期足以消除当前运动”的判断，不排除其他重置。
- [x] 核对跨刷新而非endpoint的重置：264帧基准及endpoint冻结组各有7次上一轮已存在ID重新出生，零乘子变零乘子而episode回1。旧gap保留实验仍有10次，不是隔离消除此路径的有效实验；不能把其单帧运动降低冒称修复。
证据：build/franka-jitter-audit/renewal-summary.json、renewal-interval-summary.json、rebirth-summary.json。初次探针误挂owner.outer_finish（实际为None）在运行前失败，改挂实际b.contact_slots.finish后完成；控制探针不改状态并逐位复现。

### 2026-10-16 沿Git追踪衰减重置与身份历史

用户要求“沿着git记录排查”。范围：只审计提交、旧记录及已有GPU轨迹；不改生产/合同，不把代码可疑机制直接认作全部布抖动根因。
- [x] 定位episode初值、续期、衰减以及力/曲率加权的引入提交。
- [x] 对照旧成功版本与统一身份版本的历史归属变化，区分重命名/提取宏与语义变更。
- [x] 将当前重置事件对齐旧问题记录，保存具体ID/slot/episode轨迹。

| 提交 | 日期 | 经源码diff核实的变化 | 对本次问题的意义 |
| --- | --- | --- | --- |
| 9b72057 | 2026-10-04 | 引入episode初值1、衰减.9、阈值.01；几何小于margin恢复1，endpoint近gap或fn>0恢复1；episode同时乘力及法向曲率，mesh零力仍保留法向曲率 | 这些规则并非最近新增 |
| 0a5c570 | 2026-10-06 | 旧双折版本已包含以上规则；write_slot_contact通过find_slot按kind/left/right查旧历史 | 不能仅以“有重置/有零力mesh曲率”解释为什么旧视频正常、新视频异常 |
| 59fa873 | 2026-10-14 | 统一最近特征ID替代旧父VT/EE身份和浮点响应匹配；persistent producer把旧slot提供给刷新后的key，publish仅按当前key的获选owner决定延续或出生 | 引入当前这条“历史跟随支撑改键，原ID重检后冷启动”路径；该提交为多日累计合并，不能再靠Git分出内部实验先后 |
| 后续源文件整理 | 2026-10-14至16 | 已追踪stage_response旧/新owner优先规则及出生episode1；保留此链路 | 不是单凭git blame文件移动日期判断引入时间 |
| 当前未提交平面改动 | 2026-10-16 | plane_store/numeric等消费者取消零力法向导数门控 | 与episode重置是不同变化；plane没有episode；当前旧门控对照仍存在布运动差 |

Git命令依据：git show 9b72057 -- src/vertex_lab/tile_contact_slots.py src/vertex_lab/tile_contact_persistence.py；git show 0a5c570:src/vertex_lab/tile_contact_geometry.py；git show 448c14d:src/vertex_lab/tile_contact_geometry.py；git show 59fa873:src/vertex_lab/tile_contact_dedup.py；git log -S'old_same' -- src。a960c98抽取endpoint/response宏、37cfa31抽取出生分配函数，均保留相同episode表达式，不能当作新重置规则。

**旧记录已明确发现而未解决同一现象。** franka-coacd-performance.md“持久化与槽位变动原因”（约2857行）记录密集frame1200的20轮中21次已有ID重新出生：20次旧slot带历史改键、1次合并失去owner；ticket contact-existing-key-rebirth保持open。59fa873提交说明最后也明确“已有ID重新出生的历史归属疑问仍open”。这是此前已知风险，不是本轮新发现且已修复的问题。

**当前264帧复核给出同一条实际链路。** 对renewal-control每轮post和下一轮pre按Keys两列精确整数ID对齐，找到7次重新出生。7次原slot均仍在当前live集合、episode与上一轮post逐位相同、几何support不变，但key已改变；排除“只是退役后空槽复用”的解释。例：第9轮末ID(126,1990)在slot27，episode=.43046713；第10轮pre该slot27带相同episode及support(1990,2269)变为ID(1990,2269)。原ID(126,1990)由另一support(126,7655)重新检出，在slot139出生，episode=1；原ID前后乘子均0，k均1600。其他6次同样旧slot保留episode，新slot回1。完整表保存在build/franka-jitter-audit/rebirth-carrier-audit.json。

这纠正前轮“旧slot退役再出生”的表述：本例是历史随支撑的最近特征变化转移到另一个ID，同时原ID从另一几何支撑重现并冷启动。实现符合当前carrier转移条款，但该条款不能保证“同ID一直可检测便持续沿用它此前的衰减历史”。这会绕过仅fn>0允许续期的实验限制。接触矩阵也受episode影响，所以零力重置仍可改变求解；不能将这种数值约束直接叫作实际吸引力。

**因果限制：** 已定位此机制的提交范围及具体零力重置实例；尚无只消除此历史转移/重生的同状态干预，不能认定它解释全部布抖动或此前plane延迟脱离。旧父身份算法也可能发生代表切换/历史冷启动，未证明旧版完全没有同类事件。单纯关闭受力续期已测试且不足以消除运动；旧gap保留也未消除重生。FOLD-JITTER-01/02及原contact-existing-key-rebirth继续open。本轮只更新证据记录，无生产改动。

### 2026-10-16 按版本直接重测布料运动

用户要求“直接沿着版本重测”。
- [x] 隔离导出旧成功基线附近、统一身份前后及当前提交；不改变工作区生产实现。
- [x] 固定保存的模型、第一折目标、dt1/120、20×5RF，重新推进而不是仅比较旧存档。
- [x] 核验真实导入路径/库及旧视频的old-normal-new-tangent差异；记录任何必要的隔离适配，不能冒称未修改提交。
- [x] 同窗口量化全布运动、生成必要视觉证据，定位版本区间；未证实因果项保持open。

版本重测完成：以上四项检查完成；原布抖动修复ticket仍open。独立目录build/franka-version-retest，9组各600物理帧全部完成/error为空；另有初始360帧两组预检。所有本轮改动仅该忽略目录及诊断记录/实验范围，没有生产源码改动。

**输入与来源核验。** 同一results/franka-double-fold/run1/model.npz及第一折motion，20×5RF、dt1/120、contact capacity262144、旧cache容量1048576和slack.001。每帧同一历史gravity_efforts函数从本轮pose计算ff，固定同一position/velocity targets；所有版本target/velocity差0。旧4提交只将tile_math的membrane_tangent_coefficients换为已采用的old-normal-new-tangent，避免把当时主分支PSD法向当成旧成功视频。源文件逐一与git show核验：0a5c570/f574d1b/37cfa31/448c14d只有该材料宏差异，59fa873/1bbf9a2无已跟踪源码差异。原始6提交SHA和修改列表见source-provenance.json。

旧版按本提交的JIT/development入口重编译；59fa873另外从其自身CUDA源码构建其BSR库。HEAD由自身TileLang声明重新离线构建423variants，运行时桥接源码与HEAD逐字节一致；未使用脏工作区的物理算子。不将不同版本初始化/编译及逐帧诊断墙钟当性能比较。replay_legacy.py断言实际package导入目录；历史fixture导入不能覆盖包来源。HEAD与59fa的全600帧逐位一致进一步核验移植后算术路径。原0a5c570材料适配重测全部600帧q/pose/control与旧视频保存轨迹逐位一致，确认基线真实可复现，而非只近似匹配旧曲线。

统一统计：1681布点，中心帧181–300，二阶时间位移差的向量RMS，单位mm；包含真实加速度/碰撞，非纯抖动幅值。首次差异栏是逐位差异，不是可见异常发生帧。

| 重测版本 | 完成步数 | 首次q逐位差异帧，相对旧视频 | 布二阶差RMS mm | 结果 |
| --- | --- | --- | --- | --- |
| 0a5c570，10/6旧双折材料变体 | 600 | 无 | .087909985 | 全q/pose/control逐位复现旧基线 |
| f574d1b，10/7 | 600 | 89 | .140809238 | 最早测试到运动统计升高的提交；单点位置差超过.1mm从97帧开始 |
| 37cfa31，10/11 AOT迁移 | 600 | 1 | .125509739 | 同样不复现旧轨迹 |
| 448c14d，10/11恢复burst源码 | 600 | 1 | .125509739 | 与37cfa31全q/pose/control逐位一致；本脚本仍走该版本默认native路径，不能当作该提交可选burst性能测试 |
| 59fa873，10/14累计合并 | 600 | 1 | .147123129 | 包含统一ID/BSR等整批修改，不将此数值差全归统一ID |
| 1bbf9a2，10/16已提交HEAD | 600 | 1 | .147123129 | 与59fa873全q/pose/control逐位一致 |
| working-zero，近期旧plane门控实验库 | 600 | 1 | .122056244 | 重跑q逐位复现近期zero视频前600帧 |
| working-retained，近期保留plane导数实验库 | 600 | 1 | .231771390 | 重跑q逐位复现近期retained视频前600帧 |
| f574d1b只回退DAT发布余量 | 600 | 无 | .087909985 | 全q/pose/control重新逐位复现旧基线 |

**最早变化的隔离因果证据。** f574d1b增加mesh DAT的FP32 directed gap扣减8e-7*publication_scale，以及FP64修复gap扣减8e-7*scales[h]。尺度为max(length_scale,两端参考坐标绝对值)，本米制小场景为约.8µm发布安全余量。它改变DAT接受步长，不是改变接触半径、材料或者episode常数。仅回退上述两处到0a5c570写法，其他f574d1b变化全部保留，600帧q/pose/control各自最大绝对差0，与旧基线逐位相同；原f574d1b首次第89帧分叉。差异文件f574d1b-publication-margin.diff、完整结果counterfactual-result.json。这钉住的是这次历史版本分叉及其后运动改变，不能把所有现代版本差异或全部可见抖动都直接归因于这两行。

**当前关联边界。** 当前/59fa mesh DAT已经把同样扣减改为条件触发：gap*(1-dat_gamma)<8e-7*scale才扣减；并非仍无条件执行f574版本。当前与旧版另有其他历史改动，所以历史回退成功不等于当前直接删该项即可恢复旧轨迹或符合全部DAT安全要求。本轮未删除生产安全余量。持久化ID重生风险继续存在，但无法解释早于统一ID改造的这次差异；近期plane保留导数造成延迟脱离的已证实机制仍独立成立。

原始汇总metrics.json（含各时段、质心、最大值）、pair-equality.json、video-replay-equality.json。固定相机四路视频versions-first-lift.mp4：旧参考、10/7、10/14、HEAD；帧140–360每4步、30fps、56帧、1.866667s、960×800、H264，实际仿真速度。240帧静图视觉核验与ffprobe通过；后两路相同符合逐位一致结论。视频只展示第一抬升窗口，不冒称覆盖600帧全部或第二折。本次测试覆盖完整第一折600帧，不包含第二次状态规划与抓取。

### 2026-10-16 追踪可见闪烁对应的大幅运动来源

用户否定仅凭微米余量解释可见闪烁，要求继续查。只诊断，生产未改。
- [x] 从实际帧间布位移/速度及面法向变化选取运动突变，区分真实运动和渲染外观变化。
- [x] 分离预测、PCG试探、DAT接受及commit写回，验证探针逐位复现保存轨迹。
- [ ] 检查对应接触力/活动状态/历史跳变，说明大幅运动来源与仍未证实的因果链。

用户补充“也要检查是否是franka注入的这种抖动”：
- [x] 对齐指令、实际夹爪表面运动、布运动及outer内刚体修正。
- [x] 从完全相同的物理/接触历史状态，比较动态原轨迹、固定刚体、规定平滑刚体运动；明确停止运动及改变顺应性的干预边界，不把冻结后变化直接归为机器人抖动。

### 2026-10-16 可见运动阶段探针及Franka注入对照结果

仅诊断；没有修改生产代码。新增实验/探针位于build/franka-motion-stage；实验边界记录于contact-persistence-gap-experiment.md。

完成前述检查：实际运动/法向扫描、预测→PCG→DAT→commit的逐阶段验证、Franka指令/实际表面运动对齐、同状态刚体边界及初猜对照均已执行。接触机制追踪获得局部链路，尚未确定全部抖动的唯一根因，FOLD-JITTER-01/02仍open；不能将检查完成等同修复完成。

**阶段探针。** trace.py在GPU用设备帧号记录每帧21次DAT及20轮PCG，zero记录260–271，retained记录290–301，两者完整prefix+记录段均逐位复现对应视频。记录段所有帧最终trial==anchor，commit位置==anchor，写回velocity==(新q−旧q)/dt逐位一致；DAT接受位置符合anchor+fraction*direction，仅浮点舍入误差。第264帧末16轮soft trial与anchor重合。观察到的大位移已经存在于PCG试探和预测速度，不是在DAT接受或commit额外放大。这不否定更早DAT限制改变状态及后续接触分支。

frame-scan.json：181–300帧旧/zero/retained三组均无相邻物理帧三角法向翻转超过90度；面积/静止面积最小值约.718/.908/.857，无面片塌缩迹象。renderer以abs(normal·light)调亮度，无正反面颜色翻转。确有保存几何的毫米级运动，不能只当渲染闪烁；这些检查也不能排除所有像素走样。

**明确区分两处运动。**
1. zero第265帧，最大二阶位移差出现在布点3：3.570698mm，紧邻夹爪。点3直接mesh接触装配力所有20轮均0，位移由系统耦合/材料力传入。第3→4轮该点膜力z从−.04033变+.03984N，弯曲力约+.0033N，主要变化来自膜力而非弯曲力。此为迭代状态，不能当作真实时间内力脉冲。
2. retained第292帧点1312位于地面附近，离最近指头顶点约278mm。前11轮trial z由.5913mm到.9729mm、plane active=1、plane实际力0；第12轮z=1.0074mm超出1mm检测范围，active=0，PCG向上修正由前一轮.0345mm变.6588mm。该轮膜力+.07925N、弯曲+.00478N。第293帧相邻点1313第一轮膜力+.59847N、弯曲+.02249N；越过1mm后同样解除剩余曲率。是已确认的零力保留曲率延迟释放链路的另一实例，仍非负吸引力。冻结机器人后点1312在292帧二阶差4.4476mm（基准3.4488mm），说明本次已存状态可在不继续驱动机器人时释放；冻结引入急停，不能据此排除机器人此前加载的历史影响。

**Franka实际运动检查。** 第265帧指头表面最大二阶位移差.083087mm，旧成功视频同帧.0805mm，布则3.570698mm；控制目标/目标速度原先已核实完全相同。指头最终轨迹没有同量级突跳，但该帧动态预测到最终指头表面最大差.652337mm，20轮指头表面累计修正路径最大1.286527mm。因此仅看物理帧端点平滑不能排除内部接触迭代的影响。

**同状态对照。** robot_controls.py先原样推进zero到264、retained到291，保存所有捕获存储和run state；每个分支恢复相同状态再继续16帧。动态控制组逐位复现保存视频；所有实验prefix逐位一致，error0。刚体固定组实际平移保持0差，规定轨迹组实际刚体平移精确匹配目标，四元数归一化仅FP32舍入量级。规定边界会去掉顺应性，故另加仅换初猜、仍保持动态刚体的隔离组。

下表“首帧最大差”为全布max||q[n]−2q[n−1]+q[n−2]||，不是振幅；窗口RMS同样含真实加速度。zero首帧265，窗口265–280：

| 干预 | 首帧最大差 mm | 点3首帧差 mm | 窗口RMS mm |
| --- | --- | --- | --- |
| 原动态路径 | 3.570698 | 3.570698 | .241378 |
| 固定当前机器人姿态（急停） | 5.115305 | 5.115305 | .324760 |
| 规定为原动态视频的刚体端点姿态 | 1.068866 | .119517 | .271771 |
| 规定为上一步速度的恒速平移/恒角速旋转 | 1.051611 | .160005 | .167695 |
| 仍动态，只用原端点姿态作为刚体初猜 | .451506 | .147101 | .088439 |
| 仍动态，只用恒速外推作为刚体初猜 | .439605 | .141650 | .280411 |

初猜对照**不改变**BodyMode、质量/惯性、关节约束/控制、接触规则、软体状态、迭代数。用原端点作初猜属于离线oracle，不是可用的在线修复。只换恒速初猜首帧改善，但16帧RMS反而稍高，故不能宣称已解决或可直接部署。

retained窗口292–307原动态RMS .397908mm，固定.359259、规定原端点.528239、恒速.526921；各干预没有统一消除运动。不得把zero局部改善推广为全部问题都由机器人驱动或用运动学机器人就能修复。

**保持动态，仅换初猜的接触核验。** trace_robot_contact.py再次从264相同状态各跑265一帧，原组逐位复现dynamic，干预组逐位复现guess_replay。两组20轮BodyInertia逐位相同，首轮soft inertia target及old_q逐位相同，控制输入差0。独立重建RHS使用材料element forces、真实published contact Inputs[8:11]按四端权重散射、plane及惯性，误差FP32舍入量级；不是将RHS残差冒称独立接触力。
- 原第3轮126个live contact，其中53条指头–布；净指头力(-5.16587,+4.63312,+7.71306)N，模10.37513N。
- 初猜对照第3轮82个live，其中33条指头–布；净指头力(+.07362,−.09277,+1.85525)N，模1.85902N。
- 原20轮净指头力峰值10.37513N，对照峰值3.79956N。对照个别顶点力仍可更大，不能说所有局部力均降低。
- 最终两组指头表面最大位置差仅.020275mm；恒速初猜组相对基准.012702mm。布点3的二阶差却从3.570698mm降到.147101mm。

这证明该次布突变高度依赖刚体初猜和刚柔接触的迭代路径，最终指头运动接近也不足以保证布响应接近。可观察链路是：初猜→不同接触集合/响应→局部膜力变化→布运动改变；未隔离确定是具体哪个接触历史/稳定化更新有错，也未证明全部差异都非物理。不能继续把0.8µm余量直接称为可见闪烁的幅值来源，亦不能只用“没收敛”代替上述具体机制。

证据：analysis.json、stages.npz、parts-*.npz、robot-summary.json、各robot/guess分支status.json和trajectory、contact265{,-guess}/trace.npz及assembly.npz、force-parts.npz、finger-forces.json。生产改动未发生；保留原有工作区改动。

### 2026-10-17 继续追踪第265帧接触更新

用户要求“查”，延续上轮定位：
- [x] 对齐原路径及仅换刚体初猜组每轮接触ID、历史、几何和实际装配力，分解10.38N来源。
- [ ] 定位最先发生变化的更新，区分真实接触几何变化、历史转移/重生及迭代历史累积。当前已隔离第265帧关键写入，最早错误及其他峰值尚未钉死。
- [x] 对具体候选作同状态隔离验证，未验证的原因保持open，不用控制轨迹平滑或收敛统计替代机制。
诊断仅写build实验及本记录；生产源码、材料、主合同不改。

#### 2026-10-17 第265帧历史写入隔离结果

接触分解和同状态隔离已完成；本帧因果链被缩小，最早错误、完整布抖动机制及修复仍open。源码比对表明现行dual-state-local-pcg合同第4–6步本就要求trial上AL更新并保留trial历史，不能把“trial历史不同于anchor”本身直接判为实现违约。本轮没有生产改动。

**10.38N分解。** 原第3轮净指头–布法向力(-.6591,5.0199,.4285)N，切向力(-4.5067,-.3868,7.2845)N；向上的大部分响应来自摩擦。该轮53条指头–布接触，其中22条ID上一轮存在，31条ID上一轮不存在；后31条刷新后lambda均0，因此不能全部指责旧历史被复制。当前slot编号重用不能单独证明历史carrier转移。全部力来源可由trial几何、lambda、k、episode和Coulomb投影独立重建，最大单分量差约4e-5N（FP32运算与CPU高精度重排差），没有读错slot/非有限数的证据。

在固定该轮几何/episode/k条件下离线把全部lambda置0，净指头力仍有7.6471N，保留法向历史但去掉切向历史则9.0923N（原10.3752N）。说明该轮力峰不能全部归为历史假力；当前trial几何也产生很大响应。这是冻结算子的代数分解，不是重跑轨迹。

**具体历史形成。** ID(1982,7561)，角点(41,42,1939,1940)，第2轮pre是新零lambda，episode1,k1600。固定本轮法向与权重：
- pre trial法向分离.480751mm，接触半径.5mm；
- PCG后trial分离.343126mm，depth .156874mm，稳定化量.007309mm，因此本轮更新法向lambda≈.239305N；
- 同一PCG后经DAT接受的anchor分离.569223mm，在接触半径之外，同一旧lambda下投影法向力为0。
原endpoint写入lambda=(-.218980,.182295,.261236)N；下一轮相同ID保留历史、法向小幅旋转，normal lambda≈.239310N，再加当轮几何项.236054N，响应fn≈.475364N。此例没有episode续期跳变（一直1）、没有历史借给别的ID、也没有法向翻转。k增长.15686，相对1600不足.01%，不是刚度暴增。

**精确单次干预。** 从264帧相同状态继续265，先按原路径完成第2轮PCG、原endpoint和DAT。恢复紧邻endpoint之前的mesh历史，使用同一冻结几何/物理prior、同一原投影律在accepted anchor上重算一次，只保留指定分量。原中间历史被撤销，非双重推进。plane、joint及DAT不替换。全量和分量对照的前两轮q/trial/anchor/pose逐位一致；截至第2轮pre的全部contact数据按完整ID排序后逐位一致（slot行顺序/编号不构成物理差异）。各组prefix至264及第265控制输入逐位相同。正常对照均error0。

| 第2轮唯一被替换的历史内容 | 第265帧全布最大二阶位移差 mm | 点3二阶位移差 mm |
| --- | --- | --- |
| 原路径 | 3.570698 | 3.570698 |
| 全部历史按anchor求值 | .331018 | .252356 |
| 只替换lambda3，k/normal/episode仍原值 | .422491 | .232928 |
| 只替换切向lambda，保留原法向lambda并按其Coulomb上限投影 | 3.576249 | 3.576249 |
| 只替换k与episode，lambda仍原值 | 3.504913 | 3.504913 |
| 替换法向lambda，原切向lambda投影到新法向载荷的摩擦锥 | .582336 | .564652 |

“法向”组必然同时改变允许的切向上限，不能叫做法向变化而所有摩擦力不变。lambda/normal/tangent三组第2轮post的k及episode与基准逐位一致；lifetime组lambda与基准逐位一致。前4轮都替换全部历史的额外对照为.374441mm，没有比单次替换显著更小。

该分解支持：第265帧的主要历史敏感通道是法向载荷及其规定的摩擦上限，不是单纯切向历史累加、episode重置或k增长。它改变后续接触迭代和局部膜力，最终可使布运动产生毫米级差别。全历史替换后第3轮指头合力仍8.83N而运动突变已大幅减小，故不能只用接触力峰值大小判定是否抖动。

**反例/适用范围。** 在原轨迹270帧相同状态，对271帧也只替换第2轮法向历史及相应摩擦锥：prefix逐位相同/error0，最大二阶差3.230195→3.229460mm，几乎不变。该单次干预不是通用修复，也不能证明全部运动都来自同一次更新。生产依然保持trial更新；没有关闭持久化，没有调整材料/刚度/迭代数。必须继续区分其他帧的触发轮次与材料释放、地面延迟脱离等已独立观察到的机制。

**诊断工具修正。** 首个history265-second在DAT后直接重调endpoint时误用已被DAT覆写的Counts[1]，触发PCG诊断status16；该运行无效，不能解释为该物理干预失败。随后保存原endpoint的Counts快照作为专用诊断输入重调，history265-second-valid及分量组均正常。原生产调用顺序没有这个工具错误。所有有效结论只使用-valid或后续版本。

证据：build/franka-motion-stage/contact_events.py及contact-events.json；trace_accepted_history.py；history-summary.json（各组位级一致性、力分解、运动指标）；history265-{second-valid,first4,lambda,tangent,lifetime,normal}/与history271-normal/；对应日志保留完成/错误状态。history271-normal是反例，不隐去。

### 2026-10-17 用户纠正：约300帧悬空布的可见波动

用户明确不关注夹爪附近毫米级局部突变；目标是约300帧已经悬空的布的肉眼可见波动。之前265帧结论不能代替这个问题。
- [ ] 逐帧核对260–340窗口，明确悬空且远离夹爪区域，比较旧成功、zero及retained视频几何。
- [ ] 追踪该区域的空间/时间传播与速度、材料力；区分整体运动和布形状波动。
- [ ] 核对机器人运动、夹爪载荷及地面脱离事件是否向悬空区域输入波动；仅据同状态对照或时空证据判定，不以局部峰值冒充全布机制。
生产代码不变；记录、绘图和诊断位于build/franka-airborne-wave。

#### 2026-10-17 悬空区域核对与地面导数同状态隔离

本轮完成280–330的固定区域可视化、280–320逐outer力分解和同状态地面导数隔离。上方260–340完整窗口、全部载荷传播的检查仍未全部完成，不将局部实验称为全问题解决。生产代码未改。

**区域与指标。** 在旧成功、zero、retained三条轨迹中取共同306个材料顶点：各自在280–330全程离地超过3cm、离最近指头代理顶点超过3cm。固定相同材料点和相机，不以每帧重新挑点或相机跟随制造差异。比较每点q[f+1]−2q[f]+q[f−1]的向量RMS；这是运动变化指标，包含真实加速度，不是振幅或纯数值误差。空间图显示retained在地面剥离前沿附近交替变化，并延伸到长期悬空区域；区域质心会抵消部分相反相位，不能只用质心判断布形波动。

**同状态因果对照。** switch_plane.py按原retained推进到279，保存全部捕获存储与DeviceRun状态。基准继续至330，逐位复现原视频；另一组恢复完全相同状态，仅切换10个现有装配函数至旧plane零力导数gate版本，再继续330。没有改变材料、dt、20×5迭代、mesh接触历史规则或控制目标/速度日程；重力前馈仍按各自实时状态计算，不能声称后续所有力矩逐位相同。另从249完全相同状态重复同一干预。所有运行error0，prefix逐位相同，两个retained基准均完整逐位复现。

| 300–320帧，共同306点 | 向量二阶位移差RMS mm |
| --- | --- |
| 旧成功轨迹 | .122209 |
| 当前retained基准 | .402552 |
| 相同279帧状态，只切换plane零力导数处理 | .126259 |
| 相同249帧状态，只切换plane零力导数处理 | .113251 |
| 从头zero轨迹 | .097125 |

279干预使目标悬空区域的指标降低68.6%，249干预降低71.9%。这已把地面零力保留曲率与约300帧悬空布运动建立直接干预联系，不能再只用第265帧夹爪局部跳变解释用户目标。该实验用于定位，不代表批准恢复旧gate作为生产修复。

**悬空区域力来源。** zero/retained两组阶段探针280–320的全部prefix及窗口位置逐位复现视频。306点所有20轮plane active均0。按真实材料element forces求和并扣除惯性后，RHS未解释分量最大分别5.42e−9N、1.30e−8N，没有可辨认的直接接触力贡献。末轮材料力每点RMS分别.000504N、.000770N；末轮装配RHS分别.000406N、.000674N。这是末轮更新前装配量，不能当成最终收敛残差。结合292/293地面点零力仍保留曲率、过检测margin后释放的已确认链路，结果支持地面延迟脱离改变材料响应并影响悬空布；尚未独立分离真实时间内材料传播和隐式全局求解耦合的各自贡献。

**反证：265局部修补不能代替目标解释。** 从zero264相同状态，仅265第2轮替换法向历史及对应摩擦锥，随后266–330恢复原graph。该干预虽大幅降低265夹爪局部跳变，但共同悬空区300–320向量指标.09713→.09808mm，基本不变；280–299反而.20118→.27274mm。故之前局部敏感性不是目标波动的充分解释或修复。从头zero在更早270–285仍有波动，其剩余来源本轮未钉死，不能声称所有波动只来自plane导数。

**产物。** build/franka-airborne-wave中的regions.npz、motion-summary.json、air-motion.png、spatial-dd.png、forces-summary.json、switch-metrics.json及switch249/switch279的status与轨迹。airborne-comparison.mp4为固定相机280–330每2帧、15fps、4倍慢放，三个面板为旧成功/retained/279同状态地面导数切换；橙色为共同悬空区域。视频ffprobe及完整解码通过，不是完整fold视频。normal265-once保留局部历史单次干预的反例轨迹。

### 2026-10-17 拆解悬空波动传播过程

用户要求“拆解传播过程”。延续同一问题，保持生产算法不变，查阅plane-contact、dual-state-local-pcg、local-only-pcg及RF合同与数学参考。
- [x] 从279相同状态的地面导数干预，定位第一轮位置、矩阵、RHS及PCG位移首次差异。
- [x] 按材料拓扑距离拆分地面源点、相邻单元和共同悬空区的材料力、位移与跨帧速度变化。
- [x] 区分同次PCG全局归约/隐式耦合与后续材料状态传播，记录可证实链路及未分离的因素。

#### 传播分解结果

trace_propagation_run.py仅增加GPU只读探针；retained280-system逐位复现原retained-stages的全部首帧位置、RHS、材料力、PCG位移；switch279-stages完整prefix与280–320逐位复现之前switch279/zero轨迹，两个运行error0。诊断脚本最初使用exec生成TileLang定义时，源码定位误读包装文件而编译失败；改为生成独立实际源码后通过，失败版本没有参与结果。拓扑统计排除了edge_indices中−1边界占位，不将其当节点。

**起点是第280帧第2轮矩阵，不是新的力。** 第1轮两组trial、anchor、RHS、全部element forces、plane历史、PCG位移及接受位置逐位相同。第2轮仍有相同位置、RHS和RF历史；47个地面点的法向力已投影为0但plane active=1。解码实际BSR后，仅这47个节点的z对角项有约−1600N/m差异（FP32存储误差），与按plane状态独立识别的47点完全一致；没有其他矩阵项变化。共同悬空306点距这些源点3–11个材料邻接，median6；这里的邻接包括膜和弯曲单元完整支撑，不仅三角边。

| 第280帧outer | 源点接受位置差RMS mm | 相邻材料点差 mm | 悬空区差 mm | 悬空区膜力差RMS mN | 弯曲力差mN |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | .181608 | .076939 | .000891 | 0 | 0 |
| 3 | .272332 | .141496 | .036545 | 1.70977 | .00854 |
| 4 | .359962 | .213071 | .085892 | 1.74885 | .04205 |
| 10 | .863993 | .628917 | .526216 | 1.33979 | .10445 |
| 20 | 1.787182 | 1.364846 | 1.283713 | .93498 | .10501 |

表中位置是本轮更新后，力是本轮组装前；是两分支差值而非振幅或误差。先出现位移差，下一轮依新形变算材料力才出现膜力差；第3轮悬空区RHS差1.70955mN，膜力差1.70977mN、弯曲.00854mN，惯性目标该物理帧内未变。这解释了没有直接接触的悬空区如何在同一物理帧内改变响应。20轮不是20个物理时刻，不能将这种传播换算物理波速。

**全局标量通道与稀疏耦合通道分开验证。** 从实际第2轮BSR、预条件器、RHS和RF方向做FP64离线同公式回放，末位移与GPU的悬空区RMS差仅1.86e−8/2.59e−8mm；全系统最大分量差1.00e−6/1.58e−6mm，远小于待解释的位移差。RF seed系数由.4673702变.4675042，第一步PCG alpha由1.213898变1.212402，即使远节点还没有通过稀疏矩阵邻接读到源点，归约标量也会改变它们的更新。这不是物理波传播。

离线继续固定所有RF/PCG标量为retained组数值，仅使用改变后的矩阵和预条件器：205个距源点超过4邻接的悬空点，4次PCG后的差从3.4231e−5mm变为严格0；其余101个近悬空点仍有.0015304mm差（普通回放.0015497mm）。整个306点差.00089078mm，固定标量后仍.00087925mm。因此首次分叉中可辨认全局标量通道，但近区稀疏材料耦合保留了绝大部分响应。该冻结标量是离线因果分解，不能改成生产求解器，也不能把一次线性回放的比例推广为全部后续帧的成因占比。

**跨帧存入速度/预测。** 第280帧提交时悬空位置差1.283713mm，由同一旧位置通过v=(q_new−q_old)/dt写成.154046m/s速度差。第281帧惯性目标差2.567426mm，满足Δtarget=2Δq280−Δq279，最大分量核对误差2.98e−8m。随后281/282帧位置差3.20343/4.66591mm，第281帧首轮材料力差1.856mN。这是上一帧接受位移进入速度和下一帧目标，再与材料力共同作用的明确跨帧通道；不表示每帧差异必然翻倍或所有速度都非物理。

持续切换会继续改变其他地面点的释放与后续历史，不能把300帧全部变化归给280第2轮一次事件。此分解解释已确认的地面导数干预如何影响悬空区，尚未提供物理真值判定或完整修复；原问题票保持open。从头zero更早的波动仍是未解决项。

证据：build/franka-airborne-wave/{propagation-summary.json,propagation-detail.json,linear-propagation.json,propagation-parts.npz,linear-propagation.npz,propagation-breakdown.png}；两个first-system.npz保存真实第280帧第2轮系统（文件名first指首次分叉，而非第1轮）；trace_propagation_run.py、propagation.py、linear_propagation.py、propagation_detail.py保存复现步骤。生产源文件未修改。

**单次事件反例。** switch_once.py只在280第2轮装配切换地面导数，后续outer恢复retained，281–330恢复原捕获graph。prefix279逐位相同，330帧完成/error0。悬空区280帧末位置差.310759mm，300帧位置差1.744263mm，说明一次干预确实留下跨帧影响；但300–320二阶位移差指标仅.402552→.370426mm，311–329反而.398221→.620015mm。持续切换则分别.126259/.166516mm。因此不能把目标波动全部归给首次280事件或宣称只修那一轮就解决；持续改变后续地面释放行为才在已有对照中稳定降低这两个窗口的指标。此结果不证明其他单个事件均不重要，也不证明唯一物理成因。证据plane280-outer2-once/status.json、trajectory.npz、single-event-metrics.json。

### 2026-10-17 地面延迟释放与拉伸能核查

用户要求“查地面释放是否因为粘滞而形成了拉伸（能量注入）”。沿用数学算法开发技能的证据流程，生产代码与物理定义不改。
- [x] 按实际膜能量与弯曲能量计算同状态地面导数对照的弹性能、应变及动能，验证能量梯度与已有材料力。
- [x] 检查延迟释放前后的局部拉伸、压缩、弹性能及速度变化，区分膜能增加与实际拉伸。
- [x] 核对外部接触做功和可测能量收支，区分延迟储能/释放与额外数值注能；无法闭合的部分明确列出。
参照plane-contact、dual-state-local-pcg合同及membrane-tangent、per-color、runtime数学参考。诊断仅写build/franka-airborne-wave及本记录。

#### 储能与功核查结果

**能量定义与验证。** 从实际保存模型的rest inverse、面积、膜系数与铰链系数，在FP64对保存位置作离线审计。由生产梯度积分的膜能相对单位静止态为A0/2[mu(sigma1−sigma2)^2+(mu+lambda)(J−1)^2]；把后项按J大于/小于1拆为面积扩张/压缩，只为诊断分类，不改变材料。弯曲能为k*rest_length*(theta−theta0)^2/2。能量有限差分梯度最大误差6.25e−11N；加回实际metric阻尼后，280帧20轮逐元素膜力与GPU记录最大差2.65e−7N，RMS2.74e−8N。280/292/300/320末轮的弯曲力核验最大差3.57e−9N。因此不是把切线二次型冒充真实弹性能；原PSD近似切线并非精确能量Hessian。

**同状态对照明确存在额外面内储能。** 两组279帧状态相同，膜能均3.490662mJ。以下为300帧实际布状态，switch只改变后续plane零力导数处理：

| 量 | retained | switch279 |
| --- | --- | --- |
| 全布膜能mJ | 3.351817 | .452348 |
| 其中畸变项mJ | 2.207639 | .313580 |
| 面积扩张项mJ | .997290 | .127111 |
| 面积压缩项mJ | .146888 | .011657 |
| 主拉伸率95分位 | 2.8292% | .9951% |
| 弯曲能mJ | 2.556391 | 1.703414 |
| 动能mJ | .821820 | .743689 |

膜能约7.41倍，不只是压缩或弯曲导致统计增大；有明确主拉伸增长。但膜能包括畸变与面积变化，不能全叫纯拉伸能。249更早切换在300的膜能.530628mJ、拉伸95分位1.0677%，也支持该结论，而非仅279突然切换的瞬态。

**第一处分叉表现为阻止松弛。** 47个地面零力点的邻接三角片在280第1轮后膜能205.73059μJ，两组相同；第2轮保留曲率后205.71084μJ，仅减少.01975μJ；切换后130.27097μJ，减少75.45962μJ。该处平面实际力为0，两组RHS相同；保留曲率在这一轮没有直接增加这些单元的能量，而是大幅限制已有变形释放。279→280最终该区域膜能101.012→156.149μJ，切换组则降到54.545μJ；持续机器人动作和后续材料耦合让滞留组保持更高变形。

**实际释放事件的局部证据。** retained292点1312在第11轮前z=.972853mm、plane active1、fn0；第11轮后z1.007386mm。第12轮因超过1mm检测范围active变0，邻接面片膜能从49.11470降至37.51307μJ，最大主拉伸从9.85594%降至8.39093%，点z升到1.666156mm。释放前后这些邻接面片的面积压缩能均0，面积比均大于1，故这一局部事件是拉伸/畸变能释放，不是以压缩冒充拉伸。第1轮局部最大主拉伸13.055%，膜能79.156μJ；释放过程并非所有outer单调卸载。outer是求解阶段，不能据这一下把全部能量差指定为同等动能增长。

**端点功审计。** trace_energy.py只读记录每帧最后一轮前/后的接触ID、权重、历史和plane状态；两组280–320完整轨迹逐位复现既有同状态实验/error0。接触拓扑在该末轮更新前后不变。无接触阻尼且无area缩放，因此endpoint新lambda给出用本轮旧历史在新trial投影的力，mesh乘本轮更新前episode；plane使用本轮active mask，避免把inactive残存lambda算成力。布的最终trial与anchor逐位一致（刚体代理重发布最多1.19e−7m舍入差）。独立以真实Inputs散射并加材料、plane、惯性重建更新前RHS，最大差4.67e−8N；有载荷的外部刚体仅8/9两指。

功采用最后一轮冻结历史的端点力点乘整帧接受位移，是离散端点功，不是已知连续时间轨迹上的精确积分。280–320累计量：

| 离散账目mJ | retained | switch279 |
| --- | --- | --- |
| 夹爪对布接触功 | +59.0873 | +17.2689 |
| 地面接触功 | −3.38585 | −6.04619 |
| 布自接触功 | −.21503 | −.06114 |
| 材料阻尼功 | −.00820 | −.00129 |
| 布机械能增量（弹性+动能+重力势能） | +5.50552 | +1.12508 |

两组控制目标日程相同不表示实际夹爪接触功相同；接触力与布/刚体响应会变化。该端点口径下滞留组有更多来自夹爪的正功，地面净功为负；不能将更高的储能解释为地面直接做正功。

进一步用r=m(g−(v_new−v_old)/dt)+f_elastic+f_damping+f_contact，把Δ机械能分解为接触/阻尼端点功、−r·Δx、−m||Δv||²/2和ΔU+f_elastic·Δx（弹性能有限步积分差）。代数核对最大8.14e−19J；这只验证账目恒等式，不是独立物理正确性证书。retained的−r·Δx在全部41帧为负，累计−31.92448mJ；switch累计−7.70871mJ，其中12帧为正。retained积分差累计−17.17588mJ，速度变化项−.87235mJ；switch为−2.03739/−.28909mJ。因此在此明确的离散口径下，没有看到retained靠该未平衡项净注能，不能把能量增大一律归为数值凭空生成。也不能推广为全部接触历史/连续物理能量严格守恒，尤其端点接触功不是连续功，有限步材料项也包含离散误差。

结论范围：已确认假性滞留限制松弛并留下额外拉伸/畸变储能，检测边界处释放。现有功证据更支持外部夹爪做功被额外储存、延迟释放；“地面直接正做功或凭空注能”未得到支持。原波动与修复票仍open，生产代码未改。

证据：build/franka-airborne-wave/energy.py、energy-summary.json、energy-series.npz、release-energy.json、trace_energy.py、energy-forces-{retained,switch}/endpoints.npz与status.json、energy_balance.py、energy-balance.json、energy-force-validation.json及ground-stored-energy.png。诊断最初对全部几何代理要求trial==anchor失败，核对差异仅在刚体代理重发布舍入；改为对本能量账对象1681布点验证逐位一致，没有改变仿真或忽略布点DAT差异。

### 2026-10-17 零力曲率的KKT解释

用户要求从KKT分析原因；只解释并核对当前代码，不改变主合同/数学定义/生产实现。
- [x] 区分候选检测范围、法向投影活动分支和接触历史存续。
- [x] 对照法向KKT线性化、投影AL导数与当前额外矩阵项，说明假性滞留机制及适用边界。

以平面有效gap g=n·x−rho>=0、法向反力p>=0表示，正常KKT为grad Phi−J^T p=0、p*g=0（Phi含惯性/材料，摩擦等其他项可加入站立方程）。严格分离g>0,p=0时，互补条件线性化g*delta p+p*J*delta x=0给出delta p=0，不约束离开表面的delta x。这里p是法向反力，不混同尚未收敛的历史乘子lambda_bar。当前实现允许半径内的稳定化/有限预算状态；本推导精确适用于已分离depth<0的分支，不能冒充全部稳定化公式的完整KKT证明。

实际投影p=[lambda_bar−k*g]_+，对应不等式AL法向项([lambda_bar−k*g]_+²−lambda_bar²)/(2k)。在严格负分支lambda_bar−k*g<0，梯度及曲率均0；正分支平面曲率k*J^T J；拐点可取广义导数，不能从p恰为0一概推出所有方向曲率均0。当前numeric.py的plane_diagonal与plane_store.py的plane_force在严格零力分支仍把beta=k加进系统，属于人为保守近似切线，不是投影法向响应的精确导数。

特别区分完整原始-对偶/松弛变量系统与当前仅primal近似：写g−s=0,s>=0时，AL原始块确可含k*J^T J；但严格非活动分支s>0，松弛变量消元会抵消这项。不能只保留primal中的k而省去对应的释放自由度/消元，再称其为完整KKT要求。此为解释性等价代数，不声称源码实际存有s。

当前更新等价于在本轮步长模型加k/2*(J delta x)^2：没有接触力，却惩罚法向增量，向外脱离也受限。该项围绕每轮当前位置重置，是迭代正则化/阻尼，不是实际地面弹簧势能。若把实际力方程充分解到同一固定点，纯切线近似不必改变KKT解；当前固定预算下，它可留下错误运动/受阻松弛，并经速度提交延续。即使每轮PCG精确求解了加项后的矩阵，受抑制的步长仍存在，不能归咎于PCG实现没解好，也不能说已有接触力本身必然违反互补性。

源点k约1600N/m与已有47行差分一致；接触半径.5mm而检测margin1mm，使分离仍在候选范围的点保留该项，超过margin才突然删去，解释已测迟滞与释放。持久化/保留ID及历史可以继续存在；严格非活动分支的法向求解曲率并不因此必须存在。未来若采用一致活动分支，应依据投影自变量和运动方向处理拐点/重新接触，并保留DAT几何安全；此仅是分析建议，未授权生产修改。

公开参考：Stanford Convex Optimization Lecture09关于stationarity/互补条件（https://see.stanford.edu/materials/lsocoee364a/transcripts/ConvexOptimizationI-Lecture09.html）；Manopt.jl官方Augmented Lagrangian说明给出max平方的不等式AL及投影乘子更新（https://manoptjl.org/stable/solvers/augmented_Lagrangian_method/）。实际原因判断来自本仓库代码和同状态对照，不由参考文献替代实验。

### 2026-10-17 AVBD与G1对KKT解释的边界纠正

用户指出完整complementarity处理才是问题，AVBD已警告直接取消曲率，G1亦有反例。本轮仅文献/既有实测核对：
- [x] 重读作者论文3.2、Eq14、5.3及G1-DROP-06/07同参数结果。
- [x] 区分严格非活动分支导数正确与有限步互补求解稳定；撤回把直接清零视为充分修复的推论，生产不变。

原始论文（本地/tmp/avbd-reference.txt与作者官方PDF https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf）3.2明确讨论力截断后的零Hessian妨碍优化；保留未截断Hessian是保守近似，可减小边界更新，足够迭代时趋向精确力界。Eq14另给stiffness rescaling：越界且C!=0时，仅Hessian用|（相应力界−当前历史lambda）/C|，否则用原k；不修改力截断公式。5.3说明其摩擦测试受益，其他实例相比始终保留Hessian没有明显改善。不能把这一选择称为作者证明适用于当前BSR/PCG+DAT的修复；lambda=0的严格释放分支该式也可能给0。

G1既有同参数对照确证：地面隔离、DAT关、k0=1e5、alpha=.95、20×10，保留零力曲率使dt5ms最大穿透45.2306→9.9386mm，dt10ms6.5314→.2262mm，dt20ms11.6796→.4113mm；dt1ms则.8711→.9772mm。说明曲率提供有效的步长稳定作用而非一概错误，也没有解决所有穿透。G1深穿透在prior-depth稳定化后亦可投影成零力，不能把所有p=0行等同几何分离。

前节严格分离分支的导数分析仍成立，但有限位移可能跨过投影分支；直接用当前位置的0导数取完整步，再滞后更新乘子/活动集，可能产生重新接触和开关振荡。零力曲率缓和这一过程，却抑制布的离面松弛。应称当前有限预算下互补条件、活动分支切换与primal/dual更新的联合处理存在问题；仅测p*g可能仍为0，不能以此证明完整离散KKT已解决，亦不能只因近似Hessian非精确就宣称其固定点违反KKT。

后续设计需要保证释放方向不被无条件锁住，接近/跨界方向仍有约束激活与步长控制，保留DAT和持久化；AVBD Eq14是有出处的候选实验，完整分支更新是另一设计方向，均未实施。不能新增按G1/Franka分场景开关或用直接回退掩盖两端问题。用户本轮未授权新生产改动。

### 2026-10-17 MuJoCo如何处理互补与分支切换

用户询问这是否属于不等式优化无法解决的问题，以及MuJoCo如何处理。沿用上述合同及数学参考，本轮仅核查解释，生产不变。
- [x] 核对官方凸软接触推导、Newton线搜索及本机MuJoCo Warp实现。
- [x] 区分软模型KKT、硬几何互补与有限迭代步长控制；说明对当前问题的借鉴边界。

官方computation文档：https://mujoco.readthedocs.io/en/3.8.0/computation.html 及 https://mujoco.readthedocs.io/en/stable/computation/ 。固定当前状态的接触问题为min_{f in Omega} .5 f^T(A+R)f + f^T(a_u-a_r)，A=JM^-1J^T，R正定；因此是严格凸的软接触问题。无摩擦法向标量KKT为f>=0、w=(A+R)f+a_u-a_r>=0、fw=0。w为正则化加速度残差而非几何gap，不能把该模型称为严格硬接触g*f=0的精确求解，也不能说它没有自己的互补条件。solref/solimp控制参考加速度的刚度/阻尼及软约束阻抗；允许有限穿透，不是无代价解决硬接触全部困难。

本机/home/harper/miniconda3/lib/python3.11/site-packages/mujoco_warp/_src/solver.py：1877–1885对无摩擦/金字塔接触行，Jaref>=0时force=0且state=SATISFIED，否则QUADRATIC；2282的state_check仅QUADRATIC返回D，其余0。严格非活动分支不保留该行接触Hessian；完整primal Hessian仍含质量矩阵。1535起构造沿搜索方向的接触代价；3239起先_linesearch，再_update_constraint和梯度/Hessian更新。官方Newton用解析Hessian和考虑分段代价的线搜索，不能把它描述成在当前零导数分支上盲目接受完整Newton步。Warp有并行/迭代两种线搜索实现，不宣称二者都无限精度地实现CPU文档所说的exact line search。

解释结论：不等式优化本身不是不可解；难点是原硬摩擦模型及有限计算预算下跨活动边界的处理。MuJoCo同时采用凸软模型、一致分支导数和线搜索。本仓库DAT几何安全与上述目标函数步长接受不同；可以借鉴分支一致性及跨界步长控制，但不能直接承诺非线性FEM位置求解也变凸，或改动无额外计算成本。已有G1反例说明只删曲率不够，并不证明所有零力曲率必须永久保留。布波动修复票仍open，本轮未进行新仿真。

### 2026-10-17 AVBD Eq.14地面法向曲率隔离实验

用户接受尝试低成本局部曲率缩放，不接受全系统线搜索。实验设计见独立plane-curvature-rescaling-experiment.md；不改主合同或生产默认路径。参照plane-contact、dual-state-local-pcg、vocabulary及runtime数学和AVBD原文Eq.14。
- [x] 隔离实现软体/刚体地面法向曲率缩放，验证力和历史公式不变。
- [x] GPU公式、软体BSR和刚体算子验证。
- [x] 同状态Franka279–330释放/悬空波动及能量对照。
- [x] G1原始primitive、DAT关、dt5/10/20ms两秒落地对照。
- [x] 同输入Nsight耗时与资源/新增工作检查；完成完整双折运行与载荷核查，但候选未通过全部场景验收。

纸面核对纠正：原文Eq.14为有符号商(力界−历史乘子)/C，并非额外取绝对值。正常非负法向历史、下界0、越下界分支下该商本身非负。实验按原式实现，不能凭空添加abs或正刚度下限。

**实现和验证。** build/plane-rescaling/src仅assembly/bsr/numeric.py与assembly/plane_store.py相对当前生产快照有差异，各增加局部normal_stiffness并替换法向beta，无力/历史更新修改；生成除法的非选中分支使用分母1避免eff=0引入无效除法，真正缩放条件仍严格raw<0且eff!=0。编译10个相关变体20.53秒；其余artifact的SHA完全一致、所有替换ABI一致。G1基于当前生产库，Franka基于既有persistence-gap库。默认源码及build/native未替换。check.py通过斜/轴向法向、零/非零历史、完整/部分/零曲率、拐点、稳定化、摩擦和inactive GPU力/Hessian核对；实际AOT软BSR在零历史时只去掉正常曲率、在半比例历史时得到0.5k正常块。body/check_operator.py --primitive通过既有刚体投影算子核对；该测试本身不覆盖地面缩放，地面宏由GPU probe及G1场景覆盖。最初诊断驱动缺VERTEX_NATIVE_DIR，以及误用PlaneStore.plane_table属性导致两次测试失败，修正为现有runtime目录及实际表后通过，没有修改生产API。

**相同物理/历史前缀279对照。** baseline到330与既有retained逐位一致，实验到279与baseline逐位一致；仅替换plane消费者内核后继续51帧，两组error0。沿用306个共同悬空材料点、300–320位置二阶差的向量RMS（不是纯波动振幅）：

| 量 | retained | Eq.14 | zero gate对照 |
| --- | --- | --- | --- |
| 悬空位置二阶差RMS mm | .402552 | .107987 | .126259 |
| frame300膜能mJ | 3.351817 | .464792 | .452348 |
| frame300主拉伸95分位% | 2.82920 | .957507 | .995125 |
| frame330双指载荷N | .6747/.4079 | .4474/.4052 | .5296/.4495 |

Eq.14该指标降73.17%，膜能降86.13%。检测/步长控制都未新增；不能从指标下降推断全部运动误差消除。

**G1地面隔离原始primitive、DAT关。** 20x10 RF、k0=1e5、alpha=.95、每组2秒，接触参数字典与之前retained记录逐项相同；不是自接触完整机器人碰撞验收。

| dt ms | retained最大穿透mm | Eq.14最大穿透mm | retained最大关节位置误差mm | Eq.14最大关节位置误差mm |
| --- | --- | --- | --- | --- |
| 5 | 9.938567 | 3.877385 | .786376 | .296217 |
| 10 | .226154 | .123765 | .181415 | .140801 |
| 20 | .411258 | 3.924054 | .238828 | .274942 |

全部完成/error0，但dt20穿透约增9.54倍，是明确回退，不能称候选同时解决布与G1问题。Eq.14没有显式跨分支步长控制，历史为零时仍可给零曲率；这说明低成本候选并未提供大步长稳定性的保证，不据此未经探针断言具体峰值穿透来自哪一条接触。

**完整Franka。** 从初始状态使用Eq.14跑1260帧，600帧用既有second_fold按当前状态重规划，持久化开启，20x5与材料不变；全部完成/error0。900帧双指1.9201/1.0163N、布最高110.362mm，1000帧最高152.383mm；代表帧900可见第二次夹起，不能只凭error0称完整折叠视觉完美。全程从初始状态运行的300–320指标为.130899mm（retained .402552，下降67.48%），300膜能1.785872mJ；它与279同状态切换的.464792mJ是不同实验，不能混用。完整视频1440x720、316帧、10.533秒，短窗口对照亦已生成并完成ffmpeg解码；核对300对照图及900代表帧。

**性能。** Nsight graph与node分开测量，均从retained279完整状态启动，不并发其他GPU工作。graph交替顺序6次/模式、每次51帧：retained平均6.13945ms/帧、Eq.14 6.21184ms/帧（+1.18%）；中位6.03795/6.18078ms。样本存在波动，不宣称严格零开销或性能改善。每种轨迹随后不同，会改变候选与DAT负载，此为场景整体代价而非纯公式成本。独立node profile对同状态frame280重复6次：装配1.48555→1.46521ms/帧，插桩数据只用于归因，不能加总替代graph耗时。每帧kernel节点均1109，无新增kernel/buffer/全局同步/solve。body_chunks寄存器106→112、material68→70、contact68→72，其余所测装配不变；shared不变、local memory均0。未测L2硬件计数，不声称其流量绝对不变。

**结论。** 低成本局部缩放有效缓解已定位的布地面滞留/悬空波动，但G1 dt20明确回退；保留实验产物，不采用到生产，原波动修复与G1-DROP-07仍open。没有引入分场景开关、刚度下限或额外步长控制来掩盖失败。

证据：build/plane-rescaling下source-diff.json、check.log、body-operator.log、switch279、summary.json、g1-dt{5,10,20}、franka-full与full-metrics.json、profile-graph.{nsys-rep,sqlite,timing.json}、nodes-{retained,rescaled}.{sqlite,attribution.json}、timing-summary.json和两个视频。重现脚本prepare_rescaling.py位于build/franka-airborne-wave，其余prepare_franka.py、check.py、run_cases.py、switch_plane.py、profile.py、profile_nodes.py、summarize.py、full_metrics.py、summarize_timing.py位于build/plane-rescaling。git diff --check通过。

### 2026-10-18 零力active-set阻尼仅作用于刚体

用户明确要求把持久化的阻尼行为仅施加给刚体。本轮授权采用求解曲率的自由度限制，不做线搜索或AVBD Eq.14缩放，不删除身份/乘子历史。按plane-contact、contact-storage、local-only-pcg/pcg、runtime数学及vocabulary先更新定义，再实现。原有其他未提交改动保留。
- [x] 软体零力plane曲率归零，刚体plane保持；mesh/primitive零力接触只保留刚体子空间曲率，去掉软体行及刚软交叉项。
- [x] 保持承载接触、力、AL/episode历史、DAT和预算；不增加kernel、数组、全局同步或求解。
- [x] 验证soft/rigid/mixed独立矩阵、对称性与PSD，以及现有刚体算子。
- [x] 重测Franka释放/完整双折、G1 dt5/10/20ms及Nsight耗时；完成测量不代表异常储能问题解决。

保存本轮入口默认manifest与二进制链接到build/rigid-active-damping/reference；用于同状态对照，不覆盖先前实验。Franka额外复用既有persistence-gap历史规则作可比诊断；它不自动成为生产规则。

**生产实现。** numeric.py的软体plane_diagonal仅在投影法向力为正时加入法向曲率；plane_store.py的plane_force实际消费者为刚体，计算保持不变。soft contact_blocks用已经加载的三分量投影力判定零力，零力时把本行求解权重置零，同时清除软体对角、软软块与刚软上三角块（其转置共享同一系数）；独立body装配继续保留完整刚体子空间。承载行权重不变；零力行RHS本来为0，不改力律。没有新增索引、读取阶段、shared数组、kernel或求解；身份、支撑结构、lambda/k/episode和DAT原代码不变。contact_slots与plane_store仅修改解释注释。默认AOT只重建material/contact两组4个变体，其他条目SHA逐项不变。没有引入AVBD缩放或线搜索。

**数学/算子验证。** tests/check_contact_normal.py保留刚体平面宏测试，更新软体BSR测试为零历史、仍live但零曲率；斜法向、friction、prior-depth稳定化均通过。新增tests/check_contact_damping.py在同一实际系统注入软软/刚软/刚刚接触，独立构造J与K，核验有力时完整J^TKJ，无力时仅Jr^TKJ，RHS不变、完整BSR对称、预期阻尼PSD、刚刚非对角保留。初次fixture默认pinned=True，独立预期遗漏固定自由度消元而失败；改为明确unpinned后通过，未为通过测试改变生产求解。tests/body/check_operator.py --primitive通过。ruff检查/格式及git diff --check通过。

**G1原始primitive地面隔离、DAT关。** dt5/10/20ms、20x10 RF、k0=1e5、alpha=.95、各2秒全部error0；poses与原retained轨迹逐位一致。最大穿透分别9.938567/.226154/.411258mm，最大关节位置误差.786376/.181415/.238828mm。本轮保留了原刚体行为，没有再次引入Eq.14的dt20回退；原5ms约9.94mm穿透也仍存在，不能宣称G1穿透全部解决。

**Franka同前缀279隔离。** baseline再次逐位复现，替换后prefix保持逐位一致，两组到330均error0。共同306点的300–320位置二阶差RMS .402552→.170471mm（−57.65%，不是振幅）；300膜能3.351817→.735259mJ；330双指.6747/.4079→.5471/.5590N。此次去掉了soft mesh/primitive零力曲率，不只是plane，因此与上一轮纯plane缩放/归零不能混称同一种改变。

**完整生产回归。** 原生产历史规则不变，完整1260帧/error0；900双指.30756/.45299N、最高97.253mm；1000双指.48614/.55849N、最高148.681mm，第二次抓起并抬升。普通Franka cloth420帧/error0，原先303帧error17未复现。完整生产轨迹300–320指标.319270mm，300膜能5.147313mJ；它使用原生产历史规则，不能与采用persistence-gap历史的3.351817mJ直接作单变量能量比较。

**完整同历史对照。** 再以原persistence-gap历史库替换同4个装配变体，从初始状态跑到1260；全部error0，900双指2.0040/2.1775N。与对应retained同历史基准相比，300–320指标.402552→.211323mm，但300膜能3.351817→9.189904mJ（约2.74倍）。这与279同状态窗口的储能下降方向不同；前缀轨迹、抓持载荷也已不同，不能据此直接断言新增非物理注能，亦不能忽略它或宣称异常储能已解决。这里只执行用户指定的阻尼子空间改变，没有据该结果擅改材料/摩擦/历史。

**耗时/资源。** Nsight graph交替6次/模式、每次从相同retained279状态继续51帧，平均6.56586→6.77724ms/帧（+3.22%），中位6.57180→6.77261ms。后续接触轨迹/查询工作已不同，不能全归因于新条件判断。独立node测同prefix首帧6次，装配1.56484→1.69221ms/帧（含插桩，不替代graph总时长）。每帧1109个kernel节点不变；material/contact寄存器均68不变，body_chunks106、body_reduce96、body72、publish24均不变，shared不变、local memory0。未测L2计数，不声称流量硬件实测不变。

原G1-DROP-07与异常波动/能量问题保持open；用户要求的刚体专属active-set阻尼已进入工作区和默认AOT，未commit，不能把规则实现等同于物理问题全部修复。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| RIGID-ACTIVE-01 | high | 刚体专属阻尼的同状态释放窗口改善，但从初始状态全程同历史对照frame300膜能升至9.19mJ | build/rigid-active-damping/summary.json的switch279与matched_full；对照原retained3.35mJ | 在相同历史和控制下区分抓持外部做功、接触状态变化与离散能量误差，不能仅靠局部窗口宣称异常储能消除 | open | |

证据集中在build/rigid-active-damping：reference、build.log、check-plane.log、check-mixed.log、body.log、switch279、g1-dt{5,10,20}、franka-full、franka-cloth、franka-matched、summary.json、profile-graph.{sqlite,timing.json}、nodes-{retained,rigid_only}.{sqlite,attribution.json}、timing-summary.json及渲染。短窗口视频已解码验证；完整生产视频与代表帧另行保存，未把整个折叠视觉标为完美。

### 2026-10-18 刚体与软体active-set阻尼机制对照

用户要求研究同一零力曲率在当前inexact框架下为何产生不同现象，尤其刚体收益。本轮只做证据采集与隔离重放，不修改生产算法、合同或数学。参考plane-contact、local-only-pcg、dual-state-local-pcg、pcg、RF合同及runtime数学；沿用已有零力曲率有/无对照。
- [x] 对照同状态G1矩阵、RHS、PCG位移与FP64冻结系统直接解，分开inner误差与曲率对outer步的影响。
- [x] 对照接触开关、支撑点运动、关节传递及物理步提交，解释刚体收益边界。
- [x] 对照布离地释放、局部储能与传播证据，核查是否存在软体同样受益的阶段，避免按材料类别泛化。
- [x] 记录可证明的数学机制、实测和未确定部分，保持原异常运动/能量票开放。

**同状态刚体实测。** 独立实验定义见active-set-damping-probe.md。build/damping-mechanism/g1.py用normal-reference库重放原zero-gate轨迹至目标步前，完整snapshot后分为原曲率门控、整步retained、仅第20轮retained三组；只替换model.body_local数值装配函数。源代码快照比较确认body_local完全相同，其plane_force依赖仅零力beta门控有差异。5ms frame348和20ms frame27的zero组初态/末态均逐位复现原stiffness-1e5轨迹；last组前19轮逐位相同，第20轮trial/prior/RHS相同。默认库和生产源文件未改变。

5ms frame348第20轮，body28/vertex3862在求解前z=-39.387797mm，投影力0，实际k704396N/m，未投影响应-1306.689N；冻结几何/历史下到力激活边界还需向下1.855049mm。独立重建两矩阵，差项与所有零力接触的sum(k J^T nn^T J)最大误差.17986，相对最大项2.55e-7，矩阵对称误差0。相同RHS与历史下：

| 同一接触点的线性化法向位移 mm | zero gate | retained |
| --- | --- | --- |
| 实际10-budget RF/PCG | -5.872112 | -.026935 |
| FP64直接解同一冻结180x180系统 | -8.588339 | -.057361 |
| 实际步后精确primitive最低z mm | -45.230604 | -39.412985 |

zero组实际位移由平移-3.150137mm和旋转贡献-2.721974mm组成；retained变为-.686686mm与+.659751mm，不能把它描述成只缩放平移或所有坐标同比缩小。FP64残差约5e-11；实际PCG总体残差957.215/926.859（力/力矩混合向量欧氏量，仅用于同系统比较），两者内层都不精确，但直接解的区别更大，故不能把收益归因于PCG更收敛。直接解不回灌，未宣称整步精确非线性求解。

整个20轮从同一旧深穿透初态重放：zero组手腕受力在0与约4900–7000N之间反复切换，支撑点在约-38至-47mm往返；retained组首轮修正到-38.630mm后，后续每轮约向下.06mm，最终-39.815mm。这是停止两周期翻转，不是修复已经存在的39mm穿透；prior-depth移位目标依然存在。

**20ms验证不是只针对旧深穿透。** frame27第20轮body22/vertex3374起点z9.725263mm，fn0，力激活边界距离7.725263mm。同状态最后一轮：

| 量 | zero gate | retained |
| --- | --- | --- |
| 实际PCG线性化点法向位移 mm | -15.981907 | -1.705446 |
| FP64冻结系统直接解位移 mm | -27.551349 | -1.616841 |
| 实际步末primitive最低z mm | -6.184607 | +8.020647 |
| 此步所有关节最大位置误差 mm | .304031 | .097634 |

zero的该点下冲由平移-8.833230mm、旋转-7.148677mm构成。另一个body20在同一步从原结果-11.679574mm变为+1.850503mm。第20轮有14个零力接触，矩阵差与独立Gram最大相对误差3.83e-6（高关节刚度的FP32装配/相减）。以上只换最后一轮，不能把两条不同前缀的峰值误认为同状态因果。没有线搜索或旋转冻结。既有全程20ms最大穿透11.6796→.4113mm为另外的整段轨迹结果，支持效用但不是无穿透保证。

**软体精确冻结系统对照。** 复用已记录的Franka frame280 outer2，两组q、RHS、RF历史一致，只有47个地面零力点z对角的1600N/m差异。在消去固定自由度后，FP64直接解各自完整5103维冻结系统（只作离线oracle）。

| 47点向上释放位移 | zero gate | retained |
| --- | --- | --- |
| 实际5-budget RF/PCG平均 mm | .140440 | .008029 |
| FP64直接解平均 mm | .255417 | .013372 |
| FP64直接解RMS mm | .308194 | .023437 |

直接解残差约1.5e-12N；实际PCG残差93.463/93.933N、同一RHS范数346.799N。不能把这些全部归为材料自由点残差，因为系统含软体/机器人耦合。结论是即使去掉inner求解误差，零力D依然显著阻碍向上松弛。真实外层后邻接单元的膜能205.73059→205.71084μJ，zero组则→130.27097μJ（前轮实测），说明首先阻止已有变形释放，并非该零力点直接做正功。后续检测范围退出时曲率消失，已存应变释放；物理步末位移变成速度，进入下一步惯性目标，产生跨帧传播。已记录该释放窗口trial=anchor，不能把它全归因于DAT截断。

**数学解释和inexact边界。** 对同一冻结状态，以A表示去掉零力D后的SPD自由系统，f为原物理/约束RHS，D为零力Gram：

- 精确线性步分别满足A delta=f和(A+D)delta=f；后者等价于在局部增量目标中加.5 delta^T D delta。这项惩罚对进入/离开接触的增量都生效，没有识别“应该释放”的方向；它是求解步阻尼，不是物理速度粘性。即使内层完全求解，区别仍在。
- 在单个固定法向/固定乘子的无摩擦仿射接触中，投影罚势psi(c)=[max(0,lambda+k c)]^2/(2k)的曲率为0或k。保留k给零力分支的局部模型补上可能跨分支遇到的曲率，是保守大步控制的原因；此标量解释不构成旋转/摩擦/非线性材料全局majorization或收敛证明。
- 对广义模态Dv=mu Av，冻结精确步相对缩放1/(1+mu)。本次软体47个非零mu为3.13023–21.85681，已包含材料及全系统耦合；G1第20轮最大mu为148.626（5ms）和669.138（20ms）。刚体并非阻尼较弱，它也会强烈限制运动；收益取决于限制的是跨界下冲还是合法释放。此模态结论不能推广为每个坐标都缩小。
- 固定线性问题中多轮增量修正最终可消除这种偏差，但这里outer每轮还更新AL、接触几何/活动分支，且20轮就提交；不能把冻结线性收敛率当作完整算法保证。有限outer把尚未完成的松弛/错误跨界结果变成最终位置，再通过速度提交影响下一物理步。因此关键不是一句“PCG没收敛”，而是近似曲率、分支跨越与有限外层接受的组合。
- 刚体接触点位移是平移加角位移的联合作用，同一body的曲率进入最多6维的共同运动；刚体单体没有布面内应变自由度。关节仍能储能，不能据此声称刚体完全无能量副作用。软体局部地面点可被限制，而相邻点/夹爪继续运动，把外部功保持为局部膜应变；退役后突然松弛是其特殊传播通道。
- 不能以“刚体/软体”作为充分判据：既有同状态frame264布压地实验保留D亦使受力开关次数9349→926；同样，刚体真正离地/反弹也可能被D延迟。本轮20ms第1轮唯一零力点的精确向上位移8.4447→4.3332mm亦体现双向抑制，不能宣称全部刚体运动受益。保留刚体D是已有跌落场景的稳定收益，不是complementarity已严格解决。

- [x] 完成同状态矩阵/RHS、PCG与直接解分离验证。
- [x] 核对旋转贡献、分支跨越、20ms实际穿地及关节误差。
- [x] 复核软体释放储能及压地也受益的反例。
- [x] 明确有限outer/内层误差/速度提交的不同作用与证明边界。

本轮研究得到机制证据，不新增生产修复。RIGID-ACTIVE-01（完整同历史轨迹膜能上升）、G1现有穿透与波动问题继续open。未验证所有离地/反弹工况，不将子空间规则称为严格互补求解。脚本与原始数组：build/damping-mechanism/{g1.py,g1-348,g1-20ms27,analyze.py,analyze20.py,g1-analysis.json,g1-20ms-analysis.json,cloth.py,cloth-analysis.json,cloth-exact.npz}；所有CPU直接解仅最终诊断，不进入GPU生产循环。

### 2026-10-18 DAT开启时应评价耦合完整性

用户指出刚体DAT已控制过冲，主要风险转为整体性破坏。本轮只核对multi-rigid-body-proposal、dual-state-dat-acceptance及body_state.py:104–149，不改生产。
- [x] 确认每body共用自己的factor接受平移和旋转；不同body可有不同factor。保持单体刚性不等于保持关节连接。
- [x] 区分trial过冲与anchor几何接受，并收窄上一轮DAT关闭实验结论。

在初始可行、候选/曲线界有效及既有数值限制下，DAT约束提交的anchor几何，trial仍可过冲。联合求解得到的关节协调位移经不同body系数缩放后一般不再协调：即使一阶Ja delta_a+Jb delta_b=0，也不推出Ja alpha_a delta_a+Jb alpha_b delta_b=0。有限outer提交anchor且由其计算速度，因此接受差异还可进入关节相对速度；关节/接触AL在trial端更新，与anchor接受误差属于不同问题。

上一轮刚体收益实测均DAT关闭，不能直接证明开启DAT后仍受益。D在DAT开启时可能通过减少trial过冲、减少不均匀截断来间接减小关节误差，也可能仅延迟运动；需要同状态DAT开启对照factor分布、trial-anchor差、关节位置/速度误差才能判断，本轮未运行该对照。沿用原未解决票，不宣称几何无穿透等同整体动力学正确，也不新增全关节组统一缩步方案。

### 2026-10-18 回顾关节脱节的既有归因证据

用户要求回顾旧结果，确认关节问题是否确由DAT造成。本轮复读旧记录及primitive-dt1-frame255/{summary,continuous-path-check,bound-check}.json、dat-off-summary.json，未重跑或改生产。
- [x] 区分落地后的accepted脱节、早期无接触跨帧失稳、自碰撞大dt爆炸三类问题。
- [x] 用同一步trial/anchor、factor及独立连续路径oracle核验已定位事件，避免仅凭不同轨迹峰值归因。

明确纠正上一答过弱表述：脚部落地脱节不只是代码层面的可能性。旧1ms第255步中trial最大关节误差0.000170mm，accepted11.626203mm；200×40后仍分别0.000109/11.626149mm。两脚factor0而其他body1；整shape最差运动界与最小gap配对导致过保守拒绝，独立连续旋转路径oracle显示全段gap正且终点离地约2.1mm。因此该事件直接指向刚体primitive-plane DAT接受，不能归于关节AL未将trial闭合，也不能仅由此要求重构整套约束。旧地面隔离同参数全程DAT开/关最大误差1ms11.6262/.1473mm，20ms82.0430/.7188mm，为额外支持，但不同轨迹峰值本身不承担唯一因果证明。

这不等于所有G1关节异常由DAT造成：更早无接触失稳已有有限AL预算与跨帧warmstart的独立证据；自碰撞10/20ms爆炸尚未逐事件定位，不能并入G1-DROP-01。上述落地事件为旧曲率/参数版本，尚未以最新刚体专属零力曲率重新测DAT开启，不能宣称最新版本误差仍为11.6/82mm。G1-DROP-01保持open。

### 2026-10-18 ABD是否同样发生DAT关节脱节

用户询问ABD是否也会发生上一节问题。本轮核对既有ABD讨论及作者摘要https://arxiv.org/abs/2201.10022，只作分析，无生产变更。
- [x] 区分旋转路径保守界误拒绝与逐body不同接受量破坏关节两类机制。

真正的仿射状态线性插值使每个固定材料点x(s)=(1-s)x0+s x1。对固定地面半空间，若整个仿射体两个端点均可行，则每个点全段可行；这是线性不等式的凸性，不需要SO(3)旋转余项界。故旧脚部两端均在地上、整段安全却被粗旋转界拒绝的情况，可由适合仿射路径的紧平面检测避免。但若仍沿用最小gap配最坏运动的松界，仿射路径也可能误拒绝；保持原sphere/capsule刚性形状或插值后投回SO(3)亦不能套用上述证明。ABD一般仿射变换后的sphere是ellipsoid，不能假定原primitive距离公式自动适配。

不同body独立接受量仍会破坏点重合关节：若两端在anchor的共同关节点p0与trial的共同关节点p1，接受后差=(alpha_a-alpha_b)(p1-p0)。因此ABD线性化本身不解决接受协调。共同alpha在两端均满足同一线性关节约束时可保持该约束，但需要重新设计与验证接受规则，不是本轮授权；不泛化为所有关节类型，也不承诺免锁死或性能收益。之前撤回的ABD试验没有验证此G1落地接受问题，没有实测依据称其已经解决。

### 2026-10-18 ABD线性接受隔离试验

用户要求先试验ABD是否能避免刚体DAT误锁及关节脱节。沿用数学算法开发技能；先验证已定位接受事件和完整跌落记录中的提议，不恢复已撤回的生产ABD求解器，不把6维求解加缓存冒充12维ABD。
- [x] 用真实仿射状态和仿射sphere/capsule支持函数测试原1ms255帧锁脚事件，核对连续安全、关节误差及形变。
- [x] 在20ms冲击事件及完整G1跌落记录中对照逐体接受和共同接受，判断独立缩步是否仍破坏关节。
- [x] GPU实现接受核，对FP64独立oracle核验；说明几何重放与完整ABD动力学的边界、测量代价并记录结果。

参考multi-rigid-body-proposal、dual-state-dat-acceptance、robot-articulation及对应数学；独立实验定义见abd-dat-acceptance-experiment.md，当前生产/默认AOT保持不变。

**执行范围与输入核验。** 已实现独立TileLang仿射接受核，保留12维仿射输出，不投回SO(3)。sphere/capsule按其真实仿射像的支持函数计算地面间隙：n·(t+A c)−h|n·A u|−r||A^T n||。双端安全直接完整接受；否则28轮二分可行端点，保留8e-7m间隙，输出逐体/共同两组。生产源码和默认AOT没有修改。

只读GPU探针重新录制旧1ms/20ms各2s的每次DAT之前anchor/trial和之后accepted/factor，共42000/2100次提议；所有最终pose和trial与旧轨迹逐位相同。不是从上一物理帧假造最后一次DAT的anchor。另用当前刚体专属阻尼生产库重跑20ms/2s，100帧完成error0，录制2100次提议。此组使用原跌落基准接触k0=1e3、关节k=1e7、20×10RF、self off、rigid DAT on，不与此前k0=1e5且DAT off的结果混为单变量对照。

**GPU与独立oracle。** 三组共46200个完整提议；CPU离线48轮FP64二分和独立支持函数核对，逐体factor最大绝对差分别2.5613e-7/2.6791e-7/2.6691e-7，符合GPU可行端点留量与FP32发布。全部输入满足保留间隙；仿射接受端点实际最小gap分别.789495/.787132/.780349μm，均正。相对目标.8μm有最多约.020μm的FP32发布损失，不能冒称严格保持.8μm数值证书。固定半空间对每个材料点线性，两个实际发布端点非负即保证仿射全段可行；代表事件另做1001点支持函数采样核验。未验证自碰撞或旋转投影后的路径。

**已定位误锁事件的结果。** 旧1ms第255帧outer20，同一真实anchor/trial，原DAT左右脚factor0；仿射逐体与共同两组全部factor1：

| 指标 | 原SE(3) DAT | 仿射接受 |
| --- | --- | --- |
| 最大关节点误差 mm | 11.626203 | .000169 |
| 最大关节轴角误差 deg | 5.886591 | .000012 |
| 最小离地 mm | .000810 | 2.092752 |

完整接受的最终矩阵就是trial旋转矩阵，仅有输入转换舍入，无新增端点形变。仿射中间态并非严格刚性；两个脚约.102rad旋转差的线性中点有约.13%收缩，不能把中间态称为刚性旋转。原SE(3)全段也已被独立oracle证明安全，所以这验证线性接受可避开原松界，不证明只有改ABD才能修复：收紧原primitive-plane旋转界也是未实施的候选。

当前阻尼版本20ms第13帧outer20同状态，原accepted关节误差31.638587mm、trial .162553mm；仿射接受全部factor1后误差.162553mm，保持trial自身已有误差，不宣称变成精确关节。

**独立接受仍破坏关节的直接反例。** 旧版和当前版本20ms第12帧预测接受输入逐位相同，尚未发生显著旋转/关节偏差。anchor关节点误差.000145mm，trial .000465mm；trial最低点穿地6.072601mm。逐体仿射接受仅两脚受限、alpha最小.871020，其余body为1：

| 接受方式 | 关节点误差 mm | 最小离地 mm |
| --- | --- | --- |
| 原SE(3) DAT | 10.174836 | 4.102278 |
| 逐body仿射 | 6.073375 | .000805 |
| 关节连通组共同仿射（诊断） | .000337 | .000810 |

这是近乎纯平移、端点关节都已闭合的反例，没有曲线余项或大形变可以解释6mm错误：独立factor本身足以制造脱节。共同接受把30个body全部缩为.871020，保住了这一线性点重合关系，同时削减了其余body本可接受的约12.9%运动；没有将共同接受采用到生产或宣称不会锁整链。

**全提议扫描及边界。** 旧1ms轨迹每物理步最后一次接受，原/逐体仿射最大关节点误差11.6262/9.0581mm；旧20ms为82.0430/50.1694mm；当前20ms实际生产原DAT最大116.1699mm，逐体仿射单次重放最大56.2991mm。不能将后者称为ABD新轨迹最大误差：每次重新取旧/当前生产的anchor/trial，没有将仿射结果回灌惯性、AL、下一次接触及12维求解。共同接受同样无法自动消除已错误的anchor或trial。扫描中线性插值矩阵可出现较大收缩：旧20ms逐体最大奇异值偏离36.95%、共同50.06%，当前组10.30%/15.31%；这些输入包含原路径后期大姿态/关节错误，不能直接断言完整ABD正交势求解也会出现相同形变，但说明不能省略真正的仿射力学和形变验收。

当前生产20ms补测说明刚体零力阻尼没有自动解决DAT后的连接完整性，全部error0也不构成物理正确性。G1-DROP-01和其它现有问题继续open。

**原型代价。** Nsight node隔离测量单G1提议，仅计算平面接受、同时输出逐体和共同两套诊断结果。清晰双端安全case中位13.728μs；需要28轮二分的首次冲击case77.506μs；另一双端安全case13.697μs。各1000样本，1 block×32线程，88寄存器/线程、144B动态shared、localMemoryPerThread=0。工具另报context localMemoryTotal21233664，不能当作本kernel spill或实测L2流量。未测L2；没有原路径同范围计时，因此不能声称净加速。这是未做性能优化的FP64诊断核，不能用其时间冒充完整ABD帧耗时。

**结论与未完成范围。** 本轮完成的是ABD线性接受的GPU隔离试验，证实它解除已定位的过保守误锁，同时实证逐体接受仍可制造毫米级关节脱节。没有恢复完整12自由度ABD力学、正交势、仿射primitive接触响应或动态反馈，也没有宣称全程ABD跌落已经通过；这些不是可用6维求解加矩阵插值替代的工作。现有证据足以否定“仅换ABD且仍逐体DAT就会保持整个机器人完整”的推断。保留实验产物，生产不切换。

- [x] 原锁脚事件、连续安全及形变核验完成。
- [x] 大dt首次接触/完整提议记录对照完成；已明确不属于新ABD动力学滚动。
- [x] GPU接受、独立oracle、代表路径采样及原型Nsight测量完成。

产物：build/abd-dat-probe/{capture.py,kernel.py,evaluate.py,analyze.py,profile.py}，dt1/dt20/current-dt20内proposals.npz、affine.npz、metrics.npz、summary.json；profile.sqlite与timing.json。捕捉旧参考的命令使用VERTEX_KERNEL_LIBRARY=build/g1-drop/normal-reference；当前组使用默认库及--no-reference。源码语法检查、独立oracle断言和git diff --check通过；诊断脚本已ruff format，不清理任何旧用户结果。

### 2026-10-18 用户拒绝共同缩步，要求更自由的IK接受

用户明确不能接受关节组共同接受比例，要求基于逆运动学、更有运动自由度的接受方式。本轮形成独立实验设计，不把共同接受作为后续生产方案，不修改现有dual state或动力学。
- [x] 明确IK只拥有anchor接受，不改trial、AL更新位置、物理prior或原BSR+PCG未知量。
- [x] 为G1树结构定义浮动基座6维+29关节角的接受变量，给出全body惯性加权trial跟踪目标及连续几何可行性接口。
- [x] 区分末态FK关节闭合与中间碰撞检测路径；不能重用旧方向DAT系数、检测后投影或逐body再次缩步。
- [ ] 实现/验证IK接受器及GPU成本；本轮仅完成设计，不声称已修复关节或无额外代价。

具体设计置于contracts/ik-dat-acceptance-experiment.md，保持实验路径，主合同不变。几何试验已确认仅独立alpha不足，因此接受变量必须能改变每个link的方向/姿态；使用完整body目标而非只固定脚/末端。重力下的法向约束不等同固定脚，允许滑动及离开，不额外加入无滑移或固定接触点约束。关节力仍由原AL负责，IK不产生新的物理接触/关节力；其对提交速度及能量的影响须实测，不能将几何可行冒充动力学准确。


## 2026-10-18 anchor失配向trial反馈核查

用户判断：DAT从上次anchor出发，已有anchor关节失配无法传播到trial。

- [x] 核查同一时间步的状态读写。`model/body_state.py`的trial分支在既有trial上累加PCG位移，motion分支计算trial-anchor，anchor分支逐body接受；`model/joint_runtime.py:bind_pcg`的dual状态读取trial，commit读取anchor；`solver/dual_state_local_pcg.py:finish_outer`先更新trial及joint dual，再接受anchor，没有以accepted关节残差驱动同轮joint dual的直接反馈。
- [x] 对照已有隔离证据：1ms第255帧trial关节误差0.000170mm，accepted为11.626203mm；两脚factor=0而其余为1，增加到200×40仍为11.626149mm。

结论：用户指出了同一时间步内的反馈缺口，但不能把问题仅归因于DAT起点取旧anchor。直接关节约束在trial上已基本满足；anchor中的新失配不直接进入joint dual，目标仍可能重复给出同一正确闭合姿态，而接受器继续阻挡修正。碰撞/接触路径可产生间接耦合，下一时间步committed也携带失配，因此不是永远没有传播。起点取已知碰撞可行anchor是安全验证的基点；仅换起点不保证关节闭合或碰撞安全。逐体不同factor能从闭合初态制造失配，过保守界能使其滞留；这是生成与无法消除两个环节。此轮只核查，无生产修改，无新增运行实验。


### 2026-10-18 确认波动源接触是否在1mm内

- [x] 核对已有传播/能量探针记录。已定位的地面零力保留曲率在1mm检测范围内生效；retained第292帧点1312第11轮前z=0.972853mm、active=1、fn=0，第11轮后z=1.007386mm，第12轮active=0并解除曲率，升至1.666156mm。此1mm为点到地面的检测距离，不等于法向力非零条件。受其影响的共同306个悬空点离地超过3cm且plane active全为0，不能称这些悬空点仍受直接地面接触。此轮复核保存证据，未重跑、未改生产。


### 2026-10-18 接受后关节误差反馈详细设计

用户固定前提：DAT处理接触、移除零力持久化曲率；要求展开方案2细节。
- [x] 核对robot-articulation和dual-state-dat：现生产AL在trial更新，DAT后不投影；共同运动的开放端点不能单独减小而不重验。
- [x] 独立设计保存到contracts/anchor-feedback-experiment.md：固定本轮a0、DAT接受映射残差、冻结alpha敏感度的近似反馈、目标惯性加权、重跑DAT、明确不可达/停滞。
- [ ] 实现与场景/性能验证尚未进行。本轮只设计，无生产变更。
明确修正上一答潜在的成本误解：该隔离原型增加反馈求解及DAT重试；接入现有PCG不能仅改RHS，必须另行定义接受后关节约束的线性化及AL更新。试探trial允许不闭合，最终anchor验收；跨outer可能被原AL拉回，须完整轨迹检验。


### 2026-10-18 旧刚性核/软层夹爪连接核查

- [x] 核对scripts/build_core_soft_gripper.py：内部节点和原根节点设为pinned，根运动由规定平移targets提供；自由外层与核心通过同一tet网格材料连接，不是两个独立动态body之间的关节AL。scripts/simulate_grasp.py通过set_targets写目标。solver/dual_state.py的trial_step将固定点trial设为target，但anchor_accept仍按DAT factor接受；不能宣称accepted核心始终精确达到规定目标。assembly/bsr/numeric.py固定节点消去RHS/逆块。
结论：该旧混合夹爪使用规定位置边界与材料耦合；不能直接作为动态多刚体关节反馈已实现的证据。若用户指另一个混合夹爪，应按具体实现重新定位，不能混称。只读核查，无生产修改。


### 2026-10-18 将截断见证点转为运动投影约束

用户提出：利用DAT限制点做质量/惯量加权运动投影，允许平移改成转动，避免最小alpha限制整体，并评估ABD优势。
- [x] 推导单刚体对静态平面的小转角局部模型。令u=(delta t,delta theta)，点相对质心r，a=[n^T,(r cross n)^T]，约束g+a u>=0，度量W=diag(m I,I_world)。最小化.5(u-u*)^T W(u-u*)，单约束违反时解u=u*+W^-1 a^T(-g-a u*)/(a W^-1 a^T)。这是局部增量投影，不是有限转动的连续安全证明；静态/规定运动不纳入可修改自由度。
- [x] 识别边界：需保存/重建限制点或有效分离几何及gap，标量alpha不能反演完整约束。多接触需共同解且重验，刚刚/刚软必须相对耦合；关节需另加线性化等式，不能独立body投影后声称关节闭合。改变方向使旧DAT界失效。
- [x] ABD比较：真实仿射状态下固定材料点及固定平面约束对12个参数线性；起点和终点均满足完整有效分离约束时直线路径保持，但不能省略候选/其他点或形状支持验证。仿射形变与刚性恢复仍需处理；投回SO3后须重验。若仅采用6维刚性切空间，有限旋转非线性仍在。
结论：单刚体少量约束有低成本解析/小QP可能，整体关节/混合体系及安全验证成本待测。惯性度量最接近提议不等于最小真实能量损失或守恒保证。未实现，未改变生产算法。


### 2026-10-18 G1整树共同截断：完整跌落与能量实测

用户要求优先验证实际G1整体truncate（树形传播）的能量损失，暂不开发更自由的刚体运动投影。独立实验合同：g1-tree-truncation-experiment.md。生产代码未改。

- [x] 实现GPU单block共同最小比例，在原DAT之后、原body anchor发布之前施加；验证G1 30body/29joint为一个连通树，故结果等价于沿树向根归约再广播。不是通用多树性能实现。
- [x] 运行1/5/10/20ms，逐体和共同两组，每组完整2s，20outer×10PCG/RF；全部error0。最低点0.3m、倾斜20°、原G1惯性和33球/胶囊，地面摩擦0.5、接触初始k1e3、joint k1e7、alpha .95，无驱动、自碰撞关闭。静态地面允许逐体安全路径取前缀；不外推自碰撞及sandwich联合安全。
- [x] 两组均用build/g1-drop/normal-reference，零力plane曲率门控、受力响应/历史保留。manifest SHA256 c3b10a4ea36ecdae4bd9bb3e1b283c933e7c9df278351f3f6556a782b33ac0cd。四个逐体组末帧poses和trial_poses与旧primitive-dt系列逐位一致。共同组全部比例逐位等于本轮原30个body比例最小值。首次受限事件的两组输入及原比例逐位一致。
- [x] 导出完整每帧21次接受的起点、trial、accepted、原/新比例，真实提交velocity及rdot；仅离线做能量分析。平移动能.5 sum m|v|²，旋转动能.5 sum tr(Rdot S Rdot^T)，S=.5tr(I)I-I；与提交速度核对最大绝对动能误差0.000345J。另算SO(3)角速度估计，共同组旋转动能差最大0.01824J（20ms），不影响此处几十J量级结论。

**截断直接影响。** 下表为各共同组初次触地附近削减最大的末轮，使用同一物理prior计算trial候选与实际accepted对应的整帧动能；未将outer差额累加成物理耗散。

| dt ms | 帧/时间 | trial候选K J | 接受K J | 减少比例 | 全程最大joint mm：逐体/共同 |
| --- | --- | --- | --- | --- | --- |
| 1 | 248 / 0.248s | 62.858851 | 0.000054 | 99.9999% | 11.626203 / 0.000477 |
| 5 | 50 / 0.250s | 98.760428 | 29.439498 | 70.1910% | 19.408158 / 0.084446 |
| 10 | 25 / 0.250s | 98.793597 | 11.962062 | 87.8919% | 75.766440 / 0.488348 |
| 20 | 13 / 0.260s | 82.646585 | 1.708792 | 97.9324% | 82.042980 / 1.636979 |

同输入首次预测接受，整树/逐体的动能分别：1ms 49.6150/96.1335J（原提议97.7636J）；5ms72.5976/95.4291J（96.2931J）；10ms4.3929/96.7681J（100.2647J）；20ms56.7877/91.1095J（92.4086J）。这些预测接受不是物理步最终提交；5/20ms首次触地帧后续outer基本追回，下一物理步才显著急停。

**完整动力学后果。** 1ms共同组2000帧中1749帧全体平移变化小于1e-8m；机器人触地后长期维持倾斜姿态。248帧动能由末轮trial62.858851J变为accepted0.000053745J。5/10/20ms共同组可以继续跌倒，但呈现接触触发的整体急停，完整最大axis误差分别.021586/.062393/.150120°；共同1ms .00003429°。所有组primitive端点最小gap均为正，共同组约.810/1.246/1.077/1.127µm。共同比例不严格保证有限旋转下joint闭合：20ms仍有1.637mm峰值。

**过保守界分离。** 对共同组12个零比例事件，使用独立FP64球/胶囊SE(3)平面支持极值oracle检查未截断提议全路径。1ms第1124帧outer13及第2000帧outer20，完整trial路径最低gap .810192µm、最小在起点，超过.8µm安全余量；当前界仍将左脚factor置0并传播全树。5ms第187帧outer17亦为安全提议（最小2.336539µm）。其它被抽查零比例提议多确实穿地，不能把全部拒绝判为错误。说明长期冻结包含既有松界误拒绝的整树放大，不能归为所有共同截断方法必然冻结。

**能量解释边界。** 共同组最终机械能K+Ug为228.902/47.303/30.041/23.035J，初始326.941J；逐体为41.865/22.977/24.271/28.906J。冻结组保留高重力势能，不能以2秒终值差说共同组总耗散一定更大。接触冲击/摩擦本来会耗散，逐体组又有明显脱节，因此候选动能削减70–98%不等于已证明同样比例的额外非物理耗散。本实验明确量化接受运动被压缩及冻结的后果，尚无严格耦合冲击物理真值。

产物：build/g1-tree-truncation/{run_probe.py,analyze.py,check_bounds.py,summary.json,verification.json,continuous-zero-check.json,energy-comparison.png,comparison.mp4}，各组trajectory/metrics/status/summary。视频为1/20ms逐体与共同四面板原collision primitive，2s仿真/4倍慢放，含完整跌落，未用新动画替代物理轨迹。


### 2026-10-18 用户要求设计并测试anchor反馈

- [x] 设计复用现有outer/PCG的低成本反馈，保留DAT，不恢复零力曲率。
- [x] 对照正确性：直接accepted残差更新乘子、以及accepted-trial缺陷反馈；记录失败及反作用，均未通过物理验证。
- [x] 用户随后指定的状态覆写方案完成同状态锁脚重放、完整G1跌落及开销测量；未通过关节闭合要求，不代表问题解决。
本轮采用独立实验，不覆盖生产合同/库；原先额外接受内循环设计不直接作为已实现方案。本次优先验证无新增内循环的滞后缺陷反馈，必须区别于DAT完整Jacobian。


用户中途明确改用状态覆写反馈：接受anchor写回trial、DAT从帧起点重新出发。停止扩展先前乘子反馈路线，先测试这一方案；原失败数据保留。
- [x] 状态覆写方案完整跌落、锁脚同状态与性能检查。

### 2026-10-18 状态覆写反馈实测结果

独立实现位于build/g1-anchor-feedback/overwrite.py。每次DAT后accepted body.anchor写回body.trial及刚体代理trial缓存；每次DAT前恢复body.anchor=本帧body.prior，并重新绑定motion/curve和地面限制。原AL仍在DAT前更新，不增加outer/PCG次数、不叠加乘子反馈。生产代码未因本轮实验修改。与整树试验相同G1、20×10 RF、原collision primitive、无驱动、无自碰撞、2s、零力曲率关闭库及相同manifest hash。

| dt ms | 原逐体最大关节间隙 mm | 覆写方案最大间隙 mm | 覆写最大轴误差 ° | 覆写最小提交地面gap mm | 最终间隙 mm |
| --- | --- | --- | --- | --- | --- |
| 1 | 11.626203 | 9.080190 | 3.849214 | .001381 | .000083 |
| 5 | 19.408158 | 16.510891 | 6.936056 | .096328 | .000815 |
| 10 | 75.766440 | 16.280720 | 6.349249 | .171808 | .005308 |
| 20 | 82.042980 | 17.526150 | 3.186777 | .004549 | .381500 |

四组完整运行error0，没有整帧全部body平移变化小于1e-8m的冻结帧。表中地面gap是提交姿态的完整球/胶囊支持检查；没有独立复验所有连续接受曲线，不能以此替代连续安全证明。全部关节最大值来自每个物理步最终接受状态，逐outer数据另存。最终动能分别.005751/.007433/.021935/.053389J，不能据此声称能量准确；参考组也有脱节，不是物理真值。

**两处修改拆分。** 完整2s中仅覆写trial在1/20ms最大间隙13.003110/17.652669mm；仅固定帧起点为7.997198/78.062152mm；两处一起为9.080190/17.526150mm。20ms主要改善来自trial覆写，固定起点单独效果小；1ms并非两处一起最好，不声称单调改善。

**相同旧状态重放。** 保持原路径至1ms第254帧，之后才切换方案。起点与原参考逐位相同；第255帧最后一次求解的trial间隙.228452mm，接受后11.764377mm，两脚比例均为0。20轮中trial反复修正，而DAT再次产生失配。至第260帧为9.350448mm，第300帧.000209mm；这不是当场解除原锁脚。另从20ms原路径第12帧切换，至第20帧最大接受间隙12.494471mm、最大trial间隙.163161mm，error0。从头跑的峰值中，1ms第256帧左踝相邻body比例1/.073483，trial .171715mm→accepted9.080190mm；20ms第32帧左肩比例.182039/1，trial1.647079mm→accepted17.526150mm。说明反馈已传入trial，但逐体不同接受比例仍能破坏修正，G1-DROP-01保持open。

**状态和实现检查。** verify_overwrite.py验证全部帧21次DAT起点逐位等于本帧prior、最终trial逐位等于anchor、原/发布比例逐位一致（未混入共同截断）、原基准1/20ms全部提议与先前逐体参考逐位一致；两个前缀初态逐位相同。0.23s前覆写组与旧组最大平移差分别.136316/.034869/.006020/.002384mm，说明修改也影响未接触阶段有限迭代状态，不能将不同轨迹的全部差异归因于冲击反馈。

**性能。** profile_overwrite.py，无轨迹探针，从同一个20ms第12帧完整GPU快照开始，每样本50帧、6次交替重复，用Nsight CUDA graph计时。原版中位3.282593ms/帧，覆写3.525727ms/帧，增加.243134ms（7.4068%）。此为完整帧原型开销，包括额外copy/重新绑定及轨迹改变，未测L2，不把差值当作纯copy时间。原型每次接受增加prior→anchor、anchor→trial、刚体代理anchor→trial三处复制；未做融合优化。

**此前反馈失败也保留。** 只把joint乘子更新改为accepted残差的dual组1ms第1308帧error16；加入冻结缺陷c(anchor)-c(trial)的defect组第461帧error16。20ms两组即使error0，仍出现米级至百米级关节失配，均失败。check.py独立FP64核对残差误差约7.4e-8m，RHS最大差.735N（k=1e7），LHS不变、零反馈prepare一致；没有据此把不稳定解释为实现通过。mobility近似仅跑.3s短测，未完成全程/物理验证，用户切换任务后停止扩展，不作为可用方案。

产物：build/g1-anchor-feedback/{overwrite.py,analyze.py,verify_overwrite.py,profile_overwrite.py,summary.json,overwrite-verification.json,timing-summary.json,timing.nsys-rep,overwrite-comparison.png,comparison.mp4}及各组trajectory/metrics/status/summary。视频为1/20ms原版与覆写的完整2s四面板，4倍慢放。自碰撞、软刚sandwich及完整连续安全独立验证未做，实验未采用到生产。


### 2026-10-18 整体DAT误锁重审与改进设计

用户要求不把当前locking视为不可避免，多刚体可用CCD，应修改整体DAT。
- [x] 核查接受合同、数学、shape_direction、curve_fraction及两pass相对传播。
- [x] 区分已证实误拒绝与真实阻挡，给出分阶段整体改进设计，见contracts/dat-unlocking-experiment.md。
- [ ] 实现紧几何接受与完整场景/性能验证。本轮仅设计，不改生产。

明确证据：shape.py:435的shape_direction使用全形状最坏法向速度，扣除半径乘角度平方余项和舍入裕量。中心球纯旋转即几何不变，该界仍可产生负的方向系数：若法向与旋转轴垂直，主项为-r|theta|-.5*r*theta²，属于保守运动材料点界而非形状支持函数的精确变化。model/body_dat.py:curve_fraction还取min(gamma*root,root-1e-3)，使root<=1e-3变成零，不应把其零值称作真实零TOI。dat_accept.py:direction_coefficients将曲线二阶余项线性化到整个参数区间；accept_pair从零开启贡献起步，固定两pass只给可行下界，不是最大安全接受量。微小gap下共同运动可能被严重压低；精确零gap且互相依赖的开启循环可保持零不动，仅加pass不是完整修复。

已保存连续oracle仍提供直接反证：共同1ms第1124帧outer13与末帧outer20整条提议最低gap .810192微米，5ms第187帧outer17为2.336539微米，均被原规则置零；另有提议实际穿地，不能全部放行。此前不能从这一保守实现的失败推断接触安全与关节保持不可兼得。

核对Rigid IPC官方页面https://ipc-sim.github.io/rigid-ipc/：其曲线CCD将旋转轨迹检测分解为带最小分离的线性CCD序列，支持更紧连续验证路线，但页面同时说明效率局限，不能据此保证本项目替换后更快。候选设计保留快速安全证明，仅不确定候选精算，真实阻挡才进入约束方向修正；各接触依赖必须联合重验。未实施CCD对照性能测试，未证明一般曲线/混合系统安全。

### 2026-10-18 用户要求实际验证最小DAT收紧是否足够

用户认为仅收紧球/胶囊对地面不行，要求尝试。
- [x] GPU连续高度极值接受，与独立FP64参考核验；发布余量的严格保证仍未通过，见下。
- [x] 原状态流程下G1完整1/5/10/20ms跌落，记录关节误差、零比例、最小gap。
- [x] 同输入旧误锁帧及无探针开销对照；几何误锁改善，但关节闭合未解决。
只在build/g1-tight-plane中实现隔离路径，不修改现有生产代码或默认库。


**最小收紧实验结果。** build/g1-tight-plane/kernel.py在原地面prepare之后覆写body.factor，使用原FP32 body.motion和原anchor，GPU FP64 Rodrigues高度极值及首个不安全区间28轮二分。真实接触/AL、trial、20×10 PCG及DAT逐体接受完全不改；没有上轮trial覆写、整树共同缩步或关节投影。记录器还保存每轮body.motion。normal-reference库及manifest与前轮相同。原GPU prepare仍执行，故这是增加诊断核的实验，不是已经融合的性能实现。

| dt ms | 原版最大joint间隙 mm | 新版 mm | 新版最大轴误差 ° | 新版最小提交gap 微米 |
| --- | --- | --- | --- | --- |
| 1 | 11.626203 | 8.238380 | 10.503986 | .796609 |
| 5 | 19.408158 | 12.570860 | 5.455171 | .797808 |
| 10 | 75.766440 | 11.413943 | 1.783932 | .799098 |
| 20 | 82.042980 | 22.056421 | 3.923213 | .796598 |

全部完整2s、error0，无整帧全体平移变化小于1e-8m的冻结。关节问题仍open。最大误差不是仅由开始阶段瞬时值定义，指标来自每帧最终accepted状态。

**同输入的改善。** 原共同截断保存的1ms第1124帧outer13、末帧outer20和5ms第187帧outer17，旧最小factor为0，新核均为1；独立连续最小gap约.808856/.808856/2.337205微米。使用保存pose和重构FP32 motion，与此前完全FP64 Log oracle数值略不同。900条随机body路径相对独立NumPy连续前缀极值二分参考，最大factor差4.12e-7；全部接受连续路径正gap。中心球/胶囊支持处理使用球心而不是半径材料点速度。未对所有退化情形证明严格区间正确性。

原逐体1ms路径先运行254帧，再接入新接受器，初态逐位一致。第255帧原来11.626203mm的accepted误差降为.000170334mm，trial为.000170355mm；至300帧最大仅.001164955mm。这证实旧锁脚事件可由紧几何接受解除，而不是必然需要关节算法改变。

**为什么全程仍失败。** 从头运行的新1ms第601帧left_knee_joint，trial间隙.000483507mm，accepted8.238380mm；两body的factor为1与6.552785e-6。被限小腿完整提议连续最低gap=-.413244mm，是真实穿地，不属于旧松界误拒绝。20ms第19帧left_hip_yaw_joint，trial .473716mm→accepted22.056421mm，factor1/1.819831e-7，被限侧完整路径最低gap=-20.016253mm。5ms和10ms最大事件同样真实穿地（-1.172177/-12.923867mm）。所以收紧检测有实际收益，但逐体接受在真实阻挡下仍可拆开关节；这不证明其它DAT/CCD方案无解。

**数值余量试验及边界。** 首版严格检查初始gap>=.8微米，但FP32发布可降至.7455微米，随后大量零步长，结果保存strict-*；不能用它证明几何改进无效。另试min(.8微米,g0/2)的自适应目标，发生约2至58纳米负gap并产生锁死，保留adaptive-*失败数据，未采用。最终恢复固定.8微米并在核内复现生产FP32姿态接受，再对发布不足余量的候选在安全前缀内24轮二分回退。独立全轨迹连续oracle最低gap为.800000/.800000/.789010/.785745微米；实际提交仍为正。1/5ms原始起点无低于余量事件；10/20ms仍有8/3个body起点略低于.8微米，说明不同表达式/发布算术的约十纳米差异尚未被完全覆盖。零factor次数1/5/10/20ms为139/24/29/19（总body-path数1260000/252000/126000/63000）；连续整段达到.8微米却被限步的事件为0。未证明严格固定余量或所有FP32路径安全，不可当作生产就绪。

**成本。** 同20ms第12帧GPU快照、6轮交替、每样本50帧，Nsight无轨迹探针，中位原版3.323048ms/帧，新诊断原型6.168115ms，增加2.845066ms（85.62%）。最终计时timing-isolated单独执行，无其它GPU实验并行。FP64极值/二分、FP32发布复核且旧prepare仍执行均包含在内；未做核融合或L2统计，不据此断言优化后紧界必然同样慢。原型既未解决全程关节闭合，性能也不合适，因此未采用。

产物：build/g1-tight-plane/{kernel.py,run_probe.py,check_kernel.py,verify.py,analyze.py,peak.py,profile.py,kernel-check.json,verification.json,peaks.json,timing-summary.json,timing-isolated.nsys-rep}及各场景trajectory/metrics/status/summary。strict-tight1-repeat为命令dt拼写导致的1ms重复，metadata准确、轨迹逐位重复，未冒充10ms；正式tight10使用.01s。随机核验证、同初态检查、语法检查、ruff format及git diff --check完成。未改生产源文件。

### 2026-10-18 仅在关节空间截断运动的方案核查

用户提出：将运动投影到关节空间，只允许DAT截断关节空间的量。
- [x] 核对已有IK接受实验与当前关节合同；确认可仅改变接受器，动力学仍为maximal BSR+PCG，dual state不变。
- [x] 明确截断后以FK发布anchor，树关节在舍入精度内闭合；连续验证必须改为关节插值+FK曲线，而非已有逐body SE(3)插值。
- [ ] 实现/性能/混合场景验证未进行，此轮仅评估。

具体候选：从闭合anchor的浮动基座姿态和各joint坐标出发，将全部trial body运动按质量/惯量度量投影为关节提议；接受变量为各关节（含浮动基座适当切空间块）的缩放量。沿固定最终缩放量定义整条关节插值/FK路径，连续检查全部受影响碰撞，最后直接发布FK姿态，不另做逐body缩步。不是把动力学装配/PCG重新改成minimal。G1接受变量为6基座+29joint，动力学仍30body×6。

限制：一个joint改变全部后代body的轨迹，祖先/后代的运动可相互抵消；独立缩小某个joint可能取消让开运动，旧alpha与旧候选覆盖均不能直接沿用。一个接触必须联合限制相关joint量，并在其它限制改变后重验受影响路径；不给整棵树强制共同alpha作为默认替代。简单JN=0仅保持线性化约束，有限旋转需FK参数化；已有失配anchor无法靠取角度直接恢复且保证安全，需要从闭合初态开始或单独解决恢复。闭环不属于树FK自动保证范围。投影和接受修改提交速度/能量，原trial AL反力仍需物理验证。当前核查不承诺无锁或低开销。

### 2026-10-18 关节空间截断与DAT证明的兼容性

用户质疑关节空间截断可能破坏DAT数学原理。
- [x] 依据docs/math/dual-state-dat.md明确：当前安全证明使用每个端点/owner自己的接受标量、固定分离法向、对该独立运动有效的方向下界，以及从零开启量单调传播。不适用于直接把owner替换为joint。

FK下一个碰撞点同时依赖多个祖先关节，轨迹含多个旋转的复合和交叉影响；逐joint减小接受量可能取消另一joint的让开效果。原逐body曲线余项与标量闭合/开启系数不能直接证明新的FK路径安全。仅终点FK闭合、仅局部Jacobian/JN=0、仅对每joint各做一次独立检查均不足。可以对完整FK路径重新建立保守界和联合接受证明，或以曲线CCD重新认证，但前者是DAT数学扩展、后者是更换安全证书，均未实现/验证。上一答仅说明树关节闭合的结构性收益，不应暗示原DAT安全保证可同时保留。未修改主数学或生产路径。

### 2026-10-18 实验ABD关节兼容DAT

用户要求“你试试吧。我们的目的是把dat改造成对约束兼容”。使用数学算法技能，实验合同abd-joint-dat-experiment.md先行，生产源文件不改。
- [x] 建立ABD线性关节约束内的联合接受GPU原型，不逐体截断后投影。
- [x] 两连杆和G1实际保存提议，核验关节/接触联合可行、仿射路径及形变；形变验收失败。
- [x] 独立CPU参考及GPU成本，区分几何接受与完整动力学，记录失败。

**实现与范围。** build/abd-joint-dat/{reference.py,kernel.py,evaluate.py}实现静态地面下的ABD联合接受：G1每世界坐标分量120维、58行线性关节约束，零空间62维，三个分量共186维。模型常量的加权投影P和零空间响应B由离线CPU参考准备并上传；图内投影、支持几何、选取违反条件及更新都在GPU，不回读控制。接触修正在关节零空间内完成，不再逐body接受后拉关节；全部输出保留完整仿射矩阵，不投回旋转。现原型不是完整12维ABD动力学，也未接生产DAT。

**数学边界。** 球/胶囊按真实仿射像支持函数验证，不使用刚性半径公式。点重合/有向轴相等为线性约束，静态地面gap的超水平集为凸集。两个可行端点间的仿射直线，因此在精确算术下全程满足这两类条件；不是借用旧逐body DAT的两pass证明。GPU误差及非翻转不由这一论证保证。当前只验证浮动revolute树与静态地面，任意刚刚、自碰撞和刚软候选及生产失败接线未实现。旧anchor已脱节时先单独恢复成可行仿射anchor，恢复量明确保留，不冒充原始动态轨迹。

**两连杆。** 原trial连接精确闭合但下杆穿地。1次接触修正后，最大关节点分量误差5.55e-14mm、轴向量残差4.93e-32、最小gap .8微米；SciPy SLSQP独立优化给出相同结果和目标.00291310138，说明不是迭代不充分制造的形变。但是最小奇异值.817508，即18.2492%压缩，最大奇异值1.057985。这是关节/地面可行、刚体形状不合格的结果。图two-link.png展示初态、穿地trial、仿射接受。

**G1固定提议重放。** 共2101个提议：旧逐体1ms全2000帧的最终outer、20ms全100帧的最终outer，以及tight-dt1第601帧最终outer的真实阻挡事件。每个提议独立，不是新仿真连续运行。全部接受与单列anchor恢复在1024上限内通过，实际最多11次接触修正、中位0次。最大关节点分量残差3.72e-12mm、轴向量3.98e-14；最小端点gap .799927微米，17个路径采样最小.799916微米（相差约8.4e-11m，在设定1e-10m可行性容差内）。对所有输出，相对任意本例恢复后的可行anchor的质量度量运动范数未增大；这不是完整物理能量或反力正确性保证。

**形变失败不能隐藏。** 65/2101个输出最大主伸缩偏差超过1%；全部样本最小奇异值.332631、最大1.414292，出现1个body行列式为负，最小det=-.471260。其中最坏一例原trial就有33.9mm关节误差，单纯关节投影已产生66.7%形变。排除这类坏trial后，2076个满足位置分量误差<.1mm、轴向量分量误差<.001的提议，仍有最大13.7846%形变：20ms第43帧，原trial线性关节投影仅.0607%形变，接触修正后13.7846%；独立充分求解参考也为13.7789%。所以这不是只由坏输入或GPU迭代不足造成。

tight-dt1第601帧原接受间隙8.238mm，仿射联合接受降至约1.3e-12mm，最小gap .8微米，用2次接触修正，代价是最大主伸缩偏差.70072%。该输入anchor已经脱节，单列初态恢复包含矩阵元素约.0671的最大改动，不宣称完整模拟已解除该事件。原2101个anchor中1350个位置分量误差>.1mm，最大81.1032mm，不能将逐提议恢复当作无需代价的在线状态替换。

**核验。** P幂等误差2.00e-13，CP最大6.08e-14；CB绝对误差6.36e-11（B包含较大惯性逆权）。GPU与CPU同算法代表样本差最多约2.1e-14，接触支持梯度另做中心差分。SLSQP参考覆盖两连杆、旧锁脚、最坏输入、11次修正、tight601及好trial最大形变；均成功且非线性原约束通过。贪心半空间投影不宣称最近解：11次样本GPU目标2.81508e-6，充分优化参考2.52025e-6，相差约11.7%。W1/W8同输入逐位重复验证；初态缺陷、几何形变与可行性容差均单列。

**GPU成本。** Nsight仅测接受核，单world、1 block×128线程、FP64诊断，100次调用/graph、10轮。不受限/2次接触修正/11次修正，中位kernel分别28.057/35.366/71.245微秒，包含图内launch间隙的每次约28.102/35.412/71.295微秒。232寄存器/线程，5504B shared，localMemoryPerThread=0，未测L2。不能将其报为整帧速度；全矩阵P投影、离线CPU矩阵准备和串行选择违反约束仍是原型成本，未做生产稀疏化/融合。TileLang自动同步规划对33个shape分支报非warp一致；此独立核关闭自动插屏障，所有shared阶段已有显式全block屏障，未改全局编译策略。

**状态。** 本轮完成了约束兼容接受算子的几何实验和成本测量；刚体形状、体积不翻转、真实ABD刚性势/动力学、一般接触及生产初始化均未通过/未接入，G1-DROP-01保持open。不能以关节精确闭合声称机器人模拟已解决，也不能因形变失败说DAT与关节必然不兼容。生产源文件未改。

### 2026-10-18 ABA 双向递推与 DAT 联合投影：方案核查

用户提出将 ABA 的 forward/backward sweep 与 DAT 结合，实现满足关节约束的投影。本轮只核查方案，没有实施授权或生产改动。沿用 mathematical-algorithm-development 工作流。

- [x] 核查树递推可以承担的局部质量加权关节兼容响应，以及普通 ABA 不能独自完成的多接触不等式选择。
- [x] 对照原 IK 接受实验的有限转动、连续路径重验及 dual state 边界。
- [ ] 实现、实际 G1 跌落、混合接触及 GPU 成本未验证；G1-DROP-01 保持 open。

候选解释：保留 maximal trial 和现有动力学，只在接受器中以树结构消元求协调位姿增量。接触限制应由 DAT 几何见证导出，不能把原逐体 alpha 当作改变方向后的安全保证；也不能把碰撞点无条件焊死。固定线性化与接触子问题中，向根汇总子树惯量及修正响应，再向叶恢复关节/刚体增量；约束信息的表示和多接触耦合求解仍需设计。普通 ABA 的树响应可以复用因子，多接触需要 active-set/约束迭代，不能声称一遍递推精确解决所有不等式。有限位移通过关节坐标与 FK 发布可保证树关节闭合，但实际连续 FK 路径必须重新作 DAT 安全验证；旧 anchor 已有失配须单独处理，不能只做齐次切空间投影掩盖误差。没有宣称 GPU 更快或旧 DAT 证明自动成立。

文献核查：Sathya 与 Carpentier, Constrained Articulated Body Dynamics Algorithms, IEEE T-RO 2025，作者页 https://simple-robotics.github.io/publications/constrainedABA/ 与论文 main.pdf。论文用近端优化重述 ABA/PV 并提供约束递推；其线性复杂度结果不能等同于任意多接触非线性投影一次解决。本文不是 DAT 兼容性的证明。

### 2026-10-18 DAT 等效力与 Riccati 结构参考验证

用户澄清：将 DAT 截断抽象成力，实现等式传播；只借用 forward/backward 或 Riccati recursion 结构，不做 ABA 动力学。遵循独立实验合同 docs/records/archive/contracts/riccati-dat-projection-experiment.md，生产不变。

- [x] 按用户后续澄清改为逐 vertex/contact manifold 法向载荷，不使用 body alpha；实现树结构消元/回代。
- [x] 与独立稠密约束解比较；一次独立估力传播不能保持接触限制，反力反馈后的线性参考通过。
- [ ] 实际有限转动 DAT 接受器及完整 G1 未验证；G1-DROP-01 保持 open。

**用户关键修正。** 反力必须定义在 per vertex/contact manifold 上，不是基于逐体时间比例。此前原型第一版中 body alpha 对应载荷只作一次传播的失败诊断，现已从最终参考代码删除，改成每点 Jacobian 转置载荷。保留每个支撑点的法向、间隙、力臂及约束；仅在树传播入口汇总合力/力矩，不能平均几何限制。用户请求的这个修正已反映在独立合同。

**实现。** build/riccati-dat/check.py 为离线 FP64 代数参考，不是 CPU 运行时新增阶段。G1 原30body/29joint，33shape展开成64个平面支撑点（capsule 两端球各一），给定共同向下.35m的合成增量；不是跌落重放。树节点6维二次消息，子→父消去1维revolute增量，父→子回代；固定度量/几何下因子可复用。逐点法向乘子经 Jᵀ 写成6维载荷；未向物理力、trial或AL乘子写入。质量度量下使用载荷单位 kg·m/角项kg·m²；若解释为力需全局除dt²，不改变此最小化解。

**结果。** 40个随机载荷与独立稠密零空间解最大分量差8.47e-9，树等式残差1.43e-12；大逆惯量响应下报告绝对数值，不当位置误差解释。接触响应矩阵与独立稠密算子差6.95e-13，对称残差1.78e-15。逐点手工合力/力矩与 Jᵀλ 差1.39e-17，虚功一致性差1.31e-18。独立逐点估力后只传播一次，最低线性gap=-.099274888m，说明忽略点之间及关节耦合不能形成安全解；不是实际仿真穿透。以接触乘子作为未知量联合求解，10次小活动子集求解，8个正乘子分布在2个body，最低线性gap=.799910微米，关节等式残差9.29e-17，互补残差7.31e-13。

独立SLSQP从零可行增量启动，与树响应解相差1.81e-4（原始目标停止容差不能保证小惯量方向准确）；按其独立识别的活动集用稠密KKT进一步求解后差2.46e-9。共面/近共面支撑带来冗余，KKT用rank-aware最小二乘，不假设每点乘子唯一；独立非负乘子stationarity核验1.79e-15。参考解最坏线性约束残差-2.28e-10m，在1e-9m核验容差内；未把它隐藏成严格零。结果保存在summary.json。

**边界。** 此验证只证明固定线性化的树传播与逐点约束投影一致，不证明非线性有限运动、连续路径、DAT原两pass证明、自碰撞/软体相对运动或性能。参考显式构造接触响应矩阵并反复调用树算子；不是已确定的GPU布局。仍需用实际DAT几何安全边界和运动更新形成完整接受器，不能宣称G1跌落问题解决。生产未改，G1-DROP-01保持open。

### 2026-10-18 逐接触反力树递推：有限转动实验

用户授权“试试”，沿用逐 vertex/contact manifold 反力、Riccati 消元/回代，保持 dual state 和 maximal 动力学。
- [x] 核查保存anchor；严格小误差筛选未覆盖主要失败事件，改从原始闭合初态连续重放trial目标，不修补旧anchor。
- [x] 完成有限转动/FK参考及逐点/路径验证；帧末目标重放通过，逐outer重放发现失败，未通过整体接受器验收。
- [x] 逐outer安全接受失败，因此本轮不接生产、不迁移GPU；完整闭环跌落与GPU成本仍未验证，G1-DROP-01保持open。
相关合同：riccati-dat-projection-experiment.md、ik-dat-acceptance-experiment.md、robot-articulation.md；数学基线 dual-state-dat.md。

**实现与范围。** build/riccati-dat/{core.py,nonlinear.py,replay.py}：30body/29joint/64个sphere或capsule端球支撑点，质量/惯量目标、树二次消元/回代、独立接触乘子参考求解。有限更新使用根SE(3)+joint角的FK，刚体无仿射形变；没有逐体时间比例或关节树共同alpha。动力学trial为此前tight系列保存值，AL/惯性/控制没有随新anchor重算，故所有结果均为接受器重放，不是新完整物理仿真。输入初态FK修正仅6.388e-8m；后续anchor始终取本接受器结果。

**连续几何。** 根平移线性、旋转指数、joint角线性插值后FK；每点路径展开为祖先旋转作用于固定杆臂之和，以各层角速度范数和的平方构造二阶导数上界，再用区间端点减K·区间宽²/8认证。全部已接受路径的计算下界严格为正，阈值1e-10m；这不是全程保持.8微米余量或严格定向舍入区间证书。终点目标.8微米。只检查静态地面原球/胶囊，没有自碰撞/刚软耦合证明。

只解终点时，20ms第14帧终点安全但FK途中穿地，必须加入具体点的路径见证。先逐点添加，10ms第27帧12轮后仍有2.263微米穿透；细化同一点最危险路径参数仍有1.751微米。改成同一见证位置的整组违反点一起加入后，该序列通过；未靠全局缩步。解析见证导数为路径处祖先关节轴叉乘力臂，加根指数插值链式导数，经虚功拉回当前终点的根载荷与父子反向力矩。

**帧末目标重放（每帧只取最后一个outer）。**

| dt | 输入/接受帧数 | 中位/最大线性化次数 | 最大附加见证数 | 说明 |
|---|---:|---:|---:|---|
| 1ms | 2000/2000 | 3/21 | 4 | 逐点见证、差分路径导数原型 |
| 5ms | 400/400 | 4/49 | 9 | 同上 |
| 10ms | 200/200 | 4/23 | 35 | 整组见证、细化危险位置、差分导数 |
| 20ms | 100/100 | 4/76 | 8 | 逐点见证、差分导数原型 |

各组均覆盖2s源目标序列，初态一致，但见证策略不同，不作为性能横比。最大连接距离2.53e-15m，按源joint框架测量轴误差约7.35e-8rad，刚体旋转奇异值偏差<9e-16。没有全部body平移变化小于1e-8m的冻结步骤。这只表明给定目标序列可投影，不证明动力学能量、接触力或关节力正确。

**逐outer真实接入条件失败。** 20ms改成每帧20个保存trial依次重放，前25帧500次接受均通过；第26帧outer1失败。该步累计132次线性化（含路径见证修正，末个子问题60次预算），终点穿地.938803微米，末次最大转角步约.0093rad。已接受部分最难一步199次线性化、最多75个路径点见证，不能声称一遍forward/backward即可安全接受。解析导数和差分导数重放均在同一位置失败：解析失败gap=-9.3880297e-7m，差分=-9.3879930e-7m，因此不是差分噪声才触发该失败。解析重放约75.49s主机耗时，差分约472.59s，均为离线参考且非隔离GPU计时，不能换算为生产帧耗时。

**停止条件对照。** 另测只要求已知约束可行、相对trial的质量/惯量目标不增、完整路径验证通过就接受，不再要求投影驻点。仍在第26帧outer1失败：累计77次线性化，终点穿地2.034044微米；末次平移修正9.8875e-5m、转角.01186758rad，相邻修正向量余弦=-.9999924356，确认近反向振荡。该模式前500次接受的目标下降已独立复核，非通过放宽安全门槛得到。最后一次尝试未发布。故当前失败不能仅归因于过严驻点准则；局部线性化的全步更新对有限旋转几何尚不稳健。没有据此声称该思路数学上无解，尚未测试线搜索/更准确约束曲率等后续方案。

**代数与数值核验。** 目标方向导数中心差分误差1.67e-9；路径点解析导数与独立方向差分虚功误差6.99e-11；10条随机FK曲线二阶导数差分均在推导上界内，最大比值.975102。40个随机载荷树算子与稠密参考核验仍通过。独立4x4齐次变换逐帧重建，对每组最难8段各257点重采样均正gap，位置与接受器FK差<3e-15m；采样仅作交叉验证，不替代连续上界检查。

**参考接触求解与成本边界。** 简易活动集在冗余点循环，直接dual SLSQP和部分OSQP配置出现提前停止/大迭代数。最终参考以树响应构造接触矩阵、特征分解有效子空间、单位Hessian primal QP，再以非负最小二乘恢复点反力，并核查原始约束残差。数值秩阈值1e-13·最大特征值不是新增物理罚刚度；未加入接触softening，但该显式矩阵/分解不是生产设计。每个非线性轮次目前需多个树响应、接触求解和几何核验，不能以两遍树结构声称总成本很小。GPU寄存器/shared/L2、完整闭环和general DAT均未验证。

产物：nonlinear-summary.json、*-replay.json/npz、*-failure-trace.json、nonlinear-check.json、replay-verification.json、progress-verification.json。所有代码在ignored build/riccati-dat，生产源文件本轮未动；ruff format、compileall、原线性参考复测完成。

### 2026-10-19 用户追加 constrainedABA 对照

- [x] 阅读指定论文 Algorithm 1–3 及与原 Newton/KKT 的映射。
- [ ] 在相同 G1 几何约束上测试固定分解、后续仅更新力的 reduced sweep 思路。
- [ ] 明确线性等式子问题与原不等式 QCQP 的差别；保留曲率与几何证书，不将子问题计时冒充完整 DAT。

论文 https://simple-robotics.github.io/publications/constrainedABA/static/paper/main.pdf 。
此次与 megakernel 优化同属独立 DAT 实验，不修改生产 dual state。

用户追加：允许普通 QP，固定罚参数。补充核验项：
- [ ] 固定安全半平面，不丢弃有限旋转安全界。
- [ ] 固定因子 + 松弛投影/乘子更新，同输入 HPIPM QP 比较。
- [ ] 报告完整计时和相对原 QCQP 的运动/目标损失。

2026-10-19 用户决定停止 cABA/QP 扩展，专心稠密优化。已执行同精度/同停止条件完整 IPM 对照（caba-fused32-ipm-paired.json），树版本仍较慢，2000步重放于 frame19 outer4 出现FP32树pivot失败（caba-accuracy-replay-failure.npz）；未采用。固定半平面 QP 相对原QCQP在固定54接触案例改变支撑点位置22.63mm，固定rho splitting-AL扫描未在2000次以内满足该困难例的精度和可行性；保留证据，按用户指示不继续扩展。之前关于变Jacobian妨碍采用cABA的表述不成立，正确对照为每Newton步各做一次分解并复用两个右端。

### 2026-10-19 Implicit primal-dual IPM 用户追加试验

- [x] 阅读2604.00364及官方实现，核对FP32、分解复用和predictor-corrector适用性。
- [x] 同输入QCQP/固定QP数值检验，报告迭代、分解次数、FP32几何和HPIPM位置误差。
- [ ] GPU完整计时尚未进行：本次数值试验未出现降低迭代且有效复用分解的候选，保持性能问题开放。

合同 implicit-ipm-dat-experiment.md。此前constrainedABA不再推进，稠密最快已验证版本保留。

#### Implicit IPM 本轮证据与结论

阅读论文及官方 `build/i2pd-reference/src/solver.jl`，实现独立Python数值原型 `build/riccati-dat/implicit_reference.py`。**没有将此原型接入GPU或生产，不报告其CPU耗时为GPU性能。** 论文的predictor-corrector仍属后续工作；本次明确区分原结构、retraction消元变体和保留Mehrotra的有界增广Newton对照。

1. 数学验证：隐式完整Jacobian中心差分及未消元Newton残差通过；30组随机状态的有界增广方向与原带1e-6 dual regularizer的正规方程方向相对差最大1.7153e-14。`implicit-algebra-check.json`。
2. 按官方结构的Python移植使用FP32/FP64、sigma=0.1/0.2/0.8，分别检查冷初值及官方Ruiz40轮/松弛KKT初值。自由lambda/slack更新的正性线搜索在多数测试中停滞，FP64亦出现。`implicit-fixed-check.json`、`implicit-scaled-check.json`。这是本地移植/这些输入的结果，未直接运行Julia原程序，不以此断言论文方法普遍失败。
3. 仅存x/v、通过retraction恢复lambda/slack的实验，及共享因子的chord校正：`implicit-retracted-check.json`。没有找到在三个困难输入上同时保持精度并减少迭代的统一配置。其变化不冒称官方算法。
4. **保留Mehrotra、换有界增广直接方程**：FP32状态/矩阵/分解/回代，在全部12固定QCQP输入通过原FP64几何证书与HPIPM支撑点位置检查。最大位置差0.0332816mm；开启theta=.2冻结为0.0332980mm，亦12/12通过。`implicit-pc-position-check.json`。这只是固定输入数值原型验证，未完成自有anchor全程或GPU验证。

|困难输入|现有GPU稠密更新轮数|有界增广FP32更新/分解/回代数|跨轮冻结更新/分解/回代数|
|---|---:|---:|---:|
|30接触，index260|12|13 / 13 / 26|35 / 10 / 79|
|38接触，index399|14|14 / 14 / 28|14 / 14 / 41|
|54接触，index500|12|12 / 12 / 24|12 / 12 / 35|

原GPU基准是已测的31维正常方程；此Python对照保留当前QCQP及dual regularizer，但不能把FP32 augmented/LU与原混合精度/对角方向正则的差异全部归因于隐式公式。表中回代包含失败冻结试解及必要的corrector重新计算，初始化之外无隐含分解；iteration为实际更新次数。

冻结theta扫0.001、0.01、0.05、0.1、0.2（`implicit-reuse-sweep.json`）：前三档这三个输入没有减少分解；0.1在30接触从13分解降12，但更新增18、回代48；0.2降10分解但更新35、回代79。其余两输入均不能少分解，额外试解成为开销。此完整残差条件保证的是线性残差，不能保证非线性迭代数不增加。

此实现保持论文有界B对角，需要123/131/147维对称不定增广系统，而旧已验证路径为31维SPD。没有把它再除以B消元成易病态SPD后冒称保留论文数值优势。后续若优化结构消元，仍须独立核验；本轮不由维数直接断言GPU必慢。

本轮决定：数值上证实有界增广predictor-corrector可以FP32工作，但没有实现减少迭代且有效复用分解的性能目标；暂停GPU移植，不替换已验证稠密快版。100us预算未达成，尚无本方法GPU时间。不存在新的生产路径或commit。

### 2026-10-19 用户纠正：必须优化实际GPU耗时

- [x] 回到当前稠密GPU内核，减少工作精度转换、FP64计算及串行工作。
- [x] 同输入完整GPU配对计时，保留实测更快的Cholesky候选。
- [x] 更快候选通过固定输入和2000步HPIPM/几何核验；100us预算仍未达到。

不再以隐式IPM CPU数值试验代替性能交付，生产脏改动不触碰。

#### 复用gate口径错误已定位并修正

用户指出35轮不合理。审计 `reuse-gate-audit.json` 证实：30接触第2轮predictor/corrector增广相对残差0.05985/0.06978通过theta=.2，但原未消元Newton相对残差0.91894/1.00173；stationarity分量相对误差4.49/5.06。原变量恢复将增广残差(e1,e2)变换为(e1-Aᵀe2, -lambda*e2)，直接照搬增广范数门槛不控制原PDIPM方向质量。primal步长当轮0.012726，之后多轮趋零，形成35轮停滞。此前“复用没有价值”的推断不成立，该失败属于本实验对Mehrotra扩展的gate移植错误；不归罪于论文implicit算法。

修正后预测及校正RHS均检查原未消元Newton残差，同theta=.2；失败重分解并重算两个方向。30接触恢复13更新/13分解；38保持14/14；54为12更新/11分解（原12/12），确有一次复用。12固定输入仍全部通过几何/HPIPM位置验收。原错误gate证据保存在implicit_reference_old_gate.py、implicit-reuse-old-gate.json、implicit-pc-position-old-gate.json；修正数据implicit-reuse-corrected-gate.json及implicit-pc-position-check.json。尚未把该增广矩阵复用版本移到GPU，不把其省一次分解冒称GPU加速。

#### GPU性能优化已实际执行

当前稠密路径的新候选均在单CTA内完成完整IPM，最终原始输入几何证书FP64；没有生产接口、dual state、DAT几何或接触算法变动。

1. `dense_work32_kernel.py`：驻留系数/状态/残差/求解统一FP32，避免零碎mixed matvec导致的转换成本。全运动直接接受及冗余行判定使用原FP64输入，保住1042次直接接受。2000/2000步，自有anchor保存trial，HPIPM逐步独立参考；最大点误差0.0477379mm、连续下界8.00276e-7m、最大关节误差1.00767e-15m，最大迭代16，与旧版一致。工作版硬件资源150寄存器/thread、50800B shared/block、0 local/thread（Nsight Systems），旧panel版254/86896/0。无L2性能计数器，不宣称量化L2节省。
2. 进一步减少中间RHS权重发布、融合回代dx写出和位移归约；仅此融合无稳定性能收益，不单独宣称加速。全寄存器Cholesky也无稳定收益，未选作最终候选。
3. `dense_inverse32_kernel.py`：32阶平衡矩阵一个warp寄存器直接Gauss-Jordan sweep，复用逆矩阵处理两个RHS，删去两次逐元素三角依赖链。FP32逆矩阵oracle条件数1/100/1e4/1e6全部有限，解相对误差约1.6e-16/7.52e-7/2.12e-5/1.43e-3；明确不声称与Cholesky相同稳定性。2000步证书通过，最大点误差0.0598458mm；少数步迭代增加，最大26，需另查尾部性能。
4. `dense_fast_kernel.py`：在上述direct inverse上把初始lambda从1降至0.01，保留x=.5冷启动、原停止尺度及regularizer。30/38接触迭代从12/14降10/11，54保持12。2000步通过，最大点误差0.104917mm，连续下界8.00337e-7m，关节误差2.13e-15m，0物理目标增加，0比两遍截断目标差，1042次直接接受不变；IPM迭代中位8、p95=12、p99=15、最大25。仍是有限保存trial重放，不是闭环动力学证明。

同进程交错Graph完整kernel计时（每graph10次独立冷求解，预热60轮，20组，不含编译/几何/上传/HPIPM）：`dense-fast-paired.json`。

|输入|此前最快swizzle混合版us|dense_fast us|此前/当前迭代|
|---|---:|---:|---:|
|30接触|425.882|164.203|12 / 10|
|38接触|493.914|180.112|14 / 11|
|54接触|438.349|201.009|12 / 12|
|8 worlds困难批量|438.468|200.534|12 / 12|

计时是一完整QCQP调用，8world行为一个批量调用，不是单Newton步或20outer整帧。100us预算仍未达到。`work32-phases.json`修正每个correction的阶段边界；输出与无插桩版本逐位相同，诊断比例Cholesky24.3%、三角回代25.4%、Gram19.0%，因此后续优化针对分解/回代依赖，而非继续盲改CPU原型。

尾部反证与修正：`dense-fast-tail-paired.json`取自身重放>=15轮输入中最困难五例，逐输入重新对照旧版与work32。step845纯FP32 inverse版25轮349.78us，旧版9轮325.02us，work32版9轮192.34us；故不能只凭典型输入宣称无退化，也不采用该版本为最终默认。

只将inverse乘RHS的32项点积改FP64累加，其余sweep/矩阵/状态保持FP32，`inverse-dot64-tail-paired.json`：同一步25→8轮，349.78→149.42us；其余四例分别219.41/181.66/167.29/168.48us，均快于同进程work32的243.69/234.02/232.12/234.25us。证实尾部问题至少有很大部分来自FP32点积抵消，不能仅归咎于逆矩阵本身。待完整重放后选择最终版本，原失败数据不覆盖。

进一步完整重放揭示：FP64 inverse-dot修正虽然解决上述五例，新的自有anchor轨迹仍出现单步34轮。不能据局部五例宣布求逆路径尾部问题已解决。该路径继续保持实验候选，不作为最终稳定快版；物理证书通过与性能尾部通过是两个独立要求。最终选择优先使用无直接求逆的FP32 Cholesky候选，再独立检验初始lambda=.01减少迭代的收益。


#### 本轮最终保留版本（覆盖前面各候选选择状态）

`build/riccati-dat/dense_fast_kernel.py`及`dense_fast_ops.py`是本轮保留的单一实验快版：FP32驻留工作、Cholesky、原两RHS共用分解、初始lambda=.01、FP64输入安全证书；没有运行时算法选择或求逆fallback。直接求逆及dot64版本仅保存为未采用候选，不是当前默认。

最终shared生命周期复用删去correct数组，原predictor weighted长度归约结束后覆写为ds*dl，corrector重新发布前已消费完；没有额外同步。最终2000步保存的poses与复用前Cholesky版**逐位相同**。12固定输入通过；`dense-fast-accuracy-replay.json`2000/2000，最大HPIPM点差0.0285067mm，连续下界8.002268e-7m，最大关节误差1.2429e-15m，盒界最大9.40576e-11，0目标增加/0劣于两遍截断，1042直接接受+958IPM。迭代中位8、p95=11、p99=13、最大17（旧版中位9、p95=12、p99=13、最大16）；不宣称所有输入迭代都减少。

最终`dense-fast-paired.json`同进程完整GPU调用：30接触425.905→216.397us，38接触494.078→238.606us，54接触438.494→267.230us，8world困难批量438.494→267.229us，约39%–52%耗时下降。是kernel级实验测量，不是全场景/20outer帧时间，仍未达到每次100us预算。

最终资源Nsight Systems测量：[(150, 0, 50288, 128, 120)]，字段依次为寄存器/thread、local bytes/thread、dynamic shared bytes/block、threads/block、采样launch数。与此前panel版254寄存器、86896 shared bytes相比显著减少；未测L2计数，不以shared减少冒称L2流量下降。

没有生产路径修改或commit。gate修复只在离线增广PC对照中验证，当前GPU快版没有跨Newton迭代分解冻结；仅原本predictor/corrector两RHS复用数值分解。避免混淆两项成果。

### 2026-10-19 接触数量并行度与outer复用

用户要求提高接触增加时的并行效率，并明确复用outer已有接触装配、不得重复实现。
- [x] 核对生产接触输入、BSR装配与实验输入的归属。
- [x] 只优化已生成约束系数上的IPM加权累加，完整同输入计时。
- [x] 若有收益，固定案例及自有anchor重放验证；否则保持当前快版。

生产contact_slots.inputs由BSR消费，包含ids/weights/force/3x3刚度；plane_state包含地面表及状态。实验H/G是独立pose目标，Linear/Curvature/Gap是预生成DAT包络，尚未连接生产outer。不得声称已经复用生产BSR的数值矩阵：物理接触刚度与IPM随slack/dual变化的Gram不是同一个量。生产接入须复用同状态/特征的原始接触几何和现有装配入口，不能省略DAT独有的保守包络或用trial响应替代anchor证书。本轮仅调度实验已有J/WJ上的权重累加，不新增几何生成或接触装配通路。

接触维并行初测：同进程30/38/54接触，原216.35/239.44/268.06us；仅紧凑下三角211.42/233.68/258.38us；2/4/8 lane每元素反而约313–532us，迭代次数一致10/11/12。共享128线程时，分割一个点积同时减少并行矩阵元素数，不能等同总并行度增加；此实现不采用。初版紧凑映射把Base/diag加法移到了接触点积之后，12固定输入通过但自有anchor重放19帧19outer原证书失败(-2.67e-10m)，不放宽证书。恢复与基线相同的Base+diag后逐接触累加顺序，仅改变元素线程映射，重新核验。

原30→54接触总耗时增长同时包含10→12轮Newton更新，216/10≈21.6us、267/12≈22.3us只可作粗略对照，不能宣称全部增长由接触并行度不足导致。补充相同8更新计时用于分离迭代影响，状态不收敛的截断计时仅用于诊断，不作为接受求解。

最终仅保留下三角紧凑映射到dense_fast_kernel.py（原版存dense_contact_baseline_kernel.py供对照），不引入lane数运行时选择。保持原Base+diag+逐接触累加次序。12固定输入及最终整理后的2000步自有anchor/HPIPM重放通过，轨迹与此前快版逐位相同，最大点差0.0285067mm，原安全/盒界门槛未动。没有生产修改、没有第二套contact assembly，生产outer数据复用接入仍未实现；当前仅消费离线预生成输入。

相同8次更新诊断（不是收敛解）：原30/38/54接触175.50/177.99/184.34us；紧凑171.58/173.89/178.41us。固定轮数时30→54只增加约5.0%，优化后约4.0%。不能把完整时间216→267us全归为接触并行度，主要同时受到10→12次更新影响；分解/回代仍有串行依赖。分项历史profile只能作方向依据，本轮未重测L2/资源，不声称流量下降。

最终完整求解交错计时（微秒）：
- contact30: 216.341 → 211.592，更新10/10。
- contact38: 238.545 → 232.964，更新11/11。
- contact54: 267.339 → 258.018，更新12/12。
- worlds8hard: 267.161 → 258.018，更新12/12。

100us预算与生产outer复用接入仍未完成。本轮只是保留约2%–4%的已验证调度改进，没有把独立kernel时间当生产总耗时。

### 2026-10-19 用户授权生产接入与完整优化

- [x] 将已验证稠密接受求解移入正式模块与AOT构建。
- [x] GPU生成关节兼容运动、目标和保守包络；直接绑定现有outer状态/关节/plane数据，不重复物理接触装配。
- [x] 接入dual-state接受/错误锁存/capture/reset；禁止CPU逐outer计算和静默失败。
- [ ] G1真实闭环、完整准备+接受计时与已有路径回归；报告未覆盖的碰撞类型。

用户已明确授权接入。已验证数学目前是单浮动revolute树、sphere/capsule对静态plane；不能把其单平面证书声称覆盖自碰撞/软硬混合。接入配置须拒绝超出支持范围，不能在求解失败时回退旧DAT。其余现有场景不切换接受定义。

接入首轮证据：GPU准备5个固定状态对FP64参考最大系数差3e-8。闭环dt20ms/20outer/5PCG，原路径100帧完成但anchor关节位置最大0.12535m/轴角46.86度；关节兼容路径anchor位置约1.12e-7m，未穿地，但未完成（首串行版93帧，层级版42帧）。逐outer GPU trace确定首个错误是接受IPM盒界越界-3.65e-7、步长0、60轮耗尽；PCG错误发生在此之后，不归因PCG。没有删除诊断或放宽证书。盒slack初值及regularizer修正见合同，独立验证后再采用。

完整准备初测213us，包络13us，求解213–260us。层级树投影把准备降177us，方向/系数对照仍通过。目标B及WB改为FP32 shared候选正在验证，避免每个H元素重复从全局加载WB；保守路径/包络仍FP64。

### 2026-10-19 固定regularizer与bound push（继续）

用户要求撤掉手动屏蔽，采用bound push和约1e-6固定dual regularizer。
- [x] 删除零间距变量固定及自适应dual正则。
- [ ] 固定dual正则与正slack/dual下界，通过解析/失败样本和原始证书。
- [ ] 完整闭环、独立参考、性能测量；100us目标未达成，不以微基准代替。

固定1e-6+bound push首测：G1 dt20ms完成73帧，第74帧原始预算约-7.5e-10m被1e-11m门槛拒绝；FP64重放复现，push 1e-14至1e-8无实质改善。解析微小二次约束在60轮后预算约-5.69e-6m；这是另一更大误差，不能混同G1的亚纳米拒绝。用户随后明确要求降低残差要求，采用1e-7m统一几何验收；内部偏移也修正，保证合法起点不被构造成不可行问题。原物理安全余量8e-7m覆盖它。待重新验证。

用户再次明确“残差在gap以内就可以”。撤销自行选定的1e-7m限制，直接读取plane table接触半径作为每行米制门槛（G1 2mm），统一停止/起点/终点。该验收允许检测gap尺度的几何误差，不宣称严格零穿透；正gap子问题保持原定义，略负起点只在内部预算用max(gap,0)，原始几何证书保留。位移停止尺度也跟随检测gap，不叠加无量纲互补阈值。


最终按检测gap验收实现：删除手动fixed数组、列/盒行屏蔽及自适应dual正则；保留固定1e-6、1e-14正slack/dual下界。GPU从现有plane table写每行DetectionGap，无逐outer CPU参与；full-motion快速接受也使用相同gap门槛。盒界仍独立保持1e-10；原有全盒域冗余约束判断未改。源文件571行（此前约640行）。

核验：`tests/robot/check_joint_acceptance.py`通过解析距离残差、多world不同DetectionGap、快速接受分支、图capture/reset、关节约束与失败不提交。解析测试不再把dimensionless控制误差0.002冒充2mm几何残差；平坦二次约束可以残差小而控制误差大。这个变化遵循用户“残差在gap以内”要求，不声称同等最优性精度。

最终2000步GPU自身anchor重放：全部原始几何残差通过每行2mm门槛，最小几何包络约-1.99749mm；1361次直接接受，IPM轮数p50=0/p95=8/max14。HPIPM严格oracle有2例（1080/1081）80轮未达到其自身阈值，不能声称2000个高精度oracle全通过；1998成功参考中最大支撑点位置差5.60695mm。它是姿态最优解偏差，不是接触距离残差，按用户当前验收标准只作诊断。证据 `build/riccati-dat/integrated-detection-gap-replay.json`。

闭环最终20ms、20outer、5PCG、250帧全部完成：最大anchor关节位置误差1.09156e-7m，最大刚体速度4.11108m/s，物理最低点-1.33320mm，在2mm gap内。粗粒度graph profile完整壁钟8.57270ms/帧；节点分项另测，不把不同采样范围相除。

50ms、40帧全部数值完成，但最大刚体速度130.871m/s，仍有异常运动；最大anchor关节误差6.37191e-6m、最低点-0.0324461mm。大dt物理稳定性仍open，不能把数值完成当稳定。G1仅官方33个球/胶囊、无自碰撞的已声明范围；不覆盖软体/闭环。默认Franka路径没有切换，沿用此前1260帧双折叠运输回归通过证据。


最终计时（同一250帧、20outer/5PCG；每帧21次接受，含预测后的1次）：无profiler完整壁钟8.44756ms/帧；node profile壁钟9.22069ms/帧含插桩。5250次接受的平均核耗时：准备77.499us、包络12.654us、IPM146.372us、FK发布37.481us。加上已有表面发布和anchor bind，完整接受区间平均278.925us、中位217.211us、p95 446.901us；100us预算未达到。数据 `build/g1-drop/joint-gap-final-total.json`、`joint-gap-final-kernels.json`，严格按measurement范围提取，不用初始化核或未完成帧计算。

资源（registers/thread, shared bytes/block, local bytes/thread）：准备(120,62048,0)，IPM(152,72176,0)，包络(60,672,0)，FK发布(64,4,0)。没有测得L2计数，不声称流量下降。准备与FK发布合计114.981us，单独已超过完整100us预算；降低残差要求不能消除这部分成本。大dt异常运动和100us性能目标仍open。当前按gap验收及禁止手动屏蔽的修改已验证，未commit。


### 2026-10-19 用户质疑G1从1ms变成8ms

只做受控复测，未修改生产算法。相同30body/29joint、官方33 primitive、无自碰撞、dt20ms、20outer/5PCG、250帧，依次运行原DAT和新joint DAT：原3.047433ms/帧，新8.562599ms/帧，均250/250。差5.515166ms/帧，约2.81倍；两路径轨迹不同，这是同场景整体成本，不是同矩阵微基准。新路径5250次接受的独立node测量平均278.925us，即每帧21次约5.85744ms，解释主要增加。产物 `build/g1-drop/joint-gap-paired-{original,new}/{timing,result}.json`，原路径脚本只关闭joint_dat并移除不存在的accept_stats诊断下载。

历史1ms记录真实存在：最终统一分配20×10 RF为0.975814ms，交替配对1.025697ms。该历史基准与当前跌落原DAT的3.047433ms差异尚未核清，不能把两者视为已证明同口径，也不能否认额外5.5ms代价。当前完整100us接受预算未达标，默认原DAT仍在。


### 2026-10-19 降低新DAT频率

用户授权降低新DAT频率，不是降低物理outer/PCG预算。
- [x] 为固定outer图提供joint_dat_interval；预测后和最后outer必须接受，中间可复用已接受anchor，trial/AL继续更新。
- [x] 不混用旧DAT、不提交未经新DAT检查的trial；不增加图内CPU分支/下载或新的GPU控制阶段。
- [x] 比较interval 1/4及更低频率的完整G1跌落，核查gap、关节、速度与实际调用次数；capture/reset和非整除末尾覆盖。
- [x] 选择有验证证据的默认频率并报告代价。100us单次核预算与降低调用频率不同，不混为达标。

固定outer默认仅预测后和末尾接受，显式interval可增加频率。20outer/5PCG、
250帧G1跌落，interval1/4/10/20分别8.562599/4.682480/3.658103/3.562702
ms/帧（本组仍包含显示网格）；默认None与20逐位一致。node profile确认
500次接受、5000次刚体装配，即每帧2次接受、20outer，未减物理迭代。
7outer/interval4非整除末尾、两world、graph reset和失败不提交测试通过。
默认新DAT仍需显式joint_dat=True；原DAT默认不变。
dt20ms最大anchor关节间距1.13028e-7m，最低物理点-1.65141mm；
dt50ms虽40帧完成但峰值速度69.409m/s，物理稳定性与100us目标仍open。
证据：build/g1-drop/joint-gap-interval*/、joint-frequency-default/、
joint-frequency-kernel-counts.json；tests/robot/check_joint_acceptance.py。


### 2026-10-20 查找历史1ms并解决差距

- [x] 找到历史原始脚本、配置、profile和计时范围，在当前代码重测同一基准。
- [x] 与当前G1跌落作受控拆分，分清场景差异与真实性能回退。
- [x] 若发现冗余路径，修复后核对完整耗时与原物理结果；不回滚无关优化、不改变物理预算。

已定位历史原件：build/g1-performance/run_probe.py、final-g1.sqlite、final-g1.timing.json。历史是固定基座、无碰撞/零重力、29动态刚体/29关节、dt1ms、20outer/10PCG，预热100步并恢复相同设备状态后5×100步，GPU graph均值0.975814ms/步。当前跌落为浮动基座30body、33 collision primitives、4106个仅显示网格顶点、重力地面、dt20ms、20outer/5PCG。不能把历史1ms直接当当前跌落旧速度；须实测当前代码在旧基准是否仍保留速度。

当前相同历史脚本、相同预热/恢复/5×100步图计时得到1.00288251ms/步，
比历史0.975814352ms高2.77%；没有原路径由1ms变3ms的证据。
原件和当前profile分别final-g1、current-history，保存在build/g1-performance/。

实际冗余定位：跌落脚本将primitive的4106个显示点/8080显示三角片放入
BodyModel，虽然collision_faces为空，body_ranges仍包含这些点，导致
每outer刚体装配逐点累加BodyPartial、扫描接触索引和发布表面。
只需64个解析接触路由点。删去仿真中的显示网格后，质量33.34114202kg、
30body/29joint/33primitive、初始状态、20outer/5PCG均不变；视频网格仍由
render_geometry独立生成。修正build/g1-drop/run.py及当前三种计时脚本，
带显示网格的输入脚本留作*_with_visual.py受控对照。

纯primitive空网格暴露两个初始化错误，已在生产路径修复：
prepare_body_geometry读取空scan尾项；collision_surfaces对空面/边启动
grid=0核（select_rows同样跳过空输入）。仅修复空输入，不改变接触算法。
契约补充纯解析体无需显示网格；现有primitive输入测试新增纯解析体路由数、
惯量不变和空边检查，并将过时的隐式Tensor读取改为测试端显式numpy导出。

交替两轮、每次完整250帧、相同设备、无profiler整段launch/result壁钟：

| 路径 | 4106显示点 ms/帧 | 64路由点 ms/帧 |
| --- | --- | --- |
| 原DAT | 3.094032 / 3.161178（均值3.127605） | 1.317452 / 1.403867（均值1.360660） |
| 新DAT，每帧2次接受 | 3.661283 / 3.602071（均值3.631677） | 1.879191 / 1.829498（均值1.854345） |

这组壁钟不与历史GPU graph时间混作同口径。删网格前后两种路径分别比较
250帧全部记录：pose、trial、接触力、乘子、关节误差等17个字段逐位相同；
没有通过改变轨迹省时间。原DAT约0.12535m的最大关节失配仍存在，
新DAT最大1.13028e-7m、最低点-1.65141mm，2mm检测gap内。
证据build/g1-drop/geometry-paired-timings.json、geometry-equivalence.json。

独立node profile支持开销解释：刚体装配5000次，平均58.419→7.869us，
约每帧省1.01ms；其余表面/更新工作也减少。新DAT各核本身未加速，
单次100us目标不能宣称达标。profile有插桩，不能用其总和代替上表壁钟；
无L2硬件计数，不声称测得L2下降。
证据geometry-kernel-comparison.json、joint-no-visual-nodes.sqlite。

验证：check_primitive_inputs.py（纯解析/混合网格/单位/序列化/URDF）、
check_joint_acceptance.py（QCQP/gap、多world、频率、capture/reset、失败提交）
通过；修改文件ruff、git diff --check通过。
本次查找历史和去除冗余完成；新DAT单次预算和dt50ms异常仍open。

### 2026-10-20 结合新DAT更新问题汇总

- [x] 核对现行接受契约、零力曲率实现及历史布料/G1证据，区分已验证范围和未完成项。
- [x] 向用户更新active-set、DAT、刚体、ABD问题表；本轮不改算法。

新DAT在单浮动revolute树、球/胶囊对静态平面中通过FK保持anchor关节闭合，
G1 dt20ms已验证；未覆盖自碰撞、刚软sandwich、闭环及移动障碍。
几何证书按检测gap接受，非严格零穿透或完整动力学收敛。
生产软体零力曲率已去掉、刚体仍保留，不能宣称完成用户后续“全部移除”
目标，也未证明新DAT可以在删除刚体该项之后保持现有结果。
布料已定位延迟释放来源被针对性处理，但不能据此宣布全部剩余波动消失。
AL仍负责trial关节力，接受器只处理几何，不提供关节力准确性保证。
dt50ms失稳：内部trial关节间距最大4.884416m；接受姿态约1.0109e-6m，
第40帧右踝50ms移动约3.47m。用户提出缺少线搜索，当前记录为首要待验证
原因，尚未实现或做同状态干预，不能标为已证实根因。
ABD未采用，dual state/maximal物理求解保留；整树共同最小比例方案未采用。
性能用最新同场景完整测量原DAT1.36、新DAT低频1.85ms/帧；
100us单次目标、缩步能量/速度一致性、通用场景验证仍open。

### 2026-10-20 PCG与DAT融合讨论

- [x] 核对现行状态顺序：finish_outer先更新trial及trial端joint dual，
  再推进anchor；新接受器仍使用独立的惯性加权姿态跟踪目标。
- [x] 区分执行融合与数学耦合：复用kernel/缓存不能自动消除目标、线性化点
  和乘子评价点的不一致。讨论统一动力学局部目标与DAT几何可行约束，
  复用已有BSR/RHS/预条件；这不是现有无约束PCG可以直接求解的问题。

本轮只提供设计判断，不修改主契约或生产流程。保留dual state是用户边界；
若改接受后残差/乘子评价或下一轮线性化基点，须明确重定义状态转换，
不能把“覆写trial”冒充已完成耦合。当前证据尚不能证明全部失稳均由分离
造成；统一约束求解仍需处理有限转动、局部模型有效性及步长控制。

### 2026-10-20 验证刚体trial线搜索

用户要求先验证线搜索能否消除G1大dt异常，保留DAT快速几何投影分工。
- [x] 隔离实现完整生产残差回溯；固定几何/乘子/初始块逆度量，预算不变。
- [x] alpha=1无干预包装与原路径逐位一致；核验接受下降条件、拒绝统计。
- [x] dt50ms完整G1跌落与原路径对比，检查速度、trial/anchor关节误差、
  乘子、接触gap。
- [ ] GPU低开销实现和捕获计时尚未验收；此次只验证因果，不采用离线探针。

采用contracts/rigid-trial-linesearch-experiment.md，不修改默认生产流程。
当前摩擦界依赖法向力，不能未经导数核对把响应当作单个保守势梯度；
先验证完整残差线搜索，和先前口头提出的完整能量线搜索明确区分。

**实现与污染检查。** build/g1-linesearch/run.py在finish_outer前包装；
候选通过原trial_step旋转/平移更新，复用body.initialize取得完整生产RHS。
不改变任何力律、PCG方向/RF历史、惯性目标、接触几何或AL乘子；
每次候选后检查joint multiplier及PlaneState逐位未变，最后恢复基点及
PCG增量，再由原finish_outer只推进一次。固定alpha=1包装的40帧与无包装
及之前保存dt50ms基准在全部6个轨迹字段逐位一致。

**残差回溯不通过。** 40帧任务只完成33帧，下一帧接受器status32拒绝。
峰值速度3.75957m/s、trial间距3.35387m、平移乘子范数峰值5.36232512e8N，
283次缩步、170次全候选拒绝；降低残差并未解决动力学。不能把这一失败
推广到所有线搜索。

**实际力做功回溯。** 按隔离契约增加沿方向实际力的路径积分判据，仍复用
同一个生产RHS（包括正常法向相关摩擦界），不替换为冻结摩擦上限或
仅关节目标。8点Gauss初筛、16点复核，必要时32点复核；接受时积分差
估计小于下降量1%，且计入该差后仍满足Armijo界。它是沿该路径的负功，
不是未经证明的全局摩擦势或严格浮点证书。

相同dt50ms、20outer×5PCG、每帧2次新DAT、原接触参数、无自碰撞：

| 量 | 无线搜索，2秒40帧 | 做功回溯，2秒40帧 | 做功回溯，5秒100帧 |
| --- | --- | --- | --- |
| 完成帧数 | 40 | 40 | 100 |
| 接受状态峰值速度 m/s | 69.40919 | 3.121401 | 3.121401 |
| trial最大连接点间距 m | 4.884416 | .001004439 | .002459025 |
| anchor最大连接点间距 m | 1.01090e-6 | 1.06655e-7 | 1.06655e-7 |
| 平移乘子范数峰值 N | 45395948 | 35829.168 | 43987.629 |
| 物理最低点 m | .000165128 | .000286551 | .000121502 |

40帧800outer中754次全步、38次半步、8次四分之一步，零次全候选拒绝；
100帧2000outer中59次缩步、零次全候选拒绝。未修改刚体零力曲率；
因此未验证删除该项后的稳定性，不声称全部问题已解决或关节反力已准确。

**相同历史干预。** 前21帧完全原路径，第22帧起启用做功回溯；
保存的姿态、trial、乘子、两种关节误差、最低点在前21帧全部逐位一致。
后续完成40帧，峰值速度3.22600m/s；第22帧trial间距仍到.111156m，
随后恢复，第40帧.000494444m。该组峰值乘子715786N，不能只报告正常组
35.8kN掩盖后期干预的瞬态；但排除了“仅初始舍入扰动碰巧避开高速异常”
作为本轮全部效果的解释。证据work-switch21/及summary.json。

dt20ms补测5秒250帧全部完成；峰值速度3.54597m/s、anchor间距1.05725e-7m、
trial间距.000410256m、最低点-1.66686mm（2mm gap内）。
5000次更新99次缩步，无全候选拒绝。所有已接受做功积分数值检查通过。

结论：这些受控实验支持缺少trial步长控制是本次大dt高速发散的重要原因，
无需改变PCG/DAT职责即可在已测场景中消除该异常。当前探针每outer反复
装配生产RHS并主机回读，40帧诊断耗时约4.48秒、100帧10.04秒；
这不是可用的生产性能，不能冒称新增GPU开销已达标。
未修改默认源码、力律、DAT、AL、预算，也未commit。
证据build/g1-linesearch/{baseline,full,search,work,work-switch21,work-long,work-dt20}/
及summary.json。

### 2026-10-20 对比MuJoCo线搜索

- [x] 核查官方Computation和engine_solver.c的PrimalSearch/PrimalPrepare/
  PrimalEval，区分原生Newton/CG与本次离线做功回溯；本轮无算法修改。

MuJoCo原生求解固定构型下的凸加速度问题，沿方向先算Mv、Jv及各约束
标量系数，试探时直接评价cost差及一、二阶导，使用一维Newton/区间搜索；
无多点力数值积分。椭圆摩擦锥有带sqrt的解析分支，不能泛称全部情况均为
分段二次多项式，也不能把“exact line search”理解为无限精度或CCD保证。
本次实验沿有限平移/旋转更新trial，接触局部点冻结但世界力臂、关节残差
变化；merit为路径负功，非已建立的全局凸目标。数值积分和重复生产RHS
是诊断成本，尚未成为生产算法。可借鉴方向数据预计算及解析保守项差值，
但直接冻结所有非线性Jacobian会改变实验验收对象，须独立验证。
来源：https://mujoco.readthedocs.io/en/stable/computation/
及https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_solver.c
（本轮在线核查，非本地MJWarp性能结论）。

### 2026-10-20 GPU 刚体 trial 线搜索加速

用户要求：给出好的、超快的线搜索。

- [x] 复用本轮 PCG RHS 与方向；候选评价不重复完整响应装配。
- [x] GPU 内完成候选评价、缩步与位移缩放，不增加主机同步。
- [x] 与完整生产力做功核对，并验证大 dt G1 的稳定性。
- [x] 实测整帧新增耗时和 kernel 资源，不把离线验证耗时当性能。

依据：`contracts/rigid-trial-linesearch-experiment.md`；保持 dual state、
接触力律、新 DAT 频率及 20 outer × 5 PCG 不变。先隔离验证，不改默认路径。

实现与验收（同一任务）：

- 已完成四项清单。新增显式实验选项 `rigid_linesearch=True`，默认关闭；
  PCG 返回后、trial/AL 更新前调用。改动局限于运行绑定、单个 AOT kernel、
  生命周期接入及独立测试。没有修改 DAT、接触响应、RF 或迭代预算。
- 复用 `pcg.arrays['rhs']` 和关节 `response=-lambda-k*C0`；惯性能量差、
  关节约束增量、接触路径做功分别并行评价。单 block 内回溯，不重做装配。
- 接触积分最终用 4/8 点复核，三组样本并行。局部 FP32、归约 FP64。
  16/32 点完整生产力积分审计见 `build/g1-linesearch/integrated-audit/`：
  800 次接受均通过实际 Armijo 判据；与隔离原型的全部轨迹数组逐位一致。
  4/8 与完整生产力 32 点的最大绝对做功差 0.324725（该差异未造成接受违规）；
  不把数值积分误差估计冒称严格证书。
- 已验证 `tests/robot/check_rigid_linesearch.py`：完整力做功、冻结状态不变、
  只缩放一次位移、动态驱动力保护、图捕获恢复。普通关节 BSR 回归
  `tests/robot/check_joint_operator.py` 通过；ruff 通过。
- 范围检查中特别区分真实网格点和为 primitive 自动补的路由点：后者是合法
  输入。最终检查碰撞网格为空、无凸多面体、点数等于 primitive 的路由数。

固定配置：G1 30 刚体/29 关节/33 球胶囊/64 路由，单世界、无自碰撞，
20 outer × 5 PCG，新 DAT 仅预测后和末 outer，其他参数沿用此前掉落实验。

| 验证 | dt=50ms，100 帧 | dt=20ms，250 帧 |
| --- | ---: | ---: |
| 完成 / 错误 | 100 / 0 | 250 / 0 |
| 最大接受速度 m/s | 3.315882 | 3.650327 |
| 最大 trial 关节位置差 m | 0.005756293 | 0.000778573 |
| 最大 anchor 关节位置差 m | 1.076276e-7 | 1.130283e-7 |
| 最低物理表面 z，m | 0.000132102 | -0.001651408 |
| 最大平移乘子模长 N | 150264.61 | 7863.71 |
| 缩步 / outer | 58 / 2000 | 1 / 5000 |
| 拒绝整次位移 | 0 | 0 |

数据：`build/g1-linesearch/integrated-long/`、`integrated-dt20/`。
与无搜索前 40 帧比较：最大速度 69.40919→3.315882 m/s，trial 关节位置差
4.884416→0.005756293 m。不是声称 trial 已精确满足关节；anchor 仍由 DAT 接受。

性能命令：`build/g1-linesearch/bench.py --mode baseline|gpu --frames 40`，
Nsight `--cuda-graph-trace=graph`，先固定预热 5×40 帧，再测 5×40 帧；
每轮恢复完全相同初始状态。只统计 `measure/`，不计预热、主机同步或回读。

| 完整 GPU graph | 中位数 ms/帧 | 均值 ms/帧 |
| --- | ---: | ---: |
| 无线搜索 | 1.897667 | 1.903173 |
| 加线搜索 | 1.989724 | 1.994329 |
| 净差值 | +0.092057（+4.85%） | +0.091079 |

原始测量：`warm-baseline40.sqlite`、`warm-gpu40.sqlite`；汇总
`build/g1-linesearch/final-timing.json`。净差值包含轨迹改变对其他阶段的影响，
不能把它当成线搜索 kernel 自身成本。

单独 node trace（`integrated-nodes.sqlite`，去掉捕获预热 20 次）：
2000 次线搜索平均 13.782 us，中位 14.016 us，P95 15.075 us；20 次合计均值
0.27565 ms。94 registers/thread、256 threads/block、10016 bytes shared，
0 local-memory bytes/thread（无 spill）。早期全 FP64 版本约137us/outer，
FP32 接触串行积分约32us，样本并行约23us，复用 response 后约15us，最终约14us。
这些开发期 node trace 未作严格时钟配对，用于定位改进，不作精确倍率保证。

node trace 有三次 343–477us 的长尾，对应的算法均只试了一个候选；
不能归罪于回溯次数，外部调度/采样原因尚未进一步归因，不宣称最坏延迟上界。
实际 2000 次尝试数分布为 1942×1、47×2、10×3、1×4，没有达到 16 次上限。

限制：当前显式选项只支持无驱动转动关节树、球/胶囊单平面接触。
没有泛化到软体、网格/自碰撞或驱动关节；生产默认保持原路径。

### 2026-10-20 两状态收敛保证审查

用户指出：anchor 与 trial 可能落在不同 region，现有线搜索没有系统性地保证
两者一致，因此稳定掉落仍不足以证明外层收敛。

- [x] 核查线搜索控制量、DAT 接受状态和当前停止路径。
- [x] 区分已验证的过冲抑制与尚未建立的双状态收敛保证。
- [ ] 建立完整 outer 映射的一致固定点/局部收敛条件；本次仅审查，未授权替换外层算法。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DS-CONVERGENCE-1 | high | trial 做功下降与 anchor 几何接受是不同条件，不能推出两状态距离趋零；当前低频 DAT 固定 outer 路径也未使用外层收敛门 | `solver/dual_state_local_pcg.py`：finish_outer 在 trial_step/AL 前做搜索，advance_anchor 独立接受；低频 joint DAT 与 outer_atol 组合被拒绝。`model/trial_search.py`/`solver/rigid_linesearch.py` 没有读取 anchor | 审查完整 outer 映射的固定点是否必然满足状态一致、anchor 动力学与约束残差；设计受 DAT 接受约束的误差反馈，并证明/验证局部进展，不能仅添加一个停止阈值或距离罚项就宣称收敛 | open | |

现有 outer gate 在支持的配置中包含 trial-anchor 位置差等诊断，所以不能声称
仓库从未检查过两状态差；但“检查它”与“驱动它趋零”不同。本轮低频 DAT 实验
不用该 gate。线搜索只控制冻结响应下 trial 方向的做功，接触/AL/anchor 在之后
还会变化，连跨 outer 的同一全局目标单调下降也没有由此得到。
本次不改代码、主合同或物理定义；此前速度和稳定性结果保留为经验结果。

### 2026-10-20 为什么软体较少出现两状态分离

用户问题：软体上为何没有同样严重。

- [x] 对照软体逐顶点接受、刚体位姿接受和本次 G1 的接受频率。
- [x] 区分结构解释与尚未完成的同参数对照；不把经验现象改写为收敛定理。

代码依据：`solver/dual_state.py` 的 anchor_accept 对软点逐坐标按 factor 插值；
`model/body_state.py` 将一个 body 的 factor 施加在整体平移/转动上；
`solver/dual_state_local_pcg.py` 中普通软体每 outer 接受 anchor，而本次 G1
低频新 DAT 只在预测后和末 outer 接受。该频率差异是当前实验的混杂因素，
不是刚软材料本质差异，未单独量化其贡献。

结构解释：当前有限刚度 FEM 可以通过形变承受不均匀的局部截断，局部形变
不是像关节位置闭合/轴对齐那样的运动学等式违反。刚体表面则不能独立形变，
一个受阻点会影响整个 body 的运动，再通过关节关系影响链条。即便同一线性
约束的两个端点都满足 Cx=c，各分量不同缩放后的中间状态也未必满足它：
C D_alpha (trial-anchor) 一般不为零。新关节 DAT 保持 anchor 兼容，避免该直接
失配，但仍可能需要大幅修正 trial，不能据此消除两状态分离。

软点在笛卡尔线段上插值；转动/关节兼容路径非线性，后者的安全接受与目标运动
一致性更难处理。以上说明冲突通常较弱，不证明软体完整问题凸或全局收敛。
不能声称 FEM 内力天然直接惩罚 anchor-trial 差：当前材料主要在 trial 评价。
强拉伸/近不可压、密集自接触、夹层等情况下软体也可能出现持续分离或停滞；
先前布波动不是已经证明由同一固定点缺陷造成。

### 2026-10-20 刚柔混合与 DAT 的职责

用户问题：软体在有限求解精度下依赖 DAT，如何处理刚柔混合。

- [x] 核对现有混合 DAT 是否共同处理相对运动。
- [x] 明确自由刚体混合、关节混合与双状态一致性三个层次，不宣称已有通用解。

现有 `contact/dat_accept.py` 中 unknown 把软点映射到顶点接受量、刚体点映射到
body 接受量；accept_pair 同时使用接触两侧的运动系数和接受量。因此不能说
现有混合 DAT 本来就是刚柔分别独立检查。它的缺口在关节兼容及外层一致性，
而非不能表示软—刚相对运动。

线性化例：接触 gap=g+n·(u_s-J_r*xi_r)，两侧接受位移必须进入同一行。
关节线性化另要求 c+J_joint*xi=0；有限转动时必须使用关节兼容参数化/实际
几何证书，不能以这条线性式代替非线性安全保证。混合接受可以保留软体逐点、
机器人关节兼容的变量，但边界接触两侧不能被当成互不相关的接受问题。
该方案仅是讨论方向，未修改合同或实现，也未证明固定预算下收敛。

精确/检测gap精度的几何可行性与精确动力学平衡是不同要求；前者可以独立于
FEM 力平衡残差得到检查。即使每轮 anchor 同时保持接触安全和关节兼容，也还
必须处理 DS-CONVERGENCE-1，不能把联合几何接受冒称双状态收敛证明。
当前关节 DAT 仍只支持静态平面，不支持通用刚柔混合；新增线搜索也没有补足它。

### 2026-10-20 固定半平面与位姿参数化的区别

用户澄清 DAT 半平面是预计算常量。已核查 `contact/dat_accept.py`：接受传播
消费既有法向、gap、方向系数；不会在每个接受迭代重做最近点几何。
一次构造有效范围内，笛卡尔点位置上的约束 A*x>=b 的 A、b 固定；混合接触
行 n·(x_s-x_r)>=b 同样是固定系数联合半空间。此前谈相对运动不应被理解为
要求把法向/最近特征变成候选状态的非线性函数。
有限转动 x_r=t+R(theta)*r 及关节参数化可使代入后的约束非线性，这是运动
参数化造成的；当前代码用旋转余项界/保守包络处理。已有固定半平面 QP 实验
以固定线性内近似吸收该余项。冻结有效范围结束、参考几何或提议路径改变后
需按相应合同更新，不能把一次预计算解释为跨所有 outer/帧永远不变。
本次为术语与算法边界澄清，无代码或算法变更。

### 2026-10-20 构造 trial 与 anchor 持续分离的例子

用户要求：构造一个 anchor 跟 trial 差距无法修复的例子。

- [x] 构造初态不相交、目标运动可行的最小模型，不制造不相容的物理约束。
- [x] 用现有 GPU 求解器逐 outer 记录两状态及残差，区分有限预算慢收敛和停滞。
- [x] 用间隙对照与接受映射解释因果，明确反例的适用范围。

依据：`contracts/dual-state-dat-acceptance.md`、
`math/dual-state-dat.md`、`contracts/local-only-pcg.md`。
诊断设计见独立实验合同 `contracts/dual-state-stall-experiment.md`。
本轮不修改生产算法，不关闭 DS-CONVERGENCE-1。

实验 `tests/motosim/probe_dual_state_stall.py`：
4 个软顶点、2 片膜三角形、默认有限膜/弯曲刚度；1 个动态刚体包含两片
平行墙面（8 顶点、4 三角形）。两壁同属一个 body，与薄片均以 1m/s 沿
壁法向平移。dt=0.01s、inner=5、RF 开启；无重力、无摩擦、无关节；
radius=0（受支持的零厚度设置），margin=0.02m。没有关闭 DAT、持久化或
任何接触路径，没有人为覆写迭代中的状态。CPU 导出只用于离线诊断。

初始薄片在两壁中间，每侧有正间隙。沿共同平移 10mm 的整条路径，相对位置
恒定，故全程可行；独立 FP64 端点间隙检查通过。薄片纯平移不产生材料应变，
共同运动是本例的正确惯性目标。此例并不是接触厚度 2mm 的普通布料配置。

| 每侧几何间隙 | 第20 outer 的最大两状态差 | 追平 outer（差<=1e-8m） | 运行预算 |
| --- | --- | --- | --- |
| 0.4µm | 9.999999776mm | 2000 次内始终不动 | 2000 |
| 10µm | 9.622000158mm | 555 | 2000 |
| 1mm | 0 | 5 | 200 |

0.4µm 组每个 outer 的全部 trial/anchor 顶点位置相对于第1 outer 逐位不变。
软体/刚体 trial 的 x 都是 0.009999999776m，anchor x 都是0。
32 个活动 DAT 候选，缓存四列有效 gap 最大值为0；软体和 body 接受量全为0。
16 个物理接触记录，乘子始终为0。PCG 剩余残差最大分量约5.506e-17，
位移最大分量约9.095e-11m，不改变已存储位置。这里的 PCG 剩余残差只是
线性求解诊断，不把它冒称完整非线性残差证书。

因果：当前米制小场景的发布安全余量为8e-7m。`contact/dat_accept.py`
prepare_pair 在 gap 剩余安全量不足时扣除余量并取非负值，所以0.4µm的
正几何间隙变成零接受预算。对共同法向平移，前壁限制软点、后壁限制刚体；
理想化两未知量递推为 a_soft(new)<=a_body(old)，
a_body(new)<=a_soft(old)；实际多软点还要取 min，定向舍入只会更保守。
每次从零初始化，因此任意多传播 pass 都保持零。几何和提议不变，下一
outer 仍构造同一零预算。惯性目标已经满足、lambda=0，PCG 无 x 方向驱动
去改变 trial。该不变性解释了持续分离，不是用2000步有限轨迹替代无限步证明。

10µm对照不扣余量，接受量从正预算推进，最终追平；1mm对照更快。
所以此证据证明的是“发布安全余量 + 零起点局部传播”的循环锁死。
没有证明严格正预算、精确算术下也不能收敛，更没有复现“两个非线性
region 隔离”。不能据此归因 G1、Franka 或之前的布波动。

复现（均调用已构建的 GPU 生产路径）：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/probe_dual_state_stall.py --outers 2000 --output build/dual-state-stall/tiny-2000.json
PYTHONPATH=src .venv/bin/python tests/motosim/probe_dual_state_stall.py --gap 0.00001 --outers 2000 --output build/dual-state-stall/narrow-2000.json
PYTHONPATH=src .venv/bin/python tests/motosim/probe_dual_state_stall.py --gap 0.001 --outers 200 --output build/dual-state-stall/wide-200.json
```

JSON 保留逐 outer 记录；`build/dual-state-stall/counterexample.png` 展示场景和
距离曲线。反例自动核查正初始间隙、共同平移可行性、2000 outer 状态不变、
零预算/零接受/零乘子。Ruff 通过。未修改生产代码或性能路径。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DS-STALL-1 | high | 发布余量将极小正间隙预算降至零后，双向接受依赖从零传播可锁住完全可行的共同平移，形成持续 trial-anchor 分离 | 上述生产 GPU 反例、2000 outer 不变及零预算递推不变性 | 后续设计需让闭合依赖组能够接受经联合证书证明安全的共同运动，或给出明确数值间隙前提；本次只诊断，不批准修改算法 | open | |

### 2026-10-20 核对是否半平面本身锁死

用户追问：上述问题是否就是半平面被卡死。

- [x] 读取实际缓存的全部活动约束，代入共同接受量1。
- [x] 区分原始几何可行域、数值保守约束与传播规则，纠正不受证据支持的表述。

沿用上述实验合同，仅导出诊断，不修改生产算法。

实测审计命令：
`PYTHONPATH=src:tests/motosim .venv/bin/python build/dual-state-stall/audit.py`。
导出 `build/dual-state-stall/halfplane-audit.json` 包含32个活动候选的种类、
顶点ID和全部系数。在FP64中准确代入这些FP32缓存系数，alpha全部取1，
所有有效跨侧行的 gap+c_a+c_b 均严格为0，负行数0；gap全0，方向系数
是等幅±0.009999999776。因此本例不是方向舍入不对称把共同运动也排除了。

结论：数值保守半平面把独立的运动方向卡住，但保留所有接受量共同从0
到1的可行线段。局部传播固定其他对象上一轮的接受量，从全零开始无法
沿这条同步方向推进。若“半平面卡死”指联合可行域只剩原点，则不符合
此次导出的实际约束；若指分别移动每个对象都受阻，则符合。

### 2026-10-20 DAT 原文是否考虑半平面锁死

用户要求核对原论文是否考虑上述问题。

- [x] 阅读原文 §3.3、§4/Alg.2、§4.1/Alg.3、§5.1、§6。
- [x] 对照生产相对接受合同，区分论文机制与本仓库改造。
- [x] 明确没有重跑原论文实现，不能将本仓库反例直接归因原文。

来源：https://arxiv.org/html/2604.15513v1 ，Divide and Truncate，
2026-04-16 v1。原文明确把各向同性截断的人工阻尼和近距离锁死作为改进
目标；Planar-DAT按提议运动方向调整间隙内分割平面的位置，然后对固定
平面执行射线/曲线截断。Alg.2接受比例初始为1，逐接触atomic-min。
它不是本仓库从零初始化的同步相对运动传播。原文的GS是物理VBD求解器，
不能用来命名DAT截断本身。§5.1报告实验没有锁死；不是任意配置下的
收敛/无停滞定理。没有在所读部分发现针对本例零有效预算环的处理。

推论（不是原论文实验结论）：固定空间平面只能放在两侧初始几何之间，
若共同法向位移大于间隙，两侧不可能在一次截断中都完整平移又各自留在
该固定平面的原侧。因此“根据运动调整平面位置”不等于一次无损放行
任意共同运动；不能仅凭这一机制声称原论文能通过本例。原文方案需要
忠实复现后对照才有场景结论，本次仅论文核对。

此前对用户说“DAT是Jacobi式传播”必须限定为当前自定义相对接受实现，
不是原论文DAT。相同地，本例已确认的锁死来自本仓库零预算处理与接受
传播组合，不证明DAT原方法、双状态或刚柔耦合在一般情况下无解。

### 2026-10-20 零接受量初始化的来源

用户要求查清从零开始是Newton借鉴还是自主改造。

- [x] 用git追溯首次引入的代码、数学和当时记录。
- [x] 解释采用零起点的安全依据及其未保证的性质。

`git blame docs/math/dual-state-dat.md` 的相对约束和零起点推导均指向
9b72057f979def821747287215e76575cc4cf062（2026-10-04）。
该提交新增 retained_dat/relative_accept.py、tile_relative_accept.py；
后者第312行初始化 Previous=0、Next=Caps=1。当时为四pass，后来变两pass，
不是最近的机器人联合投影才引入。

`git show 9b72057:docs/records/motosim-migration.md` 第786–800行明确记录
“面向双状态修改DAT”及自主隔离原型；第793行解释零起点是为了防止第三方
后续限步撤销已被另一对象依赖的让开运动。没有把这一规则标为Newton移植；
同提交的newton-extended-dat-experiment是另一个保留Newton局部求解的独立实验，
不是此相对传播的来源。Git提交署名是用户配置的haizhou，单凭署名不能判断
逐行代码由用户或代理输入；算法来源依据设计记录，而不以署名推卸归属。

零起点确保在所列数学假设下每个有限pass均安全，方便固定预算退出；
它不保证最大接受量或无锁死。已验证的第三方安全问题与新暴露的循环
停滞问题应分别陈述，不能直接把Previous改成1并沿用原安全证明。

### 2026-10-20 替代固定轮次聚合传播的方案

用户要求真正解决耦合，指出当前只是聚合 Jacobi。

- [x] 区分上界迭代的安全发布条件与零起点的停滞缺陷。
- [x] 检查现有接受规则是否能归约为有向仿射上界图，对链和环直接求解。
- [x] 用已捕获零预算闭环、第三方阻挡、长链和独立LP检验数学原型。
- [x] 明确生产接入、GPU性能、原始半平面最优性和关节兼容的边界。

沿用主数学作比较，独立方案合同 `contracts/dat-affine-bound-experiment.md`。
本轮先数学设计和离线原型，不替换生产接受器。

当前接受规则一开一闭的每行可写成 alpha_i<=b+r*alpha_j，b,r非负。
两侧都闭合时沿用原共同上限，成为节点cap。该保守可行集对逐分量max
封闭，因此存在逐分量最大可行量；从零传播选到最小固定点并不是必须的。
原始两侧闭合的完整不等式存在让步权衡，不具备这个最大元性质，不能
把本方案说成完整原半平面QP的最优解。

新增离线参考 `tests/motosim/reference_dat_bounds.py`：从caps这个上界出发，
每个节点选择最紧的一条限制，形成每节点至多一个依赖的图；整条链直接
代入，环通过复合后的 x<=B+R*x 和全部节点caps直接处理。检查其余约束，
若违反则换限制边重解。中间上界不发布。既不是把1送进原两轮后直接发布，
也不是将整个接触连通分量锁到同一比例。原型环处理是标量参考实现，
未优化GPU前缀计算、缓存、同步或FP32定向舍入。

参考框架：M2VPI，
https://ir.cwi.nl/pub/31386/31386.pdf §1.2。
原型并非该论文算法的完整移植，不借用其强多项式复杂度保证。

验证命令：

```sh
.venv/bin/python tests/motosim/reference_dat_bounds.py --captured build/dual-state-stall/halfplane-audit.json --output build/dual-state-stall/affine-reference.json
PYTHONPATH=src:tests/motosim .venv/bin/python build/dual-state-stall/replay_affine.py
```

208组检查：207组与独立HiGHS LP对照，一组近单位增益环使用独立解析值，
最大解差1.765e-13、最大仿射行违反5.552e-17（FP64，非严格浮点安全证书）。
包括200组随机图（2–64节点、4n条边），最多5次策略求解；这不是通用上界。

| 案例 | 结果 | 图求解次数 |
| --- | --- | --- |
| 自由零预算环 | (1,1)，不锁死 | 1 |
| 环内一节点被第三方限到0.2 | (0.2,0.2) | 1 |
| 1024节点依赖链，末端cap=0.2 | 全部0.2 | 1 |
| 不等增益环：a<=2b,b<=0.5a | (1,0.5)，并非全部同一比例 | 1 |
| 捕获的真实32候选、116行约束 | 4软点和刚体全部1，原行最小slack=0 | 1 |

同一1024节点链若直接把旧传播改成从1启动，两轮后仍有0.8的无量纲约束
违反，证明有限上界迭代不能未经证书发布。

进一步做20outer隔离回放：保留原GPU几何、PCG、AL和发布，只在原接受
kernel之后，用CPU图参考根据当前缓存系数覆写接受量。每次写入FP32后
核查全部活动行slack非负，再让原GPU状态发布继续。共21次接受，
每次图求解1次；末态trial-anchor最大距离0，软片和body均前进
0.009999999776m，最小实际间隙3.995373845e-7m，初始间隙4e-7m。
该证据证明此场景可以通过联合处理接受量解锁，并非双状态无解。

限制：回放含CPU读回与参考计算，是数学诊断，不符合生产全GPU要求，
不提供运行性能结论。尚未生产接入；DS-STALL-1、DS-CONVERGENCE-1仍open。
仍保留原两闭合端点cap分配的保守性，不解决关节兼容或证明完整outer收敛。

### 2026-10-20 GPU 并行接受求解

用户要求实现足够快的GPU并行算法，优先不迭代或解析求解。

- [x] 实现设备端完整接受检查、限制边选择、并行链/环处理和最终可行性检查。
- [x] 与CPU参考及LP核对，覆盖锁死、外部阻挡、长链、环与随机图。
- [x] 使用实际DAT缓存回放，确认不改PCG/AL且无需CPU参与接受计算。
- [x] 测量实际GPU耗时与资源，报告尚未达到的性能或适用范围。

本次应用 mathematical-algorithm-development 工作流；扩展独立实验合同，
生产默认保持不变，验证通过前不替换旧接受器。


实现与范围：

- `tests/motosim/dat_affine_gpu.py`：TileLang单CTA/world；全cap检查、限制边选择、
  pointer doubling、断环后解析回代、全行复查。固定拓扑一次图求解需要
  两组`ceil(log2(n))`指针/仿射合成轮次；这些是依赖传播轮次，不是收敛迭代。
  限制集合改变仍须重选，预算32次，耗尽显式失败。
- `tests/motosim/dat_affine_replay_gpu.py`：直接读取生产DAT缓存的活动mesh行，
  将转换、求解、原行核查及因素发布融合为一个kernel，替换隔离测试中的旧relax。
  不重复计算最近特征、不改PCG/AL，不增加跨block/cooperative同步。
- `tests/motosim/check_dat_affine_gpu.py`、`check_dat_affine_replay.py`：独立原生
  模块加载。CPU/NumPy/HiGHS仅离线制造输入和校验；接受计算及捕获回放无CPU读回。
  TileLang编译在另一个进程，不进入测量路径。

正确性：1008组检查（1000随机、7其他LP对照、1近单位环解析对照），最大内部解差
1.10223e-10；FP32输出的最大无量纲行违反2.33914e-8。该浮点输出不能作为通用
严格几何证书，不能只凭status=0把通用求解器输出直接接入生产发布。
初版最多28次重选，其中部分由紧约束的FP64舍入破坏平局导致；选择时加入
8e-15相对平局带，保留原cap且不放宽最终行检查后，最多8次，与CPU最难实例一致。
这不是最坏复杂度上界，也不意味着所有图能在8次内完成。

真实场景：4软点+1动态刚体（存储13个owner槽）、32活动对、116几何行。
20outer/21次接受全部通过严格的已存几何行检查；device graph完成1帧，error=0。
软片与刚体共同前进0.009999999776m，最终anchor/trial逐元素一致，实际最小间隙
3.995373845e-7m。另将刚体的外部cap设为0.2，GPU一次图求解将4软点与刚体共同
限制为FP32的0.2，全部原行仍通过；这是外部cap验证，不伪称完整第三方碰撞场景。
零策略预算测试：可行输入走快路径成功，受阻输入明确返回失败，不冒充已求得可行解。

性能测量：RTX4060 Laptop，FP64内部代数，FP32接受量；Nsight Systems graph
node trace，各测量范围1000次kernel。以下是每次接受求解的GPU中位耗时，
不包括BVH、几何生成、PCG、整个outer；GPU频率未锁定，微小差异不作稳定胜负判断。

| 测试 | 策略次数 | 中位µs | registers/thread | shared bytes | local bytes/thread |
| --- | --- | --- | --- | --- | --- |
| affine/free/64 | 0 | 1.728 | 44 | 5648 | 0 |
| affine/chain/64 | 1 | 5.152 | 44 | 5648 | 0 |
| affine/hardest/64 | 8 | 36.767 | 44 | 5648 | 0 |
| affine/four_bounds_per_node/1024 | 1 | 29.248 | 134 | 90128 | 0 |
| affine/four_bounds_per_node/2048 | 1 | 79.519 | 82 | 81936 | 0 |
| replay/original | 旧传播 | 5.696 | 48 | 128 | 0 |
| replay/affine | 0 | 5.888 | 56 | 1200 | 0 |

1024/2048的four_bounds_per_node分别包含4096/8192条有效约束，均与LP核对。
链测试有n-1条有效边，剩余静态容量填充无约束行。64随机最难例来自已验证的
1000组样本，并不是任意图的最坏时间。2048全部临时量放global时该多约束测试
约91.1µs、96寄存器；让owner量/选择/指针驻shared后约79.5µs、82寄存器。
1024的134寄存器和90KB shared仍较重，未发生local spill；不能声称资源优化已到极限。

可复现命令（先编译，再另进程执行）：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_gpu.py 64 256 build/dual-state-stall/gpu/solve-64-256.so
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_gpu.py 1024 4096 build/dual-state-stall/gpu/solve-1024-4096.so
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_gpu.py 2048 8192 build/dual-state-stall/gpu/solve-2048-8192.so
PYTHONPATH=src .venv/bin/python tests/motosim/check_dat_affine_gpu.py
PYTHONPATH=src .venv/bin/python tests/motosim/check_dat_affine_gpu.py --size 2048 --bench
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_replay_gpu.py 12 1 32768 build/dual-state-stall/gpu/replay.so
PYTHONPATH=src .venv/bin/python tests/motosim/check_dat_affine_replay.py
```

证据：`build/dual-state-stall/gpu/check-64.json`、`check-1024-bench.json`、
`check-2048-bench.json`、`replay-result.json`、`nsys-summary.json`及同目录
`profile-*.nsys-rep`/SQLite。Ruff和git diff --check通过。

仍未解决/未验证：通用FP32几何安全发布，G1/Franka全场景性能与几何回归，
任意图的固定成本上界。仍沿用两闭合端点旧cap分配，不是完整半平面LP最优解；
不是关节OCP或outer全局收敛的解法，也不是Newton–Dinkelbach论文算法的移植。
生产代码/默认路径未修改，DS-STALL-1的生产修复与DS-CONVERGENCE-1继续open。

### 2026-10-20 合成例旧流程对照

用户要求对上一轮合成例测旧流程。

- [x] 同一仿射输入上测旧零起点两轮规则与新图求解，计时不累计跨调用状态。
- [x] 用生产relax kernel核对旧规则输出和耗时，明确发布kernel与完整两轮的范围。
- [x] 同时报告接受量、可行性；检查合成数据中的自指恒等约束是否影响旧流程。

只添加离线benchmark；依据独立dat-affine-bound-experiment合同，不改变生产算法。


实现：`tests/motosim/dat_affine_old_gpu.py`独立原生benchmark实现旧零起点两轮
映射，使用相同仿射数组和旧FP32向下舍入乘加；`compare_dat_affine_old.py`
同时调用现有生产`contact.dat_accept.relax_program(True)`核对，所有输出逐元素一致。
生产kernel单轮对应Passes=2（此前第一轮属于准备阶段），测试两轮对应Passes=3；
每次调用前恢复零起点，不能通过重复计时暗中累计传播。生产核的计时不包含测试
恢复输入的D2D复制，且它读取VT缓存，不能与平坦仿射数组计时混为一项。

发现此前four_bounds_per_node合成例最后一个变量包含4条alpha<=alpha恒等行。
这些行不改变LP可行域，却会让旧零起点方法永远保持全零。不能将这种构造细节
外推成真实接触统计。因此同时删除这4条行，补做非自指版本。

同轮Nsight GPU中位时间（每范围1000次；频率未锁定；一次接收求解，不含BVH/PCG）：

| 变量/有效行 | 输入 | 旧FP32两轮、平坦数组 µs | 新FP64图解、平坦数组 µs | 旧生产核两轮、VT缓存 µs | 旧两轮结果 |
| --- | --- | --- | --- | --- | --- |
| 1024/4096 | 原合成例 | 16.224 | 37.887 | 28.384 | 全零 |
| 2048/8192 | 原合成例 | 26.528 | 79.839 | 62.240 | 全零 |
| 1024/4092 | 去掉恒等行 | 12.607 | 28.960 | 28.864 | 仅末端2变量为0.2 |
| 2048/8188 | 去掉恒等行 | 26.400 | 79.488 | 62.368 | 仅末端2变量为0.2 |

新方法四例均全部变量为FP32的0.2；新旧最大约束违反均0。生产核仅后续一轮的
同轮中位数分别为19.264、32.064、15.040、32.064µs，不冒充完整两轮代价。
1024数据的原版/去恒等行计时变化包含GPU频率变化，不能声称删4行带来22%加速。

去掉恒等行后，邻接集合包含i+1，旧映射每轮只再推进一个变量；离线向量化核对
每轮非零变量数量恰为轮数，到全部0.2分别需1024/2048轮。该结论只针对固定系数
合成例，不等于真实场景需要相同outer数量。含恒等行版本则零是固定点，增加轮数
也不能解锁。新方法更贵于固定两轮旧规则；收益是得到更大的可行接受量，不能
将上轮单独测得的新算法时间描述为对旧流程的速度提升。

命令与证据：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_old_gpu.py 1024
PYTHONPATH=src .venv/bin/python tests/motosim/dat_affine_old_gpu.py 2048
PYTHONPATH=src nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --force-overwrite=true -o build/dual-state-stall/gpu/profile-old-comparison .venv/bin/python tests/motosim/compare_dat_affine_old.py
```

`build/dual-state-stall/gpu/old-comparison.json`、`old-comparison-timing.json`、
`profile-old-comparison.nsys-rep`与SQLite。Ruff通过；生产算法和默认配置未修改。

### 2026-10-20 图接受器生产接入回归

用户要求“接入生产路径看看”。

- [x] 将已验证的图求解核心纳入原生AOT和实际Simulation的DAT生命周期，无测试猴补丁。
- [x] 支持动态活动数、plane cap、owner映射、多world、刚体DAT关闭，并在失败时禁止anchor推进。
- [x] 检查锁死反例、真实Franka/G1运行和接受量安全性，Nsight比较实际路径耗时。
- [x] 仅在回归通过后决定默认切换；明确记录失败、资源和数值发布限制。

先提供显式solver_options.dat_graph=True进行实际生产链路回归，旧默认仅作为
对照，不能把失败的数值结果静默回退到旧两轮。

#### 生产接入结果（2026-10-20）

- [x] `solver_options={"dat_graph": True}` 经 Simulation→RetainedDAT→AOT 原生核接入，复用候选准备/缓存系数/plane caps，无运行时 JIT、CPU 回读或测试 monkeypatch。
- [x] 工作区进入 capture/reset；实际双 world ABI 测试覆盖独立环、不同 cap、整候选 rigid DAT 关闭、失败锁存与全部因素归零。与 joint_dat 同时指定明确报错，避免一个开关被另一条路径静默覆盖。
- [x] 共同平移卡死例：20 outer、完整 device graph，软体和刚体共同移动 0.01m，最小间距 3.99537e-7m。原路径此前同例从零起步不前进。
- [x] 真实 Franka 与 G1 回归以及同输入接受核计时完成。默认仍是旧路径；新路径明确启用。

实现文件：contact/dat_graph.py（函数图求解、原行适配、有限精度检查/发布）、dat_graph_data.py（统一工作区 schema）；dat.py 与 dual_state_local_pcg.py 接入。原 PCG、力接触装配、几何和物理参数不变。限定 owner bucket 32..32768，超过上限报错；plane-only 场景沿用原 plane 路径。

数值发现与修复：
1. 最初最近舍入在 Franka 第90帧违反原缓存行约2.73089e-11m，FP64解残差为0。改成向下舍入后，另一端开启量的向下舍入仍会让相邻行违规（Franka第223帧）。
2. 同block增加最多8次仅降低违规闭合端的FP32修正；最终原行仍严格非负，没有放宽gap/容差。原图32次策略预算不变。首次失败保存诊断并冻结该world，后续outer不覆盖失败解。
3. 以上修正后 Franka 1260帧、G1正常dt 120帧均完成，最终状态有限、status0。不能将此解释为任意图的FP32可表示性/收敛证明。

整帧计时（RTX4060 Laptop，未锁频；device-owned完整run，20 outer/5 inner；主表不启用录制，含一次提交/最终同步的wall均值）：

| 用例 | 旧路径 | 图接受器 | 验收 |
|---|---:|---:|---|
| Franka 2fold，dt=1/120，1260帧 | 6.8665ms/帧 | 9.5791ms/帧 | 均完整运行；轨迹不同 |
| G1 primitive，dt=1/120，120帧 | 2.84694ms/帧 | 2.84741ms/帧 | 均完整运行 |
| G1 primitive，dt=0.05，计划100帧 | 第13帧PCG失败 | 第11帧PCG失败 | 均失败，不报有效平均速度 |

同一份新路径末帧输入（1989个owner，bucket2048，2913个活动候选），每次恢复同一份Next输入；Nsight GPU核时间各100次，中位数：

| 接受器 | GPU时间 | regs/thread | shared/block | local/thread |
|---|---:|---:|---:|---:|
| 旧有限次传播 | 238.674us | 48 | 15936B | 0B |
| 图接受器 | 578.277us | 72 | 81952B | 0B |

这里旧核做固定有限传播，新核求解完整仿射内近似并检查/修正FP32结果，工作量与接受量不同。额外成本包括行转换、FP64策略选择、两组指针倍增及同步、原行复查；不能把额外成本归为寄存器spill（两者local为0）。整帧差异还包含不同接受量导致的后续接触变化。同输入核计时约2.42倍；Franka全程约39.5%变慢。新工作区25362448B（约24.19MiB），大部分是按候选容量预留的边/仿射系数；遍历长度仍为ActiveCount，不扫描整个预留容量。

物理结果边界：这次只证明完整运行/缓存半平面验收，未宣称折叠任务质量等价。记录轨迹中第1000帧布最高点旧0.01635m、新0.15068m；末帧布位置RMS差0.15129m。末帧anchor/trial最大分量差旧5.96e-8m、新0.00518m。新接受器没有保证PCG/anchor整体收敛，也没有解决关节约束兼容问题。

复现：
- `PYTHONPATH=src .venv/bin/python -m vertex_lab.aot.build --output build/native/artifacts --only contact.dat_graph.program --jobs 2 --architecture sm_89`
- `PYTHONPATH=src:tests/motosim .venv/bin/python tests/motosim/check_dat_graph_contract.py`
- `PYTHONPATH=src:tests/motosim:tests/performance:build/g1-drop .venv/bin/python tests/motosim/check_dat_graph_production.py --case franka_2fold --graph --output build/dat-graph-production/franka-polish`
- 同脚本 `--case g1 --dt 0.008333333333333333 --frames 120` 正常步长，`--dt 0.05 --frames 100` 大步长；去掉 `--graph` 为对照。
- 同输入计时：`--graph --record --bench-accept` 配合 `nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node`。
- 证据：`build/dat-graph-production/` 中 result.json、trajectory-comparison.json、same-input-timing.json、franka-accept.nsys-rep/sqlite 和两份完整trajectory-0.npz。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| dat-graph-production-cost | P2 | Franka全程变慢，不能默认替换 | 上述同输入与全程计时 | 后续若采用，优先消除行转换/复查冗余与全owner同步成本 | open | |
| dat-graph-large-dt | P1 | 新旧G1 dt=0.05均PCG失败 | g1-old/result.json、g1-large-graph/result.json | 独立诊断大步长物理求解，不能归因于舍入或声称已修复 | open | |
| dat-graph-trajectory | P2 | 新旧Franka轨迹显著不同 | trajectory-comparison.json | 默认采用前验证完整任务质量与anchor/trial残差 | open | |

2026-10-20 用户追问“franka轨迹怎么明显改变”：复查两份完整record，明确主要是布运动和第二次提拉结果变化，不是改了预设关节目标。controls五列中仅第2列有差异（最大0.235652），其余列逐项相同。第300帧布最高点旧0.20969m/新0.20873m；第1000帧旧0.01635m/新0.15068m；末帧逐顶点RMS差0.15129m。刚体位置也有差异：机械臂前8个body全程最大7.64mm，两个指头最大21.99mm（第182帧、body9）。这些数据只说明执行/接触结果变了，不构成新版本完整折叠质量已验收的结论。

### 2026-10-20 先复现正确旧双折基准

用户要求“先把旧的正确结果给复现出来，再谈别的”。暂停图接受器评估。
- [x] 核验保存成功结果的源版本、材料变体、输入与控制；当前关闭图接受器的失败运行不得再称旧成功基准。
- [x] 从初始状态重新模拟全部1260帧、20×5 RF，两次抓取与折叠；禁止用历史q/pose推进或替代模拟。
- [x] 对齐原成功存档逐帧q/pose/control，明确误差和第二次抓取结果，并用重测轨迹生成视频。
- [x] 保留可复现命令、源码差异及输出；完成前不恢复新方法比较。

沿用已核查的0a5c570隔离目录及该成功视频的old-normal-new-tangent材料宏。此前600帧重测逐位一致只是第一折证据，本轮必须扩展到1260帧。仅运行隔离历史实现和诊断脚本，不改变生产算法/合同。参考既有本记录2026-10-16版本复测证据及保存run.json/source_hashes。

本轮复现结果：从初态运行0a5c570隔离目录（仅tile_math.py沿用已核查材料变体），1260步完成/error=None。重新生成的q[1261,1979,3]、pose[1261,10,7]、control[1260,9,5]与10月6日保存成功存档全部逐位一致，各最大绝对差0。第二次提拉第900/1000帧布最高点0.11296148598/0.15112788975m；末帧最高点0.02606393956m，均与历史一致。该结论是隔离旧版完整复现，不是当前生产版退化已修复。

命令：`.venv/bin/python build/franka-version-retest/replay_legacy.py 0a5c570 --frames 1260 --output build/franka-correct-baseline/reproduction`。脚本加载历史模型与目标，仅以本轮物理状态计算重力前馈；不从保存q/pose推进。历史版本依赖、JIT及逐帧控制均限隔离历史复现，不将其墙钟当当前GPU性能数据。

可核验证据：build/franka-correct-baseline/source-verification.json、material-variant.patch、equality.json、reproduction/{provenance.json,report.json,trajectory.npz}；全日志build/franka-correct-baseline-run.log。源码对照git发现仅tile_math.py不同，已保存完整patch；不声称未修改提交源码。视频由本轮新trajectory.npz渲染，results/franka-correct-baseline/video.mp4。

原results/dat-graph-production/index.html撤回含混“旧DAT”标注，明确该对照来自当前失败路径；用户要求优先复现正确基准，新算法评估暂停。原视频保留作为失败证据，不再作为成功旧基准展示。

本次复现视频已核对第1000帧画面、ffprobe（H264，800×640，316帧，10.533333秒），ffmpeg完整解码通过。仅旧基准复现清单完成；当前生产退化以及图接受器成本/轨迹验收ticket仍open。

### 2026-10-20 当前失败对照相对正确旧基准改变了什么

用户追问为何“旧版本也不对”。真正旧版已全程逐位复现；失败视频是当前工作区dat_graph=False，不能称历史旧版。此次核查只诊断，不更改生产。

已确认测试流程差异：原0a5c570/examples/franka_fold.py在第601帧调用second_fold，以当次第600帧接受布料的moving/receiving patches规划第二折；当前tests/performance/profile_scenes.py:load_case加载历史motion.npz，整程RecordedJointTrajectory，未执行该状态规划。作为固定输入性能对照本身有定义，但将它当作原状态驱动双折demo功能回归/旧成功对照是错误。

离线核对同一批moving_vertex_ids：第600帧历史patch=(.579377,-.147604,.008740)m，当前关闭图接受器patch=(.583794,-.142911,.000792)m，偏移10.2329mm，其中z低7.9487mm。第800、840、900帧当前两指body_loads均0；历史已抓起。证据build/franka-correct-baseline/current-mismatch.json。这证明当前布已不在历史目标对应位置，且接触结果失败；未做本轮仅重规划的因果干预，不宣称错位是唯一原因或重规划必定修复。

上游物理差异早于第二次规划：第1帧全布位置RMS差0.000617526mm，第180帧6.70298mm，第300帧15.30168mm，第600帧20.25016mm。当前包含累计DAT/接触身份/装配/求解改动及未提交的刚体零力曲率、软体零力接触块排除等变更。此前已有f574d1b的DAT发布余量隔离证据，但不能拿它替代对当前整批差异的定位；本轮未确认哪项造成第一折偏移，保留open。

### 2026-10-20 定位当前第一折相对正确旧版的分叉

用户要求“查”。只诊断、隔离消融，不修改生产算法。
- [x] 对齐正确旧版、已提交HEAD与当前工作区的第一折轨迹，区分累计历史改动和近期未提交改动。
- [ ] 对实际数值算子做同输入/同状态消融，确认影响第一折的具体改变；不能把第二次目标错配当成上游根因。
- [x] 记录各因素的因果范围、残余差异及可复现证据。
参考：dual-state-dat-acceptance、plane-contact、contact-storage、pcg及本记录历史版本逐位重测/active-set阻尼证据。

#### 当前第二抓失败的单变量因果验证

新证据改变排查重点：当前失败运行前600帧positions/poses/controls，与10月18日rigid-active-damping/franka-full成功运行逐位相同（各最大差0）。近期图接受器关闭状态下没有新增第一折分叉；原第一折与10月6日不一致是既存差异，不能再据此称当前新退化。

在当前工作区、当前默认AOT、dat_graph=False、同模型/材料/20×5 RF下重新运行既有full_fold.py，仅在600帧恢复原second_fold按当前接受布状态生成后续targets：完整1260帧/error0。与失败对照前600帧逐位一致；与10月18日成功完整运行1260帧positions/poses/controls也全部逐位一致。第1000帧冻结目标：两指载荷0/0N，布最高0.016354m；恢复状态规划：0.486139/0.558489N，布最高0.148681m。900/1080帧也保持双指非零载荷，1260帧按计划释放。

此同前缀、仅控制策略改变的干预足以确认此次第二抓漏抓由错误复用旧规划造成，可撤回“当前生产物理代码又发生抓取退化”的判断。错误在把profile_scenes的固定输入性能回放用作原双折状态规划流程的功能回归并含混标为旧版；固定输入benchmark本身有其用途，但不能用于该成功/失败结论。此前与图接受器的性能数据仍是固定目标实验数据，不能当成功完成相同任务的性能比较。

本轮诊断没有改变物理算子或测试参数。600帧重规划使用原CPU/SciPy阶段规划，限于复现与因果验证，不是新的生产GPU规划实现。当前与10月6日逐位差异仍未全部分解；已有历史DAT余量因果证据不扩展为当前全部改动的解释。此次不为追逐旧数值轨迹去撤销已授权改动。

复现：`.venv/bin/python build/rigid-active-damping/full_fold.py --output build/franka-current-cause/replan`。
证据：build/franka-current-cause/{prefix-equality.json,causal-comparison.json,replan.log,replan/trajectory.npz,replan/report.json,frame-900.png,frame-1000.png,frame-1260.png}。

本轮清单：版本/前缀区分与此次漏抓因果定位完成；第一折相对10月6日全部物理算子差异的单项拆分仍open，未冒称完成。新方法评估仍暂停。

### 2026-10-20 拆清第一折历史差异

用户明确继续拆清。新图接受器关闭，第二折不参与；固定前600帧输入，隔离编译/函数替换，不修改生产。
- [x] 分离HEAD到当前的软体零力mesh曲率、刚体零力plane曲率、其余装配/求解及控制执行变化。
- [ ] 分离历史DAT发布余量与版本迁移/接触身份变化；已有600帧逐位消融作为证据，缺少的补测。
- [x] 给出可复现的因素表，标明可独立归因的项及非线性交互/残余，不能把RMS差线性相加成贡献率。

#### 八组600帧算子消融结果

使用当前host、当前模型/第一折targets、20×5RF、旧DAT，逐组替换进程内AOT函数指针。旧函数来自已隔离重编译的1bbf9a2，替换前逐项断言dispatch key和arguments完全相同，保存旧/新binary SHA。未覆写生产源码或默认AOT文件。每组600帧完成/error0；这不是完整双折功能验收。

| 当前代码中恢复到HEAD的部分 | 相对当前首次布位置分叉帧 | 第600帧相对当前布位置RMS差，mm | 逐位等价结论 |
|---|---:|---:|---|
| 无，当前重跑 | 无 | 0 | q/pose/control与此前当前对照完全一致 |
| 软体mesh接触装配 | 88 | 22.789681 | 不等于当前或HEAD |
| 刚体装配及其局部预条件器 | 89 | 1.674950 | 不等于当前或HEAD |
| 软体材料/地面装配 | 无 | 0 | q/pose/control与当前一致 |
| 上述软体mesh与刚体两组一起 | 88 | 25.472954 | q/pose/control与HEAD全部一致 |
| 全部BSR数值装配及刚体局部算子 | 88 | 25.472954 | q/pose/control与HEAD全部一致 |
| 历史槽位/响应生产核 | 无 | 0 | q/pose/control与当前一致 |
| 全部数值装配加历史槽位核 | 88 | 25.472954 | q/pose/control与HEAD全部一致 |

已核对源码差异：软体mesh组改变是零力时排除软体行及镜像交叉块的接触曲率；刚体组消费plane_force，其中零力时仍保留kn的曲率。这两个改动来自此前授权的“只对刚体保留零力active-set阻尼”。恢复二者就恢复HEAD的全部600帧，包括状态相关重力前馈，因此在本场景/区间内，不需要借助其余PCG、支撑索引或host执行回退解释近期轨迹变化。该结论不外推到其它场景，也不等于两种曲率处理的物理正确性已验收。softplane改写本例等价；contact_slots本次源码差异只有注释，其替换也验证无轨迹影响。

控制记录对齐：capture记录含初态，共601项，历史逐步control为600项；比较capture.controls[1:]与历史control。不能直接比较同数组下标。位置和姿态均含初态，无偏移。

历史分层的证据边界：
- 0a5c570材料变体完整1260帧已逐位复现成功存档。
- 0a5c570→f574d1b：首次分叉89帧；只去掉DAT发布余量两处修改，q/pose/control全部600帧逐位恢复旧版。它是经过隔离验证的历史改动原因，不能据此直接删除当前安全余量。
- f574d1b→37cfa31与448c14d→59fa873：现有证据分别定位到这两个累计提交，尚未在各提交内部完成单项算子归因。不能把这两批残差称为“统一ID导致”或“浮点误差导致”的已证实结论。
- 37cfa31→448c14d、59fa873→1bbf9a2：本历史重测入口下各对q/pose/control全部600帧逐位一致。
- 1bbf9a2→当前：本轮上述两组曲率消融足以完全解释600帧轨迹差异。
- 当前第二抓漏抓：另一个问题；已由同前600帧、仅恢复状态规划的1260帧实验定位。不能用第一折轨迹RMS差替代漏抓因果，也不能将不同改动的RMS相加为贡献率。

复现：依次运行`.venv/bin/python build/franka-first-fold-ablation/run.py VARIANT`，VARIANT为current、head_softmesh、head_rigid、head_softplane、head_curvature、head_allnumeric、head_history、head_numeric_history。报告和轨迹位于各同名子目录，完整q/pose/control对齐检查为build/franka-first-fold-ablation/full-array-equality.json，汇总日志run.log。

当前完成范围是近期差异与漏抓因果的拆分。历史两个累计提交内部仍未拆到单项，历史拆分清单保持open。生产算法未修改，新DAT评估仍暂停。

### 2026-10-20 零力曲率处理视频对照

用户问应保留还是不保留，并要求视频。沿用mathematical-algorithm-development诊断流程，不改生产算法或接触定义。
- [x] 当前处理与恢复HEAD曲率处理均运行完整双折，每组按自己的第600帧布状态规划第二抓；禁止使用旧冻结目标造成漏抓混淆。
- [x] 同视角、同播放速度提供完整视频及约第300帧慢放，并明确历史正确基准与两种当前实验的区别。后续用户要求统一四组，原三栏保留作附加参考，交付以四组及地面补测为主。
- [x] 对保留/不保留给出有范围的建议；区分零力附加曲率、非零力接触刚度和历史持久化，不以旧轨迹接近程度证明正确性。

当前处理已有本日1260帧重测build/franka-current-cause/replan；恢复处理新跑build/franka-first-fold-ablation/full_head.py，只替换已核验的两个曲率算子组。原完整双折脚本的标签在输出中修正为实际HEAD曲率规则，避免沿用“rigid-only”误标签。历史正确基准沿用本日实际重测且逐位核验的reproduction轨迹，不使用保存结果代替模拟。

用户随后确认需要四种统一规则：都不保留、仅软体、仅刚体、都保留，mesh与地面一致。当前仅刚体；HEAD规则不对应任何统一组合，原三栏视频仅作附加证据。新增待验收：
- [x] 四种零力Gram独立投影验证，承载接触RHS/Gram不变，对称PSD。
- [x] 四组完整1260帧及各自实际状态第二折规划。
- [x] 四格完整视频与第220–420帧慢放，实际抓取结果及建议。
实验定义扩展于active-set-damping-probe，隔离源码在build/franka-curvature-four；不修改生产默认。

#### 统一四种规则的实测

当前生产规则作为rigid组，复用本日逐位验证的replan；另外三组重新跑完整1260帧。none只替换刚体局部/BSR装配，去除零力刚体曲率，软体沿用生产；soft额外保留软体plane与mesh曲率，但在零力时去掉刚柔交叉块；both保留完整soft/rigid/cross曲率。均不改响应发布、乘子/episode历史与检测。source快照、按项修改脚本、AOT构建及运行绑定脚本位于build/franka-curvature-four。

验证：check.py四组均通过独立J^TKJ、soft-soft/soft-rigid/rigid-rigid、非零力完整装配、RHS、对称PSD；check_plane.py四组均通过实际BSR中冻结零力地面状态的soft/rigid子空间检查、RHS不变和对称PSD。输入核查四组初始q/pose逐位相同，第一折控制除实时重力前馈之外各列逐位相同；第600帧后分别执行原second_fold状态规划，不能再称第二折控制数值完全相同。

| 规则 | 第一折 | 第二次提拉第1000帧布最高mm | 同帧双指载荷N |
|---|---|---:|---|
| none 都不保留 | 第230–419帧未出现双指同时零载荷 | 147.6655 | 2.59533 / 2.21858 |
| soft 仅软体 | 没提起，前600帧全布最高仅1.0411mm；第230–419帧全为双指零载荷 | .5000 | 0 / 0 |
| rigid 仅刚体 | 第230–419帧未出现双指同时零载荷 | 148.6805 | .48614 / .55849 |
| both 都保留 | 第300帧已提起，第333–419帧双指载荷全为零；计划张开从420帧开始，提前脱手 | 154.9626 | 1.94371 / 1.35935 |

四组数值完成/error0不代表功能通过；soft抓取失败，both第一次提前脱手。none/rigid在第900–1079帧也均未出现双指同时零载荷，支持完成第二次提拉，但不作为波动完全消失或物理完美的证明。第300帧四格图已核对实际布状态：soft组平铺地面，其余三组提起，形状不同。

建议限定为当前有限预算下暂维持rigid规则；本例none同样能完成两次提拉，但既有G1同状态实验表明去掉刚体曲率可能跨越活动分支并过冲。本轮未重跑G1，不能声称四组在所有场景已比较。保留项是求解步阻尼，不是零力分支真实物理导数；不能用此结果证明刚体永远应保留，或零力阻尼不会延迟刚体释放。

证据：check.log、check-plane.log、full.log、summary.json、input-and-grasp-checks.json、各run-{none,soft,both}及原replan的trajectory.npz/run.json/report.json。各新run报告保存替换算子的SHA；没有修改生产默认AOT。

用户提醒地面持久化与粘滞需独立考察。补充地面零力曲率全关、mesh仍四种组合的对照；不关闭地面接触历史和非零力曲率。
- [x] 补充四组mesh投影与地面零曲率算子验证。
- [x] 完整双折结果：none复用原none，both复用head-full；soft-ground-off与rigid-ground-off重跑，规则及状态规划相同。
- [x] 地面开关对照视频与结果，区分软体地面效应、刚体地面效应，不能将它们合称完整地面持久化关闭。

#### 地面补测结果

四组mesh投影测试和实际零力plane装配测试均通过，check-ground-off.log记录八项PASS。none复用原none（原本地面就全关）；both绑定与head-full完全相同的HEAD contact/body/local组、其余当前host/算子，因此复用已核验前600帧逐位一致及完整状态规划的head-full。soft-ground-off仅移除soft组的软体地面曲率；rigid-ground-off仅移除当前rigid组的刚体地面曲率，分别新跑1260帧，error0。

| mesh零力保留 | 地面跟随原软硬规则 | 统一关闭地面零力曲率 | 关闭地面后第1000帧：最高点mm；双指载荷N |
|---|---|---|---|
| none | 两次提拉 | 同一结果 | 147.6655；2.59533 / 2.21858 |
| soft | 两次没提起 | 两次提拉恢复 | 144.4561；2.35598 / 1.94863 |
| rigid | 两次提拉 | 第二次漏抓 | 16.1146；0 / 0 |
| both | 第一折333帧提前脱手 | 两次提拉，第230–419帧双指无同时零载荷 | 149.9278；1.47571 / .81478 |

地面补测四组初态q与第一折命令列再次逐位核验一致；实时重力与第二折规划随各自状态计算。原soft组第一折最高1.0411mm，去掉软体地面零力曲率后第300帧最高210.2772mm；其唯一改动是软体plane装配，足以确认该设置的失败与软体地面零力阻尼有关，不能归因于软体mesh曲率必然不适用。both组地面软/硬同时改变，不能仅凭它把两者贡献进一步拆开。rigid补测只说明改变刚体地面曲率使该有限预算/状态规划流程第二抓失效，未进一步证明是哪条接触/哪个outer导致，也不等于刚体零力曲率永远有益。

建议仍限定为暂维持当前规则，特别明确软体地面零力曲率关、刚体地面暂留；保留地面乘子与接触历史。mesh如何选择不能用“地面粘滞”一并裁决，多个组合都可提拉，视觉波动与跨场景稳健性尚不构成最优性结论。本轮没有把历史清空、没有改法向力或材料。

新增证据summary-ground-off.json、full-ground-off.log及run-soft-ground-off/run-rigid-ground-off。统一四组full.mp4和slow-220-420.mp4完整解码通过，1280×1024、316帧/10.533333秒与201帧/6.7秒；第300帧图已核对。地面补测复用none/HEAD的视频像素，只新渲染soft/rigid，合成时重新标注D，复用不冒称新模拟。

交付页面results/franka-curvature-four/index.html，含两轮四格完整视频及两轮220–420帧4倍慢放。ground-off-full.mp4与ground-off-slow.mp4也经ffprobe核对1280×1024、316/201帧和ffmpeg完整解码，ground-frame1000.png核对B提起/C漏抓/D提起，与载荷/顶点数据一致。原四组frame300及frame1000图也核对。视频与规则对照交付完成；视觉波动的物理正确性、当前所有场景的最优设置、既存历史版本拆分仍不因此关闭。

### 2026-10-20 A组第二折后布抖动

用户澄清指A（都不保留），撤销上一条将其当作“都保留”的解读。A地面和mesh的零力曲率都关闭，不能用“保留零力曲率粘滞”直接解释。
- [x] 对齐抖动窗口与夹爪载荷、布运动/能量，区分真实位移和渲染变化。
- [x] 从A同一脱手状态隔离软体地面/mesh曲率，保持历史和力律；先验证原分支逐位一致。
- [x] 报告能确认的机制和未确定原因，不能用加阻尼有效替代数值非物理成因证明。

初步离线分析：A双指最后非零载荷在1123帧；之后至1260始终零。1120–1180布动能峰值.193948mJ（1159帧），1180–1260峰值.140955mJ（1198帧），不是“全部零力曲率保留”造成；当前rigid组同窗口峰值.073266/.123001mJ。初始不同的整段轨迹不能当同状态曲率因果。离线复用已验证的膜能公式，脚本build/franka-second-release/analyze.py。

#### A组同状态释放重放与接触突变

build/franka-second-release/switch.py加载A本轮实际规划的motion，重跑到1123帧并核验q前缀逐位相同，然后保存完整设备状态，从同状态重放137帧。四分支不变/仅软体plane保留/仅软体mesh保留/两者保留；刚体、力律和历史均保持A。原分支1260帧positions全程逐位复现；四组prefix全部一致/error0。独立probe.py在1157/1158/1159端点只读采样发布输入、身份和plane历史，原轨迹至1159再次逐位复现。没有对照不同初态就宣称因果。

| 相同1123帧初态后的处理 | 1180–1260动能峰值mJ | 1260膜能mJ |
|---|---:|---:|
| A不变 | .140955 | 1.209539 |
| 只保留软体地面曲率 | .144692 | 1.192714 |
| 只保留软体mesh曲率 | .013991 | 5.099436 |
| 两者保留 | .013150 | 5.115460 |

仅mesh曲率使后段动能峰值减少90.07%，仅plane没有降低后段峰值；这是mesh方向阻尼有效的证据，不是它物理正确的证明。mesh分支末帧膜能反而约4.22倍，说明“安静”伴随更多未释放应变，不能直接当修复采用。

实际A位移：1124–1180单步顶点向量位移RMS .510547mm、最大8.148108mm；1181–1260 RMS .479241mm、最大8.369132mm。不是只有渲染阴影变化。运动点速度相邻帧反向比例约48%，仅作为运动描述，不据此单独判定非物理。

接触端点证据：

| 帧 | 当前发布非零力布自接触数 | 零力布自接触数 | 布地面法向载荷诊断N | 膜能mJ | 动能mJ |
|---|---:|---:|---:|---:|---:|
| 1157 | 262 | 9136 | 1.896495 | 1.226123 | .011024 |
| 1158 | 1459 | 8199 | 174.461731 | 3.603350 | .047721 |
| 1159 | 123 | 9306 | 2.207062 | 1.325859 | .193948 |

这些帧发布接触全部为soft-soft，rigid-involving为0，不是指头附近仍live的零力行。按统一key匹配1157→1158，共9002个共同ID，其中1245个从零力变有力；1158→1159共8775个共同ID，其中1261个从有力变零力。不是只因接触计数/ID重命名造成的统计变化。plane_load记录源码只累加软体顶点正法向乘子，不包含刚体地面力；它是接触状态载荷诊断，不能把末端174N直接乘dt当整步真实冲量。

可确认的运动链：松手后的布层自接触发生大规模受力分支翻转，伴随地面载荷和膜应变峰值，随后应变降低、动能峰值出现。A没有零力曲率阻尼，无法用“保留零力曲率导致滞留”解释这段抖动；恢复mesh方向阻尼能抑制，但同时压住应变松弛。最初为何1158某outer越过分支、PCG/RF/DAT/乘子更新各自贡献，尚未做逐outer同状态定位；不能把它未经验证归为单纯PCG不收敛或已证明的能量注入。

证据：switch-summary.json、switch-{none,plane,mesh,plane_mesh}/trajectory.npz、summary.json、energy-series.npz、contact-{1157,1158,1159}.npz、probe.log。生产未改。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| franka-second-release-contact-flip | P1 | A第二折后真实布抖动，布层接触受力分支大规模翻转；零力mesh阻尼压住运动但留下更多应变 | 同1123帧分支、1157–1159逐位复现探针与上表 | 若继续修复，从1157同状态逐outer定位首次受力突变及接受/历史更新，不直接采用全量曲率阻尼 | open | |

### 2026-10-20 两条稳定化路线的统一讨论

用户提出两条可能统一的路线：保留持久化阻尼但削弱粘滞，或关闭它并解决活动集持续切换抖动；不能只按上一轮零力屏蔽导数。本轮讨论设计，不改生产合同、数学定义或算法。
- [x] 核对当前零力门控是否永久阻止重激活。
- [x] 区分固定双向增量阻尼与跨分支步的控制，给出统一设计目标及实现限制。

evaluate_response_values每轮用当前depth、prior-depth分支和历史乘子重新计算max(0,oldn+kn*eff)，装配零力门控不会把身份删除或将后续力永久锁零。A的1157→1158同ID有1245条由零力变有力已直接反证“永久不能恢复”。问题在于零力点的当前线性模型没有跨分支后的阻力，候选步可能跨得过远，下一轮集中重新受力；哪次更新触发尚待定位。

统一设计目标：沿会重新承载的运动方向预见接触阻力，沿真实分离方向撤去额外阻尼；受力力律与曲率同步，不靠长期固定k或延长历史生命周期压住运动。固定单个对称Gram本身是双向二次惩罚，不能在一个不变的线性模型里同时实现这两种相反的方向要求。需要候选增量/预测接触状态的反馈，可以优先研究复用现有outer，而非立即增加嵌套求解。此为待验证设计目标，不声称已得到低成本、无抖动或收敛保证。

还必须使用现有完整响应（含prior-depth稳定化与摩擦）核验预测；其eff在depth=0处分支切换，不能把简单仿射hinge公式当作当前整个力律的等价替换。前述“加mesh曲率后动能降低但膜能升高”同时作为双目标验收：既抑制无驱动冲击，也允许合法松弛，不以安静或成功提拉单独验收。

### 2026-10-20 投影AL与IPM的近边界脱离状态文献核查

本轮只研究方法与适用条件，不修改生产力律、求解器、合同或默认参数。
- [x] 核查投影AL的活动集、广义导数及跨分支步长处理。
- [x] 核查IPM的互补平滑、有效曲率、步长及初始化/正则化的作用。
- [x] 区分文献保证、当前代码事实和待验证的迁移建议；保留A组突变原因未定位的问题。

主要来源：
- QPALM，https://arxiv.org/html/2010.02653 ，第3.1–3.2节。
- Wächter/Biegler，https://cepac.cheme.cmu.edu/pasilectures/biegler/ipopt.pdf ，第2.2–2.3、3.1节。
- IPOPT官方选项，https://coin-or.github.io/Ipopt/OPTIONS.html ，Initialization。

以下标量式仅解释固定仿射法向约束，不是当前含prior-depth及摩擦的完整响应替换。令分离gap为g>=0，冻结本次AL乘子lambda和罚参数rho，则r=lambda-rho*g，压缩力z=max(0,r)，AL接触势为([r]_+^2-lambda^2)/(2*rho)。在r<0处局部力与曲率均为零是正确导数；在r=0处，沿gap增量dg的方向导数为rho*max(0,-dg)，不同于固定双向Gram。物理接触边界g=0与AL投影分支边界r=0不应混淆。

QPALM用当前primal-dual移位投影确定活动集，以半光滑Newton求方向，并对沿线分段二次目标做精确线搜索。它排序分支断点、求沿线导数的零点，因此可计入当前未激活约束在候选步中变为激活后的代价。零局部曲率不等于整步一直无阻力，也不要求在第一个断点永久停止。其近端项和内层精度控制属于收敛框架；不能只移植一个门控就继承完整收敛结论。

IPM用g(x)-s=0、s>0、z>0、s*z约等于mu代替严格互补。消元得到法向Schur权重z/s，中心路径上约等于mu/s^2；有限mu的力与曲率同源，存在有限屏障偏差。fraction-to-boundary维护slack/dual正性，IPOPT还用filter线搜索等接受机制处理目标和约束违反；这不是给零力行孤立添加固定刚度。对不可行初值，slack正不自动等于真实几何gap正。g和z同时趋零的弱活动边界仍可能数值困难，不能声称IPM消除了所有退化。

bound_push/slack_bound_push负责初值离边界的距离；矩阵正则化修复线性系统条件或惯性，二者本身均不保证活动集切换稳定，也不直接提供跨帧物理能量保证。

对仓库的推论：优先研究复用现有AL/PCG方向与接触行、在候选接受处核验完整投影响应，而非直接恢复全部零力Gram。检查需覆盖实际被接受的状态；DAT若改变trial，不能仅凭trial的下降就宣称anchor继承保证。线搜索试算应冻结本次历史/乘子，再按算法在接受后更新。成本、有限outer下有效性和A组1158帧首个触发仍需独立实验；本轮没有性能数据或修复结论。

### 2026-10-20 接触跨分支步长实验

用户授权试验上述方向，设计单列于contact-branch-search-experiment；不修改生产默认。
- [x] 实现冻结原接触响应、复用BSR方向的GPU候选评价。
- [x] 独立核对响应、积分、二次模型与基线逐位重放。
- [x] 同状态检查trial及实际DAT anchor的评价，重放释放窗口。
- [x] 报告运动/应变与耗时，失败项保持开放。

实现全部隔离在build/contact-branch-search。一次原BSR action得到沿方向二次模型；扣除各接触的已装配线性/二次部分，加入冻结原完整响应的负力功积分。复用evaluate_response_values，包含normal projection、prior-depth、Coulomb和压缩阻尼。GPU比较1至1/256九个非零步长与零步，选最低值，只缩放软体PCG增量；不重解PCG、不修改力或历史更新、不覆写双状态。矩阵只遍历一次；接触评价仍有多候选重复读取及求积，这是实验的主要新增计算，未宣称低开销。材料仍为局部二次近似，摩擦沿线功不冒称全局势函数或完整QPALM。

独立oracle：check.py的8个法向/滑移/prior-depth/阻尼案例×9步长。原未分段16点Gauss积分误差最大1.1323e-6 J，判失败；按depth=0、两法向力零点及法向slip=0分段后，16点误差5.6005e-9 J。4点误差1.2594e-7 J超过本测试1e-7 J阈值，未采用；8点误差3.6546e-8 J，通过。起点力与独立oracle最大差3.7253e-9 N。真实冻结系统check_frozen.py独立解码BSR及FP64响应/64点分段积分，9候选最大功差8.8164e-7 J，最优步长相同；FP64重算起点力与FP32发布最大分量差1.1457e-4 N，不能冒称FP64逐位一致。GPU使用生产相同FP32响应，整个正式窗口累计起点力不一致诊断为0。

首个1123帧起点重放虽然运动减弱，但1124–1127帧仍有少量刚柔接触，超出软体实验范围，且有2个outer的anchor评价增加，故不作为通过结果。证据summary-first-attempt.json及search-16-1123-1260；没有掩盖这次失败。

正式主对照从原A第1157帧同一状态开始，到1260结束；前缀逐位相同，无修改控制，固定20×5 RF，释放后指头载荷为零。原未修改重放再次逐位复现；GPU搜索完整103帧/error0、2060个outer没有刚柔接触范围错误，trial候选评价均不增加；实际DAT anchor相对旧anchor的同一冻结局部评价也均下降，最小下降约1.8044e-5 J。后者仅为此窗口审计结果，算法没有强制anchor接受检查，不是一般收敛保证。

| 同1157帧起点的1158–1260窗口 | 动能峰值mJ | 最大单步顶点位移mm | 1260膜能mJ | 1260弯曲能mJ |
|---|---:|---:|---:|---:|
| 原A完整步 | .193948 | 8.369132 | 1.209539 | 12.687604 |
| 按接触响应搜索步长 | .010631 | 2.111700 | 1.093436 | 12.103432 |
| 固定半步对照 | .011993 | 2.027177 | 1.238969 | 12.647939 |

搜索选择完整步998次、半步1023次、四分之一步39次，无更小步或零步。8点与16点求积两次完整轨迹positions逐位一致。固定半步对照也大幅降低动能，不能将搜索组全部收益独占归因于精确识别分支；尚未证明复杂评价比低成本欠松弛有足够额外价值。此次搜索的膜/弯曲能没有被压高，但有限窗口的低动能仍不是完整物理正确性或能量守恒证明。

性能只采用Nsight graph数据：timing-plain.nsys-rep/.sqlite原A为1507.202040ms/103步=14.63303ms/步，timing-search搜索8点、无审计为2960.726413ms/103步=28.74492ms/步，净增加14.11189ms/步，约96.4%。这是两条各自演化轨迹的完整窗口平均，不是固定矩阵微基准，也不能当全双折或历史6ms场景的对照。主机wall包含结果回读/Profiler开销，report.json中的elapsed_ms_per_step_with_audit不用于GPU性能结论。固定半步本轮未做同口径Nsight，不混用其主机耗时。当前昂贵搜索不进入生产。

命令与证据：check.py [8|16]、check_frozen.py；run.py --mode baseline --audit --dump、--mode search --start 1157 --stop 1260 --audit、--mode half --start 1157 --stop 1260；Nsight capture-range=cudaProfilerApi的plain/search8无审计重放；summary.json、各子目录metrics/report/stats/trajectory与两个SQLite。代码py_compile通过。results/franka-contact-branch-search/index.html比较原A/搜索：1150–1260逐帧4倍慢放，111帧/3.7s/1280×480，ffmpeg全解码通过，1159帧图核对；不是全双折回归视频。

本轮不实现IPM，不改生产文件、不commit。局部步长实验提供可行的稳定化证据，但A组首次触发的逐outer历史原因、完整非线性接受机制、全双折/刚柔混合/G1回归和低成本实现均未解决，原franka-second-release-contact-flip票据保持open。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| contact-branch-search-cost | P1 | 接触响应步长实验降低波动但整步近乎翻倍；固定半步也有效，复杂搜索额外价值未证实 | 同1157帧三组及Nsight14.633→28.745ms | 不采用昂贵搜索；后续先验证低成本步长控制能否跨场景保留释放与稳定性 | open | |

### 2026-10-21 Newton 同释放窗口对照

用户要求“同样的测试给newton看是否会出现粘滞效应或者抖动”。只运行独立对照，不改变生产。
- [ ] 核验 Newton 来源及材料、状态、接触参数映射，记录不能等价的部分。
- [ ] 从 A 第1157帧位置/速度运行相同103帧释放窗口，检查抖动与残余应变；加入求解预算控制。
- [ ] 生成同时间同相机视频，报告可确认结果与限制。

沿用 contact-branch-search-experiment 的源输入和能量诊断；本轮独立设计见 newton-release-comparison-experiment。已确认 site-packages Newton 1.3.0 的 solver_vbd.py、particle_vbd_kernels.py、rigid_vbd_kernels.py 与官方 v1.3.0 raw 文件逐字节一致。/home/harper/Apps/newton 存在旧本地实验补丁，本轮不使用。

用户提醒“newton自带持久化”。核对本机两份实现：官方v1.3.0的rigid_contact_history只覆盖body-body，粒子自接触为原生罚力/近距离barrier；/home/harper/Apps/newton为e6ea232加历史本地补丁，其particle_avbd显式启用软体接触AL持久化。二者不能混名。补测本地AL开启（alpha=.95、beta=1000、gamma=.99、k_start=1600，与源模型数值相同）与同一本地版本AL关闭；自接触乘子与历史保持原实现，记录实际非零历史。原AL初态不能同身份移植，只有q/v和材料匹配。本地版另有已删除各向同性DAT位移上限、材料阻尼修正，故不能把本地与官方差异全归为持久化。

#### 完成证据及限定结论

- [x] 核验 Newton 来源及材料、状态、接触参数映射，记录不能等价的部分。
- [x] 从 A 第1157帧位置/速度运行相同103帧释放窗口，检查抖动与残余应变；加入求解预算控制。
- [x] 生成同时间同相机视频，报告可确认结果与限制。

代码与数据完全隔离在build/newton-release-comparison，生产未改。run.py通过ModelBuilder导入1681个自由布点、3200三角片、原质量（21.904g）、原tri_poses/areas、逐边弯曲参数；正式复跑用数组逐位断言核验映射，初始q与A1157逐位相同，v由1156→1157差分。无刚体接触的103帧释放窗口，因此只导入布/地面；不是完整机器人折叠重建。两份Newton的原生膜/弯曲弹性力与FP64源模型oracle最大分量误差分别2.42496e-7 N/5.44969e-9 N。官方膜阻尼形式不同，增加关闭全部材料阻尼控制；本地版metric阻尼与源形式对应。

自接触radius=.5mm、margin=1mm、friction=1.6，地面有效friction=.7（根据Newton几何平均设置shape_mu=.30625），接触k=1600 N/m。官方为固定k，rigid_avbd_beta=0时内部seed=-1，因此最早pilot目录名中的seed100并不表示实际用了100 N/m，不能据此声称有刚度消融。Newton原生friction_epsilon=.01m/s、topological_filter=2、DAT方向及幅度限制均保留；不称与源AL力律等价。官方缓存最大VT12/EE21，本地最大未超过VT11/EE20，全部逐帧端点检查无容量溢出。诊断回读不参与积分，不作为纯GPU timing证据。

| 同1157帧q/v起点，1158–1260 | 动能峰值mJ | 1260膜能mJ | 最大单步点位移mm |
|---|---:|---:|---:|
| 原A 20×5 PCG | .193948 | 1.209539 | 8.369132 |
| 官方Newton VBD20 | .013049 | 6.081820 | .875071 |
| 官方Newton VBD100（核验复跑） | 约.006920 | 1.214114 | 约.899 |
| 官方100，材料阻尼全关 | .006920 | 1.214674 | .899356 |
| 官方100，摩擦全关 | .009120 | 1.210182 | .897824 |
| 本地改版100，软体AL关闭 | .054114 | 38562.046674 | 18.561602 |
| 本地改版100，软体AL持久化开启（核验复跑） | .239581 | 195145.222348 | 47.606 |

官方100轮未重现A强抖动、末膜能没有额外积累；关闭材料阻尼同样安静，因此不能全部归因于该版本材料阻尼。关闭摩擦后末态点位移中位数由约.43mm增至5.52mm，说明并非所有点被固定；但这不证明无数值粘滞或一般正确性。20轮膜能达初值约5倍，安静不能当成足够求解。本轮没有把VBD100等同于PCG20×5工作量，也不作速度对比。

持久化核查：官方SolverVBD文档/代码rigid_contact_history只为body-body维护lambda/k/anchor，布自接触使用当前几何罚力及近距离barrier；不是本地particle_avbd。后者确实保持跨步乘子和刚度，在AL开启组未关闭；默认力为0时原本就不装配H，历史仍存在。AL设置alpha=.95,beta=1000,gamma=.99,k_start=1600，来源为原模型而非本地扩展默认值；冷启动不能导入Vertex历史ID/乘子。每次仅在正式起点清除编译预热造成的历史，实际推进连续继承。非零self历史在1158/1159/1160及每25帧审计，见report.json；不是以关历史实现安静。

本地版本含旧material/DAT/接触补丁，AL关闭同样失真，不能把本地失败归于持久化或冒称官方Newton失败。第一次AL100末膜能279961.22mJ/动能峰值.823262mJ，复跑195145.22mJ/.239581mJ，结果明显分叉，第一次保存为local-al-i100-first-run。12帧直接执行也出现膜能143.884mJ/最大单步10.896mm；相同长度Graph/直接结果不逐位一致，因此不能以直接执行排除全部捕获/排序影响，也不能宣称验证了图等价。对照足以说明本地扩展尚不能作可靠的“持久化正确参考”，不做未验证原因归属。

视频results/franka-newton-release：official.mp4为原A/官方100，local.mp4为本地AL关/开；都104帧、1280×480、30fps（4倍慢放）、同相机同时间。ffmpeg整段解码通过，两个末帧图人工核对。index.html含全部表格、版本来源和失败边界。check_elastic.py对两份包分别执行通过；run/render/summarize脚本py_compile通过。官方v1.3.0源码：https://github.com/newton-physics/newton/blob/v1.3.0/newton/_src/solvers/vbd/solver_vbd.py 。本地源码及soft_avbd.py SHA见核验复跑report.json。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| newton-local-release-reference | P1 | 本地Newton旧扩展从相同释放状态在AL开启/关闭均严重失真，AL重跑存在大幅分叉，不能作可靠持久化参考 | 同状态local两组、重复及12帧直接执行、弹性力oracle、原始视频 | 若要继续使用本地版作因果对照，先隔离其旧DAT/材料/执行差异，不直接用失败评价官方或持久化 | open | |

本轮完成的是请求的测试及证据呈现；原系统抖动根因、完整折叠回归以及本地Newton扩展失真均未修复，原票据保持开放。

### 2026-10-21 拆解本地Newton改动与AL关闭失真

用户要求解释本地改了什么、为何关闭持久化仍很差。
- [ ] 将本地工作树补丁和官方版本间差别分开，列出本例实际生效项。
- [ ] 单变量重放核验删除DAT幅度上限是否造成AL关闭组失真。
- [ ] 修正展示，避免将多个变量变化说成持久化消融。

只读diff及隔离补丁测试；不修改Newton安装或Vertex生产。本地相对其HEAD的材料核仅删除apply_truncation_ts的幅度限制；材料阻尼差异来自两份Newton基底版本不同，不能说成此工作树另有材料补丁。AL关闭不恢复幅度限制。

单变量诊断完成：restore_cap.py仅在实验进程中恢复本地被删除的公式，不修改安装。原方向截断仍照常执行，随后限制相对pos_prev_collision_detection的位移长度为margin*relaxation*.5=.00045m；无自接触时保持原无穷大限制。check_cap.py验证零向量、低于/等于/超过阈值和无穷大；最大分量误差4.31e-11m，写回位置与base+displacement逐位一致。

| 同一本地版100轮、同1157q/v、相同103帧 | 动能峰值mJ | 末帧膜能mJ | 最大单步位移mm |
|---|---:|---:|---:|
| AL关闭，上限被删除（之前失败组） | .054114 | 38562.046674 | 18.561602 |
| AL关闭，仅恢复原上限 | .006918 | 1.214346 | .899390 |
| AL持久化开启，同样恢复上限 | .005933 | 1.446054 | .899322 |

因此无需诉诸持久化就能复现/消除本地AL关闭组的失真；本次关键差异确为被删除的幅度限制。原1mm搜索margin加每方.45mm运动界限制了两次检测之间的运动范围，删除幅度界而只保留当前方向截断，不能保持原邻域覆盖条件。尚未逐outer定位首个漏碰撞/材料过冲，不将可能的中间链条写成已观测事实。两次检测参考更新导致整物理帧最大约.9mm，不把.45mm误称整帧位移上限。

改动核对：相对本地HEAD e6ea232，particle_vbd_kernels.py仅删除9行幅度限制；solver_vbd.py接入particle_avbd、删除对应幅度参数、增加默认空的刚体候选钩子；新增soft_avbd.py负责软体乘子/刚度/身份历史；soft_contacts_sdf.py为非凸mesh完整表面搜索修复，在此布+plane例中不走。材料阻尼差别来自本地HEAD与官方v1.3.0不同的上游基底，并非当前工作树另加的材料补丁。之前文字笼统称“本地材料修改”不够精确，此处修正。

恢复上限并开启AL后未出现原严重形变，但末膜能较无AL高约19.1%。这仅为该窗口残余应变差别，不直接证明假性粘滞，也不证明完整回归通过。此前两组均删除上限的本地AL开关视频撤回为持久化比较依据；仍留原始文件，网页移入折叠的失败记录。新主视频restored.mp4为同一本地版/同幅度界下AL关/开。官方视频移为补充。clarify.py生成明确变量表；cap-diagnosis.json及两个*-restored-cap目录保留数据和哈希。

- [x] 将本地工作树补丁和官方版本间差别分开，列出本例实际生效项。
- [x] 单变量重放核验删除DAT幅度上限是否造成AL关闭组失真。
- [x] 修正展示，避免将多个变量变化说成持久化消融。

newton-local-release-reference：关键原因已通过恢复上限验证，但安装目录仍未修改、完整折叠和持久化行为未认证，票据继续open；本轮诊断任务完成，不将旧混杂结果作为算法结论。
新主视频验证：restored.mp4为104帧/3.466667s/1280×480，ffmpeg全解码通过；末帧restored-103.png核对无原严重破碎形变，标签准确区分AL关/开且均恢复幅度界。脚本py_compile通过。

### 2026-10-21 Newton 抬起与地面脱离测试

用户要求测试Newton抬起是否粘滞，不能从松手窗口推断。
- [ ] 从未抓取初态运行真实夹紧、抬起及地面脱离，不绑定布。
- [ ] 保留原DAT安全幅度界，区分原生罚力与本地软体AL历史；检查时间步/运动幅度限制。
- [ ] 记录抓取、地面释放、应变与运动延迟，生成可比较视频。

按独立newton-lift-comparison-experiment合同执行；沿用已核验质量/材料映射和原始Franka真实poses，作为两组完全相同的运动学工具输入。不是动态关节回归，不改生产及主合同。此前生产Franka合同禁止直接覆写动态机器人；本轮外部求解器隔离实验明确将工具声明为kinematic，不冒称该生产场景通过。

2026-10-21追加用户指令：使用边界条件把布拉起。主试验改为无机器人、单边规定抬升，其余自由；原夹爪试验保留。完整表面检测AL开启4子步已可抬升至约157mm抓取patch高度，但约270帧前指头法向力消失、随后回落，不能以此认证无粘滞。默认点接触未建立抓取；SDF须开启shape collision标志方能finalize，再过滤所有刚体对，仅保留布接触。

边界测试实现：`build/newton-boundary-lift/run.py`，41个x最小边界顶点设非ACTIVE、逆质量0，原质量数组不改；边界每子步的位置与有限差分速度规定，其余1640点由原求解器推进。0.5s静置、2s三次smoothstep抬升180mm、1s保持；每宏步4×100VBD。先预热并清理仅预热产生的历史，正式起点后连续继承。仅边界为运动学条件，未调整内部布点。AL关与AL开均恢复本地旧代码删掉的原生0.45mm检测参考位移界；边界峰值步位移0.28125mm。

### 2026-10-21 边界抬升结果

- [x] 按追加指令使用边界条件抬起：41点规定抬高180mm，其余1640点自由，无机器人。
- [x] 官方原生、本地AL关、本地AL开，同轨迹4子步×100VBD；本地两组均恢复原DAT幅度界，运行中不清历史。
- [x] 完成主地面摩擦0.7和本地开关零摩擦对照；检查边界误差、有限值、接触缓冲，均通过。
- [x] 输出3.5秒全过程视频、曲线和原始轨迹；视频141帧1440×450、20fps、2倍慢放，ffmpeg整段解码通过，0/180/420帧人工核对。

| 组别 | 1秒近地面点 | 2.5秒近地面点 | 峰值膜能mJ | 停止段峰值动能mJ |
|---|---:|---:|---:|---:|
| 官方1.3原生 | 1189 | 492 | .07286685 | .00924534 |
| 本地AL关 μ=.7 | 1189 | 492 | .07132637 | .00935412 |
| 本地AL开 μ=.7 | 1043 | 410 | .17720246 | .00237253 |
| 本地AL关 μ=0 | 1435 | 779 | .01186708 | .01113062 |
| 本地AL开 μ=0 | 1435 | 779 | .01186184 | .01112880 |

近地面判据为自由点z<radius+.1mm，非缓存计数。停止段2.5–3.5秒。各组边界位置误差0、缓存溢出0。官方与本地AL关全程最大对应点差.2223mm；本地AL开/关μ=.7最大差16.056mm、μ=0最大差.019374mm。μ=.7时AL停止段峰值动能比关组低74.6%。这是边界抬升的宏步帧末测量，不是所有内迭代的力审计。

本地AL开μ=.7在正gap仍载荷的最大gap为.54069μm，gap>1μm的采样法向载荷总和为0；μ=0的最大加载正gap1.54995μm。法向乘子是帧末dual值，不是向下吸力或积分冲量。两组均能正常脱离，未复现明显的法向离地粘滞；零摩擦消除几乎全部轨迹差异，支持差异主要与摩擦处理有关，不能进一步区分摩擦力律、摩擦历史与AL法向载荷对摩擦的影响，也不能认证完整Franka抓取。

关键范围：本地AL是旧本地扩展，非官方Newton原生软体持久化。保留乘子/刚度历史，但`soft_avbd.py:contact_force_hessian`每轮重新计算当前投影力，当前法向力0则曲率0，不是按上一轮0永久屏蔽，因此不能把本结果当作“保留零力曲率已验证”。官方与本地材料阻尼基底不同，主因果对照限定同一本地开关。

复现：`.venv/bin/python build/newton-boundary-lift/run.py`（官方），加`--local`（本地关），加`--local --avbd`（本地开）；本地两组再分别加`--friction-scale 0`。`render.py`与`summarize.py`生成`results/newton-boundary-lift/index.html`，原始数据与SHA在build各run目录。前面夹爪主比较已被用户追加指令替代，保留失败/成功抬升但后期脱手的数据，不作为本结论证据。未改生产、未改Newton安装、未提交；先前生产抖动与完整抓取票据仍open。

### 2026-10-21 局部Franka边界抓取与零力曲率四组消融

用户要求模仿Franka抓取，不再采用整边抬升；已明确选择“历史保留，只切零力曲率”，地面/布自接触四组。使用独立Newton实验，不改生产与安装。
- [x] 由Franka原轨迹确定局部夹持顶点与SE(3)边界路径，覆盖抬升、放下、释放。
- [x] 四组采用同一AL力律及连续历史，仅在零力时切换法向曲率；地面/自接触分别开关。
- [x] 核验同状态力及正力H完全相同、零力H差为knnᵀ，初态/边界/释放/缓存有效。
- [x] 全窗口跑完、生成同时间并排视频与原始绝对指标，不以整边或AL整体开关结果替代。

实施细节：`build/newton-franka-curvature/protocol.json`固定源180→600帧、420帧后解除；两指三角面距离≤原1mm检测gap选中IDs[2,3,165,166,167]。点在手掌局部坐标固定，原实际手掌位姿Slerp/线性插值；5点两两距离误差≤5.96e-8m，起点误差0。峰值速度.585752m/s，统一16子步使峰值步位移.305079mm<原DAT幅度界.45mm。此预算显著大于Vertex生产，不用于证明低预算稳定性。

`variant.py`只在独立拷贝的两个H分支中加入零力knnᵀ，力函数、AL更新、摩擦和生命周期源码不改；以同一SolverVBD载入对应SoftAVBD。`check.py`检查历史力非零但当前投影力0、上一轮乘子0但当前重新激活、精确边界0力、仍有历史载荷四类，分别走地面及4顶点自接触装配。当前none与ground通过，其他组随批次核验。原模块SHA256为2d99e058b2ed38fb7501d9c01c5253939c0eff6ec3d07c775703452e01280f8a。

A组完成420帧：边界误差0、释放标志/逆质量恢复正确、VT/EE缓存溢出0，自接触候选峰值2932，地面/自接触末乘子零力计数峰值358/2595。最小自由点z=-.427142mm（原初态最小z=.021811mm，半径.5mm），已有和新增地面穿透均须在最终表中公开，不把“完成运行”说成无穿透。最小三角形面积3.85772e-5m²。后续组仍在运行，尚不下四组结论。

四组同状态oracle均通过，并跨组逐位比较：plane_force/self_force与正力H完全相同；零力差项按组仅knnᵀ。C完成后与A第300帧坐标/膜能/动能完全相同，变化发生后续折叠接触；全程最大对应点差8.44294mm。C释放后动能峰值.48953575mJ（A .43069169mJ），末动能.00177723mJ（A .00323242mJ），不能用末态更安静替代峰值比较。C缓存无溢出，边界误差0，零力自接触计数峰值2847。

A/B共同脱离顶点1289个，以首次gap>1mm测量：B相对A脱离时间中位差0、P95一帧=.008333s、最大孤立差.316667s；不隐藏最大值，也不把首次过阈值等同永久脱离。A最小z出现在185帧（导入初态之后第5帧），B最小z仍为共同初态180帧；此差异属于历史冷启动窗口，不能泛化为长期接触鲁棒性结论。

最终四组均完成420宏步，初态与规定边界逐位一致，释放后原ACTIVE标志和逆质量恢复，边界误差0、缓存溢出0、帧末力和坐标有限，最小三角形面积均>1e-12m²。安装和生产源码未改。报告的是第一次折叠含释放；非完整两次折叠、非动态夹持能力验证。

| 设置 | 第300帧膜能mJ | 释放后峰值动能mJ | 末动能mJ | 相对A全程最大点差mm | 最小自由区域z mm |
|---|---:|---:|---:|---:|---:|
| A 都不保留 | 0.178501 | 0.430692 | 0.003232 | 0.000000 | -0.427142 |
| B 仅地面 | 0.178997 | 0.432344 | 0.003450 | 2.896881 | 0.021811 |
| C 仅自接触 | 0.178501 | 0.489536 | 0.001777 | 8.442937 | -0.427142 |
| D 都保留 | 0.178997 | 0.450604 | 0.001597 | 7.236322 | 0.021811 |

到第300帧A/C坐标逐位相同、B/D逐位相同。第300帧地面开关B-A非边界区域RMS位置差.073178mm、最大.234761mm；C-A为0。主要差别出现在后续布片相遇/重叠阶段，不能用这一试验声称零力曲率造成第300帧的大幅空中差异。保留自接触曲率降低了此窗口末态动能，但释放后峰值没有随之降低，不能简单说更稳或把总动能直接等同异常抖动。

本次每宏步16子步、每子步100VBD；该高预算及改变的物理子步间历史更新频率限制了对生产20×5的外推。接触历史四组都开启，不导入原Vertex乘子。不能由本结果宣布生产Franka抖动或粘滞已解决；原票据保持open。

重现：`prepare.py`确定共同边界；`batch.py`顺序运行四组check与run；`render.py`生成同步四格视频；`summarize.py`生成数值/曲线/网页。所有脚本位于build/newton-franka-curvature，结果页results/newton-franka-curvature/index.html。视频211帧、1280×900、30fps、2倍慢放，ffmpeg整段解码通过；输出180/300/420/600快照供核对。数据中保留startup短暂穿地，不调参抹除。

最终视觉核验：四格第300/600帧均确认布与橙色边界标识正确，600帧全部解除边界，构图与标签无裁切；metrics.png曲线与数据表一致。

### 2026-10-21 Vertex与Newton同预算重测

用户指出16子步×100VBD与生产20×5预算不同，要求我们的求解器同预算测试。之前结果不足以证明VBD不抖而Vertex一定抖。
- [x] 复用完全相同的局部抓取协议、材料、初态与释放；核验动态固定点和释放。
- [x] Vertex按16子步×100outer×5PCG+RF跑四组，历史保留，只切地面/自接触零力曲率。
- [x] 输出同步视频、绝对指标与实际耗时，区分迭代次数和计算预算，不更改生产。
合同：newton-franka-boundary-curvature-experiment.md追加同预算条款；相关plane-contact、local-only-pcg、dual-state-dat-acceptance、vocabulary维持不变。

Vertex实现位于build/vertex-franka-equal-budget：复用Newton protocol.npz，删除模型中的机器人代理/所有权数组，仅保留1681布点的原材料、质量、参考形状与地面。全部自由度先建立BSR行，运行时只改5点ACTIVE标志，释放无需重建。独立TileLang边界核在物理子步前覆写这5点的规定位置/速度/目标，子步后恢复规定速度；其余点从不覆写。沿用原100outer固定预算与5PCG+RF，无outer提前退出。子步前后的正式求解状态、接触历史与图捕捉状态在预热后还原；正式6720子步不清历史。

四组通过替换已有独立both库的material_program（仅地面）与contact_program（仅自接触）组合实现。与当前numeric.py的源码diff仅零力H两个分支；记录所加载kernel SHA，不替换检测、DAT、AL响应/历史或其他算子。使用原生产DAT（dat_graph=False）。禁止将此实验或高预算改为生产默认。

A/B已完成，边界误差0、解除ACTIVE成功、错误标志0。A释放后峰值KE .494225mJ、末KE .003180mJ；B .571442mJ/.002988mJ。Newton对应.430692/.003232和.432344/.003450mJ。两者物理子步和非线性迭代数相同，但算法每轮工作量不同；Vertex同步图执行约257ms/宏步，不是生产帧时间。计时不包含导出与能量后处理，也没有用Newton含读回墙时给性能倍率结论。

四组Vertex全部完成180→600窗口：各6720物理子步、100outer/子步、5PCG+RF/outer；所有记录q/v有限，错误标志0，5点边界误差0，释放ACTIVE恢复正确，最小三角形面积均≥3.84959e-5m²。四组采样非抓取区域最小z均为初态.021811mm，没有记录到几何地面穿透。A/C到第300帧逐位相同。`check.py none/ground/self/both`全部通过：独立plane法向Gram、自接触JᵀKJ、RHS不变、正力重新激活、对称性检查。

| 零力曲率 | Vertex释放后峰KE mJ | Newton释放后峰KE mJ | Vertex末KE mJ | Newton末KE mJ | Vertex同步图执行ms/宏步 |
|---|---:|---:|---:|---:|---:|
| A 都不保留 | .494225 | .430692 | .003180 | .003232 | 257.003 |
| B 仅地面 | .571442 | .432344 | .002988 | .003450 | 257.307 |
| C 仅自接触 | .536961 | .489536 | .002858 | .001777 | 254.859 |
| D 都保留 | .482008 | .450604 | .002891 | .001597 | 252.349 |

能量口径统一：0–240相对帧排除规定点、241–420计全部点；释放后峰仅原421–600帧。A初次输出KE曾计入受控点，已在统计阶段统一重算，释放后数值不受影响。A第300帧相对Newton点位RMS差.945mm、最大3.054mm；末态RMS4.984mm、最大11.020mm，不能称轨迹完全相同。高预算下末态能量都很小，A/B与Newton接近，C/D仍高于Newton；四组释放峰值均高于Newton，差约7%–32%。这不支持此前根据不同预算做“VBD不抖而Vertex一定抖”的排他性归因，也不是原低预算完整两次折叠问题已修复的证据。物理子步数和outer预算同时大幅增大，未分离两者贡献。

同步图耗时包含16次主机图启动及同步，排除诊断/导出/编译；不同算法每轮工作不等，不能把100outer×5PCG和100VBD等同同一FLOP或时间预算。Newton历史含读回墙时未用于性能倍数比较。生产代码未改，未提交，原抖动票据仍open。


四组同步视频已生成于results/vertex-newton-equal-budget/index.html，每组211帧、1280×450、30fps、2倍慢放；ffmpeg全段解码均通过。第300/480/600帧构图和标签核验通过，左右同一视角、同一边界时刻。用户追加Newton低预算测试，继续在独立目录执行。

### 2026-10-21 Newton低预算复测

用户要求“再跑newton低预算，看是否复刻剧烈波动”。
- [x] 相同局部抓取协议，四组1子步×20VBD，保留历史与原DAT幅度界。
- [x] A额外1×100与16×20，分离物理步长和迭代预算；记录边界运动与自由点幅度截断。
- [x] 完整视频/能量/几何有效性对照，报告是否复刻及限制，不改生产。

低预算结果（不调参修饰）：
- A 1×20重复两次分别原394/342帧出现非有限坐标，完整诊断取第二次，第一份失败原始轨迹保存在first-attempt-failure.npz。最后有限前峰膜能81,844.814mJ，最小z=-11.069mm。
- B仅地面1×20运行至600帧但峰膜能92,982.481mJ、最小z=-37.847mm，是严重物理失败，不能称通过。
- C仅自接触1×20在363帧非有限；D都保留1×20在378帧非有限，峰膜能分别92,341.149/92,536.818mJ。
- A 1×100在338帧非有限，峰膜能79,977.567mJ、最小z=-13.442mm；增加迭代不解决单子步异常。
- A 16×20完成420宏步，峰膜能1.092413mJ（初态），释放峰KE .296242mJ、末KE .002584mJ，初态后的短暂最小z=-.415683mm。原16×100释放峰KE .430692mJ、末KE .003232mJ；小步20VBD的折叠形态与100VBD接近，未出现单步测试的异常拉伸/失效。

诊断：单子步规定点峰位移4.881129mm，16子步为.305079mm；原单次DAT位移幅度界.45mm。单步20每宏步自由点幅度截断峰计数约35,315–35,321（重复迭代计数，非独立接触数）；单步100峰175,118。16×20对应753。该统计只在原幅度clamp核内附加整数计数/峰值，不改d或输出公式；源AL/曲率模块SHA与高预算相应组完全一致，所有有限前缀的规定点坐标与原宏步路径逐位相同，边界误差0、缓存溢出0。小步速度按相同差分，大步速度按大步差分；原初态速度相同。

不将此结果称为复刻同形态的空中波动。图像明确表现为大部分布不能随5点抬起、局部面片异常拉长，继而穿地/非有限；即使动能很小，受控点仍可积累巨大膜能。单步下增加迭代无效而16×20恢复，说明物理步长及其连带影响是本试验关键，仍未隔离DAT位移界与每秒历史衰减/更新次数等因素，不能独断归因唯一机制，更不能把此case当作VBD天然不稳的证明。

视频results/newton-franka-low-budget/index.html：主视频预算2×2，附四曲率1×20；各211帧、1280×900、30fps、2倍慢放。失败后冻结最后有限帧并显示红色NONFINITE和真实失败帧，不展示伪造后续运动。300/600帧视觉核验及ffmpeg两段整段解码均通过。CPU诊断渲染器用于加快视频输出（不在物理运行路径）；与原render_depth第180帧逐像素相同。Numba因环境版本不兼容未使用，替换为独立CPU raster.cpp，无任何生产源文件改动。

高预算对照与此低预算实验均完成；原生产完整两次折叠的抖动、粘滞原因票据仍open。没有做生产修复或改变默认参数，未提交。

补充核验：check_cap.py在随机、零位移、超过上限及固定/自由点混合输入上，将诊断版与高预算使用的原幅度clamp逐位比较；输出位置与截断位移完全一致，自由点计数正确。统计未改变clamp数值公式。

### 2026-10-21 Newton 5×20追加

用户要求“试试5x20”。
- [x] 按原SE(3)路径重采样5子步并核对宏步边界逐位一致。
- [x] 四组均跑5子步×20VBD，保留历史/原DAT幅度界，核验全程状态、截断、波动与几何。
- [x] 视频与1×20/16×20对照，更新已有结果页。

5×20四组全部完成180→600，宏步目标坐标与原protocol逐位相同，边界误差0、释放正确、没有非有限坐标或缓存溢出。原AL与曲率源SHA对应四组完全一致。最大规定单子步位移.976231mm，原单次幅度界仍.45mm；自由点反复触及幅度界，A峰4922次/宏步（重复迭代计数，不是接触数量）。

| 零力曲率 | 峰膜能mJ | 末膜能mJ | 释放峰KE mJ | 最小非抓取区域z mm |
|---|---:|---:|---:|---:|
| A 都关 | 111.398 | 3.30758 | .131179 | -.081366 |
| B 仅地面 | 101.191 | 1.66303 | .094775 | .021811 |
| C 仅自接触 | 137.614 | 1.59198 | .109820 | -.081366 |
| D 都开 | 144.589 | 3.51117 | .097139 | .021811 |

对照16×20 A峰膜能1.092413mJ（初态），第300帧约.182mJ；5×20 A在327帧达到111.398mJ，第300帧20.950mJ。300帧四组均有明显局部皱折/异常拉伸，与16子步平滑折叠形态不同；不能把无NaN或较低末动能当作物理正确，也不能将所有这些异常径直等同旧生产的整体空中波动。检测gap、材料、原幅度界、历史都未调整。

已有页面results/newton-franka-low-budget/index.html已追加5×20四格视频five.mp4和A的1×20/5×20/16×20/16×100预算视频five-budget.mp4。两段均211帧、1280×900、30fps、2倍慢放，ffmpeg全段解码通过，第300帧四格核验通过。源protocol元数据与实际重采样参数分开存储，避免报告里沿用原16子步标记。生产与Newton安装未改，未提交。
### 2026-10-21 关闭零力曲率时的地面释放＋线搜索

用户要求“给我看一下这种线搜索是否可以消掉无零力导数的地面粘滞”。
沿用数学算法技能和独立contact-branch-search-experiment合同，不改生产。
纠正此前措辞：用户关注的是受阻拉伸后悬空布的波动；地面滞留统计或全局动能
不能替代这一现象，既有5×20膜能升高也没有独立证明具体粘滞来源。

- [x] 完成相同五点边界抬起的完整步／搜索／半步三组，零力曲率关、历史开。
- [x] 核验边界、有限值、错误状态和搜索模型；报告地面释放、拉伸和空中运动。
- [x] 生成同步完整视频并据实回答是否消除，不以安静或无NaN冒充物理正确。

实现全部在build/vertex-ground-linesearch：复用先前BC驱动，仅将轨迹和dt改为
1物理子步；复用原搜索GPU核，未改变力、H、历史、材料和DAT。原五点宏步
坐标逐位相同，三组初态及规定位置逐位相同，420帧后恢复ACTIVE。
完整180–600帧q/v有限、错误标志0、边界误差0，无初态以外更低的地面点。
搜索8点积分独立oracle最大误差3.65459e-8J、力误差3.72529e-9N通过。
搜索有/无审计的全部positions/velocities/counts/能量逐位相同，排除审计干预。

| 180–420夹持窗口 | 完整步 | 搜索 | 固定半步 |
|---|---:|---:|---:|
| 峰膜能mJ | 1.711086 | 1.301268 | 1.993719 |
| 悬空面片峰膜能mJ | 1.445193 | 1.094801 | 1.500237 |
| 99%主伸长的时间峰值 | 1.032311 | 1.028114 | 1.044382 |
| 悬空相对竖直速度RMS峰值m/s | .183316 | .154557 | .168821 |
| 300帧近地非夹持点数 | 852 | 857 | 879 |
| 300帧非夹持平均高度mm | 37.848850 | 37.730691 | 37.221028 |

悬空面片三点均z>2mm，近地非夹持点z<=1mm；均为离线诊断阈值。相对速度
减去当帧悬空非夹持区域质量加权平均竖直速度，不直接等同异常抖动。
搜索的峰悬空膜能降低24.25%，但近地数量/高度曲线几乎重合，300帧膜能
反而.281815→.304147mJ；不能宣布消除了地面粘滞或异常伸长。固定半步
虽然降低部分速度峰值，却提高膜能和残留应变，显示安静不等于改善。
本边界场景未复刻Newton5×20上百mJ的严重拉伸，不能用它证明那一现象已修复。

搜索8400outer选择full4857、half2988、quarter542、eighth13，没有零步。
全部起点力匹配诊断0。但原353帧outer0实际anchor相对旧anchor的冻结局部
评价增加.002249096J（唯一超过1e-9J的案例）；trial搜索未提供anchor下降保证，
不得晋升生产。原接触跨分支/双状态票仍open。

无审计同步图墙时：完整步5.0669、搜索12.1774、半步5.0758ms/宏步，排除
导出/诊断/编译；仅是单次各自演化轨迹的端到端墙时，不是Nsight纯GPU或
固定状态微基准，不混用此前14.63/28.74ms机器人释放窗口。
曾在第一次实验启动时遇到延迟导入TileLang重复注册TVM函数；将编译器模块
导入移至runtime初始化前后正常运行，失败启动未产生轨迹、未改环境。

交付results/vertex-ground-linesearch/index.html及comparison.mp4（完整180–600、
211帧30fps、2倍慢放）和lifting-slow.mp4（220–380、161帧、4倍慢放）。
固定同相机三列，左完整步、中搜索、右半步。全视频ffmpeg解码通过；
300帧图和完整诊断曲线已查看。脚本py_compile通过。生产代码未修改。
命令：run.py plain；run.py search --audit；run.py half；保存search-audit后
run.py search核对逐位；publish.py；原check.py 8。原始报告/统计/轨迹均保存。
### 2026-10-21 统一布料/G1线搜索并加速

用户要求合并两版并做到差不多一样快。采用独立
trial-linesearch-unified-experiment合同，保持默认关闭。

- [x] 消除软体第二次BSR遍历，核验残差复用误差。
- [x] 复用接触沿线系数、降低候选求积成本，统一调用与接受判据。
- [x] 布料抬起/释放及G1原场景回归，保留所有未通过现象。
- [x] 同口径搜索微基准/完整帧计时及资源报告，对照原G1成本。


接入：`model/trial_search.py::TrialLineSearch` 为唯一运行入口，开关改为
`solver_options=dict(linesearch=True)`，默认仍关闭；PCG之后、trial发布之前调用。
刚体沿用已验证的有限旋转/关节/接触做功，软体用并行评价＋归约缩放两个核；
共用有限值/下降/误差容限接受宏。布料仍从9个步长选最低模型值，G1仍回溯，
不为省时间把两者强行变成同一种候选顺序。所有物理历史只读，接受后仅缩放一次。

最终保留的软体加速：
1. `Ad=b-r` 复用实际RF/PCG残差，取消额外BSR遍历；真实密集释放帧20轮独立
   FP64 BSR核对最大二次项误差1.440217e-7J、最大相对误差5.205217e-8。
2. 每接触一次准备沿线标量系数；全段确实仿射且与已装配Gram一致的修正为零，
   不再评价。零力接触仍根据整个候选路径判断是否重新激活，没有用上一轮零力屏蔽。
3. 非线性项在block内压紧、共享26项系数，半warp并行9个候选；没有全局队列、
   新的CPU工作、cooperative grid同步或候选重装配。每接触展开只在shared中复用。
4. 法向、阻尼、黏着做功分段解析；Coulomb滑动用平方根二次式原函数，取消软体
   Gauss采样及quadrature缓冲。数学见统一搜索合同。FP32局部＋FP64最终归约。

验收：
- `tests/performance/check_trial_linesearch_work.py`：512组斜法向、跨分支、近零位移
  到较大位移，独立FP64力积分，最大误差7.450581e-9J；单接触修正量argmin有50组
  不同，其参考候选差最大3.726143e-9J，不能把几乎零的修正项argmin当整个模型步长。
- `check_trial_linesearch.py`：实际RF/PCG残差、历史/anchor/trial不变、仅缩放一次、
  无运行时编译器、GPU graph快照恢复均通过；另核验无平面软体运行。
- `tests/robot/check_rigid_linesearch.py`：原真实RHS功积分、历史冻结、控制输入拒绝、
  单次缩放和graph恢复通过。
- 纯软体BC抬起180–600，最终native解析版位置/速度与旧8点搜索逐位相同；
  第二次释放1157–1260位置也逐位相同；零力曲率保持关闭，未改变AL历史/材料/DAT。
  独立GPU支撑审计覆盖释放2060轮，无任何接触涉及刚体顶点。该审计仅实验，未接入生产。
- G1 50ms×100帧：最大速度3.315881729m/s、trial关节gap5.756293mm、anchor gap
  1.076276e-7m、min_z0.132102mm；pose与旧integrated-long逐位相同。
  20ms×250帧：3.650327444m/s、trial gap0.778573mm、anchor1.130283e-7m、
  min_z−1.651408mm；均完成且无拒绝。没有把原有穿透/关节trial误差说成已消除。

最终性能（RTX4060 Laptop，自动频率；运行图内驻留数据；微基准和整步分开）：

| 项 | 旧 | 最终 |
|---|---:|---:|
| 同一9522行冻结输入，完整搜索，交替warm图中位 | 769.91us | 27.06us |
| 新搜索评价／选择缩放，独立图中位 | — | 23.80／3.88us |
| G1当前冻结输入完整搜索，独立warm图中位 | — | 10.20us |
| BC抬起180–600每宏步，20outer×5PCG | 12.177ms | 5.520ms |

布料搜索约快28.4倍；仍是当前G1样本的约2.65倍，未宣称打平。
整步旧/新为相同物理轨迹的不同时间运行，受自动频率影响；主要速度结论使用
同进程交替固定输入，详见 `build/trial-linesearch-fast/paired.json`。
Nsight节点模式（analytic-nodes.sqlite）：最终评价核5401次平均24.700us，114regs、
128threads/CTA、156CTA、13328B shared、0报告localMemory；选择核3.487us、40regs、
320threads、96B shared、0local。软件中间量旧26208B→12480B；这是缓冲规模，
本次没有测L2计数器，不将其等同于实测L2流量下降。G1的14us是旧全程均值，
本次10.20us是单个冻结输入，不能把两者当同输入加速比。

失败/未保留：
- “完整步只要下降即接受”虽使BC约5.53ms，但原二次释放KE峰值0.114801mJ，
  远高于原搜索0.010631mJ；已移出生产候选。
- 4点摩擦积分在随机斜法向样本最大4.728208e-7J，未通过1e-7J误差门；8点降至
  1.63e-9J但密集搜索约42us；最终以解析积分同时降低误差和成本。
- 固定区间循环改提前退出没有可确认收益，未保留；早期无共享压紧的解析版慢，
  不能据此否定压紧/复用后的版本。
- G1 `nsys --cuda-graph-trace=node`十轮重置计时第十轮一次非法访存，该轮数据无效。
  无插桩相同十轮全部通过，单次50ms/20ms轨迹、单核warm微基准和独立oracle均通过；
  未证明是profiler还是既有graph重置问题，不隐瞒也不据此宣布生产故障已解决。

范围边界：生产支持纯软体与原G1独立范围，仍拒绝动态刚柔耦合搜索；完整Franka
抓取没有因这个改动默认启用线搜索。统一入口不等于把两侧独立缩放拼成耦合接受。
保留该边界是尚无耦合验收，不是隐藏忽略刚体项。未改生产默认、未提交。
所有当前源码/测试ruff通过，AOT对应三个核构建完成；既有其他脏改动未回退。

### 2026-10-21 全程timing：第一次稀疏与第二次密集

用户要求完整Franka两折，不再以BC抬起/第二次释放窗口代替。
- [x] 同20outer×5PCG、dt1/120、零力曲率关闭、固定已验证运动输入，测完整1260帧及第一次/第二次分段。
- [x] 单列新搜索全程可用性，不把未启用搜索或不支持的刚柔混合结果标作新搜索全程性能。
- [x] 核验全程输出与既有基准、接触行数和刚柔支撑范围；计时与诊断分别运行。
当前请求是测量，不授权更改接触、搜索算法或合同范围。读取统一搜索合同；现有入口显式拒绝带刚体的软体场景，因此完整新搜索成绩目前缺失，需在报告中明示。

实测：`build/franka-full-linesearch-timing/run.py`，1次完整warmup、3次完整测量，
每20物理帧一次graph replay+同步墙钟计时；不计编译、初始化、规划、录像、导出。
固定回放run-none在frame600基于实际布状态生成的运动目标；未关闭AL历史，仅关闭
软体/刚体零力曲率；未启用线搜索。三轮全程8.222/8.230/8.468ms/帧。

| 阶段 | 帧范围 | ms/物理帧 | mesh接触行数/outer均值 | mesh行数峰值 |
| --- | --- | --- | --- | --- |
| 第一次靠近 | 1–180 | 4.248 | 19 | 49 |
| 第一次夹取折叠 | 181–420 | 6.935 | 1066 | 4317 |
| 第一次释放 | 421–600 | 7.100 | 4743 | 5018 |
| 第二次靠近 | 601–780 | 7.285 | 4822 | 5162 |
| 第二次夹取折叠 | 781–1080 | 9.678 | 5077 | 9875 |
| 第二次释放 | 1081–1260 | 14.136 | 8334 | 9981 |
| 第一次整体 | 1–600 | 6.178 | 1855 | 5018 |
| 第二次整体 | 601–1260 | 10.241 | 5896 | 9981 |
| 全程 | 1–1260 | 8.307 | 3972 | 9981 |

最高20帧区间平均15.707ms/帧，不是单帧峰值。接触统计用独立GPU审计记录
1260×20次finish_outer之前的发布mesh行数，不含独立解析地面接触；帧结束后
`publish_contact_count`会发布地面数量，因此timing.json里的rows_sample字段不能
当作mesh密度。审计轨迹与run-none/trajectory.npz全部位置逐位一致、误差0，
状态1260帧完成/error0。760帧存在动态刚柔支撑（第一次361帧，第二次399帧），
不能把纯软体搜索直接标作全程支持。

结果：`results/franka-full-timing/summary.json`、`timing.png`；原始timing/audit证据
在build/franka-full-linesearch-timing。此次未修改生产算法。
- [ ] 完整动态刚柔耦合线搜索的全程timing：仍缺失，现有入口拒绝该场景。
  之前5.52ms为BC抬布420帧，不是完整Franka两折，不能作为本表线搜索开启对照。

用户追问旧版对比：已核验历史完整1260帧GPU graph原始计时
`build/g1-performance/accepted-franka.timing.json`为10347.4208745/1260=
8.212239ms/帧，随后`build/pcg-balance/accepted.timing.json`为
10166.6017485/1260=8.068732ms/帧。历史仅保存这两轮全程聚合，未包含本轮
1–600/601–1260分段；不能拿frame30/300单帧重放代替对应分段。当前8.306690
与上述历史来自不同轨迹/曲率状态及不同时段计时，不作为线搜索开销或严格性能
退化证据。新搜索全程仍未接通，不能声称已获得旧搜索/新搜索完整两折对照。

### 2026-10-21 继续寻找旧版分段计时

用户要求“找”，延续全程新旧对比证据收集，不改变生产算法。
- [x] 检查旧快版原始Nsight与日志，区分冻结单帧和完整运行。
- [x] 找到旧8.212239ms对应的源码/产物：build/pcg-balance/before，manifest
  SHA256 2d17f5754b6c886d5f82e3d0f4052bedd80cab4d39fe50c1de1487928f0f8595
  与build/g1-performance/accepted-franka/input.json完全一致。
- [x] 隔离旧版补测1–600/601–1260及六段细节，使用与当前相同计时粒度。
- [x] 独立带记录重放与旧accepted-franka轨迹核验，明确输入/曲率与当前差别。
历史accepted/accepted-franka均recording=true；本轮当前无记录，故原8.07/8.21
还有记录开销差异。旧全程graph trace只有两条总计时，不能恢复分段；更早全程
node trace发生非法访存、无有效kernel完成记录，不能拿失败trace推算分段。

隔离补测脚本`build/franka-full-linesearch-timing/old_full.py`完成：同为无录像、
完整warmup一次、三次1260帧、每20帧graph replay+同步墙钟。旧产物及源码不变；
snapshot缺pcg_artifacts运行时支持库，从source-cleanup/before-native加载归档支持库，
TVM运行库清单与旧归档相同。初次两个启动因归档路径缺失失败，不计入样本。
old-timing.json保存189个区间样本，old-verify.json保存独立录像回归。

| 范围 | 旧版本次补测 ms/帧 | 当前无搜索 ms/帧 |
| --- | --- | --- |
| 1–180 | 4.535 | 4.248 |
| 181–420 | 7.299 | 6.935 |
| 421–600 | 8.296 | 7.100 |
| 601–780 | 8.596 | 7.285 |
| 781–1080 | 11.198 | 9.678 |
| 1081–1260 | 12.942 | 14.136 |
| 第一次1–600 | 6.769 | 6.178 |
| 第二次601–1260 | 10.964 | 10.241 |
| 全程 | 8.966 | 8.307 |

旧补测三轮9.214/8.814/8.871ms。独立旧版重放positions、poses、controls、
joint_states、joint_errors、body_contacts、plane_load与旧accepted-franka逐位一致；
body_loads/body_forces诊断最大差7.6294e-6/3.8147e-6，最初要求全部诊断也逐位
相同的断言失败，不能隐瞒。物理轨迹完全一致，另将脚本验收范围明确为物理数组，
保留全部诊断原始差异。没有因此修改生产或物理容差。

两组均无搜索；旧版用旧固定目标、旧响应设置，当前用run-none在600帧基于状态
重规划的目标、软刚零力曲率均关，因而属于两条实际轨迹的全程成本，不是同输入
算子加速对照。历史8.21与本次8.97还涉及测量时段、记录方式与计时方法，不将其
差额归因于旧代码变化。第二次释放当前14.136相对旧12.942慢9.2%，必须报告。
结果`results/franka-full-timing/old-comparison.json`及old-comparison.png。
完整新搜索的动态刚柔耦合仍未接通，这项缺失没有由旧版补测解决。

### 2026-10-21 密集释放有效串行工作审计

用户要求：查密集释放有效串行计算量是否过大，并讲清实际算法。
- [ ] 梳理当前完整帧实际执行的PCG、接触历史、DAT及线搜索开关；区分算法依赖与GPU任务串行。
- [ ] 对旧版/当前版密集释放代表帧及当前稀疏帧分项计时，核验轨迹，定位增加的工作。
- [ ] 检查慢核的串行循环、任务分配、同步与工作量，基于证据解释原因及尚未确定部分。
- [ ] 用简明流程和数字报告；不将未启用的线搜索/IPM当作此次耗时来源。
本轮只诊断，不修改生产算法。合同参考local-only-pcg、pcg、dual-state-dat-acceptance、
contact-storage及vocabulary；数学参考按实际执行组件核对。

### 2026-10-21 统一生产接入与验收

用户要求确认并落实线搜索、新DAT（多刚体IPM和单体/FEM图接受）：
- [ ] 接入生产路径速度足够快，与之前测试结论逐项核对，完整Franka/G1实测。
- [x] 接入后避免重复运算，尽量复用原装配、残差和几何数据。
- [x] 架构清晰，避免强耦合跳线，便于维护。

当前核查：三个组件均有原生AOT入口但默认关闭；软体线搜索拒绝刚体，G1
搜索/IPM仅支持浮动revolute树及primitive-plane；图DAT尚有全程39.5%性能
退化证据。因此不能把“原生可选”称作“全场景默认且达速”。新授权允许生产
接入优化；在相应合同先定义范围、状态所有权和失败行为，再实施及验证。
原有图内无主机计算、dual-state、不独立缩放耦合两侧等约束保持。
参考trial-linesearch-unified-experiment、joint-dat-acceptance、dual-state-dat-acceptance、
dat-affine-bound-experiment及对应数学文档。此前密集释放审计继续保留。

用户追加：允许多刚体改用同类快速LP。保留关节兼容性和原DAT几何验收为
必要条件；不把独立body截断冒充关节兼容投影。当前IPM的有限旋转路径具有
二次保守包络，需审查能否得到不破坏性质的线性内近似、及其稀疏图结构。
- [ ] 核查LP替代的数学范围、可行域损失和GPU成本；符合条件才替换IPM。

密集释放审计补充：180帧完整1081–1260 Nsight node trace均成功，不能用
frame1200代替整个窗口。当前/旧核总时间分别：EE查询2.42990/1.44642ms每帧；
DAT第二遍1.50712/.54466ms；PCG1.04340/1.16578ms；BSR2.50430/2.74316ms。
所以此前单帧DAT约.87/.88ms不代表释放全段，窗口内DAT串行工作也显著增加。
这些是instrumented kernel sum，不等同全帧wall。脚本profile.py原状态重放匹配。
63次EE输入的独立CPU遍历复现全部GPU叶候选数量，current300/old1200/current1200
累计node visits为1244632/2757838/3668742，warp循环次数62520/164928/235997。
新旧1200候选仅152484→158319(+3.8%)，节点访问+33.0%、warp循环+43.1%。
此为路径遍历工作计数，并非硬件L2测量。逐lane串行依赖及warp分歧确实重要；
不能将接触行数量当BVH工作量。证据build/franka-dense-serial。

生产接入进展：新增混合局部模型搜索，沿已有相对Jacobian取Jd，同一alpha缩放
PCG刚柔全部自由度。整体二次项复用b-r，body plane tangent复用既有装配，
不进行第二次矩阵作用、检测或候选装配。纯软体/G1原定义保留。混合仍为
冻结局部模型下降，不宣称有限SE3真实能量下降。零力刚体Gram从实际body方向
扣除，不能把软体零力门槛误用于整个接触。

测试：check_trial_linesearch.py、check_rigid_linesearch.py、新增
check_mixed_linesearch.py通过。混合测试包含网格/primitive、共同缩放、历史不变、
实际BSR残差恒等式及独立24组接触积分（最大误差5.10942e-9J）；无编译器运行。
完整Franka新图DAT+搜索1260帧成功，在600帧使用真实状态重规划第二折，
1000帧两指载荷2.086/1.632N、布顶0.147707m；视觉验收尚待完成。
新图几何特化删除旧Next原子更新，保留同样活动判定和系数；完整1260帧
优化前后位置逐位相同（最大差0）。graph合同两world/失败锁存测试通过。
G1联合20ms/250帧及50ms/100帧成功，anchor关节误差最大1.13028e-7/1.07628e-7m，
trial误差0.000779/0.005756m，最低物理点-1.6514/+0.1321mm，峰值速度3.650/3.316m/s。
带录像全程2.473/2.549ms；不当作无录像配对成绩。IPM仍每帧2次、物理20outer/5PCG。

LP替代第一步：11个历史困难快照，把原二次几何界替换为box上线性内界并保留
FK方向，可形成普通LP（每行最多12个controls）；进一步变为两变量图LP时，
所测截断比例总和为完整LP的16.6%–98.1%。这是该内近似损失，不是所有LP都
做不到；未采用为IPM替代，未把无量纲比例总和等同物理能量或速度。


本轮验收结论（性能目标仍开）：原生接口已支持混合Franka的搜索+图DAT，
G1支持原有限旋转搜索+关节IPM，但全局默认仍关闭，不宣称通用多刚体/多world
已支持。混合Franka的图接受不强制关节兼容；关节IPM仍只支持其既定primitive-plane
树范围，不能将两者混为一个通用刚柔关节投影。相关接口、数学评价与状态所有权
见trial-linesearch-unified-experiment及joint-dat-acceptance。

完整1260帧、20outer/5PCG/RF、无录像、相同目标序列、一轮全程预热+三轮测量：
| 模式 | 首折 ms/帧 | 二折 ms/帧 | 密集释放 ms/帧 | 全程 ms/帧 |
| --- | --- | --- | --- | --- |
| 旧DAT，无搜索 | 6.600 | 9.603 | 12.661 | 8.173 |
| 旧DAT，加搜索 | 6.634 | 9.737 | 11.935 | 8.259 |
| 新图DAT，加搜索 | 7.096 | 11.097 | 13.927 | 9.192 |

原图DAT+搜索9.553ms，遍历复用后9.192ms，轨迹1260帧逐位相同。相对旧DAT
无搜索8.173ms仍高12.46%，故不能称全部速度打平。不同接受/搜索模式会改变
物理轨迹，上表不是隔离开关成本，旧对照三次全程存在约0.67ms极差。
完整结果results/production-acceptance/timing.json，原始数据build/production-acceptance。

固定输入微基准：Franka1200帧末9824接触行，mixed terms13.949us + finish4.628us
=18.577us/outer；G1有限旋转搜索10.414us/outer。寄存器124/40/94，shared
13328/96/10016字节，未报告local spill；未量硬件L2，不宣称流量具体减少比例。
新图DAT真实预测阶段7201活动候选（不等同接触行），2次策略，旧/新相同输入
交替12轮、每轮100次GPU图，median971.971/924.622us，输出/状态逐位一致。
这一接受核单block遍历大量行，仍是明确性能限制。最初取帧末输入ActiveCount=0，
不能代表密集输入；修正为捕获实际帧内最大活动队列后才作上述密集结论。

G1无录像、各一轮预热三轮全程：20ms/250帧IPM无搜索1.700ms/帧，加搜索
1.938ms/帧；50ms/100帧加搜索2.173ms/帧。50ms无搜索在第63帧error32，
没有有效全程速度，保留失败，未放宽验收。IPM接受频率依旧每帧2次，不能将
该成绩声称为每outer都求解或单次IPM达到100us。

最终check_dat_graph_contract、check_mixed_linesearch、check_trial_linesearch、
check_rigid_linesearch通过；生产core独立LP对照261例通过，最大差5.55e-17，
最高7次策略；ruff及git diff --check通过。Franka300/1000/1260静帧与旧成功
轨迹同视角核对，二次抓取/释放存在；未进行全视频时间域抖动验收，不将静帧
当作消除所有抖动的证明。LP内近似可行域损失过大，未纳入生产，完整一般LP的
GPU速度与物理回归尚未实现/证明。


### 2026-10-21 原始二变量半平面的统一解法设计

用户要求“一个优美的解法”，本轮解释设计，不修改生产数学或实现。
- [x] 区分图LP最大元素与原始混合符号半平面的目标最优性。
- [x] 提出统一保留原约束、无预分配闭合预算的GPU并行求解形式。
- [ ] 如后续实施，核验原行可行性、目标差距、迭代/同步/流量成本及全程速度。

候选为原LP max w^T alpha, A alpha <= b, 0<=alpha<=u；w必须显式固定，
不能把无量纲接受比例总和冒充最小能量损失。每行至多两项，保持原半平面
（仍是既定几何证书，不等于精确碰撞集合）。PDHG对应接触侧非负dual更新、
owner侧带盒界primal更新和外推；允许对角预条件，但步长须满足谱范数条件，
不可将未经证明的全步并行Jacobi称作收敛算法。无稠密分解或法向矩阵，仍有
对偶存储、端点归约以及每轮kernel依赖/流量。理论收敛不等于少量迭代内
严格可行或更快；必须沿用原行终检及失败停止，不能以收敛残差代替DAT安全。
参考Google Research PDLP论文页面及OR-Tools PDLP数学说明，未实施、未计时：
https://research.google/pubs/practical-large-scale-linear-programming-using-primal-dual-hybrid-gradient/
https://developers.google.com/optimization/lp/pdlp_math?hl=en

### 2026-10-21 PDHG速度准入实验

用户：速度够快就接受。授权隔离GPU实现/测试，先验证速度及原半平面可行性；
未获证据前不替换生产。合同dat-pdhg-experiment；原几何math保持不变。
- [x] 捕获真实Franka稀疏/密集DAT输入，原始半平面与独立LP核验。
- [x] 实现GPU PDHG，量含预处理/验收的速度、原行违反量及目标差距。
- [x] 对照现图DAT，明确是否达到可替换条件；达不到不接入。


隔离实现tests/motosim/dat_pdhg_gpu.py；测试check_dat_pdhg.py。
包含GPU节点初始化、直接解码现有DAT原始行/归一化/列和、接触dual并行、
owner primal并行、原始FP64半平面证书，不调用CPU求解、不发布物理状态。
每轮两个kernel，全局float原子累加端点贡献，无矩阵分解及新邻接索引。
图内固定迭代预算；CPU仅捕获输入、独立SciPy oracle及离线诊断。

捕获300帧1039候选/4156行、1200帧7201候选/28804行，以及1200帧后期
4候选/16行；1989个owner变量（含未参与约束的常量贡献）。初次连续捕获时，
_eager frame未推进DeviceRun计数，导致后续帧偏移，已改为每个目标帧独立新建
完整回放后重新捕获；最终1200输入及graph输出与此前paired输入一致。

原始行CPU独立解码与GPU证书一致；归一化系数最大误差2.97925e-8；真实密集
输入16轮与独立NumPy逐步PDHG最大接受比例差3.94566e-7。三个小LP包含双闭合
预算竞争、零预算相等环及混合符号约束，逐步差<=7.11e-8，4096轮目标差
<=1.56e-7；这只是实现/近似收敛验收，不视为严格可行，部分仍有6.43e-8违反。

rho测试0.1/1/3/10/30/100/300，预算16/32/64/128/256/1024（非全笛卡尔积）；
真实密集没有一种通过全部原行。rho增大可较早压低部分违反，但更保守，
例如rho300/32轮接受比例总和低于原LP最优22.18，仍有4行违反。

最终固定rho10、20次预热、7组每组10次图重放，含每次GPU初始化/行预处理及
原行证书，编译/CPU oracle不计时。单次DAT接受，不是每物理帧：
| 密集输入方案 | us/接受 | 最大原行违反 m | 违反行数 | 最优目标减当前目标 |
| --- | --- | --- | --- | --- |
| 现图方法 | 1144.814 | 0 | 0 | 8.674439 |
| PDHG16 | 147.228 | 2.396309e-5 | 72 | 11.600946 |
| PDHG64 | 423.161 | 9.772445e-6 | 183 | 2.799118 |
| PDHG1024 | 6499.981 | 2.045666e-7 | 246 | -0.000620 |
负目标差是不可行点的假性更优，不能称优于最优解。违反值是归一化法向的缓存
半平面残差，不是测得实际穿透深度。此次现图计时较前次924.622us不同，输入
输出一致，轮次/频率不同，不声称源代码退化。初次短预热PDHG16为125–351us，
故使用最终批量重复中位数，保留全部原始日志而非择最小值。

稀疏300帧plane caps本身已是原LP最优：图106.859us、PDHG16为102.228us，
两者均可行；这是无需迭代的简单输入，不能据此证明难例速度。后期16行同理。

结论：本次基础预条件PDHG实验未达到可替换条件，不接生产，不放宽终检、不
全局收缩或返回零冒充成功。每轮GPU工作本身可并行，但双kernel同步/端点原子
归约会随迭代数线性增加；更主要的准入障碍是接近最优并不等于严格可行。
未声称所有PDHG增强算法不可能成功，也未实现/计入未来feasibility polishing。
原图LP保守性及速度优化总任务仍未关闭。本轮ruff、独立数学测试通过。
证据build/dat-pdhg/{final,tuning,results}.json及日志，final.json为复核计时。


2026-10-21用户追问图方法统一处理两闭合的能力与效率数据。本轮只核验：
同一1200帧28804条二变量行，按同owner合并后，1876条双闭合、26039条单闭合、
889条无闭合或填充。原LP SciPy目标1941.001059338；施加现有双闭合均分cap后
同一SciPy目标1932.326628923；GPU图1932.326620132。图求解数值损失8.79e-6，
预分配可行域损失8.674430415。CPU oracle原行最小slack均约-1.08e-19，
不称严格实数精确证书。图表示仍可容纳原TVPI，但现有单调最大元素/非负增益
策略求解不直接适用于负增益边；尚无完整TVPI图求解器实现与速度数据，不能
把PDHG测量冒充统一图算法更慢的证据。数据build/dat-pdhg/domain-comparison.json。

### 2026-10-21 统一原半平面图算法
用户明确拒绝两闭合预分配的特殊规则，要求继续想办法。
- [x] 检查不缩小最优可达域的精确预处理及图分块，量真实规模。
- [x] 统一符号原约束求解参考设计/原型，与完整LP最优及原行残差核对；GPU发布证书仍未完成。
- [ ] 测量GPU速度；未验证前保持生产实现不变，不以改名掩盖特殊分配。
参考dat-tvpi-experiment、原图math、PDHG实验记录。检索到TVPI与负增益
广义流的对偶联系，但未把文献渐近复杂度当作GPU速度证据。


本轮统一算法：原TVPI的基图消元 + 对偶可行单纯形换基。初始上界基，
所有半平面同一符号规则，未使用两闭合预算分配。连接变量的基图为带一个
单变量根的树或带树枝的单环；独立GraphFactor实现原方程/转置的叶消元和有符号
环闭合，对照独立稀疏LU。对偶可行不意味着中间primal可发布。

精确目标保持的诊断预处理：1989变量 -> 425，86独立分量；多变量分量
251/67/12/10/4，其余81个单变量。最大分量8574原约束。稀疏300帧全部caps
已可行且最优，可直接接受，不应根据无必要的迭代计时评价难例效率。
完整LP目标1941.0010593380152，分块参考1941.0010593380155。

从零的primal换基最大分量362次；从上界的dual换基129次，仍过慢。
改为每个基分量提名最违反约束，仅同时处理支撑分量互不重叠的提名，
一次转置消元处理所有不相交的右端。最大分量129次交换分14轮：
66/9/8/8/7/9/5/5/3/3/3/1/1/1；次大43次分11轮；目标无变化。
这是互不耦合的基操作并行调度，不是按接触符号区别处理或共同全局缩步。
循环、退化和数值失败仍需显式处理，未作常数轮数保证。

验证：100个含有符号环的线性系统，原/转置消元对照numpy solve，最大差
1.9175e-11。65个完整LP（含三角形全双闭合的环，以及64随机混合符号图），
40个经过环基，目标差<=5.33e-15、原行违反<=2.78e-16；均对照独立HiGHS。
实际密集各基只含树，图解与LU差<=2.85e-14。

GPU隔离成本探针tests/motosim/dat_tvpi_gpu.py单个megakernel，每个原图连通分量
一个block，仅block同步、共享内存图消元，所有符号的原始行都保留。
实际密集数据core-only：零起点primal 8901us、上界dual 2950us、并行换基
复核433.960us（20次warmup，7组×10次重放）。最大分量14轮，与CPU一致。
最终GPU FP64目标1941.0010593380155，原行最小slack -2.17e-19，box无违反。
该探针遇到环基显式失败；GPU环处理未实现，CPU环参考已验证。GPU计时不含
CPU精确预处理/分量打包、全体原行终检和发布，不能称为433.96us完整DAT。
当前图1144.814us含其原生输入转换/检查；两者不可宣称直接2.6倍端到端加速。

直接转换FP32后原行最小slack -3.013e-11m、244行负值，尚不满足当前严格
发布门槛，不能用误差很小冒充通过。生产未改，GPU预处理/环基/FP32安全发布及
真实全程性能仍开。未将CPU预处理塞入运行热路径。三个初次编译失败分别为
TileLang不可变标量分支重绑、字面量超出默认float32范围，均修复后重新执行，
失败不计时。当前ruff及diff检查通过。
证据build/dat-pdhg/{parallel-oracle,signed-cycle-oracle,parallel-graph-simplex,
gpu-parallel-simplex,frame1200-components}.json。候选正式端到端准入尚未完成。

### 2026-10-22 生产接入与持续成本维护（进行中）
用户授权上次 commit 1bbf9a2 后的新机制进入生产阶段，成本必须包括整个生产
链路。失败实验不是待启用功能，必须与有效机制分开列明。
- [ ] 清点生产机制/开关/适用范围，维护可重复执行的全程成本入口。
- [ ] 原半平面 TVPI：GPU 预处理、环基、原行安全发布接入原 DAT owner。
- [ ] 线搜索、单体/FEM 图 DAT、多刚体 IPM 的完整成本和物理回归。
- [ ] 更新文档和生产默认/支持边界，删除被正式实现替代的重复实验代码。
当前 433.960us 仍仅为森林基核心；不得算作生产验收通过。

用户追加约束：不允许 hack。生产准入不允许场景/帧号分支、删除困难约束、
放宽原行检查或静默旧算法回退。4轮精确预处理仅减少后续工作，不改变未消元
变量的原LP；停止预处理不等于近似接受。shared/device arena 的选择只能改变
存储，不能改变换基规则。FP32发布修正回到既有8轮预算，不通过就失败，禁止
为跑过场景继续增大次数。该有限精度修正的扰动和失败须单列，不能冒充精确LP。
首次真实全程出现约1050–1070帧的容量失败：图分量超512，失败快照545变量。
这不是可接受生产结果；结果文件timing_valid=false。此前发布器还把已有PCG错误
误标为自己的修正失败，正在修复错误来源保留，不允许清除原错误继续推进。

### 2026-10-22 旧 DAT 性能准入，禁止 hack（仍未达标）
用户再次强调速度必须接近旧 DAT；基准固定为旧相对 DAT + 同一线搜索、20 outer、
5 PCG、RF、dt=1/120、同一1260帧目标输入。不得用较慢的旧图版作为达标基线。

已落实的通用实现：
- 取消512变量容量失败。256/512 shared与更大分量global arena执行同一图基算法，
  不删行、不截断分量。两个world同时包含17/300/545/557变量的LP，含反序重复行、
  松/紧右端和符号环，重复污染workspace后重放，对照HiGHS：目标误差4.27e-14、
  最大违反2.23e-16。原65个小LP对照亦保留。
- 修复已失败world诊断被其他world执行覆盖的问题。native pipeline测试同时覆盖
  captured/eager、caps可行跳过再进入、刚体DAT开关、非法bounds、PCG错误16不被
  改写成DAT错误32，以及一个world失败另一个继续。
- 原行FP32安全发布改为并行扫描与设备条件循环，保持8次更新上限、严格原行证书。
  同一密集快照输出与旧单block发布完全一致；约338us降至46us。
- 全相同LHS（ID与FP64系数精确相等）仅保留最紧RHS。GPU哈希比较完整键、无容差
  合并；原始行仍全部保留供发布检查。单block去重净收益不足，已替换为多SM构建。
  参考密集快照预处理后的13599行有3854个不同LHS；新增索引和构建均计入完整成本。
- 完整DAT密集快照约538us（准备129、求解362、发布46us）；此前单block发布版本
  约904us。这是接受器完整成本，仍不含其上游几何/BVH或整个frame。
- 寄存器缓存4条/线程的试验没有稳定净收益（求解373us对362us），已撤回；未保留
  无收益的复杂度。原始记录保留于tvpi-dense-register-cache.json。

最新完整计时：results/production-cost/{franka-old-dat-search,franka-tvpi-unique}.json。
一整程warmup加三整程计时，各自1260帧/error=0，不含录制，原始逐段样本保留。
| 区间 | 旧DAT+线搜索 ms/frame | 新完整LP+线搜索 ms/frame |
| --- | --- | --- |
| 首次折叠 | 6.732 | 6.971 |
| 第二次折叠 | 9.819 | 10.575 |
| 密集释放 | 11.783 | 13.595 |
| 全程 | 8.389 | 8.852 |
全程约+5.5%，密集释放约+15.4%，不满足用户要求，性能ticket保持open。
不同接受器改变轨迹/候选负载，不能把全程差直接称为纯内核overhead。

NCU实测256变量native核（采样时SM约1.54GHz，不能与正常时钟wall time混用）：
68寄存器/线程、动态shared34848B、local spilling=0；L2命中92.55%，吞吐0.77%
峰值。停顿约36.1% long scoreboard、30.9% barrier。并非L2带宽打满；仍有数据
依赖和分量内同步延迟。源报告results/production-cost/tvpi-solve-profile.csv。

额外实际场景回归：build/production-acceptance/franka-tvpi，600帧由实际布状态
调用原second_fold规划，完整1260帧/error=0。1000帧两指载荷2.329/1.215N、布
最高0.15487m；1260帧双指载荷0、布最高0.02834m。此为提起/释放证据，不是消除
所有抖动的证明，也不改变“仅一次示例CPU阶段规划并非GPU原生规划”的已知限制。

未完成：旧DAT级密集性能；新的G1统一成本台账；多刚体IPM与混合图DAT的通用耦合
支持边界。保持dat_graph='tvpi'显式候选，不以默认启用或旧算法回退掩盖未完成项。

### 2026-10-23 局部冲突求解范围核查

用户要求解释：完整 LP 不能保障 anchor/trial 同步，为何不只求解局部冲突，其他部分并行。
- [x] 核对当前分组与每轮重复工作的范围。
- [x] 说明局部化的边界条件；本轮只审阅，不改变算法或最优性合同。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| DAT-LOCAL-01 | performance | 已按原约束连通分量分组，但分量内部每批换基重新构图、消元并扫描全部行，未只更新受影响区域 | dat_tvpi.py:180 开始重置全部基图；:269 扫描 m+2n 行；dat_tvpi_data.py PREPARATION_STAGES 使用原剩余行 union/pack | 研究以违反约束为种子的局部求解，保留未变化区域，检查所有受影响边界；边界违反则扩展或合并。不能将当前不违反的跨区约束直接丢掉；要保留原 LP 最优性还需对偶/最优性证书 | open | |

当前 LP 只优化本次固定半平面下的运动接受量，不证明 outer 的 anchor/trial 收敛。
局部化能避免未变化区域的反复工作，但最坏冲突传播仍可覆盖整个连通分量。
尚无该方案实现或性能数据，不据此宣称旧 DAT 性能已达标。

### 2026-10-23 合成锁死与实际 Franka 夹持的适用范围

- [x] 回查 DS-STALL-1 的间隙、运动方向和环依赖条件，回答为何不能直接归因实际抓取。
- [x] 区分已测反例和实际 Franka 的机制解释；不宣称已排除所有局部零步长环。

反例为双墙同一动态 body、零厚度薄片、共同沿墙法向移动10mm；0.4微米
间隙被0.8微米发布余量扣成零预算，形成双向开启依赖，2000 outer完全不动。
同例10微米间隙555 outer追平，1mm间隙5 outer追平。原记录明确不能据此归因Franka。
实际侧向夹持上提主要是接触切向运动，DAT法向系数可以很小，摩擦仍传递切向载荷；
这是几何上的机制解释，尚未以实际逐行法向/预算/环诊断证明是每段成功抓取的具体原因。
成功夹持仅排除该段整体永久锁死，不排除局部保守限步或慢传播。完整signed LP
不是修复该特定反例的必要条件：此前monotone图接受器已通过同例。

### 2026-10-23 实际抓取 DAT 卡死核查

用户要求：查 Franka 和刚体抓取是否存在卡死。
- [x] 旧 DAT 实际 Franka 双折全程与双刚体夹取，记录每次接受前后状态、接受量和持续停滞。
- [x] 对可疑帧原半平面做离线可行运动核查，区分物理阻挡、慢传播和零预算循环。
- [x] 汇报观测阈值、持续时间及适用边界；不以抓取成功替代局部诊断。

依据：dual-state-dat-acceptance、dual-state-stall-experiment 和 dual-state-dat 数学。
仅测试观察器添加设备复制；CPU分析不参与推进，不报告诊断运行性能，不改变生产算法。

用户补充：刚体夹持水平移动。沿两夹指连线/接触法向共同平移0.1m；保持原夹距、
原10 outer/5 PCG、dt=1/120，先完成180帧夹紧抬升，再120帧水平移动、60帧保持。
- [x] 检查水平移动的逐轮DAT接受量、两状态差、物体随动和持续零步长。

结果（生产代码未修改，均旧两pass DAT，rigid_dat_disabled=0）：
- Franka双折1260帧，dt=1/120、20 outer/5 PCG、RF和统一线搜索开启；每帧预测
  接受及20次outer接受均观察。输入build/production-acceptance/franka-combined的
  固定joint targets，不把保存位置作为推进输入。另一次无观察器完整运行的全部顶点
  轨迹与观察器运行逐位相同，observer-validation.json；诊断副作用检查通过。
- 请求位移>1微米的owner从未出现alpha=0；从未出现请求>1微米而实际位移<=10纳米。
  alpha<=0.001仅1次：736帧第6 outer，顶点76，alpha=0.00099099276，提议
  0.169832mm、实际移动0.170417微米；下一outer alpha=1、该点两状态差为0。
  独立保存同一outer原行发现Caps[76]恰等于此alpha；anchor z=9.721e-8m，
  trial z=-4.8728e-5m，属于地面plane cap。离线LP即使允许其他owner任意改变，
  该点最大alpha仍相同，故不是相互开启传播锁死。
- 有24帧末差距>1微米，最大1028帧0.680252mm（顶点163）。旧alpha=0.22323917；
  原半平面下任意调整他点的该点最大alpha=0.22768244，保持他点不退则0.22323920。
  最紧行的两个系数均为正（都闭合），不是零预算共同运动环。不能把这些差距
  宣称全为舍入误差，也不能由无锁死推断所有outer完全收敛。
- 21个分时段保存的帧末样本均经原始行离线检查，最大违反0；LP能重新分配部分
  接受量，但该事实不等于持续卡死。原完整LP保持仅离线oracle，未参与模拟。
- 刚体fixture沿用tests/body/check_grasp.py的两动态方块、两运动学夹指，原10 outer/
  5 PCG、RF、dt=1/120。纯mesh刚体尚不在统一线搜索支持范围，保持原线搜索关闭，
  不强行绕过验证。180帧夹取上提，两方块最终COM高度0.122274/0.122158m，无零步长。
- 新增法向水平平移测试共360帧：180帧夹稳抬起，接着120帧共同x平移0.1m，再保持。
  两物体实测水平位移0.09999844/0.10000119m；后半程最低COM高度0.122162m；
  所有请求>1微米的DAT接受量均为1，无零/近零接受，最大两状态差1.49012e-8m。
  水平移动时夹指与物体x投影几何间隙最低约1.875mm，物理contact.radius=2mm；
  接触力可以存在而几何表面未贴到零gap，不能将其等同0.4微米合成反例。

可复现入口：tests/motosim/probe_grasp_dat_stall.py --case franka/rigid --output DIR；
刚体水平测试增加--translate-x .1。离线原行oracle：analyze_grasp_dat_stall.py DIR。
原始结果：build/grasp-dat-stall/{franka,franka-detail,rigid,rigid-horizontal}/report.json、
observations.npz、snapshot-*.npz；focus-owner76-oracle.json；franka/oracle.json；
rigid-horizontal/horizontal-summary.json。额外固定outer捕获及无观察器验证脚本同目录。
Ruff两诊断脚本与git diff --check通过。此次检查未复现既有DS-STALL-1反例在这些
实际轨迹中触发，DS-STALL-1本身仍open；不泛化成任意夹距/步长/速度均不锁死。

### 2026-10-23 实际可达性与算法保护条件

用户要求论证实际意义下何时触发，检查算法路径是否排除触发。
- [x] 检查零预算闭环的结构条件、接触半径是否硬下界、数值保护是否严格不变量。
- [x] 区分原反例的初始化与正常DAT可达性；检查正半径/毫米间隙的大dt对照。
- [x] 汇报有条件保证、实际测量及未证明的浮点/通用几何边界，不改变生产算法。
依据：dual-state-dat-acceptance、dual-state-dat、ContactSettings、accept_pair、prepare_pair、
body_state、dual_state、evaluate_response_values。沿用原诊断fixture，仅增加dt参数。

审阅结论（解释已有规则，不更改数学或生产合同）：
1. 普通双指fixture两夹指是两个owner；沿x平移的理想关系是前指开启→物体→后指，
   不自动构成零预算闭环。原反例两壁属于同一body，前后指合并成同一alpha，
   才得到body↔soft的相互开启环。现实对应为同一刚体的槽/容器包围物体、或者
   多接触形成闭合依赖；普通有关节连接的两个body并不会自动在当前DAT合并为同一owner。
2. 在一开启/一闭合的环中，每行alpha_i<=b_i+r_i*alpha_j。若每条阻塞行b=0，
   从零传播可保持全零；要认定假卡死，还需证明存在正可行量（简单环要求增益积>=1）。
   正预算/无外部零cap、有限系数和精确算术下，所有变量第一轮都有正下界，不能
   直接套用永久零固定点。不代表固定两pass能给足够大接受量。
3. 固定投影法向/固定余量epsilon、完整候选和精确算术下，若原gap g>=epsilon：
   大gap分支满足(1-gamma)g>=epsilon，接受后g_new>=(1-gamma)g；
   小gap分支g_eff=g-epsilon，g_new>=g-gamma(g-epsilon)
   =epsilon+(1-gamma)(g-epsilon)>=epsilon。故同一几何证书有保护层，
   不是正常大gap无条件跌进原反例的g<epsilon初值。该下界是>=，并非严格>：
   大gap切换等号或gamma=1可能达到边界；当前validate允许dat_gamma=1。
   更不能由精确算术推导FP32存储后仍严格高于epsilon。实际FP32 anchor发布
   无“发布后所有pair gap>epsilon”的检查，epsilon也依赖世界坐标尺度，
   法向/特征更新与候选覆盖需要额外全局论证。保护的是正分离，不是已证明的
   严格远离零预算不变量。原0.4微米反例是初始化已低于0.8微米保护余量。
4. ContactSettings只要求0<=radius<=margin，不检查radius>epsilon或初始所有gap>
   epsilon。接触力evaluate_response_values用有限kn及投影AL，未把anchor gap>=radius
   作为硬可行条件。因此2mm接触半径是常见保护缓冲，并非程序保证的几何下界。
   这些是条件性风险识别，未据此声称普通抓取已自然进入永久零预算环。

正半径、大dt生产路径实测：原双壁同body/软膜fixture保持正1mm间隙，radius=0.5mm，
共同初速度1m/s，dt=50ms，重力/摩擦仍0。两者共同平移50mm的连续路径保持原间隙，
无材料应变，AL乘子始终0；不是通过穿透或非法几何造冲突。
- 20 outer结束：trial x=0.050000000745m，anchor x=0.037799991667m，差12.200009mm。
- 同步对照40 outer：第27 outer差首次<=1e-8m，之后保持0。
- 这属于有限传播慢，不是永久卡死。对该对称例，每次两pass接受至多2*gamma*g
  =1.8mm，预测也做一次接受，因此20 outer最多21*1.8=37.8mm，与实测一致。
  一般筛查尺度是D/(2*N*gamma*g_eff)，其中N是包括预测的接受次数；仅对该
  固定对称共同平移例是上述精确关系，不是任意接触图或变化trial的公式。
- 先前水平抓取实际gap约1.875mm、每步0.833mm，已小于gamma*g约1.69mm，
  原流程足够；两者并不矛盾。

证据：build/grasp-dat-stall/positive-radius-dt50-outer{20,40}.json。
命令：PYTHONPATH=src .venv/bin/python tests/motosim/probe_dual_state_stall.py
--gap .001 --radius .0005 --dt .05 --outers 20（或40） --output PATH。
诊断脚本只增加dt参数，默认值和既有反例行为保持不变；未改生产算法。
永久锁死在正常初始化普通抓取中自然产生，仍未被证明或复现；此边界ticket不关闭。

### 2026-10-23 Newton GS/DAT 与双状态关节反馈审阅

用户询问关节失配是否来自本仓库接入方式，DAT 是否只适合 GS。
本轮仅审阅，不修改生产算法、双状态合同或默认设置。
- [x] 核对 DAT 论文 Algorithm 3、§5.1 与官方 Newton 更新次序。
- [x] 区分本机正式版和当前官方 main 的刚体 DAT 覆盖范围。
- [x] 核对本仓库关节乘子读取位置及 DAT 写回目标。

官方证据固定于 build/dat-newton-feedback-audit/sources.json：安装版 Newton 1.3.0
的 solver_vbd.py、particle_vbd_kernels.py、rigid_vbd_kernels.py 均与官方 v1.3.0
逐字节一致；另保存 main commit 2c86f4a4d1eca5e2eefdc3120c146c1c24695eb8。
论文 https://arxiv.org/html/2604.15513v1 与项目页
https://ankachan.github.io/Projects/DAT/ 将 DAT 定义为可接不同迭代优化器的后处理。
论文 §5.1 的实际 VBD 接法是每个颜色组更新后立即截断，再处理下一颜色组；
Algorithm 3 的检测参考 X 和累计位移并不等于两份独立演化的物理迭代状态，
累计位移被截断覆写，后续物理迭代使用接受后的位移。颜色间 GS，不是所有节点串行。

版本边界：v1.3.0 的粒子颜色循环末尾截断并覆写 state_in.particle_q；
其刚体循环没有同样的 DAT。当前 main 增加默认关闭的 rigid_soft_enable_dat，
只描述 rigid-soft 接触；solver_vbd.py:4640 在每个刚体颜色之后调用
_rigid_penetration_free_truncation，写回 state_in.body_q；:4728 附近的 joint dual
输入也是 state_in.body_q。这不能充当 G1 刚体落地开启同类 DAT 的对照证据。

本仓库普通 DAT 路径：dual_state_local_pcg.finish_outer 先 trial_step，再调用
joints.state('dual')，最后 advance_anchor。joint_runtime.bind_pcg 将 dual 的 Pose
绑定 body.trial；advance_anchor 执行 DAT 和 anchor_accept，不覆写 trial。
因此本次截断新增的 anchor 关节误差未直接进入本轮 trial 上的关节乘子更新；
可出现 C(trial)=0 但 C(anchor)!=0。接触等间接耦合仍可能使后续 trial 改变，
不能表述成整个系统完全没有反馈，也不能仅据读写顺序断言所有漂移由此产生。
关节专用 acceptance 是另一路，本比较针对普通逐体 DAT。

结论：DAT 的逐体不同截断本身不保持关节等式，GS 也不会自动保持；但 Newton
接受状态写回使误差被后续关节求解/乘子直接看到。本仓库独立 trial/anchor 可能
让误差留在未直接驱动关节校正的一侧。这是具体架构差异，不是 DAT 必须使用 GS
的定理，也不是 Newton 无关节问题的实测证明。不能由此声称复制 anchor 到 trial
就足以解决（此前覆写试验不构成成功方案）。后续若实施需保持双状态架构并验证
接受状态误差反馈的数学一致性、接触安全及预算，不能直接重启全局 LP 扩张。

### 2026-10-23 完整 LP 的“固定半平面”用语澄清

用户追问完整 LP 是否为无半平面或 state-based 版本。核对 dat_geometry.emit_pair、
dat_contact.reference_geometry、dat_accept.prepare_pair、dat_graph.row_data 及
DatTVPI 原始行输入：当前 TVPI 解的是相对运动约束 b+c_i*alpha_i+c_j*alpha_j>=0。
双方接受量都是未知数；没有把接触另一方钉在世界坐标中的固定分隔平面上。
每次 DAT 接受准备依据 reference/anchor 几何和本次 proposal 生成系数；一次 LP
内部这些系数固定，不随单纯形中间解重算法向或最近特征。因此“state-based 的
相对运动约束”和“单次 LP 系数固定”同时成立。它仍是半空间内近似，并非精确
非线性无碰撞可行域，也未加入多刚体关节等式。完整指完整原有符号约束的 LP，
而非完整几何/动力学问题。上一答笼统称“旧半平面限制共同运动”容易误导：
共同平移在相对投影中相消，完整 LP 可以恢复旧零起点有限传播漏掉的共同运动；
固定法向造成的滑动/旋转保守性需另行论证，不能与固定空间分隔平面混为一谈。
本轮仅澄清实现与术语，未修改生产路径。

### 2026-10-23 删除完整 TVPI LP

用户明确要求“不再用这个完整LP 删除掉他”。使用 mathematical-algorithm-development
流程，范围为完整有符号 TVPI 求解器及专属入口/测试；保留原两pass DAT、已有单调
图接受和关节 IPM，不改变这些算法的数学定义。
- [x] 删除四个生产模块、选择分支及专属实验/计时/离线 LP 分析入口。
- [x] 更新当前成本合同，移除已放弃的完整 LP 实验合同；历史结果和记录保留作证据。
- [x] 检查悬空引用和语法，运行保留路径的 GPU 回归。

结果：删除11个Python文件（2231行），包括4个生产模块、专属GPU/存储/管线
测试、计时脚本、CPU参考及仅供完整LP对照的抓取离线分析器；删除实验合同。
移除dat_graph字符串模式和成本账本分支，现只接受bool，不静默回退旧算法。
清理本机AOT清单中的26个LP条目及对应库、45个更早遗留编译文件和专属pyc。
原两pass、已有单调图和关节IPM实现不变；历史results/build数据及记录保留。
验证：
- src/tests/contracts/math 无TVPI、UniformAcceptance和已删分析器的残留引用。
- 全src/tests的AST语法、变更Python文件Ruff、git diff --check均通过。
- 已删除dat_graph字符串设置抛ValueError，已删AOT操作抛KeyError。
- check_dat_graph_contract.py通过：W2隔离、cycle、rigid_disabled、失败锁存。
- probe_grasp_dat_stall.py --case rigid --output build/remove-tvpi-rigid 完成180帧，
  无错误、无零/近零接受；两物体末高度0.1222739816/0.1221576333m。
  与build/grasp-dat-stall/rigid/observations.npz逐数组比较，全部180帧positions、
  final、vertex_body均逐位一致；没有重新宣称性能提升，也未重跑Franka全程。
- 旧tests/body/check_grasp.py --replay在第160帧后的诊断统计访问keys[2]失败，
  当前keys只有两行；属旧测试格式不兼容，未为此改动生产或扩大本次范围。
  随后改用上述既有有效诊断入口完成同场景180帧和历史逐位对比。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| GRASP-TEST-KEYS-01 | test | 旧抓取测试仍假设三行接触键，当前为两行 | tests/body/check_grasp.py:73 IndexError；有效诊断入口通过 | 后续更新旧测试统计接口；本轮不改无关代码 | open | |

完整LP已按用户要求撤销，不再作为待集成机制；旧DAT性能/收敛研究票据不因删除
实验而自动关闭。未提交，保留工作区其余修改。

### 2026-10-23 接触分量内有限轮 DAT

用户要求在旧两轮 DAT 上按接触分量局部多轮 refine，允许用户设置最大传播轮数，
利用局部缓存，作为完整 LP 与固定两轮之间的方案。完整 LP 不恢复。
- [x] 保持默认两轮；新增最大传播轮数选项和明确的适用范围。
- [x] 按本次活动候选共享的接受 owner 建立分量；分量内缓存并执行原单调映射。
- [x] 验证与相同轮数全局 Jacobi 传播一致、逐轮安全、world/分量隔离和大分量覆盖。
- [x] 计入分量构建/发布的全成本，对比两轮及直接增加全局轮数，报告资源限制。
依据：dual-state-dat-acceptance、dual-state-dat 数学、vocabulary。用户授权新增有限轮
调度，不改变原约束、两闭合分配或 trial/anchor 反馈定义。

实现：`Simulation(..., solver_options={"dat_max_passes": 8})`；同名参数也可用于
install_dual_state_local_pcg。正int32、默认2；与graph/joint IPM的非默认组合明确
拒绝，避免设置被静默忽略。默认无分量分配/构建/额外launch。预算包含几何首轮。
分量按全部活动候选owner连通构建；每分量一个工作block，block间动态领取分量，
组内同步执行原accept_pair宏，不复制另一套截断数学。接触分量超过缓存仍完整处理。
缓存2048个owner的prior/current/cap及前128个候选，owner重映射在分组时一次完成；
大分量其余行流式读，超过owner缓存用原全局数组但同一block同步。精确不变提前停，
无阈值、无丢约束、无完整LP、无CPU热路径、无cooperative同步。

数学核对：每个原行的全部owner同属一个分量，映射无跨分量读；因此各分量独立
执行任意相同轮数等于原全局Jacobi。精确不动点可提前停止而不改变预算终点。
仍是原两闭合预算分配，不是完整LP最优；零预算闭环依然锁住，不声称修复关节反馈。

验证：
- check_dat_components.py：2/3/8/32轮逐位对照旧GPU传播；独立链、零环、
  两闭合、2050-owner超缓存分量、W2/W8、changing-active-count图重放均通过；
  原行slack/box/单调性检查、无效预算/互斥配置拒绝通过。
- 最终kernel的franka 1260帧（max8）完成，status error0；与上一存储实现的max8
  全轨迹逐位一致。完成不等于视频质量已验证；本轮未渲染新视频。
- 默认两轮刚体抓取180帧全部位置与原观测逐位一致；max8同场景也逐位一致。
- 正1mm间隙、radius0.5mm、dt50ms共同运动：max8第6outer追平，20outer末gap0；
  原两轮同预算末gap12.200009mm。build/dat-components-channel8.json。
- NoCompiler拦截下构造/捕获/重放max8通过，运行过程未导入TileLang/TVM编译器。
- 变更Python Ruff、语法及git diff --check通过。

性能证据：Nsight Systems，RTX4060 Laptop，20次warmup、200次原生图重放。
比较同一原始快照，不同方法的最终因素逐位核对。下表为几何首轮之后kernel耗时
总和，局部列包含分组、细化、发布；不含搜索/几何首轮、共同reset拷贝、launch
间隙，不是全帧时间或全部DAT时间；不能与历史全帧ms直接比较。

| 快照 | 活动候选 | 原两轮(us) | 原全局8轮(us) | 局部最多8轮(us) |
| --- | ---: | ---: | ---: | ---: |
| frame300 | 1039 | 51.216 | 164.134 | 224.105 |
| frame1200 | 7201 | 377.225 | 2703.203 | 1158.417 |

frame1200形成一个1128-owner大分量，第4轮停止；其分组248.589us、细化908.657us、
发布1.171us。局部最多32轮1095.804us（同一不动点），原全局32轮11486.840us。
这些收益包含提前停止，不得全归因于分量并行或缓存。frame300最多8轮反而比直接
全局8轮慢约37%，所以不推广为无条件更快，也不更改默认两轮。剩余瓶颈是大分量
内的行流式访问/原子min竞争和分量构建，缓存没有覆盖大分量全部7201行。
资源：原world传播48寄存器/线程、15936B shared；新分组36寄存器/40992B shared
（2048 variant），新细化68寄存器/31248B shared，Nsight localMemoryPerThread=0。
未测L2计数，不能以缓存代码替代流量实测。

初始分组全局索引/逐段prefix扫描开销明显，已改shared标签/计数及根原子分配
紧凑区间，删除prefix扫描；第一版512-owner缓存使密集场景落入全局原子路径，
最终改2048-owner缓存并将owner重映射移出迭代。初次把device模块作为runtime
数据入口导致TVM重复注册失败，已拆纯storage模块并通过NoCompiler回归。
证据：build/dat-components-{correctness,dense,dense-timing}.json、dense.nsys-rep/sqlite，
build/dat-components-franka-final/report.json、build/dat-components-default/observations.npz。
未提交。现有DS-STALL/关节反馈/几何保守性票据保持open，本功能不是其解决证明。

### 2026-10-23 多轮 DAT 局部细化重新设计

用户要求沿用旧两轮的低成本结构，让额外轮数局部细化，不构建超大连通分量。
- [x] 核对旧传播每轮真实变化量及其直接受影响的候选/owner，避免把全图连通误当成局部工作。
- [x] 给出不丢跨块约束、不引入完整LP的有界分块方案，并明确同步与索引成本。
依据：dual-state-dat-acceptance、dual-state-dat；本轮先收集原GPU映射的逐轮数据，
生产路径尚不更改，不能以静态图连通程度代替传播活跃程度。

逐轮核查完成：build/check_dat_frontier.py 调用生产原生 pairs_program/relax_program，
每次relax仅追加一轮；从GPU结果回读做离线依赖计数（非运行路径、不计时）。
根据正系数opening到负系数closing的直接依赖统计，不以无向连通分量代替。

| 快照 | 总活动候选 | 完成轮数 | 本轮改变owner | 下一轮受影响候选 | 下一轮目标owner | 目标全部入射候选 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f300 | 1039 | 2 | 19 | 992 | 24 | 1039 |
| f300 | 1039 | 3 | 14 | 257 | 17 | 991 |
| f1200 | 7201 | 2 | 425 | 2129 | 246 | 3089 |
| f1200 | 7201 | 3 | 4 | 0 | 0 | 0 |
| f1200 | 7201 | 4 | 0 | 0 | 0 | 0 |

解释：密集快照第三轮只需重算2129个有变化输入的候选；但246个目标owner的
完整min仍需涵盖3089个候选（未变候选可复用缓存bound，不能删除约束）。第四轮
无受影响的接收端，所以可通过依赖静止判断停止，无需整大分量重复求值。
稀疏快照第三轮992/1039行受影响，局部性收益弱，不能保证任何场景都明显提速。

设计建议：保留旧两轮，额外传播按固定容量候选块并行，更新标记沿有向依赖仅传播
一跳；不做union-find、不按共享端点合并block。缓存原行bound，输入未变不重算；
受影响owner重新取所有入射bound的min。不能向旧owner最小值直接atomic_min：
允许量是递增的，旧最小值会把它锁住。需要新的归约结果，跨block轮次用kernel边界。
block大小只控制调度，不截断支持/约束；边界引用保留，不把块合并成大分量。
索引构建、缓存读写、dirty标记及额外launch均须纳入后续性能验收，当前没有这条
调度的GPU耗时数据，也没有声称已替换生产大分量实现。

本轮上述两项核对/设计已完成；局部调度实现及性能验证尚未完成，旧大分量路径
仍为可选实现，默认仍为旧两轮。

### 2026-10-23 用户授权实现变化驱动细化
- [x] 删除大连通分量构建/工作区，使用固定候选块与owner入射索引。
- [x] 复用缓存bound，只重算opening输入变化的候选；完整归约受影响owner。
- [x] 验证同预算逐位一致、默认两轮不变、捕获重放及真实场景。
- [x] 测量构建/各轮/发布的总成本，对比旧两轮及旧大分量实现。

实现及验收完成（2026-10-23）：
- 原dat_components两文件删除，替换为dat_refine/data共256行（原314行）。旧union-find、
  分量根/owner重排/大分量单block循环均移除；默认两轮不分配新缓存、不调用新kernel。
- 可选多轮保持首轮融合；缓存生成第二轮的原式bound，从第二轮结果继续细化。
  共享原pair_bounds宏，原accept_pair只是调用它；定向舍入、两闭合分配完全不变。
- 只建闭合owner入射索引，不计算传递闭包。固定128线程候选块，opening变化才求bound；
  bound变化才标记owner；每warp一个owner，读完整入射bound重新取min，无浮点原子竞争。
  其余候选仍检查4个opening输入，未做额外动态候选队列；不宣称完全不扫描候选元数据。
- 未变owner保持Next、推进Previous；每轮bounds/gather kernel边界保证Jacobi快照。
  固定图仍发射预算内全部轮次，稳定后只做变化检查和空归约，没有CPU读回退出。
  与旧局部大分量相比，不再需要巨大shared；代价是缓存bound/系数及入射索引。

验收：
- tests/motosim/check_dat_refine.py：2/3/8/32轮相同预算逐位一致；链、零环、两闭合、
  2050-owner跨块链、W2/W8、随机VT/EE混合、重复DAT owner、禁用行和排列改变通过；
  原行slack、box、单调性、捕获后非空→空→非空通过。
- 随机disabled例同时发现计数端应复用I[vertex_count]判定；已与原accept_pair一致，
  不是使用另一个shape推断阈值。物理场景阈值相同，额外检查保证同源行为。
- Franka max8完整1260帧，status error0；positions/final/vertex_body逐位等于
  build/dat-components-franka-final/observations.npz，未改物理结果。
- 默认max2及max8刚体抓取各180帧保存数组均逐位等于原build/grasp-dat-stall/rigid。
- 共同运动正间隙fixture max8仍在第6outer追平，20outer末gap0。
- NoCompiler阻断tilelang/tvm导入时构造/捕获/重放max8通过。
- 源码Ruff/diff检查通过；旧component AOT条目、库及失效gather变体已清理。
  第二次构建尚在完成时提前启动测试曾遇到旧manifest签名，构建完成后重新测试通过；
  不属于数值失败或默认回退。后续验证使用最终构建。

Nsight同快照计时（RTX4060 Laptop，20 warmup、200 replay；后几何首轮阶段，
含索引/所有预算轮次/发布，不含共同搜索和几何首轮）：

| 快照 | 旧两轮(us) | 原全局8轮(us) | 新细化max8(us) | 上一版分量max8(us，先前测量) |
| --- | ---: | ---: | ---: | ---: |
| f300，1039候选 | 59.864 | 165.825 | 85.296 | 224.105 |
| f1200，7201候选 | 376.850 | 2617.539 | 52.867 | 1158.417 |

同一新路径max32：f300 155.978us、f1200 146.201us；稳定之后仍发射空检查kernel，
所以不再像上一版整分量循环那样在设备内部完全停止。不能把max8数据套用max32。
新路径f1200初始化0.94us、索引5.48us、prefix6.68us、第二轮bound7.51us、
第二轮归约2.79us；其余为追加轮次和发布。各次计时有频率/调度波动，单次结果。
资源：bounds first52/后续62寄存器，gather40寄存器；prefix共享528B，其余传播
kernels共享0；全部localMemoryPerThread0。旧分量refine68寄存器、31248B shared。
没有测L2计数，不能把代码缓存复用说成已经测得L2下降。

完整生产图计时：各跑一次1260帧warmup+一次1260帧计量，关闭记录，保留controller、
PCG、线搜索、全部DAT和物理阶段。Nsight graph trace取后63个20帧chunk的GPU时间：

| 阶段 | 默认两轮(ms/frame) | 新细化max8(ms/frame) |
| --- | ---: | ---: |
| 全程 | 8.228 | 8.629 |
| 第一次1–600 | 6.649 | 7.083 |
| 第二次601–1260 | 9.663 | 10.034 |
| 密集释放1081–1260 | 11.735 | 12.134 |

全程额外0.402ms/frame（4.88%）；微基准加速不能宣称全帧加速：真实轨迹不少接受
活动很少，额外固定图launch成本仍在，而且max2/max8为不同预算、轨迹不完全相同。
二者均完成无错误。production_cost新增--dat-max-passes，持续报告该选项的生产成本。
证据：build/dat-refine-{warp,full2,full8}.nsys-rep/sqlite、dat-refine-full-timing.json，
dat-refine-check-final.log、dat-refine-{franka,default,rigid}/report.json和observations.npz，
dat-refine-channel8.json。未提交；关节/反馈等既有票据不因本次调度优化关闭。

本次四项实现/验收清单均完成；剩余性能限制为固定预算的空检查启动开销，已经计入。

### 2026-10-23 核查8轮缓存复用与传播效果
- [x] 区分跨kernel缓存与shared/寄存器驻留，核对实际触发重算的候选比例。
- [x] 比较2/8/32轮固定状态结果，并对照共同运动及真实Franka观测。
本轮仅诊断，不改生产算法；依据同一DAT contract/math。

核查完成：build/check_dat_refine_reuse.py调用原GPU映射至32轮，分析实际bounds_program
的opening变化分支（而不是只按抽象有向边估算）。证据dat-refine-reuse-analysis.json。
- f300：第3–8轮分别重算992/257/242/222/200/57个候选，共1970次，相比全量
  6×1039=6234次减少68.4% bound求值。第8轮结果与第7轮完全相同；8轮=32轮。
  2→8轮改变14个owner，最大允许量增加0.753961861，sum增加9.546675801。
- f1200：第3轮重算2129个，其后0；相对6×7201=43206次减少95.1% bound求值。
  第4轮结果与第3轮完全相同；8轮=32轮。2→8轮仅4个owner继续变化，最大增加
  0.030517638，sum增加0.052982390。这些是接受比例，不是米或物理残差。
- 缓存是global工作区中的系数、owner、bound及入射索引，跨kernel没有shared/寄存器
  常驻；主要依赖硬件缓存，未测L2命中率/流量。每轮仍扫描候选metadata检查变化，
  受影响owner仍读全部入射bounds。不变owner不做入射归约，不等于不再发射线程。
- 正间隙共同运动仍为旧2轮20outer末12.200009mm残差，新8轮第6outer追平。
  此结论只证明DAT传播放行效果，不能推广为PCG/AL物理解或关节约束收敛。
- 历史Franka2轮和当前8轮的最终anchor/trial最大剩余分别约0.6803/0.6831mm，
  轨迹不同且不是同状态消融；现有数据不能声称8轮改善了整体物理收敛或视频质量。
本轮两项核查完成，无生产变更。

### 2026-10-23 shared驻留细化实验
用户授权试验shared内多轮，并指出PCG有同步也驻留，应借鉴。
- [x] 核查PCG同步/驻留机制，构建隔离实验，不未经验证替换生产。
- [x] 同一kernel中缓存候选并执行有限轮；完整保留跨块约束和原数学映射。
- [x] 验证等价/安全/超缓存/multiworld，测全部驻留成本与资源。
- [x] 核对实际Franka结果及完整运行成本。
依据：dat-shared-refinement-experiment实验合同、dual-state-dat数学、PCG实现。
PCG使用T.sync_grid而非只有block barrier；共享缓存跨同步存在，交换向量仍在global。
据用户最新指示优先试这个结构，不先引入冻结边界的保守近似。

2026-10-24 实验实现及验证：
- tests/motosim/dat_shared_gpu.py独立编译，dat_shared_runtime.py仅由显式测试开关
  安装；生产dispatch及默认两轮未替换。共享候选owner/系数/kind/bound，固定点
  检查先block归约再全局归约；全局变化标记双缓冲，避免相邻轮reset竞争。
- 首版48block/cache256全量重算，f1200 max8为143.225us；增加bound缓存和严格
  不动点提前结束后降至74.708us。仍不是全程最优：48块重复维护接受量过多。
  最终实验按接受量规模分配，Franka16block/cache512，完整1260帧表现更好。
- TileLang动态bool共享数组编译不通过，改为FP32变化标记；首次全程profile因
  测试kernel不在生产registry而失败，改为显式external注册，不作生产fallback；
  这些失败运行均未计入结果。
- check_dat_shared.py在NoCompiler阻断tilelang/tvm导入下通过2/3/8/32轮逐位等价、
  单调/cap/slack、零间隙环、双闭合、2049行超缓存、8world、VT/EE随机行、group、
  disabled rigid及重排；图重放和候选清空通过。随机行使用最终512缓存变体。
- 最终16block/cache512完整Franka1260帧status error0；final、positions、vertex_body
  均逐位等于原global refinement max8结果，证据
  build/dat-shared-franka-balanced/equivalence.json。没有改变传播收敛结果或物理轨迹。
- Nsight资源：93寄存器/线程，66656B动态shared/block，localMemoryPerThread=0；
  128线程/block、16block。f3001039行和f12007201行均100%缓存覆盖。
  shared驻留已实现，不等于全局向量不再访问，也没有L2硬件计数支持流量下降倍数。

最终变体同快照计时，200次重放，含缓存装载、全部轮次、同步及发布；不含共同搜索
和首轮几何（build/dat-shared-balanced-timing.json）：

| 快照 | global缓存max8(us) | shared驻留max8(us) |
| --- | ---: | ---: |
| f300 | 84.350 | 89.535 |
| f1200 | 48.322 | 85.591 |

代码可确认的额外工作：各block保存完整extent接受量，每轮遍历/更新这份副本；
每接触向shared做原子min，再向全局合并block局部min，每轮三次grid barrier。
Franka每轮16份1989个FP32输入，共127296字节逻辑加载（不是实测L2流量）。
PCG按矩阵行持有工作，当前DAT按接触分块；缓存存储已复用，输出所有权仍需归约。
上述结构成本不能仅凭源码量化其时间占比，更不能推论“同步阻止驻留”。

首组全程同预算max8、各一次warmup及一次测量、关闭诊断记录，Nsight graph计时：

| 阶段 | global缓存(ms/frame) | shared驻留(ms/frame) |
| --- | ---: | ---: |
| 全程 | 8.694 | 8.392 |
| 第一次1–600 | 7.292 | 6.910 |
| 第二次601–1260 | 9.969 | 9.739 |
| 密集释放1081–1260 | 12.066 | 11.730 |

证据build/dat-shared-full-{control8,balanced}.sqlite和dat-shared-full-timing.json。
全帧中许多接受调用接触很少，单kernel省去固定图阶段；不能用两张较重快照代替
完整运行成本，也不能把初次单组差异视为无噪声收益。倒序复测另记下方。
Ruff及git diff --check通过；实验保留，未提交，未替换生产默认。

倒序复测完成：先global后shared，两者各一次完整warmup+一次1260帧测量，均error0。
global全程8.685、第一段7.164、第二段10.067、密集释放12.082ms/frame；
shared对应8.280、6.700、9.716、11.843ms/frame。
两次顺序交换后的均值（仅两组，非置信区间）：

| 阶段 | global缓存max8(ms/frame) | shared驻留max8(ms/frame) | 差异 |
| --- | ---: | ---: | ---: |
| 全程 | 8.690 | 8.336 | -4.07% |
| 第一次 | 7.228 | 6.805 | -5.86% |
| 第二次 | 10.018 | 9.728 | -2.90% |
| 密集释放 | 12.074 | 11.786 | -2.38% |

原始证据追加build/dat-shared-full-{control8,balanced}-repeat.sqlite；合并报告
build/dat-shared-full-timing.json。收益是整个运行减少启动/索引阶段后的净结果；
密集固定快照的shared归约仍慢于global变化驱动路径，未解决这个性能限制。
同步与shared驻留可以并存；下一步候选方向应是减少重复接受量副本及输出归约，
而不是宣称必须拆kernel。此处只记录方向，不据此引入新的未验证生产路径。

### 2026-10-24 继续优化驻留DAT，目标接近普通两轮成本
用户要求继续优化，性能做到与原普通DAT几乎一样。
- [x] 减少驻留版重复接受量维护/原子归约成本，保留精确有限轮映射。
- [x] 数学等价、缓存溢出、multiworld、图重放及Franka全程回归。
- [x] 同条件重新测普通两轮、原驻留max8、优化max8全程成本，明确是否达标。
先在现有独立实验内改进；不通过降低传播预算、场景特殊分支或放松约束达到性能。

实现保持原FP32求界和有限轮映射，三项优化：
1. 对非负接受比例/cap用原始int32位序归约，代替float原子min。不是浮点转整数
   数值量化；FP32比特原样保留，非负范围内min次序相同。
2. 单world各block本已有同一份全量上轮接受量，装载下轮时直接判定是否不变，
   各block判定必相同；在reset目标前停止，每实际传播轮从3次降到2次grid barrier。
   多world保留原全局一致停止，不引入按场景或候选阈值跳过约束的分支。
3. 局部变化标志先在线程内合并，再warp归约，只做4次shared原子OR/block，
   避免每个变化owner都争同一标记。接受量shared副本本身尚未压缩，未虚报消除。

过程计时：intmin变体同快照f300 max8 58.620us、f1200 31.198us；少一次grid同步
但逐owner原子OR变体61.720/37.558us；最终warp归约52.475/33.950us。
各变体不同运行，存在时钟噪声，不把细小差值当作精确分项成本。
最终相同Nsight运行中，旧普通两轮对应52.473/382.021us，global缓存max8对应
86.743/48.751us。最终max8在稀疏快照已与普通两轮阶段相当，密集快照更快。
这里仅计共同首轮几何之后的接受阶段，不代表完整DAT或整帧加速倍数。
最终资源仍93寄存器/线程、66656B shared/block、localMemoryPerThread=0、16×128；
两个快照均完整缓存，未测硬件L2流量。证据build/dat-shared-warp{,-timing}.json/sqlite。

check_dat_shared扩充单world测试及Previous逐位比较；原fixture只为允许单world而
条件化第二world的cap初始化。最终2/3/8/32轮、8world、超缓存、随机VT/EE/group/
disabled/reordered、capture、清空候选均通过。记录build/dat-shared-warp-check.log。
中间sync版本完整1260帧逐位等价，build/dat-shared-optimized-franka/equivalence.json；
最终warp版本完整回归及全帧计时另记下方。

中间sync版本全帧双顺序测试均值：普通2轮9.132ms，优化max8为9.086ms。
第一次7.322/7.652、第二次10.778/10.390、密集释放13.226/12.621ms/frame。
另加载优化前原始artifact重测max8：全程9.145、第一次7.370、第二次10.759、
密集释放13.330ms/frame。使用原artifact manifest记录身份，测试结束已恢复新manifest。
本轮绝对基线比上一轮整体偏慢，不能把上一轮8.228ms与本轮直接相减来归因优化。
上述单次/双次轨迹数据不提供统计置信区间，最终比较以本轮最终版本与普通2轮为准。

最终warp版本验收完成：
- 完整1260帧final/positions/vertex_body逐位等于global缓存max8基准，error0。
  证据build/dat-shared-final-franka/equivalence.json及report.json。
- 两组均关闭诊断记录，完整预热1260帧后测量两遍1260帧，Nsight取每组后126个
  20帧graph chunk的GPU执行时间，包含所有物理、PCG、线搜索、检测和DAT阶段。

| 阶段 | 普通两轮(ms/frame) | 最终驻留max8(ms/frame) |
| --- | ---: | ---: |
| 全程 | 8.479 | 8.420 |
| 第一次1–600 | 6.808 | 6.841 |
| 第二次601–1260 | 9.998 | 9.855 |
| 密集释放1081–1260 | 12.184 | 11.936 |

普通两轮全程两次8.483/8.475ms，最终max8为8.407/8.432ms；全程-0.70%，
第一次+0.48%，第二次-1.43%，密集释放-2.03%。据此在Franka规模达到“基本打平”
目标，不把两次测量视为统计显著加速或全规模性能保证。两轮和八轮物理轨迹可不同；
同预算八轮等价由单独保存的完整数组确认，不用完成状态替代物理回归。
证据build/dat-shared-final{8,-control2}.{json,sqlite,nsys-rep}及dat-shared-final-timing.json。
最终格式整理前后Python AST逐项相同，随后重新构建并跑完整有限轮正确性测试；
Ruff、格式检查及diff检查通过。只保留当前源实现，没有增加生产默认分支；未提交。

### 2026-10-24 Franka 5×10抓取及DAT阻塞诊断
用户要求研究5×10是否正常抓取，若失败定位瓶颈，区分DAT阻塞与其他原因。
- [x] 使用相同模型/目标/dt/材料/摩擦/RF/线搜索，完整测试5 outer×10 PCG。
- [x] 结合两次抓取的载荷、布高度、指头相对位移和视频判定，不以无报错代替成功。
- [x] 如失败，比较普通两轮及多轮DAT，检查anchor/trial和实际运动，定位必要的预算对照。
诊断仅改变测试预算与观测；生产算法及数学定义不变。首先测当前shared max8，
参考dual-state-dat数学、dat-shared-refinement-experiment合同、现有Franka固定目标基准。

验证完成：probe_grasp_dat_stall增加正整数outer/inner覆盖及完整GPU记录导出，
不修改物理路径。输入build/production-acceptance/franka-combined，dt=1/120；
same model/motion哈希写入各report。输出build/franka-5x10/{shared8,plain2,reference20x5}，
每组1260帧、error0；另外control5x20/control10x10各测第一段420帧，均error0。
诊断有逐帧CPU读回，不能作为性能计时。

| 配置 | 第一次 | 第二次 | 第300/960帧指定抓取布片平均高度(mm) |
| --- | --- | --- | --- |
| 20×5/shared DAT8 | 保持到计划释放 | 保持到计划释放 | 199.208 / 193.499 |
| 5×10/shared DAT8 | 保持到计划释放 | 保持到计划释放 | 201.135 / 200.806 |
| 5×10/普通DAT2 | 第360帧脱手，计划420帧释放 | 未抓起 | 186.197 / 7.723 |

5×10/shared8在180–420帧两指最小法向载荷0.336/0.570N，840–1080帧0.932/0.755N；
没有无载荷帧，之后按计划释放，图像和最终折叠形状亦已核对。tracked patch相对手
运动最大6.292/3.260mm，包含布片形变，不直接等同接触点滑移。全程最多连续2次
请求非零运动而alpha恰为零，没有持续锁死；第二段最后outer最大anchor/trial间距
2.384mm（1028帧owner38），说明成功不等同所有内层误差消失。

普通DAT2失败组：
- 与shared8从第183帧开始分叉。第300帧两指最后alpha0.339/0.792，抓取布片
  最后anchor/trial最大差1.059mm。随后载荷减弱，第360帧起两指都为0，布片下落；
  此时两指alpha均1，不是脱手时持续DAT锁死。
- 对同一保存的几何/trial/plane cap重放2/4/8/32轮，逐位复现原2轮结果。
  第292帧一指alpha0.297284→0.328968，其余受限布片1.699900mm线性剩余不变；
  8和32相同。第195/302帧即使32轮也不改变受限量。因此不能把已进入失败轨迹
  后的受限状态解释为单纯传播尚未完成，也不能声称多轮DAT能从任意失败状态恢复。
- 普通DAT2下5×20、10×10第一段都保持到420帧。5×20在186/187帧各出现一帧
  单边无载荷但恢复；两组第420帧两指载荷分别0.456/0.404N、1.116/0.555N。
  这说明原5×10失败对有限求解预算和DAT改变的轨迹敏感，并不证明某一笔摩擦力、
  PCG残差或半平面误差是唯一成因。首次滑移的完整力/速度因果仍未钉死，未冒称修复。
- 本测试为固定关节目标重放，第二次并非根据本次布形重新规划。普通2轮第600帧
  指定布片距保存的规划源位置34.725mm，shared8为12.985mm，20×5为9.610mm。
  第二次未抓起不可作为独立的DAT锁死证据。

分析脚本build/analyze_franka_budget.py，原始分析build/franka-5x10/analysis.json；
对照页results/franka-5x10/index.html、summary.json、metrics.png和comparison.mp4。
视频三列分别20×5/DAT8、5×10/DAT8、5×10/DAT2；10.55秒、20fps按物理时间，
固定相机聚焦布/夹爪，未修改模拟。已检查300/360/960/1260帧及视频可解码信息。
渲染初次使用不存在的Model.n属性报错，改为真实rest长度后重新生成完整视频；
早期失败渲染未用于结论。Ruff/format/diff检查通过，无生产改动，未提交。
当前问题的验收结论限于该固定输入：5×10配合新8轮DAT能完成两次抓取和折叠释放；
普通DAT2的低预算失败保留为已复现限制，不因新8轮成功而声称其底层成因完全解决。

### 2026-10-24 DAT导致Franka脱手的因果追踪
用户要求“研究dat如何造成脱手”，继续5×10普通两轮失败的未决问题。
- [x] 捕获183帧首次分叉的逐次acceptance，量化同一输入下截断的直接差别。
- [x] 追踪布/指头相对运动、提交速度与接触载荷，区分累计影响与脱手瞬间。
- [x] 用固定PCG预算、仅改变DAT轮数时段的干预验证因果，并记录不能证实的部分。
范围：诊断实验与证据，不修改生产算法。参照dual-state-dat数学、shared实验合同、
原5×10抓取结果；完整LP和不安全的绕过DAT不属于本次测试。

本轮完成因果干预诊断；生产源、参数、数学定义未改。新增测试
`tests/motosim/probe_dat_grasp_cause.py`：记录逐outer的anchor/trial、body pose、
DAT因子与接触行/权重/历史；预先捕获两种轮数图，按固定帧窗口选择，非解依赖回退。
所有测试outer5/inner10、dt1/120，输入同前，第一抓取测到420帧；GPU诊断拷贝及
CPU导出不计时。输出`build/franka-dat-cause/`，各report无数值错误。

- [x] 捕获183帧首次分叉的逐次acceptance，量化同一输入下截断的直接差别。
- [x] 追踪布/指头相对运动、提交速度与接触载荷，区分累计影响与脱手瞬间。
- [x] 固定PCG预算、仅改变DAT轮数时段，做干预并记录不能证实的部分。

| DAT轮数干预 | 首次抓取结果 | 第300帧布片高度(mm) | 420帧两指法向载荷(N) |
| --- | --- | ---: | --- |
| 全程2 | 360帧开始脱手 | 186.197 | 0 / 0 |
| 全程8 | 保持到计划释放 | 201.135 | 2.153 / 0.903 |
| 只在183帧使用8，其余2 | 保持到计划释放 | 198.618 | 0.941 / 0.484 |
| 240帧起使用8，之前2 | 保持到计划释放 | 192.064 | 2.665 / 0.415 |
| 300帧起使用8，之前2 | 305帧起两指无载荷，提前脱手 | 186.194 | 0 / 0 |

两组恒定轮数positions/poses/joint_states均逐位复现前一轮对应轨迹到420帧；
单帧干预与2轮前缀到182逐位相同，240/300干预前缀分别到239/299逐位相同。
单帧干预183和184的全部几何及因子与全程8轮逐位相同。载荷求和因诊断接触行
顺序可有约1e-6N差异，不把记录归约最后位不同当作物理路径分叉。

首次分叉的具体约束链：
1. 183帧第3个outer进入DAT时，before/trial/body_trial完全一致，已有接触状态
   按行内容排序后也完全一致。差异只出现在soft顶点83；两指接受率都为1。
2. 来自布自接触的41→82→83依赖。82第1轮为0.2720292，第2轮已为1；83第2轮
   使用的却仍是82第1轮值，受EE `[42,82]–[83,124]` 的82–83跨侧界限制。
   gap0.4491296mm，opening82系数+0.3826342mm，closing83系数-0.8730395mm，
   gamma0.9。由此83第2轮alpha0.58222365，第3轮0.62500387，3–8轮完全相同。
   第3轮的新限制来自43–83，故不是可全接受但被无穷循环冻结。
3. 单次直接位置差为41.7524μm（向量[14.842,-37.774,9.802]μm）。在当前
   有载荷的布–指接触法向上分量36.426μm，切向模20.406μm；并非只动法向。
4. 下一outer接触行从76变77，新增一条 `[42,84]–[83,124]` 布自接触；其该轮
   dual更新后法向载荷0.044841N。同时既有接触的权重、法向和力改变：例如
   `[83,84]–[1973,1974]` 的历史力向量差约0.030704N。此力差是下一轮求解+
   dual后的结果，不冒充仅刷新几何瞬间的独立力差。
5. 该帧结束最大位置差36.930μm。由dual_state.commit的
   velocity=(anchor-old_q)/dt，两组此前帧完全相同，因此最大速度差4.4316mm/s。
   下一帧预测、anchor几何刷新、trial装配和摩擦历史继续反馈。

实际后续：相同布片在手坐标中的两组位置差从183帧0.01193mm，184帧0.2143mm，
240帧0.6343mm，260帧2.810mm，280帧6.013mm，300帧19.530mm。2轮组300帧只剩
2条有载荷的指头接触，支持soft点42/82/83；8轮组为15条，支持更多布片点。
2轮组359帧尚有2条，360帧两指载荷归零。frame300失败组的最终DAT仍可带来
接触切向trial/anchor差最大0.391mm，但同状态多轮的旧重放不能消掉全部限制；
此现象不能证明它是唯一的持续驱动原因。

结论范围：DAT有限轮传播的滞后是这次最初几何分叉的确定来源；小几何差经后续
接触/摩擦和提交速度反馈改变夹持形态，最终形成不同脱手结局。不是“脱手瞬间
alpha=1，所以DAT无关”，也不是“2轮必然累计卡死、8轮必然修好”。只改183一帧
即可保住第一抓取、300帧才改反而更早脱手，直接反证后一种简单归因。
当前5×10夹持对这一局部扰动敏感，属于未解决的稳定性限制；尚未把后续放大的
唯一来源分离到某一笔摩擦、接触切换、材料响应或某项求解误差。没有宣称修复。

证据：`build/replay_dat_grasp_first.py` 在同一保存系数重放1–8轮，逐位复现第2轮；
`build/franka-dat-cause/first-bound.json`及bounds183/trace-0183.npz；
`build/analyze_dat_grasp_cause.py`与analysis.json；
`results/franka-dat-cause/index.html`含5组曲线及300/360/420帧图，已视觉检查360/420。
分析脚本首次遍历183帧短录制时误访问300帧，随后限定完整场景再重新生成，
失败分析未用于结论。Ruff、format、git diff --check通过。未提交、无生产修改。

### 2026-10-24 两轮DAT脱手是否为系统性限制
用户要求查清具体原因，特别是“是不是系统性地两轮就无法规避”，不能止于传播滞后。
- [x] 区分有限两轮映射的必然局限与这次脱手的必要条件，核对是否每outer重新从零。
- [x] 同状态比较2轮与充分传播的截断误差，定位滑移扩大阶段的直接贡献。
- [x] 用3/4/更多轮及干预对照检验是否随传播改善单调恢复抓取，并追踪切向/法向响应。
- [x] 明确哪些机制已被数据证实、哪些仍未排除，不将轨迹敏感性当完整解释。
继续依据dual-state-dat数学和shared实验合同，只做隔离诊断，不修改生产路径。

本轮进一步定位结果（未改生产算法）：
1. 每次RetainedDAT.advance都会initialize/prepare，Previous从0开始；多个outer
   不等价于对同一固定半平面继续传播。原数学两轮是可行性预算，不保证完整保留
   已可行的共同运动，也不保证有限时间内所有相对运动一致。
2. 扩展隔离探针：同一次几何初始第一轮结果复制到独立Next/Previous/Factors/
   BodyFactors，重放2/3/8/32并记录，不改变真实接受。影子调用仅重复幂等候选count
   发布；实际轨迹positions/poses/joint_states逐位复现原两轮420帧，影子2所有
   记录逐位等于真实因子。新增pre-refresh输出记录包含身份、几何、历史和直接
   GPU ContactInputs；没有用离线推导代替实际装配输入。
3. 在真实两轮轨迹180–360帧181×6=1086次接受里，217次两轮尚低于同状态32轮
   参照（差>1e-6）；按acceptance 0..5分别146/46/13/9/1/2次。3轮还有131次、
   8轮1次低于32轮；统计不声称32对任意状态都严格收敛。额外可接受软体位移
   max4.177mm，抓取patch max4.167mm。最大问题集中于预测后的第一次接受，
   最后outer大多已追平。因此不能主要解释成“最后提交一直被截住”。

关键同状态240帧：原两轮和只改变本帧预测阶段的8轮，进入DAT的before、trial、
   body状态逐位一致，输入接触ids/weights/history按行内容排序逐位一致。
   保存coeff重放精确复现两轮；第4轮起全场1989个接受率均为1，4..16逐位相同。
   这证明该trial在现有保守DAT界内已可完整接受，两轮制造的是额外截断。

| 传播轮数 | 布42 | 布43 | 布83 | 布84 | 指头8 | 指头9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | .248933 | .235363 | .239202 | .288396 | .338420 | 1 |
| 2 | .408077 | .383995 | .392174 | .446802 | .581656 | 1 |
| 3 | .698750 | 1 | .671573 | 1 | .737157 | 1 |
| 4 | 1 | 1 | 1 | 1 | 1 | 1 |

实际依赖链包括指头9(owner1988)→布124/125→布42/43/83/84→指头8(owner1987)。
124第一轮.158161、第二轮1；42第二轮仍使用124旧值；指头8第二轮再使用42
第一轮.248933，第三轮用42第二轮.408077。多条约束共同取min，有效限制行会变，
不能将整场简化成唯一链；但此链已展示真实夹持中跨越两轮的依赖。
两轮后布42/43/83/84相对trial滞后约1.45–1.52mm，指头8中心滞后约1.03mm，
指头9完全接受；第一装配的接触anchor/trial切向差最大约1.302mm。

具体力学放大机制已定位到几何及身份/历史更新：
- 同一关键物理特征key[1940,1987]，即指头顶点1940—布边42/43，两种几何
  下法向分别(0.05016,-0.72661,0.68521)与(0.02410,-0.99254,-0.11949)，夹角50.17°。
- 两轮下，此当前特征由上一帧 `[42,43]–[1939,1940]` 边–边接触继承历史；
  充分传播时，由上一帧 `[1940]–[42,43]` 顶点–边接触继承历史。通过各自运行
  本帧contact_slots_0匹配源slot核对，不能跨运行比较slot数字，因为分配顺序不同。
- 发布后的法向历史0.01775288N vs0.22198153N；当前法向响应0.0342700N vs
  0.2238337N。历史项变化0.20422865N，罚项变化反向抵消约0.014665N，净法向
  响应差0.189564N。这条接触的力削弱主要不是罚刚度变化，而是几何重分类后
  继承源改变；两边该行kn都1600N/m。
- 在PCG尚未运行前，直接GPU ContactInputs汇总夹爪施加到soft的竖直分量：
  两轮0.63763446N，充分传播0.76010036N，差0.12246591N；不是用最终历史力
  冒充装配RHS。单条接触GPU力差约0.202N。总体法向载荷和仅相差约0.00038N，
  说明总法向载荷一个标量掩盖了接触位置/方向和力分布的明显变化。
- 离线按生产force表达式重建的最大单分量误差两组为3.20e-5/2.35e-5N；
  本次汇报采用GPU实际值。双更新重建最大误差9.31e-5N，只作诊断一致性验证。
- 后续outer虽大多把anchor追回trial，却已经用临时错位的几何更新了接触特征、
  法向、历史与trial。这些非可逆状态更新不会因最后alpha=1自动撤销，随后影响
  提交速度和下一帧动力学。此处“错位”指相对于同一步可完整接受的trial，不是
  断言DAT输出相交或slot内存出错，也不把历史继承政策自行定性为实现bug。

干预：全部outer5/inner10，第一抓取420帧，所有report error0。
| 测试 | 抓取至计划释放 | 420帧两指载荷(N) |
| --- | --- | --- |
| 全程2 | 否，360帧起两指0 | 0 / 0 |
| 全程3 | 是 | 1.066 / 1.119 |
| 全程4 | 是 | 1.081 / 1.220 |
| 全程8/16/32 | 是，positions/poses/joint_states三组逐位相同 | 2.153 / .903 |
| 仅预测阶段8，outer仍2 | 是 | 1.113 / 1.145 |
| 仅outer阶段8，预测仍2 | 是 | 1.510 / 1.028 |
| 原失败轨迹240帧起，仅预测阶段8，其余仍2 | 是 | .645 / .532 |

数学核对另用正间隙四节点共同平移链，alpha_new=[1,min(1,.1+alpha_old[:-1])]。
两轮结果[1,1,.2,.2]、四轮[1,1,1,1]，每轮均满足原不等式，完整共同平移也可行。
这说明两轮破坏共同运动一致性不是必须依赖浮点误差、非线性材料或PCG没解准；
但不意味着每次两轮都会脱手。真实抓取结局仍受运动、几何和预算影响，先前
“仅183一帧8轮其余2轮也成功”仍成立。更长依赖/环也不能保证3/4/8固定轮数足够。

本轮诊断结论：固定零起点两轮存在系统性额外截断，真实夹持链上产生差速运动，
使接触几何/历史在装配前失配，具体削弱承载分布并推动滑移。不能用最终alpha=1
排除该机制，也不能把提高PCG inner当作消除该几何近似的保证。该系统性限制未
修复；任务是查因，未修改生产contract/math/实现，没有承诺任意场景不脱手。

证据目录build/franka-dat-systemic；同状态统计same-state.json，GPU输入核对
verified-response.json，240帧限制链prediction-bounds.json；脚本
build/analyze_dat_systemic.py、compare_dat_prediction.py、verify_dat_response.py、
replay_dat_prediction.py。results/franka-dat-systemic/index.html汇总逐项证据。
测试侧改动仅probe_dat_grasp_cause.py；没有性能结论，未提交。

### 2026-10-24 从1提案与有限预算安全接受的设计讨论

- [x] 核对零起点的原始动机：第三方限步不能撤销已经依赖的开启运动。
- [x] 给出保持有限预算安全输出的方案及成本边界。

用户本轮要求思考方案，未要求实施。建议将上界提案U从本轮plane caps开始，
使用缓存半平面检查完整U是否可行；通过则直接接受，否则可作有限轮向下传播。
另保留原零起点单调映射得到的可行下界L。预算结束必须检查完整U；通过发布U，
否则发布完整L。不可逐owner混合U/L，因为这可能取消其他owner所依赖的开启量。
两套因素共用几何/候选/系数，额外成本是因素存储、bound计算和可行性归约；
尚无计时，不能承诺与原两轮等速。首次caps证书可复用几何生成后的缓存系数，
但必须等待所有caps完成，不能以尚未确定的开启cap做证书。

这不是对任意局部问题的最终高效解决：整world证书失败时接受L仍可能过度截断，
任意固定两轮上界传播没有自动可行保证；不声称存在无需传播或检查的通用改法。
完整LP、分量构建、全系统统一缩步均非本方案要求。现有刚体曲线保守界、候选
覆盖、FP舍入和原数学假设继续适用；没有新增生产路径、修改合同或关闭原缺陷。

用户追问原初衷的实际例子：查9b72057中motosim-migration记录及现存
tests/motosim/check_relative_dat.py，第三方阻挡验证实际为人为设置cap的点—三角形
与链式合成测试；真实抓取及sandwich只有零起点新路径通过的记录。没有找到真实
场景“从1固定两轮导致穿透”的配对复现。因此不能把第三方风险的数学例子表述为
已在Franka/sandwich中观察到的故障；实际触发频率及两轮是否不足仍待专门检验。

### 2026-10-24 从 caps 两轮的真实输入复核

用户授权执行同输入实验。独立合同 dat-upper-start-experiment.md。
- [x] 真实 Franka 输入比较零起点 L2 与 caps 起点 U2。
- [x] 逐条检查原缓存约束，统计违反与首次修复轮数。
- [x] 保存限制链和实际数值，区分证书违反与真实几何穿透。
- [x] 核对生产轨迹未改变，汇报证据边界；不改生产路径。

完成首抓取420帧，5outer×10PCG，每帧预测接受加5次outer接受，共2520组真实输入。
生产始终运行原零起点两轮；上界影子复用现有GPU relax_program(count=False)，
Next初始化为已完成的caps，每两次映射才计作U2，不使用prepare第一轮零起点结果。
影子所有因素输出独立，不改I/F/几何/历史。另从真实L2继续30次映射得到L32。

| 接受量 | 违反原缓存约束的接受次数 | 最大证书缺口 |
| --- | ---: | ---: |
| L2 | 0/2520 | 0 |
| U0=caps | 883/2520 | 5.854055mm |
| U1 | 186/2520 | 1.571395mm |
| U2 | 31/2520 | 0.033945mm |
| U3 | 1/2520 | 0.003264mm |
| U4至U32所测轮数 | 0/2520 | 0 |

严格按FP64 gamma*g+c_a*alpha_a+c_b*alpha_b<0计失败，不放宽阈值。U2的31次
均超过1nm，其中29次超过1um；涉及28个物理帧，全部在194至292帧，属于真实夹持
阶段。首次可行轮数0/1/2/3/4分别1637/697/155/30/1。未证明任意场景四轮充分。
同一输入U2可行且比L2多接受软体运动的情况169次，最大额外运动4.176718mm
（f297预测，顶点41）。f240预测U0已可行，U2全1，L2仍将指头8限为.581656、
布42/43/83/84限为.408077/.383995/.392174/.446802。

真实例一，f255/o1：指头9(owner1988)第一轮被与布83的双闭合条件限为.730600；
第二轮布84因此从.305304降到.285669；指头8(owner1987)第二轮仍据旧布84接受量
取.614897，第三轮才降到.597568。对应VT[1940,42,43,84]约束c=(-1.200674,
1.059646)mm，g=.460862mm，gamma=.9；U2缺口.020806mm，U3剩余正值1.28e-10m。
这是实际夹持的“另一指头→布→本指头”限步依赖，不再是人为外部cap例子。

真实例二，最大缺口f259预测：布126第一轮限为.701066；布84第二轮由1降为
.805465；布83第二轮仍为.881148，第三轮才降到.865403。EE[42,83,84,124]中
83—84条件第二轮缺口.033945mm。真实例三f260/o1：指头9→布84→指头8→布42，
第四轮才完整满足约束，第三轮最差缺口.003264mm。

独立NumPy定向FP32算术回放全部U1/U2/L2，7560次完整向量检查与GPU逐位一致。
上界单调下降、下界上升、L32<=所有已测上界、范围和caps检查全部通过。物理布
位置、刚体姿态、控制、关节状态和关节误差与先前plain2基准逐位相同；诊断载荷
归约存在最大3.8147e-6N差异，不能称所有诊断数组逐位相同。

产物build/franka-dat-upper-start/{summary.json,acceptances.jsonl,verification.json,
rows-0001.npz至rows-0420.npz,trajectory.npz}。每帧raw保存所有活动行与owner、系数、
gap、caps、上下界和原几何。实验脚本tests/motosim/probe_dat_upper_start.py；独立
分析tests/motosim/analyze_dat_upper_start.py。复现使用PYTHONPATH=src:. .venv/bin/python，
前者--output <新目录> --frames 420，后者传结果目录；默认输出拒绝覆盖。

结论边界：真实输入已证实U2有限传播有证书失败，但未将U2发布到物理轨迹，故
没有宣称实际发生几何穿透或长期抓取成功/失败。四轮只对此批旧路径输入成立，
不能直接当作新路径四轮全场景保证。没有性能测量、生产修改或提交；原两轮
保守截断问题及上界实际接入验证仍open。

### 2026-10-24 寻找上界两轮违规的实际严重后果

- [x] 在隔离真实场景发布上界两轮，与上界四轮/原零起点对照。
- [x] 找到违规到几何或运动后果的证据链；若没有，明确报告未找到。
- [x] 保存可复核轨迹/关键帧和具体输入，不修改生产路径。

实际严重例子为新增六箱体落地物理测试，不是旧Franka轨迹或人为cap反例：六个
0.1kg、6×6×4cm动态箱体，相邻初始间隙1mm，最下端离地10cm，从静止受重力
9.81m/s²下落。dt=1/120s、5outer×10PCG、RF开、刚体mesh DAT开、接触k1600、
beta1000、摩擦.7。纯刚体mesh没有本仓库支持的线搜索路径，三组统一关闭；首次
误设linesearch=True在构造阶段被正常拒绝，未产生运行数据，保留setup目录。

| 方法 | 完成情况 | 独立FP64箱体SAT检查 |
| --- | --- | --- |
| caps起点两轮 | 完成16帧，第17帧error48停止 | 第3/4箱实际重叠1.698360mm |
| 零起点两轮 | 完成120帧，error0 | 全部逐次接受无重叠，最小相邻gap .018148mm |
| caps起点八轮 | 完成120帧，error0 | 全部逐次接受无重叠，最小相邻gap .018112mm |

强因果核对：caps两轮与八轮在前16帧的positions/poses逐位相同；第17帧预测
DAT的before、trial、body_before、body_trial、caps全部逐位相同。底箱plane cap
为.4090143。两轮最终六箱alpha=[.4090143,.5509253,.69377846,1,1,1]，八轮为
[.4090143,.5509253,.69377846,.8374106,.9827863,1]。两轮只传至第三箱，第四箱
仍完整下落11.556059mm，第三箱仅下落约8.05234mm；原1.805358mm间隙被耗尽后
互穿1.698360mm。独立SAT在两个箱体所有面法向与边叉积轴上确认重叠，不是仅
检查保守半平面。八轮同一预测接受保留该对gap约.1805mm。这个坏anchor已经
在第17帧预测阶段发布，随后首次outer遇到不分离几何并锁存32，最终还累积16，
返回error48、禁止整帧成功提交；没有把失败内部状态伪称成功物理帧。

原Franka真实1260帧也完成隔离上界发布测试：全程caps两轮error0，但99次接受
违反缓存约束，最大.854387mm。对已保存到1059帧的违规软体候选做独立线性CCD，
259个候选检出8条穿越记录（含正反顺序重复EE，不能当8个独立事件或全程总数）。
第998帧预测，顶点118穿过三角形[162,163,204]内部，t=.9670724254，三角形
两个参数=.1089783074/.0708633169，几何残差5.31e-19m；起点真实面间距.251398mm，
终点已越过8.559793μm。该小事件不夸大为毫米级宏观故障。

Franka因果干预：1..997帧仍caps两轮，从998帧起caps四轮。至997帧物理positions、
poses、controls、joint_states逐位相同，998预测before/trial/两类body状态/caps
也逐位相同；上述VT穿越消失。离线同状态复算三轮即消除该VT穿越，但当次所有
约束要到八轮才全部通过；四轮不是普适保证。干预组也完成1260帧error0，仍有
12次缓存违规，最大.118390mm，不宣称整个干预轨迹无穿透或全部问题已修复。

实现均为隔离脚本：run_dat_upper_start.py实际发布上界；run_dat_stack_drop.py
构造箱体、逐次接受读取真实pose并作SAT；check_dat_upper_collision.py对soft
VT/EE线性轨迹构造三次共面多项式求根后检查内部参数，已用已知t=.5的VT/EE
穿越和VT外部错过作独立sanity check。该CCD不覆盖刚体曲线或未枚举候选。

产物build/dat-stack-drop/{upper2-run,zero2,upper8}包含model、逐帧完整trace、
trajectory、diagnostics、report。build/franka-dat-upper-live/{two,repair998}包含
两折轨迹和违规trace；first-crossing.json、repair-verification.json记录同输入
反事实及真实干预。results/dat-upper-consequence/index.html及stack-impact.png
展示真实箱体坐标和接触面放大图，summary.json保存同输入检查。已人工查看PNG。
复现脚本均用PYTHONPATH=src:. .venv/bin/python；箱体参数--start caps/zero、
--passes 2/8；Franka --schedule 1:2 或 1:2,998:4。Ruff/format及git diff --check
通过。没有性能结论、生产修改或提交；安全上界接受设计仍未接入。

### 2026-10-24 夹持穿透导致错误法向

- [x] 构造双指夹持穿透的实际场景。
- [x] 读取穿透后真实物理接触法向，排除表示顺序影响，验证是否错误。
- [x] 保存相同控制对照、几何与法向可视化，说明因果及局限。

依据独立合同 dat-upper-start-experiment.md；不改生产路径或关闭错误检查。

已复现：两只运动学mesh夹指夹起4cm、0.1kg动态箱体，向右0.3m/s搬运，右指
碰到固定mesh挡板。两个目标保持相同位移及间距；各刚体独立DAT，无连接两指
的关节。dt1/120，5outer×10PCG，RF开，linesearch关（当前纯刚体mesh路径不支持），
contact radius2mm、margin10mm、k1600、beta1000、friction1。先夹紧、抬高10cm、
水平搬运，预设f=230开始撤回；没有注入cap、trial、穿透，也不屏蔽报错。

第226帧预测接受首次穿透：caps两轮与八轮前225帧刚体姿态逐位相同，本次before、
trial、body_before、body_trial、caps也逐位相同。刚体顺序payload/left/right/wall，
两轮alpha=[5.038270e-6,1,9.529630e-7,1]；八轮将left改为.559388，其他相同。
挡板限制右指→右指限制物体→物体限制左指需要更多传播。两轮让左指完整前进
2.5mm，物体只移动约12nm。顶点1与左指三角形[12,15,13]的真实有向面距从
+1.5538409mm变成−.9461418mm；八轮为+.1553893mm。投影严格位于三角形内部，
独立FP64箱体SAT同时确认.9461413mm体积重叠。

读取下一次owner.refresh后、PCG前真实slot/state及ContactInputs：同一个VT、
同样顶点顺序，payload权重+1，finger权重之和−1。法向从
[1,1.4851e-8,1.4861e-6]变为[-1,2.6288e-7,3.2280e-6]，点积约−1。
ContactInputs该项对payload力为[-.1112193,-.000795154,.11121718]N，水平向左
进入指头内部；八轮同一接触力[+.28539366,-.00389911,+.28537822]N、法向朝右。
这是单项接触力，不是物体合力。body_local.project_contact确认装配累加J^T f，
符号没有再次反转。原因是mesh最近点法向不包含固体内外符号：点越过面后会
换向；不是slot排序或历史重键导致的表示翻转。

最终三组均完成300帧，无报错。caps两轮三对夹持/挡板SAT最深重叠13.398928mm，
末帧仍约5.089mm；caps八轮与原零两轮逐次接受三对SAT最小gap分别为.759818μm、
.760395μm，没有重叠。只证明这个场景，不声称八轮任意场景安全。
此前探索的“不撤回、一直压向墙”版本单独保留：caps两轮第260帧报错，八轮
300帧约.131mm重叠，原零两轮第296帧报错并约.134mm重叠。持续不可达目标下
对照也存在另一个长期几何失效，尚未定位，不将其掩盖或冒充已修复。撤回时间是
统一预设运动，不依赖运行结果；首次穿透226发生在撤回之前，两版输入完全一致。

复现：PYTHONPATH=src:. .venv/bin/python tests/motosim/run_dat_clamp_wall.py
--output build/dat-clamp-wall/retreat-upper2 --retreat-frame 230；对照增加--passes 8
或--start zero。报告脚本tests/motosim/report_dat_clamp_normal.py核对同输入、
同VT、法向点积、三角形内点及力的方向，并生成results/dat-clamp-normal下图、
300帧完整姿态投影视频（4倍慢放）、网页与evidence.json。PNG已人工检查；Ruff
及git diff --check通过。PhysicalTrace仅增加可选responses捕获，生产源码未改。

### 2026-10-24 清理弃用的DAT路径

用户确认生产沿用零起点、多轮传播、caps仅作上限后要求清理旧路径/无用代码。
- [x] 删除完整图LP、PDHG与重复仿射实验实现，以及生产开关/几何特化/工作区。
- [x] 删除上界起点执行脚本；保留结果证据，将夹持场景转为零起点生产回归。
- [x] 保留当前有限轮实现、shared驻留优化实验、关节IPM与线搜索，清理引用和合同。
- [x] 重新构建受影响AOT核，验证传播数学/场景回归，记录清理规模。


清理完成：删除23个弃用源码/实验/合同文件，原合计3364行；逐文件清单保存在
build/dat-cleanup-removed.json。普通DAT生产调用链删除dat_graph参数、分支、
DatGraph工作区、graph_prediction_geometry_program、publish_first特化与对应
kernel声明；测试和性能入口移除该选项，不保留兼容转发。原有限轮refinement、
shared驻留实验、joint_dat和线搜索保留。原法向翻转视频/原始trace保留，旧命令
仅为历史记录；上界起点执行和绘图脚本已删，不再是可执行算法路径。

run_dat_clamp_wall.py现在直接使用Simulation的dat_max_passes，不替换接受器，
没有起点开关，默认碰挡板后撤回，逐次接受独立SAT断言无夹持穿透。原完整LP
与专用几何的15个过时AOT变体也从本地manifest与库文件清掉。

验证结果：
- 受影响10个AOT变体重新生成TIR并检查指纹全部unchanged，保留原二进制；
  本次清理没有改变这些核的运算、寄存器、shared或启动行为，不另报推测测速。
- check_dat_refine.py通过2/3/8/32轮逐位等价、单调性、W2/W8、随机VT/EE、
  分组owner、候选重排、刚体DAT关闭和capture输入改变检查。
- check_dat_prepare.py通过W1/W8初始化、plane caps及刚体DAT开关。
- 夹持回归2轮和8轮均300帧无错误/无SAT重叠，最小gap分别.760395μm、
  .759818μm；2轮全部301组刚体姿态与清理前retreat-zero2逐位一致。
- check_mixed_linesearch.py通过mesh/primitive两类混合装配与图回放，独立
  方向功最大误差5.1094e-9J。
- shared实验重新编译三种缓存尺寸；check_dat_shared.py通过2/3/8/32轮、
  缓存外覆盖、W8与随机候选的逐位等价检查。并未借清理将它改为生产默认。
- src/tests compileall、改动文件Ruff、git diff --check通过；src/tests及当前
  contracts/math不再有dat_graph、publish_first或已删实现的引用。

build/dat-cleanup-*.log与dat-cleanup-verification.json保留验证证据。未提交，
未清理用户其他在途改动。先前持续不可达夹持目标下的长期几何失效仍open；本次
只删除弃用路线，不把正常撤回回归通过称为修复该独立问题。

### 2026-10-24 核查关节IPM与多轮DAT兼容性

用户询问多刚体IPM DAT能否兼容多轮DAT。只读核查，不授权改算法。
- [x] 核查配置、调度、发布及支持域。
结论：当前是互替的两个接受器。DualStateLocalPCG.advance_anchor在joint_acceptance
存在时调用IPM并直接return，不执行普通传播；install明确拒绝joint_dat配非默认
的dat_max_passes。JointAcceptance初始化也拒绝soft/self mesh接触，限定单浮动
revolute树的sphere/capsule-static-plane。普通多轮接受是perbody alpha，而IPM
发布沿关节路径的状态，直接前后串联不保持两套约束。此次清理保留两个现有组件，
没有实现混合接受或把IPM作为普通多轮内部的一轮。跨组件联合接受仍未实现。

### 2026-10-24 固定参数的关节接受块提议

用户提出固定mu的IPM/FB-AL作为普通多轮DAT中的一个单元，避免嵌套完整求解。
- [x] 核查当前稠密接受核的迭代边界与固定参数方法的区别。
当前dense_acceptance_program每次初始化共享x/slack/lam，内部max_iter=60，
预测校正与分解封装在同一次调用。要实现该提议必须把局部状态跨传播轮保留，
每轮只推进固定少量更新，而非每轮重新调用完整现有求解器。固定log-barrier mu
不等于直接变为AL；FB平滑与扰动互补可建立联系，但需要明确参数约定/尺度。
mu固定也不意味着加权Jacobian/Hessian固定或能无条件复用分解。统一块迭代的
设计可研究，但有限次不精确更新尚无原零起点DAT的逐轮可行性保证，不能未经
证明和原行几何检查就用于anchor发布。本轮只分析，未改生产实现。

### 2026-10-24 固定参数关节块：授权实验

用户“做”：按固定参数、每传播轮一个局部更新，取消嵌套完整IPM求解。
- [x] 复用当前GPU分解，保留轮间原始/对偶状态；显式区分barrier mu与AL罚参数。
- [x] 测试固定轮数下完整米制几何可行性、目标偏差、GPU成本及解析边界案例。
- [ ] 在可行性通过后测试闭环关节与跨块传播；若未通过则记录阻塞，不发布不安全anchor。
- [x] 保持普通零起点DAT和生产默认不变，独立实验合同记录所有参数与限制。
参考：joint-dat-acceptance、dat-gap-accuracy-experiment、implicit-ipm-dat-experiment。
先测固定barrier单步版本；不将其称为已等价FB-AL。使用现有归一化约束及原目标，
mu是该归一化系统的slack*lambda，而非米或接触罚刚度。

实现/验证结果（固定参数关节块）：
- [x] 共用acceptance_program与已有panel Cholesky/solve；生产factory签名不变。
  实验固定mu每轮一次分解/回代、保留shared x/s/lambda；去除预测校正内循环。
  固定罚参数AL和同步投影互补Newton另置tests/motosim/joint_al_gpu.py，复用同一分解宏。
  两者均直接读取outer已有H/G与包络，不重做物理接触搜索或装配。
- [x] 12个真实G1困难快照+4个独立解析例；每种参数2/4/8/16/32轮，GPU运行。
  mu=1e-2/1e-4/1e-6；AL与互补尺度rho=10/1000/100000。不按场景手动删行。
- [x] 20outer×5PCG，joint_dat默认预测+最后outer接受，G1原生球/胶囊，关闭自碰撞；
  dt=.02/.04、各100帧闭环。现有完整IPM与固定mu=.01/8轮均完成，无发布错误。
- [ ] 跨块/刚柔共同传播未接入：固定轮局部工作状态不逐轮可行，不能直接交换并发布。
  这是实际未满足条件，不是修改合同接受不安全更新。

数据：build/joint-fixed-parameter/summary.json，三类replay.json及每组g1-*/trace.npz。
固定mu=.01、8轮所有16快照通过最终检测gap证书，但无约束方向也会受盒barrier抑制：
解析例本应为1的自由控制仅约.905，收敛更多轮仍有该偏置。真实G1快照的加权位置差
上界60–542mm（只是上界，不是实测位移差），目标差也非零。减到mu=1e-4/1e-6时8轮
各14/16通过，真实G1分别有4.557/13.647mm原始负gap；因此不能仅用小mu消除偏置。

直接投影AL每轮不精确Newton再更新乘子，在1D线性界也会出现往返跳动。
同步互补Newton用当前lambda的曲率并恢复同一步的dlambda，解析线性问题改善，
但rho=10/1000/100000、8轮仍仅12/9/7个（共16）通过；真实G1分别9/6/3个（共12）。
rho=10/8轮闭环到第13帧证书失败，候选最小包络gap=-12.263mm；已完成12帧的anchor
最低点+2.626mm、关节scaled残差1.14e-7m。错误32禁止发布；失败运行不计算性能排名。
更多轮的可行数不单调，固定大rho不能替代可行性维护/全局化。

暖机后同一GPU的困难快照W=1，固定mu=.01/8轮约227us（原IPM约379us）；同步互补
rho=10/8轮约142us（该次对照IPM349us），均为完整一次局部核，不是每outer或整帧。
即便同步互补4轮接近100us，可行性仍失败；不把失败配置宣传为优化。
完整记录运行100帧，一次暖机+3次中位数：
| dt | 原IPM ms/frame | 固定mu=.01/8轮 ms/frame | 原IPM最低表面z | 固定mu最低表面z |
|---|---:|---:|---:|---:|
|20ms|1.924|1.877|-0.093mm|-0.753mm|
|40ms|2.097|1.826|+0.151mm|-1.733mm|
20ms差值在重复波动范围内，不能声称显著加速。记录成本包含在内，不与历史无记录
的1ms数据直接比；两条闭环轨迹不同也会改变后续工作量。没有修改生产timing ledger。

独立FP64 Newton/乘子oracle：四种解析边界案例、2轮控制最大差<5e-7；8轮mu=.01与
同步互补最大差<2e-7。mu=1e-6的退化二次界8轮出现2.75e-3控制差、1.202mm几何差，
在2mm尺度内但不满足严格控制逐步等价；单独保留该数值敏感性，未冒称全程高精度匹配。
原默认factory重新独立编译，16个快照Output/Stats与原生产二进制逐位一致（Stats的
快速接受方向尺度可为+inf，比较用array_equal而不是inf-inf）。生产check_joint_acceptance
通过解析QCQP、multiworld、graph/reset、关节与失败不发布测试。Ruff/compile/diff检查。

命令入口：joint_fixed_parameter.py build/replay --method barrier|al|complementarity；
check_joint_fixed_parameter.py；run_joint_fixed_parameter.py --mu .01 --rounds 8
（或--rho 10；不传参数为原IPM），--dt .02/.04，输出路径显式指定。
当前保留实验与证据，不启用生产新分支，不改普通零起点DAT，不提交无关变更。

### 2026-10-24 无Newton的统一有限传播

用户明确：完整耦合不等式、每轮minimal coordinate处理、FEM共用传播，不再Newton迭代。
- [x] 实现无Newton/无分解的完整凸包络统一更新，不重复物理装配。
- [x] 完成同一行含关节与FEM变量的小型混合问题、真实G1快照及闭环验证；低轮数失败。
- [x] 记录原始几何残差、接受运动和GPU成本；不以不动/失败配置充当性能成功。
- [x] 明确实验支持域和生产未接入部分，不改变现有默认。
采用二阶锥等价lifting及解析锥投影的原始-对偶传播，替代前一轮不对应要求的Newton单步。


实验结果（无Newton统一有限传播，2026-10-24）：
- 单CTA/world、128线程；FP32系数与原始/对偶状态驻留shared，最终原始几何证书FP64。
  SOC lifting精确表示已有凸二次包络，不重做接触装配；没有Newton、分解或线搜索。
  读取合并、shared矩阵补齐、4线程共同计算每行证书降低准备成本；未改变原生产默认。
- 12个真实G1快照、4个解析例、3个关节/FEM点混合例：mu=100，16轮已全部通过。
  GPU与独立FP64逐步oracle控制误差在测试容差4e-4内；混合例另外用真实sin旋转
  验证gap及重建关节连接点。FEM仅合成接受变量，不是完整FEM材料场景。
- 短快照通过不代表闭环成功。G1原生球/胶囊、20outer×5PCG、dt20ms、250帧：
  16轮在第40帧失败，候选最小gap=-4.351784mm；32轮第159帧失败，-2.123416mm。
  DetectionGap=2mm保持不变，失败候选禁止发布。每组暖机+3次从相同状态重跑，失败一致。
- 512轮完成250帧；最大scaled关节残差1.0454e-7m，实际最低表面z=-.897640mm。
  质心高度从.999585m降至.070718m，并非通过冻结机器人获得通过。完整轨迹与IPM不同；
  不将最终几何可行误称为已收敛到同一最优轨迹。
- 同GPU W=1困难快照，mu=100：16轮87.02us、32轮128.55us、128轮414.86us、
  512轮1564.69us；原IPM359.66us。是单次接受核，不是outer或整帧。
  最新完整记录运行中位数：512轮3.83053ms/frame，对照IPM2.03081ms/frame。
  计时包含相同记录开销；joint DAT在预测和最后outer执行，不是20outer每轮都执行。
- 同一个第159帧失败快照：mu=100/1000/10000，16/32/128轮均失败；FP64256轮
  才进入2mm容差，GPU512轮通过。GPU与FP64误差不足1e-5，失败不是FP32舍入。
  高mu使sigma增大，但tau的稳定步长分母同步增大；不能通过仅增大参数消除传播慢模态。
  在这套更新中，问题是有限轮耦合收敛速度，而不是已删除的分解成本。
- 先前mu100/32、dt40ms的125帧通过，不能抵消dt20ms长程失败。

开放结果：
- [ ] 在每次100us预算内，同时通过真实长程几何证书并兼容完整生产刚柔传播，尚未做到。
- [ ] 当前生产joint_acceptance仅支持单浮动revolute树与静态平面球/胶囊域；尚未接通
  FEM生成器和自接触。混合合成例只验证共同约束表达与求解，没有冒充生产集成。
结论：此无Newton实现不能替代当前生产IPM；不根据19个短快照通过就上线。
这不是对所有一阶传播算法的不可能性证明。保留独立实验与失败证据，生产默认不变。

复现实验：joint_fixed_parameter.py build/replay --method cone；check_joint_cone.py；
run_joint_fixed_parameter.py --method cone --mu 100 --rounds 16/32/512 --dt .02 --frames 250。
证据：build/joint-cone-propagation/{replay,mixed-oracle,failure-oracle,failure-gpu-oracle,
motion-summary}.json；final-cone16-dt02、final-cone32-dt02、final-cone512-dt02、final-ipm-dt02。
Ruff check/format、git diff --check通过；现有生产求解源码未因本次实验修改。

### 2026-10-24 允许多刚体分解的统一框架

用户要求：继续寻找办法，允许分解多刚体部分，但必须提供包含FEM、独立刚体、
多刚体及跨块接触的完整框架。
- [ ] 定义同一接受问题、块所有权、跨块约束、状态传播、最终发布规则。
- [ ] 验证固定几何/固定罚参数下的块分解复用，不每轮重复全局装配。
- [ ] 先用独立参考计算检查真实困难快照与混合约束；不把参考耗时作为GPU性能。
- [ ] 明确有限轮可行性限制、数据开销、生产未接入边界。
沿用数学算法开发skill。候选是sharing ADMM分裂：所有物体块并行一次二次更新，
所有接触并行解析锥/半空间投影，两个层次交替；没有每块内嵌完整IPM。
参考Boyd等ADMM综述sharing问题；具体几何转换与数值结果另行验证。

分块方案本轮结果：
- [x] 完整候选框架与独立数学推导已保存：block-dat-sharing-experiment.md。
  每树一个块、独立body一个标量块、FEM每点一个标量块；接触共享投影及乘子。
  不是保留旧DAT映射再串接关节求解器；旧映射逐轮可行性不能沿用。
- [x] 固定几何/罚参数下矩阵固定，关节块一次Cholesky、每轮回代，标量块除法。
  原始接触副本可解析消掉，只留一份共享乘子的两代值；对显式副本逐步等价检查通过。
  不复用PCG数值分解：接受问题的矩阵与PCG物理Hessian不是同一矩阵。
- [x] CPU FP64参考实现check_block_dat_sharing.py，SOC投影可行性/幂等性、两个关节块
  共同接触与整体求解的最终解一致性通过；混合例每轮对照显式副本。
- [x] 21个问题（12真实+4解析+3混合+2长程失败快照），rho=.1/1/10/100，16/32/64/128轮。
  rho100的16轮20/21通过；剩余原第159帧快照为-2.123637mm，128轮仍-2.069193mm。
  rho1/128轮该快照通过，但解析quadratic例仍失败，不能按案例挑参数拼成全通过。
  reference.json保存所有控制、目标、盒副本一致性与原始米制gap。
- [ ] 固定参数少轮数通用可行性未解决，GPU实现和闭环性能尚未验证，生产未接入。
  当前参考只证明框架与分解复用成立，不证明用户100us目标或全混合生产可用。
- [x] 数据/同步成本写入合同：SOC向量仍随非零二次控制数量增长；跨CTA接触每轮
  需要合法的更新边界，不能声称全场景shared驻留。没有cooperative全局同步。
命令：PYTHONPATH=src:. .venv/bin/python tests/motosim/check_block_dat_sharing.py。
输出：build/block-dat-sharing/reference.json。Ruff、diff检查通过。未修改生产源码。

### 2026-10-24 用户指定consensus、Newton与block Jacobi

用户明确要求外层consensus，不是sharing；多刚体局部Newton，剩余局部block Jacobi，
minimal coordinate消关节等式，固定线性接触约束LP。授权实现并验证。
- [ ] 实现两个子系统的接口副本、公共值、乘子，不能用sharing冒充。
- [ ] Newton处理多刚体局部增广子问题，block Jacobi对应剩余增广子问题。
- [ ] 共享接触只归属一个局部约束集合，接口副本一致后恢复完整LP；不漏跨块接触。
- [ ] 真实困难快照与刚柔混合独立LP参考、最终几何/接口证书及GPU成本验证。
- [ ] 接入范围和生产未支持内容如实报告，不以静态案例冒充闭环通过。

本轮consensus实现与结果：
- [x] 两个子系统真正的接口副本、公共值、独立乘子已实现；每条含关节变量的约束
  只归Newton侧，剩余侧持有真实剩余变量。通过t=x_interface恢复原始完整LP。
  Newton只复制接口点，不复制整个FEM；接口条件消元后只分解关节维度。
- [x] GPU Newton采用primal-dual预测校正、Schur消元与复用既有panel分解宏；
  局部状态跨consensus轮保存，每轮最多8步；无接口只求一次最多32步Newton。
  剩余侧是对应增广QP的稀疏加速对偶block Jacobi，最多128步，CSR与每行2个owner。
  这保留Jacobi并行结构，但不是原零起点几何映射，未冒称逐轮可行。
- [x] 两侧通过现有TVM streams并行；准备、接口交换、最终完整LP/盒/接口证书在GPU。
  CUDA Graph捕获及重复reset验证通过，图内没有CPU求解、回读、动态分配或torch操作。
  接口索引目前由冻结输入的诊断程序CPU建立，未假称生产候选生成也已接通。
- [x] 独立FP64 Newton/Jacobi与SciPy HiGHS完整LP参考；14个真实关节接受快照
  （12历史+2前方案闭环失败帧）、3个混合解析例、夹持接口、32点接触链、真实G1
  系数加8个合成接口点，共20例。GPU64轮20/20通过完整证书。
  最后一个是39局部变量、31维分解的代数测试，不是G1+FEM真实闭环。
- [x] 接口不一致拒绝测试：夹持例只跑1轮时，实际违反约.4、接口差约.4，GPU证书1，
  不把Newton本地可行副本当成全局可行解。64轮该例通过。
- [x] 消去副本的sharing版本未被当作本次consensus实现；原实验保留历史证据。

数值修复与性能优化：
1. 最初GPU局部warm-start在贴边slack下出现NaN；目标变化后slack/乘子内部bound-push
   至1e-6，并保留接口消元精度。未改几何约束或实际原始变量。
2. Schur改写成等价的正定Gram累加，独立随机矩阵恒等式验证至1e-10；FP64计算
   残差基，FP32计算Gram和Cholesky，避免FP32直接相减的大幅消去误差。
3. 几何系数shared驻留，逐行的除法提前计算一次，小关节块按实际维数因式分解。
   Jacobi在乘子及外推都逐位不变时跳过空迭代，不靠放宽数值阈值。
4. 不声称局部数值因子跨所有consensus轮固定；它随slack/乘子改变，预测/校正共用。

最终已测成本（单world，图捕获、5次重复的中位数；包含初始化/所有轮/交换/证书）：
- 14个无接口G1快照：0.831–3.810ms/次接受。
- 三个小型混合例：约1.47–1.58ms/64轮；夹持接口约1.53ms/64轮。
- 32点接触链：约4.49ms/64轮，原始违反与接口差均约3.46e-6，门槛1e-4。
- 31关节+8接口：约28.50ms/64轮，原始违反2.3842e-8、接口差3.6451e-10。
  LP目标误差约-3.32e-7（FP32舍入尺度），不以只计单个局部核隐去外层成本。
这些成本不合格，不能用正确性通过替代性能验收；单次100us目标仍未完成。

真实闭环：JointLP适配器在GPU把原曲线包络转成保守线性包络，接入原G1的prepare/
publish，完整LP目标为接受比例之和，不是旧QCQP二次姿态目标。保留原曲线几何证书，
没有修改默认生产选择。原生球/胶囊、无自碰撞、20outer×5PCG：
| dt | 完成帧 | 记录在内的ms/frame | 最大scaled关节误差m | 实际最低表面z m |
|---|---:|---:|---:|---:|
|.02|250/250|4.87986|1.0772e-7|1.2565e-5|
|.04|125/125|5.68573|1.0893e-7|8.3460e-5|
每组1次暖机+3次reset重复，无错误。20ms初测根高度从1.0184m降至.07764m，非冻结解。
该闭环没有软体接口，只证明新LP接受与现有关节运动发布兼容，不能冒充混合闭环。

开放任务：
- [ ] 完整刚柔生产候选到线性行、GPU接口索引与发布的接入，尚未完成。
- [ ] 多world、真实混合夹持与Franka整程回归，尚未完成。
- [ ] 生产速度和100us预算，尚未完成。局部Newton成本及外层传播轮数均需继续处理；
  不能把未达到局部QP精度的旧DAT映射直接替换Jacobi来制造性能成功。
生产默认保持不变，没有将慢的实验路径作为fallback。
代码：tests/motosim/{consensus_dat_reference,consensus_dat_gpu,check_consensus_dat,
run_consensus_dat}.py；run_joint_fixed_parameter.py新增显式consensus_lp选项。
证据：build/consensus-dat/{reference,gpu-64,gpu-1}.json及g1-dt02-final/g1-dt04-final。
命令：run_consensus_dat.py --build，然后无--build运行；check_consensus_dat.py；
run_joint_fixed_parameter.py --method consensus_lp --dt .02/.04 --frames 250/125。

### 2026-10-24 consensus性能重构

用户要求自行消除不必要开销，不能重复提交过慢方案。
- [ ] 减少外层每轮局部嵌套求解，复用局部状态；保持consensus和最终完整证书。
- [ ] 量化Newton、Jacobi、交换成本，验证有效计算与精度需求。
- [ ] 同一20例、原始几何容差与LP目标对照；真实闭环与成本单独报告。
- [ ] 性能未达标不得发布为生产默认；不放宽最终几何容差。
相关合同/数学：consensus-dat-experiment；当前修改限已授权实验优化。

本轮性能优化落实（2026-10-24）：
- [x] 默认每轮Newton预算8降至1，局部primal/slack/dual仍跨consensus保存。
- [x] FP32局部运算；Gram高低位三次TF32乘法；原始FP64最终证书保留。
- [x] 先检测局部保留状态，仅在需要更新时bound-push，之后重算残差与mu。
  驻定残差按各项绝对值和缩放，避免FP32绝对残差地板反复触发无效迭代。
- [x] Gram用寄存器复用/矩阵乘法；残差、mu及fraction-to-boundary做并行归约。
- [x] Jacobi小块在warp寄存器中复用全部行、入射数据与乘子，使用shuffle交换。
  大块仍同一数学式的shared调度；没有按场景名分支。最终接口/几何阈值未变。
- [x] 下一轮局部目标融合进consensus交换，64个重复prepare减少到首次1个。
- [x] 新增LP目标误差<1e-3验收，避免仅通过几何容差却几乎没有接受运动。
- [x] 20个GPU固定输入均通过完整证书及新增目标误差验收；CPU参考检查通过。

本轮原始绝对成本（全部64轮+初始化+交换+证书，非单轮）：
|案例|前版us|优化版us|
|---|---:|---:|
|g1_eight_interface|28456.18|1452.97|
|mixed_lift|1515.73|374.82|
|mixed_blocked|1624.37|376.60|
|mixed_sandwich|1588.75|374.70|
|clamped_interface|1683.14|488.56|
|contact_chain|4511.92|1752.28|

独立真实G1闭环，均为各5秒、1次暖机+3次reset重复、包含记录：
|dt|完成帧|优化版ms/frame|关节scaled误差m|实际最低表面z m|
|---|---:|---:|---:|---:|
|0.02|250/250|1.89025|1.0172213e-07|4.0307958e-05|
|0.04|125/125|1.95356|1.0884092e-07|0.00014306118|

修复/弃用及证据限制：
- 并行归约初版的线程起点step循环被编译成短数组的越界读，重复reset测试立即失败；
  已改成静态tile+显式边界，并复测全部案例。无越界版本用于上述最终数据。
- FP32初次闭环在第231帧因1+1 ULP超过原盒界检查失败。输出增加显式原盒投影；
  之后全部原几何证书照常检查，不把投影当作耦合可行性保证。最终闭环通过。
- CSC非零索引缓存只见小幅/noise级收益，却增加缓冲区和状态，已从源码移除。
- 更短Jacobi预算、跨目标变化保留Nesterov动量、过松弛及调整近端参数的CPU试验
  没有稳定通过长链，未接入实现。未借助场景特判或降低最终几何标准。
- NCU硬件计数器权限不可用，未获得L2/寄存器占用的实测对照；不得以源码推断
  冒称已测硬件流量。时间来自完整graph replay，同上一轮口径。
- G1闭环仍是没有FEM接口的极限，不是完整混合生产回归。

仍开放：100us/次接受预算（尤其混合LP）、完整混合候选/接口GPU生产接入及
真实刚柔整程验证。生产默认未替换，未提交。记录不关闭这些任务。
证据：build/consensus-dat/{baseline-gpu-64,optimized,optimized-rejection}.json，
g1-dt02-optimized-final与g1-dt04-optimized-final；新增目标检查、graph重放reset检查、
Ruff及diff检查均通过。

补充验收：三world局部Newton用不同梯度，GPU结果分别为(.6,.5)、(1,.9)、
(1,.9)，符合独立解析解；graph重复reset逐位一致。仅验证局部算子world隔离，
不替代完整多world混合模拟。证据multiworld-local.json。
两档G1优化后根高度都由1.0184m落至约.08m，不是冻结求解。轨迹非逐位等同旧版；
闭环耗时不能全部归因于单核，冻结输入测试另行隔离算子成本。对照数据保存
trajectory-check.json。单轮夹持例依然由GPU最终证书拒绝，未通过屏蔽违规提速。

### 2026-10-24 停止gate核查

用户要求核查早停是否实际生效，不能用过大的固定计算预算掩盖成本。
- [x] 核查Newton/Jacobi局部gate及外层consensus停止路径。
- [x] 区分实际更新数、最大预算及仍然执行的加载/交换开销。
依据：consensus-dat-experiment合同与数学；本次仅审计，不改算法。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| consensus-stop-01 | high | 外层没有收敛停止gate，混合测试始终执行64轮 | run_consensus_dat.py:186固定循环，certify仅在循环结束调用；exchange_program不计算全局停止条件 | 加入GPU全局停止条件，同时覆盖原始几何、接口一致性和优化进展，验证停止轮数与目标误差 | done | y |
| consensus-stop-02 | medium | 局部停止只跳过更新体，不能停止后续consensus调用、状态加载和交换 | consensus_dat_gpu.py:103/138 Newton running；:452/567 Jacobi active；每次调用重新激活，T.serial仍有固定上限 | 记录各轮实际Newton/Jacobi更新数及首次全局达标轮数，量化可省成本 | done | y |

Newton局部gate为primal与scaled dual残差及平均互补性均低于1e-6；已记录
31+8案例64次局部调用中45次执行Newton更新。Jacobi按行固定点误差阈值停止
局部更新，但没有实际步数计数。因此1.45ms是固定64轮、带局部gate的总成本，
不是收敛即停后的必要成本；现有证据不能说明该问题需要64轮或8192次Jacobi。

### 2026-10-24 实施外层GPU早停

用户要求必须具有旧IPM那样的停止gate，不能接受固定大计算预算。
- [x] GPU条件循环，停止后不再启动其余迭代；交换与证书复用同一kernel。
- [x] 从现有乘子生成LP上界，和原始几何/接口证书共同决定停止。
- [x] 记录真实consensus/Newton/Jacobi工作量，复测20例、失败例、重复reset及耗时。
更新独立实验合同和停止证书数学；生产默认不变。consensus-stop-01/02用户接受修复。

实施与验收完成（仅停止gate，不关闭整体性能/混合生产接入票据）：
- [x] GPU条件While替代64轮静态展开；条件为false后不启动后续局部更新。
- [x] 原始FP64几何/接口证书及原LP对偶上界共同决定停止，无CPU oracle参与停止。
- [x] 交换、目标准备和停止检查同核；接口单项必要条件排除不可能通过的检查。
- [x] Jacobi真正while退出，并记录总更新数/触及局部上限次数；Newton沿用实际更新计数。
- [x] 20例全通过原始证书和目标误差<1e-3；六个混合例均在64轮前停止。
- [x] 独立CPU验证GPU对偶上界与HiGHS最优值；重复reset结果及计数逐位一致。
- [x] 一轮夹持明确budget耗尽且拒绝；可行零运动不误停；NaN候选停止且拒绝。

相同进程/相同局部算子对照，固定64轮与GPU早停；初始化、交换、最终证书均计入。
该对照固定版本也使用本轮Jacobi while，区别仅为全局停止与证书调度。
|案例|固定64轮us|早停us|实际consensus/Newton|实际Jacobi|Jacobi局部预算耗尽轮数|
|---|---:|---:|---:|---:|---:|
|g1_eight_interface|1364.65|1228.58|36/36|73|0|
|mixed_lift|264.36|56.22|4/4|4|0|
|mixed_blocked|260.38|74.50|5/5|5|0|
|mixed_sandwich|259.61|60.20|4/4|4|0|
|clamped_interface|370.62|331.38|32/32|65|0|
|contact_chain|1658.87|1260.64|38/38|4619|34|

没有通过削弱最终几何容差换取早停。100us仍未在31+8、夹持和接触链达到。
早停不能解决长链局部传播慢，不能把停止gate完成说成整套算法成本已合格。

实现试验：初版逐轮完整证书与条件图导致31+8变慢，未保留为最终方案。
保留共享读取、并行归约、最后一次写证书及必要条件过滤。矩阵大fragment及
逐warp行/列点积实验没有收益，已撤回。TVM标量handle必须用int64，uint64
接口加载失败后已改为项目既有int64约定。所有正式测试使用最终构建。

线搜索一并核查：consensus Newton每步只有fraction-to-boundary归约，预测/校正
共用一次分解、两次回代，没有另一层回溯循环。既有G1物理线搜索在Armijo与
求积误差检查通过时退出，16仅为上限，Stats[4]记录实际次数。软体/混合物理
搜索仍固定评价9个步长后选最低功的合格候选；不是首个合格即停，本次未擅自
改变选择语义。固定LP timing不包含PCG物理线搜索，真实G1整帧timing才包含。
证据：run_consensus_dat.py、check_consensus_gate.py、gated-final.json、gate-checks.json、
stopping-comparison.json；对照脚本保存在build/consensus-dat/compare_stopping.py。

补充：tests/robot/check_rigid_linesearch.py通过，既有刚体做功oracle、状态所有权与图执行回归正常。

### 2026-10-24 核查拆分是否人为增加迭代负担

用户指出原IPM约8步，而当前consensus多达36轮，不接受将慢归因于问题本身。
- [x] 核对局部Newton与全局接口迭代区别、rho/gamma、近端项及Jacobi重启。
- [x] 对同一个固定LP进行整体primal-dual Newton与现有consensus的CPU参考对照。
本次仅诊断，不改合同、方程或生产路径。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| consensus-splitting-01 | high | 局部Newton二阶信息没有进入接口更新；接口仅用标量rho和平均/乘子更新 | run_consensus_dat.py默认rho=1；exchange/gate只交换值；无接口响应导数/Schur预条件 | 在当前数学拆分内审查接口度量与局部容差分配，不能以当前轮数判断所有consensus路线失败 | open | |
| consensus-splitting-02 | medium | 剩余侧额外近端系数gamma绑定rho，且每次目标改变均重启Jacobi外推；两侧预算不平衡 | reference solve中d=rho，接口再加rho，target含rho*x_old；每轮momentum=1 | 分离近端稳定需求与接口罚参数，测各项对收敛的影响；需独立实验验证 | open | |

同一个原始LP，整体CPU FP64 Newton（所有变量一次联合求解）在以下采样步数通过
相同原始几何容差及目标误差<1e-3：31+8为12步（8步未通过）、夹持4步、链16步
（12步虽几何通过但目标误差0.00447）。这是迭代机制诊断，不是GPU耗时对照，
也不是宣称所有问题8步足够。当前GPUconsensus分别36/32/38轮。
CPUconsensus每轮1Newton+128Jacobi，rho=.1/1/10小扫描中，31+8首次oracle验收为
未在64轮通过/36/44；链为未通过/33/25。单改标量rho未证明能降至目标预算。
CPU链33轮与GPU38轮停止条件/局部精度不同，不混为相同结果。
证据build/consensus-dat/{audit_splitting.py,splitting-audit.json}。
结论修正：此前“必须改变求解组织”的笼统表述过强；已证明当前具体实现低效，
尚未证明用户要求的两子系统consensus框架无法高效实现。

### 2026-10-24 改善consensus拆分效率

用户要求想办法降低当前拆分的计算成本，不以当前慢实现否定两子系统框架。
- [ ] 分离接口罚项与剩余近端项，试验移除接口多余近端项及独立gamma。
- [ ] 核对标准松弛更新和局部精度分配，不增加总迭代上限。
- [ ] 同一原始LP/证书筛选，再移植有收益的方案并实测GPU成本。
- [ ] 保持早停、失败拒绝及生产默认不变；不以CPU迭代数冒称GPU性能。
consensus-splitting-01/02用户授权继续实验，尚未完成。

用户随后明确“不要尝试调参”：立即停止该路线，未接入任何GPU/生产参数变更。
已撤销CPU参考新增的proximal/interface_proximal/relaxation/other_rho/initial接口，
恢复原参考方程；夹持64轮参考回归及Ruff通过。撤销当前合同/数学中的调参路径，
明确后续禁止扫描参数；历史证据保存在build/consensus-dat/parameter_reference.py
和对应JSON，不再运行扫描。GPU早停实现与生产默认保持不变。

结构性后续方向仅为候选：保持consensus固定点方程，核查接口残差的Newton加速。
机器人侧局部矩阵分块为[Q B; B^T Dt]，既有S=Q-B Dt^-1 B^T分解可复用；
接口响应为rho*(Dt^-1 + Dt^-1 B^T S^-1 B Dt^-1)。这需要额外回代，不是免费。
剩余侧必须包含约束后的响应；只用裸对角D^-1会再次漏掉活动接触传播，不能据此
宣称实现接口Newton。现有证据尚未给出完整两侧接口响应的GPU成本或性能保证。
这不是新增已授权生产算法，不能把候选推导写成已完成实现。

### 2026-10-24 用户要求关节兼容 Jacobi

- [ ] 消掉关节等式，统一原始/对偶 Jacobi，不再嵌套 consensus/Newton。
- [ ] 同一 LP、原始几何与目标证书验证，禁止调参和静止回退。
- [ ] 实测 GPU 成本与实际轮数，再决定能否进入真实 G1 闭环。
- [ ] 明确完整 FEM 跨 block 接入、关节路径和有限轮可行性的边界。
独立合同 joint-jacobi-experiment.md、独立数学同名文件；不修改生产默认。
旧 SOC 原始对偶实验保留完整二次约束却每行携带 34 维对偶量，此实验用已有
保守 LP，每行只一个乘子；同一全局目标，不再拆接口和重启局部目标。

关节兼容 Jacobi 实验结果：
- [x] 已实现同一 LP 的原始—对偶同步更新：关节路径参数和 FEM 接受量各一份；
  无接口副本、无 consensus 外层、无 Newton、无分解、无局部嵌套求解。
  准确说是对角预条件 PDHG：原始变量内部并行、接触乘子内部并行，两阶段依次交换。
  不是把旧零起点 DAT 的单调映射原封不动替换为关节变量。
- [x] 稀疏行/列系数装载到局部数组，变量与乘子驻留 shared，单 kernel 内更新并早停；
  输入打包仅为离线冻结 LP 测试，尚无生产候选索引构建或大 FEM 跨 block 调度。
- [x] 20 个输入通过独立 FP64 固定步数方程对照、4 world 一致性、重复 reset；
  3 个旋转关节/FEM 合成例检查真实 sin 几何及关节连接点误差 <1e-12m。
  20 例最终均在检测几何容差内，18 例触发诊断停止，但只有 3 例同时满足
  严格 LP 目标误差 <1e-3。其余多数是容差内超出严格 LP 最优接受量，不能报最优。
- [x] 1 轮夹持明确拒绝；盒界、预条件范数 <=sqrt(.99) 验证通过。
  原始变量固定步数 FP32/FP64 最大差 1.981674e-4；归一化乘子最大绝对差
  .004078、相对 max(1,|lambda|) 差1.90514e-4，发生于8192轮未收敛案例。
  最初使用统一绝对乘子误差2e-3的诊断断言失败；改为与原始变量一致的
  2e-4相对/绝对对照并记录原始误差，不改变任何求解参数或几何验收。
- [ ] 100us性能目标、可靠完整验收和真实 G1 闭环前提未满足，故未接入生产。

同一进程、交替图重放、共同暖机、7组每组20次，中位数（单次接受 us，非整帧）：
|输入|旧早停consensus|统一Jacobi|Jacobi轮数|严格LP目标对照|
|---|---:|---:|---:|---|
|G1冻结快照+8合成接口|1244.22|1147.99|3272|通过|
|混合抬起|57.52|10.39|21|不通过；容差内接受量偏大|
|混合阻挡|76.05|10.92|23|不通过；容差内接受量偏大|
|混合夹层|61.86|15.32|34|不通过；容差内接受量偏大|
|夹持接口|326.03|33.36|98|通过|
|32点接触链|1342.00|2820.30|8192|预算耗尽，目标损失1.10447|

逐步比较证明慢模态也存在于 FP64 参考：G1混合3272轮；链8192轮仍差1.10458。
因此不是仅由GPU舍入、全局内存反复读取或consensus启动成本造成。去掉外层后，
同步原始对偶传播自身仍须大量轮次才能协调耦合约束。未做参数扫描。
没有测得硬件L2/寄存器计数，局部数组声明不等于已经证明不存在寄存器溢出。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| joint-jacobi-speed-01 | high | 标量对角原始对偶更新在关节混合和长链上收敛慢，未达100us | build/joint-jacobi/paired.json；G1 3272轮、链8192轮失败；CPU同样复现 | 此实验不能替代生产；后续若继续须改变耦合度量/传播结构，不调参数或扩大预算 | open | |
| joint-jacobi-gate-01 | high | 几何允许gap误差时，U-cx小不能证明严格LP目标接近最优 | check_joint_jacobi.py的一维解析反例；20例仅3例严格目标通过 | 将gate明确称诊断停止，保留独立目标检验；生产最优性保证仍待解决 | open | |

证据：build/joint-jacobi/{gpu.json,paired.json,checks.json,checks.log}。
入口：tests.motosim.run_joint_jacobi --build / 不带--build；
tests.motosim.run_joint_jacobi --build --filter clamped --limit 1；
tests.motosim.check_joint_jacobi。对比脚本 build/joint-jacobi/compare.py。
只新增独立实验文件，未修改现有生产或consensus实现，不提交无关改动。

### 2026-10-24 用户要求用 Newton / preconditioner 加速关节兼容 Jacobi

继续使用 mathematical-algorithm-development 工作流；用户授权结构性算法实验，仍禁止调参。
- [ ] 让关节变量之间的耦合进入块预条件，不再只用标量列和。
- [ ] 固定几何下一次构建/分解，全部传播轮复用；计入准备与回代成本。
- [ ] 同一LP、几何容差和独立目标对照，不放宽验收，不增加总更新上限。
- [ ] 验证有收益再实现GPU；若结构本身不够快，明确保留未解决项。
先验证关节块精确度量 + 其余变量对角度量；仍共享一组接触乘子。
非对角度量不能继续逐分量clip关节坐标：关节盒界改为明确的不等式行，
剩余坐标仍用对角盒投影，避免把错误的metric projection叫预条件。

本轮结果：固定关节 Gram 预条件未改善，G1+8 参考从3272轮增至6338轮，
而且严格目标误差 .002444 未通过；没有移植GPU，也没有扫描步长/罚参数。
失败参考源已移至 build/joint-jacobi/block_reference.py，数值记录 block-reference.json。

改为同一个完整LP的primal-dual Newton残差，把关节分解用在线性块预条件中：
- [x] 独立FP64整体Newton＋Schur预条件PCG，20/20输入同时通过原几何与
  严格LP目标误差<1e-3。G1+8是12个Newton更新；接触链是15个Newton更新，
  各预测/校正的PCG为11到32步。不能把15当作总线性工作量。
- [x] GPU复用已有精确Schur求解器，求完整LP，去掉接口副本与consensus外层。
  当前GPU支持的结构仍是每行最多一个剩余owner，剩余Hessian因此对角；
  19/19冻结输入通过（包括G1+8），没有把接触链伪装为支持。一般多owner PCG
  目前只有CPU参考，尚未实现对应GPU迭代。
- [x] GPU把盒界贡献直接加入对角/残差，并融合初始化与求解；每个Newton步
  分解一次，预测/校正复用。保留所有slack、乘子、原1e-6停止、原1e-6数值正则、
  原bound-push、原最终几何/目标对照，不调参数。不是跨Newton步复用一个固定分解。
- [x] 19例原始旋转包络（适用输入）、严格目标、4 world与重复reset通过；
  20例Schur上界PSD/线性方程参考通过；一般耦合GPU显式拒绝。
- [ ] 100us目标与通用刚柔生产接入仍未完成，没有启用生产默认。

最终同进程交替重放，0.5s共同暖机，7组各20次，中位数，单位us：
|冻结输入|早停consensus|标量Jacobi|整体Newton＋紧凑盒界|
|---|---:|---:|---:|
|G1快照＋8合成接口|1349.19|1253.26|251.77|
|夹持接口|372.22|33.42|23.69|

这里是一次求解：设备初始化、Gram/Schur分解、预测校正及原始行几何验收均计入。
离线系数上传/索引准备及上游检测/包络生成不在计时内，不是整帧或20outer时间。
G1+8实际12次Newton、12次关节分解、24次预测/校正线性求解。
所有GPU例最大17次Newton；不将上限32当作实际工作量。

实现级对照：相同整体Newton，紧凑盒界前后配对约330.27→260.61us；均12次Newton。
cuobjdump静态资源：245→96 registers/thread，stack/local均0；dynamic shared不在
该输出的SHARED:0计数中，不能称为未使用shared。未测L2带宽计数。
4线程归约实验前后相对总收益无显著增加（配对345.19→276.25us），已删除该实现，
保留更短的盒界紧凑版本；不留下无收益的调度分支。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| joint-newton-gpu-01 | high | 通用剩余块非对角耦合只有CPU Schur-PCG参考，GPU精确对角Schur不能处理 | joint_newton_reference.py；run_joint_newton.py拒绝多owner行；19/20GPU支持 | 若继续该方向，真实算子保留剩余非对角项，不能用对角近似替换物理约束 | open | |
| joint-newton-cost-01 | high | G1+8单次约252us，仍高于100us | newton-comparison.json；12次分解与24次线性求解 | 继续审查每次Newton内的关键路径；不得靠放宽验收或虚报整帧收益 | open | |
此前joint-jacobi-speed-01和gate-01仍open：换用Newtown实验不构成旧Jacobi问题已解决。

证据 build/joint-jacobi/{newton-reference.json,full-newton-gpu-compact.json,
newton-checks.json,newton-checks.log,newton-comparison.json,newton-resources-original.txt,
newton-resources-compact.txt}。数学CPU入口 tests.motosim.joint_newton_reference；
GPU入口 tests.motosim.run_joint_newton --build --compact / --compact；
检查 tests.motosim.check_joint_newton。配对脚本 build/joint-jacobi/compare_coupled.py。
Ruff及git diff --check通过。只改隔离实验/相关记录，未改生产运行路径，未提交。

### 2026-10-24 用户纠正：关节树作为原 DAT Jacobi 内部的块

- [ ] 撤回整体 Newton / 软体内层 PCG 作为当前实现方向，不以 flatten PDHG 代替 DAT。
- [ ] 保留零起点有限轮同步 DAT；关节树只做局部 block solve，minimal coordinate 消掉关节等式。
- [ ] 块间仅使用上一轮开启量；证明并测试同步后完整接触行仍可行，单变量块退化回原 DAT。
- [ ] 同一冻结 G1/夹持/接触链验证 GPU、实际局部迭代数、完整传播成本、reset/multiworld。
- [ ] 明确生产几何接入与真实闭环的未完成项，不把冻结 LP 说成生产完成。
当前用户授权修改算法。继续禁止调参，不改物理 PCG、dual state、接触容差。
查看 dual-state-dat-acceptance/dual-state-dat、joint-dat-acceptance、consensus-dat、
joint-jacobi、vocabulary；当前整体 Newton 实验没有进入生产，无需撤销生产 dispatch。

本轮实现与验证（关节块 DAT）：
- [x] 独立 block DAT 参考及 TileLang GPU 实现。外层只做零起点同步 DAT；树内联合
  求局部 LP，标量直接取原 DAT 上界最小值。没有整体 Newton、软体 PCG、接口副本
  或全局接触乘子。关节等式仍由既有关节兼容路径/FK消掉，不把31个坐标拆成PDHG。
- [x] 每行使用原闭合量分配预算，树块内部保留正负共同作用；单调下界保证上一轮
  开启贡献不会被本轮撤销。数学已给出同步后的完整行可行性证明；不是完整LP最优解。
- [x] 局部采用对偶单纯形，只含树坐标与相关接触行。FP32 dictionary，复用已有逆列
  做一次FP64活动基残差修正；不增加分解、不扫描参数、不放宽原始几何/盒界。
  局部外部预算未改变时不重解；全状态稳定时早停。标量维数退化为原解析更新。
- [x] 23个GPU输入：逐轮原始行、单调性、盒界、CPU局部HiGHS对照、原始旋转二次
  包络（适用输入）、3个混合例的真实sin几何/FK、W4重复/图重放全部通过。
  另有50个随机双关节块参考测试、50个全标量退化测试、零预算块内共同运动、
  双闭合块同时更新、设备几何拒绝及reset清除失败状态测试。不是实机混合场景。
- [ ] 真实刚柔混合候选→关节块输入→FK发布尚未接入；多关节树GPU调度未做。
  当前GPU验证器是单树+标量集合，输入打包在诊断CPU上，capture之后全部GPU。
  不修改现有生产默认，不把该适配器称为完整生产接入。
- [ ] 困难G1快照仍有超过100us的局部LP，不能报告全场景性能达标。

最终同进程交替捕获重放（1 world，7组各50次，中位数us）：
|冻结输入|被撤回的整体Newton|关节块DAT|实际传播/局部求解/pivot|
|---|---:|---:|---|
|G1+8合成接口|239.29|97.00|3 / 2 / 18|
|夹持接口|23.34|12.23|7 / 0 / 0（单变量解析）|
|G1困难快照0400|250.05|240.98|2 / 1 / 38|
32点接触链8轮约12.13us，使用原标量DAT，无局部线性求解；有限8轮未到完整LP最优，
目标损失10.5，这是有限传播的保守性，未隐藏或宣称全局最优。mixed_sandwich同样8轮
未稳定。23例均几何通过；最终接受量与整体LP最优的差独立记录，不作为DAT成功条件。
计时含设备初始化、所有传播/局部求解、原始FP64几何验收与诊断轨迹写出；不含
上游检测、包络生成、诊断CPU输入打包，不是生产帧/20outer时间。配对样本有时钟波动，
不能把97us称为任何调用都小于100us。

实现中发现并修复：
1. 原T.serial动态起点的步进循环在此配置生成了缺少上界guard的读取；改为静态tile
   循环及显式r<m检查，补齐table初始化与RHS写入间屏障，非法访问消失。
2. FP64 primal simplex在G1+8约851us；改FP32约302us但困难快照有约1e-6接受量误差。
   改为dual simplex减少无效box入基，再用原基逆作FP64残差修正，恢复原验收。
   外层仍从0开始，内部拒绝量的dual basis不是DAT从1开始，不发布内部不可行候选。
3. 单warp调度更慢，未采用。shared行宽padding配对没有稳定收益，亦已撤回；
   不把理论bank冲突优化冒称实测提速。没有采集NCU L2/寄存器硬件指标。

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| joint-block-integration-01 | high | 当前块传播GPU验证器尚未消费真实混合候选或发布真实关节/FEM anchor | joint-block-dat合同边界、run_joint_block_dat.py冻结打包；生产source未修改 | 沿现有几何所有权生成块行并接通原FK发布，不能把CPU打包接进graph | open | |
| joint-block-cost-01 | medium | 部分纯G1局部LP仍超过100us；0400配对约241us/38pivot | build/joint-block-dat/paired.json及gpu.json | 限定优化在关节块内部，保留标量DAT和原几何证书，不恢复全局Newton | open | |

证据：build/joint-block-dat/{gpu.json,paired.json,checks.json,checks.log,run.log,layout.json}。
入口：tests.motosim.run_joint_block_dat --build；不带--build计时；
tests.motosim.check_joint_block_dat。Ruff及git diff --check通过；未提交。
旧flatten/整体Newton合同已标记为历史复现，不能作为当前接入路线或生产备用。

### 2026-10-24 用户授权关节块 DAT 接入真实刚柔路径

用户在确认冻结 LP 共存实验后要求「做」。
- [ ] 沿生产候选生成路径接入关节树局部块，普通 FEM 保持零起点同步 DAT。
- [ ] 每 outer GPU 生成实际路径/保守包络并复用候选，不使用 CPU 冻结打包。
- [ ] 关节 FK 与软体同步发布 anchor，不覆写 trial；检查 capture/reset/multiworld。
- [ ] 动态刚柔接触、抓取与完整帧性能回归，报告包含几何准备的成本。
- [ ] 保留失败状态和容量检查，不靠调参或未声明回退隐藏问题。
适用合同：joint-block-dat、dual-state-dat-acceptance、joint-dat-acceptance；
数学：joint-block-dat、dual-state-dat。此前 joint-block-integration-01 的
接入建议得到本次用户明确授权（user-action=y）；验证完成前保持 open。

生产接入阶段证据（进行中）：
- 已接上 mesh 候选、关节路径运动包围、逐点线性保守包络、局部块/普通FEM同步传播和FK/软体发布。
- 两动态连杆落布120帧及reset重放通过；原DAT相同场景也通过。
- 初版128行容量在真实接触产生212行时溢出；改为按关节维数、shared容量声明的工作区，保留显式拒绝。
- 为Franka补齐固定基座和prismatic路径。64组随机接受量检查真实FK和二阶包络通过。
- Franka第90帧真实478行局部问题出现FP32单纯形退化：第二次块求解判不可行，
  接受量第9列变成-2470；状态18拒绝发布。没有用放宽阈值/屏蔽接触处理。
  正在用FP64局部dictionary复查；原始失败输入保存在build/joint-block-dat/franka-failure.npz。
- 路径投影新增不装配二次目标的模式，块LP不承担旧IPM的H/G装配；旧IPM显式模式仍用于对照。

### 2026-10-24：关节块 DAT 禁止 FP64

用户明确要求“不允许fp64”。
- [x] 本轮新增关节块的状态、路径几何、局部求解、FK 发布全部使用 FP32，无 FP64 兜底。
- [x] 检查生成代码并重新运行独立 LP、几何和真实混合场景验证；失败项见下。
- [ ] 保留数值失败检查；完整 Franka 抓取及性能问题继续保持 open。
旧独立 IPM 仅作既有回归对照，不可成为新路径的失败回退。

本轮验证与未解决项：
- 新增 joint_dat、block_acceptance、joint_block 的数值存储和计算已改为 FP32；
  共享的关节准备/FK 通过精度变体选择 FP32，旧独立 IPM 变体不作为回退。
- 普通 FP32 sin/cos/tan 的 libdevice 巨角度范围规约含隐藏 FP64，
  新分支改用 TileLang FP32 内建三角函数；未开启全局 fast-math。
- `check_joint_block_live.check_path_envelope()`：64 组旋转/移动关节包络和 FK 通过。
- `check_joint_block_solver.py`：3 维第 0 组在第 3 传播轮触发局部可行性检查（Work=[3,3,4,2]）。
  第 1、2 轮通过；失败轮原始行最大残差约 -1.00e-9，说明至少此冻结样本首先失败于
  缩放后局部行检查，并非已观测的几何穿透。未修改阈值以使其通过。
- `check_joint_block_live.py`：进入真实接触后 DAT 状态拒绝，120 帧/reset 回归未通过。
  FP32 下局部 LP 鲁棒性、Franka 全程和性能验收均 open，不引用旧 FP64 结果作通过证据。
- 新生成算术的 FP32 审计只覆盖新增关节块及其准备/FK；复用的原 DAT 几何内原有 FP64
  不在本次精度升级撤回范围，因此不声称整个旧 DAT/仓库已经没有 FP64。

最终静态验证：新增路径 36 个编译产物的 PTX 无 `.f64`（包括库函数内隐式运算）；
移除 artifact manifest 中 16 个已不再声明的旧 dispatch 变体；Ruff 与 `git diff --check` 通过。
局部 LP 和真实混合回归失败仍未解决，没有切换默认生产路径或提交。

### 2026-10-24：继续至完成，保持 FP32

用户要求继续直到做完。继续同一接入任务；不调物理参数、不增加全局内层求解。
- [ ] FP32 块内数值稳定、原始几何验收通过。
- [ ] 此路径复用的 DAT 几何不含 FP64。
- [ ] 实际刚柔混合、Franka 全程和性能验证；失败项不关闭。

用户提醒复用旧 IPM 的 gate 与 regularizer。已核对 dense_acceptance：完整接受 gate、
按 DetectionGap 的几何残差/运动停止 gate，及 ratio=lambda/(slack+1e-6*lambda)
的 dual regularization。新块已含完整接受和未变化右端 gate；不把正则项直接加到 LP
活动等式中，不以正则化替代原始几何验收。

后续 FP32 证据：
- 普通 DAT 共享 mesh/plane 几何改为原点相对 FP32 和定向舍入；check_dat_prepare、
  check_dat_publication 通过，32 次平面逼近保留约 8.009374e-7m clearance。
- 新保守参数盒搜索范围的 64 组 revolute/prismatic FK、包络/AABB 覆盖通过。
- 普通 DAT 使用上述 FP32 几何跑完 Franka 1260 帧，error=0；该结果仅证明执行完成，
  尚未用保存轨迹核验两次抓取。诊断 wall timing 不是 Nsight 性能结论。
- 关节块仍未通过：Franka 第111帧，147行局部问题被状态拒绝；36组随机混合局部LP
  oracle 在 nq=3 case=4 第7轮失败。问题保持 open。
- 移除活动基残差对原始点的额外修正：该修正曾把1e-8量级等式残差放大为3e-6
  下界违反。只保留比率检验步长更新；上述两项失败仍存在，不能宣称修复完成。

数值排查补充：冻结 Franka 第111帧输入在去掉 Harris slack 扩张后通过（12 pivots，
原始行证书通过），但全程轨迹在第90帧后续传播仍拒绝。随机nq3/case4定位到
第8轮右端 push：projection=0.1346757859、原rhs=0.1346756965、error=8.052e-8。
这不是接触真实运动：逐轮把rhs推向舍入点积，导致未变化预算gate失效及约束漂移。
已撤掉整个rhs push，保留原预算、严格最小比率步长、独立FP32残差检查；待重测。
同时删除新参数盒包围已不使用的 MotionBound 计算和GPU存储。

去掉 RHS push 后36组/4world随机LP对HiGHS全部通过。真实Franka第93帧又定位到
活动盒界基逆漂移：已在上界的第8维方向本应为零，却得到约3.8e-6，推进后超过1
约9.54e-7。依据 B[r,:]=±e_i 推出 V[i,:]=±e_r 的精确恒等式，换基后显式保持
这些单位行（不是改写物理约束或增加罚项）。该259行生产输入保存为
 tests/robot/data/joint_block_franka_rows.npz，4world原始行/盒界回归通过。

随后完整Franka推进至第219帧，6638行/8传播/79pivots，局部检查拒绝；随机31维
case1第4传播轮起点局部残差约5.19e-6（缩放坐标），映射原始1e-3尺度约5nm。
旧gate直接按局部dot舍入界拒绝，严于DAT已有位置发布预算。沿用户此前“gap以内”
及本次IPM gate提醒，统一按原有8e-7*length_scale发布预算验收，内部按theta/scale
换算到归一化行；不扩大该预算、不参数扫描、每轮独立查原始几何与盒界。
随机31维和完整Franka待该改动后的重测；尚未验证整体验收和性能。

后续验证与性能边界（仍未完成）：
- 物理距离gate后36组随机测试可继续，但原来的2e-5无单位坐标对照在31维一例
  最大差8.9447e-5；没有删除/放宽该测试，保持失败，不能宣称全部HiGHS对照通过。
- 真实落布120帧、FK/reset再次通过。旧Franka使用FP32共享几何完整1260帧通过。
- 联合Franka在第1033帧失败（status21），约20万候选；前1032帧记录显示两次抓取抬起，
  并非将不完整运行记作成功。诊断壁钟明显慢于旧路径，尚无有效最终Nsight性能结果。
- 新传播曾每轮遍历全部candidate，而原路径已有Active列表。已复用Active，不新增
  筛选/索引阶段。后段部分区间约55ms→19ms（诊断壁钟，非隔离性能基准），仍不达标。
- 新软体传播与原DAT提取同一个pair_fraction宏，复用定向舍入，删除重复公式及
  对无约束pair无意义的nextafter(1)原子更新。Franka仍在1033帧失败，不能用此作已修复证明。
- 块默认频率原先继承旧纯刚体IPM的None，会跳过中间outer软体DAT；已修正block默认1，
  明确拒绝其他间隔。纯刚体旧IPM频率语义不改。
- 新接受复用的软体anchor_accept还有旧FP64平面检查，已改为FP32定向FMA并重编译。
  新块改用soft anchor_bind，不重复生成旧独立刚体曲线；自己的FK包络仍负责刚体。
  57个相关产物FP32审计通过（后续全变体重编译/复测继续）。旧融合刚体accept含
  libdevice隐式FP64，不被新块调用；未宣称全仓库无FP64。
- 失败帧关节方向CPU独立FP64诊断：加权最小二乘H条件数约246.88，FP32树投影与
  独立解最大差1.90e-7。约0.15rad方向确实来自trial-anchor差异，不是已证实的
  投影数值发散。该CPU计算仅诊断，不进入运行路径。

收尾状态：
- 编译29个nq=3..31块变体；完整接受扫描同时识别全列非正变量，直接取上界，
  等价于严格支配消元（保留变量/原始行），不按模型身份或数值阈值屏蔽接触。
- 最后一次Franka仍在1033帧失败：203631候选/188932 Active；局部Work=[5,3,26,0]，
  即本次局部块没有报告LP失败，整体status=21仍未解决。没有提交、没有更换默认路径。
- 独立oracle用同一份FP32 Local/Raw/Scale重建后仍有8.939e-5坐标差，排除只是参考输入
  舍入不同；严格LP坐标精度回归继续open。末尾一次活动基残差修正又触发盒界失败，
  已撤回该实验并恢复已验证的步长更新代码，不能以改宽测试宣称通过。
- 新生产接受仅调用普通soft anchor_bind/anchor_accept，避免重复生成旧独立刚体路径。
  准备/包络/原始行/FK/soft发布均FP32；旧纯刚体融合接受与旧独立IPM仍为对照路径。
- 尚未满足用户“直到完成”：解析primitive/G1支持、Franka全程、严格LP精度及完整
  性能验收都未完成。此前所有open条目不因局部修复或停止本次调试而关闭。

最终静态/共享几何复查：57个实际相关产物FP32审计通过；W1/W8 DAT准备、平面caps、
独立world与rigid-DAT关闭回归通过；重复逼近平面保持8.009374e-7m clearance；
64组混合旋转/移动关节路径包络、全参数盒覆盖及FK通过；Ruff和diff --check通过。
上述通过不覆盖仍失败的LP严格坐标对照与完整Franka；不据此宣称生产验收完成。

### 2026-10-24 继续完整接入（用户要求直到通过）

- [ ] 修复局部 FP32 LP 独立 oracle 的坐标偏差，保持原阈值。
- [ ] 修复完整 Franka 第二次折叠失败，保持原容量与物理参数。
- [ ] 完成支持范围内生产回归、FP32 审计及完整成本验收。
- 逐阶段重放证据：1033 帧第一次 outer 的 retained_pair_filter_1 首先报 status=5；
  PCG 的16为后续错误，不是起因。方向约 -0.148/+0.138rad，实际末端提议毫米级，
  独立关节参数盒的末端运动半径达0.112m。不能把该范围当作实际末端位移。
- 无录制的另一次运行在950帧报48，几何失败还需独立复现；不能宣称唯一故障已找到。
- 局部 oracle 第3轮首次偏离1.68e-4，第1/2轮约2e-6。开始验证仅修正基方向残差，
  不再尝试改写当前点或推宽右端。

- 用户纠正：narrowphase 不应有运动盒。撤销新加入的法向 swept-box 过滤，
  仅继续 BVH 广相的分轴包围盒表示；当前距离/法向/固定半平面接口保持。

- FP32 基方向残差修正通过原严格 oracle：36组随机混合LP ×4 worlds，
  原2e-5坐标阈值保持；真实259行fixture通过。关键是修正方向同时更新对应
  基逆列，随后秩一换基必须使用同一个修正后的基表示，不能混用旧列。
- 分轴 BVH 范围：64组 revolute/prismatic 参数盒 FK/二阶余项/各轴范围通过；
  刚柔120帧及reset重放通过。完整Franka正在重跑，尚未验收。

- 全程分轴BVH首轮：越过1033，但1137仍报cache overflow（无扩容）。
  已补齐EE方向检查；单独这一处未解决1137。进一步发现内部/叶BVH均保留
  历史扩大界，EE query还直接使用旧own-leaf界。新增的广相叶对检查只用
  当前缓存的完整运动AABB；不在narrowphase引入运动盒。正在完整重放。

- FK区间与Taylor盒的广相交集通过64组完整参数盒/FK及实际BVH叶界覆盖。
  Franka记录运行1260帧error=0，原1137溢出未再出现；未据此宣称抓取/性能通过。
  证据build/joint-block-dat/franka-interval.json；密集帧仍有严重成本，继续open。
- 消除局部LP比率检验的重复全行扫描：每线程同时保留最小比率和并列最强主元，
  再归约。仅复用已加载数据，保持原数值公式/步长/选主规则；待独立oracle重测。

- 1021–1060帧独立Nsight：840次joint_solve共4329.926ms（约5.155ms/次），
  72寄存器、19152B shared、local spill=0；搜索EE156.538ms、VT79.263ms。
  不能将其解释成寄存器溢出。诊断各outer实际最多约4.5万行、75次pivot，
  每帧累计可达1409pivot，瓶颈是单CTA大量逐行扫描，不是仅有8轮Jacobi。
- 单次读取比率检验保持36组随机LP/4world严格oracle及259行fixture通过。
- 系数生成直接按列连续写入（无额外转置/打包）；扫描改256线程、固定nq点积
  编译期展开但FMA顺序不变。相同严格oracle通过，生产性能与全程重测中。
- FK区间追加浮动根平移/旋转、全0/全1端点测试：固定根/浮动根各64组随机接受量、
  BVH覆盖、FK关节误差通过。证据interval-envelope.log。

- 连续布局生产成本复测：一次运行在1008帧拒绝、另一次第二次重放在1005帧拒绝，
  status48，原因仍open；后续独立运行4次1260帧全部error=0，不能覆盖先前失败。
  后者无录制中位数全程15.2578ms、首段11.3914ms、次段18.7945ms、密集释放16.5423ms。
  保持性能未达标，不称为完成。记录failure-cost.json。
- 同一1021–1060帧窗口的连续布局Nsight joint_solve总2993.372ms，较4329.926ms
  下降30.87%；111寄存器/23760B shared/0spill。窗口轨迹有浮点次序差别，非冻结输入
  等价微基准；仍主要是扫描量过大。
- 真实1032帧37813行局部输入随机排列128次：原始几何/盒界全部通过，典型3轮/29pivot；
  尚未捕获偶发失败输入，故不是数值问题已排除。独立刚柔120帧/FK/reset再通过。
- failure-hunt 在全变体编译期间运行，仅为故障捕获；其timing不用于性能排名。

### 2026-10-24 用户纠正：小块求解被实现扩大，不归咎单纯形法

- [ ] 保持旧多轮 DAT 并行主体，将关节块的局部求解边界落实；不以更换单纯形法代替结构修复。
- 冻结1032帧 dense-problem.npz 审计：37813行、11列，其中前2列全零，实际9个非零列。
  其中15733行涉及软体，完整Raw/Bound/SoftId/Soft组合只有26625个不同的行；
  这说明变量并未变成巨型系统，但约束表示和扫描被放大，不能声称所有行独立且必要。
- propagate_program每world仅一个CTA，包含全部soft-soft传播及关节块求解；
  solve_joint_block每次调用从previous点初始化，但active重置为下界基、inverse重置为-I。
  因此复用的是点，不是上轮基；不得把它描述为完整warm start。
- 修正先前表述：现有证据不能归罪于单纯形法本身，需先解决多余列、重复约束、
  基重建和普通DAT被收进单CTA等实现工作量。删除/合并约束须保留完整有限轮可行性。
- failure-hunt诊断在第4次重放838帧status48，已导出失败快照；全程正确性仍open。
  全29个列布局变体构建完成（198.52s），不据此宣称生产性能通过。

### 2026-10-24 执行用户“改”

- [x] 恢复软体 DAT 多工作块并行，仅关节局部基驻留。
- [x] 消除固定根无效路径列及严格重复约束，保留原完整行安全核验。
- [x] 复用仍有效的基，解除约束必须合法换基，不能直接照搬旧基。
- [x] 同输入 oracle、完整抓取、FP32及生产耗时回归（数据见下；速度目标仍未达到）。
- [ ] 关节块扩展与旧多轮 DAT 性能接近。

- 分布式传播、9维固定根、精确去重和基复用通过原36组/4world严格oracle、
  259行生产fixture与120帧刚柔/FK/reset。完整1260帧连续两次error0。
  首轮成本：13.314ms全程，10.292ms首段，16.061ms次段，15.707ms密集释放；仍未达标。
- 冻结37813行同输入：原11列10.452ms/29pivot，新11列3.057ms/11pivot，
  新9列2.566ms/11pivot，输出关节接受量逐位一致。精确去重剩26625行。
  测量含去重及完整8轮调度，非单次pivot；见frozen-reuse-comparison.json。
- 尝试在预算准备时用剩余盒排除冗余行并维护活动行标记，严格oracle通过，
  冻结9维2.531ms相对2.566ms无足够收益，未保留新增索引/筛选路径。

- 最终重复成本运行第2次438帧status48，禁止发布其timing。首错诊断捕获在
  retained几何之后、局部rows/solve之前；冻结rows单独重放无错误，排除局部LP。
  first-live-failure.npz的两条EE行6924/8788是同一对边的反序：真实间隙1.424um，
  两个最近参数均在内部；最近点差归一化法向使四个跨侧投影出现-5.769um。
  修复范围仅DAT几何重算的内部EE法向：用边叉积及局部有向距离重构同一分离向量，
  FP32、原8e-7阈值不变；待冻结复现及完整重放核验。

- 预算准备与上一轮验收融合，采用两份软体接受缓冲，8轮启动数28→21；
  原36组严格oracle、259行真实fixture、18→6行去重且不同右端/软体关联保留测试通过。
  全部1–31维变体构建；两world真实场景60帧（2个runtime batch）与单world120帧/reset通过。
- 新捕获438帧EE和旧838帧VT都是内部最近特征法向精度问题。VT真实距离1.671um，
  旧法向给出-2.005um跨侧投影。两种内部特征复用FP32叉积有向距离表达，
  regression见check_joint_block_normals.py，两份独立几何oracle/4world通过。
- EE修复后6次1260帧均error0，正式统计12.851ms全程/10.540首段/14.980次段/
  15.615密集释放；这是feature-normal完整修复前测量，不作为最终版本成本。
  最新版本FP32完整核审计及正式新旧匹配成本继续核验。

- 两类几何误报均已有冻结实测回归：EE内部距离1.424um、VT面内部距离1.671um；
  两者以叉积有向投影构造等价分离向量，补偿积差和FMA均为FP32。
  原始阈值和几何类别不变，非内部特征继续用最近点；108个相关核FP32审计通过。
- 完整feature-normal修复后，warmup+3次1260帧全部error0，正式中位数全程
  13.1706ms。原“局部求解”失败快照实际上由上游法向检查置32位，后续PCG再置16位；
  此首错类别已定位与修复，不能再当作9维LP的数值失败。

### 2026-10-24 本轮改动最终成本

生产参数均为Franka 20×5、RF、线搜索、8轮DAT、1260帧，无录制warmup+3次。
新旧测量共用最终法向修正和同一模型/控制输入；物理轨迹各自在线演化。

| 版本 | 全程 ms/frame | 首段 | 次段 | 密集释放 |
| --- | ---: | ---: | ---: | ---: |
| 旧普通多轮DAT | 9.1082 | 7.5766 | 10.5067 | 12.9894 |
| 当前关节块DAT | 13.1706 | 10.6347 | 15.4765 | 15.7151 |

两组各4次完整运行均error0。证据matched-old-cost.json / final-verified-cost.json。
当前比旧路径仍多4.0624ms/frame（44.6%），不能称为性能打平。改前关节块独立
历史测量15.2578ms，仅作跨版本参考；不替代上述匹配对照。

冻结密集输入最终重测（上限8轮、实际3轮，含准备/去重/传播/验收）：
改前11列10.4344ms/29pivot；当前11列2.9191ms/11pivot；当前9列2.5267ms/11pivot。
37813原行→26625个完全相同约束的代表；最终关节接受向量一致。
证据frozen-comparison.json；不是一次矩阵求逆，也不是一整帧耗时。
法向误报的两份真实失败fixture已加入测试；严格LP、4world oracle、120帧刚柔/
reset与2world独立batch60帧通过；108个核FP32审计通过；Ruff、diff --check通过。
未提交；未恢复旧的整体LP、未引入FP64、未改变物理参数或增加候选容量。
多刚体primitive/G1支持和性能验收仍为此前未完成项，不以Franka通过替代。

最终严格LP回归扩展到1、2、3、11、31维，共60个随机混合LP、4world，
全部通过独立HiGHS oracle；259行Franka与18→6精确去重回归同时通过。
最终完整录制1260帧error0：第1000帧布最高点0.161941m，末帧0.029019m，
对应最终帧图保存在build/joint-block-dat/final-views/。

### 2026-10-24 继续删除局部关节块之外的浪费

用户“做”：保留普通多轮DAT与小规模关节块，删除额外全局扫描、重复准备及同步，
保持原预算/容差/FP32/局部LP定义，完整重测而非用冻结核提速代替整帧验收。

- [ ] 实测小块换基扫描、外围准备/传播各自成本并删除重复工作。
- [ ] 保持普通并行DAT和单个关节块，不增加全局优化问题。
- [ ] 严格LP、真实抓取、源码/产物一致性、完整timing回归。
- [ ] 达到旧普通DAT近似成本；未达到时保持未完成。

检查发现points_program误写ColumnOffset（该入口没有该参数），已编译产物仍为
正确全路径索引；需恢复生成端全路径索引，仅在读取局部LP列时偏移，并重新构建核对。

本轮实现：
- 真正的行比率扫描增宽到1024线程；解析盒界单独处理，删除每个真实行系数的类型分支。
- 基内离基选择/基列选择/方向范数只处理nq项，不做1024线程空归约。
- LastBudget整表删除，只保存nq个BasisBudget；局部重解由活动基右端变化触发，
  inactive行预算变化不破坏旧最优性证书，全1接受量直接复用。
- initialize/prepare独立kernel删除，合并进既有去重clear/compact阶段；
  单次最大8轮的局部接受launch从21降到19，未增加同步阶段。
- BudgetChanged整表及归约删除；Changed数组全线程串行扫描删除，以当前/下一轮
  双缓冲Running整数OR复用既有轮末归约。传播阶段清下一轮标记，finish写下一轮。
- 软体闭合上界处理跳过没有软体闭合端的行；这些行仍参加局部LP及原始行验收。
- 修正points_program源码的错误ColumnOffset引用，重新构建确认产物与原正确产物
  fingerprint相同；没有改变运动路径。

中间验证（尚未含最终基gate与双缓冲停止标记）：60个LP/4world独立oracle通过，
106核FP32审计通过，120帧刚柔/FK/reset通过；全程录制1260帧error0，
第1000帧布最高点0.158787m、指头载荷0.868/0.767N，末帧最高点0.028055m。
同输入冻结DAT 2.59→0.81ms，继续删除小基空归约后约0.69ms；均11pivot、3传播轮。
整帧中间值11.8914ms，匹配普通DAT9.1544ms；两组warmup+3次均1260帧error0。
不能把上述中间值冒充最终版本。最终gate和停止标记仍待同样验收。

最终gate/停止标记版本（合并软体上界之前）已通过：60个严格LP、基右端针对性
消融、world间不同cap/不同早停轮数/replay、120帧刚柔与reset、106核FP32审计。
69个joint_dat声明逐个重建IR指纹，与编译manifest全部一致。
四次无录制1260帧全部error0，全程11.3704ms，首段9.5693、次段13.1669、
密集释放15.1626；同条件普通DAT全程9.1544ms。剩余2.2160ms/帧，性能票保持open。
冻结输入新旧关节及软体接受量均逐位一致，原3次局部进入降至1次，仍11pivot/3轮。
当前保存的可回退验证版本：overhead/dat-before-reuse.py、owner-before-reuse.py、
manifest-before-reuse.json、cost-before-reuse.json。不是原始git状态的回退。

进一步把混合软体上界计算合并到原行验收，删除重复Raw行读取。三缓冲版本严格LP
仍通过，但128线程finish的全程11.9631ms没有收益，不能按“提高复用”直接验收。
正在验证使用与传播相同扫描宽度的finish；如果不优于11.3704ms，撤销这一合并。

用户再次要求核对为何旧多轮DAT加一个小块会变慢：优先定位普通传播重复工作和
局部LP约束扫描，不以关节维数或新增约束笼统解释。三缓冲合并的128线程和
1024线程finish均未改善整帧；已撤回该合并，恢复经过完整回归的双缓冲版本。
1024线程结果见overhead/cost-wide-finish.json；不保留未验证收益的额外缓冲。

### 2026-10-25 约束数量来源核查

用户质疑2.6万行不是实际接触数量。冻结1032帧来源核查：{"fixture": "dense-problem.npz", "frame": 1032, "dat_candidates": 21540, "vt": 3520, "ee": 18020, "soft_only_candidates": 10937, "rigid_only_candidates": 6325, "mixed_candidates": 4278, "finger_pair_candidates": 5828, "generated_joint_rows": 37813, "mixed_rows": 15733, "rigid_only_rows": 22080, "touched_soft_vertices": 28, "joint_dofs": 9}。
rows_program读取整个candidate_count（不是Active列表），VT候选拆3个跨侧顶点对，
EE拆4个，逐对生成关节路径半平面；store_row再过滤全盒无约束的行。
因此37813是显式几何不等式行，不是实际接触数；exact去重26625也不是独立约束数。
22080条行没有软体系数；15733条混合行只涉及28个软体顶点。
后续先处理表示膨胀和冗余，不能拿这些行数当作物理场景必然成本。

### 2026-10-25 修复候选与局部约束膨胀

用户要求不再讨论，实际减少两指/刚柔冗余并恢复速度；沿用FP32、8轮、完整抓取。
- [ ] 查明候选/行的来源，修复有证明的几何冗余而非截断数量。
- [ ] 保持真实相对碰撞、关节兼容、原停止/失败规则。
- [ ] 完整抓取和同输入全程/首段/次段/密集释放性能验证。
证据：1032帧指头实际位置变化约3mm，独立关节参数盒的最大轴宽约127mm；
兄弟指头共享祖先，但旧固定世界法向的路径余项分别累加到两端，使共同运动产生
虚假的闭合预算。先在共同刚体参考系消去纯平移分支之间的共同运动，不影响
含相对旋转的分支，不删软体行。相关定义joint-block-dat合同及数学文档。

用户明确限定：只改DAT narrowphase；不得修改任何broadphase代码/运动盒/BVH。
本轮TranslationPair仅为narrowphase行生成消去共同运动；fk_interval、bounds_program、
BVH及候选队列规则未修改。后续优化限于narrowphase表示与约束筛选。

窄相逐系数支配预实验：1032帧冻结LP按块外顶点/最大系数列寻找每组最小初始
右端的参考，完整盒域充分条件可排除32894/37813行。此数字是CPU离线诊断，
不是已完成GPU性能结果；只删除已证明被蕴含的局部行，原几何仍独立验收。

用户要求复原之前已改的broadphase，然后继续。撤回整个关节参数盒搜索接入，
不只是本轮更改：dat_queries/spatial/search_guard/shape_bounds恢复HEAD搜索规则；
删除关节路径写入D/Curve/Swept以及10列mesh搜索ABI，恢复原body motion的搜索输入。
完整独立关节参数盒与原独立body搜索包络并不等价，不能继续引用旧全盒覆盖结论；
需按用户限定测试真实路径，任何遗漏/穿透必须报告，不重新扩张广相。

恢复广相后的四次1260帧计时均完成，全程10.7750ms（首段9.1336、次段12.3568、
密集释放14.8342），但独立录制在353帧失败，故这些计时不能代表正确性已验收。
阶段探针将首次status定位至joint_solve；冻结该LP可复现第三传播轮失败。
排除支配删行后，全行求解也存在基逆误差：首轮||B V-I||max约0.4664。
删行版本第2轮保留行1485被违反0.001258（归一化单位），下一轮失败；
全行版本的近重复约束暂时限制了错误方向。问题不能归因于广相漏检或放宽容差。
证据candidate-fix/first-live-failure.npz、replay_rounds.py/replay-rounds.log。
正在定位基逆首次失准的换基；此为现有数学恒等式的实现修复，不修改LP定义。

### 2026-10-25 恢复广相后的窄相验证结果

进一步定位：第7次换基经过条件数约4.77e6的近相关基，FP32秩一更新误差随后
传给下一传播轮。最终基本身条件数并不高，故在返回时以原活动行、FP32行主元
消元重建小基逆，不改LP/接受量/容差/换基预算，不增加接触扫描或kernel。
冻结353帧2012行重放：保存基逆最大误差从0.4664降至约1.5e-7，8轮全部通过；
保留全部行与支配删行均通过。新增固定回归fixture在tests/robot/fixtures，62KiB。

本轮已验证：
- [x] broadphase五文件与HEAD一致；关节运动盒生成与所有搜索接入已移除。
- [x] 共动几何消去与完整盒域支配删行；224个独立LP蕴含证书、64个共同运动FK样本。
- [x] 原259行及新增2012行fixture，4world几何/盒界/保存基逆验证；60个随机LP对HiGHS。
- [x] 120帧刚柔混合、关节FK与reset；固定/浮动根各64个窄相Taylor包络样本。
- [x] 105个相关编译核无FP64；68个joint DAT声明与实际artifact指纹一致。
- [x] 1260帧录制完成；核对第一次及第二次抓取关键画面。
- [x] 新源完整计时：1次预热+3次测量，每次1260帧完成且error0。
- [ ] 达到旧普通DAT相近性能：仍有约1.09ms/帧差距，性能票保持open。
- [ ] 原独立body broadphase对任意独立关节参数路径的覆盖未证明；保持用户禁止
  改广相的边界，不把有限场景通过误报为通用安全性证明。

| ms/frame | 改前联合块验证版 | 本轮最终 | 旧普通DAT同输入记录 |
| --- | ---: | ---: | ---: |
| 全程 | 11.3704 | 10.2479 | 9.1544 |
| 第一次折叠 | 9.5693 | 8.6476 | 7.6313 |
| 第二次折叠 | 13.1669 | 11.7028 | 10.5390 |
| 密集释放 | 15.1626 | 13.8935 | 12.9754 |

证据位于build/joint-block-dat/candidate-fix：cost-final.json、record-inverse.log、
solver-inverse.log、reduction-final.log、live-final.log、precision-final.log、
source-final.log、envelope-final.log、views/frame420.png和frame1000.png。
同输入完整轨迹timing包含轨迹改变的影响，不能直接解释成某一个kernel的独立收益。
未提交，未改暂存区；未保留临时逆矩阵误差诊断gate。

### 2026-10-25 用户要求解释换基与当前overhead（只读核查）

本次未改生产代码。重新运行同一输入、1081–1120帧，分别普通8轮DAT和联合块8轮DAT，
以Nsight node插桩归因（不能与无插桩整帧计时直接相加）：
普通接受refine合计1.0034ms/帧；联合接受合计2.2600ms/帧，差1.2566ms/帧。
联合拆分：joint_prepare0.54236、points0.18136、reset_rows+rows0.24007、
deduplicate0.09965、propagate0.74880、finish0.29039、publish0.15734。
propagate包含普通标量工作、局部LP扫描/换基及最终小基逆重建，尚无内部独立计时，
不能把0.7488全算给9x9分解。普通接受18launch/DAT，联合24launch/DAT，21DAT/帧，
净增126launch/帧；早停跳过工作但仍执行图内后续空kernel。
资源：prepare每world一个128线程CTA，64regs、39008Bshared、0local spill；
propagate63regs、17472Bshared、0local spill。prepare的body初始处理仅tid<B，
Franka10body只用10线程；关节链逐层双向传播同步。局部LP每world一个1024线程CTA，
比率扫描可并行，换基次序串行，小基代数只有nq线程工作。每pivot重新读保留Local行，
因此有重复数据访问，但本次没有L2事务计数，不能推断带宽饱和。
此外最终基逆重建在full-motion gate通过后目前仍执行（counts[3]==0分支），
而all-ones后续无需基复用，这是可避免的工作；本次解释请求未擅自改动。
证据：build/joint-block-dat/overhead-explanation/{ordinary,block}.{nsys-rep,sqlite,attribution.json}，
及对应profile.py、calls.json。两条轨迹会不同，差值是同输入同帧窗的运行结果，
不是在相同冻结状态上的逐核消融。普通/联合DAT全阶段kernel累计6.8684/7.4217ms，
差值小于接受段差值，说明不能忽略轨迹导致的其余工作量变化。

### 2026-10-25 用户要求去繁就简并落实性能

- [x] 删除局部第二套去重/身份/代表维护，复用外部候选与几何。
- [x] 保留必要投影，移除重复小矩阵计算并驻留复用拓扑；核对旧IPM的驻留/早停实现。
- [x] 完整接受gate跳过无用基维护；初始化并入窄相，保持同步多轮与关节block。
- [x] FP32、broadphase不变、无调参；独立oracle、真实抓取和完整计时验证。
按joint-block-dat合同及数学定义实施。不将外部接触身份等同于代数行相同：删除
内部去重意味着连续保留合法约束，不能据此丢掉不同跨侧条件。

本轮实际删减（实施中，最终验收前不关闭性能票）：
- 删除局部哈希、代表行索引、支配筛选及三个去重阶段；所有合法窄相行连续保留。
- 共同平移分支的拓扑关系从每outer重算改为GPU初始化一次，多world共享。
- 初始右端在窄相写行时直接生成，接受变量初始化融合在同一阶段；无新同步。
- 投影只保留实际需要的6列临时矩阵；空间变换存位置差，以叉乘代替含零的稠密乘法；
  每关节消元的倒数及标量载荷只计算一次。未改变投影的质量度量或目标。
- 仅删除去重时完整timing为10.260ms/帧，对照改前10.248ms，不能声称获得提速。
- 缩小工作区单独实验没有提速；32线程准备核实验变慢，已撤回，保留128线程。
- 投影独立稠密参考：固定/浮动根、链/分支、旋转/平移混合、3/10/30body、4world，
  共32组。原版最大广义坐标误差3.16e-5，新版3.09e-5；两者正规方程残差均满足
  按FP32运算累计误差给出的界。旧测试固定坐标容差在长链上过严，改为检验原单位
  正规方程残差并记录坐标误差；没有放宽生产求解gate。
- 60组随机局部LP、259/2012行真实fixture及重复行/不同预算/basis gate先行通过。
  最终融合及完整接受gate变更后仍需重新执行，不以先行结果替代最终验收。

最终验收与保留实现：
- 四个受影响生产文件合计2130→1931行，净删199行；每DAT的联合接受阶段24→20次
  kernel启动，即Franka每帧少84次。没有新增同步阶段，没有减少传播/换基上限。
- 完整接受gate单独回归验证：不换基、不重建或写回无用基；真实259/2012行及
  60个随机混合LP、4world重复重放、活动基变化判定均通过。
- 120帧刚柔混合FK/reset、固定/浮动各64个路径包络样本、64个共动几何样本通过。
- 32个投影与独立稠密正规方程比较通过。树拓扑shared复用保留；进一步缓存全部
  姿态/惯性/关节帧的实验单核变慢，已撤回，不将无收益的缓存留在生产代码。
- 71个当前joint DAT/投影/发布声明与artifact匹配；102个相关核无FP64；退休的8个
  joint DAT artifact入口已从当前manifest删除。旧二次去重及支配证书从现行数学说明移除。
- 最终源1次预热+3次1260帧计时全部error0；另行1260帧录制完成并核对两次抓取画面。
- broadphase五文件仍与HEAD一致；未动暂存区、未提交。

| ms/frame | 本轮改前联合块 | 最终联合块 | 同机重测普通DAT |
| --- | ---: | ---: | ---: |
| 全程 | 10.2479 | 10.0199 | 9.0040 |
| 第一次折叠 | 8.6476 | 8.4589 | 7.4725 |
| 第二次折叠 | 11.7028 | 11.5031 | 10.3963 |
| 密集释放 | 13.8935 | 13.8419 | 12.9491 |

全程改善2.23%，仍比普通DAT多1.016ms/帧；**性能打平票继续open**，不能因为删代码
和启动数就宣布达标。场景输入/20×5/RF/线搜索/8传播轮一致，但各路径轨迹不相同。

最终1081–1120帧Nsight node插桩：联合接受2.1059ms/帧（改前2.2600）；
prepare0.5246、points0.1307、rows（含初始化）0.2391、propagate0.7416、
finish0.2933、publish0.1766。propagate同时包含普通软体传播及关节块求解，不能
将其全计为9×9代数。去重阶段为零；准备/路径/生成/发布仍共约1.071ms/帧。
这些是插桩kernel累计，不能严格分摊无插桩整帧的1.016ms差值。未采集L2事务量，
不声称已证明带宽饱和。prepare从64regs/39008Bshared到56regs/24640Bshared，均无spill。

最终证据：build/joint-block-dat/simplify下cost-final.json、cost-ordinary.json、
solver-final.log、regression-final.log、projection-final.log、source-final.log、
precision-final.log、record-final.log、block.attribution.json、views/frame420.png、
views/frame1000.png。原独立body broadphase的通用路径覆盖证明仍未解决；没有为了
本轮优化修改该用户明确禁止改动的边界，也没有把有限回归当作普遍安全保证。

### 2026-10-25 按用户要求落实旧IPM执行方式

- [x] 对照旧IPM的驻留、小矩阵warp执行、并行约束计算与停止gate，落实到关节块。
- [x] 同冻结输入比较实际工作、正确性、资源和耗时；不得仅以整帧轨迹差异归因。
- [x] 完整Franka 20×5、8轮、1260帧及FP32/多world回归；报告与普通DAT差距。
本轮不改变LP、有限轮预算、数学容差或broadphase。保留同步Jacobi和关节块完整求解。
旧IPM在128线程CTA中用单warp完成三角求解；当前局部LP却在小基代数中反复
同步1024线程。先移植参与范围隔离：基代数warp内同步，约束读取/归约全CTA。

本轮实验与保留方向：
- 单纯把小代数换成warp内shared循环没有稳定收益；整块80KiB约束缓存也没有
  整帧收益（试跑10.118ms），均撤回。未保留线程数/缓存分支或新求解路径。
- 只将基逆重建改为每lane一列的寄存器消元；行交换是寄存器本地操作，主元列
  shuffle。原有限精度证书、FP32主元及最终逆重建保持不变。
- 当前活动原行驻留shared，基变化只加载新进入的行；方向修正不再读取原始行。
- 投影后/前向每8lane处理一个刚体，矩阵行驻留寄存器，只有树层间同步；删除
  多余P初始复制和JointLoad临时数组。独立32组正规方程参考通过。
- 首轮微基准固定投影输入约28.95→14.51us，方向最大差5.59e-9；最终整帧尚待。
- 早期冻结脚本顺序计时受到GPU频率波动，改为交替重放；259行fixture是11维，
  未重编译其变体之前不能据其变化归因。2012行fixture为9维。最终将完整编译
  并记录两者输出、实际工作和交替计时。
- 中途warp布局变体在1维上触发TileLang不可变别名作用域错误，已删除该重排，
  保留原并行小基更新，只保留独立的寄存器基逆重建；1/2/9/11/31维factory通过。

### 2026-10-25 删除接受前投影并精简执行流程

用户要求处理掉投影步骤，并指出9自由度路径相对31关节G1的流程过重。
- [x] 关节块直接提取trial相对关节坐标，与路径准备融合，不再执行质量加权树投影。
- [x] 删除块路径不使用的旧IPM目标/平面工作区；不改broadphase、预算或gate。
- [x] 独立坐标/FK/包络、局部LP、multiworld/reset和完整Franka两次抓取验证。
- [x] 报告相同计时范围下的成本，区分G1默认2次DAT/帧与混合路径21次/帧。
这是方向选取的改变，不是质量投影的等价实现。原trial保持不动；路径安全仍依赖
原包络及候选覆盖前提，不能声称该改动解决了既存广相覆盖证明缺口。

已落实：取消块路径prepare调用；一次提取每个关节坐标，shared内供路径准备复用。
坐标读取与初始化共用一份几何函数；FK、原包络/状态gate和失败禁止发布不变。
块路径不再分配H/G/Linear/Curvature/Gap/DetectionGap/Motion/Support/Children，
旧独立IPM仍有其自己的目标投影；没有把新路径偷偷回退到旧IPM。
每DAT接受段20→19次launch，每帧420→399；没有减少20×5或8轮传播预算。

独立验证：32组固定/浮动、链/分支、3/10/30body、4world；独立SE(3)组合与
joint_geometry坐标oracle、完整接受重建trial、失配trial、奇异坐标禁止发布、
graph重放均通过。64×2包络样本、64共动样本及120帧FK/reset通过。
旧质量投影32组正规方程oracle和独立IPM解析QCQP/失败发布回归通过。
局部LP60随机样本、259/2012原行fixture、4world、完整接受gate/基复用通过。
最初T.sin/cos编译出的libdevice大角缩减含FP64，严格审计发现后改为FP32接口，
中止该版本计时；最终102相关核FP32审计通过，65项joint DAT源/artifact一致。

固定输入、交替重放微基准（含全部准备启动成本）：旧prepare+points30.748us，
树投影优化中间版16.625us，最终直接坐标+points9.166us。方向改变，不能将其
当作质量投影等价实现。局部LP冻结输入的输出则完全相同：259行11维8轮
122.096→106.708us，2012行9维8轮489.997→413.820us；Work分别仍为
[3,1,11,0]与[8,8,31,0]，没有靠少迭代获得这些局部提升。

完整Franka1260帧，1次预热+3次重放均error0，20outer×5PCG/RF/线搜索/8轮相同。
| ms/frame | 本轮前关节块 | 最终直接坐标关节块 | 同机重测普通DAT |
| --- | ---: | ---: | ---: |
| 全程 | 10.0199 | 9.4521 | 9.0064 |
| 第一次 | 8.4589 | 7.9314 | 7.4812 |
| 第二次 | 11.5031 | 10.7943 | 10.3963 |
| 密集释放 | 13.8419 | 13.2707 | 12.7819 |
关节块最终全程样本9.4092/9.4521/9.9636，第三次后段有波动，按约定取中位数；
保留原样本，不删除慢样本。路径不同，整帧差值不能全部归因于同一份计算。
与普通DAT仍差0.446ms/帧约4.95%，性能完全打平票仍open。

1081–1120插桩核累计ms/frame：prepare删除；points0.1990（原prepare+points
0.6553），rows0.2107，propagate0.7422，finish0.2854，publish0.1696，总计
1.6069，原2.1059。真实传播时间未显著下降，不把冻结LP收益外推成整段等比例提速。
points57regs/3824Bshared/0local；propagate56regs/17488Bshared/0local，原63regs。
没有采L2事务，不声称已证明带宽变化。五个broadphase文件仍与HEAD一致。

证据：build/joint-block-dat/direct-path/{cost-final,cost-ordinary,micro,block.attribution}.json，
path/solver/live/envelope/projection/legacy/precision/source.log；局部交替计时见
build/joint-block-dat/ipm-execution/frozen-timing.json。G1旧IPM默认每帧2次接受，
混合路径21次，比较总时间必须注明该不同，不能直接按31与9的维数比例归因。

最终FP32版本独立录制1260帧error0，核对420/1000帧两次抓取及1260帧释放画面。
记录的joint_errors绝对最大1.1921e-7（各行沿既有定义，非统一物理单位），布顶点
最低z=1.6947e-5m。图像见direct-path/views；完整轨迹record-final.npz。
最终重跑120帧FK/reset及两种根的包络/共动检查通过。没有把已通过这些有限场景
写成通用候选覆盖证明：该证明缺口及与普通DAT完全打平两项继续open。

### 2026-10-25 解释普通多轮与关节块的数据访问差异（只核查）

- [x] 逐项核查变量用途、访问范围、每轮/每pivot工作及同步边界；不修改算法。
- [x] 核查实际普通对照的分支，避免将shared实验当作当前生产对照。
普通8轮实际执行dat_refine：首次建立Owners/Values/Bounds/Entries索引，之后bounds
仍扫Active做变化检查，只在开启端Next!=Previous时重算bound；gather只对Dirty
owner读取Entries/Bounds，但Previous和Dirty仍逐owner更新。不是零全局流量。
关节块propagate只用world级Running：普通软体部分每轮重新遍历Active，刚柔部分
扫描全部Rows的Soft，符合条件时读取Raw；局部simplex每pivot流式扫描Local，
缓存仅覆盖小基，不覆盖全部约束。finish每有效轮完整读取Raw验收并重算Budget，
逐软体写FinalFactors/FinalSoft并将下一轮输出缓冲重置Caps。
Rows生成遍历4*candidate_count+n*planes，没有复用旧Active作为关节行充分筛选；
不应直接复用旧标量路径筛选来裁掉独立关节参数约束，需要匹配新路径语义。
新增每行FP32/Int32存储(nq=9)：Raw36+Local36+Bound4+Budget4+SoftId8+Soft8+Scale8
=104B，未计原候选/Geometry/Path。VT最多3行、EE最多4行，与旧每候选8float
不能直接按同等行数比较。2012行原始/变换系数各72432B；31pivot只计一次Local
读/行/pivot约2245392B逻辑读取，另有gate、元数据、Raw传播/验收读取。
这些是源码逻辑字节数，不是实测L2或DRAM事务。8次finish读取Raw约579456B。
小基9×9逆324B、活动原行324B驻留shared，最终逆重建寄存器；大行表在global。
每DAT普通refinement18次launch，关节接受19次；故净增加1次launch不能解释所有
额外工作。关键是每阶段访问内容及局部gate变化，不是单纯启动数或9维矩阵大小。
定位证据：dat.py:101起、dat_refine.py:bounds_program/gather_program、
joint_dat.py:rows_program/propagate_program/finish_program、block_acceptance.py。
本核查未声称已分摊每一项ms，也未将共同的普通传播工作计为纯新增开销。

### 2026-10-25 恢复旧多轮DAT复用与访问方式

- [ ] 恢复冻结bound缓存、局部变化检查、按软体owner邻接归约；关节树保留一个完整块。
- [ ] 删除每轮重复最终发布与全行证书；最终发布前保留一次完整几何验收。
- [ ] 不改broadphase、预算、FP32和可行性要求；冻结输入/多world/完整两次折叠验收。
- [x] 与改前及普通多轮DAT同机比较完整成本，失败或变慢方案不冒称完成。
- [ ] 实现用户要求的复用效率并提速：本轮未达成，生产候选全部撤回。
当前设计将下一轮标量bound更新融合到已有轮末阶段，使下一次传播直接按邻接
读取缓存；保留同步Jacobi代次，避免额外的每轮kernel边界。邻接只在每次冻结
几何生成时建立，初始化成本必须计入整帧。合同先更新，数学生成式不变。

首轮缓存版完整1260帧与改前逐元素一致，但总成本增加；prefix/indices新增成本和
轮末重复原行核验抵消复用收益。继续缩短prefix依赖链，复用Cursor作变化标记，
把原行完整验收移至最终发布前，局部LP及单调检查不变；不调整容差或求解预算。

CSR缓存实现同机全程9.88ms，改前9.47ms，未达标，撤销其额外prefix/indices及
Owners/Values副本。改为保留已有Active访问顺序，只缓存scalar bound，开启端
不变则复用；三缓冲让变化判定与下一轮cap重置独立，无新增每轮kernel。

无额外CSR的bound缓存仍较改前慢（全程9.65ms），未保留。尚未测量缓存命中率，不能归因为多数开启端变化；新增比较/写缓存没有证明收益。接下来仅保留删减重复原行核验和发布
的版本，避免以复杂缓存代替本来很便宜的标量计算；不声称已恢复Dirty owner。

补充执行布局对照：缓存owner归约原本只有4个warp，却因与局部LP同核而以1024
线程CTA执行。临时测试恢复128线程并按4个owner/CTA归约；LP全行仍循环覆盖，
不删行或减少pivots。未验收前不将该候选记为生产收益；失败则恢复精简双缓冲。

128线程+每warp一个owner的旧式布局完整1260帧9.8675ms，仍失败，撤回。
生产候选恢复只删重复证书/发布的双缓冲实现；缓存路径、prefix/indices、附加索引
和mask全部从生产源码撤回，块求解恢复1024线程。要求的彻底恢复效率仍未达成，
不能以这些失败实验关闭任务。接下来对精简候选做完整验收和重复A/B计时。

最终验收结论：本轮未达成性能要求，撤销全部新增缓存/索引/三缓冲/线程布局、
最终单次核验及静态finish变体。恢复本轮开始时的四个源码文件和对应artifact
manifest（逐文件备份恢复，不使用git reset，不回滚用户此前工作）。合同回到
原每轮验收与双缓冲发布；所有候选只保留在build证据目录。

同机同输入1260帧、20outer×5PCG、8DAT轮、RF/线搜索，1次预热+3次全程重放，
各分段取三次中位数；全部error0：

| ms/frame | 全程 | 第一次 | 第二次 | 密集释放 |
| --- | ---: | ---: | ---: | ---: |
| 改前/最终恢复 | 9.4870 | 7.9712 | 10.8766 | 13.1670 |
| 未采用精简候选 | 9.4911 | 7.9451 | 10.8991 | 13.4690 |
| 普通多轮DAT | 9.0753 | 7.5153 | 10.4721 | 13.0922 |

精简候选全程与改前基本相同，密集释放增加约0.302ms，不能称提速。
其轨迹首次在225帧分叉：点最大差7.1324e-6m；全程最大点差0.056743m，
最大pose分量差0.018174（pose各分量单位不同）。不能据此断言算法错误或确定
分叉成因，但在无性能收益下不保留该运动变化。普通多轮DAT的运动定义不同，
整帧差值不能全部当作同输入核开销。

候选经过60组随机混合LP/4world、259/2012行冻结回归、32组FK路径、reset、
新增奇偶轮/早停/原行异常拒绝检查，及133个artifact的FP32扫描，均通过；
这些不足以证明用户要求的效率，因此全部生产改动撤回。恢复版本另核对源码
与65个artifact的指纹并重新录制完整1260帧。
证据在build/joint-block-dat/reuse；rejected-specialized-*明确标识未采用候选，
cost-before-final.json标明原owner绑定和原artifact manifest。未采L2事务，
不把源码字节估算或缓存实现本身当成访存收益证据。

恢复验收：四份源码及artifact manifest与本轮开始备份逐字节相同；完整1260帧error0。
恢复轨迹对旧保存基准：{"positions": {"equal": false, "max_abs": 0.07735872268676758}, "poses": {"equal": false, "max_abs": 0.25589144229888916}, "source_restored": true, "manifest_restored": true}。

补充纠正：恢复相同源码、相同artifact manifest后也不与旧录像逐元素一致。
输入metadata/options/dt/outer均相同；首次positions/poses差异在306帧，controls
在307帧开始分叉。因此此前候选225帧的分叉不能单独归因于修改，撤回依据是
性能无收益且密集段回退。相同版本长程复现差异另记open，未查明根因，不能
把候选的轨迹差当作算法错误证明，也不能宣称当前长程确定性已通过。
恢复后的420帧与1000帧渲染均确认布仍被夹起，两次抓取保持；图像位于
reuse/restored-views。该视觉检查不消除长程跨运行数值轨迹分叉票。

### 2026-10-25 当前关节块与G1旧IPM实测对照

用户要求：跑G1对比旧IPM。本轮仅做基准与证据收集，不修改生产算法或碰撞形状。
- [x] 在原G1球/胶囊模型上运行当前关节块，并与同频率旧IPM比较（后续“改好”授权后完成，见下一节）。
- [x] 重测旧IPM默认每帧2次与每outer接受（每帧21次）的完整时间。
- [x] 记录成功/失败状态、关节误差和实际计时范围，不对失败路径排名。
核查文档：contracts/joint-block-dat.md、math/joint-block-dat.md。
初步发现：JointBlockAcceptance明确拒绝model.analytic_collision；需实际确认阻断，
不通过修改为mesh或绕开检查伪造原G1的生产验收。

实际运行当前joint_dat="block"于原G1模型，在初始化阶段ValueError：
Joint block DAT currently requires mesh collision surfaces。完成0帧，无有效timing。
原模型30个body/29个joint；原解析球/胶囊保持不变。未绕过保护或转换mesh。
故当前生产新块与原G1旧IPM的同场景速度对照尚未完成；不能拿Franka的76.5us
说明G1已接入，也不能报告新块比旧G1 IPM更快。

旧IPM使用同一输入hash、20outer×5PCG、RF与线搜索。各5秒模拟；20ms250帧，
40ms125帧；各一次完整预热+三次重放中位数，无录像、初始化/编译不计时。
每帧2次是预测后一次+最后outer一次；21次是预测后一次+20outer各一次。
|步长|默认2次接受 ms/frame|每outer接受21次 ms/frame|
|---|---:|---:|
|20ms|2.0197|6.7137|
|40ms|2.2728|9.4724|
全部16个预热/计时运行error0；另行四次完整轨迹记录也error0。
原先首次IPM命令误传dat_max_passes=8，被参数检查拒绝；移除这个只属于普通
传播的选项后重跑，不改IPM预算或gate，不将该无效启动纳入timing。
ipm-default-dt20: 最大关节点距离9.8090107e-08m；最大scaled residual9.8086897e-08m；最低解析表面z=-0.001856559m；最终根高度0.080424339m。
ipm-every-dt20: 最大关节点距离1.0366533e-07m；最大scaled residual1.0172217e-07m；最低解析表面z=-0.0015740963m；最终根高度0.074601121m。
ipm-default-dt40: 最大关节点距离1.0042514e-07m；最大scaled residual9.983003e-08m；最低解析表面z=-0.0010998562m；最终根高度0.086786628m。
ipm-every-dt40: 最大关节点距离1.0279963e-07m；最大scaled residual1.0187269e-07m；最低解析表面z=-0.0018837772m；最终根高度0.077737778m。
证据：build/joint-block-dat/g1-comparison/summary.json、各cost/record.json与npz、block-dt20.log。
测试入口为该目录run.py/remaining.py，仅覆盖测试选项joint_dat_interval，不改生产代码。
未新增FP64生产代码；旧IPM参考路径保留其原有精度，与新块全FP32要求区分。
当前缺口为primitive几何接入，不是已有G1速度对照中发现新块慢。

### 2026-10-25 补齐G1原生primitive关节块DAT

用户授权“改好”：补齐原G1球/胶囊与平面几何，随后重跑同频旧IPM对照。
- [x] 在既有行生成阶段用球心/胶囊端点生成平面约束，复用关节路径与局部求解。
- [x] 保持原broadphase、原碰撞模型、预算/gate和全FP32新路径。
- [x] 独立几何/关节验证与G1两档步长完整回归；同频旧IPM性能对照。
- [x] 检查mesh/Franka回归和生成核精度，记录未通过项。
本轮范围为旧IPM已支持的primitive-plane G1；不绕过primitive动态碰撞检测，
尚未支持的primitive-FEM/primitive自接触组合仍需显式拒绝，不能默默遗漏。


实现与验证：
- 原GPU形状表直接产生球心/胶囊端点平面行，复用现有FP32路径与求解；解析纯平面路径省去无用的普通候选准备，不新增kernel阶段。
- 首轮20ms/40ms回归分别暴露维数gamma误差估计过松。没有放宽8e-7长度预算，改为FP32向下/向上FMA区间证书；独立稀疏消减行测试同时检查安全通过与真实违规拒绝。数学文档仍保留原gamma充分界的推导，当前更紧的实现证书在组件contract明确说明；未改变量、约束或验收预算。
- 120帧测试发现浮动根四元数乘积未归一化而累积轴误差。FP32发布对根归一化，与子体一致；旧IPM精度路径不变。
- check_joint_primitive：48条独立FK路径×17采样、两平面、球/胶囊、4world几何、初始穿透禁止发布、120帧真实模拟/reset全部通过。
- check_joint_block_solver：60组随机混合LP/4world及259/2012行冻结fixture通过；check_joint_path：32组树/链/FK/replay通过；check_joint_block_live：120帧mesh/FEM回归通过。
- 103个新路径artifact的FP32审计、66个joint_dat源码/artifact一致性审计通过；旧IPM七个参考binary与改动前逐字节相同。
- 五份broadphase源码对HEAD无diff；没有改广相、原G1形状、传播预算、求解预算、原数值容差。
- Franka完整1260帧，预热一次加三次计时及独立录制均error0。全程9.39694、首次7.87160、第二次10.78362、密集释放13.15153 ms/frame。420/1000帧与保存基准同相机检查均夹起；不能把两张图或完成状态解释为所有抖动/长程确定性问题已解决。
- 原G1完整5秒模拟，两档dt均通过：新块最大关节点距离分别1.636e-7/1.605e-7 m，最低解析表面z分别+7.777e-7/+7.976e-7 m。旧IPM参考最低表面z分别-1.574/-1.884 mm，故两者安全精度和实际轨迹不同，不能把整帧差全归因于同输入核效率。
- 完整同频成本：20ms新块4.69965 vs旧IPM6.84380 ms/frame；40ms新块6.69291 vs旧IPM9.37727。均20outer×5PCG、RF+线搜索、每帧预测一次加20outer各一次接受。保留旧IPM原gate/预算；它不是新块失败回退。
- 支持范围仍仅解析球/胶囊—静态平面；动态primitive-FEM/自接触组合显式拒绝。原mesh广相能否覆盖关节参数全盒仍是既有open安全边界，不因本轮G1平面测试关闭。
证据目录：build/joint-block-dat/g1-native，含summary.json、原始cost/record、测试日志、old-ipm-identity.json和franka-views。

### 2026-10-25 关注每迭代速度

用户要求以每迭代成本为重点，不能把整帧除20冒充一次DAT求解。
- [x] 逐graph node归属准备/行生成/求解/发布，预测调用单独排除。
- [x] 统计实际传播、局部解、换基和旧IPM Newton步数，区分gate空启动。
- [x] 保存完整分布及资源，记录小步长与大步长差别，不改算法或调参。

计时：Nsight逐节点追踪全5秒，20ms有5000次outer、40ms有2500次outer。
下表为每个outer的DAT组件GPU核时间总和，单位us；不包含PCG、物理装配、预测那次DAT、组件之外的表面发布/bind。另给首个准备核到FK发布核的设备时间跨度，包含这段图内空隙。追踪开销存在，端到端排名仍取上节无profiler运行。

|步长|实现|准备及行生成|求解含gate|FK发布|核总和|图内跨度均值|跨度P95|
|---|---|---:|---:|---:|---:|---:|---:|
|20ms|block|28.816|126.842|9.993|165.650|167.127|381.086|
|20ms|ipm|80.397|129.334|46.345|256.076|256.607|542.962|
|40ms|block|29.540|221.547|10.068|261.155|263.074|483.015|
|40ms|ipm|82.335|262.989|45.835|391.158|391.930|648.043|

实际工作计数使用单独的GPU日志复制重放；这些额外复制不进入计时路径。
- 20ms：block所有outer实际传播2轮，每outer平均局部解0.5802次、换基7.3112次（最大42）；实际行平均5.2578/最大62。第一轮propagate 102.174us，第二轮propagate 3.806us，后六轮空启动核合计14.176us。旧IPM平均Newton 2.4252步，真正进入迭代时平均7.0706步，最大22步。
- 40ms：block所有outer实际传播2轮，每outer平均局部解0.8816次、换基17.3140次（最大44）；实际行平均20.8272/最大64。第一轮propagate 194.864us，第二轮propagate 4.395us，后六轮空启动核合计14.729us。旧IPM平均Newton 6.0068步，真正进入迭代时平均7.8954步，最大16步。

结果：20ms求解本体基本打平（126.8 vs129.3us），收益主要来自准备/发布；40ms求解221.5 vs263.0us。8轮最大预算不等于八次局部重解，当前G1只有第一轮可能求解、第二轮确认不变，其余gate退出。仍支付约14–15us尾部空kernel时间；大步长主要增加首轮换基工作。没有直接测量megakernel内部每个Newton或每个pivot的独立时间，不能用两种算法不同工作单位相除宣称单步优势。
资源：新31维propagate为64寄存器/thread、25008B shared；旧IPM solve为152寄存器/thread、72176B shared，二者报告localMemoryPerThread均0。这是编译/追踪资源，不是L2实测，不据此宣称L2下降比例。
证据：profile.py、iteration_summary.py、iterations.json、*-counts.json及四份nsys-rep/sqlite。20ms两次追踪默认在范围结束停止进程，追踪覆盖全部预定节点；完成状态由独立无追踪运行及counts重放确认。40ms显式capture-range-end=stop，原进程也报告error0。首次诊断误在capture中分配日志导致失败，随后改为capture前预分配；失败启动未纳入数据。

### 2026-10-25 优化局部simplex每迭代成本

用户授权“优化”，重点为每次DAT/局部求解而非整帧均摊。
- [x] 合并比率、并列主元强度、编号选择，减少全CTA归约与同步，不改变换基规则。
- [x] 核查早停后的空启动能否在保持同一传播定义下消除；未验证方案不得保留。
- [x] 同冻结输入比较输出、实际工作、资源及性能；跑G120/40ms及Franka回归。
- [x] FP32、原容差/预算、原broadphase保持不变，只保留可验证的优化。
依据：contracts/joint-block-dat.md、math/joint-block-dat.md。旧版源码和artifact manifest备份在build/joint-block-dat/pivot-reduction。


保留的改动：
1. 比率/主元/编号按同一字典序两级warp归约，代替三次顺序全CTA归约。约束读取次数、FMA次序、并列规则与换基预算不变；没有删除约束或改变LP。
2. 没有标量块时，全问题只有一个关节块。完整求解和原行验收后直接结束；不启动下一轮“不变确认”和尾部空轮。混合场景的用户8轮与动态gate完全保留；没有模型身份分支。
3. 用户补充多轮simplex应热启动：核查已有实现保留上一轮可行点、基、基逆和基右端。活动基右端不变直接复用，否则用当前点的下界行修复失效基；没有每轮重置。实际密集fixture八轮换基分别16/3/2/2/2/2/2/2，共31次。本轮没有冒充新增热启动，也未改成跨outer复用旧几何。

验证：新版60组随机LP、4world、259/2012行冻结、并列约束、完整接受gate、基右端复用/重解、1/9/31维单块与HiGHS、reset均通过；primitive几何、120帧真实混合路径、103kernel FP32审计、66个源码/artifact指纹一致均通过。只重编译31个propagate变体，其余binary不变。五份broadphase源码对HEAD仍无diff。Ruff与git diff --check通过。
初版自定义归约用threadIdx直接索引fragment使编译器生成每线程完整数组，生成代码审查发现后中止编译；改为明确Parallel分布读取，未进入任何计时/生产验收。最终两级warp只保留每线程一个候选。

完整G1两档5秒与Franka1260帧的positions/poses（Franka还包括controls）与优化前逐元素一致。每档独立记录均error0；计时运行全部完成。无需重新解释材料、接触或关节差异。

每次outer DAT实测（us；全程Nsight，排除预测调用；跨度包括组件内图间隔）：
|dt|之前跨度均值|之后跨度均值|之前求解核合计|之后求解核合计|之前跨度P95|之后跨度P95|
|---|---:|---:|---:|---:|---:|---:|
|20ms|167.127|138.534|126.842|99.136|381.086|304.477|
|40ms|263.074|222.658|221.547|179.923|483.015|454.153|

31维块kernel资源：shared25008→13104B；寄存器64/thread不变；localMemoryPerThread仍0。没有采L2事务，不把资源量当作L2流量测量；也不声称寄存器不变时占用率必定提高。
固定输入旧/新artifact交替重放、每图40次完整传播及相同重置：259行174.237→162.364us；2012行413.389→365.303us；G1冻结10行224.816→207.867us。输出逐元素一致，实际求解/换基次数相同；G1只移除已证不变的后续轮。微基准存在频率波动，不以某次最快值排名。
初次无profiler全程：G1 20ms4.31638、40ms6.67343 ms/frame；Franka9.70707，较此前不同时间测量有波动，未将其直接当作回退或收益证明。随后以保存旧artifact和原owner调度交替old/new/new/old完整Franka，每次预热一遍再测一遍，无其他GPU测试并发。
- old两次结果的中位数：全程9.63372、首次8.18041、第二次10.95491、密集释放13.58965 ms/frame。
- new两次结果的中位数：全程9.50058、首次7.98591、第二次10.87755、密集释放13.40653 ms/frame。

因此Franka全程基本持平，不能把冻结局部约12%收益宣称整帧同幅收益。G1每DAT约17%/15%下降包含合法删除无依赖尾轮；并非仅归约修改的纯加速。旧版对比由compare_live.py显式加载manifest-before中的binary及owner-before，报告里的通用source_identity不是该临时旧绑定的唯一身份，复现需同时使用这些保存文件。
证据：build/joint-block-dat/pivot-reduction/summary.json、bench.json、warmstart.json、iterations.json、对应nsys/sqlite、tests和全程cost/record。未提交。既有候选全盒覆盖证明边界和其他未授权问题保持open，不借本轮优化关闭。

### 2026-10-25 继续优化，包括Franka

用户要求继续优化，并覆盖Franka，不仅看G1。
- [x] 测量Franka稀疏和密集段的每次DAT及传播核耗时。
- [x] 针对实测热点降低同步/数据流转，保留热启动、原精度/预算及broadphase。
- [x] 同冻结输入、完整Franka和G1回归；性能收益不足的候选撤回。
- [x] 更新每迭代成本、完整计时及资源证据，不把轨迹变化当成算法提速。
源码与artifact备份：build/joint-block-dat/franka-refine；沿用joint-block-dat合同和数学定义。

首轮候选同时移动基初始化、跳过零掩码atomic和零系数消元。随机/冻结/live测试通过，G1全程与旧结果一致，但Franka1260帧record自318帧分叉，最大位置差0.05377m；该候选全场景成本不作为同轨迹提速证据。恢复消元顺序的隔离候选仍分叉，尚不能把分叉唯一归因于消元。340帧旧artifact诊断也与1260帧旧record不同，说明记录配置本身也影响确定性；同样1260帧旧artifact重放则与历史基准逐元素一致。因此停止采用这两项改动，保留原初始化和浮点路径，改为仅消除后续热启动轮不使用的整数掩码构造及零掩码原子写。此确定性现象未被解释为求解数学错误或已解决；候选1/2与manifest保存于franka-refine目录。

整数掩码候选：Franka1260帧与同配置旧artifact逐元素一致，G1两档轨迹亦一致；随机LP/混合/primitive/FP32与指纹测试通过。固定输入长重放259行104.115→102.999us、2012行354.483→356.109us、G1 178.963→181.670us，未见稳定局部收益。完整Franka交替old/new/new/old全程9.54257→9.41394ms，密集释放13.32616→13.27621ms；逐核密集求解反而46.428→48.778us，频率/追踪噪声足以覆盖收益，故不以此证明提速并撤回该候选。仅整数掩码版源码与manifest保存在franka-refine/mask。
下一候选保留原所有算术和整数路径，仅将方向修正内部三处仅warp0参与的同步缩为warp同步，末尾对全block的发布同步保留。需核查生成代码与完整回归后再决定是否保留。

单块生命周期优化：现有无标量块调度已经只调用一轮，但局部求解末尾仍重建并写出下一轮使用的基逆。新合同允许在无后续消费者时省掉这段收尾，保留原点、停止条件与原行证书。首版以AcceptedSoft.shape[1]!=0作为设备门控，新增sentinel测试发现仍写入缓存；生成代码证实编译器按维度正值假设消除了条件。改为调度层显式SaveBasis整数标记（不增加GPU数组/阶段），混合路径始终保存基，无标量块不保存。失败测试及生成代码保存在franka-refine/final/shape-gate-*，不计入有效测量。

最终改为编译期save_basis常量特化，移除运行时SaveBasis字段/参数。31个混合特化的TIR/编译输入指纹与已验证warp版本完全相同；单块特化删除基逆重建及基状态写回。不改变同一算法的换基规则，不增运行时数组、kernel或同步阶段。AOT保留62个当前特化，清除31个过时单参数声明；其他operation二进制不变，旧binary仅供证据重放。
最终验证已通过：新增1/9/31维、4world的基缓存sentinel保持测试；60组随机LP与HiGHS、259/2012行冻结样本、原行/基逆/重复行/早停/热启动测试；primitive、真实混合路径、134个FP32 artifact和97个源指纹审计。G1两档5秒及Franka1260帧positions/poses/controls与本轮修改前基准逐元素一致。混合密集样本换基仍为16/3/2/2/2/2/2/2，不减少8轮预算。动态标记候选出现Franka轨迹分叉的资料隔离在final/dynamic；该候选未保留。

最终成本（同输入/预算，预测调用与outer分开）：
|G1 dt|之前DAT跨度均值us|之后DAT跨度均值us|之前求解核us|之后求解核us|之前跨度P95us|之后跨度P95us|
|---|---:|---:|---:|---:|---:|---:|
|20ms|132.199|90.870|93.701|51.901|308.009|185.904|
|40ms|232.276|162.004|189.079|117.287|453.441|335.093|

以上来自完整5秒Nsight逐节点追踪，排除每帧预测一次，只统计20outer；跨度包含准备到发布内间隙，不等于整帧除20。最大跨度仍有毫秒级追踪/调度离群值，不能宣称所有调用均低于100us。31维块资源仍64寄存器/thread、13104B shared、0 localMemoryPerThread；未测L2事务。主要收益是删除无消费者的矩阵重建，不是声称寄存器或L2下降。
- G1 20ms完整5秒，20outer×5PCG，RF+线搜索：3.21513 ms/frame（三次无profiler计时中位数）。
- G1 40ms完整5秒，20outer×5PCG，RF+线搜索：4.47122 ms/frame（三次无profiler计时中位数）。

Franka全程1260帧，20outer×5PCG、RF+线搜索、8轮DAT上限；old/new/new/old各预热一次后测一次，下面为两次结果的中位数，单位ms/frame：
|区间|之前|之后|
|---|---:|---:|
|全程|9.45564|9.45174|
|第一次1–600|7.97866|7.88556|
|第二次601–1260|10.79834|10.87554|
|密集释放1081–1260|13.37695|13.41480|

Franka整帧基本持平，不宣称明显加速。40帧逐outer关节求解核合计：301–340帧55.727→57.720us，1081–1120帧46.150→42.713us；其他未修改阶段亦存在时钟/追踪波动，不能把这两个切片当作稳定的全程收益。之前测得密集帧装配和既有BVH查询仍是更大成本，本轮未修改这些阶段。
同冻结输入旧新artifact交替、每图100次重放：259行129.048→119.134us（热频率波动大）、2012行355.574→353.128us（基本持平）、G1 181.527→101.633us（约44%下降）。输出、实际局部解数和换基数一致；只是不再计算/写出无人消费的最终基逆。
保留生产改动为：warp内方向修正的三处同步缩域，以及现有单块终止结构下的基状态生命周期消除。混合情况完整保留原浮点计算和基热启动；无模型名分支。运行时没有新增GPU数组、kernel、CPU读回或外层迭代。AOT增加常量特化，算法源码仍只有一份。五份broadphase源码对HEAD无diff，Ruff及git diff --check通过。数学文档没有修改；既有未关闭的安全覆盖边界保持open。
最终证据：build/joint-block-dat/franka-refine/final/summary.json，含完整cost、record逐元素一致性、warmstart、artifact/source/FP32审计以及八份Nsight追踪（G1四份、Franka四份）。旧对比由保存的manifest-before与owner-before显式加载；通用source_identity不单独代表旧绑定。被撤回的动态/掩码/初始化候选不进入最终生产。未提交。

## 2026-10-26 DOBB-BVH independent side path

User requests DOBB-BVH independent of AABB, paper-level relative performance or
minimum possible overhead. Original production broadphase must remain intact.
Contract: docs/records/archive/contracts/obb-experiment.md; reference: arXiv:2506.22849v1 §§3–4.

- [x] GPU leaf orientation lookup instead of 105-way swept-bound enumeration.
- [x] Wide hierarchy, shared sibling rotation, 26-DOP propagation and conservative reprojection.
- [x] Independent traversal; no preliminary AABB candidate generation/filter list.
- [x] Correctness for sparse/dense Franka VT and EE, including motion padding.
- [x] Same-topology refit/query/total timings and candidate counts; report limitations.

### Implementation and measured outcome

Independent files: `tests/performance/dobb_bvh.py` and
`tests/performance/check_dobb_bvh.py`. No production broadphase source changed.
This is an experimental captured-input side path, not a runtime-default change.
Static topology widening and fixed LUT generation are offline CPU harness work;
all repeated bounds construction and queries execute in FP32 on GPU. This is not
an all-GPU initialization integration or a complete physical rollout benchmark.

Implemented 8-child topology, triangle local-frame lookup, 26-DOP support merging,
nonnegative support interpolation, largest-area-child orientation propagation,
shared sibling rotation with summed-area AABB choice, warp-parallel child refit,
and eight-lane packet queries with a group-local shared stack. No candidate
sorting, extra deduplication, preliminary AABB candidate list, or grid barrier.
Lowest-level-only conversion also tested, using the paper's stopping-level option;
this avoids upper-level 26-DOP work but preserves an independent traversal.
Our topology widening and finite rotation lookup are adaptations, not an exact
reproduction of the paper's H-PLOC/quadification/ray-hardware implementation.

Times below are **microseconds per captured tree operation**, build / query /
combined, followed by candidates. Combined is timed as a continuous GPU graph;
separately measured stages need not sum exactly due to clock/cache differences.
ABBA order, 0.2 s warmup per measurement, median of nine 100-repetition graph runs.
This is same-topology AABB, not old production end-to-end timing. Hardware: RTX
4060 Laptop GPU. Desktop GPU load causes observable timing variation; no claim of
small percentage improvements is justified.

| capture | same-topology AABB | full DOBB | lowest-level DOBB |
|---|---|---|---|
| vt30 | 9.48 / 22.77 / 32.49; 3202 | 20.13 / 26.48 / 43.54; 3202 | 14.15 / 28.47 / 39.43; 3202 |
| ee30 | 13.09 / 52.56 / 64.42; 7784 | 34.18 / 57.34 / 82.60; 7778 | 19.78 / 53.95 / 76.35; 7777 |
| vt300 | 9.37 / 28.77 / 37.82; 3506 | 17.50 / 33.47 / 51.79; 3465 | 13.38 / 31.41 / 43.81; 3358 |
| ee300 | 13.99 / 61.15 / 70.96; 9578 | 28.02 / 69.60 / 96.69; 9405 | 19.30 / 67.79 / 88.80; 9217 |

**Performance target remains unmet.** Lowest-level conversion has less overhead,
but has not demonstrated a net gain over same-topology AABB. At frame 300 VT+EE,
AABB has 13,084 candidates; lowest-level DOBB has 12,575 (3.89% fewer). That small
reduction does not offset orientation/refit/transform cost. The old per-primitive
105-way exhaustive filter's reduction cannot be attributed to this shared-frame
hierarchy. This does not prove that every DOBB design/topology would fail here.

Correctness: four historical captures plus globally rotated/perturbed VT and EE
captures passed independent FP64 descendant-bound containment and full traversal
oracles. Final outward-padded bounds have zero measured containment shortfall.
Capacity-one tests explicitly detected overflow; no silent candidate truncation.
Generated source audit: no FP64 arithmetic or CTA barriers in query kernels;
shared stack size derives from depth. This tests the captured motion-envelope
problem, not physical trajectory equivalence or analytic primitive D10 envelopes.
Ruff and diff checks pass; original broadphase files remain unchanged.

Optimization evidence: serial internal-node construction was replaced by warp
projection; eight-lane packet traversal replaced per-thread sibling scans. A
cubemap/diamond lookup eliminated trigonometry but did not give a reliable speed
win and worsened some candidate counts; it was discarded. The retained lookup is
the simpler angular table. Runtime does not enumerate 105 rotations.

Evidence directory: `build/dobb-bvh/`. Authoritative final measurements:
`results.json`, `results.log`; independent tests: `stress.json`, `audit.json`.
Earlier `smoke`, `warp-build`, `packet`, `parallel`, `group4`, `cubemap`, and
`verified` files record intermediate designs, not final performance. The
unmodified production query comparison is in `production-query.json`; it includes
counter reset and original grown bounds, excludes refit, so it is not a controlled
OBB/AABB speedup claim. No L2/occupancy counters were measured.

Reproduce:
`PYTHONPATH=src:tests/performance .venv/bin/python tests/performance/check_dobb_bvh.py`

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| OBB-PERF-1 | P2 | No net DOBB speedup over same-topology AABB on tested Franka captures | build/dobb-bvh/results.json | Keep independent side path; do not replace production or claim paper-level speedup | open | |

### Follow-up: candidate reduction with net speedup

User requests both fewer candidates and faster execution. Reuse OBB-PERF-1.
- [x] Test cheap geometry-derived separating axes fused before closest-feature evaluation, with identical captured input and output oracle.
- [x] Measure the complete measured kernel, not rejection alone; distinguish microbenchmark from production end-to-end.
- [x] Keep original production broadphase untouched and report any unachieved speed target.

Cheap leaf screen results: the isolated current-geometry narrowphase kernel
reduces closest-feature evaluations at dense VT from 3502 to 1890 and EE from
9568 to 2832, with exact matching accepted flags/normals in all four captures.
But its baseline total is only about 4.5 us for VT+EE, and no robust total gain
was observed. `leaf-screen.json` uses microseconds (the shared timer returns ms;
the initial log mistakenly labeled these ms values us, corrected in the script
and JSON). No production speedup follows from this microbenchmark.

A conservative swept screen was also fused into independent AABB leaf emission,
with no screen buffer or extra kernel. FP64 projection oracle matches all four
captures exactly. At dense frame 300 candidates fall 13084 -> 6550 (49.94%), but
median refit+traversal grows 102.03 -> 123.84 us. Node visits remain unchanged
(170142 VT, 391322 EE). Rejection at leaves comes too late to prune traversal,
and extra endpoint projections inside the loop outweigh avoided candidate writes.
This candidate is rejected for production; evidence: `fused-leaf.json`.

Next independent experiment: fixed-direction 18/26-DOP hierarchy, projecting the
query only once and pruning internal nodes, without orientation selection or
child reprojection. No production source modifications.

### Final follow-up candidate and paired measurements

The useful combined candidate is **independent wide AABB traversal + cached
18-DOP leaf rejection**, not full DOBB and not a pure orientation speedup.
The old production broadphase is unchanged. The prior independent DOBB source
is restored byte-for-byte (SHA256
`9f941dcf5bf24f2129dbb907f1ce9cb3676b7250fd3e7ece2f7c578185caf88a`).
New exploratory source is isolated in `build/dobb-bvh/alternatives/`; slower
branches are not added to production or the maintained source tree.

The fixed-direction query projections are computed once and held in shared
memory (768 bytes per block). Leaf checks occur **after** existing ownership and
shared-vertex rejection. Only 18 leaf supports are constructed; upper nodes use
AABB. Compact candidate pairs are emitted directly, with subgroup atomic
reservation only for nonempty groups. No intermediate screen list or extra
screen kernel. Previous prototypes repeated query-projection shuffles at every
node and checked ineligible leaves; their costs were implementation overhead,
not unavoidable OBB cost. Full internal-node 18/26-DOP still lost against the
same-topology AABB and is not the proposed path.

Final `combined-final.json` measures **combined VT+EE bounds update/construction
+ traversal + compact publication**, microseconds per captured operation. Six
alternating measurements per variant, each median of nine 100-repeat graph runs.
Old: unmodified production `query_grow_warp_program` then `group_query_program`.
New: full fresh leaf/internal refit then independent screened query. Old bounds
are already valid in the capture: repeated grow changes no bound, so this is a
best-case old update benchmark. Initial grow adds dirty flags (7455 VT / 11343
EE); both alternatives then consume the same updated flags. Candidate counts
remain those of the original captures. No moving trajectory / 20-outer / frame
time inference is justified.

| capture | original candidates | new candidates | old grow + query | new refit + query | interpretation |
|---|---:|---:|---:|---:|---|
| frame 30, VT+EE | 10986 | 0 | 109.33 us | 105.33 us | roughly tied; 3.7% median decrease is small relative to desktop timing variation |
| frame 300, VT+EE | 13070 | 868 | 152.44 us | 124.39 us | 93.36% fewer candidates and 18.40% lower measured stage time |

The zero in frame 30 is not arbitrary suppression: the original closest-feature
filter also accepts zero pairs there. In frame 300 it accepts 118 VT + 314 EE;
all 432 are present in the new candidate set. These are cache-filter acceptances,
not necessarily final nonzero-force contacts. Coarse candidate reductions must
not be described as removed real contacts or equal reductions in solver work.
In the dense raw input, 12282 / 13070 pairs are soft-soft; a rigid-only spatial
change would therefore miss most of this candidate population.

Final safety: independent FP64 swept support/oracle checks on all four captures;
all old accepted pairs preserved; rotated geometry + perturbed motion checks
for VT300 and EE300; compact output counts/capacity checked. Generated query
source contains no `double` or CTA barrier. GPU calculations are FP32. Diagnostic
CPU references and static topology/table preparation are outside measured work.
Evidence: `candidate-safety.json`, `final-*-query.cu`, `combined-final.json`.
No GPU L2/occupancy counter measurements and no full physical rollout were made.

Reproduce final timing:
`PYTHONPATH=src:tests/performance .venv/bin/python build/dobb-bvh/alternatives/check_combined.py`
Safety:
`PYTHONPATH=src:tests/performance .venv/bin/python build/dobb-bvh/alternatives/check_candidate_safety.py`

**Remaining:** production adoption, all-GPU initialization, analytic D10 and
multiworld coverage, and whole-Franka rollout/cost validation. OBB-PERF-1 remains
open for the original full-DOBB/production-wide speed claim. The present result
establishes a faster dense captured-stage candidate, not an all-scene end-to-end
speed guarantee.

## 2026-10-26 — replace the mislabeled dense OBB benchmark snapshot

User request: select genuinely dense frames, rather than frame 300.

- [x] Measure query candidates and assembled mesh contact rows during the second fold/release; select representative high-density inputs.
- [x] Capture unchanged current production inputs and repeat identical-input grow/build + VT/EE query comparisons, including conservative-filter validation.
- [x] Report actual density and absolute times; qualify the earlier frame-300 result and preserve production broadphase.

Contract: `docs/records/archive/contracts/obb-experiment.md`, cached 18-DOP leaf-screen candidate.
This is benchmark evidence collection only, with no production algorithm change.
Earlier frame 300 represents first-fold light contact, not the dense second release.

### Dense-frame reselection result

The unchanged current production simulation completed all 1260 frames, error=0:
20 outer / 5 inner, RF enabled, line search enabled, joint block DAT, 8 DAT passes.
`load_case('franka_2fold')` supplied the original model and recorded joint targets;
physical states were simulated live. Capture/audit CPU transfers were unmeasured.
Instrumented eager frames were bracketed by full storage snapshots/restores, then
advanced through the normal device graph. No broadphase source modifications.

| frame | refresh VT+EE candidates | mean mesh rows/outer | maximum mesh rows/outer |
|---|---:|---:|---:|
| 300 | 12071 | 126.40 | 137 |
| 1000 | 35042 | 3324.60 | 3359 |
| 1080 | 71799 | 9812.70 | 10003 |
| 1140 | 67866 | 8654.55 | 9051 |
| 1200 | 67130 | 9846.50 | 9947 |
| 1260 | 68173 | 9962.15 | 10164 |

Select frames 1260 and 1200: the two highest mean assembled mesh-row counts among
sampled second-release frames. This is sampled density selection, not a claim of
having found the maximum over every frame. Counts are collected before
`finish_outer`; final ground-count publication has not occurred. Refresh pairs,
closest-feature cache-filter acceptances, and assembled rows are different counts.

Identical-input combined VT+EE grow/build + traversal + compact output, six
alternating graph timing measurements per variant (each median of nine 100-call
replays), microseconds:

| frame | old candidates | new candidates | reduction | old stage | new stage | change |
|---|---:|---:|---:|---:|---:|---:|
| 1200 | 67130 | 47005 | 29.98% | 251.82 us | 255.03 us | 1.28% slower |
| 1260 | 68173 | 47981 | 29.62% | 248.11 us | 241.94 us | 2.49% faster |

Timing variations overlap. The candidate reduces candidate output but **does not
establish a speed improvement on genuinely dense inputs**. The earlier 18.4%
frame-300 result cannot be called dense-second-release evidence. Dense geometry
already has 40570 / 41567 pairs accepted by the original closest-feature cache
filter (1200 / 1260), versus 432 in the old frame-300 capture. Leaf screening
therefore has much less removable work, while hierarchy traversal still occurs.
These times exclude downstream narrowphase/assembly and do not establish whole
frame savings or losses.

Both selected full-refresh captures pass independent FP64 AABB/support/traversal
checks, explicit capacity checks, and preserve every original cache-filter accepted
pair. GPU computation stays FP32. Candidate counts remain below the explicit
65536-per-kind compact capacity. Production broadphase diff is empty.

Additional incremental-query audit (1260 query occurrence 1) does NOT pass the
stronger historical assertion that every old cache-filter acceptance is preserved:
1 VT and 2 EE pairs differ. All three are absent even from the fresh unscreened
AABB reference, not removed by 18-DOP. They share the same closest-feature region;
the swept Y interval separation is approximately 3.065 mm, exceeding the fresh
AABB radius+2slack of 3 mm. The old accumulated boxes plus normal/L1 cache margin
admit them. This is not evidence of a lost 1 mm physical contact, but preservation
of retained-cache semantics across incremental refresh remains unverified.
No incremental timing/production-correctness claim is made from that failed test.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| OBB-INCREMENTAL-1 | medium | Fresh bounds differ from accumulated old bounds in incremental cache admissions | `build/dobb-bvh/dense/inspect.log`, 1260-q1: 1 VT + 2 EE original accepted pairs absent in fresh AABB | Verify retained-cache obligations before any production adoption; do not claim exact cache equivalence | open | |

Evidence: `build/dobb-bvh/dense/density.json`, `timing.json`, `capture.log`,
`timing.log`, `inspect.log`, `*{1200,1260}-q0.npz`.
Capture: `PYTHONPATH=src:tests/performance .venv/bin/python build/dobb-bvh/dense/capture.py`.
Benchmark: `PYTHONPATH=src:tests/performance .venv/bin/python build/dobb-bvh/alternatives/check_dense.py`
(the selected two full-refresh cases pass and save timing; the optional incremental
case deliberately asserts on the discrepancy recorded above).

- [x] Measure actual dense second-fold/release candidates and assembled mesh rows.
- [x] Reselect and compare both full-refresh dense snapshots with conservative checks.
- [x] Report absolute timing, correct earlier dense-frame interpretation, preserve production broadphase.
OBB-PERF-1 remains open: genuinely dense stage speedup is not demonstrated.

## 2026-10-26 — move rejection to internal BVH nodes

User request: reject higher in the hierarchy, reducing subtree traversal.

- [x] Implement an isolated internal-node fixed-direction bound using existing query projections and bottom-up support reuse.
- [x] Validate conservative bounds and retained full-refresh candidates on actual dense frames 1200/1260.
- [x] Compare leaf-only versus internal-node traversal, node visits, construction/query breakdown, and total cost against unchanged production AABB.

Contract: `docs/records/archive/contracts/obb-experiment.md`; no production adoption or production
broadphase change is authorized in this experiment. Preserve FP32 GPU execution.

### Internal-node experiment results

Implemented and validated independent internal-node support rejection on the
same widened binary topology. Query projections remain shared and reused; dirty
and EE ordering tests precede added internal checks. Fixed-direction merges
omit rotation/area selection work. A later parallel merge uses eight lanes per
support direction, three subgroup maxima, and no CTA/global synchronization.

Compared these isolated variants (all in ignored `build/dobb-bvh/`):

| variant | change | outcome on dense snapshots |
|---|---|---|
| high | six diagonal checks on internal nodes plus leaves; dedicated fixed-direction merge | nodes visited decrease, total grows to about 293 us |
| high-packed | sibling-major support writes fused into parallel merge | merge improves, total still 280–287 us; not adopted |
| high-select | one tightest relative-width diagonal per internal node; full leaf screen | fewer reads but less pruning and added axis-selection work; total 287–291 us; not adopted |
| high-only | six diagonals only on internal nodes, ordinary AABB leaves; parallel merge | about 242–252 us, approximately tied with old 244–260 us |
| high-reuse | one projected vertex support array shared by VT/EE | no meaningful net improvement: about 244 us, old 243–245 us |

All times above include diagnostic counters. The final experiment compiles out
per-visit ballot/popcount counters and per-query count publication for timing;
these were prototype measurement overhead, not required for traversal. Output
compact-size/capacity checks remain. Timed and instrumented candidate sets are
verified exactly equal. Node counts are collected in separate diagnostic runs.
This optimization is applied equally to the leaf-only and internal-only controls.

Final same-session results (`high-fast/result.json`), microseconds per combined
VT+EE bounds build/update + query + compact output; six alternating samples per
variant, each median of nine 100-call graph replays:

| frame | production AABB candidates | leaf-screen candidates | internal-only candidates | original production us | optimized leaf-only us | internal-only us |
|---|---:|---:|---:|---:|---:|---:|
| 1200 | 67130 | 47005 | 60042 | 249.65 | 236.23 | 233.40 |
| 1260 | 68173 | 47981 | 61065 | 264.88 | 245.76 | 250.83 |

Node visits on the **same independent 8-wide topology**, not production node
visits: frame 1200, 917910 -> 803192 (-12.50%); frame 1260, 925839 -> 809794
(-12.54%). The internal-only variant emits 10.56% / 10.42% fewer candidates than
production. Adding full leaf screening instead emits about 30% fewer candidates,
but adding both internal and leaf checks costs more than the saved traversal.

The final internal-only total is 6.51% / 5.31% below its contemporaneous production
control medians, but it does **not** consistently beat the optimized leaf-only
control (-1.20% in frame 1200, +2.07% in frame 1260). Do not attribute the whole
production-relative gain to high-level pruning: parallel merge optimization and
removal of instrumentation also benefit the leaf-only control. Desktop timing
variation remains visible in raw samples. No claim of a robust production/full
frame speedup is made.

Separate stage breakdowns (independently timed, not necessarily additive under
varying GPU clocks): leaf-only build 28.47/34.47 us, query 208.91/209.50 us;
internal-only build 51.41/53.03 us, query 193.82/192.35 us (frames 1200/1260).
Thus higher rejection accelerates query itself by about 15–17 us, while extra
support propagation adds about 19–23 us relative to leaf-only construction.
This identifies why it has not produced a reliable additional total gain.

Verification: independent FP64 descendant bounds and exhaustive swept predicate
checks on both frames, internal+leaf variants exactly match leaf-only candidates;
internal-only output includes every leaf-only candidate. No capacity overflow.
The final no-diagnostics kernel emits exactly its diagnostic counterpart's pairs.
GPU computation is FP32. Production broadphase files remain byte-for-byte HEAD.
No changes were made to production defaults, DAT, or the trajectory.

Reproduce final:
`PYTHONPATH=src:tests/performance:build/dobb-bvh/alternatives .venv/bin/python build/dobb-bvh/high-fast/check.py`
Raw ablations: `high/result.json`, `high-packed/result.json`,
`high-select/result.json`, `high-only/result.json`, `high-reuse/result.json`,
all under `build/dobb-bvh/`.

- [x] Isolated internal-node rejection with projection/support reuse.
- [x] Conservative checks on actual dense frames 1200/1260.
- [x] Query/build/total and node-visit comparisons against original and leaf-only controls.

OBB-PERF-1 remains open: a reliable additional net gain from internal-node rejection
is not established. OBB-INCREMENTAL-1 remains open from the prior incremental
cache audit; none of these full-refresh measurements resolves that obligation.

## 2026-10-26 — query warm-start assessment

User asks whether BVH queries can warm start; read-only assessment, no algorithm
change authorized by this question.

- [x] Inspect existing reuse and distinguish it from traversal-front reuse.

Current production already reuses candidate/cache state with a slack-certified
motion envelope (`search_guard.py`), dirty vertices/nodes, and incremental grow.
`group_query_program` starts at static QueryPlan partition ranges (not a cached
last traversal frontier), skips clean-clean nodes, and regenerates only needed
pairs. The independent DOP timing prototype instead rebuilds every bound for each
captured replay; its measured full-build cost must not be treated as unavoidable
per-outer production cost.

Potential next experiment, proposal only: reuse an exact tree cut/frontier and
its validity certificates per query, refining changed regions and updating only
dirty support ancestors. The frontier must cover the full eligible domain,
including previously rejected subtrees, or retain a conservative validity envelope
certifying their exclusion. Caching only prior hits is insufficient. Compare
frontier storage/update/validation costs against saved traversal on the actual
dense sequence; frozen-frame replay cannot establish temporal reuse benefits.
No new candidate identity/cache system is proposed or implemented.

## 2026-10-26 — temporal BVH reuse experiment

User authorizes trying incremental DOP construction and traversal-front reuse.

- [x] Capture continuous outer-query inputs for genuinely dense Franka frames 1200/1260.
- [x] Implement isolated dirty support update and a conservative traversal frontier, without changing production broadphase or adding candidate identity management.
- [x] Validate warm/cold outputs on the same changing inputs, including new hits; measure complete sequences, initialization and maintenance included.
- [x] Report time, frontier storage/traffic/overflow, and whether temporal reuse is worthwhile.

Contract: `docs/records/archive/contracts/obb-experiment.md`. Production stays unchanged.

### Temporal reuse implementation and measured result

Captured full consecutive query input sequences at frames 1200/1260 from a live
1260-frame production rollout (20 outer, 5 inner, RF, line search, joint block DAT
8 passes), error=0. These new captures have mean mesh rows 9294.5/9291.65 and
initial VT+EE candidates 67805/68551. They differ numerically from the previous
separate rollout; all comparisons here use the *same* new sequence per variant.
No recorded output positions were substituted into the simulation.

Three independent variants share dirty leaf caching and the same 18-DOP leaf
predicate: (1) full internal merges + root traversal, (2) dirty internal merges +
root traversal, (3) (2) plus a complete disjoint cached tree cut. Dirty ancestors
reuse original `NodeDirty`; no new dirty propagation/sort/dedup pass was added.
The frontier includes rejected subtrees and leaves, uses two bounded GPU buffers,
and falls back to a root-start cache miss next query on overflow without truncating
current output. Capacity is 256 nodes/query, total allocated fronts+lengths
15791664 bytes (~15.06 MiB). All update/traversal arithmetic is GPU FP32.

A first internal-only predicate allowed warm traversal to emit two extra false
positives at VT1200 query 5 (cold 794, warm 796, zero missing): the cached cut
bypassed an ancestor diagonal check while leaves tested only AABB. Full diagonal
leaf predicates remove this traversal-order dependence. Final cold/warm sets
are exactly equal on all 84 scheduled VT/EE calls.

Another necessary harness correction preserves `Control[0]` whole-refresh gating
and existing `Control[3]` generation. There are only 13/15 active refreshes among
21 scheduled calls at frames 1200/1260; skipped calls must retain their frontier,
not process it or advance buffer parity. GPU buffer selection now uses the cache
generation. The previous ungated numbers are retained in `result-ungated.json`
only as debugging evidence and are NOT final performance evidence. The initial
12–13% incremental benefit and approximately 4x front visit count were superseded
by the gated results below. No production gate was changed.

Final graph timing, six alternating measurements per variant, each median of
nine replays with five complete 21-call episodes per graph. Includes cold episode
initialization, identical device-to-device input staging (Q, Delta, Dirty,
NodeDirty, Control), bound update/merge, query, output, and cache maintenance.
This is isolated query-sequence timing, **not a full physical frame time**.

| captured frame | dirty leaves + full internal merges/root query | dirty leaves + dirty internal merges/root query | plus cached frontier | incremental saving | frontier penalty vs incremental |
|---|---:|---:|---:|---:|---:|
| 1200 | 2.45147 ms | 2.28311 ms | 2.59063 ms | 6.87% | 13.47% |
| 1260 | 2.67362 ms | 2.43639 ms | 2.79390 ms | 8.87% | 14.67% |

Only 91/152 summed dirty vertex occurrences occur after initial refresh (vertices
can repeat across calls). Full internal aggregation wastes work on unchanged
regions; reusing their stored supports provides the measured benefit. The baseline
already reuses clean leaves, so this table isolates incremental *internal* refit,
not the sum of all possible dirty-leaf caching gains.

Diagnostic root-start visits: 2897128 / 3297053; warm-front visits: 9096942 /
10514701 (3.14x / 3.19x). The previous root walk rejects clean-clean regions high
in the tree. The refined frontier must inspect many saved entries inside those
regions, even though their candidates are unchanged. It writes 8981580 / 10398735
front entries over the active calls, in addition to reading prior cuts. These are
logical access counts, not hardware L2-counter measurements. Maximum front sizes
259/265 cause only 2/4 per-query cache overflows, so overflow is not the main
reason for the slowdown. Removing instrumentation for final timing preserves
exact output sets.

Independent FP64 validation recomputes marked leaf swept supports and all ancestor
maxima for every call, including unchanged-leaf state; GPU support error <2e-6.
Cold/full merge, dirty merge and frontier outputs are equal, no duplicate compact
pairs, no candidate output overflow. The additional production-candidate distance
audit is in `near.json` (actual closest-feature distance <= physical contact radius
+2e-6); its purpose is to check near pairs separately from the wider historical
cache admission margin. This does not resolve all production persistent-cache
semantics (OBB-INCREMENTAL-1 remains open), multiworld, analytic D10, or full
trajectory adoption. No source changes were made to the production broadphase.

Evidence/reproduction:
- `build/dobb-bvh/warm/capture.py`, `capture.log`, `density.json`, per-query `.npz`.
- `build/dobb-bvh/warm/dobb_bvh.py` is the isolated GPU experiment.
- `PYTHONPATH=src:tests/performance:build/dobb-bvh/alternatives .venv/bin/python build/dobb-bvh/warm/check.py`
- `build/dobb-bvh/warm/result.json` contains all per-query counters and timing samples.
- `PYTHONPATH=src:tests/performance:build/dobb-bvh/alternatives .venv/bin/python build/dobb-bvh/warm/near.py`

Decision: the incremental internal refit is useful in these episodes. Reject this
frontier cache for adoption: extra reads/writes outweigh eliminated ancestor
traversal. Both remain isolated experiments; no production default changes.

Final gated near-pair audit passed all four VT/EE sequences with zero lost near pairs; cache-generation progression also verified for every active and skipped call.

## 2026-10-26 — production BVH8 + leaf DOP integration

User authorizes adopting the combined best query design, further optimization,
and measuring all stages including narrowphase and traffic. Include the already
optimized block DAT (basis warm start); keep 20x5, RF, line search, 8 DAT passes
identical in all comparisons. No solver tuning as a substitute for search gains.

- [x] Integrate GPU-prepared BVH8, leaf-only 18-DOP and dirty support reuse into the sole production query/cache path.
- [x] Verify swept coverage, asymmetric directed EE, analytic envelopes, multiworld tails, reset/capture and full Franka two-fold regression.
- [x] Tune complete production cost without new identity/dedup/frontier systems.
- [x] Measure sparse/dense stages, candidates, narrowphase and actual memory traffic where profiling is available; include optimized new DAT.

Contracts: runtime-search.md, obb-experiment.md (experiment evidence),
contact-storage.md, joint-block-dat.md; math: dual-state-dat.md (unchanged).
Baseline sources/manifest saved in build/dobb-bvh/production before edits.

### Implemented production path and scope

`contact/bvh.py` owns the GPU three-level collapse and diagonal leaf support
arithmetic. `dat_search.py` owns immutable eight-child views and mutable DOP
storage; refit/grow update support inside their existing launches. Query appends
to the existing pair scratch and uses the unchanged pair filter/cache/geometry.
No frontier buffers, second identity system, extra per-outer launch, CPU query
preparation, or online tree rebuild. Search is now the default native path.
The already optimized DAT is explicitly selected with `joint_dat="block"` and
8 maximum passes, retaining basis reuse, early stopping, FP32, ordinary FEM
blocks and every-outer execution. General solver defaults and supported domains
are not changed by this search integration. Line search stays enabled in both
comparison configurations. Independent old IPM remains a diagnostic reference.

The DOP is leaf-only, not the full DOBB-BVH rotation hierarchy. Internal nodes
remain AABB; root traversal skips clean-clean regions. Old production's VT8/EE2
partitioning was still binary traversal; the new eight-lane sibling traversal is
an actual wide view. GPU topology is prepared once and cached across matching
world inputs. Runtime support remains independently world-indexed and resettable.

Coverage/cache compatibility: the existing guard compares both cached endpoints
to current endpoints per coordinate with slack s, and marks any larger curvature
as dirty. A face-diagonal projection can therefore move by at most 2s on either
side without triggering refresh. Query pads by 2*(radius+2s), covering both
sides' endpoint allowance and the physical radius. Dirty leaf support is a
monotone union; clean support is unchanged; forced refit resets support. This
avoids the fresh-bound/old-cache mismatch in the isolated OBB experiment.
It does not claim exact equality of false-positive candidate sets.

Validation (logs in `build/dobb-bvh/production/`):
- `final-query.log`: exhaustive directed/unordered oracles, scrambled topology,
  asymmetric expanded cached bounds, small-capacity failure, heterogeneous
  W1/2/3/4/8/16 and masked tails.
- `final-dop.log`: independent FP64 support oracle for production FP32 forced and
  dirty support, W1/3/9, D3/D4/D10, unchanged/gated worlds, wide coverage.
- `coverage.json` and `vector-coverage.json`: 84 captured moving-query inputs,
  zero duplicate/overflow; every omitted old candidate has an independent swept
  separating certificate. Vectorized trial was rejected; final query matches
  the first validated production version.
- `final-live.log`: 120 live joint/FEM frames and reset replay pass; joint anchor
  geometry within the original 2e-6 test bound; constrained contacts exercised.
- `check_joint_block_precision.py`: 134 generated kernels pass FP32 artifact audit.
- `final-primitive.log`: five analytic shape inputs, compound/mixed mesh, units,
  save/load and URDF regression pass.
- Final generated PTX for changed query/refit/large-grow entries equals the first
  integrated version; removal of an unused dummy macro argument is compile-time
  cleanup only. Static checks and `git diff --check` pass.

### Complete two-fold cost

RTX4060 Laptop, same model/controller/material, 1260 frames, 20 outer x 5 PCG,
RF, line search, block DAT with maximum8 passes. One full warmup and three full
measured runs per result; all completed1260/error0. Wall time includes graph
launch and synchronization every20 frames, excludes preparation and recording.

| interval | old search + optimized DAT | integrated search + same DAT | saving |
|---|---:|---:|---:|
| first fold1–600 | 8.0125 ms/frame | 7.6948 | 4.0% |
| second fold601–1260 | 10.9827 | 10.4992 | 4.4% |
| dense release1081–1260 | 13.5057 | 12.9631 | 4.0% |
| full1–1260 | 9.5694 | 9.1797 | 4.1% |

`baseline-cost.json`, `candidate-cost.json` (first integrated run),
`final-cost.json` (final source). The first integrated dense median was12.7519;
the final repeat is12.9631, with per-run12.7285/12.9631/13.1750. Do not select the
best sample or imply a precise5.6% gain from the earlier run. Final setup0.350s,
capture0.078s, reported separately.

Separate recorded regressions: `baseline-record.npz` and `candidate-record.npz`.
First306 recorded frames are equal; first difference at307 has max vertex
100.9 micrometers. Final maximum vertex difference24.9mm, global recorded maximum
52.3mm, RMS3.67mm. Both selected image sequences complete both lifts/folds/release
(`regression-sheet.png`, frames450/600/900/1080/1200/1260). These are visually
consistent completions, not proof of identical trajectory or absent oscillation.
Full-run cost includes the resulting workload difference; same-entry profiles
below separate this from comparison of two entirely different trajectories.

### Same-entry per-stage measurement

Restore every mutable array and controller frame state to the same old frame
entry. Capture each real production graph, replay11 times with restoration, sum
per-node median durations. These are kernel-time sums in ms, not wall time and
not independent identical intermediate inputs after the frame begins.

| stage | sparse300 old | sparse300 new | dense1200 old | dense1200 new |
|---|---:|---:|---:|---:|
| forced refit + dirty grow | 0.2629 | 0.2861 | 0.2492 | 0.2665 |
| VT query | 0.3931 | 0.2952 | 0.4816 | 0.6185 |
| EE query | 0.6691 | 0.4525 | 1.4897 | 1.0068 |
| pair filter, VT+EE | 0.1623 | 0.1357 | 0.2545 | 0.2173 |
| coverage + cache maintenance/current-axis screening | 0.5796 | 0.5386 | 1.1397 | 1.1212 |
| precise DAT geometry | 0.3204 | 0.3197 | 0.6314 | 0.6396 |
| DAT block propagation + validation | 1.1937 | 1.3808 | 0.6979 | 0.7012 |
| contact refresh geometry, historical+new | 0.1831 | 0.1834 | 0.4102 | 0.4175 |
| BSR assembly | 1.5457 | 1.5470 | 2.3445 | 2.3464 |
| PCG | 0.5936 | 0.5944 | 1.0313 | 1.0461 |
| trial line search | 0.6778 | 0.6771 | 0.4434 | 0.4432 |

Evidence: `old300-final/new300-final`, `old1200-r/new1200-r` Nsight reports,
SQLite exports, operation inventories and `.median.json`; `summary.json`.
Sparse block overhead is reproducible, not hidden: +0.189ms is concentrated in
the first propagation call of DAT invocation3 (zero based),44.0→233.3us.
Both eager audit and captured diagnostic graph give identical per-invocation
work: total63 actual propagation rounds,24 local solves,97 pivots,2436 summed
local rows. Both load exactly the same compiled propagation artifact. There is
no additional solve budget or projection stage. Root cause of the duration
increase remains open; work counts alone do not establish a cache/traffic cause.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| BVH-DAT-COST-1 | medium | One sparse-frame block call takes about0.19ms longer with identical recorded work counts | `audit300.json`, `audit300-graph.json`, final Nsight300 node24 | Isolate frozen block input and instruction/cache behavior before claiming unchanged DAT cost | open | |

### Hardware traffic and candidate accounting

NCU, frame1200 first forced query, same restored frame entry. L2 sectors are32B;
read+write values below are MiB. NCU default cache-flush/replay policy applies;
its instrumented durations are not mixed with the normal graph timing table.

| work | old L2 read+write | new L2 read+write | change |
|---|---:|---:|---:|
| VT+EE traversal | 9.2738 | 22.4341 | +141.9% |
| VT+EE pair filter | 35.2652 | 18.9693 | −46.2% |
| combined | 44.5390 | 41.4034 | −7.0% |

Query candidates: VT16702→11659, EE50428→35271, total67130→46930 (−30.1%).
Published directed cache rows after both filters81147→79232 (−2.36%). The latter
includes unchanged persistent rows. Most eliminated query candidates would have
been rejected by the old pair filter anyway, explaining why precise DAT and
force geometry do not improve proportionally. Wide traversal increases bound
and topology reads; per-leaf DOP is too late to prune internal traversal. This
is a measured tradeoff, not a claim that locality or every stage's traffic improved.

Query register counts old56 versus newVT64/EE72; shared memory0→5888B/block,
local memory0 for both. Grow registers38/46→63/72; support calculation is fused
but not free. No extra runtime launch. Raw counters: `old1200-ncu-raw.csv`,
`new1200-ncu-raw.csv`, `.ncu-rep`, `traffic.json`, corresponding counter JSONs.

### Rejected tuning and reproduction

Tested root splitting (VT about10% slower), reversed sibling visitation
(no improvement), and explicit vectorized loads (VT4–5% faster, EE6–10% slower).
Reverted all three; preserve the overall faster validated production version.
`tune-query.log`, `tune-ordered.log`, `tune-vector.log` retain all samples.

Build:
`PYTHONPATH=src .venv/bin/python -m vertex_lab.aot.build --output build/native/artifacts --only contact.bvh.wide_children_program contact.dat_queries.group_query_program contact.dat_queries.query_grow_warp_program contact.dat_queries.query_grow_small_program contact.spatial.refit_program --jobs 4`

Full timing:
`PYTHONPATH=src:tests/performance .venv/bin/python tests/performance/production_cost.py --mode joint_block --dat-max-passes 8 --repeats 3 --output build/dobb-bvh/production/final-cost.json`

Baseline sources, manifest and native library are saved under `baseline-src/`,
`baseline-manifest.json`, `baseline-artifacts/`. `record.py --baseline` runs the
same harness with the old search binding/library. `twin.py --frame N --profile
baseline|candidate` is the same-entry profile; `--audit-dat` captures work/row
counters without treating the diagnostic copy cost as production timing.
`summarize.py` attributes each real graph node to the recorded production stage.
No unrelated staged work was reset, and no commit was requested.

## 2026-10-26 — reduce integrated query traffic overhead

User rejects query L2 growth and authorizes reducing that overhead. Preserve
current coverage, cache semantics, new DAT budgets and accepted physical pairs.
- [x] Coalesce immutable sibling metadata and diagonal bound loads; evaluate and reject slower early-exit variants.
- [x] Verify exact query-pair sets against the currently integrated version.
- [x] Measure same-state query timing and hardware traffic, then full production cost.

Read runtime-search.md, vocabulary.md, and existing production evidence above;
no mathematical acceptance changes. Save source/artifacts under
build/dobb-bvh/overhead/before before edits.


Final implementation: two contiguous eight-lane metadata arrays replace node
pointer chasing. One array stores original node IDs, the other a tagged leaf ID
(nonnegative) or internal escape (-escape-1). Leaf escape is exactly node+1 by the
existing preorder contract. No extra identity/index is introduced. Each diagonal
lower/upper support pair is read with one vectorized load. Original AABB
short-circuit behavior, traversal order and pair predicates are preserved.

The static GPU topology view now costs64 bytes/binary node instead of32. Franka
VT7455 + EE11343 nodes add601536 bytes (0.574MiB/world); this is immutable and
prepared once, with no extra runtime update/copy/query launch. EE remains72
registers/thread; VT64→69, shared5888 bytes/block unchanged, production DAT remains
FP32 and unchanged. This trades bounded static storage for fewer runtime requests.

Correctness: all84 moving query calls have EXACTLY equal unordered pair sets
against the saved integrated wide version, not merely near-pair inclusion.
Independent metadata/coverage/support, heterogeneous-world queries, asymmetric
bounds, masked tails, overflow,120-frame mixed joint/FEM reset replay and the134
kernel FP32 audit pass. All four complete1260-frame warmup/timed runs return
error0. Logs: `build/dobb-bvh/overhead/compact-coverage.json`, `final-query.log`,
`final-dop.log`, `final-live.log`, `final-precision.log`, `compact-cost.json`.

Same-process NCU compares the old and final query on the exact same captured q0
arrays, both1200 and1260. No physics rerun is used to regenerate one side's input.
Each L2 sector is32B; below is read+write MiB. Default NCU replay/cache flush applies.

| captured query | before | final | reduction |
|---|---:|---:|---:|
| 1200 VT | 6.8547 | 4.0316 | 41.2% |
| 1200 EE | 15.8282 | 9.6045 | 39.3% |
| 1200 combined | 22.6829 | 13.6361 | 39.9% |
| 1260 VT | 6.8784 | 4.0546 | 41.1% |
| 1260 EE | 15.4113 | 9.6479 | 37.4% |
| 1260 combined | 22.2897 | 13.7025 | 38.5% |

Old/new instrumented query durations in us:1200 VT81.728→77.088,
EE167.520→156.288;1260 VT81.824→77.440, EE160.128→155.840.
These are NCU kernel-only measurements, not graph/frame wall times. Normal
alternating query microbenchmarks show about1–5% gain in stable samples, but
1200-EE and one1260-VT timing group showed substantial timing variability; preserve all
samples in `compact-compare.log`, do not select only the fastest pair.
Hardware reports and extracted values: `compact-ncu.ncu-rep`,
`compact-ncu-raw.csv`, `compact-counters.json`.

Complete production comparisons, freshly run before/after libraries,20x5+RF+
line search+optimized block DAT max8, one warmup+three measured1260-frame runs:

| interval | before | final |
|---|---:|---:|
| first fold | 7.5958 ms/frame | 7.5636 |
| second fold | 10.2889 | 10.3016 |
| dense release | 12.6914 | 12.6819 |
| whole | 9.0243 | 8.9972 |

Whole-frame gain is only0.3%, dense gain0.07%; NOT a demonstrated material speedup.
The new query's redundant traffic is reduced, but this does not establish memory
bandwidth as the dominant full-frame bottleneck. Do not compare this final8.997
against the earlier9.18 alone and attribute all of that difference to the edit.
The contemporaneous saved-library run is the correct comparison. No change to
solver iterations, DAT propagation, line-search budget, material, or controller.

Rejected experiments retained only as build evidence: per-axis DOP early exit
added branches and measured slower; delayed leaf-tag loading slowed queries; intermediate
binary ancestor screening increased query cost roughly40–60%;64-thread blocks
slowed EE roughly10–12%. Three-array metadata worked but doubled the added static
storage; the final tagged representation halves that overhead. No rejected path
or runtime switch remains in production.

Reproduce frozen comparisons with
`BVH_COMPARE_LIBRARY=build/dobb-bvh/overhead/before PYTHONPATH=src:tests/performance .venv/bin/python tests/performance/check_bvh_captured.py --compare-node-only-wide --output build/dobb-bvh/overhead/compact-coverage.json`.
Add `--profile` under NCU with `--profile-from-start off` to mark only the eight
old/new q0 query calls. Old/new outputs are still checked on all84 inputs.
`before_cost.py` selects the saved native library and its node-only preparation
ABI, then calls the same production-cost harness; this adapter is diagnostic only.

## 2026-10-26 — recover historical Franka frame cost

User requests locating and fixing the regression from sparse ~5.5 ms and dense
8–9 ms. Preserve integrated line search, joint block DAT and accepted physics.
- [x] Identify historical input, frame, solve budget and measurement scope.
- [x] Compare identical frame-entry work; full historical regression attribution remains open.
- [x] Remove confirmed zero-work assembly and plane-search scheduling waste without reducing numerical budgets.
- [ ] Verify correctness and full sparse/dense timing, report remaining gap.
Read production-cost, joint-block-dat, runtime-search and trial-linesearch contracts;
no mathematical acceptance changes are authorized or planned.

Historical evidence found in `franka-coacd-performance.md` (2026-10-14 final
cleanup) and `results/contact-dynamic-rows-20261014/summary.json`: frozen frame144
5.451372ms and frame1200 9.493083ms kernel sums; final events5.3581/9.4484ms.
These are individual restored states, not mean frame cost of the first/second fold.
Current canonical input is `results/franka-double-fold/run1`. The archived fast
input `results/contact-unified-chain-20261013/dynamic-rows-accepted-ordinary`
has identical numerical model arrays, but motion diverges starting frame601:
maximum joint target difference0.506992119rad and hand target0.021061682m.
Do not silently change current motion to manufacture a performance recovery.

Evidence directory: `build/franka-cost-regression`. Immutable `before/` contains
this turn's native manifest/artifacts and relevant source snapshots. `twin.py`
replays old/new graphs from the identical frame-entry arrays and checks anchor
and body-anchor bitwise equality. `search_bench.py` compares old/new terms on
captured identical outer inputs, not different trajectories.

Confirmed line-search scheduling waste:128 plane points/CTA can produce sixteen
serial batches of8 contact evaluations, with nine candidate lanes per contact.
32plane points/CTA reduces that chain to four. Same input frame300 terms fell
34–37us to13–16us in isolated alternating runs; frame300 profiled total search
0.670280→0.367996ms (terms0.578791→0.270973). Registers124/shared13328B/local0
unchanged. No added kernel. Existing partial-output storage grows by
80*(ceil(planes*n/32)-ceil(planes*n/128)) bytes and the final reduction reads it;
this is included in complete-frame measurements, not free reuse.
Adaptive mesh batching was also tried but removed: frame1200 later outers regressed
18.13→23.34us. Final mesh batch remains128. Plane-only frame1200 complete paired
wall medians12.82293→12.79206ms: effectively tied, not a dense-frame fix.
Mixed quadrature oracle maximum error5.1094e-9J; repeated-row partition coverage
0..16384 including partial blocks passed. Soft search residual/frozen-state/graph
check passed. Frame1200 old/new accepted anchors and poses bitwise equal.

Rejected DAT experiments (all removed): all small basis algebra in one warp
increased sparse/dense/G1 full propagation125.35/421.50/104.36us to
160.70/438.92/300.09us; shared state and work counts identical. Device conditional
while around two propagation rounds reduced empty dispatches but increased
119.80/357.89us to135.35/367.83us. Do not claim eliminating empty graph nodes is
necessarily faster; keep old scheduling unless measured otherwise.

Fresh frame1200 profile with plane-only search, before subsequent mask changes:
contact numeric1.461ms; support kernel1.092ms (across support stages);
PCG0.998ms; query0.988ms; DAT exact geometry0.601ms; joint solve+finish0.622ms;
search0.607ms; response publish0.467ms. This dense snapshot's joint solve is not
the largest cost. Same-budget profile evidence is `final1200.median.json`;
these are median kernel sums, not complete-frame wall times.

Investigating exact zero work elimination in soft numeric contact assembly and
warp aggregation of the joint full-motion gate's shared OR. Neither changes
physics, contact history, symbolic topology, LP gates or iteration budgets.
The sparse5.5/dense8–9ms recovery ticket remains OPEN until measured recovery.

Final retained production changes in this turn:
- Plane line-search batches32, mesh batches128; no model or acceptance change.
- Soft contact numeric assembly builds warp valid masks from the existing exact
  zero contribution gate. Skip zero row routing and zero Gram contributions;
  load packed force first, omit IDs/weights/stiffness loads for zero-force rows.
  Historical slots, symbolic BSR structure and rigid-only zero-force curvature
  are unchanged. No extra kernel/global index/barrier. Shared5680→5696B,
  registers68 unchanged, local0. Same-input outputsCoefficients/Inverse/Rhs
  bitwise equal at1200 outer0/5/19, including mesh and mixed regression checks.

Same-frame1200 numeric total20calls:1.461445ms→0.645121ms (mask-only), final
force-first version0.662247ms in a later profile. Its complete later profile was
11.924697ms versus9.830303ms earlier because other stages varied; do not claim
that difference as an assembly regression or use mismatched profile totals for
whole-frame speedup. Reliable whole-graph comparison is interleaved below.
In one captured1200 sequence, zero-force counts/live slots were4607/9128 atouter0,
8006/9026 atouter5,8800/8895 atouter19. They remain valid history records; zero
numerical contribution does not imply removable geometric constraints.

NCU same-input old/final pairs, isolated six numeric launches, default cache
flush. Unprivileged attempt was deniedERR_NVGPUCTRPERM; reran with the user's
previously supplied profiling authorization. No driver/security setting changed.
`assembly-flow-root.ncu-rep`, `assembly-flow.csv`, `flow-summary.json`:

| outer | old L2 read+write MiB | final MiB | reduction | instrumented old/final us |
|---|---:|---:|---:|---:|
|0|11.358063|9.994263|12.01%|92.352 /70.144|
|5|10.927795|8.333740|23.74%|93.024 /56.224|
|19|11.118988|7.904663|28.91%|93.056 /49.824|

This counter run captured8743/8686/8618 rows rather than the earlier9128/9026/8895
sequence. Each old/new pair uses the identical captured arrays and has bitwise
matrix/RHS/preconditioner agreement. Do not compare different runs' counts as
an optimization-induced change. Instrumented durations are not full-frame timing.

Joint mask reduction experiment was reverted: sparse151.83→149.19us,
dense400.90→402.97us,G1119.59→116.09us, within sizable sample spread; live joint
propagate0.422625→0.425440ms and registers56→63. Source and native entries were
restored from before/. No unproven DAT optimization is retained.

Final interleaved complete production graphs: old/new both run each20-frame
chunk, alternating order, one full warmup each then three1260-frame runs each.
Same canonical model/motion,20outer×5PCG,RF,line search,joint blockDAT max8.
All eight full runs completed1260frames with error0. No recording or compilation
inside measured replay. Median ms/frame (`full-final-pair.json`):

| scope | before this turn | final |
|---|---:|---:|
|first1–600|8.642094|8.256927|
|second601–1260|11.748229|11.308453|
|dense release1081–1260|14.580301|13.773346|
|whole|10.257246|9.855345|

Complete same-entry frozen frames, ten alternating wall-time samples, no profiler:
144:6.991477→7.017004ms (no demonstrated improvement);
1200:12.669789→11.908724ms. Accepted cloth and body states bitwise equal in both.
Historical5.45/9.49 kernel sums and5.36/9.45 event times are separate evidence;
current wall intervals must not be substituted for their measurement scope.
Input/mathematics and earlier code differ, so historical attribution is not closed.

Final tests: BSR independent RF-off/on relative error7.89e-8/4.87e-8, fixed rows,
overflow and nonfinite rejection,8world pure rigid eager/graph bitwise; mixed
mesh/primitive directional identity, frozen state, common alpha, graph execution;
quadrature5.1094e-9J, repeated-row partition coverage through16384; soft search
reference8.643e-11;ruff check/format andgit diff--check passed. Initial BSR command
omitted required--output and exited before tests; rerun with that argument passed.
Completion of runs alone is not a new visual grasp validation. No physical
formula or contact-budget change was used to obtain the speedup. Target sparse
~5.5ms/dense8–9ms NOT recovered; remaining full regression ticket staysOPEN.


### 2026-10-26 — complete regression attribution (requested: 完全定位)

Diagnostic scope only; retain the preceding verified production changes.
- [ ] Recover the precise historical sparse/dense benchmark entry and binaries.
- [x] Separate model/control/trajectory changes from kernel cost changes.
- [ ] Attribute same-input assembly, PCG, line-search, DAT, query and graph-gap costs.
- [ ] Reconcile historical 5.5/8–9ms with current complete-frame measurements, without mixing wall/event/kernel-sum scopes.

Existing contracts: production-cost, trial-linesearch-unified-experiment,
joint-block-dat, pcg, runtime-search, dual-state-dat-acceptance.
Historical manifest hash is not present among current build/manifest.json files;
source and profiling archives are being checked. The contact-cleanup 5.06ms
fixture is grid45, so it is not by itself the grid41 Oct14 reference.

Recovered executable revision `build/franka-version-retest/59fa873`, with its
native BSR libraries and cached development kernels. Replayed the saved controls
from `results/contact-unified-chain-20261013/dynamic-rows-accepted-ordinary`.
Old positions and body poses at frames144/1200 reproduce bitwise. Current replay
uses that same model and every saved joint-control value; both use20x5+RF.
Current additionally has unified line search and joint-block DAT max8, with the
current contact law. Thus same controls do NOT imply same intermediate geometry.
Canonical current motion also differs after frame600: joint target maximum
difference0.506992rad, hand target0.02106168m; do not compare that full trajectory
directly with the old frozen benchmark as a kernel-only regression.

Evidence under `build/franka-cost-regression/`:
`historical_probe.py`, `current_probe.py`, `paired_revisions.py`, their JSON/logs,
`paired-profile.{1,2}.nsys-rep`, `paired{144,1200}.sqlite`,
`paired{144,1200}.groups.json`, `attribution.json`, `paired-spans.json`.
One-process alternating graph-only CUDA-event replay,30 retained samples:
old/current144 medians6.125648/7.012768ms;1200 medians12.248688/14.776320ms.
Both captured graphs coexist for this measurement; it is a frozen replay, not
the continuous1260-frame production timing. Restoration/compilation excluded.

Same paired Nsight trace, per-node medians summed, ms/frame:

| component | old144 | current144 | old1200 | current1200 |
| --- | ---: | ---: | ---: | ---: |
| DAT acceptance, body/state publication |0.226456|1.109858|0.309619|1.297492|
| DAT precise geometry |0.416531|0.271576|0.765258|0.650953|
| PCG |0.685579|0.560206|1.118840|1.264759|
| matrix/joint assembly |1.587687|1.384234|3.095623|1.913666|
| bounds update |0.150778|0.225363|0.159030|0.260436|
| cache maintenance and DAT preparation |0.459438|0.568300|0.999803|1.250351|
| contact history/response, outer finish |0.426133|0.443468|1.614476|1.231096|
| unified line search |0|0.364502|0|1.054912|
| query and pair filtering |0.486988|0.613224|0.963005|1.713960|
| support maintenance |0.202869|0.194488|0.461233|0.480916|
| remaining kernels |0.365528|0.316626|0.433774|0.435538|
| total |5.007987|6.051845|9.920661|11.554079|

The sum of independently chosen node medians is NOT the median complete-frame
duration. Actual traced frame-span medians:1446.272439/7.160090ms;
120012.425329/14.006014ms. Median inter-kernel gaps old/current:
1440.116929/0.067044ms;12000.119094/0.067168ms. Increased inter-kernel gaps
are therefore not the measured source of the regression. Fixed dispatch cost
inside short kernels remains real. No external application is identified as a cause.

DAT audit (`historical-audit.json`, `current-audit.json`, `gate-cost*.json`):
`model/joint_block.py:block_propagation` selects24 work blocks from capacity,
adds one joint block, then emits8 propagate/finish pairs per DAT call.
There are21 DAT calls, hence168+168=336 solve-stage launches/frame, replacing
21 ordinary relative-acceptance launches. Each propagate uses1024threads,
56registers/thread,5584B shared; each finish uses128threads,64registers,512B shared.
The gate skips arithmetic but does not remove graph nodes or resize their grids.
Dense1200 has ZERO joint rows and ZERO simplex solves in all21 DAT calls.
Ordinary soft propagation still runs53 effective passes;115 pairs are gated off.
Those gated kernels alone cost0.247297ms in the separate profile; all active
propagate/finish calls cost0.514692ms. Joint points/rows/publish add about0.48ms.
Sparse144 has45 effective passes,123 gated pairs,3 local solves/24 pivots.
This isolates excess joint-path dispatch/resource cost independently of simplex
iteration complexity. It does not imply that all336 calls do no useful work.

Work counts: old/current dense final published contacts14229/9004;
cache entries about123184/87654; summed precise geometry work over21 calls
583892/468237. Active DAT constraints6063/14232, dirty vertex sum2688/2241.
Fewer candidate rows do not imply fewer blocking constraints or fewer BVH node
visits. New late-outers retain a large cache even after active DAT becomes zero.
Cache commit/scatter still walk affected linked pages, reserve queue entries,
rewrite retained rows and masks; their costs0.1035/0.1461→0.2609/0.2767ms.
These are measured workload costs; source inspection shows the core page logic
already existed, so the stage totals alone do not prove new redundant operations.

Query isolation: `query_binary_compare.py` uses saved binary-BVH artifacts from
`build/dobb-bvh/production/baseline-artifacts` against current wide+DOP, with
identical captured geometry/bounds/dirty inputs. This binary is the pre-wide
comparison artifact, not the missing exact Oct14 AOT package. All84 inputs
(frames1200/1260, VT/EE,21 calls each) pass subset and conservative swept
separation checks; initial1200 candidates67805→46896, no extra pairs.
Initial query timing old/current:VT0.062029/0.062724ms,
EE0.190409/0.127128ms. Subsequent all21-call timing at1200:
VT sums0.441063/0.505361ms, EE1.299185/0.971958ms; combined
1.740248/1.477318ms (−15.1%). This excludes refit/filter/cache and is a sum of
isolated replay medians, not a full-frame saving. The second frame's redundant
all-call timing was deliberately terminated after completing1200; its coverage
had already passed. Results in `query-binary-all-1200.timing.json`.
Thus the paired trajectory's +0.751ms query/filter total cannot be described as
a same-input wide-BVH slowdown. VT overhead exists, EE improves on this fixture;
remaining differences include changed geometry, motion bounds and update work.
Initialization topology check (`topology_identity.py`/`topology-identity.json`):
old CPU/current GPU construction produce bitwise-identical VT7455x4 and
EE11343x4 tree arrays on this model. A changed tree topology is excluded here.

Follow-up cache-work audit (`historical_work.py`, `current_work.py`,
`work-comparison.json`) counts only calls with Control[0]!=0, excluding stale
counters from gated calls:

| frame | old/current update calls | old/current post-filter cache rows summed (not scatter work) | old/current affected groups summed | old/current affected rows summed |
| --- | ---: | ---: | ---: | ---: |
|144|6/14|3008/7253|9612/9759|1465/2143|
|1200|8/16|985568/1347231|9769/20561|132200/307603|

This independent current replay has9188 final contacts and85055 cached rows,
rather than9004/87654 in the previous audit; it must not be described as the
exact frozen input of that Nsight profile. Old replay still matches reference
q/pose bitwise. Current DeviceRun status is now144/1200 completed, error0.
Update calls doubled and affected rows increased2.33x in this repeat.
The original scatter attribution here was wrong: Control[1] is read after
filter overwrites it with total cached rows. Call12 has2 dirty vertices and
187 groups/3550 affected old rows, but85077 is the total cache, not its scatter
queue. Existing source preserves clean pages. coverage_publish still clears
all group counts upon an update and commit/prefix examine group metadata.
Actual scatter volume requires an entry measurement. Different positions and
proposals trigger more coverage updates; the individual physical-law causes
of this trajectory difference are not yet isolated.

Historical migration checks also exist: native-storage paired Torch/TVM medians
5.211608/5.122327ms; assembly TileLang full1260 averages14173.126/14165.947ms;
PCG CUDA/TileLang14126.316/14040.110ms. They rule out treating the migrations
themselves as an already-established universal slowdown, not every local regression.

Limitations/failures retained: exact Oct14 manifest hash3b3f7d... is absent;
that frozen benchmark reports14726 contacts, while this recovered full-trajectory
replay yields14229. A held-control extra step yielded14077 and17.42ms, so it is
not the missing benchmark. Initial historical timings wrapped `sim.step` and
included host synchronization intervals; corrected probes time graph replay.
Initial owner mapping was wrong; attribution uses `historical-map.calls.json`.
Current eager audit's displayed DeviceRun clock lagged2 at physicalframe1200
because standalone frozen graph replay did not increment it; controls were
explicitly indexed and state advanced, so physical frame remains1200. The probe
now restores and advances through `run.launch(1)` to keep that bookkeeping aligned.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| PERF-DAT-DISPATCH | P1 | Zero joint rows still pay the joint preparation/publication and fixed propagation graph | joint_block.py20–76,153–171; joint_dat.py591 onward; dense audit and gate-cost1200.json | Preserve multi-round semantics while restoring resident ordinary work and avoiding unused joint-path dispatch | open | |
| PERF-DAT-RESOURCES | P1 | Ordinary work inherits1024-thread joint-solve resources and global per-round publication | propagate25blocks,56registers; finish24blocks,8pairs per call | Separate resource ownership without duplicating geometry or changing propagation equations | open | |
| PERF-SEARCH-ATTRIBUTION | P2 | Whole-trajectory query/cache cost rises despite fewer candidates; update calls and affected-row work rise; same-input wide queries improve in aggregate | paired1200 groups, query-binary-all-1200 timing, work-comparison.json | Reduce nonlocal cache maintenance under local dirty updates; independently attribute physical-law changes before claiming a kernel-only traversal regression | open | |
| PERF-HISTORICAL-FIXTURE | P2 | Exact9.49ms historical frozen input/AOT package not recovered | old14726 vs recovered14229 contacts; missing manifest hash | Keep original absolute-baseline reconciliation open; do not substitute different frozen states | open | |

Attribution covers all traced kernels and closes the main DAT dispatch cause;
it does not yet close exact historical-fixture reconciliation or attribute changed
query/cache inputs to individual physical-law changes. No production source, algorithm, solver budget or
contact policy was changed during this diagnostic turn. The regression ticket
remains OPEN; do not report full performance restoration or complete attribution.

### 2026-10-26 — production performance optimization (全面优化)

User authorizes production optimization of the diagnosed regression.
- [ ] Remove unnecessary DAT dispatch/resource costs, retaining8-pass maximum,
  exact same block mapping, zero start, FP32 and all acceptance checks.
- [ ] Optimize actual cache maintenance and line-search work where measured;
  preserve candidate coverage, contact policies and the20x5+RF budget.
- [ ] Verify same-input acceptance/matrix/state equivalence, multiworld and
  complete Franka sparse/dense/full-run costs before retaining changes.

Pre-change source and artifact hardlink snapshot: build/franka-production-opt/before.
Applicable contracts: joint-block-dat, runtime-search, dual-state-dat-acceptance,
trial-linesearch-unified-experiment, production-cost; mathematical definitions unchanged.

Correction to preceding diagnostic: group_filter_program overwrites Control[1]
with State[2] AFTER scatter. The post-advance audit therefore counts total cache
rows, NOT scatter queue rows. The claim that2 dirty vertices caused85077 scatter
rows, and the985568/1347231 scatter-work totals, is withdrawn. Update-call counts
and affected-group counts remain observations; actual scatter work must be
measured at its entry. This correction precedes optimization; do not optimize
an imagined full-cache copy. Existing source already preserves clean groups.

Resident Rows==0 candidate rejected: 256-thread frozen1200 median11.474613→11.757784ms; 1024-thread13.513036→13.647193ms (paired within each run, different clocks across runs). Both accepted positions and poses bitwise equal. Nsight256 reduces1563→1249 executed graph nodes, but resident propagation costs0.804ms/frame versus distributed≈0.72–0.76ms. Single-SM serialization offsets dispatch savings. Experimental sources saved only in ignored build/franka-production-opt/rejected-resident1024-*.py; production owner and kernels restored to pre-experiment snapshot.


Retained changes after rejecting the resident propagation attempt:
1. Publish one32-word dirty-vertex bucket mask/world in existing coverage publication;
   group commit reuses it instead of rebuilding it in every work block. Added128bytes/world,
   registered in capture/reset; no new kernel or barrier stage.
2. Each changed group's primary triangle/edge bucket bits are seeded once by its
   existing allocator owner. Scatter only reads/ORs the secondary geometry's vertices.
3. Clear the group's32 words in its existing reclamation warp, one word/lane.
   Delete allocator's32 strided stores/thread and forced-commit duplicate clear.
4. Joint path preparation distributes independent eight-body tiles to separate blocks;
   tile-local direction data stays in shared, and only tile0 publishes Direction/Rows.
   FP32 chain arithmetic and all downstream DAT work/gates remain unchanged.

Rejected line-search odd/even cut sorting: same frozen scores, registers124→122,
per-call measurements mixed (22.368→22.119,18.592→18.913,17.132→17.001us).
No robust benefit; source and exact baseline AOT entries restored. It is not retained.

Same-input1200, sum of per-node medians over11 Nsight replays (ms/frame):

| operation | before | final | difference |
| --- | ---: | ---: | ---: |
| joint path preparation |0.181819|0.115424|−0.066395|
| coverage publication |0.031838|0.052704|+0.020866|
| group commit |0.184920|0.147741|−0.037179|
| group reclamation |0.112763|0.113438|+0.000675|
| group allocation |0.065214|0.049663|−0.015551|
| scatter |0.182809|0.111615|−0.071194|
| changed stages total |0.759363|0.590585|−0.168778|

Scope: these are stage-only reductions, not the whole frame or historical5.5ms/8–9ms recovery.
Sources: build/franka-production-opt/{reuse-baseline,final-candidate}.median.json,
final-stages.json. Line search is unchanged and its timing fluctuation is not credited.
Scatter's primary seeding also adds work to allocation; the table includes that cost.

Nsight Compute on identical first scatter input (profiler cache/clock conditions,
not normal frame timing): L2 traffic22586048→17782912bytes (−21.27%),
duration122592→63232ns, registers37→40. Source scatter-l2.csv; sudo was used
only to run the profiler after normal invocation reported ERR_NVGPUCTRPERM.
No persistent driver setting was modified. This does not measure all-frame L2.

Corrected scatter-entry audit, same1200 input:12 actual updates,159920 rows total;
old/new counts identical. The initial full update is81260 rows; subsequent queues
are15120,3182,16227,12378,12382,7502,5995,648,2767,94,2365.
No-update calls have zero queue work. Source cache-audit1200.json. This replaces
post-filter Control[1] as evidence of scatter work; it is not comparable to a
historical trajectory with different geometry/dirty inputs.

Validation: dependency-mask oracle7 sizes×3worlds×4 captured replays; publication
oracle mixed VT/EE, empty/unchanged groups, multipage groups and3worlds; frozen1200
anchors/poses/dependency masks bitwise equal; joint path32 fixed/floating,
chain/branch,3/10/30-body multiworld cases;120-frame live joint/FEM+reset;
FP32 artifact audit134 kernels; Ruff and diff whitespace checks passed.
Joint Path, Direction, Rows and Status also bitwise equal to old binary for
Franka1200 outer0/5/19. Isolated path timings8.359/8.347/9.926→6.720/5.200/6.708us.

Full-trajectory exact equality is NOT claimed: original two-simulation baseline
vs the same original binary first diverges at frame958 (88.7um anchor,9.93um pose);
new-cache comparison reproduces the identical first difference. The shared-object
comparison also sometimes ends at2.854mm anchor/0.151mm pose difference and sometimes
is exactly equal. Both runs complete1260/error0. This demonstrates preexisting
replay variability, not its root cause, and is not proof of a new physics regression
or permission to loosen numerical checks. Sources repeat-first-diff.json,
cache-first-diff.json,shared-full.json. Frozen common-input tests and integer-mask
oracles are the correctness evidence for these local rearrangements. Full-run
wall timing is reported separately and is not a same-trajectory kernel attribution.

Final full1260 shared-fixture benchmark,20x5/RF/line search/block DAT max8 unchanged:
One warmup then two measured replays, alternating saved states on the same simulation and readonly inputs.
Measured replays both have bitwise-identical anchors, rigid poses and dependency masks at every20-frame checkpoint,1260 completed/error0. Warmup repeats the preexisting frame958 variability recorded above; it is not counted as numerical equivalence.

| interval | before ms/frame | final ms/frame |
| --- | ---: | ---: |
| frames1–600 | 7.356628 | 7.193444 |
| frames601–1260 | 10.006269 | 9.811253 |
| frames1081–1260 | 12.456920 | 12.025445 |
| all1260 | 8.744535 | 8.564677 |

Source final-full.json; arithmetic mean of the two measured paired runs, not historical-baseline timings. Full-frame gain is about0.180ms/2.06%; do not claim the22% changed-stage gain for the full frame. The earlier sparse5.5ms/dense8–9ms recovery and historical fixture tickets remain OPEN. Rejected resident/line-search variants were removed; no iteration budget, contact policy or broadphase coverage change; no commit.

### 2026-10-26 — committed baseline comparison and remaining optimization value

User asks to compare against the fast version before the latest commit, complete
attribution, and avoid further implementation if the remaining benefit is small.
Read-only diagnosis; production algorithms/contracts remain unchanged.
- [x] Verify the exact committed baseline and its archived artifacts.
- [x] Rerun complete first/second folds and dense release using identical model,
  motion, 20x5 and RF; distinguish added mechanisms from base-path regression.
- [x] Profile same-state line-search / ordinary DAT / joint-block DAT ablations.
- [x] Estimate remaining useful optimization headroom with measured bounds and
  state whether continued implementation is justified.
Evidence: build/franka-commit-comparison. Contracts: production-cost,
dual-state-dat-acceptance, joint-block-dat and trial-linesearch-unified-experiment.
The latest commit is 1bbf9a2 (2026-10-16); archived source provenance previously
verified no tracked source deviations. Historical 8.123292/8.228394ms full runs
are the runtime cleanup before/after pair, not Oct14 frozen 144/1200 timings.


Fresh baseline identification: all102 tracked source files in the isolated
1bbf9a2 archive are byte-identical to `git show HEAD:<path>` (provenance.json).
Its own archived native library is loaded; current uses build/native/artifacts.
Model and recorded-motion SHA256s match across runs. Both use dt1/120,20outer,
5PCG,RF,1260 frames and live GPU gravity compensation. The committed baseline
has ordinary two-pass DAT and no line search; current enables unified line
search and joint-block DAT max8. No solver setting was altered in production.
The pre-commit8.123292 vs post-commit8.228394 historical pair was a1.29% runtime
cleanup difference, not a multi-millisecond regression caused by this commit.

Complete runs: one1260-frame warmup then three measured repetitions per launch;
order committed/current/committed, giving six committed and three current
samples. All twelve runs including warmups complete1260/error0. Median values:

| full-run interval | committed1bbf9a2 ms/frame | current ms/frame | delta |
| --- | ---: | ---: | ---: |
| first1–600 |6.714422|7.100813|+0.386391|
| second601–1260 |10.641747|9.727753|−0.913994|
| dense release1081–1260 |12.497143|11.782777|−0.714366|
| all1260 |8.771918|8.476829|−0.295089 (−3.36%)|

Each sample times20 GPU-owned frames plus launch and synchronization; no recording,
setup or state restore inside the measurement. Same input motion does not mean
same intermediate physical state; therefore these are total scenario costs, not
kernel-only causal savings. Reversing to committed again gives8.7719ms vs its
first8.7885ms median, supporting the ordering result. Completion alone is not a
new physical-grasp or jitter certification. The original5.5/8–9ms individual
frozen fixture remains a separate unresolved historical-input ticket.

Fresh Nsight graph-node attribution, eleven retained identical-start-state
replays per variant. Each revision reaches its own144/1200 physical state from
the same model/controller. Per-node medians summed (not complete-frame medians):

| category | old144 | new144 | old1200 | new1200 |
| --- | ---: | ---: | ---: | ---: |
| DAT acceptance + body/state publication |.1674|1.0636|.9530|1.1955|
| precise DAT geometry |.4160|.2633|.9466|.5974|
| query + pair filter |.4739|.1535|2.7215|1.5238|
| cache + DAT prepare |.4582|.3554|1.5939|.9408|
| bound update |.1438|.1051|.2971|.2128|
| matrix/joint assembly |1.6386|1.4218|2.5581|2.0610|
| PCG |.6364|.5548|1.0407|.9942|
| contact history/response |.4362|.4361|1.4954|1.0764|
| support maintenance |.2028|.2093|.4851|.4657|
| line search |0|.3626|0|.4501|
| other |.2975|.2254|.4595|.3200|
| kernel sum |4.8706|5.1508|12.5508|9.8376|

The sparse overhead is concentrated in acceptance and line search, partly offset
by other stages. There is no all-stage slowdown. Dense query/cache/assembly are
cheaper on current trajectories; these differences alone do not establish
same-geometry kernel speedups. Prior identical-query-input evidence remains the
basis for the wide-query claim. No new L2 counters were collected in this turn.

Additional test restores one current frame-entry state for full/ordinary8/
resident8/ordinary2 graphs. Resident kernel comes from the saved experimental
artifact, used only by compare_shared.py; no production registration/fallback.
For144 and1200, resident8 and ordinary8 complete-frame anchors and body anchors
are bitwise identical. Joint-block and ordinary variants are NOT equivalent.
The frame-entry state is identical, but ablations can change geometry in later
outers; total-time deltas must not be called pure removed-kernel costs.

| DAT acceptance stages only, ms/frame | sparse144 | dense1200 |
| --- | ---: | ---: |
| ordinary2 |.06714|.43613|
| ordinary8 global change-driven |.65742|.76046|
| old resident8 |.17661|.26506|
| current joint-block8 |.88432|1.17322|

All four include their own acceptance setup/indexing/propagation/publication;
common search and initial pair geometry are excluded. In particular the old
resident8 includes its load/cache/barrier/output cost. Current joint-block
points/rows/publish total .373827/.404257ms. Its propagate+finish cost
.510495/.768959ms, compared with resident scalar8 .17661/.26506ms. The roughly
.33/.50ms difference is an optimistic execution reference, NOT a proven saving:
resident scalar DAT does not preserve the articulated-block constraints, and
current propagation also contains the local joint solve and certification.
The entire .71/.91ms acceptance gap cannot simply be removed while keeping the
same algorithm. The earlier independent resident candidate was already slower
and reverted; fewer launches alone are not evidence of a benefit.

Conclusion/recommendation: current complete performance is already comparable
to this committed fast baseline, with a small first-fold regression and faster
second/dense segments. Keep the accepted implementation. The remaining credible
research target is several tenths of a millisecond in DAT scheduling/resources,
not multiple milliseconds or a demonstrated route to5–6ms full-frame time.
No evidence justifies another broad rewrite under the user's cost/benefit rule;
no production changes were made. Preserve open DAT efficiency tickets for a
future specifically justified change rather than declaring them fixed.

Diagnostics: compare.py, compare_shared.py, summary.json, attribution.json,
head/current-stages*.json and six Nsight reports in build/franka-commit-comparison.
The second profiling replay reached8895 contacts at1200 vs8618 in the first;
this matches the already-open repeat-variability issue. Comparisons within each
profile restore identical state; numbers from different profiles are not mixed
for causal subtraction. The no-line-search ablation can change later-outer work
substantially, so only direct line-search stage cost is reported as overhead.

Parser correction: CUDA kernel timestamps at the end of a graph can extend past
host NVTX end by a few microseconds. The first strict-range parser missed up to
four tail kernels and asserted. Final parser associates the graph identity and
checks the complete ordered launch list/count for every retained replay; it
includes those tail kernels. This affects profiling attribution only, not full
run wall timings. `git diff --check` passes. No commit or production-code edits.


### 2026-10-26 — retire obsolete paths; one production implementation

User authorizes deleting obsolete code and maintaining one production path.
- [x] Remove standalone IPM, unused mass projection and reduced-frequency DAT; retain the verified joint block / scalar DAT composition.
- [x] Remove abandoned executable experiments and obsolete benchmark modes; keep independent mathematical oracles for production.
- [x] Update API references and AOT discovery; remove stale active artifacts.
- [x] Verify unchanged captured computation, FP32 DAT, joint/soft regressions and complete Franka timing.
Contracts: production-cost, joint-block-dat, dual-state-dat-acceptance and unified trial line search. No contact laws, iteration budgets, supported-domain widening or broadphase edits. Comparison snapshot was used for validation and then removed; its manifest, source digests and all comparison results remain under build/production-cleanup.


Completed cleanup: removed 32 Python files and extracted one independent HiGHS
oracle; net removal 7,154 Python lines. The standalone IPM, unused mass projection,
reduced-frequency DAT scheduler, experimental consensus/Newton/Jacobi/shared
adapters and obsolete benchmark modes are gone. `joint_dat` is a boolean enabling
the one supported joint block implementation; strings are rejected. Scalar DAT
remains the non-articulated subsystem. Existing numerical settings, feature defaults,
support boundaries, broadphase and physical laws are unchanged.
The superseded standalone IPM production contract is removed. Historical experiment
records and result videos are not execution paths and are preserved.

Build: 543 → 534 active AOT variants. Every retained variant has identical generated
IR AND binary SHA256 to its FP32 pre-cleanup counterpart. The complete Franka graph
has the same ordered 1,566 operations (normalizing only the removed static FP32
choice argument). Removed 3,965 unreferenced active shared libraries (770,173,600
bytes); the manifest retains 534 kernel libraries and four runtime libraries. Temporary old
source/test/library snapshots are removed after comparison, so they cannot become
an alternate runtime path. See audit.json and before/after-calls.json.

Validation passed: full Ruff and git diff --check; FP32 artifact audit (133 kernels);
32 fixed/floating/chain/branch/multiworld joint path cases; 48 independent primitive
FK paths and 120-frame replay; 60 random mixed block LPs against HiGHS plus saved
real-row/basis fixtures; live mixed contact/reset; normal and common-motion reduction
oracles; finite-pass DAT and eight-world relative-DAT feasibility/monotonicity.
Logs are in build/production-cleanup. Tests are not evidence that previously open
physical/performance issues have been resolved.

Franka comparison: identical model/motion, 20 outer × 5 PCG, RF, line search,
joint block and eight DAT passes. Each version completed one full warmup and three
measured 1,260-frame runs with status.error=0. Median whole-frame milliseconds:

| Range | Before cleanup | After cleanup |
| --- | ---: | ---: |
| Full run | 8.4473 | 8.4793 |
| First fold 1–600 | 7.0557 | 7.0676 |
| Second fold 601–1260 | 9.6895 | 9.7711 |
| Dense release 1081–1260 | 11.7149 | 12.1281 |

Full-run difference is +0.38%; this is a cleanup, not a performance improvement.
Dense-release medians differ by +3.53%; samples overlap (before 11.6245–12.0193,
after 11.8848–12.1690). Identical binaries and launch sequence exclude additional
kernel computation from this cleanup, but these full-run timings alone do not
separate timing variation from the previously recorded trajectory variability.
Do not claim dense-release speedup or newly guaranteed bitwise whole trajectories.
No solver tuning or additional optimization was introduced to erase this difference.

Artifact cleanup verification caught omission of the four runtime_libraries entries
from the keep set. Restored them from the installed TileLang package with exact
manifest SHA256 verification; the final keep set includes kernels and runtime
libraries. This error affected only generated artifacts, not source or timing runs.

### 2026-10-26 — release cleanup and installed-package validation

User requests continued code/document cleanup to release quality. Keep numerical
algorithms, GPU work and supported domains unchanged; no package upload or commit
is requested.

- [x] Remove obsolete implementation/API remnants and make maintained tests reproducible from source.
- [x] Separate archived designs from current contracts; replace stale public installation/API descriptions.
- [x] Validate complete artifact installation and source/wheel contents; preserve runtime dependencies.
- [x] Build distributions and run installed-package GPU smoke/regression without source-path or compiler fallback.
- [x] Record release prerequisites and remaining physical/platform limitations without claiming them resolved.

Contracts reviewed: precompiled-simulation-library, runtime, joint-block-dat,
production-cost, runtime-search and unified line search. User selected Apache-2.0;
root LICENSE, package metadata and wheel license inventory now record that choice.
Third-party TVM NOTICE and runtime redistribution review remain explicitly open.


Release-cleanup findings and fixes (2026-10-26):

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| REL-01 | high | Public README described deleted CUDA numeric solvers and unavailable MPM despite the direct-grid implementation | README/build/runtime/material/robot guides compared to source | Replace stale public descriptions and separate current specifications from historical designs | done | |
| REL-02 | high | Three joint regression fixtures lived under globally ignored `data/`; two path tests were defined after `main` but never called | tests/robot/check_joint_block_{solver,normals,live}.py | Move small fixtures to fixtures/, invoke both fixed/floating envelope cases, create output parent explicitly | done | |
| REL-03 | medium | Four line-search/probe wrappers still passed removed `finish_outer(accept=...)` | First mixed regression failed TypeError; soft/rigid/probe wrappers found by rg | Use sole no-argument lifecycle interface; no compatibility alias | done | |
| REL-04 | medium | GPU preparation test expected retired six-argument partition ABI and model reuse test omitted wide-child plans | check_gpu_preparation and check_model_preparation failures | Test current complete-unit partitions and exact reuse statistics, retaining dynamic-balance coverage | done | |
| REL-05 | high | Native installer did not require runtime libraries or remove unreferenced target artifacts | aot/install.py; source cleanup had caught a runtime keep-set omission | Share runtime inventory with builder; verify all dependencies before writes; prune owned target directories | done | |
| REL-06 | medium | Existing third-party notices were absent from wheel | Packaging config and wheel inventory | Include THIRD_PARTY.md and licenses/*.txt; separately record incomplete public-release license review | done | |

Archived 36 experimental/proposal documents under docs/records/archive and renamed
three active DAT/line-search contracts. Mathematical expressions were not changed;
relative Markdown links were rewritten to preserve targets. Public docs now have
one index, release boundaries and reproducible installation instructions. Removed
obsolete test mode arguments, not numerical branches in the production kernels.
Static project import audit covers298 Python files without unresolved vertex_lab
modules; local-link check covers59 maintained documents. Ruff and diff checks pass.

Passed source regressions in build/release-cleanup/*.log: joint block solver and
saved/HiGHS fixtures, repaired normals,120-frame mixed live/reset plus fixed and
floating path envelopes, native Tensor/stream/graph, mixed/soft/rigid line-search
oracles, MPM sealed device execution, GPU preparation, PCG balance, model preparation
and device loop/reset/cross-stream cases. No tolerance, numerical budget or physical
law changed to make these checks pass. The existing optional full Franka controller
run is not implied by the default check_device_run invocation.

Built wheel and sdist; direct-build package tests (six cases) pass. Installed wheel
in a new venv with only NumPy2.4.6, apache-tvm-ffi0.1.12 and typing-extensions plus
vertex-lab. Ran from /tmp with PYTHONPATH/artifact overrides unset; confirmed import
under the venv, compiler/Torch/CUDA-Python imports blocked,534 kernels, single-world
line search and two-world DAT, ten device frames and reset replay. The subsequent
sdist→wheel cold rebuild completed all534 variants in699.43s. Installed its wheel
independently and passed the same GPU checks; the final Apache-licensed wheel also
passed clean installation and all six packaging tests. Logs are cold-installed-test,
final-installed-test and final-package-tests under build/release-cleanup/.
Source-roundtrip output is intentionally not required to share build timing/cache
metadata with the source checkout; ABI and IR inputs must match, every packaged
binary is verified against its own manifest.

User then requested a detailed pre-publication acceptance sheet. Added
docs/release-checklist.md and an editable workbook separating automated evidence,
manual acceptance and reproduction instructions. Historical videos/timings are
labelled historical, and all manual decisions start unchecked. Explicit pending
items include airborne-cloth oscillation, C/D outer-finger bulging, release sticking,
second grasp, G1 large-dt joint/contact behaviour and broadphase coverage of joint
paths. This cleanup changes none of those numerical mechanisms or their tolerances.
Type audit also confirms FP64 still occurs in rigid line-search work evaluation and
line-search reductions; only the joint block is certified FP32 by its contract.
This distinction is now explicit in the release checklist and release boundaries.

### 2026-10-26 — zero-force soft contact assembly work audit

User questions why soft zero-force contacts still enter assembly when their
curvature is disabled, and asks whether history can remain in its own kernels.

- [x] Identify what numerical work is already skipped and what traversal remains.
- [x] Identify history/publication ownership independently of numerical assembly.
- [x] Remove zero-force soft entries from numerical assembly traversal and verify
  same matrix/RHS, reactivation, ordering, mixed rigid damping and total cost.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| ZFA-01 | medium | Soft numerical assembly traverses live-history corner adjacency, including zero-response contacts; it gates after reading the packed response and repeats the tile traversal for successive BSR column batches | assembly/bsr/numeric.py contact_blocks: degree loop outside contact loop, response load before gate; material_program skips only structurally empty contact rows | Keep history and persistent topology independent; publish only current contributing soft work for numeric consumption, preserving current ordering and rigid zero-force curvature; account for publication/index overhead before adopting | done | y：改；重点避免访存，不要逐接触标记 |

History already belongs to contact refresh/publication and endpoint updates; it is
not computed inside soft BSR numerical assembly. Existing zero-response gating
skips IDs/weights/stiffness loads and Gram accumulation, but still reads source
indices and packed force and incurs traversal/synchronization. No measured time
share is inferred from this code audit. No numerical or support implementation
changed in this audit. Contact-storage currently requires all live corners in
persistent support, so deleting history support in place would violate consumers;
a numerical work filter must not retire history or prevent force reactivation.

User explicitly authorized implementation with “改”. Implement the soft numerical
contribution filter inside existing response publication and ordered support
publication, retaining history and topology. Freeze current source/native libraries
under build/zero-force-assembly/before. Verify original BSR/RHS, zero/reactivated
response transitions, area/analytic/mixed consumers, reset and full Franka timing.
No extra filtering kernel, force law, tolerance, DAT budget or rigid damping change.

Profiling first compact implementation at frame1200 finds contact numeric median
30.53→26.98us, but prefix +2.02us, references +2.72us, columns +1.26us per outer.
Remove the new prefix computation: reuse existing reserve[3*n+vertex] intervals,
whose capacities equal live corner counts, for the contributing subset. Count only
at emission; final response publishes slot IDs without per-corner count atomics.
This preserves all identities/numerics and removes a redundant global dependency.

Final implementation and evidence (2026-10-26):

- Final response emits only nonzero-force slots with a nonzero-weight soft corner.
  No per-contact active bitmap. Slot clear resets one queue count and per-vertex
  counters; columns emits corners into existing reserve[3*n+vertex] work intervals;
  references orders only nontrivial intervals by existing history rank. No numeric
  prefix scan or numeric-offset allocation remains. Birth/order scratch is reused
  after history maintenance. Numerical BSR skips zero-response indices/payloads
  entirely, while overwriting obsolete matrix coefficients. History, rigid damping,
  broadphase, DAT and constitutive laws are unchanged.
- Direct standalone PCG reassembly resets its publication work when response is not
  ready. Normal production refresh already owns that reset and adds no launches.
  Captured stage launch counts match the frozen baseline exactly.
- Frozen pre-change native numeric kernels are the oracle in
  tests/performance/check_zero_force_assembly.py. Four mesh/analytic × area-on/off
  cases pass bitwise coefficient/inverse/RHS checks over live iterations and explicit
  loaded→zero→loaded transitions. History stays unchanged. Poisoning the entire
  zero-force packed payload with NaNs leaves soft assembly bitwise unchanged.
- tests/check_contact_area.py passes independent GPU area/plane formulas, duplicate
  conservation, and standalone-vs-refresh publication ordering. Updated stale test
  tensor ABI and obsolete CompactLocal._assemble mock to the real PCG.initialize.
- check_bsr_only passes RF on/off numerical oracle, fixed rows, error/overflow gates
  and eight-world pure-rigid graph equivalence. check_device_run passes lifecycle,
  reset, nested outer loops, worlds, substeps and cross-stream launches. Current
  publication oracle passes eight-world ordinary/analytic cases with area disabled.
- The old check_contact_publication area-enabled topology oracle fails identically
  on the frozen pre-change source/native library (2 of27 support words). This is
  pre-existing, not repaired here; keep it as an unresolved release check. The new
  independent area-enabled BSR equivalence checks and area formula tests pass.
- Whole1260-frame Franka before/final records: positions, poses, controls, joint
  states/errors, contact counts and ground load are bitwise identical. Export-only
  body force/load reductions differ by at most7.6293945e-6; not a motion difference.
  This proves unchanged trajectory, not resolution of previously open visual issues.
- Final-outer snapshot at frame1200: live soft corners34484→contributing380 (98.90%
  fewer payload entries traversed), shared contact tiles1433→155. These are logical
  work counts, not measured L2 bytes. Nsight Compute cannot profile conditional
  graph nodes; standalone frozen assembly profiling then fails NVGPUCTRPERM. Do not
  claim an actual L2 reduction percentage from those counts.
- Whole GPU frame, same input/config, one warmup+three full runs: frozen recheck
  all8.463ms / first7.049 / second9.749 / dense-release11.900; final all8.514 /
  first7.108 / second9.791 / dense-release12.116. Initial baseline all8.421.
  No demonstrated end-to-end speedup; all-frame median is0.6% higher than adjacent
  baseline. Retained for the requested elimination of zero-payload accesses, not
  on a claim of faster full simulation. Timed runs have no recording/readbacks.
- Nsight single-frame kernel durations are diagnostic only; external scheduling
  outliers affect them. Final contact median26.24us vs old30.53us; columns5.42 vs4.50;
  references7.78 vs5.31. Prefix binary/IR is identical to baseline after removing the
  extra scan, although its sampled duration varies greatly; do not attribute that
  sampled difference to new prefix computation.

Reproduction and raw evidence: build/zero-force-assembly/{before-repeat,after-reuse,
final-record,trajectory-comparison,matrix,work-counts}.json, *.log and *-frame.nsys-rep.
The before source/native snapshot is retained there. Wheel rebuilt after final ABI
cleanup; pre-task clean-install certification does not automatically certify this
new wheel. No commit or package upload performed.

User challenges why the corner reduction did not reduce total assembly/frame time.
Follow-up audit: measure old/new numerical assembly on the same frozen inputs in
one process; distinguish contact payload traversal, row completion/BSR writes,
material and support/publication cost. No numerical production change authorized
by this diagnostic question. Preserve raw timing/work counts rather than inferring
speed from the corner count alone.

- [x] Quantify retained row/matrix work versus removed corner traversal.
- [x] Same-state interleaved old/new kernel and assembly-stage timing.
- [x] Correct the interpretation of the previous98.9% count claim.

Follow-up results:

1. Counted all20 outers of frame1200 via diagnostic-only captured device copies.
   Outer1 corners35371→17765; outer20 corners34484→380. Whole-frame sum
   695754→70245, a89.90% reduction, not98.9%. The old kernel already skipped
   zero-force Gram/IDs/weights/stiffness after its force load; actual nonzero Gram
   work is unchanged, not reduced by this percentage.
2. Numerical material still routes vertices by live HISTORY incidence at
   numeric.py:195. The contact pass therefore executes26089 vertex-row instances
   across these20 outers, even though only9856 have nonzero corner contributions.
   The16233 zero-contribution row instances still traverse BSR columns, overwrite
   coefficients, gather material force, process planes and invert the diagonal.
   These required outputs are not eliminated by shrinking the corner loop. Moving
   them or reducing their traversal needs a separate layout/scheduling design that
   also handles previous nonzero coefficients safely; this audit does not change it.
3. Same-process frozen-state graphs alternate old/new native binaries64 calls per
   graph,11 samples. Soft contact plus IDENTICAL input restoration costs36.08→31.89us
   median; complete BSR support+numeric (excluding contact refresh/response and PCG)
   75.50→75.60us. Raw paired samples show scheduling noise; do not subtract separately
   measured restoration medians to claim a precise kernel duration. Support-only
   graphs add compact-emission/order work (median12.95→13.95us; paired-median delta
   +3.32us). Whole-frame benchmark remains the acceptance metric. This confirms a
   local gain, but not an end-to-end assembly speedup.
4. The frozen benchmark is a warm fixed-input microbenchmark, not a full physical
   frame: numerical state restoration for contact is identical in both variants;
   material slots are restored, contact-only blocks are overwritten. Full BSR
   repetitions include an identical numeric-count reset in BOTH variants for fair
   attribution. Diagnostic scripts and raw results live under
   build/zero-force-assembly/{compare_same_state.py,same-state.json,count_outers.py,
   outer-counts.json}. No production code changed in this follow-up.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| ZFA-02 | medium | Zero-response payload compaction leaves full history-based numerical row traversal, so payload reduction does not translate to comparable assembly reduction | numeric.py195,224,365,415; frame1200 26089 row instances vs9856 contributing instances; same-state timing | Reduce/fuse empty-row work and stale-coefficient cleanup without deleting history or leaving old stiffness; benchmark full support+numeric cost | done | y |

### ZFA-02 implementation authorized (2026-10-26)

User: “做”, accepting empty-row elimination after the assembly audit.

- [x] Bypass numerical contact-block work for empty soft rows; preserve original row completion to avoid changing FP32 rounding.
- [x] Fuse stale contact-only/cross coefficient clearing into existing reference publication, with no new kernel, bitmap or history changes.
- [x] Verify loaded→zero→loaded transitions, independent old-assembler equivalence and full Franka trajectory.
- [x] Measure same-state complete assembly and full sparse/dense frame timing against frozen compact implementation in build/zero-force-assembly/before-row.

Contracts: contact-storage.md and pcg.md. Force/curvature definitions, DAT,
broadphase, rigid damping, iteration budgets and mathematical references unchanged.

Initial material-completion fusion: complete frozen BSR80.61→62.49us, but
bitwise oracle fails only inverse entries (same diagonal); 1–2ULP differences
change the long trajectory. Serializing the inverse axis loop did not restore
equality. Do not weaken the oracle or alter floating-point law to force this
fusion. Revised implementation retains original row completion/thread mapping
and bypasses the entire zero-row contact-block traversal; coefficient cleanup
stays fused into references. No extra numerical path or stage is introduced.

User follow-up asks specifically for dense-frame assembly work and performance
relative to the old COMMIT. Baseline distinction:1bbf9a2 has no soft-zero Gram
gate; its contact_blocks loads all17 payload floats and performs soft/mixed Gram
even on zero force, retaining normal curvature. The pre-compaction working-tree
snapshot already gated zero Gram and is not the committed baseline. Earlier
“old already skipped Gram” refers only to that working-tree snapshot.

- [x] Count all20 dense-frame outers for the actual commit and current path.
- [x] Compare old-commit kernels and current kernels on the same frozen input, distinguishing numerical-policy differences from implementation cost.
- [x] Report actual full-frame sparse/dense performance separately.

Final evidence: build/zero-force-assembly/dense-comparison.md and referenced raw
JSON/Nsight reports. Soft contact1.4601→0.4958ms; fullBSR2.6165→1.7917ms;
numeric indexing0.3216→0.4657ms. Added line search0.4692ms and DAT/state
publication increment0.3250ms. All-stage sums12.6512→10.9809ms; these are profiled
node medians, not wall time. Fresh complete-run medians old/current: first6.7306/
7.0766, second10.6730/9.6918, dense12.5631/11.8798, all8.7956/8.4472ms.
The isolated current-turn whole-frame gain vs compact baseline is only0.0376ms;
do not attribute cumulative committed/current gains to the empty-row change.
Matrix/re-activation/NaN isolation and full1260 trajectory verification pass.
RF and8world BSR regression pass. Empty rows no longer traverse contact_blocks,
but retain original completion; all mathematical history and support remain.
No new kernel/bitmap. No actual L2 measurement or new visual/jitter claim.

Final lifecycle validation: check_device_run.py passes clock/continuation/capacity/
reset/error stop and nested outer loops, independent worlds, substeps and streams.
Ruff,60-document link checks and git diff --check pass. No commit/publish.

## Search and joint DAT reuse optimization (2026-10-26)

User: “优化线搜索和新dat的性能，有非常大的优化空间”, then “继续”.

- [x] Reduce redundant line-search geometry loads; preserve original force law, candidate steps and integration order. Subgroup integration reuse was measured and rejected.
- [x] Reduce closing-column publication contention and suppress inactive graph rounds, without changing pivots, gates, tolerances or pass budgets.
- [x] Verify independent work/LP oracles, state ownership, multiworld and full Franka trajectory.
- [x] Compare frozen-input evaluation cost and complete sparse/dense frame time; remove rejected numerical/evaluation changes. Large speedup remains unachieved.

Contracts: trial-linesearch.md, rigid-trial-linesearch.md, joint-block-dat.md.
Math: joint-block-dat.md; no mathematical change authorized or intended.
Frozen baseline: build/search-dat-optimization/before/{src,native/artifacts}.
No broadphase, history, DAT feasibility or physical damping changes.

Initial attempt rejected: sharing full interval integrals across candidate lanes
increases dense-frame search terms0.3697→0.4275ms despite slightly fewer registers
(124→123); same-frame physical state agrees, but it is slower. Removed this path.
Independent512×9 work oracle remained within7.46e-9J. Small warp synchronization
and integer OR changes alone gave no measurable dense joint-propagation gain
(0.5660→0.5654ms). Next implement exact graph suppression of already-inactive rounds,
fusing the condition publication into the existing propagation kernel.

Conditional-graph regression passes: four worlds stop at different generations;
1/2/8/16 pass caps, replay, and failed-world isolation match eager results. All60
mixed random LP/HiGHS cases and frozen259/2012-row fixtures still pass.
Same dense input: old336 propagation/finish calls become131 (76+55); actual local
work and physical state agree. Do not use the instrumented old graph's wall time
as the original production baseline: its diagnostic wrapper also contains new
conditional nodes with default-true handles. Proper baseline uses frozen source.

Sorting/early-interval termination produced no meaningful dense search gain and
changed a step selection in the long run (first physical difference frame958).
Both removed. Using frozen original search with new DAT restores all1260 position,
pose, control, joint state/error and contact-count arrays bitwise. Exported load
reductions differ at most7.63e-6. Next test only zero-weight corner loads and owner
lookup reuse; preserve original integration code.

Final retained implementation and evidence:

- Search reads IDs/weights from the already published20-float assembly packet,
  skips zero-weight corners, and reuses body ownership. No extra packing, numerical
  force branch, interval reorder, integration sharing, global workspace or kernel.
- Joint gate publication uses the existing propagation kernel and TVM graph
  interface. A pair of alternating-buffer generations shares one condition node;
  no new check kernel, CPU read, global spin barrier or changed pass budget.
  Per-generation condition nodes were measured but did not improve frame time;
  pairing reduces their overhead. Integer closing-column OR is per warp; two
  warp-local dependencies use warp barriers, with cross-warp barriers preserved.
- A later zero-integral shortcut also regressed same-input search evaluation
  (0.3732→0.5817ms/20outer in interleaved profiling); removed entirely. Do not
  confuse these rejected profiling reports with the final retained source.

Authoritative final results: build/search-dat-optimization/report.json. Frozen
same-input frame1200/outer20 search evaluation (128 calls per replay, alternating
old/new, discard4 warmups,11 samples)16.8358→16.2977us; complete work array
bitwise equal. This is one frozen outer, not the sum of all20 outer evaluations.
No actual L2 counter measurement. Expected locality benefit is not a claimed
measured traffic reduction.

Full1260-frame graph,20outer×5PCG,RF,search,8-pass limit,1full warmup+3runs:

| ms/frame | before | retained | delta |
|---|---:|---:|---:|
| first1–600 |7.0794|6.9928|−0.0866|
| second601–1260 |9.7055|9.6331|−0.0724|
| dense1081–1260 |11.9280|11.7709|−0.1572|
| all1260 |8.4503|8.3715|−0.0788|

Dense samples vary: old11.764–11.949ms, retained11.580–12.032ms; do not claim
statistically established dense-only acceleration from these medians. Whole-run
ranges8.440–8.493 and8.352–8.423ms show a small gain in this measurement, around1%.
Standalone before/after Nsight captures changed unrelated query/cache timing;
those differences are not causally attributed to these four source modifications.
Pair-gated dense diagnostics execute83propagate+62finish kernels vs168+168;
this launch reduction does not imply an equal whole-frame speedup because graph
conditions and remaining active block work have their own cost.

Final1260 record compared with pre-task row-record: positions,poses,controls,
joint_states,joint_errors,body_contacts,plane_load bitwise equal; exported
body_loads/body_forces differ at most7.6294e-6 from reduction order. No new visual
stability or physical-accuracy claim. G1 existing primitive model,dt50ms,100frames,
20outer×5PCG,search+DAT:4.1513→4.1594ms/frame, no error, effectively unchanged;
this configuration is not the historical1ms benchmark.

Verification: independent512×9 work oracle; mixed mesh/analytic work and zero-weight
corners,16384-row coverage; soft BSR directional identity and ownership;60random
mixed LP/HiGHS cases,4worlds,259/2012-row fixtures; graph gates1/2/3/5/8/16 passes,
different world stop times,failed world0/1/all,replay;120frame live mixed DAT and
primitive paths,FK/envelopes/reset;133-kernel FP32 audit;device-run nested outer
loops/streams/substeps/error/reset;Ruff,document links and diff checks. Wheel built.

Only production changes in this task: solver/soft_linesearch.py,
solver/block_acceptance.py,contact/joint_dat.py,model/joint_block.py. All broadphase,
contact publication,assembly,physical parameters and iteration budgets unchanged
relative to the frozen task baseline. No commit or publish. The substantial speedup
requested remains an optimization objective; this result is a modest retained gain.

## 2026-10-26 Architecture and scheduling resources

User request: 架构优化 调度资源优化. Continue search/DAT optimization without
changing numerical budgets, broadphase, force law or dual-state ownership.

- [ ] Reduce unnecessary block resource reservation and synchronization cost with a retained whole-frame gain (tested; no useful scheduler retained).
- [x] Keep same-generation articulated/scalar work parallel, no new serial stage.
- [x] Verify mathematical/state oracles, full trajectory and full-frame cost; document pre-existing cross-run variation separately.
- [x] Reject unhelpful schedules; retain interface cleanup and report limitations.

Inspect joint-block-dat contract/math, trial-linesearch contract and existing
performance record. Baseline frozen at build/resource-scheduling/before (source
and native artifacts); prior accepted result is search-dat-optimization/report.json.
First implementation hypothesis: the uniform 1024-thread propagation block reserves
its joint algebra register footprint for all scalar workers. A smaller uniform
block retains the existing mixed grid, and reduces per-CTA resources. Ratio
reduction must use neutral candidates for unused lanes of its second warp stage;
original lexicographic tie rules and per-row arithmetic remain unchanged.

Scope-only search refactor rejected: same frozen work,16.474→16.418us (noise),
112 registers unchanged, shared13328→14672 bytes. Source/contract restored.
Uniform256-thread DAT:60→85 registers/thread but per-block register demand
61440→21760, shared5584→2224. Same-input dense propagation median
0.482467→0.453025ms over83 calls; full state exact. Full-frame acceptance pending.

Next scheduling change: contact search evaluation currently gives every one of
128 CTAs the same ceil(total/16384) batches, including CTAs wholly beyond the
published row count. Give each CTA only its own batches and keep explicit zero
Out publication for empty CTAs. No arithmetic on live rows or reduction order
changes. This avoids empty shared compaction/barriers, without a compaction stage.

Empty-batch scheduling rejected: frozen dense16.233→16.205us (noise);
sparse frame300 with127rows14.971→15.416us (regression). Work array exact.
Source/contract restored. Expanded partition oracle retained to verify partial
second-grid batches and stale-output overwriting independently of this attempt.

Interface cleanup: remove unused Ids/Weights tensor parameters and host bindings
from soft/mixed search, whose canonical source is the assembly packet already.
No new data structure or adapter; ordinary dispatch derives arguments from the
same compiled declaration. This is dependency removal, not a claimed speedup.

Uniform256 G1 dt50ms regression4.157→4.296ms/frame: not accepted as a
universal scheduler. Change launch width to max(256,next_pow2(nq*nq));
this preserves one parallel slot per basis matrix entry while avoiding1024
threads for small matrices. Same existing nq specializations, no model identity
branch or extra kernel. Full31-coordinate path retains1024 threads.

Final adaptive schedule passes72 random mixed LPs (including512-thread path),
single-block HiGHS at1/9/16/17/22/23/31 coordinates, four worlds and replay;
120-frame mixed and analytic paths, FK/envelopes,reset and133-kernel FP32 audit.

Repeatability audit: sized-record diverged from the earlier accepted-record first
at frame958 (position8.87e-5m initially, max4.99cm overfullrun). However rerunning
FROZEN PRE-TASK source/artifacts produced exactly the same full physical trajectory
as sized-record: positions,poses,controls,jointstates/errors,contacts,plane_load
bitwise equal; exported load reductions max7.63e-6. This is pre-existing cross-run
variation, not evidence of a new adaptive DAT discrepancy. Do not claim all runs
are globally bitwise deterministic. Underlying cause not isolated by this task;
no change of force law, thresholds or budgets to suppress it.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| RS-1 | medium | Frozen pre-task full replay can branch at frame958 across runs | before-record-repeat.npz differs from earlier accepted-record.npz, but equals sized-record.npz physically | Isolate existing reduction/order-sensitive near-tie before claiming deterministic replay | open | |

Resource interpretation: reported registers/thread60→85 is an increase. Raw
registers/CTA61440→21760 and shared5584→2224 are reductions. On sm89, register
allocation granularity makes these approximately65536→22528 reserved registers;
the register-limited resident CTA ceiling is1→2, but warp ceiling32→16, so this
is not a blanket occupancy increase. The measured propagation benefit is about6%,
not evidence that all bandwidth or resident-warp efficiency improved. No L2
hardware counters were collected. No extra launch, buffer, global synchronization
or arithmetic budget introduced.

G1 same-process alternating frozen/current graphs:100frames,dt50ms,20outer×5PCG,
4warmups+11samples each:4.160527→4.158081ms/frame; end poses bitwise equal.
Standalone g1-sized4.478ms median was dominated by noisy samples (one4.172ms);
use the controlled paired result, not a claim of a retained3–8% regression.

Decision: REJECT adaptive thread scheduling. Full paired1260-frame runs, two
warmups and three measured old/new alternations, show8.454209→8.512453ms/frame;
first7.077528→7.145051,second9.705754→9.755546,dense11.917486→11.865519.
No demonstrated whole-frame benefit. Dense propagation saves only0.029442ms
(about0.24% of a12ms dense frame). Do not retain extra execution-width policy for
this kernel-only result. Restore original1024-thread production solver and all
associated scheduling contract wording. Whole paired run end-state difference
2.85mm (pose0.151mm); separate frozen old/current full records had matched. The
pre-existing cross-run sensitivity ticket RS-1 remains open; do not call this a
global deterministic regression pass.

Retained production edits only: remove unusedIds/Weights declaration/binding from
soft/mixed line search. Expanded coverage tests retained (32768 rows, stale output,
16/17/22/23-coordinate local LPs). No extra algorithm, schedule, resource workspace,
physical parameter, tolerance or new synchronization survives this task.
Substantial scheduling speedup remains unachieved; rejected variants are diagnostic
build artifacts, not alternate production modes.

Restored production verification:72 random mixed LPs and all dimension boundaries,
4worlds, basis reuse, graph termination/error/replay;32768 contact rows and explicit
NaN-output overwrite;133-kernel FP32 audit;Ruff,60 document links,diff check;wheel
built. Retained interface same-input denseframe1200/outer20 work bitwise equal;
16.687→16.474us (small compared with sample noise, not a whole-frame speed claim).
Final production source delta is exactly two files: solver/soft_linesearch.py and
model/trial_search.py, deleting4 unused parameter/binding lines in total.
Authoritative summary: build/resource-scheduling/report.json. No commit/publish.
Resource scheduling speedup objective and existing repeatability ticketRS-1 remain
unresolved; this task does not claim a substantial optimization or deterministic
physics across every run.
