# 夹层接触处理消融实验

本文件仅定义离线实验，不改变生产求解器。比较相同夹层场景、10 ms 时间步与初始状态下的运动；FBA 与 Vertex 的弯曲模型不同，需通过同形变力或能量校准有效刚度。原先直接复制弯曲数组的结果不具备材料对齐条件；同时记录振动和布顶点对盒子的物理穿透。Vertex 使用现有 5 outer × 10 PCG、插值线搜索、零力曲率关闭及原有接触历史；FBA 使用 5 次 local-global 外迭代。两者算法与精度并不相同，不能当作唯一变量对照。

在 FBA 中分别更改：法向 Fischer–Burmeister 互补函数为具有相同互补零点的 min 函数；末端切向逐分量裁剪为圆盘裁剪；线性 CR 最大轮数；正则项、接触 warmstart、面接触和自接触。圆盘裁剪实验保留了 FBA 其他逐分量切向方程，因此不是完整圆锥摩擦模型。Vertex 的摩擦消融只将摩擦系数设为零，并分别比较正常和固定帧内接触候选。

每组输出连续 200 帧。布相对整体的 z 位移二阶帧差 RMS 用于量化高频跳变，并检查布是否还处于夹层；不得将滑出后的低数值视为夹层稳定。盒子穿透只按布顶点相对几何盒面的有符号距离统计，不包含面内部，也不把接触半径当成穿透。FBA 外部实验使用其原有 FP64；Vertex 生产路径未引入 FP64。实验方法及材料保存在 `results/sandwich-fba-contact-ablation/`。

## 非 PD 材料嫁接实验

在隔离 FBA 中用 Newton VBD 的 stable Neo-Hookean 膜力和二面角弯曲力替换 PD 材料局部投影，保留 FBA 的预分解矩阵作为迭代矩阵和原有接触步骤。每次局部更新使用同一当前状态计算材料力；构造右端时减去原 PD 材料投影并加上迭代矩阵在当前状态的材料项与 VBD 材料力。矩阵不更新，因此该实验是固定矩阵的非线性迭代，不等于完整 VBD 或完整 Newton；仅用于消融。膜和弯曲分别可切换，其他设置不变。核对零形变力、有限性，再跑夹层并报告振动及穿透。

## FBA 接触 FB 与 Vertex 投影 AL 对照

离线对照需使用相同 FBA 材料、接触几何、初始状态、时间步和外迭代数。AL 支路必须复用 Vertex 法向、切向圆盘投影、穿透 offset、力历史、接触建立和跨帧传递、罚参数及活跃状态更新，并在同一刚柔双向接触上形成一致的力和线性化。不得仅替换法向 NCP 函数或仅截断力后称为 Vertex AL。检查同一状态下力及导数，再进行完整夹层轨迹的振动、真实表面穿透和耗时对照。原 FBA FB 支路不变。此实验不授权更改生产路径。

## 法向 FB 与投影残差对照

按用户指定思路，保持 FBA 的 bulk inverse、固定接触行、切向处理、外迭代及内层 CR 设置，仅对法向替换互补方程和其广义导数。若 `g` 为带接触半径的法向 gap，`s` 为经 FBA precondition 标度换算的法向乘子，投影残差使用 `s-max(0,s-g)=min(g,s)`；FB 使用 `g+s-sqrt(g²+s²)`。两者有相同互补零点，但有限步迭代路径不同。这个法向对照不能称为 Vertex 完整 AL；完整投影 AL 的历史和切向圆盘投影未移植。两种材料分别测试：原 FBA PD 材料，以及实验性接入 Newton VBD 膜／弯曲力并使用相同 FBA 常矩阵迭代的材料。对每组输出轨迹和表面穿透，检查布是否仍在夹层。

## 相同物理状态单步对照

从 Vertex 夹层轨迹多个帧提取同一布位置和速度，以刚体顶点的最佳刚体拟合重建箱体位姿和速度；检查重建误差后输入 FBA。Vertex 输出为原运行的下一帧，FBA 从同一物理状态计算单步，记录位置、速度、接触和差异。每帧 FBA 清除历史，因 Vertex 接触乘子历史不属于 FBA 同一变量；此对照比较相同可观测物理状态，不声称内部历史完全相同。使用已纠正的 FBA 弯曲参数，分别记录 PD 和非 PD 材料的结果。禁止将单步分叉当作两条同初始条件完整轨迹。

## 同状态逐 outer 追踪

从 Vertex 轨迹取同一帧物理位置和速度，FBA 从该状态冷启动、使用现有 bulk inverse 和原 FB 接触，记录每次材料局部／全局更新前后以及刚柔接触修正后的布位置；按 FBA 接触权重将实际接触力映射至布顶点，与原 Vertex 对应 outer 的 trial、anchor、实际装配接触力比较。FBA 在材料求解之前和接触之后的状态与 Vertex trial／anchor 不必相同，不能按轮次相同断言数学等价。同步采样必须验证最终一帧输出与无采样分支一致。测试仅诊断，不改生产流程。

## 同状态连续的材料与法向消融

从同一个Vertex第90帧布位置和速度、刚体拟合状态冷启动FBA，取四组：原PD和Newton非PD力嫁接各自组合FBA原FB与投影法向；其他FBA迭代矩阵、接触处理、5 outer及CR上限10保持相同。检查初始状态一致、轨迹有限、帧末布顶点相对两个定向箱体的真实几何穿透，并统计接触半径间隙；非PD实验的常迭代矩阵仍是FBA，不等价于Vertex材料/求解。绘制相同视角的连续轨迹。对比只能确定这些FBA内部选项对该后期状态的影响，不能推断整个Vertex系统只有接触不同。

## 帧内法向更新频率消融

同一Vertex帧90完整历史及物理状态，之后两组均10 outer×10 PCG、插值线搜索，保留同一DAT和其余dual调用。对照每outer原样更新法向乘子；消融在奇数outer执行全部dual调用后，仅将法向乘子恢复至该次更新前的值，切向力、罚参数、episode及其它调用仍更新，偶数outer正常更新；不是标准AL、也不是跳过整个dual。另测5 outer同样消融来显示计算预算对可行性的影响。检查前缀逐位相同、轨迹有限、定向拟合下底箱间隙，以及同一时窗振动。仅用于因果定位，不是生产规则，不能称为FBA算法。

## FBA 替代 Vertex 每帧 trial 求解

Vertex原路径运行至第90帧，保留帧初的完整状态；第91帧起从每帧Vertex已提交的布位置／速度和刚体状态重建FBA输入，FBA使用5 outer求出布位置和两箱刚体位姿，写入Vertex trial及刚体trial，跳过Vertex该帧PCG与dual更新，然后保留Vertex已有的DAT接受、提交和下一帧惯性更新。每帧重新使用Vertex已提交的状态作为FBA输入；FBA默认不做跨帧接触乘子warmstart。布和刚体均映射而非只注入布。记录FBA原输出、Vertex DAT接受输出、提交位置和速度、刚体拟合误差，比较基线及FBA独立轨迹。此实验不声称两个系统材料/碰撞检测相同，也不测性能，不替换生产链路。另按同路径使用Newton非PD力嫁接的FBA，保留FBA固定bulk矩阵。

## FBA 接触线性迭代预算的 trial 接入对照

保持Vertex帧0–90原完整轨迹，之后用同一FBA 5 outer结果替换PCG/dual trial并经Vertex DAT提交。只改变FBA Schur接触线性CR上限为1、2、5、10，其他FBA设置、帧初状态及Vertex后处理一致。各组分别继续110帧；记录帧内FBA原始接触行、trial至DAT的修改、帧末顶点入盒及轨迹跳变。CR上限不代表每次实际迭代数；各轨迹演化后状态不同，同状态只比较第91帧。

## 非PD材料嫁接时序修正与逐单元对照

旧 `results/sandwich-fba-nonpd/nonpd.py` 在FBA local-phase函数返回后才修改 RHS，而该函数内部已执行bulk solve，因此接触残差使用的free position与修改后RHS不一致。所有旧nonPD嫁接数据不得用于声称FBA求解了对应材料。修正实验在local投影和原RHS完成、bulk solve开始之前以同一当前形变计算并替换膜/弯曲力，再执行FBA bulk solve和接触求解；仍使用FBA的固定bulk矩阵，不能称为Vertex的完整牛顿线性化。逐单元比较Vertex真实AOT装配力和Newton VBD力，明确误差和采样范围，然后重复相同帧trial替换与接触几何检查。

## 连续振动区间的逐帧逐轮共同状态审计

覆盖原Vertex轨迹第91–200帧的全部5个outer，并保存每帧真实帧初状态、惯性目标、接触行、乘子以及更新前后trial。对每个帧初状态，独立重放FBA的5个outer；FBA使用已修正的超弹性力，采样其实际接触力与输出位置。FBA与Vertex仍使用各自几何和历史，不宣称本采样已实现同问题替换。

在每个FBA输出位置上，以同一个Vertex惯性目标和同一超弹性材料重新评估力；分别加FBA实际施加的接触力及该轮Vertex保存历史/几何所定义的接触力。比较完整区间的空间力残差与变化，而非以某一帧或不同采样时机的乘子之和推断原因。FBA实际施力的单位须从bulk矩阵与RHS装配核验：bulk含m/dt²，施加到RHS的Jᵀ lam_apply为力，不能再次除以dt²。采样需检查对照输出是否受影响；若有差异，记录，不当作原轨迹。此审计提供下一步受控替换的位置，不独立证明因果。

同时在Vertex原轨迹逐outer捕获更新前后历史与几何，按固定顺序重算：原装配响应；仅更新trial后的响应；同位置更新乘子后的响应；更新罚参数/episode后的响应；下一outer装配响应。分别记录位置、乘子、罚参数/episode及接触刷新带来的空间力变化，避免把不同状态的力之差直接归为接触集合跳变。只进行离线重算和只读采样，不改变任何求解更新。位置、力变化的相关性仅作为定位证据，不替代连续轨迹中的受控干预。

### episode 对接触响应缩放的独立消融

保持原Vertex至第90帧。从第91帧起，仅在接触装配和线搜索期间令响应缩放episode为1：原已发布的力及曲率同除以原episode；线搜索读取的episode同步临时设1。在dual更新之前恢复原episode，后续乘子、罚参数、episode更新、接触生灭和DAT均执行原规则。该实验只消融episode对求解响应的缩放，不改变历史管理或接触检测；不属于生产方案。连续运行至第200帧，核验前90帧逐位一致、修改确实发生，并比较相同时间窗的振动与实际箱体几何，不能只因力项变化大就认定它造成振动。

### Vertex bulk 与接触行中的 FBA 联立接触步骤替换

第90帧前保持原轨迹。此后每outer保留Vertex惯性目标、材料装配、刚体自由度及接触检测，读取实际矩阵、右端和接触行，扣除原AL接触Gram与力得到bulk。使用该bulk的离线直接分解构造接触Schur矩阵，调用FBA原有摩擦FB求解核，一次NSN、最多10次接触线性迭代，恢复布与刚体增量，交给原trial更新和DAT。每帧5个outer，每轮仍由Vertex刷新几何，不冻结成FBA原有帧内候选集合。

这个被替换步骤包含接触力与位移的联立更新：原AL线搜索及AL乘子递增不叠加执行；将FBA实际施加的世界坐标接触力写入历史，episode根据新法向力按原生灭规则更新。融合finish中DAT参考、位移、因子与计数准备必须保留，调试实现允许执行融合核后覆盖其AL历史更新，但不能跳过其余准备。FB使用Vertex接触半径定义的几何gap和原切向参考位移，保留FBA自身切向逐分量裁剪；AL罚参数和穿透offset不属于这个FB方程。法向函数、切向规律、乘子更新及该步骤的接受方式因此共同变化，不能宣称只替换FB函数、或非线性目标完全相同。每帧FB冷启动，帧内按接触特征键保留原FBA内部lambda与omega，并保持相容的切向坐标；法向变化时转换lambda坐标。物理施力不能直接冒充原FBA内部lambda。

校验bulk恢复的线性平衡、Schur与自由度空间gap恒等式、有限性和Vertex前90帧一致性。记录每轮原始trial与DAT修正、接触gap及帧末几何，完整运行第91–200帧。FP64仅用于已获准的离线参考及原FBA核，不改生产实现或宣称性能结果。

继续按步骤消融：一组只将FB内部接触线性CR替换成离线直接分解，保留一次NSN与其余路径；另一组保留CR10，仅将软体bulk迭代矩阵替换为FBA原PD系统的固定矩阵（弯曲使用已核对物理参数），仍使用Vertex原材料右端，不改成PD材料力。矩阵更换是求解步骤更换，不得称为材料模型已同步更换；若需进一步替换材料力的求值位置，应另记具体变化。

### 从 FBA 稳定路径替换 bulk 迭代矩阵

从相同 Vertex 帧90物理状态连续运行110帧，保留修正后的非PD材料力、FBA几何/接触FB/刚体/提交和5 outer。先将FBA自己的bulk分解替换为离线稠密直接解，核对同一右端输出及Schur；再仅把矩阵换为已采集的Vertex帧91首outer软体bulk并固定使用。为保持材料力不变，局部步右端由旧矩阵乘当前位置加物理残差，改为新矩阵乘同一位置加同一物理残差；接触Schur和最终位置恢复同步使用同一个新矩阵。这个矩阵消融尚不等于Vertex逐outer更新切线，也不替换接触律。记录力残差保持误差、Schur核对、连续振动和几何；不得把失去夹层的低振动算成功。

反向测试在Vertex保留接触力/曲率、dual、插值搜索和DAT，仅将每轮软体bulk换为FBA实际PD矩阵，以离线直接解生成方向；原材料力不变。另做同接口使用原bulk的直接解对照。

### Vertex 帧内固定接触行与几何

第90帧之前不变，之后每帧首outer执行原接触刷新；余下outer保留该次发布的行、顶点、权重、法向和切向参考/offset，只根据当前trial及原dual历史重新计算同一AL响应和活动曲率。乘子、罚参数、episode仍每outer原样更新；PCG、线搜索、DAT候选及接受不改变。固定的是接触线性化几何，不是固定法向力的active分支。下一帧恢复原接触检测与历史管理。离线实现须用实际发布响应校验CPU重算，并记录冻结后实际几何安全性；该路径仅用于定位，不作为漏检风险下的生产方案。

在已有联立接触步骤替换支路上也单独启用同一固定几何，检验其失败是否由逐outer行变化单独引起。此支路仅转换mesh接触行，解析地面响应仍在原bulk/右端中，不能称为全部接触已替换为FBA；后续严谨对齐必须明确这个边界。

### 全接触步骤替换的接口补全

隔离脚本扩展现有mesh替换，包含解析平面行：使用实际plane table、active、state、depth和old_q计算原AL力与曲率，并投影到同一软体/刚体自由度。扣除全部接触力/曲率后，用同一bulk/Schur调用原FBA步骤。以相同状态暂时关闭plane.active并重新装配的矩阵/RHS差核验解析扣除，随后恢复原装配状态；该检查不是轨迹修改。地面FB力同样写回对应plane历史，原融合finish的DAT准备保留。核验接触步原生warmstart裁剪：不额外截断法向内部lambda，切向按原FBA规则处理。连续轨迹及几何检查沿用上述标准，不将失败的混合轨迹当作原FBA结果。

为区分步骤接入错误与有限NSN更新未解出同一固定行系统，在全接触替换支路增加离线核验：保持5 outer及相同bulk/检测/DAT，仅将每次FB步骤从1次NSN改为8次，记录接触约束残差及连续轨迹。该项只是参考收敛检查，不作为生产迭代预算或调参方案；若失败，仍不能推断原FBA失败。

### 接触边界 offset 对齐核验

上文FB支路故意不用AL penetration offset，故并非同一接触边界。进一步隔离一组保留该已获用户要求保留的offset：mesh法向gap加data[14]，plane法向gap加table[10]*depth。对于现有投影AL的分支，offset非负时此边界g=-offset与其零乘子激活边界一致；不声称有限罚参数AL迭代与FB完全等价。其他数据、每outer一次NSN和接受保持全接触组设置。记录同状态原gap/offset及连续110帧结果；不得将改边界引起的运动差异解释成求解器优势。

offset对齐分成mesh-only、plane-only和all三组连续对照，以区分解析地面边界改变与布接触边界改变；不能仅凭all稳定便称FB核已定位根因。同时记录DAT对raw trial的修改、真实盒面间隙和最终布形态，排除人为贴死导致的低跳变。

### 排除跨帧乘子初始化差异

FBA步骤替换每帧内部乘子冷启动，而原Vertex AL有跨帧历史。为防止将初始化变化误归因FB，增加原Vertex独立对照：第91帧起每帧首次prepare之前仅清零mesh与plane历史力，罚参数、episode、几何管理、原AL更新、PCG、插值线搜索、DAT完全照常。连续运行110帧。该实验不改变生产warmstart规则，不预先判断历史力有误。

同接口再增加两项检查：原Vertex每帧清零力组使用完整FP64直接线性解，以排除接触初始化差异与PCG精度混在一起；全接触offset对齐组仅将FBA法向FB方程换为此前隔离fork中的min(g,scaled_lambda)，保留相同互补零点与原FBA切向步骤，以判别是否必须依赖FB法向函数本身。这不是将min组称为完整Vertex AL。

跨帧清零力对照进一步区分只清mesh与只清plane；完整直接解用于固定primal线性求解误差。此拆分检查冷启动改善是否来自地面支撑/刚体trial改变，而非假定全体接触历史有错。

在稳定的全接触offset对齐替换支路中，仅取消每帧清空FB内部lambda/omega的操作；沿用现有接触特征键匹配和坐标变换，保留跨帧FB迭代状态。此warmstart不等同于Vertex的AL乘子衰减/投影，但可检验该替换步骤的低跳变是否必须依赖每帧清零。仍连续运行110帧，检查实际复用以及几何。

### 接触方程求值点的反向替换

在已低跳变的跨帧warmstart全接触FB步骤中，保持bulk、原始变量恢复、右端、FB方程、Schur构造和DAT，只将接触函数/导数的gap求值从 `g_free + W f_previous` 改为本轮进入求解时的实际trial gap。后续Newton右端仍含原bulk平衡残差；这是从未先恢复bulk平衡的primal-dual点做接触线性化，不是生产方案，也不是完整Vertex AL。每outer一次NSN，完整110帧，检查实际拦截次数和边界/输出。该实验用于验证低跳变是否依赖在bulk预测/已有力修正后再选择接触分支。

### 稳定联立路径中的逐步骤替换

在全接触、offset对齐、跨帧warmstart、Vertex bulk的稳定支路中继续做单步替换。首先只将FBA切向末端box clamp改为圆盘clamp，帧初内部乘子裁剪也用同一圆盘；FB切向方程不变，因此只能排查裁剪步骤，不能宣称完整摩擦律对齐。

随后保留FBA切向步骤，将法向FB行替换为Vertex投影AL的法向关系。设接触空间位移g、原AL历史l、罚参数k、episode e，使用实际原分支 g_eff=g_raw（g_raw>0）或g_raw+offset（否则），求解 f=e*max(0,l-k*g_eff)。在当前分支上联立bulk消元，活跃行compliance=1/(e*k)，非活跃行清零法向；使用同一次NSN、CR10及原FBA正则。这是法向步骤的离线替换，不是完整Vertex AL：切向仍FBA、罚参数和episode生命周期沿用已有替换脚本，不能据此宣布全部方程相同。另一路仅在实际trial更新后用原法向投影重算历史，以检验有限线性化下力更新顺序的作用；实际位移仍来自联立步。

核验标量单接触的消元等式、激活/脱离分支、零episode，并记录每次替换数量、法向投影与实际施力的差异。实验效果必须用同一完整前缀后的110帧轨迹和几何检查判断；单接触核验仅检验接入公式，不代替夹层实验。

### 原Vertex内只替换接触响应导数

保留原Vertex接触力、乘子更新、罚参数、episode、插值线搜索、DAT、材料及5 outer。在离线直接线性解对照上，仅将装配的接触近似块替换为相同冻结几何下实际投影力的分支导数。stick分支与原块一致；slip分支包含切向圆盘投影导数及法向力改变引起的摩擦半径导数，因此全矩阵通常不对称，离线用LU而非PCG。非活跃分支仍为0。先对活跃stick/slip、法向/切向方向做有限差分核验，禁止跨分支点用普通导数断言光滑。该实验检验原接触导数近似的影响，不是生产替换，不等同于FB。

### 同一Schur问题的圆盘Coulomb互补参考

为真正对齐切向圆盘规律，增加独立离线半光滑Newton参考（不冒充FBA原生核）。物理力f、接触位移g=g_free+Wf；法向残差min(g_n,W_nn*f_n)，切向残差d_t*(f_t-Proj_disk(f_t-g_t/d_t,mu*max(f_n,0)))，d_t取两切向W对角平均。使用该残差的分支Jacobian，普通LU直接解，步矩阵加与FBA同名义比例的diag regularizer；它与FBA加权Schur正则并非逐项相同。每outer首先固定一次Newton步，输出力先保证非负法向与圆盘范围，再按同一个bulk恢复位移。内部历史存物理力并按当前基旋转，跨帧保留。先有限差分验证完整Jacobian，再连续110帧；记录最大位移量纲残差、DAT修改、夹层几何。若有限步不收敛，不能把它当成熟求解器或有效反证。

### 实际施力圆盘与互补残差核验

在原FBA联立替换支路记录物理力f=dt²*omega*lambda和同一位移恢复的gap，按真实圆盘Coulomb条件计算位移量纲投影残差，并记录切向力超圆盘量和切向做功。另一路仅在恢复位移前将实际施力而非内部lambda投影到非负法向/圆盘，再按相同bulk恢复；内部lambda根据不变omega反换算以保持warmstart含义。这样区分内部box裁剪与真正施力的约束。保留原FB方程、Schur、线性迭代和其余步骤。此力投影实验不作为生产修复。

### 原FB法向不变、单独替换切向历史项

保留FBA法向行、box裁剪、bulk及全部调度，只将活跃接触的切向行改为有限罚参数AL关系 f_t=e*(l_t-k*g_t)。同一FBA行接口中compliance=1/(e*k)，h=l_t/k-dt²*compliance*lambda_t；非正法向或零episode沿用原FBA脱离切向行。历史存未乘episode的切向乘子。匹配对照只取消h中的l_t/k项，保留相同compliance，检验切向旧力累积项而非矩阵刚度本身的作用。两者仍用box裁剪且罚参数生命周期沿用替换支路，因此不能称完整Vertex摩擦；只用于局部步骤因果消融。每outer一次NSN与CR10、完整110帧。

### 原AL只替换写回的历史力

保持原矩阵、右端、直接线性解、原线搜索及DAT。原线搜索选步长alpha后，按本次实际使用的接触线性化恢复 f_linear=f_assembled-alpha*K*J*dx。只将历史力写回从“在新trial重做AL投影”改为“将f_linear除episode后投影到非负法向和圆盘再写回”；罚参数、episode更新和其余融合准备仍执行原核，不另改其规则。解析地面无episode缩放。记录裁剪改变的力及原AL写回力差异。此步骤不保证裁剪后的力仍满足原线性平衡，仅用于检验历史力与位移模型不一致的作用，不能冒充FBA或生产修复。完整110帧对照沿用同脚本原矩阵直接解。

历史力替换继续分为all、normal、tangent：normal仅取线性模型的法向，保留原AL更新的切向，再按新法向作圆盘投影；tangent保留原AL法向，仅取线性模型的切向并按原AL法向裁剪。两者都保持原罚参数和episode更新。此分解存在法向/摩擦锥耦合，不将两个改善量相加。

法向历史替换补充episode相容性对照：使用相同既有episode规则（新写回法向力正则置1，否则旧episode乘0.9），其余不变，核查改善是否来自更换历史力后仍保留原AL分支episode这一不一致。罚参数更新仍保留原核，实验不改生产规则。

### offset分支本身的单步骤对照

原AL法向有效gap在raw_gap>0时为raw_gap，否则为raw_gap+offset；联立FB使用连续的raw_gap+offset。二者互补固定点相同，但有限历史力下并非同一响应。仅在原Vertex mesh接触响应、线搜索和dual计算期间将rho临时改为rho-offset、offset置0，实现统一使用raw_gap+offset；在DAT接受前恢复原几何数据。实际检测半径、DAT半平面和候选不变。罚参数增量仍用原几何depth及新投影法向力触发，避免把depth定义改变混入罚参数规则。解析地面不变。采用原近似导数、直接解和原线搜索，连续110帧，检查元数据恢复与同前缀；此不是删除offset，也不是生产修改。

该offset分支实验另设中性重装配对照（不改rho/offset，其余CPU重算及装配顺序一致），并与法向线性模型历史写回组合，形成原路径/仅分支/仅写回/二者组合的对照。组合仍保留原episode规则按实际写回力更新、原几何与DAT。

### 原AL内部固定bulk的接触非线性修正

保留每outer实际材料bulk、几何、历史、原投影力公式（含offset分支）、原线搜索、dual及DAT。以原直接线性解为起点，仅增加固定bulk下的接触非线性修正：求R(dx)=B dx-r_bulk-J^T F(relative+J dx)=0，使用同一投影力的精确分支导数形成B+J^T K J，并对残差平方做回溯。连续110帧分别比较最多1次和8次修正，记录每次残差、实际迭代及未收敛次数。旧直接解为0次对照。这个离线实验增加计算预算，用于定位激活反馈滞后，不作为生产性能方案。原offset响应不连续，修正不保证收敛；必须报告残差，不能把达到上限称为解出同一子问题。原外层线搜索仍可能缩短修正结果，须记录原始修正与最终接受尺度。

若8次修正仍多数轮不满足固定bulk残差，再以32次上限做离线收敛参考；保留同一停止条件、步长接受、其余outer过程，不能将新增预算称为同成本方案。对各组同时检查上箱投影内布顶点数与间隙，避免只检查底箱穿透遗漏脱离夹层。

将同一8次接触修正与已定义的统一mesh offset分支组合，形成原offset/统一offset两组的匹配求解器比较。统一分支仍仅改变AL响应/搜索/dual的有效gap，DAT前恢复几何，罚参数按原几何depth更新。这样区分内层停滞是否主要来自不连续offset，不将两个更改的联合结果归为单一原因。

### 稳定FB步骤中接回原AL历史或线搜索

在已完成全接触、offset对齐、跨帧内部warmstart的FB替换上，分别只接回两个原步骤：(1)保留融合dual核产生的原AL力/罚参数/episode及plane历史，不再覆盖成FB实际施力，FB内部lambda/omega继续按原warmstart；(2)恢复Vertex原插值线搜索，使用原AL矩阵的rhs-A*dx提供搜索二次项，而非错误使用bulk零残差，后续仍按已有FB方案写回物理力。两组不组合，均连续110帧。第一组检验历史管理及其几何影响，不能把AL历史当作FBA内部lambda。第二组可能缩短位移而保留FB施力，故只是步骤不相容性的因果实验，不作为生产方案；记录缩放次数和几何，不能称为求解了同一完整优化问题。

在上述两个单独恢复均完成后，组合恢复原AL历史更新和原插值搜索；其余仍由相同FB接触核心产生方向。该组用于检验原外层搜索/dual/DAT能否共同保留，内部FB lambda/omega仍为替换求解核心的自有迭代状态，不能称为原AL乘子初始化。连续110帧并记录实际搜索调用/缩步。

组合恢复AL历史/搜索的支路再仅将法向FB函数换成已核对的min互补函数，保持相同零点与其余FB切向/Schur步骤。该组用于检验组合结果是否必须依赖FB法向函数，不称完整Vertex AL接触律。

### 圆盘Coulomb互补方程的离线参考校正

原单次无全局化Newton圆盘参考曾偏离，不能用于物理规律对照。新增离线参考使用同一已验证Jacobian的完整圆盘Coulomb自然残差，包含法向min(g_n,W_nn*f_n)和切向w_t*(f_t-Proj_disk(f_t-g_t/w_t,mu*f_n))。以原生FBA当前输出为初值，使用SciPy有界trust-region least_squares，法向力非负；保持相同bulk/Schur/位移恢复，先在真实捕获块核验残差与成本，再运行连续轨迹。求根而非替换为关联摩擦锥QP；零残差固定点与圆盘Coulomb相同。残差按sqrt(W对角)缩放仅用于数值求解，验收同时报告原始最大位移量纲残差、法向间隙、圆盘超限力和原方程平衡。

该参考不得将未经收敛的最小二乘驻点称为互补解。实际force校正后用于同一bulk恢复位移；FBA内部lambda/omega保持原值，仅作为下一次参考初猜来源，不从校正力反推以免丢失omega=0的内部状态。这不是生产fallback；保持离线并报告每次收敛。外层原AL历史/搜索/DAT是否保留需由实验命令明确并与已有对应支路比较。

### FBA切向公式的圆盘向量形式

离线最小二乘参考若未收敛，不进入连续轨迹作为正确解。另采用与原FBA相同的切向compliance更新结构，但把两个逐分量绝对值换成切向向量范数，共用一个compliance，并把内部乘子裁剪改为圆盘。设s=||g_t||/dt，l=||lambda_t||，p为两切向precond平均，t=p*(mu*lambda_n-l)，phi=s+t-sqrt(s²+t²)。采用原公式的向量形式 c=(sqrt(s²+t²)-t)/(s+mu*p*lambda_n-sqrt(s²+t²))*p/dt，两个切向omega均1，h_t=-dt²*c*lambda_t。非正lambda_n沿用原脱离行。保持原法向FB或已定义min、一次NSN、CR10、内部warmstart、原AL历史/搜索和DAT。

在正法向、omega_n=1的固定点，该切向方程g_t+dt²*c*lambda_t=0同时给出力与滑移反向及(s+p*l)*phi=0，即完整圆盘Coulomb的stick/slip条件；不是两个独立box摩擦。数值有限步仍需测物理force=dt²*omega*lambda的原始圆盘残差，不能把固定点等价称为每步精确满足。先验证该标量代数恒等式、stick/slip零点以及旋转切向坐标后的不变性，再连续110帧。此向量公式是实验性FBA类迭代，不冒充未修改的官方实现，不作性能声明。

圆盘向量切向组完成后，分别去掉原AL线搜索（保持原AL历史更新），以及保留原AL搜索/历史但把法向改为min。两项不合并，检查低跳变是否依赖搜索停步或者法向FB函数与新切向形式的特定组合。

### 原AL线性步通过同一Schur接口回放

为排除FB替换适配器本身改变bulk、自由度或后处理，保持原AL历史与搜索，并将替换核心设为原AL当前分支线性方程的接触空间等价解。用真实坐标变换的逆转置转换力及Gram（法向FP32并非精确单位，不能将转置当逆），求 `(I+K_contact W) f = f_old-K_contact*(g_free-g_old)`，再经同一bulk恢复位移。不做额外力裁剪，因为原线性模型也可能预测负力。每outer与原完整矩阵直接解核对方向，连续110帧比较轨迹。此对照验证原AL本来已耦合线性化接触，不能把FBA优势错误归为仅用了Schur消元或仅考虑了接触耦合。

### 接触核心初始力的成对替换

保持圆盘向量FBA步骤、一次NSN/CR10、原AL历史更新、原搜索、检测、材料及DAT，只替换每outer的内部初始变量。两组均用omega=1、lambda=f/dt²表示相同单位的物理接触力：一组f来自上一轮匹配的FBA实际力，另一组f来自当前原AL装配响应。前者在坐标转换之前先相乘旧omega与lambda，不能把旋转后的lambda再乘旧omega当作同一世界坐标力。原AL响应使用力的逆转置坐标变换。之后沿用同一圆盘初始化裁剪，记录表示误差、裁剪改变量及实际替换次数。

两组分别从共同帧90连续运行到200。与保留FBA完整lambda/omega的已有组比较，以区分丢弃内部参数化状态和改用AL初始力这两个变化。不将AL历史力直接冒充FBA内部lambda，不改生产路径，也不把失去夹层或未完成轨迹当有效振动对照。

若只保留上一轮物理力的组仍低跳变，再单独去掉外层AL搜索；随后对这个无搜索组只将接触CR10改为直接Cholesky，保持一次NSN。用于排除搜索停步以及接触线性迭代未收敛造成数值阻尼的解释。不得与无offset的旧直接解失败混用。

在同一无搜索、物理力初始化、直接接触线性解支路，再只将法向FB换为已有min核，检查该组合是否仍低跳变。保持圆盘切向公式和正则项；此对照不是新增调参，也不称为完整Vertex AL。

对低跳变的无搜索/物理力初始化/CR10支路，另只关闭原FBA接触对角正则（默认相对值0.01），检查是否主要由该正则产生稳定效果。保留FB法向；不扫描正则大小，不把失败试验用放宽检查方式继续。

### 位移方向与历史写回的交叉替换

使用圆盘切向FBA、上一轮实际力初始化、一次NSN/CR10、原AL搜索与DAT，分别选择本轮位移方向为原AL完整矩阵直接解或FBA恢复方向；历史写回选择原AL融合更新或已有FBA实际力写回（含原既定episode处理）。保持材料、检测、外层顺序及前90帧不变。已有FBA方向/原AL写回组复用相同设置的结果，新增原AL方向/FBA写回和FBA方向/FBA写回两组连续110帧。原AL方向/原AL写回已有直接解中性对照。

两种方向必须从每轮同一个实际A/rhs/bulk/接触输入计算，不回放另一条轨迹的方向。FBA方向只用于原代数一致性核验；实际送给trial的方向另行记录，不能以FBA候选gap冒充接受后的gap。原AL搜索使用实际输出方向对应的rhs-A*dx。混合组不称为生产算法；若未保持夹层或失败，明确不能形成有效四组比较。

已有FBA写回实现还恢复了旧history中的罚参数，因此不是仅替换力。新增严格力写回支路：在原融合dual完成后的state上只改force和与该force对应的原episode规则，保留原native罚参数、法向与其他状态；plane也保留native更新后的kn。分别可只替换法向、只替换切向或全部力；两类分量混合时用新法向限定原圆盘摩擦上限。明确法向单独组包含必要的摩擦上限联动，不谎称切向完全不变。

另设只恢复旧罚参数的原AL对照：原AL方向、原AL力更新、搜索及DAT全部保留，仅在dual后将mesh/plane kn恢复为该outer开始的值，复现旧FBA写回里的这一独立操作。不改跨帧衰减，不扫描k；用于区分力更新与省去罚参数递增的贡献。

若法向写回单独有效，继续区分只替换mesh法向和只替换plane法向；各自保持其余接触的native力与罚参数。FBA影子求解仍使用完整接触耦合，不能将某类只写回的结果说成求解时删掉了另一类接触。

完成后增加相同适配器中的AL方向/原AL历史/原罚参数中性组，FBA只做影子计算且不写回；并重复全部法向替换组。由此核验额外核调用与重装配步骤本身没有消除振动，以及改善不是单次轨迹偶然。两组仍完整110帧，复跑使用独立名称不覆盖首次结果。

### 原生 PCG10 下的法向更新验证（2026-11-02）

用户要求保留原 Vertex 的5 outer、原生PCG10/RF、材料、插值线搜索、DAT、
历史身份和罚参数管理，只验证法向更新替换是否消除夹层振动。使用已验证的
FP32耦合参考产生同outer的法向候选力；只在原dual完成、DAT之前写回法向力，
按新法向执行原切向圆盘上限和原episode规则。耦合候选位移不得写入trial、
PCG方向或残差；原生PCG每outer照常执行。候选的帧内行/lambda/omega管理
只属于影子求解，不能替换原AL历史管理。该试验不是最终GPU性能方案。

连续200帧：原生基线、只作影子计算的中性组、法向替换组及独立重复。
先从帧1覆盖冲击；若需对照既有晚期消融，再从帧91启动，明确标注。
核对native PCG实际调用、方向/RF不被候选计算改写、非力元数据不变、搜索
非零步数、夹层保持、全程形变/穿透以及早晚波动。不得用停止运动冒充消振。

#### 按原本轮线性化更新法向力的局部消融

上述FBA影子力对应影子位移，不等于修复实际PCG位移的法向更新。新增独立实验，
只从本轮真实AL行保存旧乘子、kn、normal、offset及PCG前间隙g0；计算
p0=max(0,lambda_n-kn*(g0+offset*[g0<=0]))。原PCG和搜索完成后，以实际间隙g1
计算p_linear=max(0,p0-kn*[p0>0]*(g1-g0))，只替换法向及必要切向圆盘上限、
既有episode规则。其余元数据保持native更新。下一outer照常重新评估原AL投影律，
没有永久屏蔽新接触。该方法只用于检验有限步分支不一致，不称为严格等价AL更新，
不宣称改善收敛或生产采用；它可能推迟新接触响应，必须报告实际几何结果。
先运行无写回的branch-shadow核对新trial投影公式与native实际force，以及基线
轨迹未改变；再运行branch和重复，连续200帧。不调用bulk逆或额外线性求解。

## 2026-11-03：正确材料阶段下的完整 FBA / AL 对照

仅诊断、不改生产。复用正确阶段的非 PD 膜/弯曲力嫁接，固定 physical-bending bulk、碰撞检测、接触几何、10ms、5 outer 和初始状态。保留实际 FBA 基线；在另一完整200帧轨迹复用已存在的 ALReference，以原 AL 历史/offset/penalty/投影及直接 Schur 解替换 FB 接触步骤。必须明确 AL 使用直接解而非 CR10、原参考以未投影线性力恢复 primal 而以端点投影力存储历史，不是当前生产线性回代的逐位副本。此实验回答旧 AL 接触更新是否在相同正确 FBA 材料阶段下产生翘起，不能单独归因于 FB 或求解精度。核验实际接触坐标与线性恢复的一致性；检查完整轨迹的支撑、早晚形变和跳变。

### 原 Vertex 下的下箱边边接触消融（诊断）

200帧、原 target 初值、5 outer/PCG10/RF、10ms、原无搜索基线。只在装配后减去下箱 EE 行的实际 RHS/H，并使原线性力回代读取同样修改后的行；保留点面接触、上箱接触、地面、材料、历史规则和全部 DAT 几何约束。使用已有经过矩阵回读核验的 BSR 增量发布，不更换求解器。中性采样组与原轨迹比对。整行删除仅用于因果干预，不是碰撞完整的生产方案；必须检查支撑和运动，不能把穿透后低振动作为成功。后续可只去掉 EE 法向项以区分摩擦贡献，但不得称该混合为完整接触法则。

后续限定仅布—下箱 EE，刚体—刚体接触保持；实际所选边必须完整记录。增加只翻转下箱顶面两个三角形的对角线的对照，保持封闭箱体几何、质量、惯性和初态完全相同；同时保留原基线、只读采样、原矩阵重新发布三个控制。再单独去除 EE 切向或法向装配作机制定位，法向去除组的后续 Coulomb 上限必然联动，不能称切向历史不变。重复完整轨迹，检查原 DAT 接受前后运动，不把停步作为收敛证明。所有消融保持生产代码不变，均不是删掉生产碰撞约束的授权。

### 面积分配与箱面剖分对照（2026-11-03）

用户批准验证既有面积分配。保持原200帧、10ms、5outer/PCG10/RF、target初值、无搜索的已审计基线；保留全部EE、DAT、材料和历史规则。只改变下箱顶面剖分（原对角线、反对角线、顶面中心四三角形）和既有reference_area开关。体质量与惯量不随表面剖分变化。记录现有面积核与独立CPU分组/面积分配的误差。

除固定25e-6m²外，以原无权基线所有outer的同输入软接触切线迹总和，计算一次使面积分配前后该总和相等的reference_area；用于三种剖分，禁止按输出或逐帧调参。这仅匹配一个整体刚度标量，并非矩阵/力完全相等。结果必须区分空间重新分配与整体软化，报告穿透、夹层保持、DAT停步和位移振动，不把低振动直接当作收敛证明。所有驱动及测量隔离在results，生产默认值不变。

### 面积分配对照的直接线性解（用户批准）

延续同样三种剖分与三个面积设置，固定上一轮reference_area，不重新标定。每outer读取实际BSR、单独软体对角块和RHS，自由DOF上使用离线FP64 LU求原矩阵（不对称化、不加正则），发布FP32增量和对应残差到已有软/刚体状态输出。生产力回代、dual、DAT和5outer预算不变。原生PCG10可仅作同输入影子对照，其方向不得进入实际trial；直接解无未完成Krylov方向，历史清零不改变精确线性解。记录FP64解与FP32发布后残差、矩阵对称误差与原生PCG残差；全程200帧。此实验排除内层线性精度，不证明非线性outer已收敛。

### 原PCG轨迹的谱诊断

只读采样完整原PCG10轨迹，保留其RF输入。读取真实块预条件逆P并分析S=LᵀAL（P=LLᵀ）；仅为对称特征分解采用数值对称部分并报告反对称误差，直接解仍使用原矩阵。把误差映射为L⁻¹(x_exact-x_pcg)，按特征向量分解位移与能量误差。使用下箱内部边的实际EE行/Jacobian构造E=JᵀHJ；冻结输入比较A与A-E的谱，分别固定原P和重建原类型块对角预条件。去掉E只作矩阵分析，不能称同一物理问题。CPU浮点64复现现有RF投影CG，沿同一输入测试10/20/50/100步，记录与GPU10步的差异；不发布任何影子输出。禁止通过调参或更换预条件器替代诊断。

### Material-vertex pressure quadrature on coplanar faces (experimental)

Authorized investigation2026-11-03: resolve force sensitivity to rigid-face tessellation. Existing partition conserves total allocated area but row interpolation redistributes it again; audit uniform pressure nodal forces and moments on actual native contact incidences.

Isolated experiment: on the lower box connected planar face, retain one native point/surface row per cloth material vertex and assign its lumped rest area/reference_area. Internal coplanar EE and reverse-VT samples represent the same face and receive no additional force quadrature; all their DAT constraints remain. Genuine face-boundary contacts are not removed. The face is identified from coplanar triangle geometry, not triangle indices. This is a changed surface integration rule, not merely EE removal or arbitrary row weights. Validate every replaced area group has vertex quadrature coverage.

Pressure history is identified by material vertex and physical face, transported with the existing warmstart law, penalty growth, recovered-force projection and episode update. Native geometry, offset construction, upper contacts, material, DAT and five-outers remain. Use the existing fixed25e-6m² normalization with no retuning. Integrate before assembly and use the same modified force/Hessian/area for native force recovery. Check an independent invocation of the existing native response probe against untouched published point rows before changing history; reuse this evaluator for modified weights/history to preserve FP32 branch behavior. Full200-frame original/flip/four-triangle tests use offline direct linear solves to hold inner accuracy fixed. This is not a production adoption or a general replacement for curved surfaces, sharp-edge EE or soft-soft contact.

Separate minimal-change ablation: keep the native feature-keyed pressure history completely unchanged and change only planar-face quadrature/sample ownership, with the same area scaling applied to force, Hessian and recovery. Compare full200-frame PCG10 runs for all three tessellations against the shared-face-history experiment. This ablation does not authorize a production history-management change. Static same-geometry pressure audits use actual native incidences and weights at uniform1Pa, before any linear solve; verify nodal forces, total force and moment. An aligned grid is a control; a fixed0.27 shear of the grid prevents accidental alignment with box diagonals. Both shapes are identical across the three rigid tessellations.

### Mesh-general quadrature ownership and DAT displacement audit

User authorizes extending the isolated quadrature experiment beyond a hard-coded lower box. Process shell–rigid rows using rigid mesh connectivity and coplanarity, independent of object number, orientation and mesh numbering. Coplanar interior features do not add force samples when the same material points have point/surface coverage. Genuine noncoplanar edges and surface boundary features remain. Across faces of one opposing surface and one shell side, a material vertex has one area budget. Retained non-point rows receive a nonnegative allocation bounded by all their nodal budgets; one closest point row per covered vertex receives the remaining budget. Areas, force, Hessian and recovery use the same scaling. No new contact row, DAT constraint, history law, initial guess, material or solver budget is introduced. If existing rows cannot represent a complete vertex budget, report uncovered area rather than claim exact integration or silently invent a constraint. Soft–soft ownership is outside this shell–rigid extension and must remain explicitly reported as unchanged.

Test constant-pressure nodal area, resultant and moment on arbitrary rotated mesh patches, noncoplanar edges and exact geometric subdivisions. Separately run complete sandwich trajectories at the same fixed reference area and native PCG10. This remains an offline experiment until publication/performance are validated.

Read-only DAT instrumentation captures actual published factors after advance and before acceptance, the exact displacement buffer and reference anchor, and resulting anchor. Verify the FP32 accepted update against alpha times candidate motion, separately from outer trial-anchor observations. Report alpha-conditioned candidate/accepted/rejected displacement in meters, distinguish frame initialization from outer updates, and distinguish exactly zero alpha from finite alpha whose update rounds away. A small alpha or unchanged position alone is not a locking acceptance test.


For this mesh experiment, shared nodal budgets are enforced without a local optimizer: first compute non-point row allocations from normalized barycentric participation; scale each row by the minimum remaining capacity ratio across its incident vertices, so the simultaneous allocation never exceeds any nodal budget. Allocate the remainder to existing closest point rows. Deduplicate those point rows by physical planar patch. At equal geometric distance within the source-coordinate roundoff bound, distinct physical patches share the remainder equally, rather than selecting a side by row order. Internal-edge classification uses input-precision plane-distance bounds. No true crease is removed based on response force magnitude. If no independent point sample exists, unused budget is measured; exact integration of partially covered elements is not claimed.

### Varied full-trajectory validation of mesh quadrature

Run a fixed scenario matrix: inclined planar support, creased support, faceted curved support, narrow-support overhang, tangentially moving impactor, increased impact speed, cloth on ground under an impactor, and finer cloth. Each has native area allocation and experimental mesh quadrature, with both original rigid facets and centroid subdivision of the same physical facets. No per-method parameter tuning. Keep200frames,10ms,5outer,PCG10/RF,target initialization and the existing no-linesearch baseline, except any explicitly recorded scene geometry, initial velocity or common friction needed to define the scenario. Native history, material and all DAT constraints remain identical within each pair. Save full body surface triangles and frame positions for independent penetration/intersection checks. Measure unused area budgets and actual publication error. Report geometric mesh subdivision separately from cloth refinement or physical shape changes; no blanket pass based on quietness or zero movement.

### Authorized mesh-quadrature repair (2026-11-03)

The user authorized correction of the allocation defects. Preserve the previous
prototype as a baseline. Experimental point traction is owned by a material
vertex and a connected coplanar rigid patch, not by a transient VT/EE row. At
refresh, project/transport that one history with the existing normal/friction
and first-outer decay rules; finish it once per physical sample using native
force recovery and penalty/episode updates. Do not average independently aged
feature histories. Candidate selection may choose an implementation row, but
must not select the history or constitutive coefficients. Non-point boundary
samples remain explicit until their coverage is geometrically represented.
Partial coverage must be measured by clipping physical surface patches and
integrating material shape functions, not inferred from candidate counts.
Changes in coverage and history identity must be evaluated separately. This is
an offline adapter; no GPU performance or production-readiness claim follows.

Geometric repair reference: integrate each cloth P1 basis function over its
intersection with a connected coplanar rigid patch, in material barycentric
coordinates (rest-area measure). Use nonnegative outward plane visibility, with no distance-band clipping of
area; overlapping facets on one body/cloth side
are assigned to the closest nonnegative plane distance. This defines a lumped
material-vertex/rigid-patch pressure sample. Evaluate its frozen normal/gap at the nearest point on the finite patch.
For vertices whose basis overlaps a boundary, clamp the projected point to the
actual patch polygon; do not extend the contact surface to an infinite plane.
Native eligibility is distance < ContactSettings.margin OR retained episode
>= EPISODE_THRESHOLD. Margin already is the total near-contact distance; radius
must not be added to it. Eligibility gates response and physical-sample history,
never repartitions the geometric area. Force-free curvature remains zero.
This nodal lumping is an approximation, particularly at real boundaries; it is
not exact continuum contact and must pass physical geometry and motion audits.
Native VT/EE remain collision/DAT constraints but no longer choose the force
sample or its area. The isolated `geometric_quadrature.py` adapter disables only the replaced shell-rigid response before native bulk
assembly (avoiding subtraction/cancellation of already assembled contact
stiffness), and adds the physical samples to the FP32 matrix/rhs, then invokes the original native PCG10/RF. No bulk solve, extra
iteration, stiffness tuning, or new damping. Local inverse blocks remain the
existing PCG preconditioner. Missing BSR support must fail explicitly.
Force evaluation uses the existing FP32 response probe, and force recovery is
F-H*Jdx plus the same Coulomb projection. Own sample history uses the native
penalty-growth and episode-decay laws; its identity and geometric support
replace feature-row identity. This changes contact discretization, so full
trajectory effects cannot be attributed to area weights alone.

For clarity, the final reference discretization is:

- For cloth triangle T and physical patch p, D(T,p) is the material-barycentric
  part whose orthogonal projection lies on p, on its outward-visible side.
  Competing patches of one body/cloth side partition overlapping domains by
  nearest nonnegative plane distance. There is no near-distance clipping of
  this area. A(i,p) = sum over incident T of integral over D(T,p) of N_i dA_rest.
- The force sample is the cloth vertex i and its closest point on the *finite*
  patch p. Native near-distance / episode eligibility controls whether this
  sample participates. It does not redistribute A(i,p) to other samples.
- Let a=A/reference_area, f and H be the unweighted native FP32 AL response,
  and J the frozen soft/6D-body relative-motion Jacobian. Assembly adds
  J^T(aH)J and J^T(af) to the native bulk/other-contact operator and rhs.
  The same PCG10/RF computes dx. Recovery is
  lambda_new = project_Coulomb(af - aH J dx) / a for participating samples.
  Native offset, penalty growth, warmstart transport and episode decay are
  retained. The physical sample index, rather than a candidate feature slot,
  owns lambda, kn and episode.
- Areas and closest-point charts are frozen within each outer. This is a
  lumped contact discretization, not a claim of exact continuum integration of
  a nonlinear pressure field. The tested reference supports triangular cloth
  with 6D mesh rigid bodies. It does not establish general production support.

Final validation uses six 200-frame trajectories with one source-hash set.
The field and ownership defects are corrected in this experiment, but dynamic
trajectories remain sensitive to subdivision. No production adoption, GPU
performance result, or elimination-of-all-vibration claim is justified.
### Reference matrix publication control (2026-11-03)

The geometric allocator's reference BSR publisher symmetrizes its FP32 input,
orders block entries and reconstructs local inverse blocks. This is not a
bitwise-identical native assembly path, even when its represented matrix is
verified. A matched control keeps the immutable old allocator/history and
uses this publisher alone. Full-trajectory differences must be reported with
that control, not attributed solely to the allocation repair. Frozen-input
coverage and history tests are the direct evidence for the repaired defects.


### Authorized fixed material quadrature experiment (2026-11-03)

User approved testing near-static material samples. Keep cloth vertices and their
lumped rest areas fixed. Each convex rigid body has one closest-surface contact
sample per cloth vertex, with persistent pressure history keyed by vertex/body;
mesh facets locate geometry, never allocate area or create extra force samples.
Test existing tilted, faceted curved and narrow-support closed convex bodies,
original and subdivided meshes, 200 frames, 10 ms, 5 outer / PCG10 / RF / existing
no-linesearch baseline and reference area25e-6 m2. This is not a nonconvex or
soft-soft contact generalization. Assert convex-body scope instead of silently
using one closest surface for multiple opposing branches.

Weights A_i=sum(rest triangle area/3) remain constant; response eligibility still
uses native distance/episode rules. Finite-surface closest position and normal
update each outer, pressure transport/penalty/offset/force recovery stay native.
All shell/rigid force samples are replaced by these point samples, including
boundary EE force rows; all native DAT geometric constraints remain. Consequently
edge reaction adequacy must be evaluated, not inferred from nonpenetration.
No polygon coverage clipping, candidate-count redistribution or dynamic area
weights are allowed. Model-load planar boundary construction may be precomputed;
outer queries use finite boundary geometry. Reuse the same experimental BSR
publisher as geometric quadrature for a matched allocation comparison. This does
not demonstrate production speed or eliminate its existing publication confound.
Independent frozen-input comparison must measure subdivision invariance of
weights, closest points, normals and native response with identical histories.


### Static material quadrature versus standalone FBA (2026-11-03)

User accepts the remaining static-quadrature motion and authorizes comparison
with standalone FBA. Use the same three convex mesh scenarios and exact original/
subdivided facets, body mass/inertia/pose, cloth topology/mass/Lame constants and
physical bending modulus. Match10ms,200frames,5outer; Vertex PCG10 versus FBA
CR10 with its bulk inverse are explicitly not equal work. FBA remains original
FB/contact logic and its Neo-Hookean PD local solve, physical isometric bending,
face contacts/self contacts on, no extra damping/warmstart modification. The
material constitutive/discretization difference must be reported, not described
as an identical equation. An additional existing non-PD material adapter may be
used as a separately labelled control, preserving native FB and bulk solve.
Use actual triangle meshes, not analytic boxes for the slope/curved geometry.
Validate initial surface coordinates and inertia and audit saved-frame physical
intersections, not contact-radius overlap. Late motion metrics must be identical
to the static experiment; retain impact separately. No outcome-dependent tuning.

The comparison also permits an explicitly labeled exact-box representation control: replace rectangular collision meshes with FBA box primitives of identical extents, mass and inertia. Tilted/curved supports remain meshes. This changes collision representation only, and must not silently replace the identical-mesh baseline.

### Native VT/EE area allocation repair (2026-11-03)
Status: isolated experiment; no production adoption. User requests repairing the
weights while preserving native VT/EE support and invariance to rigid surface
retriangulation. The former cloth-vertex-only replacement is not this experiment;
its negative evidence remains in the task record.

Workflow:
1. Precompute cloth lumped rest areas and rigid coplanar-patch feature topology.
2. Refresh native contacts unchanged. Classify their physical feature measure and
   distribute the available cloth area among the existing loaded rows.
3. Scale the existing row force, tangent and response coefficients uniformly.
4. Run original assembly, PCG/RF, line search, recovery, native history and DAT.
5. Audit unchanged identities/geometry/history and response-unit consistency.
No new force samples, closest-surface queries, separate history owner, matrix
publisher, solver, initialization choice or AOT variant. Native area partition is
disabled to avoid applying two area laws. Fully soft, rigid and plane rows keep
baseline scaling. Reference area remains 25e-6 m² without outcome-based tuning.

#### Area ownership
Precompute A_i=sum(incident cloth rest triangle areas/3). For each cloth vertex,
opposing body and cloth-side group, use native absolute soft barycentric weights
b_ie. The side is determined against that vertex's incident cloth face at anchor.
A row with exactly one soft corner is nodal; others are feature rows. Only raw
force-active rows participate: separated zero-response candidates do not consume
area and remain eligible on every later native refresh.

Let d_i=sum_feature b_ie + 1_{a nodal row exists}. Allocate each feature row
A_e=min_{i in support(e)} A_i/d_i. Accumulate L_i=sum_feature b_ie A_e.
Each of the n_i nodal rows receives (A_i-L_i)/n_i. Repeating a nodal row shares
one existing nodal allocation; its count must not change feature-row areas.
Thus no vertex overspends A_i; covered vertices spend exactly A_i. Without nodal
coverage, keep feature rows with positive area and report unspent area, rather than
inventing another sample or transferring area to a different vertex.

Areas and topology are static. The local reductions that share area among current
contacts are dynamic. This is not a claim of fully static final row weights.

#### Physical feature measure
Precompute connected coplanar face patches, their internal edges/interior vertices
and a representative triangle. Artificial internal edges and interior vertices
have no independent lower-dimensional surface measure: mixed rows with multiple
soft corners on those features receive zero area. True creases/boundaries/corners
and their VT/EE contacts are retained.

A nodal row on an artificial feature remains valid when its point-to-feature vector
is normal to the physical coplanar patch. Otherwise it duplicates a closer point-to-
face contact with a tilted normal and receives zero area. Check perpendicularity
against the current affine plane, with coordinate-roundoff allowance
8*eps32*max(abs(row coordinates)). This is not a physical penetration tolerance.
Points exactly above a seam remain eligible, including canonicalized VT rows.
All zero-area rows and collision/DAT constraints remain present. Their force and
tangent are zero and their recovered pressure is defined as zero. No wholesale
removal of VT/EE classes. Coplanarity is preserved by nonsingular affine maps.

#### Response units
Use a_e=A_e/A_ref to multiply native F,H and response coefficients once before
assembly. Histories remain in original pressure-equivalent units. Native recovery
returns weighted force; divide by a_e before native history update (zero when
area is zero). For native line-search contact work, temporarily scale force,
penalty and damping by a_e, then restore their exact original bytes. Gap, offset,
radius, normal, friction and episode do not change.

#### Required verification
- Unity-weight full Franka control equals original native trajectory.
- Native VT in both orientations, EE, canonical point rows and soft-only rows;
  exact identity/history preservation, F/H scaling and recovery-unit conversion.
- Duplicate nodal rows cannot alter the feature area; no nodal area overspend.
- Same frozen physical geometry/constant pressure: original, flipped and refined
  flat faces; rotated cloth, tilted support, identical faceted curved support,
  and boundary contact. Compare full nodal force and full 3N normal Gram matrix,
  not merely total force or vertical components. Candidate rows carry zero test
  pressure if their native response is zero. Report absolute differences.
- Derive the FP32 normal uncertainty from coordinate error divided by measured
  separation; bound force and Gram perturbations with those uncertainties. This
  separates representational roundoff from area-distribution changes. It is not
  a trajectory-acceptance tolerance.
- Run all three flat triangulations and original/split tilted, curved and boundary
  cases for 200 frames at 10ms, 5 outer × PCG10, RF, line search OFF (baseline).
- Full Franka 1260 frames at 1/120s, 5 outer × PCG10, RF, ABD, joint DAT8,
  target initial and line search ON; verify both cloth lifts and provide video.

Limits: constant-pressure agreement does not prove invariance for independently
changed per-row multipliers, arbitrary mesh coarsening, geometry changes, or entire
finite-iteration nonlinear trajectories. Retain these distinctions in reports.
No production performance claim is based on the diagnostic Python adapter.

### Diagnostic controls for rejected dynamic result (2026-11-03)
Observe all five outers over the200-frame curved/edge cases using the same source,
AOT,initialization and controls. Gather native raw response, area, identity and
geometry without changing the production chain. Decompose common-row nodal force
changes exactly into old-area times raw-response/interpolation change and current
raw response times area change; account separately for row birth/death. Confirm
that instrumentation reproduces the saved trajectory before causal claims.
Existing unity-weight and line-search on/off options may be used as isolated
controls with the same budget; neither is automatically a proposed production fix.
If a dominant contribution is observed, use a narrowly scoped same-input fork or
full-trajectory intervention to test that hypothesis. Preserve failure evidence.

For diagnosis only, independently test (1) including all detected rows rather than
only force-active rows in area budgeting, and (2) disabling the artificial-feature
force filter while retaining area budgeting. Keep native rows, material, time step,
solver budget and history rules unchanged. These interventions do not constitute
accepted replacements or prove triangulation invariance.

### Same-input allocation comparison
Diagnostic only: capture anchor, trial, old positions and native contact rows at
multiple outers on the existing curved and edge trajectories. Evaluate old fixed
material-point samples and current VT/EE allocation at the identical coordinates.
Use an explicitly common constitutive state (zero multiplier, common native initial
penalty, episode one, matching radius/friction/damping/offset construction) to isolate
sampling/weighting; never claim independently evolved row histories are identical.
Additionally retain the actual native force/tangent as a separately labelled reference.
Compare full cloth force and contact matrix with rigid motion held fixed, local
3x3 diagonal blocks, off-diagonal coupling, supported vertices and contact measure.
Keep old sampling's missing VT/EE coverage visible. Do not change production paths.

### Point-baseline feature add-back diagnosis
Keep the existing StaticQuadrature lifecycle, histories, native PCG10, RF, DAT,
5 outer, dt10ms and line search OFF. Add canonical physical rows separately:
EE=(2 soft,2 rigid nonzero corners), reverse VT=(3 soft,1 rigid), boundary VE=
(2 soft,1 rigid), and all three. Do not infer the originating query type from a
canonicalized boundary row. Keep native geometry/detection/DAT in every arm.
Only force-active, non-artificial coplanar features receive added area. For each
soft vertex/body, reserve its fixed rest area A_i: participation p_i=sum |w_ei|;
each added row gets min_i A_i/(1+p_i). Deduct sum_e |w_ei|A_e from the existing
point sample, maintaining nonnegative point area and exact total budget. Apply
identical scaling to force and tangent; divide recovered forces by their own
area before their original history update. No independent stiffness tuning.
This is a diagnostic add-back to the old representation, not the current complete
VT/EE representation. Reproduce the point baseline and report this limitation.
A diagnostic-only fixed-point-area control may retain the original point weights
while adding identically computed feature weights. This deliberately exceeds the
original area budget and must be labelled as such. Its purpose is to separate
added-feature response from the simultaneous reduction of original nodal support;
it is not a proposed physical allocation or a production fix.

#### Duplicate-point diagnostic control
In response to the user's duplicate-contact objection, repeat each original point
sample twice at identical geometry, with independent but identically initialized
history. Compare equally split original weights against unchanged per-copy weights
(the latter deliberately doubles the original area). Preserve original response,
recovery, native PCG10, RF, DAT and LSoff. Compare all200-frame trajectories and
check duplicate histories/responses remain identical. No production adoption.

### Native-baseline stiffness/history diagnosis (2026-11-03)
For the updated user goal, baseline is original native contact handling with no experimental weights or sampling replacement. Test sandwich before Franka. Capture each outer's actual row identities, barycentric weights, normals, force, tangent, penalty and recovered history without modifying them. Compare assembled local stiffness, per-row penalty growth and jumps in history representation. Offline same-input evaluations may separate row multiplicity, penalty history and multiplier history; they are diagnostics, not substituted simulation results. Every intervention uses identical saved physical inputs and solver settings and independent output directories. Keep original VT/EE coverage in proposed methods. Accept sandwich only on the specified visual outcome across scenes, then validate full Franka double fold.

### Controlled stiffness-budget intervention (2026-11-03)
Diagnostic experiment only. Retain every native VT/EE row, geometry, DAT constraint, multiplier/penalty history, material and solver schedule. Use the same fixed soft rest-area A_i and reference area25e-6 as the previous area experiment, but remove its active-force-dependent allocation and privileged point-row reservation. For each soft-vertex/opposing-body/cloth-side group, sum |w_ei| over every retained geometric row, including zero-force rows. Set a_e=min_i (A_i/reference)/sum_e |w_ei|. Apply a_e consistently to native force/tangent and undo it in recovered history units. No feature filter and no zeroing VT/EE rows. Hence sum_e a_e |w_ei| <= A_i/reference and sum_e a_e w_ei^2 <= A_i/reference for |w_ei|<=1. This bounds the assembled diagonal contribution per group without changing per-row penalty parameters. It is dynamic normalization of a static area budget, not a static contact set or an established triangulation-invariant solution. Compare to original native contact from identical saved models; history remains unchanged in this intervention. No production adoption or acceptance inferred from a scalar metric.

History-force causal control: diagnostic-only zeroing of the transported multiplier immediately after native geometry/history refresh, followed by re-evaluating the same native contact response at the unchanged trial and penalty. Keep geometry, offset, penalty-growth rule, numeric publication and solver settings. Compare native, uniform-budget, zero-multiplier, and uniform-budget+zero-multiplier on the identical saved model. This disables friction memory and is not an admissible final solution; report loss of support/penetration alongside vibration. No substitution into production.

Read-only redundant-history oracle: at a saved native outer endpoint, seek a different multiplier representation minimizing row-force norm while preserving the full nodal force vector on soft AND rigid proxy vertices and satisfying every original Coulomb cone. Use an offline alternating-projection reference; report feasibility residuals. This is not a proposed runtime solver. Only a feasible force-preserving alternative may support the claim that different historical representations of the same physical forces evolve differently after a native refresh. Unconstrained least squares alone is insufficient because it can violate the cones. Track source slot AND unchanged geometric carrier, excluding freed/reused slots, rather than matching canonical key alone.

Force-preserving history trajectory control: after native dual recovery and before DAT, redistribute only currently nonzero row multipliers by an offline minimum-norm SOCP. Keep every zero row exactly zero, preserve full forces at all soft and rigid proxy vertices, enforce each Coulomb cone, keep penalty/normal/episode/geometry untouched. Write back FP32 forces only after checking equality and cone residuals. This changes only the redundant representation of force history, not the current primal, assembled system, or physical nodal forces; it is a diagnostic for the next-refresh dependence, not a production proposal or an allowed acceptance shortcut. Compare full sandwich trajectories to the original-native baseline with the same model/settings and independent outputs. Record FP32 writeback residuals and fail the experiment rather than silently fall back if the reference solve fails.

Offline SOCP reference cleanup (2026-11-03): project its returned floating-point force onto each original Coulomb cone before testing the already-required force-equality and cone residuals. Keep the existing 1e-6 N full-nodal L2 and 1e-9 N cone checks, and 2e-6 N FP32 writeback check unchanged. Record the unprojected cone violation, projection displacement and post-projection nodal residual. This removes solver residual, not physical contact coverage or a test gate; reject the result if the projection fails the original equality check. The reference remains an offline diagnostic, never a production fallback.

If the interpolation matrix has full row rank, full nodal-force preservation uniquely fixes all nonzero row histories. The redistribution diagnostic must leave that endpoint untouched rather than invoke a redundant constrained optimization. Record `UnchangedFullRowRank`, the original cone-roundoff residual, and zero modification. This is an analytically determined identity operation, not fallback after a failed solve; do not classify the unchanged native force as an exactly cone-feasible reference when its native rounding residual exceeds the reference cone gate.

Reference solve conditioning: select independent nodal equality rows with rank-revealing QR, retaining sparse interpolation and Coulomb blocks. Before this offline solve, cone-project the FP32 native history to provide a cone-feasible equality target, recording its nodal correction. Solve the original minimum row-force norm objective subject to these equalities and cones, using one CPU solver thread. Final force-preservation checks use ALL nodes and compare against the ORIGINAL native force (not the projected origin), with all existing bounds unchanged. A projection too large to satisfy those checks rejects the diagnostic. This is a finite-precision offline reference technique, not a proposed physical force update. Do not use dense nullspace elimination for the trajectory oracle.

### Area-weighted physical history control (2026-11-03)
Diagnostic experiment, not production adoption. Use the positive all-geometric-row uniform budget above, keep native VT/EE geometry and DAT, and track the prior area weight per native slot AND unchanged carrier. After native geometry/history transport, convert the retained pressure-equivalent multiplier by a_previous/a_current. This preserves the transported physical row force a*lambda under a change of quadrature weight. Do not rescale the pressure-equivalent penalty, normal, offset, episode or old position. New/reused carriers have native zero history and do not inherit a different carrier's weight.
Reevaluate the ORIGINAL native response at the same trial and corrected multiplier, scale F/H once by a_current, and rebuild the native force-active numeric slot list BEFORE native assembly refresh. Otherwise newly positive response could be omitted. Use the existing inverse-area conversion on dual recovery. No geometry filtering, new samples, force clipping beyond the original response, or change to solver iteration settings.
Required controls: original native; unchanged uniform weighting; uniform weighting with the identical reevaluation/republication schedule but no multiplier rescaling; physical-history conversion. Verify frozen response agreement for the no-conversion control, exact active-list membership, and a_current*lambda_after approximately a_previous*lambda_before with measured FP32 error. Compare all full trajectories on the identical saved model. Analytic-plane history remains native and is outside this mesh-row intervention.

### Material-node history representation control (2026-11-03)
Isolated diagnostic, not production adoption or an exact force-preserving operation. Retain all VT/EE geometry, current response, current primal solve and DAT. After native dual recovery, interpolate the currently nonzero history through a mass-lumped nodal pressure representation, grouped by soft vertex/opposing body/cloth side. For nonnegative soft barycentrics B and current positive row areas W, form D=diag(B^T W 1), p=D^-1 B^T W lambda_soft and lambda'_soft=B p; restore each row's orientation and apply the existing native Coulomb projection. Leave zero histories zero and all penalty/normal/episode/geometry unchanged. No temporal damping parameter or new sample is introduced.
This spatial approximation preserves the resultant per opposing body before cone projection, but generally changes nodal force distribution and moment; a row can span different vertex-side groups on a bent cloth, so those individual side sums are not conserved; quantify those changes, including the extra cone-projection change. Do NOT describe it as preserving full physical nodal forces, unlike the separate SOCP control. Compare original native, original native with this history representation, all-row area budget, and area budget with the same history representation, twice each under identical saved inputs and settings. A lower vibration metric alone is insufficient: required support/coverage and full-scene validation remain necessary. Production adoption requires user approval.

### Native conditional-offset response control (2026-11-03)
Diagnostic only; retain the previously approved production offset. On the current saved native sandwich model, compare native, identical native response reevaluation/republication, and a continuous effective depth d-offset on BOTH sides of d=0. The native rule uses d when d<0 and d-offset otherwise. Change only response force/tangent evaluation at the same current trial; retain geometry, offset storage, original history transport, endpoint penalty-growth maintenance, frozen linear force recovery, PCG/RF/DAT and settings. Rebuild active numeric membership before assembly for both reevaluation arms. No area adapter is applied (unit scales). Since endpoint penalty growth remains native, this is specifically a response-discontinuity control, not a new complete contact formulation. Compare two repetitions per arm and validate frozen response against an independent CPU formula. No production adoption.

### Contact-interpolation variance control (2026-11-03)
Diagnostic only. After native assembly, add to the soft-soft primal matrix the positive-semidefinite interpolation variance of each active mixed row: for nonnegative soft barycentrics b summing to1 and actual row tangent H, add L_ij=-b_i*b_j*H for i!=j and L_ii=b_i*(1-b_i)*H. Implement equivalently as pair springs b_i*b_j*H between soft corners. Retain the original soft-rigid and rigid-rigid terms, RHS, response, frozen force recovery, history and DAT. Refresh only the existing diagonal preconditioner for the modified matrix. No additional PCG or outer iterations and no new scalar tuning parameter.
This is a proximal/variable-metric linear-step control: the added term acts on the current increment, vanishes at a fixed point, and is NOT the original exact KKT Hessian or an equivalent linear solver. It can introduce finite-budget numerical damping/locking; lower vibration alone is not acceptance. Native VT/EE coverage and actual forces remain. Test native and all-row-budget arms with and without L, from identical inputs twice. Independently reconstruct the matrix increment, check unchanged RHS, PSD and constant-displacement nullspace, and fail if any required sparse block is absent. No production adoption.

### Convex solid normal-cone diagnostic (2026-11-03)
On the saved sandwich meshes only, first verify every rigid body is a closed convex solid. Retain native VT/EE detection, geometry, DAT, and native history management. For each mixed contact row, use its rigid-side interpolation point p and force normal oriented toward the soft side. An outward normal at a convex body's boundary must satisfy n dot (v-p)<=0 for every vertex v of that body. Mask only the response F/H of rows that clearly violate this support condition; keep their geometry and DAT constraints. Use zero recovered force for masked rows through the existing scale/recovery adapter. No area redistribution in this diagnostic. This is a geometry-admissibility intervention, not a claim that all EE/VT rows are invalid or that convex-only logic is sufficient for Franka's meshes.
The FP32 comparison uses a coordinate/normal-normalization error allowance: 32*eps32*max_abs_coordinate*(1+max_abs_support_extent/max(relative_point_distance,tiny)). Record support violation and allowance, and independently recompute the support test in FP64 on saved inputs. No user-facing physical gap threshold is introduced or tuned. Do not reject uncertain near-boundary directions as robust violations in the analysis. Compare native and masked arms twice at identical model/settings. A positive outcome requires a local-feature formulation for nonconvex bodies and full VT/EE coverage validation before production adoption.

Factorial extension of the convex normal-cone diagnostic: native, all-row area budget, normal-cone response mask, and normal-cone mask plus the same area budget computed over retained geometric rows only. In the combined arm sum absolute barycentric participation of every geometrically admissible row (including zero-force rows), then assign the existing minimum nodal rest-area budget. Do not count masked rows in the denominator, do not add point samples, and do not change any force/penalty/history rule. This separates normal admissibility from duplicate quadrature measure; both standalone controls remain required.

### Fixed-order area accumulation diagnostic (2026-11-03)
Read-only trace first, then a numerical-order intervention only: retain the exact all-row area formula and grouping, but sum absolute barycentric contributions in canonical native contact-key order with FP32 arithmetic. Replace the experimental atomic Totals only, then run the unchanged GPU normalization/scaling/recovery. This does not change area allocation, geometry, active rows, history or solver settings. CPU copies are a diagnostic implementation, not a performance proposal. Require identical keyed pre-weight inputs to yield identical totals/scales. If trajectories still diverge, inspect assembled matrices and primal outputs rather than claiming deterministic physics. Native baseline remains untouched; no production adoption.

### Single observed rounding perturbation (2026-11-03)
Starting from the same saved model and canonical FP32 area accumulation, use the two measured scale arrays from the first atomic-repeat divergence (frame3 outer1) as the ONLY differing intervention in two trajectories. Assert keyed pre-weight geometry/response/history equality to the saved trace before substitution. Subsequent outer iterations use canonical accumulation in both arms. No extra multiplier reset, threshold, change of solver budget or geometry. Measure propagation into history, contact-set changes and motion. This is a finite-budget sensitivity diagnostic, not a physical vibration solution or a requirement of bitwise physical invariance.

### Frozen angular EE measure control (2026-11-03)
Isolated diagnostic, NOT a full IPC potential. Use the IPC Toolkit angular function m=t(2-t) for t<1, otherwise1, t=|e1×e2|²/(1e-3|e1_rest|²|e2_rest|²), with its published1e-3 constant unchanged. Apply only to actual canonical interior edge-edge contacts (two nonzero weights on each side); vertex/edge and vertex/face rows stay present and unmodified by this angle function. Keep all detection and DAT constraints. Freeze this geometric measure per outer in the same way existing experimental area weights are frozen, scale both F and H, and use the existing inverse unit conversion on force recovery. This omits the derivatives of m required by a true IPC energy, so it must NOT be called the IPC algorithm, an equivalent KKT, or a production fix. Its purpose is to isolate near-parallel EE contributions.
Compare native, fixed-order all-row area, native plus angular measure, and area plus angular measure. In the combined method include m*abs(barycentric) in the deterministic FP32 budget denominators and multiply final scale by m; this avoids retaining suppressed rows in the budget. No force-dependent filtering or new tuning. Same model/solver/initial condition twice per arm. Check frozen function against the official formula, verify unchanged VT/EE IDs/history and F/H scaling, and report full200-frame results. All runtime arithmetic FP32; offline oracle may useFP64. A good motion result would still require a mathematically complete contact formulation and coverage verification before acceptance.
Source: https://raw.githubusercontent.com/ipc-sim/ipc-toolkit/main/src/ipc/distance/edge_edge_mollifier.hpp (function and rest threshold inspected2026-11-03).

### Inertial contact-stiffness budget control (2026-11-03)
Diagnostic only. Retain all native contact geometry, normals, multipliers, offset, episodes, DAT and original linear force recovery. Replace the per-row penalty, before force reevaluation, by a parameter-free soft inertial budget. For each native row e define beta_e=sum_soft |b_ei|; accumulate t_i=sum_e beta_e |b_ei| in canonical FP32 order over all retained geometric rows, not only active force rows. Set k_e=min_{soft i in e} m_i/(dt² t_i). Rows without soft corners keep native k. Do not scale F/H or multiply/divide stored multipliers by a quadrature weight. Rebuild native numeric membership through the existing unchanged response republication path.
For the soft block with fixed rigid displacement, Cauchy-Schwarz gives sum_e k_e ||sum_soft b_ei dx_i||² <=sum_i(m_i/dt²)||dx_i||². This bounds the assembled contact tangent independently of duplicate-row count (for the existing active frictional kI tangent and zero contact damping). It does not bound the full coupled rigid-soft matrix and is not a proof of convergence or physical accuracy. Stored native penalty growth is deliberately replaced at the next outer by this budget; physical multiplier history is retained. This changes augmented-Lagrangian iteration scaling, not a runtime preconditioner or added damping. It may converge too slowly under5x10 and cause DAT locking; therefore measure body motion and contact support, and do not accept quietness alone. Compare native, unchanged native response republication, and inertial-budget response, twice with identical model/settings. FP32 simulation and budget arithmetic only; no parameter sweep.
