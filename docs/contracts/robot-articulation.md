# 机器人关节与驱动

2026-10-02用户授权实现，明确不加关节限位。此组件扩展已有多刚体；没有joint的模型不新增执行阶段。支持固定/浮动基座、固定/旋转/移动/球关节，以及旋转/移动关节的位置、速度与effort驱动。不是逆运动学或轨迹规划器。

## 生命周期

1. 模型提供两个端点owner、质心局部关节框架、关节类型、约束参数和驱动初值。parent=-1表示世界；child必须是body。静态/运动学端点不增加未知量，规定运动仍进入约束。
2. 物理步从已提交状态保存关节坐标prior，对约束乘子仅执行一次显式warmstart缩放。驱动目标由调用者设置，捕获后仍可修改。
3. 每个outer在trial计算关节残差、Jacobian、驱动力和正半定切线，贡献到原body块预条件及统一PCG/RF系统。inner冻结这些量，保留父子交叉块，不先求关节再解接触。软体、自由刚体和有关节刚体的状态更新在同次发射中并行执行。
4. trial更新后，在该trial更新等式约束AL乘子一次，然后由既有DAT推进anchor。DAT不更改trial，关节不在DAT后另做投影。
5. 提交anchor后导出已接受的关节坐标/速度和约束误差；连续旋转坐标按物理步prior展开。重置重新安装，所有可变关节状态纳入graph快照。

采用最大坐标的AL关节，不声称有限预算下等式精确满足。必须分别检查trial和anchor的平移/轴线/朝向误差；DAT截断造成的额外误差也计入场景验收，不能只报告trial收敛。无隐式关节恢复、约束硬投影、预算扩展或软体路径回退。异常遵守原world失败策略。

## 数据和接口所有权

JointModel拥有parent/child、kind、parent/child局部position/quaternion（关节z轴为自由轴）、length_scale、stiffness、warmstart、drive目标与系数、collide_connected。模型保存全部输入并按物理单位转换。joint拓扑决定分组兼容性，实例参数与状态独立。允许多个机器人及独立body共享场景。

JointState拥有乘子、物理步prior坐标、已提交坐标/速度、当前响应、两端装配块及诊断。World提供set_joint_control和joint_snapshot；控制只对旋转/移动关节开放，明确拒绝给fixed/ball标量控制。effort可与位置/速度驱动叠加；无力矩饱和、无关节限位。角度rad、速度rad/s；移动坐标用model长度单位。系数单位见数学文档。

相邻碰撞默认由关节collide_connected=False排除该body对；非邻接连杆仍正常自碰撞。world-parent不生成过滤。过滤在原search/contact/DAT共同pair归属入口生效，不添加另一套搜索器。

## 求解数据路径

每个outer在关节block内计算一次Jacobian与权重，shared内复用后直接生成两端6维RHS、对称对角块和父子交叉块。Jacobian/权重不写全局缓存，不另行发射关节贡献kernel。body按固定邻接顺序把这些块与惯性、接触共同装入BSR；PCG只消费完整BSR，不再计算关节拉回。接触/惯性/关节共享同一6x6块预条件和PCG/RF标量。生产内无主机回读、numpy求解或按机器人Python循环。

## URDF输入

加载常见tree URDF的link质量/惯量、碰撞几何与局部变换，fixed/revolute/continuous/prismatic关节；floating base由入口参数指定。URDF长度m、惯量kg m²，加载后可整体转cm。使用collision而非visual网格求接触。固定link先做刚性合并与平行轴惯量合并，不引入多余fixed未知量；程序接口仍支持fixed约束。无几何的固定world根可映射为世界，每个动态合并组需显式提供有效质量/惯量；允许没有collision几何，仍参与惯性、关节与驱动，表面数组为空，不创建替代碰撞点或虚假三角形。场景可以仅包含这种刚体而没有几何顶点。静态合并组无惯量时使用不进入未知方程的正定存储占位值。URDF limit按照用户要求不作为限制执行；不将其effort/velocity字段当隐含饱和。mimic/transmission等未实现扩展须拒绝而不是静默删除。关节驱动由调用者显式设置。资源路径必须解析到实际文件，package路径由明确映射给出，缺失即报错。

## 验收

独立差分检查约束Jacobian及驱动力梯度，显式矩阵核对GPU RHS、对角块、Ap、对称性和父子交叉项。检查静态/运动学端点、自由轴、作用反作用、米/厘米和连续转角。验证关节链重力/驱动、带接触的双指夹持、固定及浮动base、多world独立性、graph/reset逐位重放。无joint旧路径必须不增加dispatch并通过回归。记录误差与预算；关节碰撞场景失败不得以无碰撞自由运动测试替代。

## 设备控制（2026-10-15）

已保存的逐帧关节参考可直接作为设备输入：第 f 帧读取第 f 行目标，用同一帧时长计算相邻行有限差分速度，重力前馈仍从当前已提交姿态计算。准备时验证整表有限性；每帧只读取相邻两行，不重新插值或扫描整表。超出参考行数显式失败。此接口用于全场景基线重放，不在运行中导出状态做 CPU 控制，不将保存的刚体/布轨迹覆写到物理状态。

初始关节坐标及 body-joint incidence 在 GPU 从输入框架和姿态生成，保留原 FP64 初态计算与 joint/side 次序；CPU 仅加载输入与分配存储。刚体初始旋转速率在 GPU 从角速度和输入四元数生成，沿用原计算精度，不在模型准备中下载物理表。

HPC 控制使用设备步计数和用户输入的关节关键帧，按既有 smoothstep 轨迹计算目标及一步有限差分目标速度。当前状态相关的树重力前馈在 GPU 读取已提交刚体姿态，按原子树遍历次序求和，直接写既有关节控制存储；不在每帧导出姿态后计算并重新上传。关键帧、初始关节增益和质量为用户输入；GPU 准备关节后代次序。前馈是应用控制，不修改物理重力、关节 AL、驱动能量或接触。控制在每个物理帧的推进前执行，子步预算保持原义。无有效树或非法关键帧显式失败，不引入姿态反馈替身或默认控制器。

## 设备运动学轨迹

输入预先给定的标量关节参考序列；按物理步在相邻参考之间线性插值，GPU 按已验证
父先于子的树顺序完成 FK，写现有 BodyTarget 与 JointControl。固定关节不消耗参考
列。根位姿保持输入值，子体使用原 parent frame × axis rotation × inverse child frame，
prismatic 沿 parent frame 的 z 轴平移。图内无 Python FK、参考回读或逐关节主机写入。

刚体状态声明与更新辅助函数由既有刚体生命周期组件统一拥有；只传递消费者使用的
字段。删除主机端无效转发及不可达完成分支不改变设备阶段、同步和物理状态顺序。

`load_urdf(..., self_collision=False)` disables pairs within that robot instance;
contact with soft bodies and external objects remains enabled. The resulting
model carries explicit excluded body pairs through cloning and save/load. This
uses the same exclusion mechanism as non-colliding connected joints.

`ContactSettings.rigid_dat=False` disables DAT acceptance constraints involving
any rigid body, including rigid/plane constraints. Soft/soft and soft/plane DAT
remain active. Detection, normal/friction response and joints are unchanged.
This setting deliberately relinquishes continuous nonpenetration for interactions
involving a rigid body; it does not claim that a soft endpoint remains certified
against an untruncated rigid endpoint. Default is enabled.

## G1 无碰撞对照条件

同URDF不等于已验证的同动力学输入。参考端保留原始固定link，逐固定连接组
独立汇总质量、质心和完整惯量，与加载结果比较；初速应在同一个合并质心处
用Jacobian求得。输入不等价须在计时前拒绝，不以质量相等替代完整核验。
GPU Euler实现作为性能对照；高速精度另用细分RK4参考，并核对步长细化误差。

G1基准默认1ms、20 outer×10 PCG、关节罚刚度1e7、warmstart=0.95。
罚刚度是本基准的显式数值设置，不是物理材料参数；命令行保留1e5等值的复现能力。
不修改通用JointModel默认值，不据此宣称任意机器人或步长下AL稳定。
分别报告关节连接残差与相对参考的运动误差，前者小不代表后者已合格。

### 多世界轨迹

独立轨迹按世界顺序绑定各自的目标和预载，使用同一物理帧计数。闭环控制只读取本世界的观测。各世界均准备好下一段后共同推进，帧末独立记录状态。

接触观测只回读所需的物理状态和参数区间，不传输搜索暂存区。保持原有接触标识、排序和力单位。
