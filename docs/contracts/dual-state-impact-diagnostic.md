# 双状态撞击诊断

用户2026-10-04授权“查”，不是生产算法变更。保留trial独立演化、DAT仅推进anchor、提交anchor，禁止DAT覆写trial或改AL求值位置。该独立文档只约束诊断隔离，不属于生产求解路径。

1. 从当前保存模型与参数重放到目标物理帧，核对入口和出口位置/刚体姿态逐位匹配原轨迹。主路径原AL、DAT和RF次数不变。
2. 在每outer接触刷新、PCG初始化/seed/最终方向、AL前后及DAT接受边界采样。接触力用当前slots的完整几何和状态独立FP64求值，分法向/切向、上下箱/自接触；验证初始化GPU物理响应及AL前后公式。不得把PCG action覆盖后的Response前三通道当物理力。
3. 固定相同几何和lambda/k，仅分别在trial与anchor坐标计算力，标注为诊断求值，不在anchor更新乘子，不使anchor参与主求解。比较有历史响应与零lambda响应只表示冻结非线性力差，不假设线性可加。
4. RF seed验证x=e(e^T f)/(e^T A e)、r=f-Ax，记录当前rhs投影、seed和最终方向，不把历史当外力或旧残差直接累加。
5. 为区分最新AL增量和RF，仅在完整snapshot内执行单轮反事实：在下一次原生geometry refresh前分别恢复上一轮mesh multiplier、mesh stiffness、plane state或清零RF history；其他状态及当前trial/anchor/物理prior不变。沿原生refresh/local/AL/DAT执行一轮并观察，随后完整恢复。零history仍执行原5次action预算（首个recycle为零，实际4次普通PCG），必须标注，不能冒充5次普通PCG。不推广为新算法，不进行anchor替代trial的AL更新。
6. 主路径与隔离控制分支核对一致，记录每个分支改变了什么及实际接受位移/形变。只有单轮因果证据不得外推整段抓取/全部撞击已修复。不测诊断读回性能，不作生产timing结论。

7. 用户追问增加outer为何未消除过冲时，可在同一目标帧入口仅延长该帧的outer预算。此前各帧仍采用原预算；不重新预测、不增加物理子步、不重置RF或AL。保存原20轮末checkpoint并验证与原轨迹逐位一致，再记录40/80/160轮状态及逐轮残差/位移/接触变化。这是同一迭代序列的前缀比较，不是多个不同入口的全程运行；不得把有限轮观测称为数学不收敛证明。
