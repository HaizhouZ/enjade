# 最大坐标关节与驱动

用户授权增加关节动力学（不加限位），2026-10-02。沿用刚体世界左乘旋转增量与惯性能量；增加如下约束项，不修改接触AVBD。

端点世界框架位置p=t+Rr、方向列a_k=R U_k。世界端点的t=0,R=I，不含未知量。令d=p_c-p_p，尺度ell>0。所有等式残差用模型长度单位：

- ball：C=d（三行）。
- revolute：C=(d,ell(a_c,z-a_p,z))（六行，轴约束秩二）。
- fixed：C=(d,ell vec(R_c U_c-R_p U_p))（十二行，朝向约束秩三）。
- prismatic：C=(a_p,x·d,a_p,y·d,ell vec(R_c U_c-R_p U_p))（十一行）。

未使用的行恒为零。平移行用点Jacobian[I,-[Rr]x]；方向列微分da=-[a]x dtheta。移动关节横向残差a·d的父端Jacobian为(-a,a×d-r_p×a)，子端为(a,r_c×a)，这里r表示旋转后的力臂。

AL能量lambda^T C + k/2 C^T C，RHS=-J^T(lambda+k C)，切线采用k J^T J（Gauss–Newton），对角块为k J_b^T J_b，完整action保留J_p^T J_c交叉块。更新trial后lambda←lambda+k C；物理步入口lambda←warmstart*lambda。k>0，0<=warmstart<=1。不把冗余方向行的lambda分量当独立物理关节自由度。

旋转关节标量坐标theta=atan2(a_p,y·a_c,x,a_p,x·a_c,x)，按上一物理步坐标展开到最近2pi分支。记x=a_p,x·a_c,x，y=a_p,y·a_c,x，则子端角Jacobian为g=(x(a_c,x×a_p,y)-y(a_c,x×a_p,x))/(x²+y²)，父端为-g。正常轴对齐时g即公共z轴。x²+y²接近零是关节框架奇异状态，报告失败，不能暗换坐标或夹紧输出。每个物理步真实转角必须小于pi，展开不修复超出采样范围的运动。

移动关节坐标s=a_p,z·d，其Jacobian同上述a·d公式。驱动能量及功为

E_drive=kp/2(q-q_target)² + kd/(2h)(q-q_prior-h v_target)² - effort*q。

RHS增加g^T[effort-kp(q-q_target)-kd((q-q_prior)/h-v_target)]，正半定切线增加(kp+kd/h)g^T g。kp=0为速度驱动，kp=kd=0为纯effort，均为0且effort=0即被动关节。角驱动effort为力矩、移动驱动为力。kp、kd非负，任何位置/速度/effort目标有限。

m→cm比例s=100时位置、ell、移动坐标/速度/目标、lambda及移动effort乘s；k（kg/s²）不变；旋转kp/kd/effort乘s²，移动kp/kd不变。几何旋转、角度不变；惯量按既有s²变换。

最大坐标与有限AL预算并不保证关节等式严格成立，DAT的独立body接受也可能改变anchor上的等式残差。本方案不在碰撞接受后投影关节，避免破坏已接受几何；因此完整场景必须报告accepted-anchor残差，不能宣称任意约束/碰撞下精确关节运动。限制小步及非奇异框架是坐标有效性前提，不是关节限位。
