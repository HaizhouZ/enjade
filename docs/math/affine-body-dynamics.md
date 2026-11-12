# 仿射刚体的惯性与正交能

用户于2026-10-28授权完整ABD。参考Lan等《Affine Body Dynamics》(2022) §3.1、3.2、5.3：https://arxiv.org/html/2201.10022 。以下定义不改变本项目DAT为IPC，也不借用IPC的全局保证。

## 坐标与惯性

材料点以质心为原点，$x(X)=p+AX$。$q=(p,A_{:,0},A_{:,1},A_{:,2})$为12维列优先向量；四个三维节点使点Jacobian直接是$(I,X_0I,X_1I,X_2I)$。$p$单位为长度，$A$无量纲。点Jacobian的平移块为单位阵，矩阵块为$\partial x_i/\partial A_{kj}=\delta_{ik}X_j$。

质量$m$和质心惯量$I$给出二阶质量矩$S=\frac12\operatorname{tr}(I)I_3-I$。有效三维质量分布要求$S\succ0$。仿射质量矩阵$M=\operatorname{diag}(m,S)\otimes I_3$，包含全部12维，不把转动惯量$I$直接用于矩阵分量。$\dot A=[\omega]_\times A$只用于刚性初速转换，之后$\dot A$独立演化。

惯性目标$\tilde q=q^n+\Delta t\dot q^n+\Delta t^2 M^{-1}f_{ext}$。能量采用力单位的形式
$$E(q)=\frac{1}{2\Delta t^2}(q-\tilde q)^TM(q-\tilde q)+V_\perp(A)+E_{contact}+E_{joint}+E_{FEM}.$$

## 正交能及切线

设$c=\kappa\nu>0$，单位为能量。令$C=A^TA-I$，则$V_\perp=c\|C\|_F^2$，等于原文$\|AA^T-I\|_F^2$。

$$\nabla_A V_\perp=4cAC.$$
$$H_{ij,kl}=4c\left[\delta_{ik}C_{lj}+A_{il}A_{kj}+\delta_{jl}(AA^T)_{ik}\right].$$

PCG采用Gauss–Newton正半定切线
$$H^{GN}_{ij,kl}=4c\left[A_{il}A_{kj}+\delta_{jl}(AA^T)_{ik}\right].$$
此近似不改变梯度或能量；在$C=0$时与精确Hessian一致。正交势不区分$\det A=+1$和$-1$；保持初始正定取向必须单独验证，不能声称正交能自动防翻转。

## 完整12维局部基底

在当前可逆$A$上，取三个平移方向、三个$\delta A=[\omega]_\times A$方向，以及六个$\delta A=A^{-T}S_k$方向，其中$S_k$是Frobenius正交归一的对称矩阵基。记此可逆变换为$\delta q=B\delta z$。它保留所有12维，不是丢弃形变的刚性投影。

对正交残差，有$\delta(A^TA-I)=0$（转动方向）或$2S_k$（形变方向）。因此$B^TH_\perp^{GN}B=\operatorname{diag}(0_6,8cI_6)$，变换后的正交梯度为$(0_6,4c\langle C,S_k\rangle)$。先形成这个表达式，再加$B^T(M/\Delta t^2+H_{contact}+H_{joint})B$，避免大正交刚度的舍入误差污染弱转动模式。接触和关节的Jacobian必须同步右乘$B$，更新时恢复完整$B\delta z$；只变换预条件而保留原装配不能获得这一数值性质。

## 接触与关节

固定法向$n$下，$n^T(p+AX)$对$q$严格线性。接触力拉回$J^Tf$、切线$J^TKJ$，无材料点Jacobian变化项。仿射primitive支持满足$h_{AK+p}(n)=n^Tp+h_K(A^Tn)$；距离不能直接采用原刚性球/胶囊公式。

固定材料点重合是仿射线性等式，铰链可由轴上两个材料点重合表达。prismatic的运动轴与相对原点位移平行一般为双线性条件：$d\times(A_pa)=0$。其切空间等式仅一阶有效，不能作为任意有限仿射步的精确等式。

球/胶囊对平面的曲面支持不是线性函数。令 $u=A_0^Tn$、$v_j=D_{A,j}^Tn$、$L=\sum_j\|v_j\|$。对 $0\leq\alpha_j\leq1$ 和 $\|u\|>0$，由平方根的凹性及三角不等式，
$$\left\|u+\sum_j\alpha_jv_j\right\|\leq\|u\|+\sum_j\alpha_j\left(\hat u^Tv_j+\frac{L\|v_j\|}{2\|u\|}\right).$$
因此每个胶囊端球中心的仿射平面间距减去上述半径项，得到保守线性下界；对两个端球同时约束就覆盖整个胶囊。球只需一行。此充分条件依赖本轮固定运动盒，并不等价于完整曲面非线性可行集合。实际支持函数在独立场景测试中验收。

## 消元

DAT的接受变量与动力学自由度不同。给定本轮仿射起点$q_0$和运动列$D$，接受状态为$q_0+D\alpha$，$0\leq\alpha\leq1$。每个接触固定半平面$Nq\leq b$拉回成$(ND)\alpha\leq b-Nq_0$。这是对既定运动的截断，不是将完整12维动力学限制到刚性6维；$D$的列可包含矩阵的形变分量。小LP仅在这个选定运动子空间内最优，不能声称求得全部仿射可行集合的最优点。

铰链/固定材料点的线性等式$Eq=e$要求$ED=0$（若起点有数值残差，则需显式记录其修正）。移动轴的prismatic条件不是该线性等式；线性化方向的二阶误差仍须测量，不能用小LP最优性替代这一项验收。

若局部增量分为运动方向$r$和形变方向$s$，精确消元为$H_{rr}-H_{rs}H_{ss}^{-1}H_{sr}$，恢复$s=H_{ss}^{-1}(b_s-H_{sr}r)$。接触/关节使$H_{ss}$跨体耦合时，不允许以各体对角块逆替代后声称等价；该替代至多是预条件。

## 同一能量的线搜索修正

保持本次装配的基底和AL乘子不变，物理步为 $d=B\delta z$。PCG残差 $r=b-H\delta z$ 给出二次模型变化 $-\alpha b^T\delta z+\frac12\alpha^2\delta z^T(b-r)$。惯性是精确二次项，接触沿用固定响应的分段功积分。

令 $C_0=A^TA-I$、$C_1=A^TD+D^TA$、$C_2=D^TD$，正交势相对于Gauss–Newton模型的差额为
$$2c\langle C_0,C_2\rangle\alpha^2+2c\langle C_1,C_2\rangle\alpha^3+c\|C_2\|_F^2\alpha^4.$$

每个关节残差（包括驱动坐标）的冻结响应记为 $f$，权重为 $k$。实际残差变化 $u=C(q+\alpha d)-C(q)$，一阶变化 $v=\alpha Jd$，则实际AL/驱动功相对其Gauss–Newton模型的差额为 $(u-v)[-f+\frac12k(u+v)]$。驱动权重为 $k_p+k_d/\Delta t$，角度变化使用连续分支。这个式子不从两个大总能量相减；固定点和轴的仿射线性约束中差额严格为零，移动关节和转角坐标仍需实际求值。

## 与旧LP共用的接受方式

仿射材料点沿固定方向线性变化，因此可直接代入既有LP。网格行复用DAT缓存的间隙系数；地面行沿用旧实现的 $\gamma\max(g-\epsilon,0)$，其中 $\epsilon$ 是已有数值余量。归一化、单纯形比值检验、基复用、停止条件和原始行检查均由共用实现负责，不另建仿射数值分支。

发布使用 $q_0+D\alpha$ 的FP32 FMA计算，不进行联合缩步或重新投影。LP原始行检查并不等同于全部实际几何的形式证明；独立测试应测量发布后的接触间距、关节误差与运动，不能把状态错误码为零当作完整正确性验收。

## 仿射解析接触的几何证书

球/胶囊材料点写作 $X=c+R(u+t e_z)$，$\|u\|\le r$；球的$t=0$，胶囊的$t\in[-h,h]$。实际世界点为$p+AX$。两形状（或形状与三角形）距离是这些凸参数集合上 $\min\frac12\|x_a-x_b\|^2$；不保持变形球的世界半径不变。

对任意可行见证，$U=\|x_a-x_b\|$是距离上界。取$n=(x_a-x_b)/U$，$L=\min_{a} n\cdot x_a-\max_b n\cdot x_b$是距离下界。$U-\max(L,0)$检验几何求解精度；正分离时还保留$L\ge0$。这是真实集合的支持函数证书，不是内层线性系统残差。

支持映射满足 $s_{p+AK}(d)=p+A s_K(A^T d)$。沿仿射增量的整个材料点位移为$\Delta p+\Delta A X$，其法向最小值为$n\cdot\Delta p-h_K(-\Delta A^Tn)$；对整个接受比例区间构成线性保守界，无刚性旋转曲率。世界见证回到材料坐标使用$A^{-1}(x-p)$。
