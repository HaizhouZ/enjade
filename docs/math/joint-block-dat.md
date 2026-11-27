# 原 DAT 的关节块扩展

接受变量分块为 z_b，0<=z_b<=u_b<=1；关节块变量是已有保守关节路径参数，
最终姿态由 FK 解释。固定保守接触行写为 sum_b A_cb z_b <= d_c，d_c>=0。
原 gap 与安全系数已经包含在 d_c；这不是物理接触力优化。

令 C_cb=max(A_cb,0)，O_cb=max(-A_cb,0)，m_cb=sum_j C_cbj，
M_c=sum_b m_cb。M_c=0 的行对整个非负盒冗余。
令 $\theta_{cb}=m_{cb}/M_c$。对关节块行在每代起点计算实际剩余间隙
$g_c^k=d_c-\sum_a A_{ca}z_a^k$。各块同步选择增量 $\Delta z_b=z_b^{k+1}-z_b^k\ge0$，约束为

$$ (C_{cb}-\theta_{cb}O_{cb})\Delta z_b\le\theta_{cb}g_c^k. $$

局部目标与盒界不变。
关节块在原绝对坐标下的右端为 $L_{cb}z_b^k+\theta_{cb}g_c^k$，其中 $L_{cb}=C_{cb}-\theta_{cb}O_{cb}$。
正闭合的标量从已有比例起最多再走 $g_c^k/M_c$。关节 DAT 中的软体点对也各自从旧比例出发。单一闭合端点时，原点对公式与增量公式相同。

可行性来自 $A_{cb}\Delta z_b\le L_{cb}\Delta z_b$。各块相加得 $\sum_b A_{cb}\Delta z_b\le g_c^k$，故各轮新点均满足原行。
分配仅使用有符号原行的实际剩余量，验收容差不作为可用间隙。有限轮不保证全局最优。

## 局部 LP 的基表示

对局部可行域 $Lz\le h,\ z^k\le z\le1$，以 $z^k$ 和活动下界
$B=-I$ 为可行基。目标仍为最大化 $c^Tz$，此处 $c=\mathbf1$。
令 $V=B^{-1}$。若 $B^{-T}c\ge0$，该基满足局部 LP 的最优性条件；
否则释放负乘子对应的第 $l$ 行，沿 $d=-Ve_l$ 前进。
所有原不等式（含上下界）共同进行比率检验：
$$t=\min_{a_r^Td>0}\frac{b_r-a_r^Tz}{a_r^Td}.$$
到达约束 $a_e$ 后替换基的第 $l$ 行。记 $u^T=a_e^TV$，则
$$V'_{:l}=V_{:l}/u_l,\qquad
 V'_{:j}=V_{:j}-V_{:l}u_j/u_l\quad(j\ne l).$$
接受量只由比率检验步长更新，不以活动等式修正改写点；
活动等式残差小不能保证其他不等式和单调下界可行。
离基选择使 $-(V^Tc)_l/\|Ve_l\|_2$ 最大的负乘子，
目标为单位位移的最大上升；分数并列及比率并列按约束编号选择。
这不具有 Bland 规则的有限终止保证，循环或预算耗尽必须显式失败。
有限精度仍须检查原始局部行、盒界和整行几何。只有整棵树的变量进入该基，其他块仅通过固定的本轮右端影响它。
此表示与完整局部 tableau 求解相同 LP，但不需要存储所有 slack 变量的消元行。

## FP32 数值证书

令单精度单位舍入误差 $u=2^{-24}$，$\gamma_k=ku/(1-ku)$。
使用 FMA 顺序计算 $r=a^Tz-b$ 时，以
$E=\gamma_{n+1}(|b|+\sum_j|a_jz_j|)$ 作为前向误差界。
令 $\delta$ 为原 DAT 已预留的位置发布舍入预算，局部归一化行预算为
$\delta_b=(\theta_b/\mathrm{scale}_b)\delta$。内部可行性使用
$\max(E,\delta_b)$，保持物理单位一致。
最终原始几何行独立检查 $r\le\delta$，且 $E\le\delta$；
这仅是有限精度可行性证书，不宣称严格实数可行。
盒界舍入修正之后再验收原始行，不能修正后跳过几何检查。

关节路径点的线性部分为 $\sum_jJ_jz_j$，$0\le z_j\le1$。每轴令
$l_k=\sum_j\min(J_{kj},0)$、$u_k=\sum_j\max(J_{kj},0)$，二阶余项范数界为 $R$。
则该点的全参数盒被从 $0$ 到 $l+u$ 的线段 AABB 加厚
$\max_k\min(u_k,-l_k)+R$ 覆盖。候选搜索必须覆盖整个参数盒，不能仅覆盖全接受端点。

比率检验不增加 slack：步长取所有正方向行的最小非负比率，
同一步长并列时选择较大主元。可行性误差界只用于判断舍入后的残差，不能被步长消耗。

右端由原行实际剩余量及已接受点给出。
若旧点残差在舍入误差界内，负的数值 slack 在比率检验中取零；
预算不变时原局部解直接复用，不能人为推动右端制造新的求解。

若活动基第 $r$ 行是盒界 $B_{r:}=\sigma e_i^T$，其中 $\sigma=\pm1$，
则 $BV=I$ 给出 $V_{i:}=\sigma e_r^T$。此行可直接精确赋值；
它保留原基逆恒等式，避免秩一更新舍入使其他离基方向错误改变受限坐标。

若局部矩阵第 $j$ 列满足 $L_{:j}\le0$，增大 $z_j$ 同时提高目标并放松所有行。
故初始化可令 $z_j=1$，对应初始活动上界与基逆对角取 $+1$；其余变量仍从下界开始。

## 冻结几何内的基复用

每代以零增量为可行起点；右端改变的活动行不再
保证经过旧点。复用基时只保留右端未变的活动接触行以及活动盒界。
对每条失效的基行 $r$，取 $|V_{ir}|$ 最大的坐标 $i$，以新下界行 $-e_i^T$
替换该行；其右端为 $-z_i^k$，所以经过当前点。该主元非零，因为 $V$ 可逆。
按同一秩一公式更新基逆。重复后得到经过当前可行点的完整基，再进行原比率检验。
这只改变初始基，不改变局部LP、单调下界或有限轮可行性证明。


对于两条非平行边，最近参数都在内部时，令 $n=(u\times v)/\|u\times v\|$，
则最近点差恰为 $((p_0-p_2)^Tn)n$。该表达式与最近点差方向等价，但避免先形成
两个近重合点再相减；以局部坐标和 FP32 FMA 计算即可。端点特征不使用此等式。

点—三角面的最近特征位于面内部时，取两条三角边为 $u,v$，
$p_0-p_2$ 替换为点到任一三角顶点的偏移，上述法向投影等式同样成立。

## 纯平移相对分支的共同刚体变换

若两个刚体在最近公共祖先以下仅有平移关节，它们的点可写为
$x_a=R_c(z)\bar x_a(z)+t_c(z)$、$x_b=R_c(z)\bar x_b(z)+t_c(z)$，
其中局部点$\bar x$是各自分支平移量的仿射函数。冻结局部法向$\bar n$，则
$(R_c(z)\bar n)^T(x_a-x_b)=\bar n^T(\bar x_a-\bar x_b)$。
右侧对分支接受变量严格线性，对共同祖先接受量恒定。因此其保守行的共同
祖先列为零，且没有相对旋转余项；使用原跨侧条件与预算分配仍保证分离。
这是正交共同变换下的距离不变性；不适用于两分支之一含相对旋转的情况。

## 从trial直接选取关节路径

令trial的父、子世界位姿与关节局部frames组合为关节帧间相对变换
$T_{pc}=F_p^{-1}(T_p^{trial})^{-1}T_c^{trial}F_c$。
旋转关节取$q^{trial}=\operatorname{atan2}(R_{pc,10},R_{pc,00})$，
方向为$\Delta q=\operatorname{atan2}(\sin(q^{trial}-q^a),\cos(q^{trial}-q^a))$。
若两个atan2输入同时为零，坐标未定义，不能发布。
平移关节取$q^{trial}=t_{pc,z}$，方向为$\Delta q=q^{trial}-q^a$。
浮动根方向为平移差与$\log(R^{trial}(R^a)^T)$；固定根方向为零。
所有关节均沿$q^a+z\Delta q$进行FK。此方向不再最小化质量加权姿态误差；
若trial本来满足关节运动形式且角差在主值范围内，完整接受重建trial。
方向选取不参与块预算可行性证明；包络必须基于实际选定方向重新计算。

## 接触法向区间曲率界

2026-10-27授权采用覆盖完整接受盒的紧界。对刚体点$x(z)$及固定分离法向$n$，
闭合量为$f(z)=-s n^T[x(z)-x(0)]$，其中$s$是接触侧符号。若区间自动微分
给出所有$z\in[0,1]^n$上$\partial_{ij}f(z)\le U_{ij}$，则
$$f(z)\le\sum_i\left[\partial_i f(0)+\frac12\sum_j\max(U_{ij},0)\right]z_i.$$
这是Taylor积分余项及$0\le z_i z_j\le z_i$的直接结果。$t z$仍在同一个盒内，
所以界同时覆盖完整接受路径。两侧分别取上界并相加仍保守；共同纯平移的行
仍按前述相对分支恒等式处理，不引入无关的旋转界。

令子体齐次变换$T_b=T_p B_b$，$B_b$只依赖本关节变量。值、导数与Hessian
由同一乘积法则递推：
$$\partial_iT_b=(\partial_iT_p)B_b+T_p(\partial_iB_b),$$
$$\partial_{ij}T_b=(\partial_{ij}T_p)B_b+
(\partial_iT_p)(\partial_jB_b)+(\partial_jT_p)(\partial_iB_b)
+T_p(\partial_{ij}B_b).$$
将区间矩阵作用于同一局部点并投影到法向，即得$U$。旋转角区间包含接受盒的
所有角度，三角函数区间包含内部极值；平移关节二阶导数严格为零。浮动根平移
为仿射项、根旋转为固定旋转向量方向的指数路径。上述为实数模型；定向舍入
覆盖区间运算，常量变换构造也须覆盖其舍入误差，不能只对最后的区间乘法舍入。
原始几何及FK发布继续遵守已有米制误差预算，不以数值容差扩大可用间隙。

### Historical experiment: joint mesh search with a reusable separation certificate

Let $q_i$ be a vertex's reference position in metres, $d_i$ its accepted displacement and $p_{ij}$ its independent joint columns. For any direction $u$, minimizing a linear form over $0\le\alpha_j\le1$ gives
$$\min_\alpha u\cdot\sum_j\alpha_jp_{ij}=\sum_j\min(0,u\cdot p_{ij}).$$
Take the minimum with the chord and full scalar proposal projections. This encloses every independent subset, the scalar motion and zero. Allowing independent choices on both primitives can only enlarge the closing budget.

Use the 26 nonzero directions $u\in\{-1,0,1\}^3$. At a saved position $c_i$, store a lower bound $b_i(u)$ on $u\cdot[\gamma(q_i-c_i)+d_i]$ widened by $s\|u\|_1$, where $s$ is the cache allowance in metres. Reuse requires both $\|q_i-c_i\|_\infty\le s$ and the current combined quantity to obey each saved bound. Each vertex has its own center and refresh time. For arbitrary $z$, sort its three component magnitudes and use their successive differences to express $z=\sum_m w_m u_m$ with $w_m\ge0$. Then
$$B_i(z)=\gamma z\cdot c_i+\sum_m w_m b_i(u_m)\le z\cdot(\gamma q_i+d_i).$$

Enclose the unnormalized DAT reference witness $z$ in a box $R$. For EE, the two clamped segment parameters put the witness in the difference of the two segments' coordinate boxes, expanded by the spatial allowance on both sides. For VT, use the point and one triangle vertex only when that vertex stays in the same closest-point region. For each of its two outgoing edges $e$ and the vertex-to-point vector $v$ at the saved centers, require
$$v\cdot e+2s(\|v\|_1+\|e\|_1)+12s^2<0.$$
This bounds the perturbed dot product from above by expanding it componentwise. Both strict inequalities certify the same vertex for all allowed reference positions. All three triangle vertices still enter the budget test.

Let $0<\gamma\le1$, $r$ be the larger of the physical search radius and the combined endpoint thickness, and $p$ the nonnegative DAT bound push. For each of the eight corners $z$ of $R$ require
$$\min_{i\in A} B_i(z)+\min_{j\in B}B_j(-z)>(\gamma r+p+\epsilon)\|z\|_2.$$
For fixed admissible endpoint states the left side before bounding is a minimum of linear functions of $z$. Subtracting the norm preserves concavity. Positivity at every corner therefore proves positivity throughout the box for those states. This argument does not require the interpolated lower bound itself to be concave. A box containing zero cannot pass.

For the actual unit reference normal $n$, every endpoint difference $x=q_i-q_j$ and displacement difference $d=d_i-d_j$ consequently satisfy $n\cdot(\gamma x+d)>\gamma r+p+\epsilon$. Taking the worst closing subset proves that the native DAT row cannot limit any factor, even after the bound push. Taking zero displacement gives $n\cdot x>r$. Adding $(1-\gamma)(n\cdot x-r)$ proves $n\cdot(x+d)>r$. Convex interpolation then separates every physical primitive point by more than $r$ throughout the allowed motion.

The proof uses the joint mesh publication model and its existing finite FP32 geometry domain. Signed column and chord supports are rounded outwards and include the computed full proposal. The corner test uses FP64, widens each witness coordinate for FP32 arithmetic and reserves $\epsilon=256\,2^{-24}S$ metres, with $S$ at least the length scale, anchor coordinate magnitudes, axial support magnitudes, and one metre. The joint tree admits at most 30 bodies. The sum of absolute column contributions per coordinate is bounded by the sum of its positive and negative supports. These bounds cover the projections and tree reduction without assuming cancellation. Inputs outside the finite certificate domain or without a shared geometric/reference anchor retain the pair.

For directed EE, the parameter of the second witness is the clip to $[0,1]$ of $(b s_0+f)/e$, where $b=u\cdot v$, $f=v\cdot r$, $e=v\cdot v$, $u,v$ are the two edge directions, $r$ is the first start minus the second, and $0\le s_0\le1$. This also encloses a collapsed first edge. If $e$ can vanish, retain the full parameter interval. For positive $e$, the numerator ranges between the extremal projections onto $v$ of the two first-edge endpoints relative to the second-edge start. Enclose both projections and $e$ over the two spatial allowances using interval arithmetic, including the rounding of the actual multiply-add. Clamp the quotient bounds. Interpolating the *saved* second-edge endpoints at these two parameters, then expanding by the endpoint allowance, encloses every second witness because the endpoint weights are nonnegative and sum to one. This tightens only the direction box; every endpoint still enters the DAT budget.

When the unclamped second parameter is strictly below zero for every first-edge point, the native solve projects the second edge's start onto the first edge. Strictly above one selects its end. In either case enclose the first parameter by the same projected-quotient bound with that single endpoint. A possibly collapsed first edge retains its full interval. This implication uses the actual boundary branches, including their update of the first parameter, and requires no conditioning assumption on the two-edge determinant.

**Independent sweep and DAT budgets.** The physical trajectory of vertex $i$ has the form $q_i+t d_i$, $0\le t\le1$. Scaling all its admissible joint fractions by $t$ preserves the unit box; the chord segment also contains every prefix. The saved support of $\gamma q_i+d_i$ therefore covers every prefix. On an arbitrary fixed axis $u$, add $(1-\gamma)u\cdot c_i-(1-\gamma)s\|u\|_1$ to $B_i(u)$ to bound the physical sweep from below. Take the minimum over the primitive vertices and add the opposite primitive's minimum on $-u$. If their sum exceeds the physical search radius times $\|u\|_2$ including rounding, every pair of swept points remains separated. The separate DAT certificate then needs only the actual thickness and bound push. If the physical sweep projection is inconclusive the joint certificate can still prove both inequalities as before. Replacing independent joint fractions by one common time in the full trial would omit intermediate joint configurations.

**First EE parameter on the relative sweep.** Write $u,v$ for the two edges and $r$ for first start minus second start. In addition to $a=u\cdot u$, $b=u\cdot v$, $e=v\cdot v$, put $c=u\cdot r$, $f=v\cdot r$, $D=ae-b^2$, $N=bf-ce$. The native unrestricted branch forms $s=\operatorname{clip}(N/D)$ then $t=(bs+f)/e$. Before rounding,
$$ae\bigl(s-(bt-c)/a\bigr)=Ds-N.$$
For positive $D$ the residual vanishes in the interior. Its sign at $s=0$ or $1$ implies $s=\operatorname{clip}((bt-c)/a)$ there too. If $t$ is clipped, the native recomputation projects that endpoint directly onto the first edge. Thus projecting the entire possible opposite edge encloses $s$. The nonpositive computed determinant branch initializes $s=0$; include zero unless a strictly positive lower bound certifies that branch is unreachable. If the second witness is certainly clipped to one endpoint, the existing direct endpoint projection remains valid.

For finite FP32 in this domain let $A,E$ bound the squared edge lengths above, $a_0,e_0$ bound them below, and $R$ bound the distance from the first start to either second-edge endpoint. Bound each dot error by $6u_{32}$ times its Cauchy bound. In the residual identity the determinant error, including the dots and compensated product difference, is bounded by $40u_{32}AE$; the numerator error is bounded by $40u_{32}\sqrt A E R$. The rounded products and divisions for $s,t$ and the projected endpoint fit the remaining allowance in
$$\delta=\frac{128u_{32}(AE+\sqrt A E R)+10^{-30}}{a_0e_0}.$$
Here $u_{32}=2^{-24}$; signed clipping does not increase the error. Use the full parameter interval when the denominator lower bound is too small. Enclose each component of $u\times v$ over the spatial allowance by expanding its two products. Its squared norm lower bound exceeding $64u_{32}AE+10^{-30}$ guarantees a positive computed determinant. All coordinate-difference intervals include the existing allowance for centered FP32 point publication.
