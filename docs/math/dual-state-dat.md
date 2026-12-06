# 双状态DAT的相对运动接受

用户2026-10-04授权改造DAT以适配独立trial和feasible anchor。此数学定义只属于双状态接受，不改变原生VBD、AVBD力律或trial目标。

令anchor为$r_i$，trial为$y_i$，$d_i=y_i-r_i$。soft顶点$i$一个标量$\alpha_i\in[0,u_i]$，每个rigid body一个共享标量；$u_i\le1$包括解析plane的允许量。提交soft轨迹$r_i+t\alpha_i d_i$，$t\in[0,1]$，不覆写$y_i$。

每个VT/EE候选在anchor处取单位分离法向$n$，指向前侧。VT有三个跨侧顶点对，EE有四个。每个跨侧对$(a,b)$定义

$$g=n^T(r_a-r_b)\ge0,\quad c_a=n^Td_a,\quad c_b=-n^Td_b.$$

要求$g+c_a\alpha_a+c_b\alpha_b\ge0$。它允许共同平移：$d_a=d_b$且相同接受量时相对项抵消。所有跨侧端点都满足时，双方凸图元的投影区间分离；固定法向下可存在随运动变化的平面，而不要求平面停留在初始间隙。

令$\gamma\in(0,1)$为原DAT安全系数，$p_i=\max(c_i,0)$、$m_i=\max(-c_i,0)$，从$\alpha^{(0)}=0$开始。第$k+1$轮对每个$m_i>0$的闭合端点施加上界

$$\alpha_i^{(k+1)}\le \min\left(1,\frac{\gamma g+p_a\alpha_a^{(k)}+p_b\alpha_b^{(k)}}{m_a+m_b}\right).$$

其新值是所有关联上界及$u_i$的最小值；没有闭合系数的约束不限制该端点。这个映射单调，且从零出发非负，归纳得$\alpha^{(k+1)}\ge\alpha^{(k)}$。于是每个约束有

$$m_a\alpha_a^{(k+1)}+m_b\alpha_b^{(k+1)}\le\gamma g+p_a\alpha_a^{(k)}+p_b\alpha_b^{(k)}\le\gamma g+p_a\alpha_a^{(k+1)}+p_b\alpha_b^{(k+1)}.$$

即每一轮而不仅是极限都满足$g+c_a\alpha_a+c_b\alpha_b\ge(1-\gamma)g$。沿最终同步轨迹，分离量为$g+t(c_a\alpha_a+c_b\alpha_b)\ge(1-t\gamma)g$。第三方约束的限步在同一个映射中传播，不能事后把开放端点单独减小而不重新验证其他约束。该单调过程不保证求出最大可行步长；有限传播轮数可能仍保守。

对rigid点，既有曲线界为$x_v(s)=r_v+s v_v+e_v(s)$、$\|e_v(s)\|\le\kappa_v s^2/2$。使用$c_v=\pm n^Tv_v-\|n\|\kappa_v/2$代替soft系数。由于$0\le s=t\alpha\le1$，$s^2\le s$，这个线性下界保守覆盖整段rigid曲线；同body所有proxy共享同一$\alpha$。解析plane上限必须先参与迭代，不能发布后再任意缩小共享运动的开启端点。

以上证明要求初始分离、法向正确及完整候选覆盖，并在精确算术下成立。数值实现向下舍入系数/允许量、重算无效分离法向和保留安全间隙；允许的微小初始投影误差、FP32坐标发布、候选集合完整性仍不是严格浮点全网格非相交证书。不能把负初始间隙截为零后套用上述定理，显著无效的初始几何必须报告失败。该接受规则不证明tet不翻转或非线性求解收敛。

## 有厚度的表面（2026-11-07授权修复）
令顶点固定碰撞半厚度为 $r_i^{\rm col}\ge0$；其在线性图元内按重心坐标插值。
上面的跨侧间隙改为
$g=n^T(r_a-r_b)-r_a^{\rm col}-r_b^{\rm col}$。
所有端点不等式成立，取凸组合即可保护插值厚度；原传播证明不变。
平面间隙为 $n^Tr_i-b-r_i^{\rm col}$（单位法向）。
接触行的实体厚度为 $\xi=\sum_i|w_i|r_i^{\rm col}$，力律使用
$\rho+\xi-n^Tx$，其中 $\rho$ 仍为厚度之外的作用半径。

### Scalar cloth acceptance
For a cloth vertex with chord \(d_i\) and plane cap \(p_i\), use \(r_i=p_i u_i d_i\), \(0\le u_i\le1\). Each endpoint contributes \(\pm p_i(n^T d_i)u_i\) to its row and \(p_i\|d_i\|_1 u_i\) to the retained displacement objective. This is the component LP restricted to equal physical XYZ fractions. Zero chords and zero caps retain zero displacement.
