# 关节块 IPM 替代实验

本文件只定义隔离实验，不宣称现有生产算法已替换或已完成验收。

## 固定接触行与混合传播

关节接受量为 $x$，软体接受量为 $y$，均在 $[0,1]$ 内。
关闭量 $C_j(x)$ 是非负线性项加对角凸二次项，打开量 $O_j(x)$ 是非负线性项；软体 $C_s(y),O_s(y)$ 均为非负线性项。
原始行要求

$$C_j(x)+C_s(y)-O_j(x)-O_s(y)\le B.$$

令 $\theta=C_j(1)/(C_j(1)+C_s(1))$。关节块求解名义问题

$$\max\mathbf1^Tx,\quad x_{\rm prev}\le x\le1,$$
$$C_j(x)-\theta O_j(x)\le\theta(B+g+O_s(y_{\rm prev})).$$

软体沿原 Jacobi 更新，满足

$$C_s(y)\le(1-\theta)(B+O_j(x_{\rm prev})+O_s(y_{\rm prev})).$$

接受量单调不减时，两式相加得到原始整行的预算误差上界。该结论涉及固定二次包络；实际 FK 点位置必须另行验证。

原发布容限 $\epsilon=8\times10^{-7}$ 倍场景长度；固定 guard 为

$$g=\min(\epsilon/2,\max(0,d+\epsilon/2)).$$

$g$ 本次传播内固定。若局部行除以正尺度 $\sigma$，局部允许残差为 $\tau=\epsilon/(2\sigma)$，故组合行超预算至多

$$\theta g+\sigma\tau\le\epsilon.$$

定向舍入须保留上述不等式。$\tau$ 是近似求解验收容限，不加入最大化目标；不逐轮累计。输出可能仅近似可行，不宣称下次下界严格满足零残差约束。

## Newton 方程

使用归一化增量 $x=l+(1-l)z$，$0\le z\le1$，将固定行记为 $g(z)\le0$。
目标为 $f(z)$，松弛量与乘子为 $s,\lambda>0$：

$$r_p=g(z)+s,\qquad r_d=\nabla f+J^T\lambda.$$

设中心修正项为 $c$，方向方程为

$$H_Ld+J^Td\lambda=-r_d,$$
$$Jd+ds=-r_p,$$
$$S\,d\lambda+\Lambda\,ds=-S\lambda-c.$$

其中 $H_L=\nabla^2f+\sum_i\lambda_i\nabla^2g_i+10^{-6}I$。
消去变量并解析抵消重复的 $J^T\lambda$ 后，

$$(H_L+J^TS^{-1}\Lambda J)d=-\nabla f+J^TS^{-1}(c-\Lambda r_p).$$

恢复 $ds=-r_p-Jd$、$d\lambda=(-c-\Lambda(s+ds))/s$。
不向 primal 方程加入额外 dual 扰动。

## Predictor-corrector

预测方向取 $c=0$。分别计算正松弛/正乘子的最大步长 $a_p,a_d$，预测互补间隙使用共同步长 $a=\min(a_p,a_d)$：

$$\mu_{\rm aff}={(s+a\,ds)^T(\lambda+a\,d\lambda)\over m},\qquad
\mu={s^T\lambda\over m}.$$

中心目标为 $\min(1,(\mu_{\rm aff}/\mu)^3)\mu$，修正右端包含未缩放的 $ds_{\rm aff}\odot d\lambda_{\rm aff}$。
若修正方向在其共同最大步长处预测的互补间隙超过 $2\mu_{\rm aff}$，用相同分解求仅含中心项的方向。
更新采用原 fraction-to-boundary 与分离 primal/dual 步长。不添加自行扩展的非线性 slack 修正。

## FP32 线性求解与实际输出

令 $D=S^{-1}\Lambda$，$LL^T=H_L$，构造 $A=[\sqrt D J;L^T]$。
对列平衡后的 $AE=QR$ 分解，则

$$R^TR=E(H_L+J^TDJ)E.$$

两次三角求解恢复方向，不显式形成 Gram。正则化位于原始 Hessian。

连续坐标为 $p=l+(1-l)z$，实际 FP32 坐标为 $\widehat p$。用 FP32 补偿表示余数 $e=p-\widehat p$，二次函数满足

$$g(p)=g(\widehat p)+\sum_j(-L_j+K_j\widehat p_j)e_j+\tfrac12\sum_jK_je_j^2.$$

Newton 残差及导数使用同一个连续变量；最后只认证实际 $\widehat p$，不以补偿变量代替物理输出。

退出必须同时满足原米制方向误差不超过检测 gap、实际原始行残差不超过固定 $\tau$、盒界及单调性检查。保留通过实际FP32行与盒界证书的候选。当前Newton方向和当前点到认证点的米制距离均不超过检测gap时，可发布该认证点；不能发布未经检查的量化点。不做末尾径向缩放，不增加目标差gate。
这是有限精度近似求解条件，不是零残差或精确最优性的证明。最终原始组合行及实际 FK 仍须独立验收。

## 近似可行下界的处理

若上一轮输出 $l$ 满足 $g_i(l)\le	au_i$ 但 $g_i(l)>0$，继续强制 $x\ge l$ 可能令名义零残差子问题无解。令 $e_i$ 为该行FP32坐标/求值误差界，内部目标取

$$g_i(x)\le\eta_i,\qquad\eta_i=\min(	au_i,\max(0,\overline g_i(l))+e_i).$$

其中 $\overline g_i(l)$ 是同一原始行的补偿上界。该右端从固定原始行重算，不累加上一轮 $\eta_i$；始终是固定允许集合 $g_i\le	au_i$ 的子集。最终验收仍直接检查 $g_i(x)\le	au_i$。这是既有误差预算内的近似求解，不能称为名义零残差问题的精确最优解。
