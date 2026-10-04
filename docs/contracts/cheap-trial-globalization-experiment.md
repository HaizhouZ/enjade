# 廉价trial步长模型实验

用户2026-10-04“你试试吧要不”授权独立实验。仅tests/motosim安装，尚未批准生产采用；不改变主dual-state合同或现有默认流程。对象为修复后的cloth_sandwich、20×5 RF、dt=.01、margin/radius=.0005m、原材料/摩擦/AL/DAT。

1. 每outer原PCG初始化后保存完整软/刚RHS f0；仍执行原5次RF-PCG，保留结束时位移d和递推残差r。沿该方向的全二次模型使用fd=f0^T d、dAd=d^T(f0-r)，不增加material action/完整装配。固定自由度位移保持零。
2. 在trial_step前固定本轮接触集合、anchor几何、lambda/k、物理prior。软体方向直接取d，刚体代理方向为当前trial处的Jd（旋转一阶近似）。每行法向gap变化为s=n^T Jd。遍历全部live mesh响应及原Active plane项，不按当前未受载跳过。阻尼必须为零；当前实验拒绝有接触阻尼的输入。
3. 已有法向力为fn=max(0,lambda_n+k*eff(h))，h=radius-gap，eff(h)=h（h<0）或h-relaxation（h>=0）。定义连续分段积分Psi，其每段导数为fn：h<=0时[max(lambda_n+k*h,0)]²/(2k)；h>0时[max(lambda_n+k*(h-relaxation),0)]²/(2k)+([max(lambda_n,0)]²-[max(lambda_n-k*relaxation,0)]²)/(2k)。零处只要求连续，保留生产分段的导数变化。
4. 候选alpha为1,1/2,...,1/128，另有0。分值为-α fd+.5α²dAd，加上每行Psi(h-αs)-Psi(h)+α fn*s-.5α²kn_current*s²，以完整分段法向项替换原法向二次项，避免重复计算。mesh的kn_current来自冻结Response通道3+4；plane按原active分支求值。切向/摩擦、弹性、惯性仍冻结为原二次模型。故此分值不是完整非线性能量，也不是保守摩擦能量的保证。
5. 一次GPU接触遍历同时评估8个正步长，独立世界归约后与零步比较，选最小分值，分值相同时优先较大正步长；不做额外search/DAT/AL/力装配。非有限分值触发原diagnostic失败而不静默回退。所有候选不优于零则alpha=0，计入停滞统计。统一缩放soft AllD与刚体广义位移；RF历史仍保持原unfinished方向定义。
6. 接回原trial更新、AL一次、DAT一次、anchor提交；包括alpha=0也不改变AL频率。新增RHS/分块分值/选择诊断缓冲纳入capture/reset，不修改原owner数据或复用未证明安全的暂存。实验调度允许额外RHS copy、候选计算、归约缩放三个kernel边界，不能用host同步选择alpha。
7. 验证：独立FP64法向积分与GPU分值/alpha；冻结失败frame12 outer18的真实残差对照；从frame0保持原预算完成100帧，检查形变/入箱/地面、零步停滞、trial-anchor差距及重复确定性。以当前未安装实验路径为控制，用Nsight测同一snapshot完整帧和新增分项，不能用host诊断计时替代。若完整轨迹不改善，保留失败并不采用生产。
