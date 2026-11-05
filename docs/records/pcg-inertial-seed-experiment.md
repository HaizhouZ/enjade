# 隔离试验：刚体惯性平移作为PCG的RF初始方向

- [x] 保持帧初trial=anchor、惯性target、接触与关节输入不变；仅在关节ABD首outer以惯性平移位移覆盖零历史方向，复用现有RF投影，无新参数。
- [x] 同一冻结系统比较真残差；完成原模型Franka与G1回归。
- [x] 测独立seed核、PCG核资源及单次全程计时；记录未测范围。
- [ ] 确认其他状态/接触、禁用RF及multiworld的准确性与性能；试验不进入生产。

生产AOT manifest SHA256：`f5d0c2afd796eba841c14968c162b54ab367c9bec738797029265ac290c1f93d`。试验核及脚本保存在`/tmp/pcg-inertial-seed.so`、`/tmp/franka-seed-experiment.py`、`/tmp/g1-seed-experiment.py`；未修改生产源码或AOT。

冻结首outer的BSR矩阵和右端逐位相同。CPU独立重算真残差||b−Ax||：Franka原18.44965，seed 20.10937；G1原360.88987，seed 0.23131。递推残差仅作对照，分别为Franka 18.44958/20.10934、G1 360.89005/0.22319。保留原预算，seed方向提高G1此输入的收敛，但恶化Franka此输入；不保证对其他输入改善。

RF关闭的Franka同一冻结系统另测：现有10次PCG真残差26.13674，注入seed后13.58974；但当前实现会在10次PCG前额外做一次seed投影，因此不是同计算预算比较，也没有验证RF关闭的完整场景。隔离方案不能默认对该选项生效。

ABD Franka同保存输入5×10、DAT8、线搜索1260帧：新帧初基线第一抓漂移215.02mm未通过；seed两抓15.493/10.262mm通过26.163mm门限。G1 20×5、DAT8、线搜索20ms×250帧：seed error=0，最小primitive高度+1.548µm，最大关节锚点距离0.304µm。6D禁用seed的完整Franka基线与guard逐位相同，但第二抓均31.797mm、超过门限。纯软体10帧guard与基线逐位相同且未启动seed。

同冻结矩阵Nsight Systems graph-node各2100次：独立seed约1.18–1.38µs，24寄存器/线程、shared与local均0；PCG均72寄存器，G1 shared 58096B、Franka 83696B。G1 PCG核两图均值35.96/36.26µs；Franka顺序两图67.93/58.24µs，频率及调度未控制，不将差值称为加速。Nsight Compute报`ERR_NVGPUCTRPERM`，未测L2/DRAM；按源码每动态体逻辑读6个FP32和一个int32、写3个FP32，实际硬件事务未知。全程无录像预热后单次墙钟：Franka基线2.119/seed 2.471ms每帧，G1基线3.402/seed 4.170ms每帧；运动及接触不同，不能作为独立seed成本。

现有RF先沿历史向量执行尺度为$(h^Tr)/(h^TAh)$的投影，再迭代余下方向。对于SPD系统及精确算术，单次投影不增加A范数误差；这不保证固定迭代总数的欧氏真残差变小，亦不保证原始非线性目标或接触误差改善。需要独立验证退化方向、数值条件、接触变化与关闭RF时的行为。
