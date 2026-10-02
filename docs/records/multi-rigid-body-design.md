# 多刚体接入设计记录

2026-10-02。用户：“commit.设计接入多刚体”。授权范围是提交已有修改、设计接入方案；未授权本轮实现新的物理路径。现有确定性/增量排序与相关诊断已提交为 `f6e1f17`。

- [x] 提交已有确定性与增量排序工作，保留物理失败记录。
- [x] 核对模型、接触、PCG/RF、双状态、DAT与单位接口。
- [x] 给出动态/运动学/静态多刚体、软硬接触与刚体间接触的接入设计。
- [x] 明确刚体旋转与DAT的兼容边界、吞吐量路径、验证与实施顺序。
- [x] 设计独立保存，不改变现行生产合同或实现。

现状：Model没有body质量/惯量/姿态/归属；粒子承载求解自由度。contact_action按四个顶点方向和权重计算接触相对运动。DAT按顶点缩放完整位移。模型长度单位cm/m、质量kg、时间s。不能把刚体表面顶点作为独立自由度继续使用原DAT发布。

读取：contracts/runtime、compact-local、contact-storage、runtime-search、nonlocal-pipeline、local-only-pcg、local-pcg-residual-forwarding、dual-state-local-pcg、dynamic-radius-dual-local-pcg-experiment；math/runtime、per-color、units、residual-forwarding-experiment。核对model.py、tile_types.py、tile_local_pcg.py、tile_dat_geometry.py、retained_dat/radius.py。

资料：MuJoCo官方Computation中的广义坐标/接触Jacobian；Rigid-IPC作者论文关于旋转轨迹和刚体惯性势。仅用于核对数学问题，不引入其运行时、接触模型或CCD实现。本文DAT曲线界是本设计推导，未经生产验证，不能借论文替其背书。

交付：`contracts/multi-rigid-body-proposal.md`和`math/multi-rigid-body-proposal.md`。设计未启用。性能数字仅列验证要求，无新增测量或速度保证。关节/机器人树不属于首版，独立多刚体与软体耦合属于首版。

设计公式独立FP64抽查（不是生产实现）：100组Jacobian/虚功/12维双body耦合矩阵检查，Jacobian中心差分最大绝对误差3.25e-10，虚功3.55e-15，对称性2.66e-15；500组θ∈[0,π]随机旋转，每组501点检查曲线二次上界、κ/8弦偏差、接受半空间，最大超界2.21e-16。结果在`results/multi-rigid-body-design/math-checks.json`。采样仅补充推导，不替代曲线覆盖证明或FP32验证。
