# Newton AVBD cloth sandwich 对照实验

用户2026-10-03授权此独立实验。不得改变VertexLab或Newton生产实现。输入从已失败的sandwich-20x5/model.npz读取，不能重建成不同刚度的布。

1. 用本地/home/harper/Apps/newton的SolverVBD(particle_avbd=True)及内部刚体AVBD。明确这是本地软体AVBD扩展，记录Git基点和已修改源文件哈希，不冒充官方默认软体算法。
2. 保留121布点、三角拓扑、质量、原native膜/弯曲系数（包括当前未修正的弯曲映射）、两动态箱质量/惯量/初始姿态、地面、重力、dt=.01s，运行100步，无额外物理substep。两组均20个AVBD sweeps；它不等价于20×5 PCG计算预算。
3. 接触alpha=.95、beta=1000、gamma=.99、接触及材料阻尼0、radius=.0005m、margin=.01m，两组均开启自接触。第一组显式particle_avbd_k_start=1600、rigid_contact_k_start=1600；第二组省略这两个参数，以该本地实现的默认100运行。默认指初始刚度，非其他全部参数默认。
4. Newton原生解析box/plane和full-surface rigid-soft contact，原生DAT及多色GS；每sweep更新自碰撞，软刚碰撞按原生每物理step调用CollisionPipeline，不伪装为VertexLab逐outer更新。用输入适配设置软刚接触mu：布-箱1.5、布-地.4（覆盖Newton材料平均后的结果），自接触1.5；不修改力/切线公式。刚-刚使用Newton原生材料混合、零shape margin，不能宣称与VertexLab图元接触半径完全等价。保留各自原生接触集合，不人为去重或匹配接触数。
5. 保存每帧实际接受位置和刚体姿态、材料/质量匹配断言、接触数、形变和地面/箱体穿透观测。保存全部运行失败或非有限状态，不能把仅有限当作成功。渲染同尺度并排视频/形变图，失效后不得延长VertexLab轨迹冒充模拟结果。

仅实验路径；没有生产采纳或修复授权。比较可确定该场景在两种初始刚度下的Newton行为，不能单独分离碰撞表示、更新频率、DAT及全局/局部求解的因果贡献。
