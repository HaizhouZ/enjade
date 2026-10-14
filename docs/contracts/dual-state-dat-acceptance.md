# 双状态DAT接受

2026-10-04用户授权。拥有当轮动态半径候选的接受准备、相对运动传播及anchor提交前的允许量；原生VBD不变。数学见[双状态DAT](../math/dual-state-dat.md)。

1. 接收冻结anchor、trial-anchor、原动态半径VT/EE候选及参考几何，输出soft逐顶点系数和rigid整body系数；不修改trial、物理prior、AL、摩擦、材料或候选筛选。
2. 在当轮候选几何生成之前初始化接受系数、活动计数及解析plane上限。每次从零接受量开始；plane上限先参与传播，不能发布后再缩小某个已被其他约束依赖的开启端点。
3. 候选通过原过滤并得到分离几何后，就地计算相对系数和第一pass，缓存系数并收集可能限步的活动候选。VT三组、EE四组跨侧端点条件完整参与；同一候选的端点限制先局部取min，跳过值为1的恒等原子写入。
4. 两类候选几何生成结束后发布候选count，再执行第二pass。每pass只读上一pass的开启接受量，闭合端点取全部关联限制的min；每一pass在数学假设下均可行，不要求等到收敛。固定两pass是几何接受预算，不增加物理substep或PCG outer。没有全局标量回溯或旧DAT兜底。
5. 若首次计算证明所有跨侧条件的gamma*g不小于闭合系数之和，则该候选在任何[0,1]接受量下均不限制，无需进入第二pass队列。其余候选完整保留。队列仅本次接受有效；队列排列只影响有限非负数min的执行顺序，输出须逐位确定。
6. soft沿原线段接受，rigid沿原旋转曲线保守接受；一个body的全部proxy共享一个系数，不逐点变形刚体。anchor只发布一次，不覆写trial。原解析plane最终检查为已参与传播的同一上限的幂等交集；后续physical geometry仍在新anchor刷新。

数值规则：

- 先用定向舍入FP32计算方向下界及跨侧投影下界，刚体曲线余项取上界。仅当有限非零法向下，每条条件均证明gamma*投影下界>=闭合上界时，直接缓存这些不限制的保守系数。
- 无法证明不限制时，按原FP64计算间隙、方向及曲线系数，向下转换FP32。若参考法向产生负跨侧投影或近零法向，以局部原点FP64最近点重算，再检查分离性。重算仍显著不分离、退化到无效分离法向或法向非有限，锁存status32，禁止发布anchor并报告失败。
- 初始负投影容差为8e-7乘max(一米对应的模型坐标数值,参与坐标绝对值)，按模型坐标单位计。此容差与FP32位置发布意味着本实现不是严格浮点全网格非相交证书；快速证书不得通过NaN或放宽容差。
- 若原gamma预算已保证的剩余间隙下界(1-gamma)*g不小于8e-7乘同一坐标尺度，则保留原间隙预算；否则从间隙下界扣除该发布舍入余量，再以非负剩余间隙计算预算。首次快速证明和FP64修复路径使用同一判据与余量。此措施避免反复接近后FP32位置发布把正间隙舍入为零；不改变物理接触厚度、不修复初始相交、不放宽status32的失效检查。
- 传播预算用定向舍入FP32：闭合系数之和向上舍入，gamma*g及非负开启贡献向下舍入累积，除法向下舍入。预算不小于闭合量时上界为1，可跳过除法。相对先前FP64预算，允许量有少量ULP差异，必须通过场景回归，不能声称全轨迹逐位等价。

执行与存储：

- 每world的soft顶点数加body数<=8192时，用至多64KiB shared双缓冲在world专属block内完成第二pass和系数发布；每pass之间使用显式block屏障。超过此静态容量使用原多block逐pass kernel边界，执行同一映射；这不是数值失败时的恢复路径。
- 几何准备保持跨候选并行，与独立数学测试共用准备/接受宏。工作区、活动索引及计数纳入batch capture/reset；图内无分配、host读取或CPU同步。不得跨outer复用上一轮系数。

验收包括共同平移、相向闭合、第三方限制、接触链、每pass可行性/单调性、FP64上界核对、融合与非融合一致性、候选排列确定性、W1/W8、刚体一致性，以及原抓取和sandwich。性能只用Nsight；准备融合到几何阶段后必须报告DAT全部子阶段，不能把剩余独立传播阶段冒充全部接受成本。

2026-10-05用户授权修复：生产与原移动平面实验入口统一为上述两pass。撤销额外的两侧平面预算分配，不增加传播轮次；原数学映射及安全假设不变。

2026-10-09 implementation permission: rigid separating normals may reuse a single
FP64 reciprocal of their common normalization denominator across components.
Keep FP64 closest-feature computation, degeneracy thresholds and FP32 output;
this is algebraic common-subexpression reuse, not an approximate normal or a
change to the admissible region. Validate floating-point outputs and accepted
endpoints before retaining the optimization.

Independent retained pair geometry may use one-warp blocks. Each pair still has
one owner and unchanged arithmetic, queue admission and acceptance; retain the
same total worker budget by replacing 128-thread/128-block geometry scheduling
with 32-thread/512-block scheduling (divided across worlds). This removes
cross-warp residency/tail coupling without adding logical pair work or buffers.

### Count maintenance fusion
The retained path may initialize candidate/contact counters in the same launch as
relative-acceptance vectors, and may reset contact counters in the slot-clear
launch. Neither resets overflow/status bits or cached query sizes during contact
refresh. For compact relative acceptance, publish the completed candidate count
in the acceptance kernel; all count consumers run after that kernel. This changes
launch boundaries only; planes, pair budgets and monotone passes are unchanged.

### Same-state filter/geometry handoff (2026-10-13 authorization)
Candidate filtering may immediately consume its loaded coordinates in the existing pair geometry/first-pass computation. Preserve queue publication for later accepted-anchor physical refresh, all candidates/status checks, exact relative-acceptance expressions and completed first-pass-before-second-pass ordering. Do not reuse geometry after anchor or trial changes. No additional candidate index or materialized numeric handoff is required. Adoption requires complete candidate/acceptance and trajectory oracles plus whole-path performance improvement.
