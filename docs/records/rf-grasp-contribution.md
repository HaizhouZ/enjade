# RF 对抓取贡献的辨识

日期：2026-10-02。用户请求：量化 RF 在抓取成功与否中的贡献，辨识消除了什么残差，解释为什么无 RF 的 20×5 抓不起来。

## 检查项

- [x] 当前版本、同材料、同 20×5 预算，从第 0 帧比较 RF on/off 的 204 帧抓取。
- [x] 同一个冻结的实际抓取方程，比较 RF 与无 RF 的方向及残差消除；量化保留方向上的投影和二次模型下降。
- [x] 对照夹持法向力、接触持久性、抓取高度，区分线性残差收益与最终抓取结果。
- [x] 记录重复性、已知翻转/物理残差限制，结论不预设 RF off 必败。

## 范围与依据

仅诊断，不修改生产算法、合同、材料参数。读取 `docs/contracts/local-pcg-residual-forwarding.md`、`docs/math/residual-forwarding-experiment.md`。RF 是当前切线下的一维方向复用，不是残差累加。

基准 `configs/grasp/high-stiffness-v1.json`：单 world、6603 顶点（布 5625，手指各 489），dt=1/120，outer20，inner5，动态半径 DAT，无粗修正。RF on 每 outer 为 1 次 recycled action + 4 次 PCG；RF off 为 5 次 PCG。

## 执行证据

完整对照使用 `scripts/simulate_dual_local_pcg.py --output results/rf-grasp-contribution/{on,off}-{1,2,3}`，分别传 `--residual-forwarding` / `--no-residual-forwarding`。结果如下。

## 用户追加：寻找夹持失稳临界点

用户确认需要“夹持由成功变失败的临界状态、力与残差”，不是最小迭代预算。追加同前缀完整状态的分叉实验：在不同帧开始启用 RF，保持材料、dt、20×5、DAT/AL 不变；每次支路结束恢复原前缀。需要区分具体轨迹的可挽回时间边界与通用法向力阈值，不能用后者替代前者。

- [ ] 找到失稳前后具体帧/outer、双侧力、残差及几何状态。
- [ ] 同一状态分叉，验证 RF 仍可挽回与不再可挽回的边界；不预设单调性。

新增诊断 `scripts/audit_rf_switch.py` 保留原非 RF 装配核并分别捕获原生 RF on/off 完整 graph；所有物理数组共用，分叉用完整快照恢复并逐字节验证。首次两个启动缺失 manifest 的 `no_graph` / `audit_frame` 字段，在初始化前失败；补齐诊断参数，不影响生产。

### 全程重复对照

相同输入哈希，3 次 RF on 与 3 次 off。从结果看 RF off 并非必定掉落：on 的保持成功为 3/3，off 为 2/3；原物理验收（加上翻转与根部误差门槛）on 为 2/3，off 为 0/3。不能把三个样本比例当总体成功率。

| run | 保持最低布片高度 mm | 双侧接触帧 | 最大翻转数 | 验收 |
|---|---:|---:|---:|---|
| on-1 | 220.543 | 49/49 | 25 | fail |
| on-2 | 246.421 | 49/49 | 0 | pass |
| on-3 | 245.287 | 49/49 | 0 | pass |
| off-1 | 195.789 | 49/49 | 8 | fail |
| off-2 | 5.346 | 0/49 | 9 | fail |
| off-3 | 156.339 | 49/49 | 29 | fail |

off-2 左侧力在 frame122..126 为 5.441/3.662/1.639/0.862/0 N，首次翻转在123，双侧接触在126变成单侧。这里只是观测，尚不是通用摩擦承载阈值。

### 冻结方程证据

`scripts/audit_rf_grasp.py` / `results/rf-grasp-contribution/frozen-1`，9 个真实帧各 20 outer；同 A、b、块逆，RF 用生产内核，非 RF 参考用 FP64 递推+生产 FP32 矩阵作用。观察帧独立 eager 重放，恢复原 graph 轨迹；重放和 graph 最大位置差 0.00746 mm，不冒充 graph 精确内部遥测。

排除 frame1 与每帧 outer1 零历史，共152个冻结系统：RF 的二次模型下降相对无 RF 五次 PCG 的中位比值1.323；152/152均更大。残余 r^T M r 中位比值1.133，欧氏范数中位比值1.041——不能说 RF 普遍降低残差范数。沿保留方向 e 的剩余可下降量 `(e^T r)^2/(2 e^T A e)` 的 RF/off 中位比值4.18e-14：RF确实消除了该方向的模型梯度，而不是所有竖直或低频残差。RF seed 自身贡献了最终模型下降的中位17.91%。后期该方向欧氏范数平方的约86%–99%在布上，尚不能据此认定是低特征值模态。

## 同前缀分叉与局限

`switch-3` 捕获非 RF graph 时，诊断切换器没有恢复原核的一元素 RF dummy 参数，ABI 校验拒绝，未形成轨迹。修复切换器的参数绑定；生产代码未改。`switch-4` 在晚启用 RF 的支路触发容量溢出，前六条支路已保存；后来加上逐支路异常记录/快照恢复，保证一个失败支路不终止整组诊断。

`switch-5` 完成主轨迹及9条支路。未开 RF 的前缀，frame126 首次帧末翻转，frame139 首次丢失左侧接触，保持阶段0/49。frame122 开 RF 的支路保持49/49但有19个翻转；frame123/124/126/128 开 RF 的支路最终均失去双侧夹持。但是112成功保持、116/120/121失败、122又能保持，且各支路均未通过完整物理门槛。因此122/123不能称为已验证的单调或物理成功临界点。

同入口 eager 帧比较中，首次 outer 装配 RHS 一致；on/off 后续 outer 的几何/AL演化不同，不冒充同冻结方程。观察 `switch-5` frame123..126：首次装配 RHS L2 为41.23、222.77、548.23、1493.35 N；frame126 无 RF 最终线性残差约0.95 N，其中手指约0.90 N，而 anchor 仍有2个翻转。只有求解后线性残差很小不足以说明下一步/提交态健康。

`stages-1` 补充阶段追踪，得到一条**无 RF 也通过完整物理门槛**的204帧轨迹：保持49/49、最低布片242.28 mm、帧末无翻转/根部误差。不能再宣称 RF 是当前20×5成功的必要条件。该成功轨迹 frame116 的预测 trial 最小J=0.396，旧anchor J=0.758，首次DAT后anchor J=-0.394；后续outer恢复，帧末有效。因此“DAT中间出现翻转”本身也不是失败充分判据。不得把不同运行的阶段迹线拼成同一条因果链。

## 摩擦受限的早期窗口

`friction-1` 完整204帧，加逐侧接触乘子、相对切向运动和阶段残差。结果为失败：保持仅2/49帧双侧接触，frame158丢失一侧，帧末翻转首次在125（此前按偶数帧取样误报126，逐帧核对已更正）。图 `results/rf-grasp-contribution/critical-window.png`。

对每个当前带载布-指接触定义 u=||λ_t||/(μ λ_n)，μ=1.6。表中接近上限的载荷占比是 Σ[λ_n·1(u≥0.95)]/Σλ_n；0.95仅诊断阈值，不是新增求解规则或声称的物理临界值。切向运动按当前接触权重投影本帧位移差，再按λ_n加权；包含柔顺接触允许的相对运动，不能冒充精确无滑移约束残差。

| 帧 | 左法向力 N | 右法向力 N | 左近摩擦上限载荷占比 | 左相对切向运动 mm/帧 | 帧末翻转数 |
|---|---:|---:|---:|---:|---:|
| 116 | 9.800 | 7.650 | 2.3% | 0.031 | 0 |
| 117 | 9.352 | 6.767 | 3.1% | 0.169 | 0 |
| 118 | 9.313 | 7.333 | 13.4% | 0.370 | 0 |
| 119 | 7.867 | 6.855 | 30.6% | 0.692 | 0 |
| 120 | 6.800 | 5.835 | 71.6% | 0.462 | 0 |
| 121 | 6.611 | 5.622 | 74.7% | 0.180 | 0 |
| 122 | 6.787 | 5.873 | 71.7% | 0.177 | 0 |
| 126 | 4.196 | 7.107 | 63.4% | 0.426 | 2 |

这条失败轨迹的早期转变窗口是117–120：相对运动先明显增加，随后多数承载接触接近摩擦锥边界，早于帧末翻转和接触彻底丢失。不是“全局 μΣN 刚好低于布重”的阈值；总力不能表达接触的局部分布和瞬态材料负载。仅凭此时间先后尚不能证明唯一因果或通用临界力。

相同 frame116 入口，只对这一帧开 RF 的 eager 对照：最终手指线性残差0.69960→0.55768 N（-20.3%），布0.18838→0.14364 N（-23.7%），r^T M r 为2.9782e-5→1.9855e-5 J（-33.3%）；左/右法向力9.824/7.649→10.473/7.956 N，右近摩擦上限载荷占比29.1%→19.0%。左侧本帧切向运动反而0.0309→0.1107 mm，不能声称 RF 所有局部运动都更小。

到 frame120，同入口 RF on 的左法向力6.813→7.384 N，但总线性残差0.6404→0.7098 N，左切向运动0.4914→0.5760 mm；RF未在该帧逆转已经出现的运动。支持的结论是方向复用会改变预紧力建立和摩擦余量；不支持“开RF必成功”或“残差降到某个统一标量就一定成功”。

## 验证与未解决事项

仅新增/复用诊断脚本、记录与结果；生产文件无diff。`ruff check` 和 `git diff --check` 通过。所有GPU任务顺序执行，未报手工timing。同前缀分叉的物理数组快照逐字节恢复验证通过；阶段观察为丢弃的eager分支，不作原graph精确遥测。原冻结审计输出沿用旧harness的通用caveat提到端点装配，但其每帧endpoints明确无该操作；已为后续调用参数化harness并修正文案。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| RF-01 | medium | “20×5无RF必定抓不起来”的前提不成立 | on/off3次及stages-1无RF完整通过 | 后续将RF收益表述为预算内方向/稳健性收益，不作必要性结论 | done | |
| RF-02 | high | 同输入不同fresh运行轨迹差异明显，晚启用RF的成功/失败非单调，未得到可复现的单一临界力或outer判据 | switch-4/5、stages-1、friction-1；已定位117–120早期摩擦受限窗口 | 后续需在保存的同一完整状态上重复分叉，联立局部摩擦裕量与非线性/提交态误差验证判据；不要靠残差范数或总压力划线 | open | |

## 确定性修复（2026-10-02，用户授权）

用户要求检查为何同输入时而成功时而失败，并把算法变成确定性的。此次明确授权修复生产实现；保持材料、接触/摩擦/AL数学、DAT几何、预算不变。

- [x] 定位首次分歧的阶段及具体非确定写入/归约来源。
- [x] 更新相关合同，修复生产路径的确定性，不以固定随机种子或只检查成功布尔值代替。
- [ ] 固定输入、同GPU/编译环境，验证重复graph与独立fresh运行的完整204帧位置/速度/按身份对齐接触历史一致。
- [x] 检查共享VBD路径与多world，报告性能影响及剩余范围。

已读取 runtime-search/contact-storage/nonlocal-pipeline/dual-state-local-pcg 合同、原RF数学与记录。首次逐帧比较旧输出：RF on 两次在frame43开始分歧（最大0.001103cm），off在frame42（0.0001234cm）；不是直到后期滑移才发生的差异。接触CSR以atomic_add分配邻接顺序，local和PCG action按该顺序浮点累加，属确定性候选来源；尚需实测验证是否还有其他竞态。

### 接触累加顺序修复

同一完整frame43入口重放3次：修复前graph末位置相差约0.00012 cm。eager分段对照第一次物理分歧前，refresh的接触集合/按身份对齐几何和历史一致，只有CSR顺序不同；紧接着trial_step位置差9.54e-7 cm。新增按完整身份(kind,left,right,corner)排序的CSR发布，保留并行队列/slot分配，修复后该帧graph末物理状态与按身份接触逐位一致。排序按顶点独占写，无浮点重排近似阈值，无接触删减。CSR previous系数在原scatter中全部清零，不携带需同序搬移的旧状态。

首次阶段审计在trial_step误用了上一outer的control[1]，从废弃Rows尾部读出伪重复身份；refresh与anchor_accept阶段没有重复键。已修正诊断在refresh/trial_step读当前发布的contact_count，该现象不是生产接触重复的证据。

### 用户追加：5×10 + RF、高初始接触刚度

先跑的5×10、RFon、100 N/m两次204帧，q与trial全部逐位一致；两次保持49/49但56个翻转、根部最大误差28.399mm，物理验收失败。不能把布片未落地称为通过。

用户进一步强调高初始接触刚度。日志明确此前高值为1600 N/m（historical-evidence.txt:106）。新增独立profile `grasp-high-stiffness-k1600-v1`，只将初始contact stiffness从100改为1600 N/m，预算5×10，RFon；几何、布料、手指、betaSI10000、阻尼/摩擦/dt保持。未覆盖原基准配置。

高初始刚度两次完整结果 `results/grasp-determinism/5x10-rf-k1600-{1,2}`：q和trial全部204帧逐位相同；保持阶段0/49双侧接触、最低布片0.451289mm、末帧0.458674mm、最大翻转16、根部误差0。两次均失败，物理输入哈希 `73eb3c8b6e387d25ab1141a9498192bd4c0dddeb21edc837a37f319579c98185`。视频在run1的grasp-full-204.mp4。没有为求通过继续修改材料或预算。

原20×5、100N/m、RFon两次完整复跑q/trial也逐位相同，均失败：保持0/49，布片最低75.027mm，最大翻转20。完整比较在 `results/grasp-determinism/full-trajectory-repeatability.json`。排序只改变此前未定义的累加次序，不应选择某个次序来追求偶然通过；抓取本身的不足继续保留。

单元回归 `tests/grasp/check_contact_order.py`：1/8 world，独立随机slot映射/邻接置换，空/单个/高达512项邻接、完整大整数身份与corner，并进行3次graph重放，CPU字典序参考和未修改区域逐项验证通过。

`ordered-verified` 同frame43完整入口，3次graph与3次eager分段重放：所有被测阶段的q/trial、按身份接触数据和CSR顺序均无差异。原导出按slot顺序做numpy浮点求和导致报告末位不一致（例如12.3925228与12.3925219 N）；`World.contact_snapshot()`现按完整身份排序导出所有关联字段。这是只读诊断修正，GPU状态不变。

### 多 world 与共享路径验证

`results/grasp-determinism/pcg8/report.json`：8 world、2 outer×5 inner、RFon，从第0帧推进至frame43入口，然后完整状态恢复重放3次graph与3次eager。每个world的位置、trial、速度、按身份对应的接触几何/权重/历史均逐位一致，各eager阶段没有差异。`vbd8/report.json`：相同8 world场景、原生VBD 2 sweeps，frame43同状态3次graph重放，位置、速度、按身份接触数据与只读导出均一致。以上是共享路径与批处理的确定性回归，不冒充完整204帧的8world性能或抓取验收。

验证范围：独立fresh完整204帧直接保存并比较了anchor与trial；速度和完整接触历史在上述同帧重放中逐项验证，尚未保存两次fresh运行全部204帧的这些历史。因此全程历史逐位检查项暂不勾选，也不承诺跨GPU/编译器逐位一致。

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| DET-01 | high | 非确定CSR邻接顺序改变FP32累加并引起轨迹分歧 | 同frame43先refresh顺序变、后trial变；完整身份排序后W1/W8重放与W1三组204帧位置重复均一致 | 按身份固定累加与导出顺序；继续保留物理失败证据 | done | 用户明确要求把算法变成确定性的 |
| DET-02 | high | 高初始接触刚度5×10+RF未能夹持，且仍有翻转 | k1600两次完整运行一致：双侧接触0/49、最大翻转16 | 保留失败，后续需独立定位物理不足，不通过挑选顺序制造通过 | open | |

### Nsight 性能检查

`nsight-5x10.nsys-rep` 使用 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node` 采集完整高初始刚度5×10+RF运行。SQLite仅统计graphNodeId非零的`order_contacts_kernel`，排除5次初始化调用：204帧共1020次排序，平均259.065us、中位68.705us、p95 879.602us、最大2119.840us，累计264.246ms，即平均1.295ms/帧。此数是新增排序kernel的GPU执行时间，不是端到端净增加量，也不是8world性能。排序在高接触度阶段明显偏贵，不能宣称确定性无开销；当前插入排序存在后续优化空间。数据在`contact-order-nsight.json`。

本次profiling同时是第三次fresh204帧高刚度5×10运行：q/trial与先前两次逐位相同，验收仍失败。内核重命名和诊断导出规范化没有改变物理轨迹。

`ruff check`覆盖修改的生产文件、排序单测和重放诊断，`git diff --check`均通过。本轮未commit。未将失败的抓取或尚未完成的全程速度/历史逐位审计标为完成。

## 最小改动复用接触排序（2026-10-02）

用户要求把排序前移/复用，明确“最小改动，不要另起炉灶”。沿用现有slot出生/退役标志Control[:,3]和原CSR，不新增候选预规划、缓存或存储。

- [x] 接触集合不变时保留原有序CSR；发生出生/退役时按原流程重建排序。
- [x] 保持每轮几何、AL、DAT和ContactPrevious清零行为，不修改物理预算。
- [x] 验证冷启动/变更/复用及1/8world排序回归；同输入完整204帧与原有序结果逐位比较。
- [x] Nsight报告实际性能，不预设clean比例或收益。

现有publish_geometry只在new时写Ids；几何接受出生时置Control[3]，retire同样置位，每轮clear清零。该标志已用于原hash表重建，复用其精确语义，不以接触数相同替代集合相同。数学方程、固定身份顺序与累加次序不变。

实现仅在原scatter的CSR写入处、原排序入口加入已有出生/退役标志判断，并传入已有Control；未增加存储、kernel launch或新搜索路径。系数清零仍覆盖当前全部邻接，几何、prefix、AL、DAT保持。

验证：排序单元1/8world通过，包含同一次graph中部分world clean、部分dirty；独立slot置换、大身份、空/512度邻接、clean不写入均验证。`5x10-rf-k1600-reuse`完整204帧anchor/trial与原排序版本逐位一致。`pcg8-reuse`三次graph和三次eager、`vbd8-reuse`三次graph均无重复差异；两者与改前对应frame43末的位置/速度/按身份接触历史哈希也全部相同。

Nsight同一204帧场景，1020次排序kernel（clean仍有graph启动但直接返回）：累计259.706ms、平均1.273069ms/帧；改前264.246ms、1.295324ms/帧。单次比较只下降约1.7%，接近运行波动，不能宣称显著收益或排序成本已消除。细节`contact-order-reuse-nsight.json`；不擅自扩大为新候选邻接或逐顶点dirty维护。物理验收仍失败且与改前一致。`ruff check`、`git diff --check`通过。

### 排序复用率实测

用户追问收益为何很小。只读device探针在原order调用处记录已有Control[3]，原graph全程204帧，未修改物理或发布逻辑。1020轮中变更标志置位811轮、未置位209轮；anchor与原有序版本逐位一致。完整统计`contact-order-reuse-frequency.json`。因此现有world级出生/退役标志复用粒度过粗，候选缓存不变也不意味着当前激活接触集合不变。这一最小改动不能把排序移到候选预规划阶段，更没有消除每轮大部分重排。

## 增量接触排序（2026-10-02）

用户在最小改动要求下明确授权“增量排序”“改”。只修改现有slot/CSR发布，不引入新的搜索、材料、DAT或求解路径。

- [x] 持续接触保留顺序、退役删除，只排序新增邻接并合并；支持slot同轮复用和CSR区间迁移。
- [x] 不增加kernel调用，整数工作区纳入原snapshot/reset生命周期。
- [x] 冷启动、无变化、删除、新增、槽复用、1/8world、完整204帧逐位回归。
- [x] Nsight测量新排序及整体发布成本，保留物理失败结果。

设计：slot/corner保存上轮CSR绝对位置；出生清为-1。原prefix tiles保存旧offset、清空survivor工作区。原scatter把持续项按旧位置写工作区，把新增项写独立区；原order按旧位置线性压缩存活项，只排序新增项并反向合并到当前CSR。原kernel边界保证跨block可见性，无读写重叠竞态。数学累加顺序仍是完整身份字典序，不改变任何FP32算术。

### 增量实现与初步验证

生产改动限定为ContactSlots整数状态、birth清rank、原tiles/scatter/order的发布实现及其绑定。额外状态为rank(4cap)、work(8cap)、old_offsets(n+1)个int32；本场景约0.775MiB/world。无新增kernel调用；状态使用contact_slot_命名前缀，原graph捕获保存恢复和reset重建覆盖。第一次单测编译发现合并输出使用不可变TileLang变量，改为显式T.alloc_var；随后测试通过。

`tests/grasp/check_contact_order.py`现在验证真实tiles/scan/scatter/order串联：1/8world，273个顶点跨prefix分块，512个slot，空/高邻接度、6轮冷启动/删除/新增/复用/混合clean/全部清空，每轮3次同入口graph重放；结果逐项等于CPU完整身份排序，rank和ContactPrevious清零均正确。

`5x10-rf-k1600-incremental`完整204帧anchor、trial与原有序结果逐位相同；物理失败不变。Nsight结果`contact-order-incremental-nsight.json`；query按graph kernel时间顺序取order_contacts之前3个kernel，校验名称和grid确为tiles/scan/scatter。以下是GPU kernel执行时间按204帧平均，不是端到端frame latency。

| 阶段 | world标志复用 ms/frame | 增量 ms/frame |
|---|---:|---:|
| tiles（包含整数工作区准备） | 0.006570 | 0.007582 |
| scan | 0.005783 | 0.005867 |
| scatter（包含存活/新增分流） | 0.018927 | 0.021357 |
| order | 1.273069 | 0.185006 |
| 接触发布合计 | 1.304348 | 0.219813 |
| 整个graph kernel合计 | 8.215975 | 7.256163 |

两次全程graph kernel调用数都是123216；发布合计降低83.15%，排序降低85.47%。整个graph计时包含其他kernel波动，不能把其差值全部归因于排序，也不宣称抓取物理问题已解决。

### 原生VBD预测边界修正

第一轮增量实现的PCG8全部hash回归通过，但VBD8同帧重复不一致。查到原生prediction的旧临时contact prefix/scatter会覆写同一packed CSR；初版从该CSR读取old_offsets是错误的。改为持久保存上次slot发布的offsets，另存当前发布读快照；clean轮也从slot保存的ordinal恢复CSR，而非假设打包输出未被预测覆盖。仍沿用原4个发布kernel，新增offset快照n+1个int32。单测增加每轮故意污染packed offset/邻接的检查。该失败保留在vbd8-incremental/report.json，不当作通过结果。

### 最终版本验证

带预测临时CSR隔离的最终版本：1/8world单测通过（每轮故意污染packed CSR仍与CPU排序相同）；`vbd8-incremental-verified`三次graph、`pcg8-incremental-verified`三次graph+三次eager全部无差异，且每个被测阶段的位置/速度/按身份接触历史与改前对应重放hash一致，详见`contact-order-incremental-verified-regression.json`。`5x10-rf-k1600-incremental-verified`204帧q/trial与原有序版本逐位一致。

最终Nsight `contact-order-incremental-verified-nsight.json`：tiles/scan/scatter/order分别0.008012/0.005725/0.023057/0.176879 ms/frame；发布合计0.213673 ms/frame，较1.304348降低83.62%。graph所有kernel合计7.154475 ms/frame，改前8.215975；两者均123216次graph kernel执行。排序下降86.11%。均为单world、5×10、RF、k1600、dt1/120，204帧平均GPU kernel执行时间，不是端到端延迟。8world只报告正确性回归，未外推该性能收益。最终额外整数存储(12cap+2(n+1))*4=839264B/world，约0.800MiB。

原生预测覆写缺陷已修复并验证；增量排序任务完成。抓取失败DET-02仍未解决，本轮无物理/参数修改。ruff check/format和git diff --check通过，未commit。
