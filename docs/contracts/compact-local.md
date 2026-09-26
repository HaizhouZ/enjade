# 正式两线程local路径

2026-09-26，用户明确要求先将已选2线程local接入正式路径，再commit和全流程timing。正式路径名为compact2，作为Simulation默认。split只作原FP32数值对照，不自动回退。

1. 按拓扑/颜色兼容性划分world组；数值状态、材料和接触历史独立。构造统一材料程序、紧凑参数表和逐顶点binding；无CPU物理解算。
2. 每物理子步预测后准备材料prior与紧凑参数。预测DAT/apply后同步材料位置编码；每色apply同时写FP32状态和Q16，保留per-color DAT。
3. 每sweep动态搜索/接触几何/历史/CSR刷新完成后重新准备接触缓存。逐色基于当前Q/dual计算响应，处理接触出生/消失/分支变化；不使用capture固定接触列表或固定incidence数量。
4. 每vertex/world两个worker互斥装配关联项，shared归并后一次惯性及3×3求解。保留已验证FP16存储/FP32计算，不加阻尼、步长上限或材料替换。
5. 直接使用运行时主状态视图，不增加每色全状态转置。材料Q16和参数表仍跨world连续；主FP32状态/接触输入按现有运行时布局读取。此布局适配与原独立测试不同，需重新测量，不能继承单算子性能倍率。
6. 材料/rest修改、拓扑替换和reset使对应plan/编码失效并重建，CUDA graph同步失效。不同拓扑不得共用binding。编码非有限/溢出使step失败，不静默clamp。
7. GPU验证：同状态与同编码对照；逐色演化并保留原FP32误差量；动态接触新增/删除/材料编辑/替换/reset；至少包含cloth和tet及异构world。之后原抓布预算下运行完整substep并统计timing，不以capture成功代表抓取成功。

用户追加保留增加驻留warp：正式两线程local采用当前CUDA后端的最少6 blocks/SM编译提示，通过TileLang官方annotation表达；每vertex/world仍两worker，数值body与线程布局不变。两独立local分支先提交generic，再提交uniform，汇合后执行原DAT/apply。提示不承诺实际达到6个驻留block或特定提速；后端设置集中管理，不改变数值宏。

用户批准apply优化：FP32主状态在tile内按world连续读取和写回，片上转布局后向量写入跨world的Q16。预测apply更新全部顶点；每色apply更新集合为该色全部顶点与当前DAT全部候选端点之并集，候选成员集合随每次接触刷新清零/重建，不依赖AL接触是否激活。集合外顶点已满足Q=reference+D且Factors=1，保持原值。DAT全部贡献完成后才能apply；更新后D、Q、Q16一致并重置Factors。错误检查不依赖顶点0是否属于更新集合。材料/拓扑/reset仍走原失效规则。
