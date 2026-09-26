# 两线程local：独立数值对照

2026-09-26，按用户选择仅保留2线程/vertex-world。direct保留为生成和GPU校验基准；独立测试记录保留在此；正式运行时现已默认采用compact2，见[接入合同](../contracts/compact-local.md)。正式路径已保留最少6 blocks/SM提示及generic先提交顺序，资源与性能见[当前记录](full-pipeline-profile.md)。下文保留原独立基准用于数值对照，不代表正式路径计时。原独立测试约束见[实验合同](../contracts/static-schedule-storage-experiment.md)，数学仍采用原材料/接触公式。

128线程/block组织为8vertex×2worker×8world，两个worker分别装配偶数/奇数关联项，shared归并后只做一次3×3求解。每关联计算一次，FP32求和分组改变。材料表和几何紧凑FP16存储、消费处FP32运算、world数值独立；uniform邻点half4缓存由两个worker共享，generic共享中心坐标。每色uniform/generic两个分支并行，跨色顺序不变。

生成入口为`generate_compact_static.py` → `generate_compact_scale.py` → `generate_compact_cooperative.py`，最后一步固定2线程，不再提供worker/blocksize/tile方案开关。uniform和generic共享材料数学主体，已删除逐程序展开；direct仅作为源码转换基准和GPU对照。`scale`仅包装独立组件存储，不是另一求解器。

|每world顶点数，8world|direct基准|2线程local|
|---|---:|---:|
|6603|576.717 μs|341.504 μs|
|26412|1229.210 μs|1047.624 μs|

这是此前同次六组正常计时的中位数，范围仅冻结状态local八色，不含response/DAT/apply等；两档频率不同，不能按此推断高world规模极限。后一档是四个独立组件，仍8world。资源uniform/generic：111/96寄存器、各12 KiB shared、0spill，最大驻留16/20warp每SM。完整样本、资源、NCU单位及数值误差见[保留证据](coop2-results.json)。

清理后全部10个保留生成单元的TileLang/CUDA/cubin哈希与已验证构建相同，未重编。一次8world×6603GPU同状态回归：proposal最大差2.000888e−10m，非有限与零/非零不匹配均0；接触历史差0，ContactH最大差0.00048828125（峰值8079.524）。未做CPU物理解算、性能扫描或新的动态质量验证。

复现：
```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/generate_compact_static.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/generate_compact_scale.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/generate_compact_cooperative.py
# 仅缺失/过期时编译，复用已有hash一致产物：
bash scripts/build_compact_static.sh tables prior mirror apply uniform local-generic scale-uniform scale-local-generic coop2-uniform coop2-local-generic
bash scripts/check_compact_static.sh uniform-coop --coop-check-only
# 需要正常计时再移除 --coop-check-only；--coop-components 4为四组件工作量。
# NCU仅采保留版本，参数1或4为组件数：
bash scripts/profile_compact_cooperative.sh 1
```

检查适配器沿用已有small-table/contact-cache准备与GPU比较器，因此这些依赖保留。生产材料、接触检测、per-color DAT和交互系统不在本次删除范围。完整运行时已接入并通过有界GPU检查；动态抓取质量和最终吞吐目标尚未完成。运行时主状态布局与此独立测试不同，须单独计时。
