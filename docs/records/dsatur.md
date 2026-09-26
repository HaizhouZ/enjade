# DSATUR 染色结果

2026-09-26。**当前 native-compatible 图上8→7色；DSATUR加均衡使准备好的sweep耗时下降8.83%。原始DSATUR单独没有提速。** 独立实验，默认未切换。

`coloring.py`使用标准库heapq：优先最大饱和度，再最大静态度，再最小vertex ID；过期堆项惰性丢弃。均衡是独立后处理：只向合法的已有颜色移动，且源颜色至少多两个顶点；颜色计数平方和严格下降。没有随机种子扫描、改变材料或手调warp。现有`design_colored_pipeline.py`已有空间tie的类似设计审计，本次没有把DSATUR本身冒称新算法。

图必须分清：当前native输入允许弯曲对侧同色，以颜色入口快照计算；兼容图采用triangle/tet clique。严格图额外把完整弯曲四点连成clique，当前Model Builder的默认静态degree greedy使用此规则。动态接触/DAT仍按原快照/更新处理，不塞进永久拓扑图。

|图|静态degree greedy|DSATUR|原capture|
|---|---:|---:|---:|
|native-compatible，22,160edges|9|7|8，合法|
|完整材料严格图，34,628edges|10|8|8，但有5,669条冲突边|

不把两种图混成同一种算法收益，也不声称7色最优。下述GPU测试只针对兼容图。

8world、6603vertices/world，原fixture、原contact-cache TileLang核心，8world材料数值各自独立。每次50sweeps，5组轮换顺序计时，所有样本保留。

|染色|每色顶点数|每sweep local blocks：总/非空|local链路/μs|含DAT/apply的sweep/μs|
|---|---|---:|---:|---:|
|原8色|796–875|440/415|387.25|467.56|
|原始DSATUR 7色|24–2978|1309/417|385.97|470.75|
|均衡DSATUR 7色|943–944|413/413|360.08|426.25|

两种计时均摊一次GPU表/接触缓存准备；第二列时间范围额外包含每色所有DAT/apply。50轮含DAT/apply为23.3779→21.3125ms，耗时下降8.83%，吞吐增加9.69%。不含search、dual、积分、初态reset，**不是完整动态substep吞吐**。每50轮dispatch从1602降至1402；local块总数440→413。原始DSATUR增加大量空块，抵消减色收益，故均衡不可省略。新local二进制126registers、原133，均无spill/shared20KiB；这是整体实现对照，不能把全部收益单独归因于少一个颜色。

构造成本：建兼容图39.2ms，heap染色25.7ms，均衡51.4ms（4passes、3865moves）。后续小表窗口构造原185ms、均衡181ms，拓扑plan及upload未单独计时。它们只在拓扑/相应静态版本变化时执行，不在每sweep重建；若因撕裂频繁重建，这些成本必须摊销，尚无增量染色实现。复用原8色packed buffer容量，重建color IDs/offsets、update ranges、local jobs/窗口/接触颜色表；所有字段与新pack逐项核对，未修改其它物理输入。

GPU验证：固定同一Q，遍历每套颜色但不apply后，全部顶点proposal与原8色**bitwise一致**；说明没有漏算、重复更新或材料/接触贡献丢失。随后按各自颜色执行完整local→DAT→apply，在5/10/20/50轮检查；无非有限值、无非正tet体积，Q=reference+D误差0。所有物理诊断在GPU计算；host仅构图/校验拓扑和汇总输出。

|轮数|均衡版与原版最大坐标分量差/mm|坐标分量RMS差/μm|原/均衡最小体积比|原/均衡最大固定接触depth/mm|
|---|---:|---:|---|---|
|5|0.0621|1.256|0.60589 / 0.60786|0.1803 / 0.1770|
|10|0.0688|1.042|0.60864 / 0.60964|0.1855 / 0.1827|
|20|0.4745|1.959|0.61175 / 0.61239|0.1883 / 0.1833|
|50|0.0296|0.714|0.61653 / 0.61729|0.1923 / 0.1840|

depth按已有contact法则中的params[5]−n·ΣwQ计算，仅是固定接触几何下的量，不等于重新检测后的真实最大穿透。改色改变迭代次序及每轮DAT次数；完整弯曲stencil中有同色顶点的数量由9244变为12638（原始DSATUR为16614，共17816个）。尤其第20轮存在0.4745mm局部坐标差，不能把相似RMS或第50轮的小差异当作动态等价或收敛更快。未做完整抓取/撕裂运行，默认采用及同精度收敛收益仍待验证。

复现：`PYTHONPATH=src .venv/bin/python scripts/audit_dsatur.py`；对raw/balanced各执行`build_dsatur.sh <variant> cache-local`及`cache-response`，`build_dsatur.sh original metrics`；`bash scripts/check_dsatur.sh`。`--quality-only`补充同预算位置对照，不重跑/替换已有计时。构建cu/cubin SHA256绑定；沿用1500MiB、2.5GiB主机保留和GPU看门狗，串行执行。紧凑数据在`dsatur-results.json`，完整原始输出在`results/dsatur-{audit,gpu}.json`。
