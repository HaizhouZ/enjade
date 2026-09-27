# Vocabulary

|term|definition|owner|
|---|---|---|
|baseline|compact2 双线程 local＋slots＋nonlocal 的唯一保留实现|runtime|
|substep|一次物理时间推进，包含指定次数的 sweeps|runtime|
|sweep|按固定颜色顺序完成一轮 nonlinear GS、逐色 DAT 和原 dual|runtime|
|local|当前色各顶点即时材料/接触装配和 3×3 更新|compact-local|
|slot|拥有完整 self-contact 身份与持久状态的记录|contact-storage|
|DAT|原逐色 displacement truncation，不是 CCD|per-color math|
|canonical|按 primary 分组的权威搜索缓存|runtime-search|
|physical prior|本物理子步入口位置，区别于每轮 reference|runtime math|

不再使用已删除实验的名称标记运行路径。
