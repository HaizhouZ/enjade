# Baseline compact2 local

唯一 local 实现：每顶点两个 worker，按既有关联顺序分配材料与接触工作，合并原力及完整 3×3 Hessian 后执行原求解分支。保持逐色位置快照，原非线性材料即时装配，禁止改成冻结材料或 Jacobi。

拓扑和材料程序在模型构建/修改时准备；同色按关联程序分组。参数表采用既有 FP16 编码及尺度，消费时 FP32 运算。数值不能因为相同拓扑而跨输入共享。几何、材料和 prior 按原生命周期更新，不跨子步使用旧 prior。

GPU local 使用既有两分支调度、六 block 驻留编译提示和 generic 优先提交。两分支独立读同一色入口快照，DAT 在全部 local 完成后读取提议。不重新调参；源码重构保持数值与调度语义。

接触响应与 slot/plane 所有者提供的数据一致；接触 H/Previous/Response 缓存继续属于 baseline。apply 只写当前色及 DAT 端点，预测 apply 覆盖全部顶点。参数修改使材料计划/图失效；拓扑替换重建所有绑定。

[总流程](runtime.md) · [接触存储](contact-storage.md) · [数学](../math/per-color.md)

禁止运行时手写 codegen、AST 改写与源码拼接。各阶段直接定义参数化 TileLang `@jit` / `@T.prim_func` / `@T.macro`；拓扑规划只生成数据，不生成程序文本。保留上述数值、布局及顺序，参数化必须覆盖换模型、材料编辑和各 batch 尺寸，不以固定场景快照替代实现。

源码接口：材料宏接收具名的单元、材料和局部方程结构，不再携带废弃缓存/装配模式参数。结构仅用于 TileLang 构建期组织 buffer；不增加设备打包、拷贝或改变 GPU 存储布局。
