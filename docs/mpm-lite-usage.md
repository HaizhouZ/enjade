# MPM 当前状态

独立网格 VBD 已删除。MPM 材料及粒网传输位于 `model/`，通过直接网格 BSR 装配接入唯一 PCG，与 FEM 和刚体联合推进。运行前需要构建匹配当前源码的 AOT 内核。

MPM 接触使用共享的物理力互补接触：默认 `fb`，也可选择 `ContactSettings(normal_form="minmap")`。

接触采样点使用单个网格面的四角双线性位移，保留初始几何偏移。弹性体使用输入的材料表面，液体和砂使用粒子接触采样；这不是提取占用体素外壳。材料梯度/历史仍使用 Lite 中心传输；粒子接触模式的位置采用 DAT 接受的采样位置，速度等于本步接受位移除以 dt。

历史视频不代表当前接触离散的验证结果。测试及实测时长见[工作记录](records/repository-structured-inputs.md)。

参见[组件合同](contracts/mpm-lite.md)。
