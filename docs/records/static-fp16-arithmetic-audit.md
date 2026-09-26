# FP16直接乘与FP32累加核实

2026-09-26。本次只做规格、本地TileLang源码和既有编译产物核验；未编译新kernel、未运行CPU物理或GPU测试，生产默认不变。

## 已核实

当前RTX 4060 Laptop为sm89。本地TileLang的`cuda/op/gemm/gemm_mma.py`将A/B和accumulator类型分别传给`TensorCoreIntrinEmitter`；`cuda/intrinsics/macro/mma_macro_generator.py`保留各自类型并生成MMA。自带`tools/pass_visualizer/examples/gemm_relu.py`已经示范FP16 shared A/B、FP32 fragment及`T.gemm`。因此TileLang能表达直接混合精度矩阵乘加，无须提前将输入tile转成FP32；这项源码证据不等于新local已生成HMMA或已经加速。

|路径|当前硬件/源码结论|对本实验的含义|
|---|---|---|
|FP16 A/B、FP32 C/D 的MMA|sm89支持，TileLang有对应路径|可作为合适矩阵收缩的候选|
|普通标量`fma.f32.f16` PTX|要求sm100+，当前sm89不支持该PTX|不能承诺每项scalar乘加直接替换；不外推为对全部未公开SASS能力的断言|
|FP16乘/累加后转FP32|中间结果已经half舍入|不等于用户要求的FP32乘积/累加|
|当前index-only几何读取|global→shared已有128bit载入，之后shared half→float→FP32材料公式|之前已经存在向量加载；新收益必须来自新布局/寿命/复用，不能把旧向量加载再算一次|

官方依据：[PTX mixed-precision fma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#mixed-precision-floating-point-instructions-fma)、[PTX mma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)。MMA的FP16乘法及FP32累加至少以单精度进行，但内部归并/舍入顺序不保证与标量链一致；其m16n8k8和m16n8k16是矩阵指令，不是任意大小独立标量乘法的免费替换。

既有证据：`results/index-pipeline-lookahead.cu:161`使用uint4拷贝GeometryTable到Geo；`:242`将Geo转float并乘scale。对应`.sass`含`LDG.E.128`、`LDS.U16`、`HADD2.F32 ... -RZ ...`转换与随后`FFMA`，无HMMA。后者的HADD2在该上下文是转换，不能据名字声称已有FP16×FP16→FP32乘加。

## 对local逐项核对

膜`tile_math.py:245`起先求当前位置边差，`:255`形成3×2的F；tet`:539`起求边差、`:563`起形成3×3的F。rest和Q存half，并不使FP32边差或F自动变成half。将边差/F再转half后送MMA会增加量化；将(Qj−Qi)P改成QjP−QiP会改变运算顺序。两者都必须显式设计，不能以存储格式修改的名义隐含加入。

同一program只保证公式/槽位相同，不保证不同world的P、材料或Q相同。不能将这些独立小矩阵沿world拼成共享B的大GEMM。独立矩阵的打包、padding、fragment搬运、有效乘加占比需要单独核算；因此本次不从MMA峰值推算local吞吐。

存储计划据此采用：FP16保持到消费点；合适收缩优先原生half输入/float累加；其余标量在消费点转换；H/RHS/求解保持FP32。归一化a=Sa·ha、b=Sb·hb的乘积在允许的有限数值范围内可写为(Sa·Sb)(ha·hb)，省掉每个操作数的单独缩放，但乘积/缩放重排仍有舍入及范围差异，不能宣称逐位等价；带偏移的编码先处理偏移项。

## 尚未核实

- 新half4布局的实际64bit读取、元数据padding、寄存器/转换次数、无spill与真实sector流量。
- 新local是否存在值得采用的混合精度矩阵收缩；不能把TileLang支持MMA当成local收益。
- 既有22.915–23.549MB/sweep只为材料读取子集加新增维护的逻辑预算；直接混合精度运算不再削减global字节，也未证明整步速度。
- 新kernel生成及GPU同状态、动态质量、计时。本次主机可用内存约1.7GiB，低于既定2.5GiB保留线，未启动编译；没有新性能数据。
