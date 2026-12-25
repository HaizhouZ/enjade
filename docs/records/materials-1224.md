# 五类材料的实现与验证（2026-12-24）

分支 `feat/mpm-rod-fiber`。下列场景耗时来自 mimserver 的 GPU 0，RTX PRO 6000 Blackwell Max-Q，驱动 595.112.07。每步耗时以墙钟毫秒表示，不含渲染。测试覆盖限定的场景和参数。没有用实验去拟合真实纸板、雪或黏土的材料常数。

## 水与运动边界

[STFLIPSettings](../../src/enjade/solver/stflip.py) 的新增物理项默认关闭。实验入口为 [stflip_compare.py](../../examples/stflip_compare.py)。保留了[首次实验](stflip.md)和原始场景。水的新增功能只在 ST-FLIP 中实现。

- `viscosity` 是动力黏度，单位 Pa·s。水密度取 1000 kg/m³。网格面速度做后向欧拉扩散，默认 8 轮 Jacobi，跳过穿过固体的连接。壁面允许切向滑移。在刻意放大的 10 Pa·s 剪切测试中，首步横向速度标准差从 0.984 降到 0.793 m/s。
- `surface_tension` 的单位是 N/m。平滑粒子质量场给出界面法向与曲率，在压力投影前以面上的相场梯度计算界面力。8 mm 网格、4 ms 步长、0.072 N/m 下，半径 16、24、32 mm 的静止球滴首步峰压分别约 8.02、5.51、4.64 Pa，拉普拉斯压差为 9、6、4.5 Pa。这个检查只覆盖初始响应，未证明长时间静水平衡。
- 接触角 `contact_angle` 在水内量取，使用度。打开张力后，壁面附近按接触角修正法向。滞后半宽 `hysteresis` 为零时用固定角度。非零时，静止接触线保留区间内的表观角，接触线运动时按相对速度向前进角或后退角过渡，默认速度尺度 `wetting_speed=0.01` m/s。这是一条经验边界条件。
- `air_density=0` 在自由面取大气压。正值开启密闭域内的不可压空气，半拉格朗日输运 MAC 网格气相速度，两相共用变密度压力投影。没有可压缩气体、泡沫或亚网格气泡模型。
- 运动三角形按端点位置线性扫掠，在粒子与面共面的三次多项式极值处分段求根。薄板测试覆盖 4 和 8 ms、4 和 12 m/s 法向撞击，以及单步约 60° 的转动端点。真实圆弧与弦有偏差，任意高速或退化几何仍可能漏水。

### 原场景复测

对照关闭新增项。湿润组使用 0.001 Pa·s、0.072 N/m、80° 接触角和 10° 滞后半宽。两组均用 40 次压力 PCG、单轮固液耦合，含每步错误检查、喷头控制和同步，排除导出。每格为完整轨迹每步耗时中位数。

| 场景 | 对照 4 ms | 湿润 4 ms | 对照 8 ms | 湿润 8 ms |
|---|---:|---:|---:|---:|
| 溃坝 | 0.676 | 0.787 | 0.702 | 0.823 |
| 快喷头 | 0.603 | 0.731 | 0.619 | 0.750 |
| 慢喷头 | 0.621 | 0.752 | 0.645 | 0.777 |
| Franka 倒水 | 2.712 | 3.382 | 2.836 | 3.522 |

倒水网格 6 mm，粒子间距 3 mm，粒子半径 1.1 mm，FLIP 比例 0.85。固体每步 8 轮外迭代、每轮 5 次 PCG。湿润组两档步长均有 4576/4576 个粒子最终位于接水杯内，全部连通。原始和显示位置的嵌壁、可疑穿壁计数均为零。8 ms 三轮耦合也全部进杯，耗时升至 10.571 ms。Franka 使用规定关节轨迹，不能用这个场景验证自由固体反冲。

最终对照的 8 ms 全部进杯，4 ms 有 4575 个进杯。检查原始粒子 1237 的轨迹，它从源杯口离开，在第 436 帧越过接水杯口高度时，径向距离约 67.4 mm，杯外半径 65 mm，粒子从外侧落下。较早的 4 ms 对照全部进杯。单次计数差不足以证明新物理项能提升接水率。

湿润组快喷头前 0.24 s 环带最高水位增量在 4 和 8 ms 下分别为 94.8 和 67.7 mm，慢喷头分别为 18.4 和 15.9 mm。大步长改变了飞溅高度。

### 相同压力预算下的两相对照

保持湿润参数，将两组压力迭代都设为 120。溃坝用 27000 个粒子、20 mm 网格、10 mm 粒子间距，初始水高 300 mm。爬高为远墙附近 x > 1.56 m 的最高采样点，受单个飞溅粒子影响。

| 步长 | 空气密度 kg/m³ | 每步 ms | 到墙 s | 爬高 mm | 压力相对残差中位数 |
|---|---:|---:|---:|---:|---:|
| 4 ms | 0 | 1.353 | 0.512 | 341 | 1.08e-9 |
| 4 ms | 1.2 | 1.598 | 0.504 | 296 | 1.36e-3 |
| 8 ms | 0 | 1.425 | 0.488 | 274 | 1.32e-9 |
| 8 ms | 1.2 | 1.611 | 0.456 | 374 | 1.20e-3 |

两相耗时增加约 13% 到 18%，同样迭代次数下残差明显较大。爬高变化对步长敏感，暂不能据此判定两相更准确。

### 轻质固体与切口

`coupling_iterations>1` 使用松弛的分区固定点迭代。每轮恢复步初的流体、固体、接触和塑性历史，用试算冲量推进固体再解水，末轮补回未消耗的反冲。只提交一个物理步。密度 200 kg/m³、边长 0.2 m 的自由薄板在无重力下被 216 个水粒子撞击，入射速度按一步 32 mm 设定。4 和 8 ms 下，取 `relaxation=0.2`，4 轮的相对冲量残差约 3.2%，16 轮约 0.07%。这是固定预算迭代，轻质固体需要单独检查收敛。

`dynamic_topology=True` 使用同步的可编辑边界。两步之间调用 `fluid.cut(point, normal, ...)`、`fluid.fracture(limit)` 或 `fluid.fracture((a, b), directional=True)`，在主机重建固体并重新绑定设备边界。测试覆盖切开薄板后水通过新开口、断裂后继续推进、重放不重复累积塑性。可编辑模式目前不能同时挂轨迹控制器，单步内的连接关系固定。

## Cosserat 杆

[使用示例](../material-usage.md#gpu-strands)和[截面映射推导](../math/cosserat.md)。GPU 双精度隐式求解使用 6×6 分块并行循环约简，短链用共享内存。Hybrid DAT 在搜索前由截面平移与转动生成接触点运动，顶点–三角形、边–边和地面约束按截面合并。每截面共享一个截断比例。材料和接触仍分开求解，大角度转动被截断时需要检查截面拟合误差。

同一根 0.2 m、半径 4 mm、11 个截面的杆，步长 4 ms，材料最多 8 轮，接触 5×5。先单独采集轨迹，再计时 5 次取中位数。GPU 计时在末步同步，CPU 接触适配器逐步传回主机，比较包含这种开销差异。

| 场景 | CPU 参考路径 ms/步 | CUDA ms/步 | 观测 |
|---|---:|---:|---|
| 固定端扭转 48 步 | 0.539 | 0.330 | 两者末端转角均为 0.49999997 rad，解析值 0.5 |
| 水平杆从 35 mm 落下 60 步 | 2.776 | 1.379 | 截面拟合峰值误差从 2.442 mm 降到约 0.000002 mm |

落地结果只对应这次平移主导的撞击。另测了交叉绳索、自接触、自由 FEM 薄板和移动副刚体。单个杆束共用材料。适配器中额外固体的重力为零，动态关节场景需要地面。调用 `download()` 后可按外纤维拉伸阈值断裂，或指定边与分数切割。拓扑事件后需要新建杆束并重新施加载荷，尚无任意混合场景的自动迁移。

## 纸张和纸盒

[各向异性薄壳示例](../material-usage.md#directional-paper-and-cutting)保留纵横两向膜刚度与独立的弯曲刚度。弹性对数应变超过对应的 `fiber_yield` 后按方向调整参考构形，保留两条材料轴之间的夹角。压痕边可指定初始刚度比例。塑性折角增量的绝对值控制后续指数软化，重置恢复初值，切割继承历史。

方向测试把两轴同时拉伸 10%，屈服限分别为 0.02、0.15。首轴回到 0.02，另一轴保留弹性。断裂阈值从 (0.04, 0.11) 改到 (0.04, 0.06) 后发生横向拉断，裂纹沿剩余材料轴延伸。压痕测试验证了半刚度起始、0.6 rad 折弯下的塑性软化和切后继续推进。每次 `tear` 只处理一个局部事件。裂纹方向与网格、载荷和阈值有关，尚未标定断裂能与网格收敛性。纸盒统一使用正交增强 FEM 薄壳，连续壳不解析纤维拔出和层间剥离。

## 普通四面体 FEM

沿用 Stable Neo-Hookean 弹性和应力驱动 J2 塑性，增加[卸载与重复切割回归](../../tests/test_fracture.py)。边长尺度 100 mm 的单四面体固定三点，杨氏模量 100 kPa，泊松比 0.3。自由点施加 2 N 横向力 24 步后卸载 72 步，步长 2 ms，关闭重力。纯弹性残留位移小于 1 μm。屈服应力 1 kPa、硬化模量 3 kPa 时，残留约 28.5 mm。沿 x = 35 和 70 mm 两次切割，分别继续推进。总质量守恒，子单元保留等效塑性应变。该试验检验卸载与状态转移，未覆盖复杂碎裂统计。

## MPM Lite 固体

[材料和开关](../mpm-lite-usage.md)以及[原有稳定模型对照](mpm-stable.md)。`MPMClay` 用主对数应变偏量范数限制畸变并保留弹性体积。`MPMSnow` 限制弹性主伸长并把体积变化转入塑性体积，尚无压密硬化。两者使用 Stable Neo-Hookean。BSR 与无矩阵路径均检查了塑性、翻转修复和步进。向砂土注入 F = diag(1, 0.9, −0.4)，修复当步跳过塑性回映，塑性体积比维持 1.25，24 步后均值约 1.422。共用背景网格的两块材料在切开后仍可能再次交换动量。

对独立 FEM 网格使用单位坐标 Hybrid DAT，将接触点的四个插值权重展开到邻近节点，逐节点求截断。两团各 16 个砂粒以 10 m/s 下降，只有左团接触四面体。第三步右团下降速度在分组截断下为 4.60 m/s，局部截断下为 10.00 m/s。另用 1 m/s 计时，分组和局部分别为 0.684 和 0.706 ms/步。局部截断解决远端被拖慢的问题，平面和刚体仍用分组路径。

本轮无矩阵改动跳过空闲线程束、末轮无用的预条件与残差更新，并合并局部截断的打包和松弛。41³ 网格、20 mm 间距、粒子间距 10 mm、2 ms 步长、8 轮外迭代、每轮 5 次 PCG。初速度 (0.15, 0, −1.6) m/s，重力为零，平面高 0.2 m。每轮 64 步，跳过前 5 步，三轮取中位数。前后都用相同的稳定材料和分组平面接触。

| 场景 | 改前无矩阵 ms | 改后无矩阵 ms | 同版本 BSR ms | BSR 耗时 / 无矩阵耗时 |
|---|---:|---:|---:|---:|
| 砂土 4096 | 0.889 | 0.892 | 1.980 | 2.22 |
| 弹性体 4096 | 1.427 | 1.423 | 2.382 | 1.67 |
| 砂土 32768 | 1.544 | 1.528 | 3.806 | 2.49 |

本轮增益在 1% 左右或更小，小砂团有轻微回退，差异可能处在测量噪声内。表中的倍数衡量整条无矩阵路径与 BSR 的差别。

## 复现和记录

按[构建指南](../build.md)准备 CUDA、CuTe、带 SciPy 的 rod 可选依赖和 pytest。以下命令在仓库根目录执行，使用新的输出目录。先用本机匹配的配置生成 build/cmake。

```bash
ninja -C build/cmake rod stflip cute_kernels hybrid_dat_kernels runtime_support
export PYTHONPATH="$PWD/src:$PWD/examples:${PYTHONPATH:-}"
mkdir -p results
out=$(mktemp -d results/materials-XXXXXX)
wet=(--viscosity .001 --sigma .072 --angle 80 --hysteresis 10)
python examples/stflip_compare.py "$out/native"
python examples/stflip_compare.py "$out/wet" "${wet[@]}"
python examples/stflip_compare.py "$out/pcg120" --cases dam --pcg 120 "${wet[@]}"
python examples/stflip_compare.py "$out/air" --cases dam --pcg 120 --air-density 1.2 "${wet[@]}"
python examples/stflip_compare.py "$out/strong" --cases pour --hz 125 --coupling 3 "${wet[@]}"
python -m pytest -q tests/test_mpm.py tests/test_mpm_coupling.py tests/test_mpm_grid.py tests/test_mpm_stable.py tests/test_fracture.py tests/test_fiber_plasticity.py tests/test_stflip.py tests/test_water_impact.py tests/test_dat.py tests/test_dat_component_rows.py tests/test_solver_budgets.py tests/test_plane_contact.py tests/test_cosserat.py tests/test_episode_reset.py tests/test_assembly.py::test_bulk_diagonal tests/test_mesh_hybrid.py
```

本机与 mimserver 各通过 159 个测试和 17 个子测试。17 条警告均为 MPM 禁用残差转发。另在本机执行了材料指南中的 GPU 杆切割与纸盒构造示例。这是有针对性的回归，未跑全部仓库测试。

原始结果在 mimserver 的 `~/projects/haizhou/mpm-1223-IXDB/` 下。对照为 `materials06-native` 和早期的 `materials01-native`，湿润组为 `materials04-wet`，等预算单相和两相分别为 `materials06-pcg120`、`materials04-air`，三轮耦合为 `materials06-strong`。杆用 `materials04-rod/summary.json`，网格用 `materials02-grid` 和 `materials04-grid` 的 trials.json 和 checks.json。早期代码与数据保留，最终测试日志为 `materials06-qa.log`。本机 results/materials01、materials04、materials06 下有相应的 JSON 摘要。

最终本机和远端设备模块的 SHA-256 一致，完整 AOT 列表见杆实验 summary.json，流体每个 run.json 保存当次配置与构建摘要。

| 模块 | SHA-256 |
|---|---|
| rod.so | bd721d228a0dbd5e568e7d8c04ff020529df64adfb14a8bb71cc92c6d4377848 |
| stflip.so | ee78e5abd509b30d7799d48b003a534e057a288b1f8b717f1a47978efa78b059 |
| mpm_grid.so | a2d570489e69123f82e48cb52674e1256cea249ba49e9f52e874adc570ca9071 |
