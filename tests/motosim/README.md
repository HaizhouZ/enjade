# MotoSim场景迁移

原场景输入来自本机MotoSim `examples/`；所有来源SHA256在`assets/provenance.json`。执行不依赖MotoSim包。URDF原本仅含visual，资产迁移显式补collision，保留原几何、惯量和关节。无需关节限位。

| case | 原示例 | 完整步数 | dt |
|---|---|---:|---:|
| box_stacking | three_box_stack | 40 | 0.01 |
| two_gripper_grasping | cloth_gripper_lift | 408 | 1/120 |
| cloth_sandwich | cloth_between_two_boxes | 100 | 0.01 |
| cloth_ground_box | box_on_grounded_cloth | 120 | 1/480 |
| free_flyer_drop | free_flyer_robot_drop | 240 | 1/240 |
| two_robot_contact | two_robot_contact | 120 | 1/240 |

源frames包含初帧，上表为真正推进的步数。默认20×5 PCG＋RF。运行目录拒绝覆盖：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/check_inputs.py
PYTHONPATH=src .venv/bin/python tests/motosim/run.py box_stacking --output results/motosim/box_stacking
PYTHONPATH=src .venv/bin/python tests/motosim/run.py two_gripper_grasping --output results/motosim/two_gripper_grasping
PYTHONPATH=src .venv/bin/python tests/motosim/render.py results/motosim/two_gripper_grasping
```

其余case替换命令中名称即可。`--outer/--inner`显式覆盖预算；`--frames`只做短测时，full_duration不会通过。每次保存model.npz、run.json（来源、差异和输入哈希）、trajectory.npz（包含初帧的accepted q/pose及控制）、report.json。物理验收失败返回非零状态，但仍保存完整轨迹；读取report不可仅凭进程结束宣称成功。

迁移的是场景，不是MotoSim求解器。明确差异：原CCD换为现有DAT；原compliance penalty没有同义AL参数，采用已用的stiffness=1600、beta=1000；接触阻尼按用户选择关闭。壳材质E/nu/h和密度保留，映射到VertexLab稳定Neo-Hookean膜（用平面应力Lamé系数映射）与dihedral bending，离散形式及材料阻尼不同。VertexLab接触表面没有额外shell厚度膨胀，只将原contact_offset映射radius。接触friction取原几何平均的cloth/body系数，现接口不能逐材质配对；plane friction单独设置。源cloth self-collision=False在现共享接触路径中仍开启。上述差异记录在每次run.json，不把任务成功当成与MotoSim数值等价。

`check_inputs.py`需要本地记录的源文件，用于验证源哈希与409个控制时刻；正常run和render不需要源仓库。视频从保存的anchor渲染，不插入假运动。

迁移壳的板弯曲模量按每条内部边映射为原生输入 `B*L/(A0+A1)`，角能量系数与源模型一致；`check_inputs.py`逐边验证。`cloth_sandwich`物理接触margin为0.5mm，DAT动态运动覆盖规则不变。显式body场景在slot匹配前去重同批等价物理响应，report分别记录raw/unique physical contacts；这不减少DAT安全候选，不引入trial回溯。

数值回归：`check_membrane_geometry.py`覆盖166组膜面积/力/action/逆块输入，包括64组任意方向精确共线输入；`check_contact_features.py`将真实VT/EE最近特征经生产geometry、分组和slot发布，检查旋转VV/VE、反向边及多world的唯一响应，同时核对DAT候选完全保留。`check_response_dedup.py`另检查不同法向/距离、写入排列和历史归属。

整套顺序运行（保留失败，最后统一返回非零码）：

```sh
PYTHONPATH=src .venv/bin/python tests/motosim/suite.py --output results/motosim-suite --render
```

`audit.py`从保存轨迹独立检查cloth顶点进入刚体box的深度，以及边长应变/三角形面积比。双夹爪采用源示例的几何阈值：边应变≤0.25、面积比0.60～1.50。最终查看`audit.json`，不能只看`report.json`。这不是完整的triangle intersection证明，也没有假造MotoSim的converged_fraction、CCD TOI或接触锥收敛统计；目前为场景级物理验收。runner的双夹爪抬升/持续受载条件与源统计不同，具体检查保存在report.checks。

含布场景为覆盖最坏图元组合使用262144个候选/接触槽；搜索cache默认同样262144，可用`--cache-capacity`显式更改。工作区没有按这几个小case调到最小，不将该配置称作性能基准。
