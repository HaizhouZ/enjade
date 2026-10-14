# 机器人关节使用

机器人沿用 `Simulation` + 双状态 LocalPCG/RF + DAT。关节连杆是动态刚体，不是每帧写入规定姿态；关节限位和effort/速度饱和均不启用。

```python
from vertex_lab.model.robot import load_urdf
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg

robot = load_urdf("tests/robot/fixtures/arm.urdf", fixed_base=True)
model = robot.to_model()          # 可传入米单位软体 Model，共同求解接触
sim = Simulation([model], dt=1/120, sweeps=20)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
world = sim.worlds[0]
world.set_joint_control(robot.joint_ids["shoulder"], target=0.3, kp=20, kd=1)
world.set_joint_control(robot.joint_ids["elbow"], target=-0.4, kp=10, kd=0.5)
sim.enable_graph()
sim.step()
state = world.joint_snapshot()    # 主机诊断接口；不要放进性能测量段
```

`kp=0,kd>0,velocity=...` 为速度驱动，`kp=kd=0,effort=...` 为纯力矩/力驱动。控制器为隐式弹簧阻尼；在重力等负载下位置驱动存在稳态误差，不会强制覆盖关节角。`state`列依次为已接受坐标、物理步prior坐标、已接受速度；`trial_residual`与`anchor_residual`分开导出。角度rad、角速度rad/s，平移使用model长度单位，角力矩使用kg×长度单位²/s²。完整米/厘米转换请用 `model.to_length_unit`，不要单独缩放网格。

程序构造可用 `JointModel` 的 `fixed/revolute/prismatic/ball`，在 `model.with_bodies([...]).with_joints([...])` 接入。parent=-1表示世界，关节自由轴为两端局部框架z轴。球关节没有标量驱动。允许多条链、多个机器人和独立物体；body和joint ID均为一个model内的编号。相邻body默认不互碰，可设 `collide_connected=True`；非邻接连杆仍参与碰撞。

URDF处理质量、质心、惯量坐标变换以及collision几何；fixed连接的link进行刚性合并并用平行轴定理合并惯量，名称可通过 `body_ids` 映射；合并的fixed joint不占运行时joint ID。支持box/sphere/cylinder/mesh，mesh通过可选依赖 `pip install -e '.[robot]'` 加载。没有collision的固定world根节点可省略；每个动态合并组需有有效惯量及collision几何，不凭空生成替代碰撞体。`package://` 路径通过 `packages={"包名": "/实际路径"}` 提供。

URDF初始关节值通过 `joint_positions={...}` 给出；fixed_base=False释放根刚体。mimic、transmission、非零干摩擦、planar/floating内部joint等尚不支持，遇到会报错。根浮动基座通过参数支持。URDF limit/safety_controller不执行，符合本任务不加限位的要求。框架约定核对了[官方urdfdom joint解析](https://github.com/ros/urdfdom/blob/master/urdf_parser/src/joint.cpp)和[link解析](https://github.com/ros/urdfdom/blob/master/urdf_parser/src/link.cpp)。

命令行示例：

```sh
PYTHONPATH=src .venv/bin/python scripts/simulate_robot.py tests/robot/fixtures/arm.urdf \
  --target shoulder=0.3 --target elbow=-0.4 --frames 120 \
  --output results/robot-demo
```

关节采用有限迭代AL最大坐标约束。必须检查anchor误差；DAT接受不保证关节误差为零，也不在碰撞截断后做可能导致穿透的关节投影。当前实现不是IK、运动规划、ROS控制器或所有URDF扩展的实现。

## Franka Panda 抓布

布料使用[材料与场景 API](material-usage.md)：从 `configs/franka/cloth.json` 定义物理材料，再绑定网格；不在示例中换算或覆写材料数组。`--material` 可指定另一份材料配置，完整输入和哈希保存到运行记录。旧 `--bending-scale` 已移除，需要修改弯曲时直接指定配置内的 `bending_modulus`（N·m）。

`examples/franka_cloth.py` 使用七轴动态机械臂和两个独立驱动的动态手指；只写关节驱动目标和重力前馈，不设置动态body位姿。资产位于 `examples/assets/panda/`，包含来源、网格简化说明和许可证。原URDF的手指mimic在派生场景资产中明确改为两个独立驱动，通用加载器仍拒绝mimic。

示例依赖 `.[robot,test,render]`；渲染另需 ffmpeg。运行保存模型、控制输入、配置、报告及 accepted 轨迹；完整验收以本次报告为准。默认使用20×5+RF，材料来自上述配置文件。折布用例的已验证范围和当前未解决项见[项目说明](../README.md#当前-franka-折布示例)。

```sh
PYTHONPATH=src .venv/bin/python examples/franka_cloth.py --output results/franka-cloth
.venv/bin/python scripts/render_scene.py results/franka-cloth --detail 0.245 -0.15 0.16 0.40
```
