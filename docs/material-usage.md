# 布料材料与场景 API

使用 MotoSim 的“命名材料 → 网格 → 物体绑定”方式。下面得到现有 `Model`，交给唯一的 BSR+PCG 求解器，也可以与机器人组合。材料转换只发生在建模阶段。

```python
from vertex_lab.model.cloth import rectangular_cloth_mesh
from vertex_lab.model.scene import ContactSettings
from vertex_lab.model.modeling import SceneBuilder

vertices, faces = rectangular_cloth_mesh((0.2, -0.18, 0.0005), n=41, size=0.37)
model = (
    SceneBuilder()
    .add_shell_material(
        "fabric",
        model="stable_neo_hookean",
        young=1e6,              # Pa
        poisson=0.25,
        thickness=0.0002,      # m
        density=800,           # kg/m³；对应面密度 0.16 kg/m²
        membrane_damping_time=0.001,  # s；省略时为 0
        bending_damping_time=0.01,    # s；省略时为 0
    )
    .add_mesh("sheet", vertices, faces)
    .add_shell_object("cloth", "sheet", "fabric", pinned_vertices=[])
    .add_plane("ground")
    .build(contact=ContactSettings(radius=0.0005, margin=0.001))
)
# robot = load_urdf(...)
# model = robot.to_model(model)
```

库统一计算面质量、逐顶点质量、膜系数、弯曲刚度、网格相关的逐边系数和材料阻尼。无需修改 `model.data`。默认弯曲刚度由 E、厚度和泊松比推导；需要独立描述织物弯曲时，显式填写 `bending_modulus`（N·m），不会影响膜刚度和质量。阻尼是材料输入，不会随迭代预算自动增加。以上数字是现有示例配置，不是所有布料的通用参数。

同一网格或材料可以被多个物体复用，`position` 是米单位平移，`pinned_vertices` 是各自网格的局部索引。每次 `build` 返回独立数组；材质和物体按名称关联，重复名称及不存在的引用报错。若只有一块布，也可以直接用 `ShellMaterial(...).create_model(vertices, faces, ...)`。

所有输入按 SI 解释，转换厘米使用 `model.to_length_unit("cm")`。这里的 `density` 是体密度。几何函数 `rectangular_cloth_mesh` 不接收材料或质量。

当前只提供原生 stable Neo-Hookean 膜和二面角弯曲。`model="stvk"` 会报错，不会悄悄替换材料模型。3D 网格定义无应力参考几何，不支持独立 UV 参考度量。接触仍使用现有全局 `ContactSettings`，没有冒充 MotoSim 的逐物体接触材料混合；物理厚度也不会隐式修改接触半径。机器人导入、关节控制、步长和预算继续用已有 API。

Franka 材料唯一配置在 `configs/franka/cloth.json`。通过 `--material path/to/config.json` 指定替代配置，运行记录保存完整配置、SHA256 和有效材料输入。旧的相对 `--bending-scale` 参数已移除，用材料配置中的绝对 `bending_modulus` 代替；不再依赖另一个抓取场景的参数乘数。

```sh
.venv/bin/python examples/franka_cloth.py --material configs/franka/cloth.json --output results/franka-cloth
.venv/bin/python tests/check_material_api.py
```

### 固定参数的网格细化

折布示例 `examples/franka_fold.py` 的 `--grid 41` / `--grid 75` 只改变分辨率；`configs/franka/fold-cloth.json` 的材料、37cm几何、碰撞半径、控制、dt和20×5预算保持不变。示例默认使用当前 `src/`，`--source` 仅用于显式选择另一份源码。它不是完成了网格无关接触的开关。

材料缩放回归：`.venv/bin/python tests/check_cloth_refinement.py`。比较21/41/75网格的总质量、同一仿射拉伸能量、度量变化率耗散及同一圆柱弯曲能量，报告保存于 `results/cloth-refinement/material-audit.json`。质量按参考面积集中、膜能按三角形参考面积积分、弯曲按参考边长和邻接面积换算，无需按顶点数调整材料。

完整抓取仍受每接触AL系数、碰撞几何采样、二面角离散方向性和有限迭代残差影响。固定预算不等于固定解误差；当前测试不宣称动态抓取或折叠已网格无关。材料厚度、接触半径和渲染分辨率也是独立量。

面积接触试验：`ContactSettings(reference_area=25e-6)`，单位m²（整模转换cm时库自动按面积换算）。原有stiffness/reference_area是单位面积的惩罚系数，beta、摩擦力和历史也按同一面积解释。所有分辨率使用同一个reference_area，不从顶点数推导。0保留原路径。目前只支持shell＋rigid的双状态PCG；不改DAT或20×5预算，尚不构成完整网格无关性保证。折布例子通过 `--contact-reference-area 0.000025` 明确启用。

## ABD物体材料参数

与 `ShellMaterial(...).create_model(...)` 类似，ABD通过材料对象创建现有 `BodyModel`：

```python
from vertex_lab.model.materials import AffineMaterial
from vertex_lab.solver.runtime import Simulation

material = AffineMaterial(orthogonality_energy=1e5)  # J；与原默认值一致
body = material.create_body(
    vertices,                 # m，以质心为原点的局部几何
    faces,
    mass=0.1,                 # kg
    inertia=inertia_matrix,   # kg·m²，关于质心的3×3惯量
    translation=(0, 0, 0.15),
    quaternion=(1, 0, 0, 0),  # w,x,y,z
    velocity=(0, 0, -1),      # m/s
    angular_velocity=(0, 0, 0),  # rad/s
    mode="dynamic",
    name="block",
)
model = model.with_bodies([body])
simulation = Simulation([model], solver_options={"affine_bodies": True})
```

`vertices`、`faces`、`inertia_matrix`来自基本模型加载，`model`是要附加该物体的现有场景。碰撞primitive、碰撞面选择等参数继续通过 `create_body` 的同名 `BodyModel` 参数设置；没有碰撞几何时允许空顶点和空三角形。

正交势为 `c * ||A.T @ A - I||²`，`orthogonality_energy`就是c，越大越抵抗形变。若手头参数是论文中的正交刚度κ（Pa）和参考体积V（m³），可显式换算：

```python
material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
# c = 128000 J；stiffness不是杨氏模量，不额外接受poisson。
config = material.to_dict()  # 可保存为JSON
material = AffineMaterial(**config)
```

质量、惯量和几何仍由物体指定；不会根据表面网格猜体积或质量。当前正交势没有独立材料阻尼参数，接触摩擦/阻尼仍属于 `ContactSettings`，dt及迭代预算仍属于 `Simulation`。同一材料可以创建多个独立物体；生成后沿用 `Model.save/load` 和 `to_length_unit`，厘米换算会将c乘以100²。创建接口不增加仿真阶段计算或改变默认求解器。

接口回归：`.venv/bin/python tests/body/check_affine_material.py`。
