# Robot modeling

See [Robots and URDF](sphinx/robots.rst) for installation, a downloadable two-link arm, named controls and robot–cloth simulation. The [API reference](sphinx/api.rst) covers model queries, state export and solver settings.

For programmatic construction, create bodies and joints with `BodyModel` and `JointModel`, then attach them with `model.with_bodies(bodies, joints=joints)`. The parent ID -1 denotes the world. The free axis is the local z axis of the joint frames. Ball joints have no scalar drive. Adjacent bodies do not collide by default.

## Box contact with a deformable mesh

An analytic box can contact a mesh triangle, edge or vertex with either a
6D rigid pose or an affine pose. The distance query uses the transformed
box axes and accounts for affine shear. A box can stay in primitive form
when preparing the robot model.

Articulated affine robots with spheres, capsules or boxes can contact cloth
and tetrahedral surfaces. Select `SolverSettings(affine_bodies=True, joint_dat=True)`
for local Joint DAT or `SolverSettings.mesh_hybrid()` for Point DAT and a
coupled final LP. The latter uses one unit fraction per
moving body and independent soft vertex. The robot can include a joint
attached to the world. Query `sim.dat_report()` to check the final motion
and column count. The round rigid-only solver keeps its specialized path.

These options reuse the contact geometry queries supported by the model.
Mixed Hybrid DAT uses scalar point fractions. Dependent MPM samples use
grid coordinates with either six-coordinate or affine bodies. Mesh contacts
use a common motion fraction per connected rigid group. Analytic contacts
use local grid projection followed by scalar DAT verification. The grid
path requires metre units.

## Franka Panda cloth example

The [Panda asset](../examples/assets/panda/README.md) uses two independent finger drives in place of the original mimic joint. The example sets drive targets and gravity feedforward. The [material file](../configs/franka/cloth.json) specifies the cloth properties in SI units. Install the robot, test and render extras and use ffmpeg for video export.

```sh
PYTHONPATH=src .venv/bin/python examples/franka_cloth.py --output results/franka-cloth
.venv/bin/python scripts/render_scene.py results/franka-cloth --detail 0.245 -0.15 0.16 0.40
```
