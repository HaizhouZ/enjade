# Robot modeling

See [Robots and URDF](sphinx/robots.rst) for installation, a downloadable two-link arm, named controls and robot–cloth simulation. The [API reference](sphinx/api.rst) covers model queries, state export and solver settings.

For programmatic construction, create bodies and joints with `BodyModel` and `JointModel`, then attach them with `model.with_bodies(bodies, joints=joints)`. The parent ID -1 denotes the world. The free axis is the local z axis of the joint frames. Ball joints have no scalar drive. Adjacent bodies do not collide by default.

## Franka Panda cloth example

The [Panda asset](../examples/assets/panda/README.md) uses two independent finger drives in place of the original mimic joint. The example sets drive targets and gravity feedforward. The [material file](../configs/franka/cloth.json) specifies the cloth properties in SI units. Install the robot, test and render extras and use ffmpeg for video export.

```sh
PYTHONPATH=src .venv/bin/python examples/franka_cloth.py --output results/franka-cloth
.venv/bin/python scripts/render_scene.py results/franka-cloth --detail 0.245 -0.15 0.16 0.40
```
