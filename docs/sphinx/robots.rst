Robots and URDF
===============

Install the robot extra from the repository root.

.. code-block:: bash

   python -m pip install '.[robot,viewer]'

Configure the robot, floor, and cloth
-------------------------------------

Download :download:`arm.urdf <../../experiments/robot/fixtures/arm.urdf>` into
your working directory. Each scene supports one URDF robot. This example gives the arm a fixed base and places
a square sheet near it.

.. code-block:: python

   from enjade import ClothCfg, PlaneCfg, SceneCfg, Simulation, SimulationCfg, URDFCfg

   scene = SceneCfg(
       robot=URDFCfg(path="arm.urdf", fixed_base=True),
       planes={"floor": PlaneCfg()},
       cloth={"sheet": ClothCfg(position=(0.3, 0, 0.15))},
   )
   cfg = SimulationCfg(dt=1/120, sweeps=5)
   cfg.solver.inner = 10
   sim = Simulation(scene, cfg=cfg, num_envs=2)

For revolute and continuous joints, ``URDFCfg.joint_positions`` selects the
initial turn in radians, including angles outside [-π, π]. The drive target
is independent. Saved models retain this reference in ``JointModel.initial_angle``.
Older models without it use the principal angle. Rebuild them from the URDF
with the original joint positions if the turn matters.

Drive joints by name
--------------------

The two targets below follow environment order. A single value applies
to every environment.

.. code-block:: python

   sim.set_joint_control("shoulder", target=[-0.3, 0.3], kp=20, kd=1)
   sim.step()

   print(sim.worlds[0].model.joint_names)
   print(sim.joint_positions("shoulder"))
   print(sim.positions("sheet").shape)
   print(sim.body_poses("tool"))

Joint positions and body poses return NumPy arrays by default. Pass
``device="cuda"`` to keep the results on the GPU. The tool in this URDF
shares the lower link's rigid body, so its lookup returns that body's pose.

Import conventions
------------------

* URDF lengths are in metres. Base quaternions use w, x, y, z. Set
  ``fixed_base=False`` for a floating base.
* Set ``packages={"my_robot": "/path/to/my_robot"}`` on ``URDFCfg``
  to resolve package URIs.
* Revolute targets use radians and prismatic targets use metres.
* The loader rejects mimic and transmission elements. Joint limits and
  effort saturation are not enforced.
* The example arm has a joint attached directly to the world. Use the
  standard solver here. Mesh Hybrid DAT requires body-to-body joints and
  its point update requires independent deformable vertices.

Initial sphere and capsule overlaps
-------------------------------------

With self-contact enabled, constructing a Simulation or replacing a world
checks enabled sphere and capsule pairs on different rigid bodies. The
check runs once per shared input template. Exact tangency is allowed.
A negative gap raises ValueError before stepping, with the pair count,
body names and IDs, local primitive indices and penetration depths in
millimetres for up to 16 pairs. This check does not cover mesh contacts,
planes or other primitive types.

Separate the bodies or adjust their collision geometry. If two parts are
designed to overlap, add their sorted body IDs to the compiled model's
``data.excluded_body_pairs`` table (int32, two columns) before constructing
the simulation. This excludes all contacts between those two bodies.
Existing exclusions and joints with ``collide_connected=False`` are respected.

A DAT rejection during stepping still sets status bit 32. Skipping the
linear solve after that rejection no longer adds bit 16. A separate PCG
diagnostic failure on an otherwise valid step still sets bit 16.
