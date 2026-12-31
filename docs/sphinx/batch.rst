Parallel environments
=====================

Want to run the same scene four times? Build it once and set ``num_envs=4``.
Each copy has its own state. EnJade uses
concurrent execution by default for these copies.

.. code-block:: python

   from enjade import ClothCfg, PlaneCfg, SceneCfg, Simulation, SimulationCfg

   scene = SceneCfg(
       planes={"floor": PlaneCfg()},
       cloth={"towel": ClothCfg(position=(0, 0, 0.15))},
   )
   cfg = SimulationCfg(dt=1/120, sweeps=5)
   cfg.solver.inner = 10
   sim = Simulation(scene, cfg=cfg, num_envs=4)
   run = sim.capture_run()
   run.launch(10)
   status = run.result()
   if status["error"]:
       raise RuntimeError(status)
   print(status["completed"])  # 10 steps per world

The launch is asynchronous. Reading the result waits for completion.
Four worlds advancing ten steps each produce forty environment steps.
Use ``run.reset()`` to restart all episodes in place and reuse this graph.
The no-argument ``sim.reset()`` resets all worlds in place, releases the run
and returns control to synchronous stepping. An unchanged solver and its
previous step graph are reused.

.. _episode-resets:

Restart selected episodes
-------------------------

Select environments by zero-based ID or by a mask with one entry per world.
The following example continues from the captured ten-step run above.

.. code-block:: python

   run.reset(env_ids=[1, 3]).launch(1)
   status = run.result()
   print([w["completed"] for w in status["worlds"]])  # [11, 1, 11, 1]
   sim.reset(mask=[False, True, False, True])  # same run, no recapture

A selected world recovers its initial positions, velocities, rigid and joint
state, control targets and particles. The reset clears applied forces, rod torques,
contact history, solver history and errors. Rod gravity is retained. It keeps the model, materials, device
addresses and graph for an unchanged layout. After ``world.update_material()``,
include all edited worlds in the reset. The solver refreshes material data in
place. A diverging world gets a private copy of shared element data on first
write. New addresses or a change of kernel specialization require a new
capture. Reset any private policy or controller memory separately.
A recording is valid through that world's ``completed`` frame. Later slots are
overwritten as the new episode advances.

Reset restores the initial contact and sparse matrix row reservations in the
existing GPU buffers. Changes to ``world.model.contact.capacity`` or
``sim.cache_capacity`` persist across resets. During a captured run,
``run.reset()`` keeps the layout fixed. Call ``sim.reset()`` without arguments
to release the run and apply new limits.

For reinforcement learning, obtain the CUDA mask once before the loop.
PyTorch can write the termination flags into this shared buffer directly.

.. code-block:: python

   import torch

   mask = run.reset_mask
   done = torch.from_dlpack(mask)

   def restart_done(terminated, truncated):
       torch.logical_or(terminated, truncated, out=done)
       run.reset(mask=mask)

The reset runs on the current EnJade stream. Use the same CUDA stream for
writing and consuming the mask, or explicitly order the streams. Write the
whole mask on every call. The mask is left unchanged. An existing contiguous
EnJade CUDA boolean, uint8 or int32 vector also works with ``mask=``.
Nonzero entries select a world. Device masks avoid copying IDs to the host.
Read ``run.result()`` when the host needs clocks and errors. Its common
``completed`` count is the minimum over all worlds.

Partial captured resets require concurrent worlds with independent clocks.
A serial batch or a controller with only ``bind`` shares one clock and resets
as a group with ``run.reset()``. Use ``bind_world`` for per-world control.
With synchronous ``sim.step()``, ``sim.reset(env_ids=[1, 3])`` preserves the
global simulation time. Track episode lengths separately in that mode.

To measure throughput across resets, sum completed steps before
clearing each clock. See :doc:`math/solver-cost-model` for the G1
comparison with the same number of steps at each episode age.

Synchronous control
-------------------

For host control every frame, use the synchronous interface instead.

.. code-block:: python

   sim.reset()
   sim.enable_graph()
   for _ in range(10):
       sim.step()
   positions = sim.positions()
   print(positions.shape)  # (environments, vertices, 3)

Update controls before each step and read positions only when needed.


Read a batch on the GPU
-----------------------

``sim.positions()`` and ``sim.velocities()`` collect snapshots in
environment order. Pass the name of a cloth object to read only that
object. Use ``device="cuda"`` to keep the result on the GPU.

.. code-block:: python

   positions_gpu = sim.positions(device="cuda")

The returned tensor supports DLPack and can be passed to libraries
such as PyTorch. For closed-loop host control, use ``enable_graph()``
and ``step()`` as above. A run created with ``capture_run()`` owns the
simulation until a full reset. Changing a step
budget or material directly invalidates replay. You can still read the
last result before resetting. To change budgets while keeping the run,
call ``run.set_iteration_budget(outer=5, inner=10)`` between successful windows.
This updates the solid sweeps and PCG iterations, including coupled rods and
MPM. Refinement must be off. ST-FLIP pressure and coupling iterations retain
their own settings. A failed recapture leaves the previous graph usable.

Simulation and world snapshot methods, including ``dat_report()``, wait
on the last stream using the shared buffers. A snapshot on a new stream
also orders the next launch after that copy. Use ``run.result()`` to
collect the clock and error status. Raw tensor operations require explicit
stream ordering by the caller.

Run the complete example
------------------------

:download:`cloth_batch.py <../../examples/cloth_batch.py>` builds a named
cloth and floor, runs a captured batch, and prints the mean cloth height
in each environment. After installing EnJade, run it from the repository
root.

.. code-block:: bash

   python examples/cloth_batch.py --envs 4 --steps 10

Add ``--viewer`` to open the same scene in Viser.

Contiguous joint buffers
------------------------

Use ``sim.capture_run(joint_io="position")`` or ``joint_io="effort"`` for
worlds with the same named moving joints. The default ``joint_io=None``
preserves the original controller API. Set gains before capture. Effort
control requires zero gains if no PD term is desired.

The solver retains its per-joint storage. PREPARE reads the shared action,
and COMMIT publishes positions and velocities. Bind each contiguous
float32 array once through DLPack. Only the action is writable. For a
fresh robot simulation with configured gains, on the default CUDA stream:

.. code-block:: python

   import torch

   run = sim.capture_run(joint_io="position")
   qpos = torch.from_dlpack(run.joint_io.qpos)
   qvel = torch.from_dlpack(run.joint_io.qvel)
   action = torch.from_dlpack(run.joint_io.action)
   action.zero_()
   status = run.launch(4).result()
   assert status["error"] == 0

Each array has shape ``(num_envs, num_joints)`` in model order. Use the
same CUDA stream for access and launch, or order streams explicitly.
Selected resets restore initial state and captured controls in place.
Reacquire all views after a simulation rebuild. With independent recorded
position trajectories, the controller writes the action each frame.
Other controller types require the original capture API.

Articulation reset and contact readout
--------------------------------------

For matching six-DOF rigid bodies with joint I/O, no recording, controllers
or particles, use :code:`stage = run.bind_articulation_reset()`. Set the
full boolean mask and fill every selected row before calling stage.commit()
on the same stream. Supply consistent COM pose (xyz, wxyz), linear velocity
and rotation matrix derivative in pose, velocity and rdot, and world-space
rigid vertex positions and speeds in model order. Also set qpos, qvel, gains
(kp then kd), gravity and absolute body mass. These raw arrays do not validate
kinematics. Selected cloth, controls and contact history reset to their
captured defaults. A plain run reset restores initial mass and gravity too.
URDF models store link origins and orientations in COM coordinates as
model.link_frames[name] (xyz, wxyz), including merged fixed links.

For uncompressed mesh and plane contacts without reference-area scaling,
:code:`query = run.bind_contact_wrench(assignment)` takes one destination
body index per rigid body, with -1 for exclusion. Fill query.origins with
world-space moment origins before query.refresh(). Read query.wrench
(world force then torque), query.count and query.position (mean contact
midpoint, zero for no contacts) after stream completion. Rebind after
rebuilding the simulation.

When the inputs are joint positions and velocities, call stage.commit_joints()
instead of stage.commit(). Set the same mask, gains, mass and gravity. For
each free root, set the COM pose, linear velocity and angular velocity in
stage.pose, stage.velocity and stage.angular, all in world coordinates.
This scalar joint tree path shares the trajectory driver's joint transform
and fills the dependent body and surface state on the GPU. Reading committed
body state or committing complete maximal coordinates needs no tree traversal.

Borrowing contact buffers
-------------------------

The default world.contact_snapshot() returns a sorted, independent NumPy
snapshot. For each row, ``position`` is the committed positive-side witness and
``slip`` is the tangential component of the relative displacement of the same
material points over the last step. Both are in model length units and omitted
with ``forces_only=True``. Analytic contact IDs are routing indices and cannot
be used as contact point positions.
The CUDA option returns unsorted, live EnJade tensors with DLPack
and CuTe descriptors. Bind after a completed run and order streams before
replaying the solver. Treat all views as read-only and reacquire after rebuild.

.. code-block:: python

   import torch

   raw = world.contact_snapshot(device="cuda", forces_only=True)
   force = torch.from_dlpack(raw["lam"])
   slots = torch.from_dlpack(raw["rows"])
   count = torch.from_dlpack(raw["control"])[1]
   state = raw["state"].as_cute()

For each row index below the device count, skip negative slots. Mesh keys,
ids and weights use slot as the last index. Force and normals use slot
as the first index. Plane contacts use plane_active and plane_state
indexed by plane and vertex. Apply area_weight or plane_area when
reference-area scaling is enabled. The CPU snapshot derives slip and
params on demand. Column 3 of params is the nonnegative depth, and
columns 0 and 6 are reserved. The CUDA snapshot exposes raw state and
includes mesh data when forces_only is disabled.
