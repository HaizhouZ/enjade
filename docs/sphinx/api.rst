API reference
=============

Import the modeling and simulation classes directly from enjade.
Use sim.world for a single environment or sim.worlds[i] for a batch.

.. currentmodule:: enjade

Models
------

.. autofunction:: tetrahedron

.. autoclass:: SceneCfg
   :members: to_model

.. autoclass:: ClothCfg

.. autoclass:: ClothGridCfg

.. autoclass:: TriangleMeshCfg

.. autoclass:: PlaneCfg

.. autoclass:: URDFCfg

.. autoclass:: Model()
   :members: name, length_unit, units_per_meter, rest, planes, bodies, joints, contact, mpm, soft_vertex_count, surface_triangles, surface_edges, analytic_collision, joint_names, body_names, shell_names, joint_id, body_id, vertex_slice, mesh, with_bodies, with_joints, to_length_unit, save, load, clone
   :undoc-members:

.. autoclass:: ShellMaterial()
   :members: young, poisson, density, thickness, bending_modulus, membrane_damping_time, bending_damping_time

.. autoclass:: ContactSettings()
   :members: friction, radius, margin, plane_friction, self_contact, normal_form, rigid_dat, capacity

Simulation
----------

.. autoclass:: SimulationCfg()
   :members: dt, sweeps, gravity, solver, log_startup, viewer, viewer_port

.. autoclass:: SolverSettings()
   :members: inner, linesearch, dat_max_passes, joint_dat, point_dat, affine_bodies, hybrid_dat_coordinates, cloth_final_lp, residual_forwarding, record_dat_stats, coarse_modes, refinement, mesh_hybrid

.. autoclass:: Simulation
   :members: set_joint_control, joint_positions, body_poses, positions, velocities, solver_options, world, worlds, time, dt, sweeps, gravity, batch_execution, failed, num_envs, viewer, view, close_viewer, fps, step, enable_graph, capture_run, reset, dat_report, effective_pcg_options

World state and control
-----------------------

.. autoclass:: World()
   :members: model, n, positions, velocities, set_joint_control, joint_position, body_pose_by_name, set_body_target, set_forces, set_targets, set_kinematics, joint_snapshot, body_snapshot, contact_snapshot

Captured runs
-------------

Simulation.capture_run returns a device run. Use its methods on the returned
object. Recreate the run after resetting the simulation.

.. autoclass:: enjade.solver.runtime.DeviceRunAlgo()
   :members: launch, result, set_iteration_budget
