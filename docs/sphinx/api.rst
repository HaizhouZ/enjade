API reference
=============

Import the modeling and simulation classes directly from ``enjade``.
Use ``sim.world`` for a single environment or ``sim.worlds[i]`` for a batch.
For equations and solver conventions, see :doc:`mathematics`.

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
   :members: friction, radius, margin, soft_contact_width, plane_friction, self_contact, normal_form, freeze_friction_limit, reference_area, rigid_dat, capacity
   :undoc-members:

Simulation
----------

.. autoclass:: SimulationCfg()
   :members: dt, sweeps, gravity, solver, log_startup, viewer, viewer_port, contact_warning_interval

.. autoclass:: SolverSettings()
   :members: inner, inner_rtol, outer_speed, pcg_radius, pcg_neighbors, linesearch, linesearch_method, dat_max_passes, joint_dat, point_dat, affine_bodies, hybrid_dat_coordinates, cloth_final_lp, residual_forwarding, record_dat_stats, coarse_modes, pdas, refinement, mesh_hybrid

.. autoclass:: Simulation
   :members: set_joint_control, joint_positions, body_poses, positions, velocities, solver_options, world, worlds, time, dt, sweeps, gravity, batch_execution, failed, num_envs, viewer, view, close_viewer, fps, step, enable_graph, capture_run, reset, replace_world, dat_report, execution_report, set_coarse_correction, effective_pcg_options
   :undoc-members:

World state and control
-----------------------

.. autoclass:: World()
   :members: model, n, positions, velocities, set_joint_control, joint_position, body_pose_by_name, set_body_target, set_forces, set_targets, set_kinematics, update_contact, update_material, joint_snapshot, body_snapshot, contact_snapshot

Captured runs
-------------

Use the object returned by :meth:`Simulation.capture_run`. A selected
reset retains the graph. Call ``sim.reset()`` without selectors to
rebuild all worlds and release the capture. See :ref:`episode-resets`
for GPU masks and per-world clocks.

.. autoclass:: enjade.solver.runtime.DeviceRunAlgo()
   :members: launch, result, reset, reset_mask, set_iteration_budget, set_global_ccd
