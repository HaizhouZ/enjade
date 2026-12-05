Configure the solver
====================

To reuse the same time step and solver settings across several runs,
set them on a configuration first. This builds the solver once per
simulation.

>>> from enjade import SimulationCfg
>>> cfg = SimulationCfg(dt=1/120, sweeps=5)
>>> cfg.solver.inner = 10
>>> cfg.solver.linesearch = True
>>> cfg.solver.inner
10

.. code-block:: python

   sim = Simulation(scene, cfg=cfg)

Each simulation copies the settings. Changes to ``cfg`` affect future
runs. If you already created a simulation, you can edit its solver before
the first step or graph capture. Each edit may rebuild the solver.
Joint drive settings survive the rebuild. Set kinematic body targets
after switching between rigid and affine coordinates.

.. code-block:: python

   sim.solver_options.inner = 15

* **How much time passes?** One call to ``step()`` advances
  ``dt`` seconds. For 120 steps per second, set ``dt=1/120``.
  Set the time step and gravity when creating the simulation.
* **How much work goes into a step?** With the original configuration, each
  step runs five outer iterations. Each outer iteration allows up
  to ten PCG iterations. If you change ``sim.sweeps`` after calling
  ``enable_graph()``, call ``enable_graph()`` again before stepping.
* **Which preset should I use?** For cloth with self-contact and no moving
  rigid bodies, the default Hybrid DAT runs eight local passes during
  prediction and intermediate updates, then solves a coupled linear program
  on the final update. This applies to ungrouped triangle meshes with no
  plane or one ground plane at zero height. Static mesh obstacles are supported.
  Check the selected method with ``sim.dat_report()`` after a step.
  For a robot with body-to-body joints interacting with a deformable
  mesh, see :py:meth:`enjade.SolverSettings.mesh_hybrid`.


Use ``log_startup=True`` in ``SimulationCfg`` to log the environment count,
time step and solver budgets. See :doc:`viewer` to start Viser from the
same configuration.

Cloth sliding and long-range motion
-------------------------------------

When dragging cloth across a plane, you can enable either option independently.
Both are off by default.

.. code-block:: python

   cfg = SimulationCfg(
       sweeps=5,
       solver=SolverSettings(inner=10, pdas=True, coarse_modes=64),
   )

* ``pdas`` uses the previous iteration's friction estimate before projection
  to predict sliding at plane and deformable mesh contacts. It resets the
  predictor at each time step. Use this option with mesh FEM scenes.
* ``coarse_modes`` adds a global correction before each PCG solve. Choose at
  most as many modes as there are free cloth vertices. With 64 modes the
  correction solves a dense 192-by-192 system per environment and iteration.
