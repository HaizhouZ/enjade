Create a simulation
===================

Pass the scene configuration from :doc:`modeling` to create a simulation.

.. code-block:: python

   from enjade import Simulation, SimulationCfg

   sim = Simulation(scene, cfg=SimulationCfg(dt=1/120, sweeps=5))

Here each step advances time by 1/120 of a second. The solver runs five
outer iterations per step. To change the work done inside each
iteration, continue to :doc:`configuration`.

One model, multiple environments
--------------------------------

To simulate four copies of the same scene, set ``num_envs`` when you
create the simulation. Each copy has its own positions and velocities.

.. code-block:: python

   batch = Simulation(scene, num_envs=4, cfg=SimulationCfg(dt=1/120, sweeps=5))
   print(batch.num_envs)  # 4

Use ``sim.world`` for a single environment and ``batch.worlds[0]`` for
the first of several. See :doc:`batch` for running a batch on the GPU.
