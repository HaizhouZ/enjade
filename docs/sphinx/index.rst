EnJade
======

EnJade simulates deformable objects and articulated robots on NVIDIA GPUs.
Source code and issue tracking live on `GitHub <https://github.com/HaizhouZ/enjade>`_.
After :doc:`installation <install>`, try dropping a sheet of cloth.
This example advances the sheet by one frame and prints its first vertex's
position.

.. code-block:: python

   from enjade import ClothCfg, PlaneCfg, SceneCfg, Simulation, SimulationCfg

   scene = SceneCfg(
       planes={"floor": PlaneCfg()},
       cloth={"towel": ClothCfg(position=(0, 0, 0.15))},
   )
   sim = Simulation(scene, cfg=SimulationCfg(dt=1/120, sweeps=5))
   sim.step()
   print(sim.world.positions()[0])

Follow the first four chapters in order. Each picks up where the previous
one ends. The remaining guides show how to add a robot, watch a simulation
and run several environments together. For the equations behind a time
step, follow the :doc:`mathematics` from prediction to accepted motion.

.. toctree::
   :maxdepth: 2

   install
   1. Configure a scene <modeling>
   2. Create a simulation <simulation>
   3. Configure the solver <configuration>
   4. Step and read state <state>
   robots
   viewer
   batch
   mathematics
   api
   known_issues
