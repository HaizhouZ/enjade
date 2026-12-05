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
Reset invalidates the captured run. Capture again to start a new rollout.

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
simulation until reset.

Run the complete example
------------------------

:download:`cloth_batch.py <../../examples/cloth_batch.py>` builds a named
cloth and floor, runs a captured batch, and prints the mean cloth height
in each environment. After installing EnJade, run it from the repository
root.

.. code-block:: bash

   python examples/cloth_batch.py --envs 4 --steps 10

Add ``--viewer`` to open the same scene in Viser.
