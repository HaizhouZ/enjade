Step and read state
===================

Read the vertex positions before and after a step to see how far the
cloth moved. The first index selects a vertex. Its three coordinates
are ordered x, y, z.

.. code-block:: python

   before = sim.world.positions().copy()
   sim.step()
   after = sim.world.positions()
   print(sim.time)                   # elapsed simulation time in seconds
   print(after.shape)                # one row per vertex
   print((after - before).mean(axis=0))  # average displacement
   print(sim.world.velocities().mean(axis=0))

Read an object by name
----------------------

If you built the hanging towel in :doc:`modeling`, use the name you gave
it in ``scene.cloth`` to read just that sheet, even after adding other objects.

.. code-block:: python

   print(sim.world.model.shell_names)  # names available for lookup
   positions = sim.world.positions("towel")
   velocities = sim.world.velocities("towel")

For joint positions and motor targets, see :doc:`robots`.

Start over
----------

Call ``sim.reset()`` to return to the initial state. Read the world from
the simulation again after resetting.

.. code-block:: python

   sim.reset()
   print(sim.time)  # 0.0
   sim.view()

Click **Run** in the :doc:`viewer` to watch the scene move.
For a batch, :ref:`episode-resets` describes how to restart individual
worlds in place. The :doc:`math/runtime` chapter explains which state
is committed after a step.
