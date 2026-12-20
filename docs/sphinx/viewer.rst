Inspect a scene in Viser
========================

Want to see how the cloth responds to a pull? Install the viewer extra
and run this example in a terminal.

.. code-block:: python

   from enjade import ClothCfg, SceneCfg, Simulation

   scene = SceneCfg(cloth={"towel": ClothCfg(
       position=(0, 0, 0.2),
       pin_where=lambda x, y, z: y == y.min(),
   )})
   sim = Simulation(scene)
   sim.view(port=8080)

Open the link printed in your terminal. Click **Run** to start and **Pause** to stop. When paused, click
**Single step** to advance one frame. Drag a body or cloth directly
in the viewport and release the mouse to remove the force. Rigid-body
drag scales with the mass connected by dynamic joints and applies damping.
Use **World**
to choose an environment, or clear **Show all worlds** to isolate it.
**Reset** returns to the initial state. Playback continues if it was running
and stays paused if it was paused.

Click **Record video** to capture the current viewport, including camera
motion. **Stop and download** saves an MP4. Recording requires FFmpeg
with the H.264 encoder on the machine running EnJade.

In **Display**, use **Mesh** to switch between visual and collision
geometry when visual meshes are available. **Wireframe** shows the edges
of the displayed meshes, including cloth. **Contacts** shows contact
points for the selected world. **Contact forces** overlays the force
directions with lengths scaled by magnitude. These overlays read
contact data only when enabled and refresh at 10 Hz during a drag.

The Franka and Wuji replays use the same **Run**, **Pause**, **Reset** and
**Display** controls. For recordings without contact forces, **Contacts**
marks nearby surface vertices based on the saved geometry. **Contact forces**
is disabled for these recordings.

The compact plot shows simulation FPS over the last 12 seconds. Hover
over the curve to read a sample in the legend. The play state, simulation
time, and latest step duration appear above the chart. Geometry and contact overlays
transfer data to the host. Run without Viser to measure GPU throughput.

For application-controlled stepping and display, use a context manager.
Call ``update()`` from your application loop to process queued controls.

.. code-block:: python

   from enjade.common.viewer import Viewer

   with Viewer(sim) as viewer:
       viewer.set_running(True)
       for frame in range(120):
           viewer.update(publish=frame % 4 == 0)

Enable Viser and startup logging
--------------------------------

To start Viser when you create the simulation, enable it in
``SimulationCfg``. Enable startup logging to include the browser address
in the ``enjade`` log.

.. code-block:: python

   import logging
   from enjade import SimulationCfg

   logging.basicConfig(level=logging.INFO)
   cfg = SimulationCfg(log_startup=True, viewer=True, viewer_port=8080)
   sim = Simulation(scene, cfg=cfg, num_envs=4)
   print(sim.viewer.url)
   sim.view()

``sim.view()`` runs the interactive loop on the existing server. If your
application calls ``sim.step()`` itself, those steps also publish geometry
while the server is enabled. Use ``sim.close_viewer()`` to close the server.

Read simulation FPS
-------------------

Read ``sim.fps`` or ``viewer.fps`` after a synchronous step. The number
shown in Viser is the reciprocal of the last completed step's time.
Each step advances all environments once. FPS excludes viewer publishing
and playback delays. It is zero before the first step or after a full rebuild.
Reading it adds no GPU timers, synchronization or readback.

Asynchronous realtime simulation
--------------------------------

``Viewer(sim, asynchronous=True)`` submits steps without waiting for the
GPU to finish. Call ``viewer.update()`` to poll each frame and dispatch
queued controls. Drag forces and resets are applied between completed
steps. During dragging, the viewer samples the grab point up to 30 times
per second and retains the force on the device between updates. Once two
steps have completed, ``viewer.fps`` in this mode reports the observed step
rate over recent completions, including playback pacing.

The :download:`G1 drop example <../../examples/g1_drop_viewer.py>` uses
this mode. Pass a saved G1 drop model to the script. In the browser,
click **Run** to drop G1. **Reset** restores the initial pose and
velocity. Drag G1 directly in the viewport.
Pass ``--visual-mjcf`` with the G1 visual asset file to enable **Visual**
and **Both** in the **Mesh** menu.

The :download:`Franka cloth example <../../examples/franka_cloth_viewer.py>`
keeps the robot stationary while the cloth remains interactive. Pass
``--visual-mjcf`` pointing to ``franka_emika_panda/panda.xml`` from
MuJoCo Menagerie to load the detailed robot meshes.
Enable **Wireframe** to inspect the 41 × 41 cloth grid in either mesh mode.
While you hold the mouse button, the grab vertex follows a kinematic
target and the rest of the cloth continues to simulate. Releasing the
button restores the vertex to the dynamics solve. Large cursor jumps are
spread over several simulation frames.

In **Solver**, choose **DAT** or **CCD** under **Truncation** and click
**Apply solver settings**. The method changes between frames without resetting the scene.
CCD requires the optional libuipc ACCD target described in :doc:`configuration`.

To change only the iteration budget, set **Outer iterations** and **PCG iterations**, then click
**Apply solver settings**. The viewer applies the budget between frames and
continues from the current state. The first update may take longer while
the CUDA graph is recaptured. Use ``iteration_controls=True`` to enable these
controls on an asynchronous viewer that uses the standard mesh solver.
