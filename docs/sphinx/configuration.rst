Configure the solver
====================

To reuse the same time step and solver settings across several runs,
set them on a configuration first. This builds the solver once per
simulation.

>>> from enjade import SimulationCfg
>>> cfg = SimulationCfg(dt=1/120, sweeps=5)
>>> cfg.solver.inner = 10
>>> cfg.solver.linesearch
True
>>> cfg.solver.inner
10

Trial line search defaults to on. Use ``cfg.solver.linesearch = False``
to disable it. Worlds containing MPM or rods and fluid-only worlds skip
the search. Reference-area soft contact and some 6D rigid models issue
a warning and run without it.
Check ``sim.effective_pcg_options`` for the settings applied to each world.

For mesh contacts, the default ``"endpoint"`` search accepts the largest
candidate step that passes the Armijo test. To compare the work along each
candidate step using Gauss quadrature, select ``"integral"`` before creating
the simulation. This costs more per step and leaves contact compliance unchanged.

>>> cfg.solver.linesearch_method = "integral"
>>> cfg.solver.linesearch_method
'integral'

Both methods require ``linesearch=True``. The dedicated rigid-body search uses
quadrature. See :doc:`math/runtime` for the candidate selection rules.

.. code-block:: python

   sim = Simulation(scene, cfg=cfg)

Each simulation copies the settings. Changes to ``cfg`` affect future
runs. If you already created a simulation, you can edit its solver before
the first step or graph capture. Each edit may rebuild the solver.
The rebuild preserves joint commands, external body forces and
kinematic targets across changes of rigid coordinates. See the
:doc:`mathematical reference <mathematics>` for the equations behind
each stage.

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
  rigid bodies, the default Hybrid DAT runs eight local passes at
  each intermediate update, then solves a coupled linear program
  on the final update. This applies to ungrouped triangle meshes with no
  plane or one ground plane at zero height. Static mesh obstacles are supported.
  By default, the final LP scales each cloth vertex’s displacement by one
  fraction, preserving its direction. Set ``cloth_final_lp="component"`` in
  ``SolverSettings`` to scale X, Y and Z independently. This choice affects
  only the final cloth update and works with both unit and mm coordinates.
  Automatic selection runs separately for each world. Check
  ``sim.effective_pcg_options[i].hybrid_dat_coordinates`` for world ``i``.
  Use ``sim.dat_report(i)`` for Hybrid DAT or global CCD diagnostics.
  Local DAT has no such report.
  For a robot with body-to-body joints interacting with a deformable
  mesh, see :py:meth:`enjade.SolverSettings.mesh_hybrid`.


Use ``sim.replace_world(i, model, positions, velocities)`` to replace a single
environment. Pass ``None`` for both state arrays to start from the model's
initial state. Other environments keep their current trajectories. A successful
replacement invalidates the old graph. After advancing time, use ``sim.step()``
to continue and ``sim.enable_graph()`` to recapture single steps. A failed
replacement leaves the previous run usable.

Replacement collects any pending device result. When worlds have advanced by
different numbers of frames, use the current run to advance the lagging worlds
to the same frame before replacing one. A failed step requires ``reset()``.
Call ``reset()`` after ``world.update_material(...)`` to rebuild material
data before stepping or recording a new graph.

Supply kinematic goals through ``world.set_body_target()`` as a
translation and a scalar-first quaternion. Resetting or replacing that
world restores its initial commands.

An online contact edit must satisfy the same contact-width constraints
as a new model. Global CCD records the radius by value. Change the
radius through world replacement or switch back to DAT before editing it.
The cloth-only FB variant requires a radius of 0.5 mm.

Use ``log_startup=True`` in ``SimulationCfg`` to log the environment count,
time step and solver budgets. See :doc:`viewer` to start Viser from the
same configuration.

Iteration budgets and early exits
---------------------------------

The default solver forwards a search direction between outer iterations
within one physical step. With ``inner=10``, the seed uses one slot and
up to nine ordinary conjugate-gradient updates remain. Disabling
``residual_forwarding`` allows ten ordinary updates.

On supported scenes, ``inner_rtol`` tests the linear residual relative to
the original right-hand side. ``outer_speed`` tests the raw direction
before line search. Both default to ``None``. See
:doc:`math/residual-forwarding-experiment` for the tests and
:doc:`math/solver-cost-model` for interpreting the counters.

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
  ``sim.set_coarse_correction(False)`` suspends the correction across world
  replacements and budget edits. Changing the number of modes or calling
  ``sim.reset()`` without selectors restores the configured setting.

Choose a contact law
--------------------

Set the contact law on the scene before creating the simulation.

.. code-block:: python

   scene.contact.normal_form = "minmap"
   sim = Simulation(scene, cfg=cfg)

The default **fb** and the alternative **minmap** use scalar normal and
radial friction equations. See :doc:`math/contact-complementarity` for the
gap convention and :doc:`math/fb-physical-force` for the force update.

By default, friction uses the normal load at the start of each outer
iteration when assembling the system and evaluating the line search.
After the position update, the solver projects the tangential force onto
the Coulomb disk of the newly recovered normal load. A new contact with
zero incoming load starts contributing friction on the next iteration.

Set ``scene.contact.freeze_friction_limit`` before creating the simulation.
The setting selects where to reuse the incoming load.

=========================  ========================  =================
Setting                    Assembly and line search  Final projection
=========================  ========================  =================
``"assembly"`` (default)   Incoming                  Recovered
``"neither"``              Predicted                 Recovered
``"both"``                 Incoming                  Incoming
``"recovery"``             Predicted                 Incoming
=========================  ========================  =================

For example, set ``scene.contact.freeze_friction_limit = "neither"`` to use
the previous predicted-load formulation. Freezing the final projection
can leave the tangential force above the updated limit during unloading.

Contact distances and warnings
------------------------------

In a metre-based scene, contact starts 0.5 mm outside the physical surfaces.
The first 0.1 mm of the normal response is compliant. Set
``scene.contact.soft_contact_width = 0.0`` for a hard response on rows that inherit the scene width.
The effective scene width is capped at the corresponding contact radius.
A positive rigid-body width can override it on mixed mesh rows. See
:doc:`math/fb-physical-force` for the crossover between the two branches.

Leave ``scene.contact.margin`` at ``None`` for a 1 mm candidate range including
thickness. EnJade widens it when needed to cover contact onset. An explicit
margin is measured from the surfaces, so the search adds thickness to it.

Install ``enjade[diagnostics]`` and set ``SimulationCfg(contact_warning_interval=1)``
to check every completed step. The first detected conflict reports the world,
contact IDs and minimum uniform relaxation needed after allowing for compliance.
The check covers live linearized normal constraints, including self-contact.
It excludes friction, joint limits and DAT displacement bounds. A warning
applies to the current contact geometry only. An unchanged conflict is
reported once.

The check reads back GPU data and runs a sparse linear program on the host.
It is off by default, including in the viewer.
Device runs check on result collection when clocks agree and no error
was reported. The interval still applies.

Compare cloth motion with DAT and CCD
-------------------------------------

CCD requires a source build configured with the libuipc checkout and
headers (CMake options ``VERTEX_LIBUIPC_SOURCE`` and ``VERTEX_LIBUIPC_DEPS``).
For DAT alone, pass ``--method dat``. To enable the comparison, build
the optional target first.

.. code-block:: console

   cmake --build build/cmake --target enjade_libuipc_accd

From the repository root, run the same pressure plate over eight layers
of cloth with both solvers. The plate settles for half a second, then its
target moves 60 mm over 0.75 seconds. The example reports how far the
plate and the cloth actually travel along the drive axis.

.. code-block:: console

   python examples/folded_cloth_drag.py --hz 30 --output results/drag-30
   python examples/folded_cloth_drag.py --hz 120 --output results/drag-120

Choose a new output directory for each run, or omit the output option
to print the measurements only. Use ``--method dat`` or ``--method ccd``
to run just one solver. The supported rates are 30, 60 and 120 Hz.
All rates use the same 100 kPa material, a 0.5 mm compliant layer,
five outer iterations and ten PCG iterations per outer iteration.

Compare plate travel with the command to spot stalls. If the plate moves
but the cloth stays behind, inspect the saved vertex positions for slip
between layers. Each NPZ stores positions in metres, including the rigid
mesh vertices after the cloth. The JSON file records the solver settings
and displacements in millimetres.
