Configure a scene
=================

Use ``SceneCfg`` for every new scene. Object names identify the same
samples when reading positions and velocities from the simulation.

===========================  =================================================================
Scene field                  Input
===========================  =================================================================
``cloth``                    Named ``ClothCfg`` entries, including ``FibericFEM.box()``
``solids``                   Named tetrahedral ``SolidCfg`` entries
``fem``                      One ``MeshCfg``, ``FiberRodCfg``, ``ClothCfg`` or ``SolidCfg``
``rods``                     Named Cosserat ``RodCfg`` entries
``mpm``                      Named ``MPMCfg`` entries for bulk, particles, sheets or rods
``fluids``                   Named ``STFLIPCfg`` entries
``robot``                    One ``URDFCfg`` or ``MJCFCfg``
``obstacles``, ``joints``    Tuples of ``BodyModel`` and ``JointModel`` entries
``planes``                   Named ``PlaneCfg`` entries
===========================  =================================================================

Choose ``fem`` for one object named ``"fem"`` or use ``cloth`` and ``solids``
to supply named meshes. The simulation owns the live material state.
To reuse a scene, call ``scene.to_model().save(path)`` and pass
``Model.load(path)`` to ``Simulation``. Rebuild archives with missing or
inconsistent material layouts from the original scene.

Drop a sheet onto the floor
---------------------------

This square sheet is 24 cm wide and starts 15 cm above the floor.
With no fixed vertices, the entire sheet falls.

.. code-block:: python

   from enjade import ClothCfg, ClothGridCfg, PlaneCfg, SceneCfg, ShellMaterial

   scene = SceneCfg(
       planes={"floor": PlaneCfg()},
       cloth={
           "towel": ClothCfg(
               geometry=ClothGridCfg(size=0.24),
               material=ShellMaterial(young=1e5, density=500, thickness=0.001),
               position=(0, 0, 0.15),
           ),
       },
   )

Pass ``scene`` to :doc:`simulation` to run it. Increase ``young`` (Pa)
to make the fabric harder to stretch. Set ``vertices_per_side`` on
``ClothGridCfg`` to refine the mesh while keeping its physical size.

Hang a towel by one edge
------------------------

To hold the edge with the smallest local y coordinate, set a pin rule
before creating the simulation.

.. code-block:: python

   scene.cloth["towel"].position = (0, 0, 0.4)
   scene.cloth["towel"].pin_where = lambda x, y, z: y == y.min()

The rule receives arrays of mesh-local coordinates in metres. Return
one boolean per vertex. Each vertex where the rule returns true stays
fixed at its initial position.

Use your own cloth shape
------------------------

For a garment or an irregular cutout, provide vertices and triangle
indices with ``TriangleMeshCfg``. This scarf hangs from its wide edge.

.. code-block:: python

   from enjade import TriangleMeshCfg

   scarf = ClothCfg(
       geometry=TriangleMeshCfg(
           vertices=[(-0.15, 0, 0), (0.15, 0, 0), (0, 0, -0.20)],
           faces=[(0, 1, 2)],
       ),
       position=(0.4, 0, 0.4),
       pin_where=lambda x, y, z: z >= z.max() - 0.005,
   )
   scene.cloth["scarf"] = scarf

The rule holds the top 5 mm of the scarf. It selects the same region if
you translate the scarf or reorder the mesh vertices. To include a robot
in the same scene, see :doc:`robots`.
