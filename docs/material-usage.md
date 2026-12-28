# Cloth, Shell, Solid, and ABD Material API

Declare cloth meshes, planes, and optional URDF robots inside `SceneCfg`. Meshes and materials can be reused across multiple cloth instances. Select pinned regions in local coordinates via `pin_where`.

```python
from enjade import ClothCfg, ClothGridCfg, ContactSettings, PlaneCfg, SceneCfg, ShellMaterial, Simulation

scene = SceneCfg(
    cloth={"cloth": ClothCfg(
        geometry=ClothGridCfg(size=0.37, vertices_per_side=41),
        position=(0.385, 0.005, 0.0005),
        material=ShellMaterial(
            young=1e6, poisson=0.25, thickness=0.0002, density=800,
            membrane_damping_time=0.001, bending_damping_time=0.01,
        ),
    )},
    planes={"ground": PlaneCfg()},
    contact=ContactSettings(radius=0.0005, margin=0.001),
)
simulation = Simulation(scene)
```

EnJade computes triangle masses, lumped vertex masses, membrane coefficients, bending stiffness, mesh-dependent edge weights, and material damping automatically—do not mutate `model.data` manually. By default, bending stiffness is derived from Young's modulus, thickness, and Poisson's ratio; to specify fabric bending independently, pass `bending_modulus` (N·m) explicitly without affecting membrane stiffness or mass. Damping is a physical material parameter and does not scale automatically with the iteration budget.

All inputs are interpreted in SI units; convert a model to centimeters with `scene.to_model().to_length_unit("cm")`. Here `density` is volumetric mass density. The geometry helper `rectangular_cloth_mesh` does not accept material or mass parameters.

Currently only native stable Neo-Hookean membrane and dihedral bending models are supported (`model="stvk"` raises an error rather than silently falling back). 3D rest vertices define the stress-free reference geometry without separate UV rest metrics. Contact uses the global `ContactSettings`; physical shell thickness does not implicitly alter the contact radius.

The canonical Franka cloth material configuration lives in `configs/franka/cloth.json`. Pass `--material path/to/config.json` to override it; run records store the full config, SHA-256 hash, and effective material inputs. The legacy relative `--bending-scale` flag was removed in favor of explicit `bending_modulus`.

```sh
.venv/bin/python examples/franka_cloth.py --material configs/franka/cloth.json --output results/franka-cloth
.venv/bin/python -m pytest tests/test_material_api.py
```

### Tetrahedral solids

Use `SolidMaterial` for a homogeneous solid with density in kg/m³, Young's modulus in Pa and rest vertices in metres. Supply positively oriented tetrahedra with zero-based indices. The native preparation kernel assigns one quarter of each cell's rest mass to each incident vertex. Pinning a vertex keeps its mass. Every vertex must belong to at least one cell.

```python
from enjade import SceneCfg, SolidCfg, SolidMaterial

solid = SolidCfg(
    vertices=[[0, 0, 0], [0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.06]],
    tets=[[0, 1, 2, 3]],
    material=SolidMaterial(density=500, young=1e4, poisson=0.3),
)
model = SceneCfg(solids={"object": solid}).to_model()
```

This tetrahedron weighs 18 g. Use `material.create_model(vertices, tets)` for a single mesh or `Model.mesh(..., mass=...)` for explicit nodal masses. Rebuild the native artifacts after updating an existing installation.

### Internal soft contact

By default, `ContactSettings(soft_self_contact=True)` permits surface
self-contact within each deformable mesh. For tetrahedral solids, only
boundary vertices, edges and faces participate. Vertex–triangle and
edge–edge pairs sharing a vertex are excluded. Set `soft_self_contact=False` for a solid
that should not collide with itself. EnJade identifies connected components
from triangle and tetrahedron connectivity when preparing the model.
Different components can still collide with each other and with rigid bodies.
Plane contact and particle motion flags are independent. Keep the global
`self_contact` switch enabled for mesh and body contacts.

The setting is stored with the model. Older files without the field use
the default. Rebuild the simulation after changing contact topology.

### Fixed-Parameter Mesh Refinement

In `examples/franka_fold.py`, `--grid 41` / `--grid 75` changes only mesh resolution while keeping `configs/franka/fold-cloth.json` material parameters, 37 cm geometry, contact radius, control, `dt`, and iteration budget unchanged. Mass is lumped by reference area, membrane energy is integrated over reference triangle areas, and bending weights scale by reference edge length and adjacent areas.

Full grasping behavior still depends on per-contact AL coefficients, collision geometry sampling, dihedral discretization anisotropy, and finite-iteration residuals; fixed iteration budgets do not imply resolution-independent error.

Area-scaled contact can be opted into with `ContactSettings(reference_area=25e-6)` (in m², automatically scaled on unit conversion). All resolutions share the same explicit `reference_area` rather than deriving it from vertex count (`0` keeps the default path). Currently supported for shell + rigid dual-state PCG; enable in the folding example via `--contact-reference-area 0.000025`.

## Affine Body Dynamics (ABD) Materials

Like `ShellMaterial`, ABD bodies are constructed from an `AffineMaterial`:

```python
from enjade.model.materials import AffineMaterial
from enjade import Simulation, SimulationCfg, SolverSettings

material = AffineMaterial(orthogonality_energy=1e5)  # J (matches default)
body = material.create_body(
    vertices,                 # m, local coordinates centered at COM
    faces,
    mass=0.1,                 # kg
    inertia=inertia_matrix,   # kg·m², 3x3 inertia about COM
    translation=(0, 0, 0.15),
    quaternion=(1, 0, 0, 0),  # w, x, y, z
    velocity=(0, 0, -1),      # m/s
    angular_velocity=(0, 0, 0),  # rad/s
    mode="dynamic",
    name="block",
)
model = model.with_bodies([body])
simulation = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)))
```

The orthogonality energy is $c \|A^\top A - I\|_F^2$, where `orthogonality_energy` is $c$. To convert from stiffness $\kappa$ (Pa) and reference volume $V$ (m³):

```python
material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
config = material.to_dict()
material = AffineMaterial(**config)
```

Mass, inertia, and geometry are always specified per body (never inferred from surface meshes). Unit conversion to cm scales $c$ by $100^2$. Regression test: `.venv/bin/python -m pytest tests/test_affine.py`.
