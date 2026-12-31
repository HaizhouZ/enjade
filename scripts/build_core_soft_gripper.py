"""Kinematically driven interior core, free deformable coating; native production solver."""

from pathlib import Path
import sys
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from enjade.backend.runtime import Tensor  # noqa: E402
from enjade import MeshCfg, Model, PlaneCfg, SceneCfg  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--coat-mm", type=float, default=0.5)
p.add_argument("--young-mpa", type=float, default=0.3)
p.add_argument("--poisson", type=float, default=0.45)
p.add_argument("--inner-mm", type=float, default=0)
p.add_argument("--tag", default="")
p.add_argument("--source", type=Path, default=ROOT / "data/grasp-cm")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
name = (
    f"core-E{a.young_mpa:g}-coat{a.coat_mm:g}"
    + (f"-inner{a.inner_mm:g}" if a.inner_mm else "")
    + (f"-nu{a.poisson:g}" if a.poisson != 0.45 else "")
    + a.tag
)
scene = a.output
scene.mkdir(parents=True, exist_ok=False)
m = Model.load(a.source / "model.npz")
if m.length_unit != "cm":
    raise ValueError("Core/coating builder requires a cm scene")
mo = dict(np.load(a.source / "motion.npz"))
g = mo["group"]
original = m.clone()
core = np.zeros(len(m.rest), bool)
surface = np.zeros(len(m.rest), bool)
normal = np.zeros_like(m.rest, dtype=float)
audit = []
for side in [1, 2]:
    faces = m.data.tri_indices[(g[m.data.tri_indices] == side).all(1)]
    surf = np.unique(faces)
    surface[surf] = True
    vv = np.flatnonzero(g == side)
    inside = np.setdiff1d(vv, surf)
    root = vv[(m.data.particle_flags[vv] & 1) == 0]
    core[inside] = True
    core[root] = True
    x = m.rest.astype(float)
    n = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    for j in range(3):
        np.add.at(normal, faces[:, j], n)
    audit.append(
        dict(
            side=side,
            interior_vertices=len(inside),
            root_vertices=len(root),
            free_surface_vertices=int(np.sum((g == side) & surface & ~core)),
        )
    )
normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
if a.coat_mm or a.inner_mm:
    z = m.rest[:, 2].astype(float)
    taper = np.zeros(len(z))
    for side in [1, 2]:
        mask = g == side
        s = np.clip((z[mask].max() - z[mask]) / 1.0, 0, 1)
        taper[mask] = s * s * (3 - 2 * s)
    inward = np.maximum(normal[:, 1] * np.where(g == 1, 1.0, -1.0), 0.0)
    offset = (a.coat_mm + a.inner_mm * inward**2) / 10
    delta = normal * offset[:, None] * taper[:, None] * (surface & ~core)[:, None]
    x = m.rest.astype(float) + delta
    mesh = MeshCfg(
        positions=x,
        triangles=m.data.tri_indices,
        tets=m.data.tet_indices,
        mass=m.data.particle_mass,
        collision_thickness=m.data.collision_thickness,
        pinned=np.flatnonzero(core),
        solid=(a.young_mpa * 1e4, a.poisson, 0.1),
    )
    planes = {f"plane{i}": PlaneCfg(normal=tuple(row[:3]), offset=row[3]) for i, row in enumerate(m.planes)}
    rebuilt = SceneCfg(fem=mesh, planes=planes, contact=m.contact, name=name).to_model()
    rebuilt.length_unit = "cm"
    # The mesh builder returns device tensors. Edit the saved model on the host.
    rebuilt.rest = rebuilt.rest.numpy()
    for key, value in vars(rebuilt.data).items():
        if isinstance(value, Tensor):
            setattr(rebuilt.data, key, value.numpy())
    for key in ("tri_indices", "tet_indices", "edge_indices"):
        np.testing.assert_array_equal(getattr(rebuilt.data, key), getattr(m.data, key))
    rebuilt.data.tri_materials = m.data.tri_materials.copy()
    rebuilt.data.edge_bending_properties = m.data.edge_bending_properties.copy()
    rebuilt.data.particle_flags[g == 0] = m.data.particle_flags[g == 0]
    # Preserve original cloth rest quantities bitwise.
    cloth_faces = (g[m.data.tri_indices] == 0).all(1)
    cloth_edges = (g[np.maximum(m.data.edge_indices, 0)] == 0).all(1)
    for mask, fields in ((cloth_faces, ("tri_poses", "tri_areas")),
                         (cloth_edges, ("edge_rest_angle", "edge_rest_length"))):
        for key in fields:
            getattr(rebuilt.data, key)[mask] = getattr(m.data, key)[mask]
    m = rebuilt
else:
    m.data.particle_flags[core] = 0
    mu = a.young_mpa * 1e4 / (2 * (1 + a.poisson))
    lam = a.young_mpa * 1e4 * a.poisson / ((1 + a.poisson) * (1 - 2 * a.poisson))
    m.data.tet_materials[:] = [mu, lam, 0.1]
m.name = name
m.validate()
m.save(scene / "model.npz")
np.testing.assert_array_equal(m.rest[g == 0], original.rest[g == 0])
np.testing.assert_array_equal(m.rest[core], original.rest[core])
np.testing.assert_array_equal(m.data.particle_mass, original.data.particle_mass)
np.savez_compressed(
    scene / "structure.npz", core=core, surface=surface, original_rest=original.rest
)
mo["roots"] = np.flatnonzero(core).astype(np.int32)
tail = np.repeat(mo["targets"][-1:], 96, axis=0)
s = np.clip(np.arange(1, 97) / 48, 0, 1)
s = s * s * (3 - 2 * s)
tail[:, :, 1] += (mo["targets"][0, :, 1] - tail[0, :, 1])[None, :] * s[:, None]
mo["targets"] = np.concatenate([mo["targets"], tail])
np.savez_compressed(scene / "motion.npz", **mo)
report = dict(
    name=name,
    core="interior and original roots, prescribed by unchanged rigid translation targets",
    coating_young_Pa=a.young_mpa * 1e6,
    poisson=a.poisson,
    damping_SI=10,
    coating_expansion_mm=a.coat_mm,
    inner_additional_mm=a.inner_mm,
    fingers=audit,
    solver="production Simulation, inertial predictor",
    original_204_frame_targets_unchanged=True,
    release_frames=96,
    cloth_inputs_unchanged=True,
)
(scene / "design.json").write_text(json.dumps(report, indent=2) + "\n")
print("DESIGN", json.dumps(report), flush=True)
