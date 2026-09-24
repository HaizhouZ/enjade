"""Export the original soft-gripper model/driver without importing Warp at runtime.

Run once with the local Newton environment. External repositories remain read-only.
"""

import argparse
from pathlib import Path
import sys
import json
import hashlib
import inspect
import numpy as np


def run(args):
    sys.path.insert(0, str(args.moto / "tests/python"))
    from newton_soft_gripper_scene import build, SOURCE
    from newton.solvers import SolverVBD

    model, scene = build()
    solver = SolverVBD(
        model,
        iterations=100,
        particle_enable_self_contact=True,
        particle_self_contact_radius=0.00025,
        particle_self_contact_margin=0.0005,
        particle_topological_contact_filter_threshold=1,
        particle_rest_shape_contact_exclusion_radius=0.001,
        particle_vertex_contact_buffer_size=32,
        particle_edge_contact_buffer_size=32,
        particle_collision_detection_interval=1,
        friction_epsilon=0.001,
        particle_avbd=True,
        particle_avbd_k_start=100.0,
    )
    fields = [
        "particle_mass",
        "particle_flags",
        "particle_colors",
        "tri_indices",
        "tri_poses",
        "tri_materials",
        "tri_areas",
        "edge_indices",
        "edge_rest_angle",
        "edge_rest_length",
        "edge_bending_properties",
        "tet_indices",
        "tet_poses",
        "tet_materials",
    ]
    data = {key: getattr(model, key).numpy() for key in fields}
    c = dict(
        radius=0.00025,
        margin=0.0005,
        friction=1.6,
        damping=2.0,
        alpha=solver.soft_avbd.alpha,
        beta=solver.soft_avbd.beta,
        gamma=solver.soft_avbd.gamma,
        stiffness=solver.soft_avbd.k_start,
        rest_exclusion=0.001,
        capacity=args.capacity,
        self_contact=True,
        plane_radius=0.00025 + float(model.shape_margin.numpy()[0]),
        plane_margin=0.0005 + 0.00025 + float(model.shape_margin.numpy()[0]),
        plane_friction=float(
            np.sqrt(model.soft_contact_mu * model.shape_material_mu.numpy()[0])
        ),
        plane_damping=float(
            0.5 * (model.soft_contact_kd + model.shape_material_kd.numpy()[0])
        ),
        plane_frozen=True,
        swept_prediction=False,
        dat_epsilon=float(solver.trimesh_collision_detector.edge_edge_parallel_epsilon),
        dat_gamma=float(solver.particle_conservative_bound_relaxation),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "model.npz",
        rest=scene["rest"],
        planes=np.array([[0, 0, 1, 0]], np.float32),
        metadata=np.array(json.dumps(dict(name="original-soft-grasp", contact=c))),
        **data,
    )
    np.savez_compressed(
        args.output / "motion.npz",
        targets=scene["targets"],
        group=scene["group"],
        roots=np.concatenate(scene["roots"]),
        tet=scene["tet"],
    )
    sources = [
        Path(inspect.getfile(build)),
        Path(inspect.getfile(SolverVBD)),
        Path(inspect.getfile(type(solver.soft_avbd))),
    ]
    (args.output / "manifest.json").write_text(
        json.dumps(
            dict(
                source=str(SOURCE),
                vertices=len(scene["rest"]),
                triangles=len(data["tri_indices"]),
                edges=len(data["edge_indices"]),
                tets=len(data["tet_indices"]),
                frame_dt=1 / 120,
                substeps=4,
                sweeps=100,
                contact=c,
                source_sha256={
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                },
                targets_sha256=hashlib.sha256(scene["targets"].tobytes()).hexdigest(),
                differences="Ground is represented as its analytic plane; original finite plane extends 10 m and is only equivalent while particles stay within its interior. This scene selects native static prediction queries. Reductions/contact ordering can differ.",
            ),
            indent=2,
        )
        + "\n"
    )
    print((args.output / "manifest.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--moto", type=Path, default=Path("/home/harper/Documents/moto_sim"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--capacity", type=int, default=16384)
    run(p.parse_args())
