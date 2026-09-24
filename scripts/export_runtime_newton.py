"""Read-only native Newton reference for vertex_lab scene NPZ (run in Newton env)."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import newton
import warp as wp
from newton.solvers import SolverVBD


def run(args):
    with np.load(args.model, allow_pickle=False) as data:
        a = {k: data[k].copy() for k in data.files}
    c = json.loads(str(a["metadata"]))["contact"]
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    for q, mass, flag in zip(a["rest"], a["particle_mass"], a["particle_flags"]):
        builder.add_particle(
            wp.vec3(*map(float, q)),
            wp.vec3(0.0),
            float(mass),
            radius=c["radius"],
            flags=int(flag),
        )
    for row, mat in zip(a["tri_indices"], a["tri_materials"]):
        builder.add_triangle(
            *map(int, row),
            tri_ke=float(mat[0]),
            tri_ka=float(mat[1]),
            tri_kd=float(mat[2]),
        )
    for row, mat, rest in zip(
        a["edge_indices"], a["edge_bending_properties"], a["edge_rest_angle"]
    ):
        builder.add_edge(
            *map(int, row),
            rest=float(rest),
            edge_ke=float(mat[0]),
            edge_kd=float(mat[1]),
        )
    if len(a["tet_indices"]) or len(a["planes"]):
        raise ValueError("This reference probe is the surface-only near-edge case")
    builder.color()
    model = builder.finalize(device="cuda:0")
    for name in (
        "tri_poses",
        "tri_materials",
        "tri_areas",
        "edge_rest_length",
        "edge_rest_angle",
        "edge_bending_properties",
        "particle_colors",
    ):
        getattr(model, name).assign(a[name])
    model.particle_color_groups = [
        wp.array(
            np.flatnonzero(a["particle_colors"] == color).astype(np.int32),
            dtype=int,
            device=model.device,
        )
        for color in range(int(a["particle_colors"].max()) + 1)
    ]
    model.soft_contact_mu = c["friction"]
    model.soft_contact_kd = c["damping"]
    solver = SolverVBD(
        model,
        iterations=args.sweeps,
        particle_enable_self_contact=True,
        particle_self_contact_radius=c["radius"],
        particle_self_contact_margin=c["margin"],
        particle_conservative_bound_relaxation=0.9,
        particle_edge_parallel_epsilon=1e-6,
        particle_collision_detection_interval=1,
        particle_topological_contact_filter_threshold=0,
        particle_rest_shape_contact_exclusion_radius=c["rest_exclusion"],
        particle_vertex_contact_buffer_size=128,
        particle_edge_contact_buffer_size=128,
        particle_avbd=True,
        particle_avbd_alpha=c["alpha"],
        particle_avbd_beta=c["beta"],
        particle_avbd_gamma=c["gamma"],
        particle_avbd_k_start=c["stiffness"],
    )
    si, so = model.state(), model.state()
    control = model.control()
    q = [si.particle_q.numpy()]
    velocities = [si.particle_qd.numpy()]
    counts = []
    traces = {}
    original_prepare = solver.soft_avbd.prepare_self
    frame = [0]

    def prepare(state):
        first = solver.soft_avbd.first_self
        original_prepare(state)
        if first:
            d = solver.soft_avbd.self_data
            count = int(d.count.numpy()[0])
            prefix = f"frame{frame[0]}_"
            for key in ("keys", "corners", "weights", "normals", "lam", "k", "c0"):
                traces[prefix + key] = getattr(d, key).numpy()[:count]
            traces[prefix + "q"] = state.particle_q.numpy()
            traces[prefix + "old_q"] = solver.particle_q_prev.numpy()
            traces[prefix + "inertia"] = solver.inertia.numpy()

    solver.soft_avbd.prepare_self = prepare
    for step in range(args.steps):
        frame[0] = step
        si.clear_forces()
        solver.step(si, so, control, None, args.dt)
        si, so = so, si
        q.append(si.particle_q.numpy())
        velocities.append(si.particle_qd.numpy())
        counts.append(int(solver.soft_avbd.self_data.count.numpy()[0]))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=np.array(q),
        v=np.array(velocities),
        counts=np.array(counts),
    )
    np.savez_compressed(args.output / "first-sweep.npz", **traces)
    sources = [
        Path(newton.__file__).parent / "_src" / p
        for p in [
            "solvers/vbd/solver_vbd.py",
            "solvers/vbd/soft_avbd.py",
            "solvers/vbd/tri_mesh_collision.py",
            "geometry/kernels.py",
        ]
    ]
    report = dict(
        source="Local modified Newton, not Moto production or official upstream baseline",
        dt=args.dt,
        sweeps=args.sweeps,
        steps=args.steps,
        min_height_above_base_m=float(np.min(np.array(q)[1:, 3:, 2] - 0.01)),
        final_positions=q[-1].tolist(),
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        explicit_differences="Native static BVH queries (no swept predictor extension); native geometry construction; native incidence/reduction order. Material arrays, masses, flags, colors, contact parameters and step budgets matched.",
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dt", type=float, default=1 / 240)
    p.add_argument("--sweeps", type=int, default=10)
    p.add_argument("--steps", type=int, default=60)
    run(p.parse_args())
