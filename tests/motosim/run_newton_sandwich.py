# ruff: noqa: E402
"""Native local Newton soft AVBD comparison, using the saved sandwich input."""

import sys
from pathlib import Path

NEWTON = Path("/home/harper/Apps/newton")
sys.path[:0] = [str(NEWTON), "src"]
import argparse
import hashlib
import inspect
import json
import subprocess
import numpy as np
import warp as wp
import newton
from vertex_lab.model import Model
from vertex_lab.body_model import rotation


@wp.kernel
def pair_friction(
    count: wp.array[int], shapes: wp.array[int], plane: int, mu: wp.array[float]
):
    i = wp.tid()
    if i < count[0]:
        mu[i] = 0.4 if shapes[i] == plane else 1.5


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--source", type=Path, default=Path("results/motosim-ipc-fix/cloth_sandwich")
    )
    ap.add_argument("--k-start", type=float)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--trace", action="store_true", help="Read-only sweep diagnostics")
    ap.add_argument("--soft-solver", choices=("avbd", "vbd"), default="avbd")
    ap.add_argument("--extended-dat", action="store_true")
    a = ap.parse_args()
    if a.trace and a.soft_solver != "avbd":
        ap.error("--trace currently inspects soft AVBD multipliers only")
    a.output.mkdir(parents=True, exist_ok=False)
    source = a.source
    m = Model.load(source / "model.npz")
    meta = json.loads((source / "run.json").read_text())
    assert m.units_per_meter == 1
    assert Path(newton.__file__).is_relative_to(NEWTON)
    n = m.soft_vertex_count
    builder = newton.ModelBuilder(gravity=tuple(meta["gravity"]))
    mu, lam, damp = m.data["tri_materials"][0, :3]
    B, bd = m.data["edge_bending_properties"][0, :2]
    builder.add_cloth_mesh(
        pos=wp.vec3(),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(),
        vertices=m.rest[:n].tolist(),
        indices=m.data["tri_indices"].ravel().tolist(),
        density=0.16,
        tri_ke=float(mu),
        tri_ka=float(lam),
        tri_kd=float(damp),
        tri_drag=0.0,
        tri_lift=0.0,
        edge_ke=float(B),
        edge_kd=float(bd),
        particle_radius=m.contact.radius,
    )

    def hinge_key(row):
        return tuple(sorted(row[:2])) + tuple(sorted(row[2:]))

    source_edges = {hinge_key(row): i for i, row in enumerate(m.data["edge_indices"])}
    assert len(source_edges) == len(m.data["edge_indices"])
    edge_order = [source_edges[hinge_key(row)] for row in builder.edge_indices]
    assert sorted(edge_order) == list(range(len(source_edges)))
    bending = m.data["edge_bending_properties"][edge_order, :2]
    builder.edge_bending_properties = [tuple(map(float, row)) for row in bending]
    for i, b in enumerate(m.bodies):
        quat = b.quaternion[[1, 2, 3, 0]]
        body = builder.add_body(
            xform=wp.transform(b.translation, quat),
            mass=b.mass,
            inertia=wp.mat33(b.inertia),
            lock_inertia=True,
            label=f"box{i}",
        )
        half = np.ptp(b.points, axis=0) * 0.5
        cfg = builder.ShapeConfig(
            density=0.0, ke=1e8, kd=0.0, mu=1.5, margin=0.0, gap=m.contact.margin
        )
        builder.add_shape_box(
            body, hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=cfg
        )
    plane = builder.add_ground_plane(
        cfg=builder.ShapeConfig(
            ke=1e8, kd=0.0, mu=0.4, margin=0.0, gap=m.contact.margin
        )
    )
    builder.color(include_bending=True)
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke = 1e8
    model.soft_contact_kd = 0.0
    model.soft_contact_mu = 1.5
    np.testing.assert_allclose(
        model.particle_mass.numpy(), m.data["particle_mass"][:n], rtol=2e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        model.tri_materials.numpy()[:, :3], m.data["tri_materials"][:, :3], rtol=1e-6
    )
    np.testing.assert_array_equal(model.tri_indices.numpy(), m.data["tri_indices"])
    np.testing.assert_allclose(
        model.tri_poses.numpy(), m.data["tri_poses"], rtol=2e-6, atol=2e-5
    )
    np.testing.assert_allclose(
        model.body_mass.numpy(), [b.mass for b in m.bodies], rtol=1e-6
    )
    np.testing.assert_allclose(
        model.body_inertia.numpy(), [b.inertia for b in m.bodies], rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        model.edge_bending_properties.numpy()[:, :2],
        bending,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        model.edge_rest_angle.numpy(), m.data["edge_rest_angle"][edge_order], atol=1e-7
    )
    np.testing.assert_allclose(
        model.edge_rest_length.numpy(),
        m.data["edge_rest_length"][edge_order],
        rtol=2e-6,
    )
    options = dict(
        iterations=a.iterations,
        particle_avbd=a.soft_solver == "avbd",
        particle_avbd_alpha=0.95,
        particle_avbd_beta=1000.0,
        particle_avbd_gamma=0.99,
        particle_enable_self_contact=True,
        particle_self_contact_radius=m.contact.radius,
        particle_self_contact_margin=m.contact.margin,
        particle_conservative_bound_relaxation=0.9,
        particle_collision_detection_interval=1,
        particle_vertex_contact_buffer_size=512,
        particle_edge_contact_buffer_size=512,
        particle_topological_contact_filter_threshold=1,
        particle_rest_shape_contact_exclusion_radius=0.0,
        rigid_avbd_alpha=0.95,
        rigid_avbd_beta=1000.0,
        rigid_avbd_gamma=0.99,
        rigid_contact_history=True,
        rigid_body_contact_buffer_size=512,
        rigid_body_particle_contact_buffer_size=4096,
    )
    if a.k_start is not None:
        options.update(particle_avbd_k_start=a.k_start, rigid_contact_k_start=a.k_start)
    solver_type = newton.solvers.SolverVBD
    if a.extended_dat:
        from newton_extended_dat import ExtendedDAT

        solver_type = ExtendedDAT
    solver = solver_type(model, **options)
    if a.extended_dat:
        solver.configure_dat(m)
    effective_k = (
        solver.soft_avbd.k_start
        if solver.soft_avbd
        else solver.rigid_contact_k_start_value
    )
    pipeline = newton.CollisionPipeline(
        model,
        soft_contact_margin=m.contact.margin,
        soft_contact_max=32768,
        rigid_contact_max=4096,
        enable_rigid_soft_full_surface_contact=True,
        contact_matching="latest",
    )
    contacts = pipeline.contacts()
    original = (
        solver.soft_avbd.begin_contacts
        if solver.soft_avbd
        else solver._initialize_rigid_bodies
    )

    def begin_contacts(c):
        original(c)
        wp.launch(
            pair_friction,
            dim=c.soft_contact_max,
            inputs=[
                c.soft_contact_count,
                c.soft_contact_shape,
                plane,
                solver.body_particle_contact_material_mu,
            ],
            device=model.device,
        )

    if solver.soft_avbd:
        solver.soft_avbd.begin_contacts = begin_contacts
    else:

        def initialize_rigid(*args, **kwargs):
            original(*args, **kwargs)
            wp.launch(
                pair_friction,
                dim=contacts.soft_contact_max,
                inputs=[
                    contacts.soft_contact_count,
                    contacts.soft_contact_shape,
                    plane,
                    solver.body_particle_contact_material_mu,
                ],
                device=model.device,
            )

        solver._initialize_rigid_bodies = initialize_rigid
    s0, s1 = model.state(), model.state()
    ctrl = model.control()

    def snapshot(state):
        poses = state.body_q.numpy()
        # Common output format stores scalar-first quaternions.
        p = poses[:, [0, 1, 2, 6, 3, 4, 5]].copy()
        points = [state.particle_q.numpy()]
        for b, v in zip(m.bodies, p):
            points.append(b.points @ rotation(v[3:]).T + v[:3])
        return np.concatenate(points), p

    q0, p0 = snapshot(s0)
    np.testing.assert_allclose(q0, m.rest, atol=1e-8)
    history = [q0]
    poses = [p0]
    rows = []
    error = None
    trace = None
    if a.trace:
        from newton_trace import NewtonTrace

        trace = NewtonTrace(solver, contacts, model, m, snapshot)
    origin = NEWTON / "newton/_src/solvers/vbd"
    metadata = dict(
        case="cloth_sandwich",
        solver=f"local Newton SolverVBD particle_avbd={options['particle_avbd']}",
        extended_dat=a.extended_dat,
        experimental_adapter_sha256=(
            hashlib.sha256(
                Path(__file__).with_name("newton_extended_dat.py").read_bytes()
            ).hexdigest()
            if a.extended_dat
            else None
        ),
        newton_path=str(NEWTON),
        newton_base_commit=subprocess.check_output(
            ["git", "-C", str(NEWTON), "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256={
            str(f.relative_to(NEWTON)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                origin / "solver_vbd.py",
                origin / "soft_avbd.py",
                origin / "particle_vbd_kernels.py",
                NEWTON / "newton/_src/geometry/soft_contacts_sdf.py",
            ]
        },
        source_model_sha256=hashlib.sha256(
            (source / "model.npz").read_bytes()
        ).hexdigest(),
        source_directory=str(source),
        input_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        contact_radius_m=m.contact.radius,
        contact_margin_m=m.contact.margin,
        dt=meta["dt"],
        frames=a.frames,
        iterations=a.iterations,
        substeps=1,
        options=options,
        effective_particle_k_start=effective_k,
        effective_rigid_k_start=solver.rigid_contact_k_start_value,
        default_k_start=inspect.signature(newton.solvers.SolverVBD)
        .parameters["particle_avbd_k_start"]
        .default,
        all_material_and_mass_checks_passed=True,
        contact_representation="native analytic boxes/plane + full-surface soft contact; no VertexLab pair matching",
        friction_mapping="input adapter: soft-box1.5,soft-plane0.4,self1.5",
        bending="source native coefficient for each hinge, mapped by vertex identity",
    )
    (a.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    m.save(a.output / "model.npz")
    for frame in range(1, a.frames + 1):
        try:
            if trace is not None:
                trace.frame = frame
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, ctrl, contacts, meta["dt"])
            s0, s1 = s1, s0
            q, p = snapshot(s0)
            if not np.isfinite(q).all():
                np.savez_compressed(a.output / "nonfinite-state.npz", q=q, pose=p)
                raise RuntimeError("nonfinite state")
            history.append(q)
            poses.append(p)
            row = dict(
                frame=frame,
                soft_contacts=int(contacts.soft_contact_count.numpy()[0]),
                rigid_contacts=int(contacts.rigid_contact_count.numpy()[0]),
                cloth_min_z_m=float(q[:n, 2].min()),
                self_contacts=int(solver.soft_avbd.self_data.count.numpy()[0])
                if solver.soft_avbd
                else None,
            )
            rows.append(row)
            if frame % 10 == 0:
                print(row, flush=True)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            print(error, flush=True)
            break
    np.savez_compressed(
        a.output / "trajectory.npz", q=history, pose=poses, dt=meta["dt"]
    )
    if trace is not None:
        trace.save(a.output / "sweep-trace.json", history)
    result = dict(
        case="cloth_sandwich",
        completed_frames=len(history) - 1,
        requested_frames=a.frames,
        finite=bool(np.isfinite(history).all()),
        error=error,
        rows=rows,
        extended_dat_stats=solver.dat_stats if a.extended_dat else None,
    )
    (a.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT", a.output, len(history) - 1, error, flush=True)


if __name__ == "__main__":
    main()
