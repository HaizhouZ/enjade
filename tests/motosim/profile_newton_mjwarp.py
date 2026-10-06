"""Newton SolverMuJoCo GPU reference using the existing rigid scene inputs.

Run under Nsight Systems with CUDA graph tracing and cudaProfilerApi capture.
Both native box and convex-mesh shapes represent exactly the source box surface;
the contact manifold, MuJoCo force law and convergence tests differ from AL/DAT.
"""

# ruff: noqa: E402
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/motosim"]
import newton
import numpy as np
import torch
import warp as wp
from scenes import build
from newton.solvers import SolverMuJoCo


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "case", choices=("box_stacking", "free_flyer_drop", "two_robot_contact")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--frames", type=int)
    p.add_argument("--shape", choices=("box", "mesh"), default="box")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--solver", choices=("newton", "cg"), default="newton")
    p.add_argument("--node-frame", type=int, default=0)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    source, meta = build(a.case)
    assert source.soft_vertex_count == 0 and not source.joints
    assert source.units_per_meter == 1
    template = newton.ModelBuilder(gravity=float(meta["gravity"][2]))
    SolverMuJoCo.register_custom_attributes(template)
    for i, body in enumerate(source.bodies):
        assert body.mode == "dynamic"
        b = template.add_body(
            xform=wp.transform(body.translation, body.quaternion[[1, 2, 3, 0]]),
            mass=body.mass,
            inertia=wp.mat33(body.inertia),
            lock_inertia=True,
            label=f"body_{i}",
        )
        # Newton uses linear then angular velocity for a free joint.
        template.joint_qd[6 * i : 6 * i + 6] = np.r_[
            body.velocity, body.angular_velocity
        ].tolist()
        cfg = template.ShapeConfig(density=0, mu=source.contact.friction)
        half = np.ptp(body.points, axis=0) * 0.5
        center = (body.points.min(0) + body.points.max(0)) * 0.5
        assert len(body.points) == 8
        np.testing.assert_allclose(
            np.abs(body.points - center), np.broadcast_to(half, (8, 3)), atol=1e-7
        )
        if a.shape == "box":
            template.add_shape_box(
                b,
                hx=float(half[0]),
                hy=float(half[1]),
                hz=float(half[2]),
                xform=wp.transform(center, wp.quat_identity()),
                cfg=cfg,
            )
        else:
            template.add_shape_mesh(
                b, mesh=newton.Mesh(body.points, body.triangles.ravel()), cfg=cfg
            )
    for plane in source.planes:
        template.add_shape_plane(
            plane=tuple(map(float, plane)),
            cfg=template.ShapeConfig(mu=source.contact.plane_friction, density=0),
        )
    builder = newton.ModelBuilder(gravity=float(meta["gravity"][2]))
    SolverMuJoCo.register_custom_attributes(builder)
    builder.replicate(template, world_count=a.worlds, spacing=(0, 0, 0))
    model = builder.finalize(device="cuda:0")
    solver = SolverMuJoCo(
        model,
        use_mujoco_cpu=False,
        use_mujoco_contacts=True,
        solver=a.solver,
        iterations=a.iterations,
        ls_iterations=50,
        nconmax=128,
        njmax=512,
        integrator="implicitfast",
        update_data_interval=1,
    )
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    initial = states[0].body_q.numpy().reshape(a.worlds, -1, 7)
    expected = np.array(
        [np.r_[b.translation, b.quaternion[[1, 2, 3, 0]]] for b in source.bodies]
    )
    np.testing.assert_allclose(
        initial, np.broadcast_to(expected, initial.shape), atol=1e-7
    )
    np.testing.assert_allclose(
        model.body_mass.numpy(), np.tile([b.mass for b in source.bodies], a.worlds)
    )
    np.testing.assert_allclose(
        model.body_inertia.numpy(),
        np.tile([b.inertia for b in source.bodies], (a.worlds, 1, 1)),
    )
    for step in range(4):
        solver.step(states[step % 2], states[1 - step % 2], control, None, meta["dt"])
    wp.synchronize()
    graphs = []
    for side in (0, 1):
        with wp.ScopedCapture() as capture:
            solver.step(states[side], states[1 - side], control, None, meta["dt"])
        graphs.append(capture.graph)
    for state in states:
        solver.reset(state)
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    wp.synchronize()
    poses, diagnostics = [initial], []
    frames = a.frames or meta["frames"]
    if not a.node_frame:
        torch.cuda.cudart().cudaProfilerStart()
    for frame in range(1, frames + 1):
        if a.node_frame == frame:
            torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range(f"frame/{frame:03d}"):
            wp.capture_launch(graphs[(frame - 1) % 2])
            wp.synchronize()
        if a.node_frame == frame:
            torch.cuda.cudart().cudaProfilerStop()
        data = solver.mjw_data
        diagnostics.append(
            dict(
                frame=frame,
                nefc=data.nefc.numpy().tolist(),
                iterations=data.solver_niter.numpy().tolist(),
                ncon=data.nacon.numpy().tolist(),
            )
        )
        assert max(diagnostics[-1]["nefc"]) <= data.njmax
        assert max(diagnostics[-1]["ncon"]) <= data.naconmax
        pose = states[frame % 2].body_q.numpy().reshape(a.worlds, -1, 7)
        assert np.isfinite(pose).all()
        poses.append(pose)
    if not a.node_frame:
        torch.cuda.cudart().cudaProfilerStop()
    np.savez_compressed(a.output / "trajectory.npz", pose=np.asarray(poses))
    (a.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    import inspect

    solver_file = Path(inspect.getfile(SolverMuJoCo))
    result = dict(
        case=a.case,
        engine="newton_mjwarp",
        worlds=a.worlds,
        frames=frames,
        dt=meta["dt"],
        bodies=len(source.bodies),
        shape=a.shape,
        solver=a.solver,
        max_iterations=a.iterations,
        actual_iteration_mean=float(np.mean([d["iterations"] for d in diagnostics])),
        actual_iteration_max=int(np.max([d["iterations"] for d in diagnostics])),
        nefc_max=int(np.max([d["nefc"] for d in diagnostics])),
        ncon_total_max=int(np.max([d["ncon"] for d in diagnostics])),
        nconmax=int(data.naconmax),
        njmax=int(data.njmax),
        contact_options=dict(
            solref=solver.mj_model.geom_solref.tolist(),
            solimp=solver.mj_model.geom_solimp.tolist(),
            friction=solver.mj_model.geom_friction.tolist(),
            margin=solver.mj_model.geom_margin.tolist(),
            tolerance=float(solver.mj_model.opt.tolerance),
        ),
        source=str(solver_file),
        source_sha256=hashlib.sha256(solver_file.read_bytes()).hexdigest(),
        versions={
            n: importlib.metadata.version(n)
            for n in ("newton", "mujoco", "mujoco-warp", "warp-lang")
        },
        finite=True,
        node_frame=a.node_frame,
        differences=[
            "MuJoCo native contact manifold/force law, not AL+DAT",
            "MuJoCo native contact softness/default damping retained",
            "No VertexLab contact radius inflation; identical physical box surface",
            "MuJoCo convergence termination, not fixed 20 outer x 5 PCG",
            "Timing includes Newton state import/export and collision detection",
        ],
    )
    (a.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
