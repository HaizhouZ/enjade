"""DEPRECATED: legacy 6D Franka45 diagnostic; not production acceptance.

Preserved for explicit historical diagnostics. Use tests/contact/run_franka_gpu.py
for the frozen production model/controller and ABD + line search + joint DAT.
"""

# ruff: noqa: E402
import argparse
import json
import sys
import time
from pathlib import Path

sys.path[:0] = ["src", "examples", "tests/contact"]
from evidence import ExperimentRecord
from observation import DeviceSeries
import franka_cloth as fixture
import numpy as np

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def observe_solver(solver, outer):
    """Copies on the solver stream only; graph replay overwrites one step's slots."""
    data = solver.assembly.data
    pre = {key: getattr(data, key) for key in (
        "diagnostic", "rhs", "residual", "inverse", "rows", "metadata", "coefficients", "unit_start", "unit_size")}
    pre.update(history=solver.pcg.history, trial=solver.integration.trial,
               anchor=solver.integration.anchor, body_trial=solver.body_transition.data.trial)
    post = {key: getattr(data, key) for key in ("diagnostic", "residual", "solution")}
    post.update(history=solver.pcg.history, work=solver.pcg.workspace.work)
    stores = {"pre_" + k: DeviceSeries(v, outer) for k, v in pre.items()}
    stores.update({"post_" + k: DeviceSeries(v, outer) for k, v in post.items()})
    original = solver.pcg.solve
    def observed():
        for k, value in pre.items():
            series = stores["pre_" + k]
            series.count %= outer
            series.append(value)
        original()
        for k, value in post.items():
            series = stores["post_" + k]
            series.count %= outer
            series.append(value)
    solver.pcg.solve = observed
    def observe_stage(owner, key, label):
        original_stage = getattr(owner, key)
        series = stores["stage_" + label] = DeviceSeries(data.diagnostic, outer)
        def stage():
            original_stage()
            series.count %= outer
            series.append(data.diagnostic)
        setattr(owner, key, stage)
    for key in ("call_factors", "call_bulk", "call_prefix", "call_columns",
                "call_destinations", "call_references", "call_material",
                "call_contact", "call_body", "call_publish"):
        observe_stage(solver.assembly, key, key)
    observe_stage(solver.body_transition, "initialize", "body_initialize")
    observe_stage(solver.joint, "prepare", "joint_prepare")
    return stores


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--linesearch", action="store_true")
    parser.add_argument("--outer", type=int, default=5)
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("DEPRECATED: legacy Franka45/6D diagnostic, not production validation. "
          "Use tests/contact/run_franka_gpu.py.", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExperimentRecord(args.output.parent, inputs=[__file__, fixture.__file__]) as evidence:
        run(args, evidence)


def run(args, evidence):
    model, metadata = fixture.build(45)
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=args.outer,
    )
    sim.install_pcg(SolverSettings(inner=args.inner, residual_forwarding=True, linesearch=args.linesearch))
    diagnostic = observe_solver(sim.solvers[0], args.outer) if args.diagnose else None
    sim.enable_graph()
    model.save(args.output.parent / "model.npz")
    evidence.case("franka-production", sim, args.output.parent / "model.npz")
    (args.output.parent / "run.json").write_text(json.dumps(dict(metadata, dt=1/120, outer=args.outer, inner=args.inner, frames=420), indent=2))
    positions = [DeviceSeries(w.position_data, 421) for w in sim.worlds]
    poses = [DeviceSeries(w.body_pose, 421) for w in sim.worlds]
    for i, w in enumerate(sim.worlds):
        positions[i].append(w.position_data)
        poses[i].append(w.body_pose)
    started = time.monotonic()
    patch = (abs(model.rest.numpy()[: model.soft_vertex_count, 0] - 0.22) < 0.016) & (
        abs(model.rest.numpy()[: model.soft_vertex_count, 1] + 0.17525) < 0.02
    )
    assert np.asarray(patch).any()
    reference = np.array([fixture.targets(i / 120) for i in range(421)])
    samples = []
    failure = None
    failed_frame = None
    completed = 0
    for frame in range(1, 421):
        for world in sim.worlds:
            efforts = fixture.gravity_efforts(model, world.body_pose.numpy())
            for joint in range(len(model.joints)):
                world.set_joint_control(
                    joint,
                    target=reference[frame, joint],
                    velocity=(reference[frame, joint] - reference[frame - 1, joint])
                    * 120,
                    effort=float(efforts[joint]),
                )
        try:
            sim.step()
        except RuntimeError as error:
            failure, failed_frame = str(error), frame
            np.savez_compressed(args.output.parent / "failure-status.npz",
                **{f"batch{i}": batch.integration.status.numpy()
                   for i, batch in enumerate(sim.runtime_batches)})
            break
        completed = frame
        for i, world in enumerate(sim.worlds):
            positions[i].append(world.position_data)
            poses[i].append(world.body_pose)
        if frame >= 300:
            for index, world in enumerate(sim.worlds):
                q = world.positions()[: model.soft_vertex_count]
                assert np.isfinite(q).all(), (frame, index)
                contacts = world.contact_snapshot()
                active = np.count_nonzero(contacts["weights"], axis=1) > 1
                ids = contacts["ids"][active]
                owners = np.where(
                    ids >= 0, model.data.vertex_body.numpy()[np.maximum(ids, 0)], -2
                )
                loads = np.maximum(
                    0,
                    np.einsum(
                        "ij,ij->i", contacts["lam"][active], contacts["normals"][active]
                    ),
                )
                fingers = [
                    float(
                        loads[
                            np.any(owners == body, axis=1)
                            & np.any(owners == -1, axis=1)
                        ].sum()
                    )
                    for body in metadata["finger_ids"]
                ]
                height = float(q[patch, 2].mean())
                samples.append(
                    dict(
                        frame=frame,
                        world=index,
                        height_m=height,
                        finger_loads_N=fingers,
                    )
                )
        if frame % 60 == 0:
            print(f"frame {frame}/420", flush=True)
    seconds = time.monotonic() - started
    if diagnostic is not None:
        np.savez_compressed(args.output.parent / "solver-final-step.npz",
                            **{k: np.asarray(v) for k, v in diagnostic.items()})
    for i in range(args.worlds):
        name = "trajectory.npz" if i == 0 else f"trajectory-world{i}.npz"
        np.savez_compressed(args.output.parent / name, q=np.asarray(positions[i]), pose=np.asarray(poses[i]), dt=1/120)
    report = dict(
        deprecated_entry=True,
        physical_acceptance=False,
        simulation_seconds=seconds,
        normal_form=model.contact.normal_form,
        force_decay=model.contact.force_decay,
        grid=45,
        worlds=args.worlds,
        frames=completed,
        failed_frame=failed_frame,
        error=failure,
        outer=args.outer,
        pcg=args.inner,
        rf=True,
        dt=1 / 120,
        collision="mesh",
        samples=samples,
        passed=failure is None and completed == 420 and bool(samples) and all(
            s["height_m"] > 0.1 and min(s["finger_loads_N"]) > 0.1 for s in samples
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}))
    assert report["passed"], "Grasp lost height or bilateral load during hold"


if __name__ == "__main__":
    main()
