"""Production Franka replay: frozen inputs, ABD, joint DAT, line search, 5x10.

Restored from the native production branch in the 178 source snapshot.
Retired candidate adapters and parameter interventions are intentionally absent.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["VERTEX_NATIVE_DIR"] = str(ROOT / "build/native")
os.environ["VERTEX_KERNEL_LIBRARY"] = str(ROOT / "build/native/artifacts")
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent)]

import numpy as np
from evidence import ExperimentRecord, digest
from observation import DeviceSeries
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.model.scene import Model
from vertex_lab.model.trajectory import RecordedJointTrajectory
from vertex_lab.solver.runtime import Simulation, SolverSettings

SOURCE = ROOT / "build/production-acceptance/franka-combined-thickness"
HASHES = {
    "model.npz": "751712c94c593912b37fd9228802882919f3c351a2b0dee568fa2a51e7de1e7c",
    "motion.npz": "91beeae0e54ef8b011a50a71e23b1aae4c6ec1eed6302fd6322b390b47b34b66",
    "run.json": "6ed2e80df299714b2af8c4a973772a4e87802be5db0b3aa6cb490fb02f7a9e50",
}


def setup(max_frames=1260):
    for name, checksum in HASHES.items():
        if digest(SOURCE / name) != checksum:
            raise ValueError(f"Frozen Franka input changed: {SOURCE / name}")
    model = Model.load(SOURCE / "model.npz")
    half_thickness = np.asarray(model.data.collision_thickness)
    assert np.all(half_thickness[:model.soft_vertex_count] == np.float32(0.0001))
    model.contact.normal_form = "fb"
    model.contact.force_decay = False
    meta = json.loads((SOURCE / "run.json").read_text())
    with np.load(SOURCE / "motion.npz") as motion:
        reference = motion["joint_targets"].copy()
    if max_frames >= len(reference):
        reference = np.concatenate([reference, np.repeat(reference[-1:], max_frames+1-len(reference), axis=0)])
    sim = Simulation(
        [model], dt=meta["dt"], sweeps=5,
        solver_options=SolverSettings(
            inner=10, residual_forwarding=True, linesearch=True,
            joint_dat=True, dat_max_passes=8, affine_bodies=True,
        ),
    )
    solver = sim.solvers[0]
    assert sim.substeps == 1 and solver.assembly.data.body_dofs == 12
    assert solver.linesearch is not None and solver.joint_acceptance is not None
    clock = gpu.zeros((4,), dtype="int32")
    controller = RecordedJointTrajectory(reference, gravity_compensation=True)
    controls = controller.bind(sim, clock)
    return model, meta, reference, sim, clock, controls, controller


def run(out, frames, contact_trace=False, state_based=False, trace_window=(240, 370),
        center_hold=False, motion_only=False, ground_trace=False):
    out.mkdir(parents=True, exist_ok=False)
    inputs = [__file__, SOURCE / 'migration.json', *[SOURCE / n for n in HASHES]]
    if state_based or center_hold:
        inputs.append(Path(__file__).with_name('franka_state_controller.py'))
    if center_hold:
        inputs.append(Path(__file__).with_name('franka_center_hold.py'))
    with ExperimentRecord(out, inputs=inputs) as record:
        model, meta, reference, sim, clock, controls, trajectory = setup(frames)
        feedback = None
        if state_based:
            from franka_state_controller import SecondFoldController
            feedback = SecondFoldController(model, meta, reference, sim.dt)
        if center_hold:
            from franka_center_hold import CenterHoldController
            feedback = CenterHoldController(model, meta, reference, sim.dt)
        assert frames < len(reference)
        solver, world = sim.solvers[0], sim.worlds[0]
        observer = None
        if contact_trace:
            from franka_observation import FrankaObservation
            observer = FrankaObservation(solver, model, *trace_window, ground=ground_trace)
        # Preserve the frozen input separately from the actual FB/no-decay model.
        shutil.copyfile(SOURCE / "model.npz", out / "source-model.npz")
        shutil.copyfile(SOURCE / "run.json", out / "source-run.json")
        shutil.copyfile(SOURCE / "motion.npz", out / "motion.npz")
        shutil.copyfile(SOURCE / "migration.json", out / "thickness-migration.json")
        model.save(out / "model.npz")
        meta.update(outer=5, inner=10, frames=frames, normal_form="fb", force_decay=False,
                    controller_mode="center_lift_hold" if center_hold else ("state_based_second_grasp" if state_based else "recorded"))
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        record.case("native_fb_history", sim, out / "model.npz")
        record.data.update(
            source_input=str(SOURCE), frozen_input_hashes=HASHES,
            configuration=asdict(model.contact), body_dofs=12,
            backend="native", planned_frames=frames, physical_acceptance=False,
            contact_trace_window=list(trace_window) if contact_trace else None,
            motion_only=motion_only,
            ground_trace=ground_trace,
        )
        record.write()
        q = DeviceSeries(world.position_data, frames + 1)
        poses = DeviceSeries(world.body_pose, frames + 1)
        commands = DeviceSeries(world.joint_control, frames)
        trial = DeviceSeries(solver.integration.trial[0, :model.soft_vertex_count], frames * 5)
        anchor = DeviceSeries(solver.integration.anchor[0, :model.soft_vertex_count], frames * 5)
        line = DeviceSeries(solver.linesearch.stats, frames * 5)
        # Same frame-entry invariant as the old InitialCheck; observation only.
        state, body = solver.integration, solver.body_transition.data
        begin = int(state.integers.numpy()[0, Field.inertia])
        target = state.scalars[0, begin:begin + state.trial.numel()].view(state.trial.shape)
        initial_sources = dict(soft=state.trial, target=target,
                               body=body.trial, body_target=body.inertia)
        initial = {k: DeviceSeries(v, frames) for k, v in initial_sources.items()}
        accept = solver.accept

        def observed_accept(reset):
            if reset:
                for key, value in initial_sources.items():
                    initial[key].append(value)
            return accept(reset)

        solver.accept = observed_accept
        finish = solver.finish_outer

        def observed_finish():
            finish()
            trial.append(solver.integration.trial[0, :model.soft_vertex_count])
            anchor.append(solver.integration.anchor[0, :model.soft_vertex_count])
            line.append(solver.linesearch.stats)

        solver.finish_outer = observed_finish
        q.append(world.position_data)
        poses.append(world.body_pose)
        gpu.current_stream().synchronize()
        started = time.perf_counter()
        failure = None
        try:
            for frame in range(frames):
                if feedback is not None and frame >= feedback.settings.start_frame:
                    reference[frame+1] = feedback.step(frame, world.positions(), world.body_pose.numpy())
                    trajectory.targets[frame+1].copy_(reference[frame+1].astype(np.float32))
                clock.copy_(np.array([0, frame, 0, 0], np.int32))
                for call in controls:
                    call()
                commands.append(world.joint_control)
                sim.step()
                q.append(world.position_data)
                poses.append(world.body_pose)
                if (frame + 1) % 210 == 0:
                    print("FRAME", frame + 1, flush=True)
                if feedback is not None and feedback.state in ("done", "failed"):
                    break
        except Exception as error:
            failure = repr(error)
            raise
        finally:
            gpu.current_stream().synchronize()
            seconds = time.perf_counter() - started
            arrays = dict(q=np.asarray(q), poses=np.asarray(poses),
                          commands=np.asarray(commands), trial=np.asarray(trial),
                          anchor=np.asarray(anchor), linesearch=np.asarray(line))
            starts = {k: np.asarray(v) for k, v in initial.items()}
            modes = body.mode.numpy()[0] if body.mode.ndim == 2 else body.mode.numpy()
            soft_error = float(np.max(np.abs(starts["soft"][:, 0, :model.soft_vertex_count]
                - starts["target"][:, 0, :model.soft_vertex_count]), initial=0))
            body_error = float(np.max(np.abs(starts["body"][:, 0, modes == 0]
                - starts["body_target"][:, 0, modes == 0]), initial=0))
            saved = {k:v for k,v in arrays.items() if k not in ('trial','anchor')} if motion_only else arrays
            np.savez_compressed(out / "trajectory.npz", **saved, pose=arrays["poses"], dt=sim.dt)
            report = dict(
                frames=len(q) - 1, planned_frames=frames, seconds=seconds,
                failed_frame=len(q) if failure else None, error=failure,
                initial_errors=[soft_error, body_error],
                execution_complete=failure is None and (len(q) == frames + 1 or (feedback is not None and feedback.state in ("done", "failed"))),
                controller_complete=feedback.state == "done" if feedback is not None else None,
                physical_acceptance=False, visual_review_pending=True,
                solver=asdict(sim.pcg_options),
                solver_diagnostic=solver.assembly.data.diagnostic.numpy().tolist(),
            )
            (out / "report.json").write_text(json.dumps(report, indent=2))
            (out / "metrics.json").write_text(json.dumps(report, indent=2))
            if feedback is not None:
                feedback.export(out)
                shutil.copyfile(out / "motion.npz", out / "source-motion.npz")
                np.savez_compressed(out / "motion.npz", joint_targets=reference[:len(q)])
            if observer is not None:
                observer.export(out / "finger-contacts.npz")
            print("RESULT", json.dumps(report), flush=True)
        assert len(trial) == (len(q)-1) * 5
        assert np.isfinite(arrays["q"]).all() and np.isfinite(arrays["poses"]).all()
        assert max(soft_error, body_error) < 1e-8


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--first-grasp-only", action="store_true", help="Original 420-frame prefix")
    parser.add_argument("--state-based-second-grasp", action="store_true", help="Observe current cloth and gate second-fold transitions; maximum 2400 frames")
    parser.add_argument("--center-hold", action="store_true", help="First grasp at cloth center; lift 30cm in 2s and hold 3s")
    parser.add_argument("--motion-only", action="store_true", help="Omit per-outer trial/anchor arrays from saved trajectory only")
    parser.add_argument("--ground-trace", action="store_true", help="Include cloth/ground state in contact-trace snapshots")
    parser.add_argument("--contact-trace", action="store_true", help="Read-only GPU finger/cloth snapshots at frames 240–370")
    parser.add_argument("--contact-trace-window", type=int, nargs=2, default=(240, 370), metavar=("BEGIN", "END"), help="Observation window only; requires --contact-trace")
    parser.add_argument("--verify-setup", action="store_true", help="Check frozen inputs and bind current production; no simulation")
    args = parser.parse_args()
    if args.ground_trace and not args.contact_trace:
        parser.error("--ground-trace requires --contact-trace")
    if not 1 <= args.contact_trace_window[0] <= args.contact_trace_window[1] <= (2400 if args.state_based_second_grasp or args.center_hold else 1260):
        parser.error("Invalid contact observation window")
    if args.verify_setup:
        model, meta, reference, sim, _, _, _ = setup()
        print(json.dumps(dict(input_hashes=HASHES, grid=meta["grid"], targets=list(reference.shape),
            dt=sim.dt, outer=sim.sweeps, solver=asdict(sim.pcg_options),
            contact=asdict(model.contact), simulated_frames=0), indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        if sum((args.state_based_second_grasp,args.first_grasp_only,args.center_hold)) > 1:
            parser.error("Choose only one grasp mode")
        run(args.output.resolve(), 2400 if args.state_based_second_grasp or args.center_hold else (420 if args.first_grasp_only else 1260),
            args.contact_trace, args.state_based_second_grasp, args.contact_trace_window,
            args.center_hold, args.motion_only, args.ground_trace)


if __name__ == "__main__":
    main()
