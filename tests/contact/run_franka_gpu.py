"""Production Franka replay: frozen inputs, ABD, joint DAT, line search, 5x10.

Restored from the native production branch in the 178 source snapshot.
Retired candidate adapters and parameter interventions are intentionally absent.
"""

import argparse
from dataclasses import asdict
from functools import partial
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


def setup(max_frames=1260, *, point_dat=False, coarse_modes=0, pd_cloth=False, clearance_case=None):
    for name, checksum in HASHES.items():
        if digest(SOURCE / name) != checksum:
            raise ValueError(f"Frozen Franka input changed: {SOURCE / name}")
    model = Model.load(SOURCE / "model.npz")
    if clearance_case == "smaller-mesh-radius":
        model.contact.plane_radius = model.contact.radius
        model.contact.radius = .0001
    if clearance_case == "smaller-plane-radius":
        model.contact.plane_radius = .0001
    if clearance_case in ("cloth-aside","cloth-aside-raised-arm"):
        model.rest[:model.soft_vertex_count,0] += 1.
        if clearance_case == "cloth-aside-raised-arm":
            for body in model.bodies:
                body.translation[2] += .02
            model.rest[model.soft_vertex_count:,2] += .02
    half_thickness = np.asarray(model.data.collision_thickness)
    assert np.all(half_thickness[:model.soft_vertex_count] == np.float32(0.0001))
    model.contact.normal_form = "fb"
    model.contact.force_decay = False
    meta = json.loads((SOURCE / "run.json").read_text())
    with np.load(SOURCE / "motion.npz") as motion:
        reference = motion["joint_targets"].copy()
    if max_frames >= len(reference):
        reference = np.concatenate([reference, np.repeat(reference[-1:], max_frames+1-len(reference), axis=0)])
    # The recorded second fold needs 395,025 mesh pairs during withdrawal.
    meta["cache_capacity"] = 524288
    sim = Simulation(
        [model], dt=meta["dt"], sweeps=5, cache_capacity=meta["cache_capacity"],
        solver_options=SolverSettings(
            inner=10, residual_forwarding=True, linesearch=True,
            joint_dat=True, point_dat=point_dat, dat_max_passes=8, affine_bodies=True,
            coarse_modes=coarse_modes, pd_cloth=pd_cloth,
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
        center_hold=False, motion_only=False, ground_trace=False, replan=False, point_dat=False, finger_preload_n=0.0, shared_simplex=None, frame_timing=False, coarse_modes=0, pd_cloth=False):
    out.mkdir(parents=True, exist_ok=False)
    inputs = [__file__, SOURCE / 'migration.json', *[SOURCE / n for n in HASHES]]
    if replan:
        inputs.extend([ROOT / 'examples/franka_fold_plan.py', ROOT / 'tests/robot/check_fold_transport.py'])
    if state_based or center_hold:
        inputs.append(Path(__file__).with_name('franka_state_controller.py'))
    if center_hold:
        inputs.append(Path(__file__).with_name('franka_center_hold.py'))
    if shared_simplex:
        inputs.extend([shared_simplex,Path(__file__).with_name('franka_shared_simplex.cu')])
    with ExperimentRecord(out, inputs=inputs) as record:
        model, meta, reference, sim, clock, controls, trajectory = setup(frames, point_dat=point_dat, coarse_modes=coarse_modes, pd_cloth=pd_cloth)
        shared = None
        if shared_simplex:
            from franka_shared_simplex import SharedSimplex
            joint = sim.solvers[0].joint_acceptance
            shared = SharedSimplex(joint,shared_simplex)
            joint.solve = shared.solve
            meta['dat_solver'] = 'shared_simplex_packet'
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
        meta.update(outer=5, inner=10, pd_cloth=pd_cloth, coarse_modes=coarse_modes, frames=frames, normal_form="fb", force_decay=False,
                    controller_mode="center_lift_hold" if center_hold else ("state_based_second_grasp" if state_based else ("replanned_second_grasp" if replan else "recorded")))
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
        if replan:
            try:
                return run_replanned(out, model, meta, reference, sim, trajectory, finger_preload_n, frame_timing)
            finally:
                if shared:
                    (out/'simplex-stats.json').write_text(json.dumps(shared.stats.numpy().tolist()))
        q = DeviceSeries(world.position_data, frames + 1)
        poses = DeviceSeries(world.body_pose, frames + 1)
        commands = DeviceSeries(world.joint_control, frames)
        trial = DeviceSeries(solver.integration.trial[0, :model.soft_vertex_count], frames * 5)
        anchor = DeviceSeries(solver.integration.anchor[0, :model.soft_vertex_count], frames * 5)
        assert solver.linesearch is not None and solver.body_transition is not None
        assert sim.pcg_options is not None
        line_stats = solver.linesearch.stats
        line = DeviceSeries(line_stats, frames * 5)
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
            line.append(line_stats)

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
            save_motion = partial(np.savez_compressed, out / "trajectory.npz",
                                  q=arrays["q"], poses=arrays["poses"], pose=arrays["poses"],
                                  commands=arrays["commands"], linesearch=arrays["linesearch"], dt=sim.dt)
            if motion_only:
                save_motion()
            else:
                save_motion(trial=arrays["trial"], anchor=arrays["anchor"])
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


def apply_finger_preload(targets, model, preload_n):
    if preload_n == 0:
        return
    for column, joint in enumerate(model.joints):
        if joint.name in ("panda_finger_joint1", "panda_finger_joint2"):
            opening = targets[:, column]
            closed_fraction = np.clip((0.025 - opening) / (0.025 - 0.0003), 0, 1)
            opening -= closed_fraction * (preload_n / joint.kp)


def run_replanned(out, model, meta, reference, sim, trajectory, finger_preload_n=0.0, frame_timing=False, table_force=None, fixed_motion=None, feedforward_preload=False, trace_trial_frame=None, trace_candidate=None, prefix_frames=None, prefix_trace=None):
    sys.path.insert(0, str(ROOT))
    from examples.franka_fold_plan import fk, second_fold
    from tests.robot.check_fold_transport import check

    timed = getattr(table_force, "timed", False)
    split = 600
    nominal_reference = reference
    if timed:
        reference = table_force.extend_timeline(nominal_reference)
        trajectory.targets = gpu.tensor(reference, dtype="float32")
        split += table_force.hold_frames
        meta.update(controller_mode="timed_compliant_grasp", control="Compliant wrist and timed closure from approach",
                    support_setpoint_per_pad_N=table_force.force, settle_frames_per_fold=table_force.hold_frames,
                    planning=f"Replan second fold from accepted frame {split}",
                    fold_release_s=meta["fold_release_s"] + table_force.hold_frames*sim.dt)
        if getattr(table_force, "tilt_for_cloth", False):
            meta.update(controller_mode="timed_tilted_grasp", control="Position control with wrist tilt about the supported right pad",
                        layer_height_m=table_force.layer_height, support_setpoint_per_pad_N=None)
    frames = len(reference) - 1
    if fixed_motion is not None:
        with np.load(fixed_motion/'motion.npz') as motion:
            fixed_targets = motion['joint_targets']
            np.testing.assert_array_equal(reference[:601],fixed_targets[:601])
            assert fixed_targets.shape == reference.shape
            reference[:] = fixed_targets
        trajectory.targets.copy_(reference.astype(np.float32))
        meta['second_fold'] = json.loads((fixed_motion/'run.json').read_text())['second_fold']
        shutil.copyfile(fixed_motion/'motion.npz',out/'motion.npz')
    meta["finger_preload_n"] = finger_preload_n
    if feedforward_preload and finger_preload_n:
        from ctypes import CDLL, c_float
        from shared_scenes import OWNER_BACKEND, P, kernel

        bind_position = trajectory.bind
        left, right = (meta["joint_names"].index(name) for name in ("panda_finger_joint1", "panda_finger_joint2"))
        def bind_preload(simulation, clock):
            stages = bind_position(simulation, clock)
            control = simulation.runtime_batches[0].joint_data.control
            assert control.shape == (1, 9, 5) and control.strides[-1] == 1
            extra = kernel(CDLL(str(OWNER_BACKEND.with_name("libfinger_preload.so"))), "finger_preload",
                           [P,P,c_float], [control[0,left].data_ptr(),control[0,right].data_ptr(),finger_preload_n])
            return (*stages, extra)
        trajectory.bind = bind_preload
        meta["preload_mode"] = "inward feedforward proportional to recorded closure"
    elif finger_preload_n:
        apply_finger_preload(reference[:601], model, finger_preload_n)
        trajectory.targets[:601].copy_(reference[:601].astype(np.float32))
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    if prefix_frames is not None:
        if not 0 < prefix_frames < split or (table_force is not None and prefix_trace is not None):
            raise ValueError("The grasp prefix must finish before fold-two planning")
        run = sim.capture_run(controller=trajectory, record=prefix_frames)
        if table_force is not None:
            table_force.segment(run, reference, 1, prefix_frames)
        elif prefix_trace is None:
            run.launch(prefix_frames)
        else:
            prefix_trace(run)
        result = run.result()
        end = result['completed'] + 1
        record = run.records[0]
        np.savez(out/'prefix.npz', q=record.positions[:end].numpy(), pose=record.poses[:end].numpy(),
                 commands=record.controls[1:end].numpy(), loads=record.body_loads[:end].numpy()[:, meta['finger_ids']])
        (out/'prefix-status.json').write_text(json.dumps(result))
        if result['error'] or end != prefix_frames + 1:
            raise RuntimeError(result)
        return
    run = sim.capture_run(controller=trajectory, record=frames)
    def segment(count):
        if not frame_timing:
            run.launch(count)
            return run.result()
        from cuda.bindings import runtime as cu
        def call(result):
            if int(result[0]):raise RuntimeError(result)
            return result[1] if len(result)>1 else None
        stream=gpu.current_stream().cuda_stream
        begin=call(cu.cudaEventCreate()); end=call(cu.cudaEventCreate())
        call(cu.cudaEventRecord(begin,stream))
        if fixed_motion is None and not feedforward_preload:
            run.launch(count)
        else:
            for offset in range(0,count,20):
                run.launch(min(20,count-offset))
                status=run.result()
                print(f"Committed {status['completed']} frames, device status {status['error']}",flush=True)
                if status['error']:
                    break
        call(cu.cudaEventRecord(end,stream))
        status=run.result()
        elapsed=float(call(cu.cudaEventElapsedTime(begin,end)))
        call(cu.cudaEventDestroy(begin));call(cu.cudaEventDestroy(end))
        segments.append(dict(requested=count,gpu_ms=elapsed,status=status))
        (out/'frame-timing.json').write_text(json.dumps(segments,indent=2))
        return status
    segments=[]
    status = segment(split) if table_force is None else table_force.segment(run, reference, 1, split)
    if status["error"] == 0 and status["completed"] == split:
        if fixed_motion is None:
            with np.load(SOURCE / "motion.npz") as motion:
                hand_targets = motion["hand_targets"].copy()
            orientation, _ = fk(model, nominal_reference[180, :7])
            meta["second_fold"] = second_fold(
                model, sim.worlds[0].positions(), nominal_reference, hand_targets, orientation
            )
            if timed:
                reference = table_force.extend_timeline(nominal_reference)
                hand_targets = table_force.extend_timeline(hand_targets)
                meta["second_fold"]["release_s"] += 2 * table_force.hold_frames * sim.dt
            if not feedforward_preload:
                apply_finger_preload(reference[split+1:], model, finger_preload_n)
            trajectory.targets[split+1:].copy_(reference[split+1:].astype(np.float32))
            (out / "run.json").write_text(json.dumps(meta, indent=2))
            shutil.copyfile(SOURCE / "motion.npz", out / "source-motion.npz")
            np.savez_compressed(out / "motion.npz", joint_targets=reference, hand_targets=hand_targets)
        if trace_trial_frame is not None:
            if not 601 <= trace_trial_frame <= frames or table_force is not None or trace_candidate is None:
                raise ValueError("Trial tracing requires a spatial fold frame after frame 600")
            status = segment(trace_trial_frame - 1 - 600)
            if status["error"] or status["completed"] != trace_trial_frame - 1:
                raise RuntimeError(f"Trial trace prefix failed: {status}")
            from spatial_live import trace_trial_frame as capture_trial_frame
            capture_trial_frame(sim, run, trace_candidate, out)
            return
        status = segment(frames - split) if table_force is None else table_force.segment(run, reference, 2, frames)
    completed = status["completed"]
    if timed and completed > split:
        np.savez_compressed(out/"motion.npz", joint_targets=trajectory.targets.numpy(), hand_targets=hand_targets)
    record = run.records[0]
    np.savez_compressed(out / "trajectory.npz",
                        q=record.positions[:completed+1].numpy(), pose=record.poses[:completed+1].numpy(),
                        commands=record.controls[1:completed+1].numpy(), dt=sim.dt,
                        finger_normal_load_n=record.body_loads[:completed+1].numpy()[:, meta["finger_ids"]])
    report: dict[str, object] = dict(device_status=status, frames=completed, solver=asdict(sim.pcg_options),
                  transport_passed=False, visual_review_pending=True)
    try:
        if status["error"] or completed != frames:
            raise RuntimeError(f"Franka graph stopped before frame {frames}: {status}")
        report["transport"] = check(out)
        report["transport_passed"] = True
    except (AssertionError, RuntimeError) as exc:
        report["error"] = str(exc)
        raise
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--first-grasp-only", action="store_true", help="Original 420-frame prefix")
    parser.add_argument("--state-based-second-grasp", action="store_true", help="Observe current cloth and gate second-fold transitions; maximum 2400 frames")
    parser.add_argument("--coarse-modes", type=int, default=0, help="Number of cloth topology modes per coordinate")
    parser.add_argument("--pd-cloth", action="store_true", help="Use PD membrane and bending assembly")
    parser.add_argument("--point-dat", action="store_true", help="Use normal-only point updates with the existing joint LP")
    parser.add_argument("--finger-preload-n", type=float, default=0.0, help="Extra inward PD effort per finger at full closure during the replanned double fold (N)")
    parser.add_argument("--replan-second-grasp", action="store_true", help="Replan the recorded second fold from accepted frame 600")
    parser.add_argument("--center-hold", action="store_true", help="First grasp at cloth center; lift 30cm in 2s and hold 3s")
    parser.add_argument("--motion-only", action="store_true", help="Omit per-outer trial/anchor arrays from saved trajectory only")
    parser.add_argument("--ground-trace", action="store_true", help="Include cloth/ground state in contact-trace snapshots")
    parser.add_argument("--contact-trace", action="store_true", help="Read-only GPU finger/cloth snapshots at frames 240–370")
    parser.add_argument("--contact-trace-window", type=int, nargs=2, default=(240, 370), metavar=("BEGIN", "END"), help="Observation window only; requires --contact-trace")
    parser.add_argument("--verify-setup", action="store_true", help="Check frozen inputs and bind current production; no simulation")
    parser.add_argument('--shared-simplex',type=Path,help='Use the experimental shared simplex library for the replanned Franka run')
    parser.add_argument('--frame-timing',action='store_true',help='Time complete captured frame loops with GPU events')
    args = parser.parse_args()
    if (args.shared_simplex or args.frame_timing) and not args.replan_second_grasp:
        parser.error('Shared simplex and frame timing require the replanned full trajectory')
    if args.shared_simplex and args.point_dat:
        parser.error('Shared simplex uses scalar accepted soft displacements')
    if not np.isfinite(args.finger_preload_n) or args.finger_preload_n < 0:
        parser.error("--finger-preload-n must be finite and nonnegative")
    if args.finger_preload_n and not args.replan_second_grasp:
        parser.error("--finger-preload-n requires --replan-second-grasp")
    if args.replan_second_grasp and args.contact_trace:
        parser.error("--contact-trace requires the per-step observation path")
    if args.ground_trace and not args.contact_trace:
        parser.error("--ground-trace requires --contact-trace")
    if not 1 <= args.contact_trace_window[0] <= args.contact_trace_window[1] <= (2400 if args.state_based_second_grasp or args.center_hold else 1260):
        parser.error("Invalid contact observation window")
    if args.verify_setup:
        model, meta, reference, sim, _, _, _ = setup(point_dat=args.point_dat, coarse_modes=args.coarse_modes, pd_cloth=args.pd_cloth)
        assert sim.pcg_options is not None
        print(json.dumps(dict(input_hashes=HASHES, grid=meta["grid"], targets=list(reference.shape),
            dt=sim.dt, outer=sim.sweeps, solver=asdict(sim.pcg_options),
            contact=asdict(model.contact), simulated_frames=0), indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        if sum((args.state_based_second_grasp,args.first_grasp_only,args.center_hold,args.replan_second_grasp)) > 1:
            parser.error("Choose only one grasp mode")
        run(args.output.resolve(), 2400 if args.state_based_second_grasp or args.center_hold else (420 if args.first_grasp_only else 1260),
            args.contact_trace, args.state_based_second_grasp, args.contact_trace_window,
            args.center_hold, args.motion_only, args.ground_trace, args.replan_second_grasp, args.point_dat, args.finger_preload_n, args.shared_simplex, args.frame_timing, args.coarse_modes, args.pd_cloth)


if __name__ == "__main__":
    main()
