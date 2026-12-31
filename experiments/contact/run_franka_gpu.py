"""Replay the frozen Franka model with GPU joint control and contact solving."""

import argparse
from contextlib import ExitStack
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
if "--verify-installed-wheel" in sys.argv:
    if "VERTEX_NATIVE_DIR" in os.environ or "VERTEX_KERNEL_LIBRARY" in os.environ:
        raise ValueError("Installed-wheel verification requires both AOT override variables to be unset")
    sys.path.insert(0, str(Path(__file__).parent))
else:
    os.environ["VERTEX_NATIVE_DIR"] = str(ROOT / "build/native")
    os.environ["VERTEX_KERNEL_LIBRARY"] = str(ROOT / "build/native/artifacts")
    sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).parent), str(ROOT)]

import numpy as np
import enjade
from enjade.api.model import CONTACT_FORMS
if "--verify-installed-wheel" in sys.argv and Path(enjade.__file__).resolve().is_relative_to(ROOT / "src"):
    raise ValueError("Installed-wheel verification must not import enjade from this source checkout")
from evidence import ExperimentRecord, digest
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import artifact_directory
from enjade.api.model import Model
from enjade.execution.trajectory import RecordedJointTrajectory
from enjade.api.simulation import Simulation, SolverComparison, SolverSettings, SimulationCfg

SOURCE = ROOT / "experiments/contact/fixtures/franka-combined-thickness"
HASHES = {
    "model.npz": "751712c94c593912b37fd9228802882919f3c351a2b0dee568fa2a51e7de1e7c",
    "motion.npz": "91beeae0e54ef8b011a50a71e23b1aae4c6ec1eed6302fd6322b390b47b34b66",
    "run.json": "a8e08d927c9887f63e7a6dd24e9e84f158ac1599451fd4901bc0678484f893cb",
}


def setup_joint_dat_workspace(max_frames=1260, *, pcg_radius=0, audit_contact_queues=False, outer_speed=None, inner_rtol=None, diagnostic_hz=None, worlds=1, execution="serial", point_dat=False, coarse_modes=0, pd_cloth=False, clearance_case=None,
                              hybrid_dat_coordinates=None, record_dat_stats=False, cloth_only_fb_offset=False,
                              joint_solver="maximal_jacobi", jacobi_sweeps=0, final_ubt=False, global_ccd=False, match_ccd_scene=False, inner=10, libuipc_grasp=False, along_hem=False, cross_hem=False, load_feedback=False, soft_pad=False, contact_form="fb", freeze_friction_limit=None, linesearch_method="endpoint", soft_contact_width=None):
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
    if libuipc_grasp or global_ccd or match_ccd_scene:
        # Native AL scene enables finger–finger contact and suppresses other
        # robot self-pairs. All robot–cloth and robot–table pairs remain active.
        import trimesh
        from enjade.api.materials import AffineMaterial
        for body in model.bodies:
            mesh = trimesh.Trimesh(body.points, body.triangles, process=False)
            body.orthogonality_energy = AffineMaterial.from_stiffness(
                stiffness=1e8, volume=abs(mesh.volume)).orthogonality_energy
        fingers = {i for i, b in enumerate(model.bodies)
                   if b.name in ("panda_leftfinger", "panda_rightfinger")}
        if len(fingers) != 2:
            raise ValueError("Franka baseline requires both finger bodies")
        if soft_pad:
            for finger in fingers:
                model.bodies[finger].soft_contact_width = 0.0002
        if along_hem or cross_hem or load_feedback:
            for joint in model.joints:
                if joint.child in fingers and joint.kind == "prismatic":
                    joint.kp *= 2.
                    joint.kd *= 2.
        model.data.excluded_body_pairs = np.array([
            (a, b) for a in range(len(model.bodies)) for b in range(a)
            if {a, b} != fingers], dtype=np.int32)
    half_thickness = np.asarray(model.data.collision_thickness)
    assert np.all(half_thickness[:model.soft_vertex_count] == np.float32(0.0001))
    model.contact.normal_form = contact_form
    if freeze_friction_limit is not None:
        model.contact.freeze_friction_limit = freeze_friction_limit
    if soft_contact_width is not None:
        model.contact.soft_contact_width = soft_contact_width
    model.contact.force_decay = False
    meta = json.loads((SOURCE / "run.json").read_text())
    with np.load(SOURCE / "motion.npz") as motion:
        reference = motion["joint_targets"].copy()
    if max_frames >= len(reference):
        reference = np.concatenate([reference, np.repeat(reference[-1:], max_frames+1-len(reference), axis=0)])
    if diagnostic_hz is not None:
        # Keep the penalty relative to the inertial diagonal M / dt².
        if cloth_only_fb_offset and contact_form == "fb":
            penalty_scale = (meta["dt"] * diagnostic_hz) ** 2
            for joint in model.joints:
                joint.warmstart = 1.0
                joint.stiffness *= penalty_scale
            meta["joint_penalty"] = [j.stiffness for j in model.joints]
            meta["joint_warmstart"] = [joint.warmstart for joint in model.joints]
        source_time = np.arange(len(reference)) * meta["dt"]
        meta["reference_dt"] = meta["dt"]
        meta["dt"] = 1 / diagnostic_hz
        target_time = np.arange(round(source_time[-1] * diagnostic_hz) + 1) / diagnostic_hz
        reference = np.stack(
            [np.interp(target_time, source_time, joint) for joint in reference.T], axis=1
        ).astype(reference.dtype)
    # The recorded second fold needs 395,025 mesh pairs during withdrawal.
    meta["cache_capacity"] = 524288
    comparison = SolverComparison(global_ccd=global_ccd, hybrid_joint_solver=joint_solver,
                                  hybrid_ubt_jacobi_sweeps=jacobi_sweeps, hybrid_final_ubt=final_ubt)
    options = dict(inner=inner, pcg_radius=pcg_radius, audit_contact_queues=audit_contact_queues,
                   outer_speed=outer_speed, inner_rtol=inner_rtol, linesearch_method=linesearch_method, coarse_modes=coarse_modes, pd_cloth=pd_cloth,
                   record_dat_stats=record_dat_stats, cloth_only_fb_offset=cloth_only_fb_offset,
                   comparison=comparison)
    if hybrid_dat_coordinates:
        if global_ccd or not point_dat:
            raise ValueError("Mesh Hybrid DAT requires point DAT and excludes global CCD")
        settings = SolverSettings.mesh_hybrid(coordinates=hybrid_dat_coordinates, **options)
    else:
        settings = SolverSettings(affine_bodies=True, joint_dat=not global_ccd, point_dat=point_dat,
                                  dat_max_passes=8, linesearch=True, **options)
    sim = Simulation(
        model, num_envs=worlds, batch_execution=execution,
        cfg=SimulationCfg(dt=meta["dt"], sweeps=5, solver=settings),
        cache_capacity=meta["cache_capacity"],
    )
    if hybrid_dat_coordinates or global_ccd:
        meta.update(sim.dat_report())
    # capture_run binds the controller to the actual device clock.
    controller = RecordedJointTrajectory(reference, gravity_compensation=True)
    return model, meta, reference, sim, controller


def setup(max_frames=1260, *, coarse_modes=0, pd_cloth=False,
          hybrid_dat_coordinates="unit"):
    return setup_joint_dat_workspace(max_frames, coarse_modes=coarse_modes, pd_cloth=pd_cloth,
                                     point_dat=True, cloth_only_fb_offset=True, hybrid_dat_coordinates=hybrid_dat_coordinates)


def run_tilted_fold(out, *, joint_solver="maximal_jacobi", original_tilt=False, first_grasp=False, first_fold=False, jacobi_sweeps=0, final_ubt=False, timing=False, global_ccd=False, inner=10, libuipc_grasp=False, along_hem=False, cross_hem=False, load_feedback=False, soft_pad=False, contact_form="fb", freeze_friction_limit=None, linesearch_method="endpoint", soft_contact_width=None, diagnostic_hz=None):
    """Production tilted-controller regression, using the public simulation API."""
    from maximal_scalar.supported_grasp import TiltedGrasp

    out.mkdir(parents=True, exist_ok=False)
    inputs = [__file__, SOURCE / "motion.npz", SOURCE / "model.npz", SOURCE / "run.json",
              Path(__file__).with_name("maximal_scalar") / "supported_grasp.py",
              ROOT / "examples/franka_fold_plan.py", *(artifact_directory() / name for name in ("solver_vertex_kernels.so", "contact_contact_area.so", "contact_recovery.so"))]
    libuipc_grasp = libuipc_grasp or (global_ccd and not original_tilt)
    if libuipc_grasp:
        inputs.append(ROOT / "experiments/baselines/libuipc_franka_policy.py")
    if global_ccd:
        inputs.extend(artifact_directory() / name for name in ("contact_global_ccd.so", "libuipc_accd.so"))
    with ExperimentRecord(out, inputs) as record:
        model, meta, targets, sim, trajectory = setup_joint_dat_workspace(
            diagnostic_hz=diagnostic_hz,
            linesearch_method=linesearch_method, soft_contact_width=soft_contact_width,
            contact_form=contact_form, freeze_friction_limit=freeze_friction_limit, joint_solver=joint_solver, match_ccd_scene=original_tilt, libuipc_grasp=libuipc_grasp, along_hem=along_hem, cross_hem=cross_hem, load_feedback=load_feedback, soft_pad=soft_pad, inner=inner, point_dat=not global_ccd, global_ccd=global_ccd, hybrid_dat_coordinates=None if global_ccd else "unit", cloth_only_fb_offset=not libuipc_grasp, jacobi_sweeps=jacobi_sweeps, final_ubt=final_ubt, record_dat_stats=timing)
        meta.update(original_tilt=original_tilt, linesearch_method=linesearch_method,
                    soft_contact_width=model.contact.soft_contact_width)
        meta.update(jacobi_sweeps=meta.get("intermediate_block_jacobi_sweeps", 0), explicit_final_ubt=final_ubt, force_gap=("all enabled pairs 0.5 mm" if libuipc_grasp else "cloth 0.5 mm, rigid 0 mm"), start_frame=0, outer=sim.sweeps,
                    inner=sim.pcg_options.inner, normal_form=model.contact.normal_form, freeze_friction_limit=model.contact.freeze_friction_limit)
        model.save(out / "model.npz")
        record.case("franka-global-ccd" if global_ccd else "franka-maximal-point-final-dual", sim, out / "model.npz")
        if first_fold:
            targets = targets[:601]
            meta["folds"] = 1
        nominal = None
        if libuipc_grasp:
            sys.path.insert(0, str(ROOT / "experiments/baselines"))
            from libuipc_franka_policy import build_policy
            with np.load(out / "model.npz") as snapshot:
                _, nominal = build_policy(snapshot, json.loads(str(snapshot["metadata"])), targets,
                                          layer_height=.0007, adaptive_tilt=not cross_hem, along_hem=along_hem, cross_hem=cross_hem)
        grasp = TiltedGrasp(model, sim, trajectory, out, first_fold_nominal=nominal)
        if original_tilt:
            grasp.opening = meta["first_grasp_opening_m"] = .040
        if libuipc_grasp:
            if load_feedback:
                from libuipc_franka_policy import LoadFeedback
                with np.load(out / "model.npz") as snapshot:
                    grasp.feedback = LoadFeedback(snapshot, json.loads(str(snapshot["metadata"])))
                meta["load_feedback"] = True
                meta["finger_soft_width_m"] = model.bodies[8].soft_contact_width
            grasp.layer_height = .0007
            meta["adaptive_tilt"] = not cross_hem
            meta["cross_hem"] = cross_hem
            meta["along_hem"] = along_hem
        run_replanned(out, model, meta, targets, sim, trajectory, 2., grasp_controller=grasp,
                      feedforward_preload=True, prefix_frames=round(3.5 / sim.dt) if first_grasp else None, frame_timing=timing)


def run(out, frames, contact_trace=False, trace_window=(240, 370),
        motion_only=False, ground_trace=False, replan=False, finger_preload_n=0.0, frame_timing=False, coarse_modes=0, pd_cloth=False):
    out.mkdir(parents=True, exist_ok=False)
    inputs = [__file__, SOURCE / 'migration.json', *[SOURCE / n for n in HASHES]]
    if replan:
        inputs.extend([ROOT / 'examples/franka_fold_plan.py', ROOT / 'experiments/robot/fold_transport.py'])
    inputs.extend((artifact_directory() / name for name in ("solver_vertex_kernels.so", "contact_contact_area.so", "contact_recovery.so")))
    with ExperimentRecord(out, inputs=inputs) as record:
        model, meta, reference, sim, trajectory = setup(frames, coarse_modes=coarse_modes, pd_cloth=pd_cloth)
        assert frames < len(reference)
        # Preserve the frozen input separately from the actual FB/no-decay model.
        shutil.copyfile(SOURCE / "model.npz", out / "source-model.npz")
        shutil.copyfile(SOURCE / "run.json", out / "source-run.json")
        shutil.copyfile(SOURCE / "motion.npz", out / "motion.npz")
        shutil.copyfile(SOURCE / "migration.json", out / "thickness-migration.json")
        model.save(out / "model.npz")
        meta.update(outer=5, inner=10, pd_cloth=pd_cloth, coarse_modes=coarse_modes, frames=frames, normal_form="fb", force_decay=False,
                    controller_mode="replanned_second_grasp" if replan else "recorded")
        (out / "run.json").write_text(json.dumps(meta, indent=2))
        record.case("native_fb_history", sim, out / "model.npz")
        record.data.update(
            source_input=str(SOURCE), frozen_input_hashes=HASHES,
            configuration=asdict(model.contact), body_dofs=12,
            backend="cute", planned_frames=frames, physical_acceptance=False,
            contact_trace_window=list(trace_window) if contact_trace else None,
            motion_only=motion_only,
            ground_trace=ground_trace,
        )
        record.write()
        if replan:
            return run_replanned(out, model, meta, reference, sim, trajectory, finger_preload_n, frame_timing)
        run = sim.capture_run(controller=trajectory, record=frames)
        started = time.perf_counter()
        if contact_trace:
            begin, end = trace_window
            before = min(frames, begin - 1)
            if before:
                run.launch(before)
            snapshots = {}
            for frame in range(before + 1, min(end, frames) + 1):
                run.launch(1)
                if run.result()["error"]:
                    break
                snapshot = sim.worlds[0].contact_snapshot()
                ids = snapshot["ids"]
                bodies = np.asarray(model.data.vertex_body)[ids.clip(min=0)]
                keep = ((ids >= 0) & np.isin(bodies, meta["finger_ids"])).any(axis=1)
                if not ground_trace:
                    keep &= snapshot["keys"][:, 0] >= 0
                snapshots.update({f"frame_{frame}_{k}": v[keep] for k, v in snapshot.items()})
            np.savez_compressed(out / "finger-contacts.npz", **snapshots)
            if frames > end and not run.result()["error"]:
                run.launch(frames - end)
        else:
            run.launch(frames)
        status = run.result()
        elapsed = time.perf_counter() - started
        completed = status["completed"]
        data = run.records[0]
        poses = data.poses[:completed+1].numpy()
        np.savez_compressed(out / "trajectory.npz", q=data.positions[:completed+1].numpy(),
                            poses=poses, pose=poses, commands=data.controls[1:completed+1].numpy(), dt=sim.dt)
        report = dict(frames=completed, planned_frames=frames, seconds=elapsed, device_status=status,
                      execution_complete=completed == frames and not status["error"],
                      solver=asdict(sim.pcg_options), physical_acceptance=False)
        for filename in ("report.json", "metrics.json"):
            (out / filename).write_text(json.dumps(report, indent=2))
        if not report["execution_complete"]:
            raise RuntimeError(status)


def apply_finger_preload(targets, model, preload_n):
    if preload_n == 0:
        return
    for column, joint in enumerate(model.joints):
        if joint.name in ("panda_finger_joint1", "panda_finger_joint2"):
            opening = targets[:, column]
            closed_fraction = np.clip((0.025 - opening) / (0.025 - 0.0003), 0, 1)
            opening -= closed_fraction * (preload_n / joint.kp)


def _run_windows(run, counts, *, timed):
    """Time GPU work separately from control updates and read events after the final result."""
    cu = gpu.cudart
    pending = []
    with ExitStack() as cleanup:
        def event():
            handle = gpu.cuda_call(cu.cudaEventCreate)
            cleanup.callback(gpu.cuda_call, cu.cudaEventDestroy, handle)
            return handle

        start = time.perf_counter()
        for count in counts:
            if timed:
                stream = gpu.current_stream().cuda_stream
                begin, end = event(), event()
                gpu.cuda_call(cu.cudaEventRecord, begin, stream)
            run.launch(count)
            if timed:
                gpu.cuda_call(cu.cudaEventRecord, end, stream)
                pending.append((count, begin, end))
        status = run.result()
        wall = time.perf_counter() - start
        segments = [
            dict(frames=count, gpu_ms=float(gpu.cuda_call(cu.cudaEventElapsedTime, begin, end)))
            for count, begin, end in pending
        ]
    return status, wall, segments


def run_replanned(out, model, meta, reference, sim, trajectory, finger_preload_n=0.0, frame_timing=False, grasp_controller=None, fixed_motion=None, feedforward_preload=False, prefix_frames=None, prefix_trace=None):
    rate_scale = (1 / sim.dt) / 120 if "reference_dt" in meta else 1
    split = round(600 * rate_scale)
    if grasp_controller is not None:
        meta.update(controller_mode="timed_tilted_grasp", control="Fold one uses wrist tilt about the right pad. Fold two follows the replanned joint targets.",
                    layer_height_m=grasp_controller.layer_height, settle_frames_per_fold=0,
                    planning=f"Replan second fold from accepted frame {split}")
    if meta.get("cross_hem"):
        meta["control"] = "Across the hem, fixed tilt, 3 mm inward and 1 mm down, faster final closure."
    if meta.get("along_hem"):
        meta["control"] = "Symmetric closure along the free hem, with contact support during closure and wrist rotation during transport."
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
        left, right = (meta["joint_names"].index(name) for name in ("panda_finger_joint1", "panda_finger_joint2"))
        shared = bool(meta.get("adaptive_tilt") or meta.get("cross_hem"))
        trajectory.set_joint_preload([left, right], start=0.025, end=0.0003, effort=-finger_preload_n, shared_opening=shared)
        meta["shared_preload_opening"] = shared
        meta["preload_mode"] = "inward feedforward proportional to recorded closure"
    elif finger_preload_n:
        apply_finger_preload(reference[:601], model, finger_preload_n)
        trajectory.targets[:601].copy_(reference[:601].astype(np.float32))
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    if prefix_frames is not None:
        if not 0 < prefix_frames < split or (grasp_controller is not None and prefix_trace is not None):
            raise ValueError("The grasp prefix must finish before fold-two planning")
        run = sim.capture_run(controller=trajectory, record=prefix_frames)
        if grasp_controller is not None:
            for count in grasp_controller.commands(run, reference, 1, prefix_frames, rate_scale=rate_scale):
                run.launch(count)
        elif prefix_trace is None:
            run.launch(prefix_frames)
        else:
            prefix_trace(run)
        result = run.result()
        end = result['completed'] + 1
        record = run.records[0]
        np.savez(out/'prefix.npz', errors=record.joint_errors[:end].numpy(), q=record.positions[:end].numpy(), pose=record.poses[:end].numpy(),
                 commands=record.controls[1:end].numpy(), loads=record.body_loads[:end].numpy()[:, meta['finger_ids']])
        (out/'prefix-status.json').write_text(json.dumps(result))
        if result['error'] or end != prefix_frames + 1:
            raise RuntimeError(result)
        return
    sys.path.insert(0, str(ROOT))
    from examples.franka_fold_plan import fk, second_fold
    from experiments.robot.fold_transport import check

    run = sim.capture_run(controller=trajectory, record=frames)
    segments = []

    def segment(counts):
        status, _, windows = _run_windows(run, counts, timed=frame_timing)
        if frame_timing:
            if grasp_controller is None:
                (window,) = windows
                segments.append(dict(requested=window["frames"], gpu_ms=window["gpu_ms"], status=status))
                (out / "frame-timing.json").write_text(json.dumps(segments, indent=2))
            else:
                segments.extend(windows)
        return status

    first = (split,) if grasp_controller is None else grasp_controller.commands(run, reference, 1, split)
    status = segment(first)
    if status["error"] == 0 and status["completed"] == split and frames > split:
        if fixed_motion is None:
            with np.load(SOURCE / "motion.npz") as motion:
                hand_targets = motion["hand_targets"].copy()
            orientation, _ = fk(model, reference[180, :7])
            meta["second_fold"] = second_fold(
                model, sim.worlds[0].positions(), reference, hand_targets, orientation
            )
            if not feedforward_preload:
                apply_finger_preload(reference[split+1:], model, finger_preload_n)
            trajectory.targets[split+1:].copy_(reference[split+1:].astype(np.float32))
            (out / "run.json").write_text(json.dumps(meta, indent=2))
            shutil.copyfile(SOURCE / "motion.npz", out / "source-motion.npz")
            np.savez_compressed(out / "motion.npz", joint_targets=reference, hand_targets=hand_targets)
        status = segment((frames - split,))
    if frame_timing and grasp_controller is not None:
        (out / "frame-timing.json").write_text(json.dumps(dict(segments=segments, dat=sim.dat_report())))
    completed = status["completed"]
    if grasp_controller is not None and fixed_motion is None and completed > split:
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


def benchmark_fold(out, worlds, execution, joint_solver, *, inner=10, audit_contact_queues=False, outer_speed=None, inner_rtol=None, pcg_radius=0, joint_io=False):
    from functools import lru_cache
    from maximal_scalar.supported_grasp import TiltedGrasp
    from enjade.execution.trajectory import IndependentJointTrajectories
    from experiments.robot.fold_transport import check

    out.mkdir(parents=True, exist_ok=False)
    model, meta, targets, sim, first = setup_joint_dat_workspace(
        worlds=worlds, execution=execution, joint_solver=joint_solver, point_dat=True, hybrid_dat_coordinates="unit",
        inner=inner, pcg_radius=pcg_radius, audit_contact_queues=audit_contact_queues, outer_speed=outer_speed, inner_rtol=inner_rtol,
        cloth_only_fb_offset=True, record_dat_stats=True)
    meta.update(joint_io=joint_io, folds=1, frames=600, start_frame=0, duration=600 * sim.dt,
                outer=sim.sweeps, inner=sim.pcg_options.inner,
                finger_preload_n=2., worlds=worlds, execution=execution,
                controller_mode="timed_tilted_grasp")
    meta["aot_manifests"] = {str(path): digest(path) for kind in ("artifacts", "pcg_artifacts")
                             for path in sorted(artifact_directory(kind).glob("*manifest.json"))}
    meta["solver"] = asdict(sim.pcg_options)
    model.save(out/"model.npz")
    (out/"run.json").write_text(json.dumps(meta, indent=2))
    controls = [first] + [RecordedJointTrajectory(targets, gravity_compensation=True)
                          for _ in range(worlds-1)]
    fingers = [meta["joint_names"].index(f"panda_finger_joint{i}") for i in (1, 2)]
    for control in controls:
        control.set_joint_preload(fingers, .025, .0003, -2.)
    run = sim.capture_run(controller=IndependentJointTrajectories(controls), record=600,
                          joint_io="position" if joint_io else None)
    # All controllers observe the same completed launch and device error.
    read_status = lru_cache(maxsize=1)(run.result)
    generators = []
    pending_ik = [] if worlds > 1 else None
    nominal_cache = {}  # Shared reference only. Each world computes its own feedback and IK.
    for i, control in enumerate(controls):
        path = out/str(i)
        path.mkdir()
        for name in ("model.npz", "run.json"):
            os.link(out/name, path/name)
        grasp = TiltedGrasp(model, sim, control, path, world=i)
        generators.append(grasp.commands(run, targets[:601], 1, 600, nominal_cache=nominal_cache,
                                         read_status=read_status, pending_ik=pending_ik))

    def windows():
        for counts in zip(*generators, strict=True):
            if len(set(counts)) != 1:
                raise RuntimeError(counts)
            TiltedGrasp.flush_ik(pending_ik)
            yield counts[0]
            read_status.cache_clear()

    status, wall, segments = _run_windows(run, windows(), timed=True)
    total = sum(s["gpu_ms"] for s in segments)
    report = dict(status=status, solver=asdict(sim.pcg_options), segments=segments,
                  outer=sim.sweeps, dt=sim.dt,
                  worlds=worlds, execution=execution, wall_s=wall, gpu_ms=total,
                  dat=[sim.dat_report(i) for i in range(worlds)])
    report.update(execution_report=sim.execution_report(), independent_clocks=run.independent)
    result = out/"report.json"
    result.write_text(json.dumps(report,indent=2))
    if status["error"] or status["completed"] != 600:
        raise RuntimeError(status)
    if joint_io:
        io = run.joint_io
        if io is None:
            raise RuntimeError("Requested hybrid joint buffers were not captured")
        for i, w in enumerate(sim.worlds):
            state = w.joint_state.numpy()
            np.testing.assert_array_equal(io.qpos[i].numpy(), state[:, 0])
            np.testing.assert_array_equal(io.qvel[i].numpy(), state[:, 2])
            np.testing.assert_array_equal(io.action[i].numpy(), w.joint_control.numpy()[:, 0])
        (out / "joint_io.json").write_text(json.dumps(dict(mode="position", shape=io.action.shape)))
    transport = []
    for i, record in enumerate(run.records):
        path = out/str(i)
        np.savez(path/"trajectory.npz", q=record.positions.numpy(), pose=record.poses.numpy(),
                 commands=record.controls[1:].numpy(),dt=sim.dt)
        transport.append(check(path))
    report.update(transport=transport, world_steps_s=worlds*600000/total, ms_step=total/600)
    result.write_text(json.dumps(report,indent=2))
    print(worlds, execution, total/600, worlds*600000/total)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--contact-form", choices=CONTACT_FORMS, default="fb")
    parser.add_argument("--linesearch-method", choices=("endpoint", "integral"), default="endpoint")
    parser.add_argument("--soft-contact-width", type=float, help="Override the compliant contact width in meters")
    parser.add_argument("--freeze-friction-limit", nargs="?", const="both",
                        choices=("assembly", "recovery", "both", "neither"),
                        help="Use the incoming normal load at these stages (default for new models: assembly)")
    parser.add_argument("--worlds", type=int)
    parser.add_argument("--joint-solver", choices=("maximal_jacobi", "primal_simplex_jacobi"), default="maximal_jacobi")
    parser.add_argument("--execution", choices=("serial","concurrent"),default="concurrent")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--first-fold-only", action="store_true", help="Tilted fold through release and withdrawal (600 frames)")
    parser.add_argument("--first-grasp-only", action="store_true", help="Original 420-frame prefix")
    parser.add_argument("--coarse-modes", type=int, default=0, help="Number of cloth topology modes per coordinate")
    parser.add_argument("--pd-cloth", action="store_true", help="Use PD membrane and bending assembly")
    parser.add_argument("--finger-preload-n", type=float, default=0.0, help="Extra inward PD effort per finger at full closure during the replanned double fold (N)")
    parser.add_argument("--replan-second-grasp", action="store_true", help="Replan the recorded second fold from accepted frame 600")
    parser.add_argument("--motion-only", action="store_true", help="Save the frame trajectory (default)")
    parser.add_argument("--ground-trace", action="store_true", help="Include cloth/ground state in contact-trace snapshots")
    parser.add_argument("--contact-trace", action="store_true", help="Export accepted frame-end finger/cloth contacts in the selected window")
    parser.add_argument("--contact-trace-window", type=int, nargs=2, default=(240, 370), metavar=("BEGIN", "END"), help="Observation window only; requires --contact-trace")
    parser.add_argument("--verify-setup", action="store_true", help="Check frozen inputs and bind current production; no simulation")
    parser.add_argument("--verify-hybrid-coordinates", choices=("mm", "unit"), default="unit",
                        help="Hybrid coordinates for --verify-setup only")
    parser.add_argument("--verify-capture", action="store_true",
                        help="With --verify-setup, capture but do not launch the public device graph")
    parser.add_argument("--verify-installed-wheel", action="store_true",
                        help="With --verify-setup, use the installed enjade package and its AOT")
    parser.add_argument("--ubt-jacobi", type=int, choices=(1, 2, 4))
    parser.add_argument("--final-ubt", action="store_true")
    parser.add_argument("--inner", type=int, default=10)
    parser.add_argument("--libuipc-grasp", action="store_true", help="Match the AL first-grasp controller, collision pairs and offsets")
    parser.add_argument("--soft-pad", action="store_true", help="Use a 0.2 mm compliant layer on finger-cloth contacts")
    parser.add_argument("--load-feedback", action="store_true")
    parser.add_argument("--cross-hem", action="store_true", help="Seat the outer jaw at the hem and finish closure during buckling")
    parser.add_argument("--along-hem", action="store_true", help="Use the shared along-hem first-fold controller and calibrated finger gains")
    parser.add_argument("--original-tilt", action="store_true", help="Use the original EnJade tilt controller and FB offsets with a 40 mm opening and matched scene for ACCD or Hybrid")
    parser.add_argument("--global-ccd", action="store_true")
    parser.add_argument("--tilted-fold", action="store_true", help="Production 2 N tilted fold; optionally stop after the first grasp")
    parser.add_argument('--frame-timing',action='store_true',help='Time complete captured frame loops with GPU events')
    parser.add_argument("--native-fb-hz", type=int, choices=(120, 240, 300, 480))
    parser.add_argument("--audit-queues", action="store_true", help="Verify forced and incremental VT/EE queues. Exclude from timing.")
    parser.add_argument("--outer-speed", type=float, help="Newton direction tolerance in model units per second")
    parser.add_argument("--inner-rtol", type=float, help="RF-PCG relative recursive residual tolerance")
    args = parser.parse_args()
    if args.worlds is None and (args.audit_queues or args.outer_speed is not None or args.inner_rtol is not None):
        parser.error("Budget and audit controls require the timed --worlds experiment")
    if args.native_fb_hz:
        if args.output is None or args != parser.parse_args([
            "--tilted-fold", "--first-grasp-only", "--native-fb-hz", str(args.native_fb_hz), "--output", str(args.output)
        ]):
            parser.error("--native-fb-hz requires --tilted-fold --first-grasp-only --output NEW")
        return run_tilted_fold(args.output, first_grasp=True, diagnostic_hz=args.native_fb_hz)
    if args.verify_capture and not args.verify_setup:
        parser.error("--verify-capture requires --verify-setup")
    if args.verify_installed_wheel and not args.verify_setup:
        parser.error("--verify-installed-wheel requires --verify-setup")
    if args.verify_hybrid_coordinates != "unit" and not args.verify_setup:
        parser.error("--verify-hybrid-coordinates mm requires --verify-setup")
    if (args.ubt_jacobi or args.final_ubt or args.first_fold_only) and not args.tilted_fold:
        parser.error("The UBT comparison uses --tilted-fold")
    if (args.contact_form != "fb" or args.freeze_friction_limit or args.linesearch_method != "endpoint"
            or args.soft_contact_width is not None) and not args.tilted_fold:
        parser.error("Contact options require --tilted-fold")
    if args.inner != 10 and not args.tilted_fold:
        parser.error("--inner requires --tilted-fold")
    if args.original_tilt and (not args.tilted_fold or args.libuipc_grasp or args.along_hem or args.cross_hem or args.load_feedback or args.soft_pad):
        parser.error("--original-tilt requires --tilted-fold without grasp overrides")
    if (args.global_ccd or args.libuipc_grasp) and not args.tilted_fold:
        parser.error("--global-ccd requires --tilted-fold")
    if args.soft_pad and not args.load_feedback:
        parser.error("--soft-pad requires --load-feedback for this comparison")
    if args.load_feedback and (args.cross_hem or args.along_hem or not (args.global_ccd or args.libuipc_grasp)):
        parser.error("Load feedback requires the original shared controller")
    if args.cross_hem and (args.along_hem or not (args.global_ccd or args.libuipc_grasp)):
        parser.error("Choose one shared grasp policy with --global-ccd or --libuipc-grasp")
    if args.along_hem and not (args.tilted_fold and (args.global_ccd or args.libuipc_grasp)):
        parser.error("--along-hem requires the shared libuipc controller")
    if args.joint_solver == "primal_simplex_jacobi" and (not args.tilted_fold or args.global_ccd or args.ubt_jacobi):
        parser.error("--joint-solver primal_simplex_jacobi requires a tilted Hybrid DAT run without --ubt-jacobi")
    if args.worlds is not None:
        if args.worlds < 1 or args.output is None or args != parser.parse_args([
            "--tilted-fold", "--first-fold-only", "--frame-timing", "--output", str(args.output),
            "--worlds", str(args.worlds), "--execution", args.execution, "--joint-solver", args.joint_solver,
            *(["--audit-queues"] if args.audit_queues else []),
            *(["--outer-speed", str(args.outer_speed)] if args.outer_speed is not None else []),
            *(["--inner-rtol", str(args.inner_rtol)] if args.inner_rtol is not None else [])]):
            parser.error("World benchmarks require the timed first fold")
        return benchmark_fold(args.output, args.worlds, args.execution, args.joint_solver,
                              audit_contact_queues=args.audit_queues, outer_speed=args.outer_speed,
                              inner_rtol=args.inner_rtol)
    if args.tilted_fold:
        flags = ["--first-grasp-only"] if args.first_grasp_only else []
        flags.extend(["--joint-solver", args.joint_solver])
        flags.extend(["--contact-form", args.contact_form])
        flags.extend(["--linesearch-method", args.linesearch_method])
        if args.soft_contact_width is not None:
            flags.extend(["--soft-contact-width", str(args.soft_contact_width)])
        if args.freeze_friction_limit:
            flags.extend(["--freeze-friction-limit", args.freeze_friction_limit])
        if args.first_fold_only:
            if args.first_grasp_only:
                parser.error("Choose one stopping frame")
            flags.append("--first-fold-only")
        if args.inner != 10:
            flags.extend(["--inner", str(args.inner)])
        if args.soft_pad:
            flags.append("--soft-pad")
        if args.load_feedback:
            flags.append("--load-feedback")
        if args.cross_hem:
            flags.append("--cross-hem")
        if args.along_hem:
            flags.append("--along-hem")
        if args.libuipc_grasp:
            flags.append("--libuipc-grasp")
        if args.original_tilt:
            flags.append("--original-tilt")
        if args.global_ccd:
            flags.append("--global-ccd")
        if args.frame_timing:
            flags.append("--frame-timing")
        if args.ubt_jacobi:
            flags.extend(["--ubt-jacobi", str(args.ubt_jacobi)])
        if args.final_ubt:
            flags.append("--final-ubt")
        if args.output is None or args != parser.parse_args(["--tilted-fold", "--output", str(args.output), *flags]):
            parser.error("Unsupported option for the tilted-fold protocol")
        return run_tilted_fold(args.output, linesearch_method=args.linesearch_method, soft_contact_width=args.soft_contact_width, contact_form=args.contact_form, freeze_friction_limit=args.freeze_friction_limit, joint_solver=args.joint_solver, original_tilt=args.original_tilt, first_grasp=args.first_grasp_only, first_fold=args.first_fold_only, jacobi_sweeps=args.ubt_jacobi or 0, final_ubt=args.final_ubt, timing=args.frame_timing, global_ccd=args.global_ccd, inner=args.inner, libuipc_grasp=args.libuipc_grasp, along_hem=args.along_hem, cross_hem=args.cross_hem, load_feedback=args.load_feedback, soft_pad=args.soft_pad)
    if args.frame_timing and not args.replan_second_grasp:
        parser.error("Frame timing requires the replanned full trajectory")
    if not np.isfinite(args.finger_preload_n) or args.finger_preload_n < 0:
        parser.error("--finger-preload-n must be finite and nonnegative")
    if args.finger_preload_n and not args.replan_second_grasp:
        parser.error("--finger-preload-n requires --replan-second-grasp")
    if args.replan_second_grasp and args.contact_trace:
        parser.error("--contact-trace requires the per-step observation path")
    if args.ground_trace and not args.contact_trace:
        parser.error("--ground-trace requires --contact-trace")
    if not 1 <= args.contact_trace_window[0] <= args.contact_trace_window[1] <= 1260:
        parser.error("Invalid contact observation window")
    if args.verify_setup:
        model, meta, reference, sim, controller = setup(coarse_modes=args.coarse_modes, pd_cloth=args.pd_cloth, hybrid_dat_coordinates=args.verify_hybrid_coordinates)
        assert sim.pcg_options is not None
        if args.verify_capture:
            sim.capture_run(controller=controller, record=0)
        else:
            controller.bind(sim, gpu.zeros((4,), dtype="int32"))
        native_root = artifact_directory().parent.resolve()
        mapped = set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) == 6 and parts[5].startswith("/"):
                path = Path(parts[5])
                if path.suffix == ".so" and path.is_relative_to(native_root):
                    mapped.add(path)
        loaded_aot = [dict(file=str(path), sha256=digest(path)) for path in sorted(mapped)]
        print(json.dumps(dict(input_hashes=HASHES, grid=meta["grid"], targets=list(reference.shape),
            dt=sim.dt, outer=sim.sweeps, dat_solver=meta["dat_solver"], solver=asdict(sim.pcg_options),
            contact=asdict(model.contact), package_file=str(Path(enjade.__file__).resolve()),
            loaded_aot=loaded_aot, graph_captured=args.verify_capture,
            simulated_frames=0), indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        if sum((args.first_grasp_only,args.replan_second_grasp)) > 1:
            parser.error("Choose only one grasp mode")
        run(args.output.resolve(), 420 if args.first_grasp_only else 1260,
            args.contact_trace, args.contact_trace_window,
            args.motion_only, args.ground_trace, args.replan_second_grasp, args.finger_preload_n, args.frame_timing, args.coarse_modes, args.pd_cloth)


if __name__ == "__main__":
    main()
