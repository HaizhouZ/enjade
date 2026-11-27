"""Matched 314/kp4 hold commands and physical arm-motion interventions."""

# ruff: noqa: E402
import argparse
from contextlib import ExitStack, nullcontext
import ctypes as C
import hashlib
import json
import os
import tempfile
from pathlib import Path
import sys

import numpy as np
from cuda.bindings import runtime as cudart

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "build/checks"
DYNAMICS = CHECKS / "center-hold-unprojected"
BASELINE = CHECKS / "center-hold-creep/baseline"
SOURCE = (
    ROOT / "results/contact-checks/production-update-001/franka-grip-strength-314/kp4"
)
MINIMAL = ROOT / "build/native/checks/libcenter_hold_minimal.so"
HOLD, END = 257, 1457
sys.path[:0] = [
    str(ROOT / "src"),
]
from center_hold_minimal import Generalized, Resident
from franka_shared_simplex import SharedSimplex, recapture_remaining_frames
from vertex_lab.common import runtime as gpu
from vertex_lab.model.scene import Model
from vertex_lab.model.trajectory import RecordedJointTrajectory
from vertex_lab.solver.runtime import Simulation, SolverSettings


def checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA event timing failed: {result[0]}")
    return result[1] if len(result) > 1 else None


def hold_session(
    material,
    intervention,
    output,
    adapter,
    load_probe=None,
    opening_um=0.0,
    checkpoint=None,
    resident=None,
    maximal_dat=None,
    profile_frame=False,
    compare_pivots=None,
    compare_selection=None,
    spatial_library=None,
    compare_dat=None,
    scalar_stages=False,
    inspect_relaxation=False,
    different_basis=False,
    hybrid_end=None,
    hold_coarse64=False,
    legacy_minimal=False,
):
    if not legacy_minimal:
        if (material, intervention) != ("hessian", "replay"):
            raise ValueError("The maximal-coordinate hold uses hessian replay. Historical interventions require legacy_minimal=True.")
        if hybrid_end is None:
            hybrid_end = END
    elif hybrid_end is not None:
        raise ValueError("A hybrid hold cannot use legacy_minimal=True")
    if resident is None:
        resident = not intervention.startswith("fixed-")
    if resident and intervention.startswith("fixed-"):
        raise ValueError("The resident nine-coordinate solve requires moving fingers")
    output.mkdir(parents=True, exist_ok=False)
    model = Model.load(SOURCE / "model.npz")
    meta = json.loads((SOURCE / "run.json").read_text())
    dt = meta["dt"]
    initial_target = np.load(SOURCE / "motion.npz")["joint_targets"][:1]
    pd = material == "pd64"
    cache = BASELINE / "commands.npy"
    commands = np.load(cache)
    assert commands.shape == (END, len(model.joints))
    assert not np.ptp(commands[HOLD:, 7:], axis=0).any()
    target = np.vstack((initial_target, commands)).astype(np.float32)
    if intervention != "replay":
        target[HOLD + 1 :] = commands[HOLD]
    controller = RecordedJointTrajectory(target, gravity_compensation=True)
    settings = SolverSettings(
        inner=10,
        linesearch=True,
        joint_dat=True,
        point_dat=hybrid_end is not None,
        dat_max_passes=8,
        affine_bodies=True,
        pd_cloth=pd,
        coarse_modes=64 if hybrid_end is None or hold_coarse64 else 0,
    )
    search = nullcontext()
    extra_sources = []
    if maximal_dat or hybrid_end is not None:
        sys.path.insert(0, str(Path(__file__).with_name("maximal_scalar")))
        from point_support import search_kernels
        from run import Scalar
        from spatial_live import FrankaSpatial, OWNER_BACKEND

        path_library = CHECKS / "maximal-scalar-native/libmaximal_scalar_dat.so"
        search = search_kernels(OWNER_BACKEND.parent, "body_box_support")
        extra_sources = [Path(__file__), path_library, OWNER_BACKEND.with_name("body_box_support.so")]
        if maximal_dat == "spatial":
            directory = Path(__file__).with_name("maximal_scalar")
            extra_sources.extend(directory / name for name in ("spatial_live.py", "spatial_franka.py", "spatial_joints.cu",
                                                               "spatial_components.cuh", "spatial_pivots.py"))
            extra_sources.append(Path(__file__).with_name("franka_shared_simplex.cu"))
        with np.load(SOURCE / "model.npz") as fixture:
            joint_meta = json.loads(str(fixture["metadata"]))
    with search:
        sim = Simulation([model], dt=dt, sweeps=5, solver_options=settings)
    world = sim.worlds[0]
    world.set_kinematics(np.load(SOURCE / "initial-positions.npy"), world.velocities())
    solver = sim.solvers[0]
    joint = solver.joint_acceptance
    if hybrid_end is not None:
        from evidence import ExperimentRecord
        from grasp_slip import hybrid_routes
        from surface_gap_press import cloth_fb_gap, PLANE
        gap_dir = ROOT / "outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/any-cloth"
        assert model.contact.normal_form == "fb"
        gap_binding = cloth_fb_gap(solver, gap_dir)
        point, scalar, final = hybrid_routes(solver, model, path_library, Scalar, metadata=joint_meta)
        dual = FrankaSpatial(solver, model, joint_meta, path_library, ratio_probe=3)
        solver.accept, solver.final_accept = point.accept, final.accept
        if hold_coarse64:
            assert solver.pcg.solve == solver.pcg.coarse.solve
            solver.pcg.solve = solver.pcg._solve
        assert solver.assembly.data.body_dofs == 12 and solver.pcg.solve == solver.pcg._solve
        directory = Path(__file__).with_name("maximal_scalar")
        files = [__file__, SOURCE/"model.npz", SOURCE/"motion.npz", SOURCE/"initial-positions.npy",
                 SOURCE/"state-controller.json", SOURCE/"initial-crease.json", cache,
                 PLANE, gap_dir/"any.so",
                 gap_dir/"recovery.so", Path(dual.device.lib._name), *extra_sources,
                 directory/"grasp_slip.py", directory/"spatial_live.py", directory/"run.py",
                 directory/"surface_gap_press.py", OWNER_BACKEND.with_name("libdisplacement_objective.so")]
        if hold_coarse64:
            files.extend([ROOT/"src/vertex_lab/solver/galerkin_step.py", Path(solver.pcg.coarse.lib._name)])
        with ExperimentRecord(output, inputs=files) as record:
            stage = "hold" if hybrid_end == END else "lift"
            record.case(f"314_kp4_center_{stage}_hybrid_mm", sim, SOURCE/"model.npz")
            device = sim.capture_run(controller=controller, record=hybrid_end)
            device.launch(HOLD)
            hold_ms = None
            if hybrid_end > HOLD:
                assert device.result()["completed"] == HOLD and not device.result()["error"]
                if hold_coarse64:
                    solver.pcg.solve = solver.pcg.coarse.solve
                    assert solver.pcg.coarse.dimension == 192
                recapture_remaining_frames(device)
                start, end = (checked(cudart.cudaEventCreate()) for _ in range(2))
                try:
                    stream = gpu.current_stream().cuda_stream
                    checked(cudart.cudaEventRecord(start, stream))
                    device.launch(hybrid_end-HOLD)
                    checked(cudart.cudaEventRecord(end, stream))
                    checked(cudart.cudaEventSynchronize(end))
                    hold_ms = checked(cudart.cudaEventElapsedTime(start,end))/(hybrid_end-HOLD)
                finally:
                    checked(cudart.cudaEventDestroy(start))
                    checked(cudart.cudaEventDestroy(end))
            status = device.result()
            completed = status["completed"]
            rec = device.records[0]
            q = rec.positions[:completed+1].numpy()
            pose = rec.poses[:completed+1].numpy()
            loads = rec.body_loads[:completed+1].numpy()[:,8:10]
            patch = json.loads((SOURCE/"state-controller.json").read_text())["selection"]["selected_ids"]
            center = q[:,patch].mean(axis=1)
            calls = [int(scalar.solver.stats.numpy()[3]), int(dual.device.stats.numpy()[3])]
            np.savez_compressed(output/f"{stage}.npz",q=q,pose=pose,loads=loads,patch=patch)
            report = dict(status=status,controller="314/kp4 recorded central-grasp position targets",
                          dt=dt, outer=5,inner=10, material=material, start_checkpoint=False,
                          pcg="native ABD", body_dofs=solver.assembly.data.body_dofs, coarse_modes=settings.coarse_modes,
                          fb_zero_mm=dict(cloth=0.5,rigid=0),initial_crease_mm=22,
                          dat="maximal Scalar plus point DAT, final spatial dual priced in mm",
                          scalar_and_final_calls=calls, patch=patch,
                          frames={k:dict(center_z_m=float(center[k,2]),cloth_min_z_m=float(q[k,:model.soft_vertex_count,2].min()),
                                         palm_z_m=float(pose[k,7,2]),pad_load_n=loads[k].tolist())
                                  for k in sorted({0,min(17,completed),min(HOLD,completed),completed})})
            if completed > HOLD:
                hand = pose[HOLD:,7].astype(float)
                basis = hand[:,3:].reshape(-1,3,3).transpose(0,2,1)
                local = np.linalg.solve(basis,(center[HOLD:]-hand[:,:3])[...,None])[...,0]
                drift = np.linalg.norm(local-local[0],axis=1)*1000
                report["hold"] = dict(seconds=(completed-HOLD)*dt, mean_frame_ms=hold_ms,
                    first_coarse_frame=HOLD+1 if hold_coarse64 else None,
                    center_in_hand_end_change_mm=((local[-1]-local[0])*1000).tolist(),
                    center_in_hand_end_distance_mm=float(drift[-1]),center_in_hand_max_distance_mm=float(drift.max()),
                    center_world_drop_mm=float((center[HOLD,2]-center[-1,2])*1000),
                    minimum_left_right_load_N=loads[HOLD:].min(axis=0).tolist(),
                    lowest_cloth_height_mm=float(q[HOLD:,:model.soft_vertex_count,2].min()*1000))
            (output/f"{stage}.json").write_text(json.dumps(report,indent=2))
            print(json.dumps(report),flush=True)
            assert completed==hybrid_end and not status["error"] and calls==[5*hybrid_end,hybrid_end], status
        return
    simplex = SharedSimplex(joint, CHECKS / "franka-adaptive951/adaptive.so")
    joint.solve = simplex.solve
    path = C.CDLL(str(DYNAMICS / "path.so"))
    path.enqueue_path.argtypes = [C.c_int] + [C.c_void_p] * 7
    args = [
        t.data_ptr()
        for t in (
            joint.Tree,
            joint.Rows,
            joint.integration.status,
            joint.rigid.anchor,
            joint.rigid.trial,
            joint.Path,
        )
    ]
    joint.call_path = lambda: path.enqueue_path(
        10, *args, int(gpu.current_stream().cuda_stream)
    )
    # The previous CuTe binding releases its descriptors when the hold graph
    # is captured. Keep the allocation alive until capture has ended.
    previous_coefficients = solver.assembly.data.coefficients
    coefficients = Resident.reserve_coefficients(solver.assembly) if resident else None
    reduced = Generalized(solver, model, MINIMAL, dt)
    # Both branches run the identical ordinary-material grasp. Switch on the
    # selected material and the public coarse solve only after the hold starts.
    coarse = solver.pcg.coarse
    elements = solver.local.data.plan.elements
    if pd:
        pd_elements = elements.clone()
        ordinary = world.preparation.compact_plan(sim.runtime_batches[0]).elements
        elements.copy_(ordinary)
    solver.pcg.solve = reduced.solve

    def predict():
        reduced.work[4][1].zero_()
        reduced.predict()

    solver.complete.prediction = (*solver.complete.prediction, predict)
    device = sim.capture_run(controller=controller, record=END)
    device.launch(HOLD)
    assert device.result()["error"] == 0
    h = solver.contact.history
    tensors = {
        "positions": solver.integration.positions,
        "velocity": solver.integration.velocity,
        "factors": solver.integration.factors,
        "body_pose": solver.body_transition.data.committed,
        "body_velocity": solver.body_transition.data.velocity,
        "joint_state": solver.joint.data.values,
        "joint_multiplier": solver.joint.data.multiplier,
        "joint_dat": joint.JointPrevious,
        "rf_history": reduced.work[4][1],
        "contact_inputs": solver.contact.inputs,
        "plane_state": solver.plane.data.state,
        "plane_active": solver.plane.data.active,
        "plane_normals": solver.plane.data.previous_normals,
        "recorded_loads": device.records[0].body_loads[HOLD],
        **{
            f"contact_{name}": t
            for name, t in vars(h).items()
            if isinstance(t, gpu.Tensor)
        },
        **{f"simplex_{i}": t for i, t in enumerate(simplex.buffers)},
    }
    # Published contact slots also index the BSR incidence and packed DAT arenas.
    # Restore their owners together so cached topology cannot point at a retired slot.
    for name, owner in (
        ("integration", solver.integration),
        ("bsr", solver.assembly.data),
        ("local", solver.local.data),
        ("plane", solver.plane.data),
        ("rigid", solver.body_transition.data),
        ("joints", solver.joint.data),
        ("pairs", solver.contact),
        ("search", solver.contact.search_pages),
        ("dat", solver.dat),
        ("candidates", joint.candidates),
        ("iteration", joint.iteration),
        ("acceptance", joint),
    ):
        for field, value in vars(owner).items():
            if isinstance(value, gpu.Tensor):
                tensors[f"{name}_{field}"] = value
    if maximal_dat:
        # The current AOT produces a different grasp from the archived prefix.
        # All maximal-coordinate branches must independently reproduce this prefix.
        q = device.records[0].positions[: HOLD + 1].numpy()
        pose = device.records[0].poses[: HOLD + 1].numpy()
    else:
        with np.load(BASELINE / "trajectory.npz") as reference:
            q = reference["q"][: HOLD + 1]
            pose = reference["pose"][: HOLD + 1]
    np.testing.assert_array_equal(tensors["positions"].numpy()[0], q[HOLD])
    np.testing.assert_array_equal(tensors["body_pose"].numpy()[0], pose[HOLD])
    if checkpoint is not None:
        if not checkpoint.exists():
            with tempfile.NamedTemporaryFile(dir=checkpoint.parent) as tmp:
                np.savez_compressed(tmp, **{k: t.numpy() for k, t in tensors.items()})
                tmp.flush()
                try:
                    os.link(tmp.name, checkpoint)
                except FileExistsError:
                    pass  # Another identical-prefix run supplied the checkpoint.
        with np.load(checkpoint) as saved:
            # Legacy snapshots include the retired five-channel AL scratch buffer.
            if set(saved.files) - {"pairs_response"} != set(tensors):
                raise ValueError(
                    "Checkpoint fields differ from the current hold fixture"
                )
            for k in (
                "positions",
                "velocity",
                "body_pose",
                "body_velocity",
                "joint_state",
            ):
                np.testing.assert_array_equal(saved[k], tensors[k].numpy())
            for k, t in tensors.items():
                t.copy_(gpu.tensor(saved[k]))
    branch_hashes = {
        k: hashlib.sha256(t.numpy().tobytes()).hexdigest() for k, t in tensors.items()
    }
    branch_load = tensors["recorded_loads"].numpy()[8:10].tolist()
    other = None
    if maximal_dat == "scalar":
        candidate = Scalar(joint, model, path_library, metadata=joint_meta, uniform_solver=simplex)
    elif maximal_dat == "spatial":
        if scalar_stages:
            native_rows = joint.rows_kernel
            shadow = Scalar(joint, model, path_library, metadata=joint_meta, uniform_solver=simplex)
        if compare_dat:
            other = FrankaSpatial(solver, model, joint_meta, path_library, library=compare_dat)
        candidate = FrankaSpatial(solver, model, joint_meta, path_library, library=spatial_library,
                                  dense_columns=bool(compare_pivots))
        extra_sources.append(Path(candidate.device.lib._name))
    paired = None
    if compare_pivots:
        from spatial_pivots import HoldPivotComparison
        paired = HoldPivotComparison(candidate, compare_pivots)
        extra_sources.append(compare_pivots)
    if pd:
        elements.copy_(pd_elements)

    hold_solve = (
        Resident(reduced, solver.pcg, coefficients).solve
        if coefficients is not None
        else reduced.solve
    )

    def solve_remaining():
        hold_solve()
        coarse.preserve_rigid_load()

    # Use the installed Galerkin solve, with the nine-coordinate rigid inner solve.
    solver.pcg._solve = solve_remaining
    solver.pcg.solve = coarse.solve
    fixture_pose = pose[HOLD].copy()
    if opening_um:
        # Impose one displacement of the two fixture supports at the branch.
        # Each subsequent solve uses the ordinary fixed-gripper adapter.
        normal = fixture_pose[8, 6:9].astype(float)
        normal /= np.linalg.norm(normal)
        normal *= np.sign(normal @ (fixture_pose[9, :3] - fixture_pose[8, :3]))
        rigid = solver.body_transition.data
        committed = rigid.committed.numpy()
        positions = solver.integration.positions.numpy()
        owners = model.data.vertex_body
        for finger, sign in ((8, -1), (9, 1)):
            shift = sign * 0.5e-6 * opening_um * normal
            committed[0, finger, :3] += shift
            fixture_pose[finger, :3] += shift
            positions[0, owners == finger] += shift
        rigid.committed.copy_(gpu.tensor(committed))
        solver.integration.positions.copy_(gpu.tensor(positions))
    trace = None
    if load_probe:
        from finger_load_probe import LoadTrace

        trace = LoadTrace(solver, model, load_probe)
    if intervention.startswith("fixed-"):
        reduced.bind(adapter)
    recapture_remaining_frames(device)
    del previous_coefficients
    measured = yield device
    frame_ms = []
    if measured is not None:
        frame_ms = measured
    elif scalar_stages:
        from spatial_pivots import compare_hold_scalar
        compare_hold_scalar(device, candidate, shadow, native_rows, output, HOLD, END, inspect_relaxation)
    elif compare_selection or compare_dat:
        from spatial_pivots import compare_hold_stages
        baseline = compare_selection or compare_dat
        extra_sources.append(baseline)
        compare_hold_stages(device, candidate, baseline, output, HOLD, END, other, different_basis)
    elif paired is not None:
        previous = HOLD
        for frame in [HOLD+1, *range(HOLD+120, END+1, 120)]:
            device.launch(frame-previous)
            assert device.result()["error"] == 0
            paired.sample(frame)
            previous = frame
        paired.finish(output)
    elif trace is None:

        events = [checked(cudart.cudaEventCreate()) for _ in range(11)]
        try:
            stream = gpu.current_stream().cuda_stream
            checked(cudart.cudaEventRecord(events[0], stream))
            for i, event in enumerate(events[1:]):
                frames = (END - HOLD) // 10
                if profile_frame and i == 0:
                    checked(cudart.cudaDeviceSynchronize())
                    checked(cudart.cudaProfilerStart())
                    device.launch(1)
                    checked(cudart.cudaDeviceSynchronize())
                    checked(cudart.cudaProfilerStop())
                    frames -= 1
                device.launch(frames)
                checked(cudart.cudaEventRecord(event, stream))
            checked(cudart.cudaEventSynchronize(events[-1]))
            frame_ms = [
                checked(cudart.cudaEventElapsedTime(a, b)) / ((END - HOLD) // 10)
                for a, b in zip(events, events[1:])
            ]
        finally:
            for event in events:
                checked(cudart.cudaEventDestroy(event))
    else:
        for frame in range(HOLD + 1, END + 1):
            trace.count.zero_()
            device.launch(1)
            assert device.result()["error"] == 0
            trace.collect(frame, device)
        trace.save(output)
    status = device.result()
    last = status["completed"]
    rec = device.records[0]
    positions = rec.positions[: last + 1].numpy()
    poses = rec.poses[: last + 1].numpy()
    np.testing.assert_array_equal(positions[: HOLD + 1], q[: HOLD + 1])
    np.testing.assert_array_equal(poses[: HOLD + 1], pose[: HOLD + 1])
    if intervention.startswith("fixed-"):
        end = 10 if intervention == "fixed-gripper" else 8
        assert np.max(abs(poses[HOLD + 1 :, 1:end] - fixture_pose[1:end])) < 2e-6
    ids = json.loads((BASELINE / "run.json").read_text())["patch"]
    np.savez_compressed(
        output / "hold.npz",
        points=positions[:, ids],
        poses=poses[:, 7:10],
        loads=rec.body_loads[: last + 1].numpy()[:, [8, 9]],
        control=rec.controls[: last + 1].numpy(),
    )

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    paths = [
        SOURCE / "model.npz",
        SOURCE / "initial-positions.npy",
        MINIMAL,
        DYNAMICS / "path.so",
        CHECKS / "franka-adaptive951/adaptive.so",
        ROOT / "build/native/artifacts/manifest.json",
        cache,
        *extra_sources,
    ]
    paths.extend(
        [
            ROOT / "build/native/pcg_artifacts/manifest.json",
            ROOT / "build/native/pcg_artifacts/galerkin.so",
            ROOT / "build/native/artifacts/solver_galerkin.so",
        ]
    )
    if checkpoint is not None:
        paths.append(checkpoint)
    if intervention.startswith("fixed-"):
        paths.append(adapter)
    (output / "run.json").write_text(
        json.dumps(
            dict(
                material=material,
                dat=maximal_dat or "joint",
                spatial_bytes=candidate.capacity_bytes if maximal_dat == "spatial" else None,
                profile_frame=profile_frame,
                prefix_positions_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                prefix_poses_sha256=hashlib.sha256(pose.tobytes()).hexdigest(),
                intervention=intervention,
                opening_um=opening_um,
                status=status,
                hold=HOLD,
                dt=dt,
                patch=ids,
                matched_prefix=True,
                coarse_modes=64,
                resident=resident,
                frame_ms=frame_ms,
                branch_hashes=branch_hashes,
                branch_load_N=branch_load,
                hashes={str(p): sha(p) for p in paths},
            ),
            indent=2,
        )
    )
    assert last == END and not status["error"], status
    print(output.name, status, flush=True)


def run(*args, **kwargs):
    # Ordinary replays collect their own timing after preparing the hold graph.
    for _ in hold_session(*args, **kwargs):
        pass


def compare_frames(output, previous_library, options, worlds=1):
    output.mkdir(parents=True, exist_ok=False)
    cases = (("scalar","scalar",None),("previous","spatial",previous_library),("current","spatial",None))
    sessions, devices, samples = {}, {}, {}
    with ExitStack() as cleanup:
        free_before=checked(cudart.cudaMemGetInfo())
        streams, done = [], []
        for world in range(worlds):
            if worlds>1:
                handle=checked(cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking))
                cleanup.callback(cudart.cudaStreamDestroy,handle)
                streams.append(gpu.Stream(handle=int(handle)))
                event=checked(cudart.cudaEventCreateWithFlags(cudart.cudaEventDisableTiming))
                done.append(event)
                cleanup.callback(cudart.cudaEventDestroy,event)
            for name,mode,library in cases:
                directory=output/name if worlds==1 else output/name/str(world)
                params=dict(options,output=directory,maximal_dat=mode,spatial_library=library)
                session=hold_session(**params)
                cleanup.callback(session.close)
                sessions[name,world]=session
                devices[name,world]=next(session)
                samples.setdefault(name,[])
        begin,end=[checked(cudart.cudaEventCreate()) for _ in range(2)]
        cleanup.callback(cudart.cudaEventDestroy,begin)
        cleanup.callback(cudart.cudaEventDestroy,end)
        stream=gpu.current_stream().cuda_stream
        free_after_setup=checked(cudart.cudaMemGetInfo())
        names=list(samples)
        chunk=10
        assert (END-HOLD)%chunk==0
        for window in range((END-HOLD)//chunk):
            offset=window%3
            order=names[offset:]+names[:offset]
            if (window//3)%2:
                order.reverse()
            for name in order:
                checked(cudart.cudaEventRecord(begin,stream))
                if worlds==1:
                    devices[name,0].launch(chunk)
                else:
                    for world,worker in enumerate(streams):
                        checked(cudart.cudaStreamWaitEvent(worker.cuda_stream,begin,0))
                        with gpu.stream(worker):
                            devices[name,world].launch(chunk)
                        checked(cudart.cudaEventRecord(done[world],worker.cuda_stream))
                    for event in done:
                        checked(cudart.cudaStreamWaitEvent(stream,event,0))
                checked(cudart.cudaEventRecord(end,stream))
                checked(cudart.cudaEventSynchronize(end))
                samples[name].append(float(checked(cudart.cudaEventElapsedTime(begin,end)))/chunk)
                for world in range(worlds):
                    status=devices[name,world].result()
                    if status["error"] or status["completed"]!=HOLD+(window+1)*chunk:
                        raise RuntimeError(f"{name} world {world} stopped at {status}")
        for (name,world),session in sessions.items():
            try:
                session.send(samples[name])
            except StopIteration:
                continue
            raise RuntimeError(f"{name} hold did not finish")
    (output/"paired-frames.json").write_text(json.dumps(dict(worlds=worlds,frames_per_sample=chunk,all_cases_device_bytes_after_setup=free_before-free_after_setup,ms=samples),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("material", choices=["hessian", "pd64"])
    parser.add_argument(
        "intervention", choices=["replay", "freeze", "fixed-arm", "fixed-gripper"]
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--load-probe",
        type=Path,
        help="Observe contact recovery on the fixed-arm or fixed-gripper branch",
    )
    parser.add_argument(
        "--opening-um",
        type=float,
        default=0,
        help="Increase the total pad spacing once at the fixed-gripper branch, in micrometres",
    )
    parser.add_argument(
        "--hold-checkpoint",
        type=Path,
        help="Save or restore the common frame-257 state before changing material",
    )
    parser.add_argument(
        "--reference-pcg",
        action="store_true",
        help="Use the historical FP64 solve for the hold as a comparison",
    )
    parser.add_argument("--maximal-dat", choices=("scalar","spatial"),
                        help="Branch at the current frame-257 grasp with a shared coordinate-box search")
    parser.add_argument("--profile-frame", action="store_true", help="Capture the first hold frame with the CUDA profiler API")
    parser.add_argument("--compare-pivots", type=Path, help="Compare a previous spatial library on ten identical hold LPs")
    parser.add_argument("--compare-selection", type=Path,
                        help="Time two endpoint compactions on the same prediction and outer inputs")
    parser.add_argument("--spatial-library", type=Path, help="Replay the hold with this spatial DAT library")
    parser.add_argument("--compare-dat", type=Path, help="Time spatial assembly and simplex on identical hold inputs")
    parser.add_argument("--scalar-stages", action="store_true", help="Time scalar and spatial LP assembly and simplex on identical hold inputs")
    parser.add_argument("--inspect-relaxation", action="store_true", help="Inspect row subsets against each complete spatial LP")
    parser.add_argument("--different-basis", action="store_true", help="Record different pivot counts while requiring identical DAT output")
    parser.add_argument("--compare-frames",type=Path,help="Interleave natural scalar, previous spatial and current spatial frames")
    parser.add_argument("--compare-worlds",type=int,default=1,
                        help="Advance this many independent hold graphs concurrently per solver in --compare-frames")
    parser.add_argument("--hybrid-mm-lift", action="store_true", help="Run the 314/kp4 center grasp from frame zero through the end of lift with hybrid millimetre DAT")
    parser.add_argument("--hybrid-mm-hold", action="store_true", help="Continue the same hybrid center lift through a ten-second hold")
    parser.add_argument("--hold-coarse64", action="store_true", help="Enable the native 64-mode cloth Galerkin correction after the hybrid lift")
    parser.add_argument("--legacy-minimal", action="store_true", help="Use the historical minimal-coordinate PCG and its DAT experiments")
    a = parser.parse_args()
    if not a.legacy_minimal and not a.hybrid_mm_lift:
        a.hybrid_mm_hold = True
    if a.legacy_minimal and (a.hybrid_mm_hold or a.hybrid_mm_lift):
        parser.error("Choose the maximal-coordinate hybrid or --legacy-minimal")
    if a.hold_coarse64 and not a.hybrid_mm_hold:
        parser.error("--hold-coarse64 requires --hybrid-mm-hold")
    if a.hybrid_mm_lift or a.hybrid_mm_hold:
        flag = "--hybrid-mm-hold" if a.hybrid_mm_hold else "--hybrid-mm-lift"
        extra = ["--hold-coarse64"] if a.hold_coarse64 else []
        if a != parser.parse_args(["hessian","replay",str(a.output),flag,*extra]):
            parser.error(f"{flag} uses hessian replay from its initial state. Historical interventions require --legacy-minimal")
        run("hessian","replay",a.output,None,hybrid_end=END if a.hybrid_mm_hold else HOLD,hold_coarse64=a.hold_coarse64)
        sys.exit(0)
    if a.compare_worlds<1 or (a.compare_worlds!=1 and not a.compare_frames):
        parser.error("--compare-worlds requires a positive count and a frame comparison")
    if a.compare_frames and (a.maximal_dat != "spatial" or a.spatial_library or a.scalar_stages or a.compare_dat or a.compare_pivots or a.compare_selection or a.profile_frame):
        parser.error("--compare-frames requires a dedicated spatial hold comparison")
    if a.different_basis and not a.compare_dat:
        parser.error("--different-basis requires --compare-dat")
    if a.inspect_relaxation and not a.scalar_stages:
        parser.error("--inspect-relaxation requires --scalar-stages")
    if a.scalar_stages and (a.maximal_dat != "spatial" or a.compare_dat or a.compare_selection or a.compare_pivots or a.profile_frame):
        parser.error("--scalar-stages requires a dedicated spatial hold replay")
    if a.compare_dat and (a.maximal_dat != "spatial" or a.compare_selection or a.compare_pivots or a.profile_frame):
        parser.error("--compare-dat requires a dedicated spatial DAT replay")
    if a.spatial_library and a.maximal_dat != "spatial":
        parser.error("--spatial-library requires spatial DAT")
    if a.compare_selection and (a.compare_pivots or a.profile_frame or a.maximal_dat!="spatial"):
        parser.error("--compare-selection requires spatial DAT and a separate diagnostic run")
    if a.compare_pivots and (a.maximal_dat != "spatial" or a.profile_frame):
        parser.error("--compare-pivots requires the spatial branch without Nsight")
    if a.maximal_dat and (not a.hold_checkpoint or a.intervention != "replay"):
        parser.error("--maximal-dat requires replay and a common --hold-checkpoint")
    if a.opening_um and a.intervention != "fixed-gripper":
        parser.error("--opening-um requires fixed-gripper")
    if a.load_probe and not a.intervention.startswith("fixed-"):
        parser.error("--load-probe requires a fixed fixture")
    if a.intervention.startswith("fixed-") and not (a.adapter and a.adapter.is_file()):
        parser.error(
            "The fixture intervention requires --adapter with its generalized-coordinate library"
        )
    options=dict(legacy_minimal=a.legacy_minimal,material=a.material,intervention=a.intervention,adapter=a.adapter,
                 load_probe=a.load_probe,opening_um=a.opening_um,checkpoint=a.hold_checkpoint,
                 resident=False if a.reference_pcg else None,maximal_dat=a.maximal_dat,
                 profile_frame=a.profile_frame,compare_pivots=a.compare_pivots,compare_selection=a.compare_selection,
                 spatial_library=a.spatial_library,compare_dat=a.compare_dat,scalar_stages=a.scalar_stages,
                 inspect_relaxation=a.inspect_relaxation,different_basis=a.different_basis)
    if a.compare_frames:
        compare_frames(a.output,a.compare_frames,options,a.compare_worlds)
    else:
        run(output=a.output,**options)
