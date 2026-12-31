"""Replay a saved G1, Wuji, mesh-ball or sandwich model with the production solver."""
import argparse
import json
from pathlib import Path
import numpy as np
from enjade.backend import runtime as gpu
from enjade.api.model import Model, CONTACT_FORMS
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings, SolverComparison


def wuji_squeeze(model, depth_mm, *, distal_only=False):
    """Drive the prepared UniLab hand through approach, squeeze, lift and release."""
    frames = np.arange(491)
    cmd = np.tile([joint.target for joint in model.joints], (len(frames), 1))
    names = {"lift"} | {f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)}
    if set(model.joint_names) != names:
        raise ValueError("The squeeze probe needs the named Wuji hand and lift joint")
    depth = depth_mm / 1000
    for i, name in enumerate(model.joint_names):
        if name == "lift":
            cmd[:, i] += np.interp(frames, [0, 80, 210, 285, 340, 420, 490],
                                   [0, -depth, -depth, .055, .055, 0, 0])
        if not distal_only and name.endswith("joint1"):
            curl = .60 if "finger1_" in name else .20
            cmd[:, i] += curl * np.interp(frames, [0, 45, 150, 340, 450], [0, 0, 1, 1, 0])
        if name.endswith(("joint3", "joint4")):
            cmd[:, i] += .55 * np.interp(frames, [0, 60, 170, 355, 445], [0, 0, 1, 1, 0])
    return cmd


def wuji_metrics(q, cells, mass):
    """Track the signed volume ratio, including transient or recovered inversions."""
    ball = q[:, :158].astype(np.float64)
    vertices = ball[:, cells]
    volumes = np.linalg.det(vertices[:, :, 1:] - vertices[:, :, :1])
    ratio = volumes / volumes[0]
    center = ball.mean(axis=1)
    xy = np.average(ball[:, :, :2], axis=1, weights=mass)
    drift = np.linalg.norm(xy - xy[0], axis=1)
    return dict(min_volume_ratio=float(ratio.min()), inverted_frames=int((ratio <= 0).any(axis=1).sum()),
                max_horizontal_com_mm=float(drift.max() * 1000),
                min_z=float(ball[:, :, 2].min()), peak_center_z=float(center[:, 2].max()),
                hold_center_z=float(center[290:331, 2].mean()),
                stalled_steps=int((np.diff(ball, axis=0) == 0).all(axis=(1, 2)).sum()))


def audit_wuji(sim, run, frames, out):
    """Replay outside the timed window and count force-bearing hand/ball pairs."""
    from enjade.core.fields.spec import Field

    run.reset()
    contacts = []
    trace = []
    block = sim.execution.solvers[0].final_accept.__self__.joint_acceptance
    nq = block.row_shape[1]
    ns = block.soft_count
    surface = np.zeros(ns, dtype=bool)
    triangles = sim.worlds[0].model.collision_surfaces()[0]
    vertices = gpu.host_array(triangles, np.int32).reshape(-1)
    surface[vertices[(vertices >= 0) & (vertices < ns)]] = True
    headers = block.candidates.I
    base = int(headers[0, Field.dat_candidates].item())
    previous = sim.worlds[0].positions()[:ns] * 1000
    for _ in range(frames):
        result = run.launch(1).result()
        if result["error"]:
            raise RuntimeError(result)
        snapshot = sim.worlds[0].contact_snapshot(forces_only=True)
        ids = snapshot["ids"]
        active = np.linalg.norm(snapshot["lam"], axis=1) > 1e-7
        hand = (ids >= ns).any(axis=1)
        ball = ((ids >= 0) & (ids < ns)).any(axis=1)
        plane = snapshot["keys"][:, 0] < 0
        rows = sim.dat_report(0)["final_rows"]
        contacts.append((int((active & hand & ball).sum()), rows))
        # Only inspect live prefixes after the timed run. Each row has two
        # variable slots, with soft point IDs following the moving bodies.
        owners = block.SoftId[0, :rows].numpy() if rows else np.empty((0, 2), int)
        count = int(headers[0, Field.candidate_count].item())
        pairs = (headers[0, base:base + 5 * count].numpy().reshape(-1, 5)
                 if count else np.empty((0, 5), int))
        # Canonicalize face order and both edge orientations independently.
        soft = pairs[((pairs[:, 1:] >= 0) & (pairs[:, 1:] < ns)).all(axis=1)]
        if not surface[soft[:, 1:]].all():
            raise RuntimeError("Interior ball vertex in DAT surface query")
        if (np.diff(np.sort(soft[:, 1:], axis=1), axis=1) == 0).any():
            raise RuntimeError("Adjacent ball features in DAT surface query")
        if len(soft) and not sim.worlds[0].model.contact.soft_self_contact:
            raise RuntimeError("Ball self-contact excluded but DAT candidates remain")
        vt = soft[soft[:, 0] == 0, 1:].copy()
        vt[:, 1:] = np.sort(vt[:, 1:], axis=1)
        edges = soft[soft[:, 0] != 0, 1:].reshape(-1, 2, 2)
        edges = np.sort(edges, axis=2)
        ee = np.sort(edges[:, :, 0] * ns + edges[:, :, 1], axis=1)
        unique = len(np.unique(vt, axis=0)) + len(np.unique(ee, axis=0))
        points = sim.worlds[0].positions()[:ns] * 1000
        motion = block.search_data.search_motion[0, :ns].numpy() * 1000
        movement = np.linalg.norm(points - previous, axis=1)
        previous = points
        trace.append((
            len(contacts), *points.mean(axis=0), *np.ptp(points, axis=0),
            int(block.search_data.State[0, 2].item()), count,
            len(soft),
            (active & hand & ball).sum(), (active & ball & ~hand & ~plane).sum(),
            (active & hand & ~ball & ~plane).sum(), (active & plane).sum(),
            rows, *np.bincount((owners >= nq).sum(axis=1), minlength=3),
            len(vt), len(ee), len(soft) - unique,
            motion.max(), np.median(motion), movement.max(), np.median(movement),
        ))
    np.savetxt(out / "wuji_trace.csv", trace, delimiter=",", fmt="%.8g", comments="",
               header="frame,x_mm,y_mm,z_mm,dx_mm,dy_mm,dz_mm,search_rows,candidates,"
                      "ball_candidates,hand_ball,ball_self,hand_self,plane,lp_rows,"
                      "body_rows,mixed_rows,point_rows,ball_vt,ball_ee,duplicate_pairs,"
                      "search_max_mm,search_median_mm,step_max_mm,step_median_mm")
    np.savetxt(out / "contact_rows.csv", contacts, delimiter=",", fmt="%d",
               header="hand_ball_contacts,final_lp_rows", comments="")


def production_impact(args):
    """Exercise the public ABD solver without any archived DAT bindings."""
    from dataclasses import asdict
    import hashlib
    from enjade.backend.aot.dispatch import artifact_directory

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = Model.load(args.production_impact)
    if args.contact_form:
        model.contact.normal_form = args.contact_form
    if args.freeze_friction_limit:
        model.contact.freeze_friction_limit = args.freeze_friction_limit
    if args.global_ccd and args.scene != "sandwich":
        raise ValueError("This ACCD comparison requires the sandwich mesh scene")
    g1 = args.scene == "g1"
    wuji = args.scene == "wuji"
    mesh_ball = args.scene == "mesh-ball"
    controller = None
    frames, dt = {"g1": (100, 0.02), "mesh-ball": (200, 0.005)}.get(args.scene, (200, 0.01))
    if args.g1_steps is not None:
        frames = args.g1_steps
    # Known precision limitation: 240 Hz free drop at 5 x 80 can rebound
    # and report DAT 32. Keep failures visible (docs/sphinx/known_issues.rst).
    if args.g1_hz is not None:
        dt = 1 / args.g1_hz
    if wuji:
        from enjade.execution.trajectory import RecordedJointTrajectory
        assert (len(model.bodies), len(model.joints), model.soft_vertex_count) == (21, 21, 158)
        if args.wuji_squeeze_mm is None:
            commands = args.production_impact.with_name("trajectory.npz")
            with np.load(commands) as data:
                targets, dt = data["cmd"], float(data["dt"])
            # The archived trajectory places the lift at index zero.
            for i, joint in enumerate(model.joints):
                joint.kp = (2. if i else 18000.) * 64
                joint.kd = (.012 if i else 120.) * 24
        else:
            # Keep the prepared model's named drives, including its original gains.
            dt = .005
            targets = wuji_squeeze(model, args.wuji_squeeze_mm, distal_only=args.wuji_distal_only)
            if args.wuji_hold:
                targets[:] = targets[0].copy()
            if args.wuji_lift_only:
                for i, name in enumerate(model.joint_names):
                    if name != "lift":
                        targets[:, i] = targets[0, i]
            commands = out / "commands.npz"
            np.savez(commands, cmd=targets, dt=dt)
        assert targets.shape == (491, 21) and np.isclose(dt, .005)
        frames = len(targets) - 1
        controller = RecordedJointTrajectory(targets)
    else:
        expected = {"g1": (30, 29), "mesh-ball": (1, 0)}.get(args.scene, (2, 0))
        assert (len(model.bodies), len(model.joints)) == expected
        if mesh_ball:
            assert len(model.data.tet_indices) and not model.analytic_collision
    if args.g1_window != "same" and not g1:
        raise ValueError("Window selection requires G1")
    if args.check_replicas and not (g1 or wuji):
        raise ValueError("Replica checks require G1 or Wuji")
    if args.g1_primitive_motion and not g1:
        raise ValueError("--g1-primitive-motion requires the G1 scene")
    if not g1 and (args.inner_rtol is not None or args.outer_speed is not None):
        raise ValueError("Adaptive impact timing is configured for the G1 scene")
    if args.g1_rigid6:
        if (not g1 or args.g1_window != "same" or args.g1_primitive_motion or args.g1_scalar_final
                or args.inner_rtol is not None or args.outer_speed is not None
                or args.coarse_modes or not args.impact_no_linesearch):
            raise ValueError("Rigid 6D requires the fixed-budget G1 same window without line search")
        frames, dt = 24, 1 / 240
        options = SolverSettings(inner=args.inner, dat_max_passes=args.g1_passes, linesearch=False)
        for joint in model.joints:
            joint.kp, joint.kd, joint.target = 20., 1., 0.
    else:
        options = SolverSettings(
            inner=args.inner, inner_rtol=args.inner_rtol, outer_speed=args.outer_speed,
            linesearch=not args.impact_no_linesearch, affine_bodies=True,
            linesearch_method=args.linesearch_method, joint_dat=g1 or wuji,
            comparison=SolverComparison(
                global_ccd=args.global_ccd, analytic_motion_bounds=args.g1_primitive_motion,
                hybrid_joint_solver=args.g1_joint_solver, analytic_scalar_final=args.g1_scalar_final,
            ),
            dat_max_passes=args.g1_passes, coarse_modes=args.coarse_modes,
            point_dat=args.wuji_hybrid,
            hybrid_dat_coordinates="unit" if g1 or args.wuji_hybrid else None,
            record_dat_stats=g1 or args.wuji_hybrid,
        )
    worlds = 1 if args.worlds is None else args.worlds
    if worlds < 1:
        raise ValueError("worlds must be positive")
    cache = 4096 if g1 else 32768 if (wuji or mesh_ball) else 262144
    if wuji:
        cache = args.wuji_cache_capacity
    sim = Simulation(
        model, num_envs=worlds, batch_execution="concurrent",
        cfg=SimulationCfg(dt=dt, sweeps=args.outer, gravity=(0, 0, -9.81), solver=options),
        cache_capacity=0 if args.g1_rigid6 else cache,
    )
    files = [args.production_impact, artifact_directory() / "manifest.json",
             artifact_directory("pcg_artifacts") / "manifest.json"]
    if wuji:
        files.append(commands)
        model.save(out / "servo.npz")
    info = dict(joint_io=args.joint_io, freeze_friction_limit=model.contact.freeze_friction_limit, contact_form=model.contact.normal_form, worlds=worlds, execution="concurrent", scene=args.scene, frames=frames, dt=dt, outer=args.outer, settings=asdict(options),
                hashes={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if wuji:
        info["cache_capacity"] = sim.cache_capacity
    if args.wuji_squeeze_mm is not None:
        info.update(squeeze_mm=args.wuji_squeeze_mm, distal_only=args.wuji_distal_only,
                    hold=args.wuji_hold, lift_only=args.wuji_lift_only,
                    audit=args.wuji_audit)
    if g1:
        info["self_contact"] = model.contact.self_contact
    if args.g1_rigid6:
        info.update(kp=20., kd=1., target=0.,
                    cache_capacity=sim.cache_capacity)
    if g1:
        pcg = sim.execution.solvers[0].pcg
        info["pcg"] = dict(blocks=pcg.blocks, cache=pcg.cache_blocks,
                           packed=pcg._packed_cache, static_work=pcg.assembly.static_work,
                           support_bound=pcg.assembly.support_bound)
    (out / "run.json").write_text(json.dumps(info, indent=2))
    world = sim.worlds[0]
    np.savez(out / "initial.npz", q=world.positions(), v=world.velocities())
    run = sim.capture_run(controller=controller, record=frames,
                          joint_io="position" if args.joint_io else None)
    if args.g1_window in ("reset", "phase"):
        from g1_reset import measure_resets

        return measure_resets(sim, run, frames, out, phase=args.g1_window == "phase")
    from cuda.bindings import runtime as cu

    def checked(result):
        if int(result[0]):
            raise RuntimeError(result)
        return result[1] if len(result) > 1 else None

    stream = gpu.current_stream().cuda_stream
    mixed = args.g1_window == "mixed"
    stagger = args.g1_window == "stagger"
    measured = 37 if mixed else frames
    if (mixed or stagger) and not run.independent:
        raise ValueError("Independent GPU clocks are required for unequal requests")
    events = [checked(cu.cudaEventCreate()) for _ in range(measured + 1 if mixed else 2)]
    try:
        if args.profile_impact:
            checked(cu.cudaProfilerStart())
        if mixed:
            offsets = np.random.default_rng(724).permutation(np.arange(worlds) % 64)
            run.launch(offsets)
        checked(cu.cudaEventRecord(events[0], stream))
        if mixed:
            for mark in events[1:]:
                run.launch(1)
                checked(cu.cudaEventRecord(mark, stream))
            run.launch(frames - measured - offsets)
        else:
            if stagger:
                offsets = (29 * np.arange(worlds)) % 83
                run.launch(offsets)
                run.launch(frames - offsets)
            else:
                run.launch(frames)
            checked(cu.cudaEventRecord(events[-1], stream))
        status = run.result()
        if args.profile_impact:
            checked(cu.cudaProfilerStop())
        elapsed = checked(cu.cudaEventElapsedTime(events[0], events[-1]))
        timing = dict(gpu_ms=elapsed, world_steps_s=worlds * measured * 1000 / elapsed)
        if mixed:
            timing["step_ms"] = [checked(cu.cudaEventElapsedTime(a, b)) for a, b in zip(events, events[1:])]
            timing["p95_ms"] = float(np.percentile(timing["step_ms"], 95))
        if mixed or stagger:
            timing.update(window=args.g1_window, offsets=offsets.tolist(), measured=measured)
    finally:
        for event in events:
            checked(cu.cudaEventDestroy(event))
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print({k: v for k, v in timing.items() if k not in ("step_ms", "offsets")})
    (out / "status.json").write_text(json.dumps(status, indent=2))
    if g1:
        (out / "execution.json").write_text(json.dumps(sim.execution_report(), indent=2))
    if status["error"] or status["completed"] != frames:
        for index, rec in enumerate(run.records):
            end = status["completed"] + 1
            np.savez(out / f"partial-{index}.npz", q=rec.positions[:end].numpy(), pose=rec.poses[:end].numpy())
        raise RuntimeError(status)
    if len(run.records) != worlds:
        raise RuntimeError(f"Expected {worlds} world records, got {len(run.records)}")
    if args.joint_io:
        io = run.joint_io
        if io is None:
            raise RuntimeError("Requested hybrid joint buffers were not captured")
        for i, w in enumerate(sim.worlds):
            state = w.joint_state.numpy()
            np.testing.assert_array_equal(io.qpos[i].numpy(), state[:, 0])
            np.testing.assert_array_equal(io.qvel[i].numpy(), state[:, 2])
            np.testing.assert_array_equal(io.action[i].numpy(), w.joint_control.numpy()[:, 0])
        (out / "joint_io.json").write_text(json.dumps(dict(mode="position", shape=io.action.shape)))
    reference = None
    diagnostics = []
    if wuji and args.wuji_squeeze_mm is not None:
        with np.load(args.production_impact) as data:
            cells = data["tet_indices"]
            ball_mass = data["particle_mass"][:model.soft_vertex_count]
    for index, rec in enumerate(run.records):
        q, pose = rec.positions.numpy(), rec.poses.numpy()
        if not np.isfinite(q).all() or not np.isfinite(pose).all():
            raise RuntimeError(f"World {index} has nonfinite trajectory data")
        if wuji and args.wuji_squeeze_mm is not None:
            diagnostics.append(wuji_metrics(q, cells, ball_mass))
        if args.check_replicas:
            if reference is not None:
                if not np.array_equal(q, reference[0]) or not np.array_equal(pose, reference[1]):
                    raise RuntimeError(f"World {index} diverged from the first trajectory")
                continue
            reference = q, pose
        name = f"trajectory-{index}.npz" if index else "trajectory.npz"
        np.savez(out / name, q=q, pose=pose)
    if diagnostics:
        (out / "wuji.json").write_text(json.dumps(diagnostics, indent=2))
        if args.wuji_audit:
            audit_wuji(sim, run, frames, out)
        if any(item["min_z"] < -8e-7 for item in diagnostics):
            raise RuntimeError("Wuji ball penetrated the ground, see wuji.json")
        if args.wuji_hold and any(item["max_horizontal_com_mm"] > 0.1 for item in diagnostics):
            raise RuntimeError("Wuji resting ball drift exceeded 0.1 mm, see wuji.json")
    if mesh_ball:
        np.save(out / "body-contacts.npy", run.records[0].body_contacts.numpy())
    if g1:
        bounds = pcg.assembly.bounds.numpy() // 3
        rows = pcg.assembly.rows.numpy()
        counts = rows[1:4*pcg.nodes:4] - rows[:4*pcg.nodes:4]
        info["pcg"]["last_partition_entries"] = [
            int(counts[a:b].sum()) for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        (out / "run.json").write_text(json.dumps(info, indent=2))
    if g1 and not args.g1_rigid6:
        (out / "dat.json").write_text(json.dumps(sim.dat_report(0)))
    print(args.scene, status["completed"], "completed frames", q.shape, pose.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--joint-io", action="store_true", help="Enable hybrid joint buffers on articulated cases")
    parser.add_argument("--inner", type=int, default=10, help="PCG iterations per dynamics correction")
    parser.add_argument("--inner-rtol", type=float, help="G1 RF-PCG relative residual tolerance")
    parser.add_argument("--outer-speed", type=float, help="G1 affine correction speed tolerance")
    parser.add_argument("--outer", type=int, default=20)
    parser.add_argument("--contact-form", choices=CONTACT_FORMS)
    parser.add_argument("--global-ccd", action="store_true", help="Replace sandwich DAT with ACCD")
    parser.add_argument("--linesearch-method", choices=("endpoint", "integral"), default="endpoint")
    parser.add_argument("--freeze-friction-limit", nargs="?", const="both",
                        choices=("assembly", "recovery", "both", "neither"),
                        help="Use the incoming normal load at these stages (default for new models: assembly)")
    parser.add_argument("scene", choices=["g1", "sandwich", "wuji", "mesh-ball"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile-impact", action="store_true", help="Bracket the production graph replay for Nsight Systems")
    parser.add_argument("--worlds", type=int, help="Measure concurrent whole-frame sandwich throughput")
    parser.add_argument("--coarse-modes", type=int, default=0, help="Cloth Galerkin modes for production impact")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--g1-scalar-final", action="store_true")
    geometry.add_argument("--g1-primitive-motion", action="store_true",
                          help="Use whole sphere/capsule bounds for final G1 motion constraints")
    parser.add_argument("--g1-window", choices=("same", "mixed", "stagger", "reset", "phase"), default="same")
    parser.add_argument("--check-replicas", action="store_true",
                        help="Check every G1 or Wuji position and pose against world zero and save one copy")
    parser.add_argument("--wuji-cache-capacity", type=int, default=32768,
                        help="Wuji search cache rows per world (recorded with the run)")
    parser.add_argument("--wuji-squeeze-mm", type=float,
                        help="Use the named hand drives with the given approach depth (0 to 30 mm)")
    parser.add_argument("--wuji-distal-only", action="store_true",
                        help="Keep proximal drives at rest during the squeeze for sustained ball loading")
    parser.add_argument("--wuji-audit", action="store_true", help="Replay Wuji for per-step force and LP counts")
    parser.add_argument("--wuji-hybrid", action="store_true", help="Use the coupled final LP for Wuji")
    parser.add_argument("--g1-passes", type=int, default=8)
    parser.add_argument("--g1-joint-solver", choices=("maximal_jacobi",), default="maximal_jacobi")
    parser.add_argument("--impact-no-linesearch", action="store_true", help="Match the G1 no-line-search reference")
    parser.add_argument("--production-impact", required=True, type=Path, help="Frozen model for public ABD impact replay")
    parser.add_argument("--g1-rigid6", action="store_true",
                        help="Fixed-budget G1 rigid self-contact window, 24 steps at 240 Hz")
    parser.add_argument("--g1-steps", type=int, help="Frames in an ABD same-window G1 replay")
    parser.add_argument("--g1-hz", type=int, help="Physics frequency for an ABD same-window G1 replay")
    parser.add_argument("--wuji-hold", action="store_true", help="Hold every joint at its initial target for a passive ball test")
    parser.add_argument("--wuji-lift-only", action="store_true",
                        help="Move the vertical slide with all finger targets fixed")
    args = parser.parse_args()
    if args.wuji_lift_only and (args.wuji_squeeze_mm is None or args.wuji_distal_only):
        parser.error("--wuji-lift-only needs --wuji-squeeze-mm without --wuji-distal-only")
    if args.wuji_hold:
        if args.wuji_squeeze_mm is not None or args.wuji_distal_only:
            parser.error("--wuji-hold cannot be combined with squeeze controls")
        args.wuji_squeeze_mm = 0
    if args.wuji_distal_only and args.wuji_squeeze_mm is None:
        parser.error("--wuji-distal-only requires --wuji-squeeze-mm")
    if args.wuji_audit and (not args.wuji_hybrid or args.wuji_squeeze_mm is None):
        parser.error("Wuji audit requires --wuji-hybrid and --wuji-squeeze-mm")
    if args.scene != "wuji" and (args.wuji_hybrid or args.wuji_squeeze_mm is not None):
        parser.error("Wuji options require the wuji scene")
    if args.wuji_squeeze_mm is not None and not 0 <= args.wuji_squeeze_mm <= 30:
        parser.error("Wuji squeeze depth must be between 0 and 30 mm")
    if args.g1_steps is not None or args.g1_hz is not None:
        if args.scene != "g1" or args.g1_window != "same" or args.g1_rigid6:
            parser.error("--g1-steps and --g1-hz require the ABD G1 same window")
        if any(x is not None and x < 1 for x in (args.g1_steps, args.g1_hz)):
            parser.error("G1 frame count and frequency must be positive")
    production_impact(args)
