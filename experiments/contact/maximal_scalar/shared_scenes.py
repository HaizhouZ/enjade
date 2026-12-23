"""Replay a saved G1, Wuji, mesh-ball or sandwich model with the production solver."""
import argparse
import json
from pathlib import Path
import numpy as np
from enjade.common import runtime as gpu
from enjade.model.scene import Model, CONTACT_FORMS
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings, SolverComparison


def production_impact(args):
    """Exercise the public ABD solver without any archived DAT bindings."""
    from dataclasses import asdict
    import hashlib
    from enjade.aot.dispatch import artifact_directory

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
    if args.g1_hz is not None:
        dt = 1 / args.g1_hz
    if wuji:
        from enjade.model.trajectory import RecordedJointTrajectory
        assert (len(model.bodies), len(model.joints), model.soft_vertex_count) == (21, 21, 158)
        commands = args.production_impact.with_name("trajectory.npz")
        with np.load(commands) as data:
            targets, dt = data["cmd"], float(data["dt"])
        assert targets.shape == (491, 21) and np.isclose(dt, .005)
        frames = len(targets) - 1
        # The stored model predates application of the stiff-64 drive gains.
        for i, joint in enumerate(model.joints):
            joint.kp = (2. if i else 18000.) * 64
            joint.kd = (.012 if i else 120.) * 24
        controller = RecordedJointTrajectory(targets)
    else:
        expected = {"g1": (30, 29), "mesh-ball": (1, 0)}.get(args.scene, (2, 0))
        assert (len(model.bodies), len(model.joints)) == expected
        if mesh_ball:
            assert len(model.data.tet_indices) and not model.analytic_collision
    if (args.g1_window != "same" or args.check_replicas) and not g1:
        raise ValueError("Window and replica checks require G1")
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
        options = SolverSettings(inner=args.inner, dat_max_passes=args.g1_passes)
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
            hybrid_dat_coordinates="unit" if g1 else None, record_dat_stats=g1,
        )
    worlds = 1 if args.worlds is None else args.worlds
    if worlds < 1:
        raise ValueError("worlds must be positive")
    cache = 4096 if g1 else 32768 if (wuji or mesh_ball) else 262144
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
    if g1:
        info["self_contact"] = model.contact.self_contact
    if args.g1_rigid6:
        info.update(kp=20., kd=1., target=0.,
                    cache_capacity=sim.cache_capacity)
    if g1:
        pcg = sim._solvers[0].pcg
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
    for index, rec in enumerate(run.records):
        q, pose = rec.positions.numpy(), rec.poses.numpy()
        if not np.isfinite(q).all() or not np.isfinite(pose).all():
            raise RuntimeError(f"World {index} has nonfinite trajectory data")
        if args.check_replicas:
            if reference is not None:
                if not np.array_equal(q, reference[0]) or not np.array_equal(pose, reference[1]):
                    raise RuntimeError(f"World {index} diverged from the first trajectory")
                continue
            reference = q, pose
        name = f"trajectory-{index}.npz" if index else "trajectory.npz"
        np.savez(out / name, q=q, pose=pose)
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
                        help="Check every G1 position and pose against world zero and save one copy")
    parser.add_argument("--g1-passes", type=int, default=8)
    parser.add_argument("--g1-joint-solver", choices=("maximal_jacobi",), default="maximal_jacobi")
    parser.add_argument("--impact-no-linesearch", action="store_true", help="Match the G1 no-line-search reference")
    parser.add_argument("--production-impact", required=True, type=Path, help="Frozen model for public ABD impact replay")
    parser.add_argument("--g1-rigid6", action="store_true",
                        help="Fixed-budget G1 rigid self-contact window, 24 steps at 240 Hz")
    parser.add_argument("--g1-steps", type=int, help="Frames in an ABD same-window G1 replay")
    parser.add_argument("--g1-hz", type=int, help="Physics frequency for an ABD same-window G1 replay")
    args = parser.parse_args()
    if args.g1_steps is not None or args.g1_hz is not None:
        if args.scene != "g1" or args.g1_window != "same" or args.g1_rigid6:
            parser.error("--g1-steps and --g1-hz require the ABD G1 same window")
        if any(x is not None and x < 1 for x in (args.g1_steps, args.g1_hz)):
            parser.error("G1 frame count and frequency must be positive")
    production_impact(args)
