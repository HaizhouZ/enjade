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
    if args.g1_primitive_motion and not g1:
        raise ValueError("--g1-primitive-motion requires the G1 scene")
    if not g1 and (args.inner_rtol is not None or args.outer_speed is not None):
        raise ValueError("Adaptive impact timing is configured for the G1 scene")
    options = SolverSettings(inner=args.inner, inner_rtol=args.inner_rtol, outer_speed=args.outer_speed,
                                linesearch=not args.impact_no_linesearch, affine_bodies=True,
                                linesearch_method=args.linesearch_method, joint_dat=g1 or wuji, comparison=SolverComparison(
                                    global_ccd=args.global_ccd,
                                    analytic_motion_bounds=args.g1_primitive_motion,
                                    hybrid_joint_solver=args.g1_joint_solver, analytic_scalar_final=args.g1_scalar_final),
                                dat_max_passes=args.g1_passes, coarse_modes=args.coarse_modes,
                                hybrid_dat_coordinates="unit" if g1 else None, record_dat_stats=g1)
    worlds = 1 if args.worlds is None else args.worlds
    if worlds < 1:
        raise ValueError("worlds must be positive")
    sim = Simulation(model, num_envs=worlds,
                        batch_execution="concurrent", cfg=SimulationCfg(dt=dt, sweeps=args.outer, gravity=(0, 0, -9.81), solver=options), cache_capacity=4096 if g1 else 32768 if (wuji or mesh_ball) else 262144, )
    files = [args.production_impact, artifact_directory() / "manifest.json",
             artifact_directory("pcg_artifacts") / "manifest.json"]
    if wuji:
        files.append(commands)
        model.save(out / "servo.npz")
    info = dict(freeze_friction_limit=model.contact.freeze_friction_limit, contact_form=model.contact.normal_form, worlds=worlds, execution="concurrent", scene=args.scene, frames=frames, dt=dt, outer=args.outer, settings=asdict(options),
                hashes={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / "run.json").write_text(json.dumps(info, indent=2))
    world = sim.worlds[0]
    np.savez(out / "initial.npz", q=world.positions(), v=world.velocities())
    run = sim.capture_run(controller=controller, record=frames)
    from cuda.bindings import runtime as cu

    def checked(result):
        if int(result[0]):
            raise RuntimeError(result)
        return result[1] if len(result) > 1 else None

    stream = gpu.current_stream().cuda_stream
    begin, end = (checked(cu.cudaEventCreate()) for _ in range(2))
    if args.profile_impact:
        checked(cu.cudaProfilerStart())
    checked(cu.cudaEventRecord(begin, stream))
    run.launch(frames)
    checked(cu.cudaEventRecord(end, stream))
    status = run.result()
    if args.profile_impact:
        checked(cu.cudaProfilerStop())
    elapsed = checked(cu.cudaEventElapsedTime(begin, end))
    for event in (begin, end):
        checked(cu.cudaEventDestroy(event))
    timing = dict(gpu_ms=elapsed, world_steps_s=worlds * frames * 1000 / elapsed)
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(timing)
    (out / "status.json").write_text(json.dumps(status, indent=2))
    if g1:
        (out / "execution.json").write_text(json.dumps(sim.execution_report(), indent=2))
    if status["error"] or status["completed"] != frames:
        for index, rec in enumerate(run.records):
            end = status["completed"] + 1
            np.savez(out / f"partial-{index}.npz", q=rec.positions.numpy()[:end], pose=rec.poses.numpy()[:end])
        raise RuntimeError(status)
    assert len(run.records) == worlds
    for index, rec in enumerate(run.records):
        q, pose = rec.positions.numpy(), rec.poses.numpy()
        name = f"trajectory-{index}.npz" if index else "trajectory.npz"
        np.savez(out / name, q=q, pose=pose)
        assert np.isfinite(q).all() and np.isfinite(pose).all()
    if mesh_ball:
        np.save(out / "body-contacts.npy", run.records[0].body_contacts.numpy())
    if g1:
        (out / "dat.json").write_text(json.dumps(sim.dat_report(0)))
    print(args.scene, status, q.shape, pose.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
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
    parser.add_argument("--g1-passes", type=int, default=8)
    parser.add_argument("--g1-joint-solver", choices=("maximal_jacobi",), default="maximal_jacobi")
    parser.add_argument("--impact-no-linesearch", action="store_true", help="Match the G1 no-line-search reference")
    parser.add_argument("--production-impact", required=True, type=Path, help="Frozen model for public ABD impact replay")
    args = parser.parse_args()
    production_impact(args)
