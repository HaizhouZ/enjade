"""Replay the 314/kp4 central grasp with maximal-coordinate PCG and hybrid DAT."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from cuda.bindings import runtime as cudart

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "build/checks"
BASELINE = CHECKS / "center-hold-creep/baseline"
SOURCE = (
    ROOT / "results/contact-checks/production-update-001/franka-grip-strength-314/kp4"
)
HOLD, END = 257, 1457
sys.path[:0] = [
    str(ROOT / "src"),
]
from vertex_lab.common import runtime as gpu
from vertex_lab.model.scene import Model
from vertex_lab.model.trajectory import RecordedJointTrajectory
from vertex_lab.solver.runtime import Simulation, SolverSettings


def checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA event timing failed: {result[0]}")
    return result[1] if len(result) > 1 else None


def run(output, hybrid_end=END, hold_coarse64=False):
    output.mkdir(parents=True, exist_ok=False)
    model = Model.load(SOURCE / "model.npz")
    meta = json.loads((SOURCE / "run.json").read_text())
    dt = meta["dt"]
    initial_target = np.load(SOURCE / "motion.npz")["joint_targets"][:1]
    cache = BASELINE / "commands.npy"
    commands = np.load(cache)
    assert commands.shape == (END, len(model.joints))
    assert not np.ptp(commands[HOLD:, 7:], axis=0).any()
    target = np.vstack((initial_target, commands)).astype(np.float32)
    controller = RecordedJointTrajectory(target, gravity_compensation=True)
    settings = SolverSettings(
        inner=10,
        linesearch=True,
        joint_dat=True,
        point_dat=True,
        dat_max_passes=8,
        affine_bodies=True,
        pd_cloth=False, hybrid_dat_coordinates="unit", record_dat_stats=True, cloth_only_fb_offset=True,
        coarse_modes=64 if hold_coarse64 else 0,
    )
    sys.path.insert(0, str(Path(__file__).with_name("maximal_scalar")))
    from vertex_lab.aot.dispatch import artifact_directory
    artifacts = artifact_directory("hybrid_dat")
    sim = Simulation([model], dt=dt, sweeps=5, solver_options=settings)
    world = sim.worlds[0]
    world.set_kinematics(np.load(SOURCE / "initial-positions.npy"), world.velocities())
    from evidence import ExperimentRecord
    if hold_coarse64:
        sim.set_coarse_correction(False)
    files = [__file__, SOURCE/"model.npz", SOURCE/"motion.npz", SOURCE/"initial-positions.npy",
             SOURCE/"state-controller.json", SOURCE/"initial-crease.json", cache,
             *sorted(artifacts.glob("*.so"))]
    if hold_coarse64:
        files.extend([ROOT/"src/vertex_lab/solver/galerkin_step.py", artifact_directory("pcg_artifacts")/"galerkin.so"])
    with ExperimentRecord(output, inputs=files) as record:
        stage = "hold" if hybrid_end == END else "lift"
        record.case(f"314_kp4_center_{stage}_hybrid_mm", sim, SOURCE/"model.npz")
        device = sim.capture_run(controller=controller, record=hybrid_end)
        device.launch(HOLD)
        hold_ms = None
        if hybrid_end > HOLD:
            assert device.result()["completed"] == HOLD and not device.result()["error"]
            if hold_coarse64:
                sim.set_coarse_correction(True)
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
        dat_metadata = sim.dat_report()
        certificate = dat_metadata["intermediate_certificate"]
        misses, raw, eliminated = (certificate[k] for k in ("misses", "original", "eliminated"))
        native_scalar_calls = dat_metadata["scalar"][3]
        np.savez_compressed(output/f"{stage}.npz",q=q,pose=pose,loads=loads,patch=patch)
        report = dict(status=status,controller="314/kp4 recorded central-grasp position targets",
                      dt=dt, outer=5,inner=10, material="hessian", start_checkpoint=False,
                      pcg="native ABD", body_dofs=world.body_dofs, coarse_modes=settings.coarse_modes,
                      fb_zero_mm=dict(cloth=0.5,rigid=0),initial_crease_mm=22,
                      dat="maximal Scalar plus point DAT, final spatial dual priced in mm",
                      **dat_metadata, patch=patch, native_scalar_calls=native_scalar_calls,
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
        assert completed == hybrid_end and not status["error"], status
        assert misses + raw + eliminated == 4 * completed and native_scalar_calls == completed + misses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=["hessian"])
    parser.add_argument("intervention", choices=["replay"])
    parser.add_argument("output", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--hybrid-mm-lift", action="store_true", help="Stop at the end of lift")
    stage.add_argument("--hybrid-mm-hold", action="store_true", help="Continue through a ten-second hold (default)")
    parser.add_argument("--hold-coarse64", action="store_true", help="Enable the 64-mode cloth correction during hold")
    args = parser.parse_args()
    if args.hold_coarse64 and args.hybrid_mm_lift:
        parser.error("--hold-coarse64 requires the hold stage")
    run(args.output, HOLD if args.hybrid_mm_lift else END, args.hold_coarse64)
