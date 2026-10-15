"""Full device-owned scenarios; Nsight graph totals and separate node attribution.

Run graph and node profiling separately. This driver loads fixed scene inputs;
recorded positions are never used to advance the physical simulation.
"""

# ruff: noqa: E402
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"), str(ROOT / "tests/motosim")]
import numpy as np
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.aot.library import NativeKernel
from vertex_lab.common import runtime as gpu
from vertex_lab.model.control import JointTrajectory, RecordedJointTrajectory
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.common.packing import snapshot_storages


def load_case(name, franka_input=None):
    if name == "franka_2fold":
        source = franka_input or ROOT / "results/franka-double-fold/run1"
        model = Model.load(source / "model.npz")
        with np.load(source / "motion.npz", allow_pickle=False) as data:
            targets = data["joint_targets"].copy()
        metadata = json.loads((source / "run.json").read_text())
        controller = RecordedJointTrajectory(targets, gravity_compensation=True)
        metadata.update(
            case=name,
            frames=len(targets) - 1,
            input_model_sha256=hashlib.sha256(
                (source / "model.npz").read_bytes()
            ).hexdigest(),
            input_motion_sha256=hashlib.sha256(
                (source / "motion.npz").read_bytes()
            ).hexdigest(),
            reference_mode="stored joint targets; live GPU gravity; solver-owned physical state",
        )
        return model, metadata, controller
    if name == "franka_cloth":
        import franka_cloth

        model, metadata = franka_cloth.build(45)
        metadata.update(
            frames=420, dt=1 / 120, outer=20, inner=5, gravity=(0, 0, -9.81)
        )
        return model, metadata, franka_cloth.trajectory()
    from scenes import build

    model, metadata = build(name)
    metadata["cache_capacity"] = 262144
    controller = None
    if name == "two_gripper_grasping":
        # These are the original targets() input knots. That scene updates only
        # position targets, keeping its declared velocity and feedforward inputs.
        times = [0, 0.15, 0.5, 0.7, 1.65, 2.0, 3.3]
        single = [
            [0.016, -0.0125, 0.0125],
            [0.016, -0.0125, 0.0125],
            [0.0144, -0.0125, 0.0125],
            [0.0144, -0.0125, 0.0125],
            [0.0144, -0.0054, 0.0054],
            [0.0144, -0.0054, 0.0054],
            [0.08, -0.0054, 0.0054],
        ]
        controller = JointTrajectory(
            times, [row + row for row in single], update_velocity=False
        )
    return model, metadata, controller


@contextmanager
def capture_operations(calls):
    library = runtime_library()
    entries = {
        id(library.functions[name]): entry
        for name, entry in library.manifest["kernels"].items()
    }
    invoke, trace = NativeKernel.__call__, gpu.trace
    scopes = []

    @contextmanager
    def scope(name):
        scopes.append(name)
        try:
            with trace(name):
                yield
        finally:
            scopes.pop()

    def tracked(program, *args):
        if gpu.is_current_stream_capturing():
            entry = entries[id(program)]
            calls.append(
                dict(
                    operation=entry["operation"],
                    choices=entry["choices"],
                    symbol=entry["entry"] + "_kernel",
                    stage=next(
                        (
                            name
                            for name in reversed(scopes)
                            if name.startswith("stage/")
                        ),
                        "control",
                    ),
                )
            )
        return invoke(program, *args)

    with (
        patch.object(gpu, "trace", scope),
        patch.object(NativeKernel, "__call__", tracked),
    ):
        yield


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--case",
        default="franka_2fold",
        choices=(
            "franka_2fold",
            "franka_cloth",
            "box_stacking",
            "two_gripper_grasping",
            "free_flyer_drop",
            "two_robot_contact",
            "cloth_sandwich",
            "cloth_ground_box",
        ),
    )
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--record", action="store_true")
    parser.add_argument(
        "--prefix",
        type=int,
        default=0,
        help="Advance this many physical frames before a diagnostic sample",
    )
    parser.add_argument(
        "--frames",
        type=int,
        help="Diagnostic truncation only; defaults to the complete scene",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--franka-input",
        type=Path,
        help="Explicit saved Franka model and planned joint targets",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, metadata, controller = load_case(args.case, args.franka_input)
    frames = metadata["frames"] if args.frames is None else args.frames
    if (
        min(frames, args.worlds, args.repeats) < 1
        or args.prefix < 0
        or frames + args.prefix > metadata["frames"]
    ):
        parser.error(
            "positive worlds/repeats and frame extent within the scenario required"
        )
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=metadata["dt"],
        sweeps=metadata["outer"],
        gravity=metadata.get("gravity"),
        cache_capacity=metadata.get("cache_capacity", 0),
    )
    install_dual_state_local_pcg(sim, metadata["inner"], residual_forwarding=True)
    calls = []
    with capture_operations(calls):
        run = sim.capture_run(
            controller=controller, record=frames + args.prefix if args.record else 0
        )
    metadata.update(
        frames=frames,
        complete_duration=frames == metadata["frames"] and args.prefix == 0,
        prefix=args.prefix,
        worlds=args.worlds,
        repeats=args.repeats,
        recording=args.record,
        native_manifest_sha256=hashlib.sha256(
            (runtime_library().directory / "manifest.json").read_bytes()
        ).hexdigest(),
    )
    (args.output / "input.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    if args.prefix:
        run.launch(args.prefix)
        status = run.result()
        if status["error"] or status["completed"] != args.prefix:
            raise RuntimeError(f"Physical prefix failed: {status}")
    initial = (
        snapshot_storages(sim.capture_tensors() + [run.state])
        if args.repeats > 1
        else []
    )
    gpu.synchronize()
    gpu.checked(gpu.cu.cudaProfilerStart())
    statuses = []
    for repeat in range(args.repeats):
        for destination, source in initial:
            destination.copy_(source)
        gpu.synchronize()
        with gpu.trace(f"measure/{args.case}/{repeat}"):
            # Validation/export is outside the measured graph launch range.
            run.launch(frames)
            gpu.synchronize()
        status = run.result()
        statuses.append(status)
        print(dict(repeat=repeat, status=status), flush=True)
        if status["error"] or status["completed"] != frames + args.prefix:
            break
    gpu.checked(gpu.cu.cudaProfilerStop())
    result = dict(
        statuses=statuses,
        complete=all(
            s["error"] == 0 and s["completed"] == frames + args.prefix for s in statuses
        ),
        full_duration=metadata["complete_duration"],
    )
    (args.output / "status.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.record:
        for world, record in enumerate(run.records):
            np.savez_compressed(
                args.output / f"trajectory-{world}.npz",
                **{name: value.numpy() for name, value in record.items()},
            )
    print(result, flush=True)
    if not result["complete"]:
        raise RuntimeError(
            "Full scenario failed; incomplete timings are not an accepted baseline"
        )


if __name__ == "__main__":
    main()
