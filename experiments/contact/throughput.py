"""Fixed EnJade GPU throughput suite, using the December 17 inputs and timing windows."""

import argparse
import csv
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import run_franka_gpu as fold  # Select the same checkout and AOT as the first fold.
import torch

from enjade import (
    ClothCfg,
    ContactSettings,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    TriangleMeshCfg,
)
from enjade.common import runtime as gpu

FIXTURES = Path(__file__).parent / "fixtures" / "throughput"
WARM, FRAMES = 8, 40
EARLY = {"outer_speed": 0.01, "inner_rtol": 1e-4}


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def inventory():
    data = json.loads((FIXTURES / "baseline.json").read_text())
    for name, expected in data["sha256"].items():
        if fold.digest(FIXTURES / name) != expected:
            raise ValueError(f"Changed throughput input: {name}")
    return data


class Targets:
    """The GPU clock selects a prescribed pose in each independent world."""

    def __init__(self, data, free):
        self.poses = torch.tensor(data, device="cuda", dtype=torch.float32)
        self.free = free

    def bind_world(self, sim, index, clock):
        step = torch.from_dlpack(clock)[1:2]
        out = torch.from_dlpack(sim.worlds[index].target).reshape(-1, 3)[self.free :]

        def apply():
            with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
                torch.index_select(self.poses[index], 0, step, out=out[None])

        return (apply,)


def cloth_scene(scene):
    ball = scene.startswith("ball")
    geometry = "ball" if ball else "press4" if scene == "rebuild" else scene
    layers = 5 if ball else 1 if scene == "press1" else 4
    contact = ContactSettings(
        normal_form="minmap" if ball else "fb",
        capacity=8192 if scene == "press1" else 65536,
        margin=0.0005,
        radius=0.0005,
        soft_contact_width=0.0001,
        friction=0.6,
        stiffness=100.0,
    )
    fabric = ShellMaterial(thickness=0.001, young=52000, density=400, bending_modulus=0.003 * 1.1 / 50)
    cloth = {}
    free = 0
    with np.load(FIXTURES / f"{geometry}_geometry.npz") as mesh:
        for i in range(len(mesh.files) // 2):
            fixed = i >= layers
            points = mesh[f"x{i}"]
            if not fixed:
                free += len(points)
            cloth[f"part_{i}"] = ClothCfg(
                geometry=TriangleMeshCfg(vertices=points, faces=mesh[f"f{i}"]),
                material=ShellMaterial(thickness=1e-5) if fixed else fabric,
                pin_where=(lambda x, y, z: np.ones(len(x), bool)) if fixed else None,
                prescribed_collider=fixed,
                omit_nonmanifold_hinges=True,
            )
    return SceneCfg(cloth=cloth, planes={}, contact=contact), free, fabric


def check_status(status, frames, worlds):
    clocks = status.get("worlds", [status])
    if len(clocks) != worlds or any(c["error"] or c["completed"] != frames for c in clocks):
        raise RuntimeError(status)


def cloth_case(case, out, pcg_radius=0, *, inner=20):
    scene, n = case["scene"], case["worlds"]
    model, free, fabric = cloth_scene(scene)
    with np.load(FIXTURES / f"{scene}.npz") as data:
        x, v, y, target = (data[key] for key in ("x", "v", "y", "target"))
    if len(x) != n or target.shape != (n, FRAMES, x.shape[1] - free, 3):
        raise ValueError("Throughput fixture does not match its case")
    controller = Targets(target, free)
    cfg = SimulationCfg(
        dt=1 / 300,
        sweeps=15,
        solver=SolverSettings(
            inner=inner,
            pcg_radius=pcg_radius,
            linesearch=True,
            hybrid_dat_coordinates="auto",
            **(EARLY if case["early"] else {}),
        ),
    )
    options = {
        "cache_slack": 1e-6 if scene == "rebuild" else None,
        "cache_capacity": 65536 if scene == "press1" else 1048576,
    }
    out.mkdir()
    write(
        out / "run.json",
        dict(
            case=case,
            solver=asdict(cfg.solver),
            outer=cfg.sweeps,
            dt=cfg.dt,
            initial=hashlib.sha256(x.tobytes()).hexdigest(),
            material=str(fabric),
            contact=str(model.contact),
            **options,
        ),
    )
    torch.cuda.synchronize()
    sim = Simulation(model, num_envs=n, cfg=cfg, **options)
    samples = []
    for rep in range(case["repeats"]):
        if rep:
            sim.reset()
        for i, world in enumerate(sim.worlds):
            world.set_kinematics(x[i], v[i])
            world.set_targets(y[i])
        run = sim.capture_run(controller=controller, record=FRAMES)
        if n > 1 and not run.independent:
            raise RuntimeError("Expected independent GPU clocks")
        check_status(run.launch(WARM).result(), WARM, n)
        warm = sim.execution_report()
        start = time.perf_counter()
        status = run.launch(FRAMES - WARM).result()
        seconds = time.perf_counter() - start
        check_status(status, FRAMES, n)
        if any(o.assembly.data.diagnostic.numpy().any() for o in sim._solvers):
            raise RuntimeError("Assembly diagnostic triggered")
        stats = sim.execution_report()
        positions = np.stack([r.positions.numpy() for r in run.records])
        if not np.isfinite(positions).all():
            raise RuntimeError("Non-finite trajectory")
        np.testing.assert_array_equal(positions[:, 0], x)
        np.testing.assert_allclose(positions[:, 1:, free:], target, atol=5e-6, rtol=0)
        if rep == 0:
            np.savez(
                out / "trajectory.npz",
                q=positions,
                trial=np.stack([s.integration.trial.numpy() for s in sim._solvers]),
                v=np.stack([w.velocity.numpy() for w in sim.worlds]),
            )
        write(
            out / f"{rep}.json",
            {
                "seconds": seconds,
                "status": status,
                "warm": warm,
                "final": stats,
                "sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            },
        )
        samples.append(seconds)
        del run
    return samples, "wall"


def metrics(case, path):
    """Keep physical evidence and iteration counts next to every timed result."""
    digest = hashlib.sha256()
    n = case["worlds"]
    robot = case["scene"] == "franka"
    for folder in [path / str(i) for i in range(n)] if robot else [path]:
        with np.load(folder / "trajectory.npz") as data:
            digest.update(data["q"].tobytes())
    result = {
        "positions_match": digest.hexdigest() == case["position_sha256"],
        "outer_updates": None,
        "pcg_updates": None,
        "wall_fps": None,
        "min_lift_mm": None,
        "max_drift_mm": None,
    }
    if robot:
        report = json.loads((path / "report.json").read_text())
        folds = [item["folds"][0] for item in report["transport"]]
        result.update(
            wall_fps=n * 600 / report["wall_s"],
            min_lift_mm=1000 * min(v["patch_lift_m"] for v in folds),
            max_drift_mm=1000 * max(v["max_hand_relative_drift_m"] for v in folds),
        )
        windows = [(report["execution_report"], None)]
    else:
        windows = []
        for rep in range(case["repeats"]):
            report = json.loads((path / f"{rep}.json").read_text())
            windows.append((report["final"], report["warm"]))
    if case["early"]:
        for key, column in (("outer", "outer_updates"), ("inner", "pcg_updates")):
            updates = calls = 0
            for final, warm in windows:
                for index, record in enumerate(final):
                    updates += record[key]["updates"]
                    calls += record[key]["calls"]
                    if warm is not None:
                        updates -= warm[index][key]["updates"]
                        calls -= warm[index][key]["calls"]
            result[column] = updates / calls if calls else None
    return result


def run_case(case, out, pcg_radius=0, *, fixed_inner=None, joint_io=False):
    n = case["worlds"]
    path = out / case["id"]
    if case["scene"] == "franka":
        fold.benchmark_fold(
            path,
            n,
            "serial" if n == 1 else "concurrent",
            "maximal_jacobi",
            inner=10 if fixed_inner is None else fixed_inner,
            pcg_radius=pcg_radius, joint_io=joint_io,
            **(EARLY if case["early"] else {}),
        )
        report = json.loads((path / "report.json").read_text())
        check_status(report["status"], 600, n)
        if len(report["transport"]) != n or not all(t["no_early_release"] for t in report["transport"]):
            raise RuntimeError("Franka transport failed")
        samples, clock, frames = [report["gpu_ms"] / 1000], "gpu", 600
    else:
        samples, clock = cloth_case(case, path, pcg_radius, inner=20 if fixed_inner is None else fixed_inner)
        frames = FRAMES - WARM
    fps = n * frames * len(samples) / sum(samples)
    row = dict(
        **case, clock=clock, frames=frames, fps=fps, change_pct=100 * (fps / case["fps_dec17"] - 1)
    )
    row.update(metrics(case, path))
    write(path / "timing.json", dict(**row, seconds=samples))
    row.pop("position_sha256")
    print(case["id"], case["scene"], clock, round(fps, 2), "world-steps/s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elephant", choices=("6d", "abd", "both"), help="Optimize tendon-driven writing")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--feedback", action="store_true",
                         help="Compensate recorded cable commands and track the target with tip PID")
    control.add_argument("--feedforward-only", action="store_true",
                         help="Apply the same cable compensation without tip feedback")
    parser.add_argument("--trunk-dt", type=float, choices=(0.01, 0.02, 0.04, 0.08),
                        help="Trunk simulation and control time step in seconds (default 0.01)")
    parser.add_argument("--tip-axis", choices=("x","y","z"), help="World direction of tip force (default y)")
    gains = parser.add_mutually_exclusive_group()
    gains.add_argument("--tip-gains", type=float, nargs=3, metavar=("KP","KD","KI"), help="Large-error endpoint of the task-space PID gain schedule")
    gains.add_argument("--fit-tip-gains", type=int, metavar="N", help="Fit task-space gains on the first N letters before feedback replay")
    gains.add_argument("--tip-matrix", type=Path, help="Load a configuration-dependent task-space controller from gains.json")
    parser.add_argument("--fit-tip-matrix", type=int, metavar="N", help="Fit configuration-dependent gains on N letters")
    parser.add_argument("--tip-pulse", type=float, default=0., help="Apply a 150 ms lateral force in newtons during each letter")
    parser.add_argument("--paper-reference", action="store_true", help="Reproduce original window stops without rate regularization")
    parser.add_argument("--trunk-paper", action="store_true", help="5-step elastic tracking from rest")
    parser.add_argument("--fixed-root", action="store_true", help="Only cable controls during each stroke")
    parser.add_argument("--walking", action="store_true", help="Continuous wall writing and sidesteps")
    parser.add_argument("--letters", default="SIGGRAPH")
    parser.add_argument("--updates", type=int, default=22)
    parser.add_argument("--elephant-replay", type=Path, help="Verify a saved elephant run and probe its gradient")
    parser.add_argument("--franka-replay", type=Path,
                        help="Replay saved --franka-adjoint commands and check finger perturbations")
    parser.add_argument("--franka-adjoint", action="store_true",
                        help="Check PD joint gradients and optimize the first Franka lift")
    parser.add_argument("--sandwich-long", action="store_true",
                        help="Long-horizon plate sensitivities and trajectory optimization with 5-step PCG")
    parser.add_argument("--sandwich-adjoint", action="store_true",
                        help="Check press1 and press4 control gradients on fixture world zero")
    parser.add_argument("--joint-io", action="store_true", help="Enable hybrid joint buffers on articulated cases")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cloth-only", action="store_true")
    parser.add_argument("--pcg-radius", type=int, choices=range(4), default=0, help="0 for block Jacobi, 1–3 for the sparse inverse")
    parser.add_argument("--compare", type=Path, help="Previous suite output for same-host comparisons")
    parser.add_argument("--fixed-inner", type=int, help="Run only fixed Newton budgets, overriding the PCG budget including the history seed")
    args = parser.parse_args()
    if args.fixed_inner is not None and (args.fixed_inner < 1 or args.compare):
        parser.error("--fixed-inner requires a positive budget and cannot use the standard suite comparison")
    if (args.feedback or args.feedforward_only or args.tip_pulse) and not (args.trunk_paper and args.elephant_replay):
        parser.error("Feedback and tip force require --trunk-paper and --elephant-replay")
    if args.fit_tip_matrix is not None and (args.fit_tip_gains is not None or args.tip_matrix):
        parser.error("Use --fit-tip-matrix with optional --tip-gains initialization")
    fit_count = args.fit_tip_matrix if args.fit_tip_matrix is not None else args.fit_tip_gains
    if (args.tip_gains is not None or fit_count is not None or args.tip_matrix) and not args.feedback:
        parser.error("Tip gains require --feedback")
    if args.tip_gains is not None and not np.isfinite(args.tip_gains).all():
        parser.error("Expected finite tip gains")
    if fit_count is not None and not (0 < fit_count <= len(args.letters) and args.tip_pulse and args.updates > 0):
        parser.error("Select a positive training prefix, updates and a nonzero --tip-pulse")
    if args.tip_axis and not args.tip_pulse:
        parser.error("--tip-axis requires --tip-pulse")
    if not np.isfinite(args.tip_pulse):
        parser.error("Expected a finite tip force")
    if args.trunk_dt is not None and not args.trunk_paper:
        parser.error("--trunk-dt requires --trunk-paper")
    if args.paper_reference and not args.trunk_paper:
        parser.error("--paper-reference requires --trunk-paper")
    if args.trunk_paper and (args.fixed_root or args.walking or args.elephant or args.franka_adjoint
                             or args.franka_replay or args.sandwich_long or args.sandwich_adjoint
                             or args.cloth_only or args.fixed_inner or args.pcg_radius or args.compare or args.joint_io):
        parser.error("Use the paper tracking settings alone")
    if args.fixed_root and (not args.elephant or args.walking):
        parser.error("--fixed-root requires --elephant without --walking")
    if args.walking and not args.elephant:
        parser.error("--walking requires --elephant")
    if args.elephant_replay and not (args.elephant or args.trunk_paper):
        parser.error("--elephant-replay requires --elephant or --trunk-paper")
    if args.trunk_paper:
        if not args.letters or set(args.letters) - set("SIGGRAPH") or args.updates < 0:
            parser.error("Expected letters from SIGGRAPH and nonnegative iterations")
        data = dict(
            experiment="trunk-paper", dt=args.trunk_dt or 0.01, letters=args.letters, reference=args.paper_reference,
            feedback=args.feedback, feedforward_only=args.feedforward_only, tip_pulse=args.tip_pulse,
            tip_axis=args.tip_axis or "y", tip_gains=args.tip_gains, fit_tip_gains=args.fit_tip_gains,
            fit_tip_matrix=args.fit_tip_matrix, tip_matrix=str(args.tip_matrix) if args.tip_matrix else None,
            updates=None if args.elephant_replay and not fit_count else min(20, args.updates),
            replay=str(args.elephant_replay) if args.elephant_replay else None,
        )
    elif args.elephant:
        from elephant import PATHS, measure

        if (args.franka_adjoint or args.franka_replay or args.sandwich_adjoint or args.sandwich_long
                or args.compare or args.fixed_inner or args.pcg_radius or args.joint_io or args.cloth_only):
            parser.error("Use the fixed elephant settings for this experiment")
        if args.updates < 0 or not args.letters or set(args.letters) - PATHS.keys():
            parser.error("Choose letters from SIGGRAPH and a nonnegative number of updates")
        data = dict(
            experiment="fixed-root" if args.fixed_root else "walking" if args.walking else "elephant", mode=args.elephant, letters=args.letters,
            updates=args.updates if not args.elephant_replay else None,
            replay=str(args.elephant_replay) if args.elephant_replay else None,
        )
    else:
        data = inventory()
    if args.fixed_inner is not None:
        data["cases"] = [case for case in data["cases"] if not case["early"]]
        data["fixed_inner"] = args.fixed_inner
    previous = {}
    if args.compare:
        manifest = json.loads((args.compare / "manifest.json").read_text())
        if manifest["sha256"] != data["sha256"] or manifest["cases"] != data["cases"]:
            raise ValueError("Incompatible throughput fixtures or configuration")
        with (args.compare / "summary.csv").open() as source:
            previous = {r["id"]: float(r["fps"]) for r in csv.DictReader(source)}
        required = {c["id"] for c in data["cases"] if not args.cloth_only or c["scene"] != "franka"}
        if not required.issubset(previous):
            raise ValueError("Incomplete comparison run")
    args.output.mkdir(parents=True, exist_ok=False)
    files = [
        p
        for kind in ("artifacts", "pcg_artifacts", "hybrid_dat")
        for p in fold.artifact_directory(kind).glob("*manifest.json")
    ]
    write(
        args.output / "manifest.json",
        dict(
            **data,
            aot={str(p): fold.digest(p) for p in files},
            device=torch.cuda.get_device_name(),
            pcg_radius=args.pcg_radius,
            compare=str(args.compare.resolve()) if args.compare else None,
        ),
    )
    if args.trunk_paper:
        from trunk_paper import measure
        measure(args.output, args.letters, min(args.updates, 20), args.elephant_replay,
                reference=args.paper_reference, feedback=args.feedback, tip_pulse=args.tip_pulse,
                feedforward_only=args.feedforward_only, dt=data["dt"],
                tip_axis=data["tip_axis"], tip_gains=args.tip_gains,
                fit_tip_gains=fit_count or 0, fit_matrix=args.fit_tip_matrix is not None, matrix_path=args.tip_matrix)
        return
    if args.elephant:
        if args.fixed_root:
            from fixed_root import measure_fixed
            measure_fixed(args.output, args.elephant, args.letters, args.updates, args.elephant_replay)
        elif args.walking:
            from walking import walk
            walk(args.output, args.elephant, args.letters, args.updates, args.elephant_replay)
        else:
            measure(args.output, args.elephant, args.letters, args.updates, args.elephant_replay)
        return
    if args.franka_adjoint or args.franka_replay:
        if args.franka_adjoint and args.franka_replay:
            parser.error("Choose one Franka experiment")
        if (args.sandwich_adjoint or args.sandwich_long or args.compare or args.fixed_inner
                or args.pcg_radius or args.joint_io or args.cloth_only):
            parser.error("Use the fixed Franka settings for the adjoint check")
        from franka_adjoint import measure, replay_check

        if args.franka_replay:
            replay_check(args.output, fold, args.franka_replay)
        else:
            measure(args.output, fold)
        return
    if args.sandwich_adjoint or args.sandwich_long:
        if args.sandwich_adjoint and args.sandwich_long:
            parser.error("Choose one sandwich experiment")
        if args.sandwich_long:
            from sandwich_long import measure
        else:
            from sandwich_adjoint import measure

        if args.compare or args.fixed_inner or args.pcg_radius or args.joint_io:
            parser.error("Use the fixed sandwich settings for the adjoint check")
        for name in ("press1", "press4"):
            measure(name, args.output / name, cloth_scene, Targets, FIXTURES)
        return
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = None
        for case in data["cases"]:
            if args.cloth_only and case["scene"] == "franka":
                continue
            row = run_case(case, args.output, args.pcg_radius, fixed_inner=args.fixed_inner, joint_io=args.joint_io)
            if previous:
                reference = previous[case["id"]]
                row.update(reference_fps=reference, vs_reference_pct=100 * (row["fps"] / reference - 1))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            gc.collect()


if __name__ == "__main__":
    main()
