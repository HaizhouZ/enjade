"""Fresh grasp using fast local PCG with separate trial and DAT anchor states."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.api.simulation import Simulation, SolverSettings, SimulationCfg
from simulate_grasp import metrics, set_grasp_targets, trace_outer, volumes
from grasp_input import DEFAULT_PROFILE, load_input, save_run_config, sha256
from assess_dual_state_grasp import assess


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--profile",
        type=Path,
        help=f"Versioned input (default: {DEFAULT_PROFILE.name})",
    )
    source.add_argument(
        "--scene", type=Path, help="Explicit custom input; not the historical baseline"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int)
    parser.add_argument("--outer", type=int)
    parser.add_argument("--inner", type=int)
    parser.add_argument(
        "--residual-forwarding", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--dt", type=float)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--cache-capacity", type=int)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument(
        "--audit-frame",
        type=int,
        help="Run this frame eagerly and stop at its first failed state transition",
    )
    args = parser.parse_args(argv)
    defaults = json.loads((args.profile or DEFAULT_PROFILE).read_text())["run_defaults"]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if (
        min(args.worlds, args.outer, args.inner, args.frames) < 1
        or not np.isfinite(args.dt)
        or args.dt <= 0
        or args.cache_capacity < 0
    ):
        parser.error("Positive budgets/dt and nonnegative cache capacity required")
    return args


def main():
    args = parse_args()
    model, motion, identity = load_input(args.profile, args.scene)
    if args.frames < 1 or args.frames >= len(motion["targets"]):
        raise ValueError("frames must be positive and covered by recorded targets")
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    config = save_run_config(args.output, model, motion, identity, args)
    print(
        json.dumps(
            dict(
                profile=identity["profile_id"],
                physics_sha256=config["effective"]["model_physics_sha256"],
                solver=config["solver"],
                contact_SI=config["effective"]["contact_SI"],
            )
        ),
        flush=True,
    )
    sim = Simulation(
        model, num_envs=args.worlds,
        cfg=SimulationCfg(
            dt=args.dt, sweeps=args.outer,
            solver=SolverSettings(inner=args.inner, residual_forwarding=args.residual_forwarding),
        ),
        cache_capacity=args.cache_capacity,
    )
    if not args.no_graph:
        sim.enable_graph()
    w = sim.worlds[0]
    p = sim.execution.solvers[0]
    q = [w.positions()]
    trial = [q[0]]
    rows, status = [], "complete"
    rest_volume = volumes(model.rest, motion["tet"])

    def check_transition(solver, stage):
        flags = solver.integration.status.tolist()
        if any(row[2] for row in flags):
            raise RuntimeError(f"First failed transition {stage}: {flags}")

    try:
        for frame in range(1, args.frames + 1):
            set_grasp_targets(sim, model.rest, motion, frame)
            if frame == args.audit_frame:
                graph, sim.graph = sim.graph, None
                try:
                    with ExitStack() as stack:
                        for solver in sim.execution.solvers:
                            stack.enter_context(trace_outer(solver, partial(check_transition, solver)))
                        sim.step()
                finally:
                    sim.graph = graph
            else:
                sim.step()
            q.append(w.positions())
            row = metrics(w, motion, rest_volume, frame, q=q[-1])
            gaps = []
            for i, solver in enumerate(sim.execution.solvers):
                x = solver.integration.trial[0].numpy()
                if i == 0:
                    trial.append(x)
                gap = np.linalg.norm(x - solver.integration.anchor[0].numpy(), axis=-1)
                gaps.append(float(gap.max() * 1000 / model.units_per_meter))
            row["gap_max_mm_per_world"] = gaps
            row["trial_negative_tets"] = int(
                (volumes(trial[-1], motion["tet"]) / rest_volume <= 0).sum()
            )
            rows.append(row)
            if frame % 20 == 0 or frame == args.frames:
                print(json.dumps(row), flush=True)
    except Exception as exc:
        status = repr(exc)
        for i, solver in enumerate(sim.execution.solvers):
            search = solver.dat.search_data
            np.savez_compressed(
                args.output / ("failure.npz" if i == 0 else f"failure-{i}.npz"),
                trial=solver.integration.trial.numpy(),
                anchor=solver.integration.anchor.numpy(),
                status=solver.integration.status.numpy(),
                pcg_diagnostic=solver.diagnostic.numpy(),
                radius_control=search.control.numpy() if hasattr(search, "control") else np.empty(0, np.int32),
            )
    finally:
        np.savez_compressed(
            args.output / "trajectory.npz",
            q=np.asarray(q),
            trial=np.asarray(trial),
            dt=args.dt,
        )
        report = dict(
            status=status,
            completed_frames=len(rows),
            requested_frames=args.frames,
            worlds=args.worlds,
            outer=args.outer,
            inner=args.inner,
            dt=args.dt,
            rf=args.residual_forwarding,
            coarse=False,
            persistent_trial=False,
            dat="radius",
            cache_capacity=p.dat.search_data.capacity,
            length_unit=model.length_unit,
            timing="No manual GPU timing; use Nsight",
            profile_id=identity["profile_id"],
            model_physics_sha256=config["effective"]["model_physics_sha256"],
            run_config="run-config.json",
            run_config_sha256=sha256(args.output / "run-config.json"),
            grasp_assessment="pending" if len(rows) >= 204 else "not_evaluated",
            metrics_world=0,
            rows=rows,
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if len(rows) >= 204:
            result = assess(args.output)
            report["grasp_assessment"] = "passed" if result["passed"] else "failed"
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            print("GRASP_ASSESSMENT", json.dumps(result), flush=True)
    print(status, "completed frames", len(rows), flush=True)
    if status != "complete":
        raise RuntimeError(status)
    if report["grasp_assessment"] == "failed":
        raise SystemExit("Simulation completed; grasp acceptance FAILED (world 0)")


if __name__ == "__main__":
    main()
