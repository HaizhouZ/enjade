"""Fresh grasp using fast local PCG with separate trial and DAT anchor states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from simulate_grasp import metrics, volumes
from grasp_input import DEFAULT_PROFILE, load_input, save_run_config, sha256
from assess_dual_state_grasp import assess


def parse_args(argv=None):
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
        [model.clone() for _ in range(args.worlds)],
        dt=args.dt,
        sweeps=args.outer,
        group_size=args.worlds,
        cache_capacity=args.cache_capacity,
    )
    install_dual_state_local_pcg(
        sim, args.inner, residual_forwarding=args.residual_forwarding
    )
    if not args.no_graph:
        sim.enable_graph()
    w = sim.worlds[0]
    p = sim.runtime_batches[0].nonlocal_step
    public = torch.as_tensor(w.public_order, device="cuda")
    q, trial = [w.positions()], [w.positions()]
    rows, status = [], "complete"
    rest_volume = volumes(model.rest, motion["tet"])
    try:
        for frame in range(1, args.frames + 1):
            if frame == args.audit_frame:
                sim.graph = None
                state = p.state

                def audit_state(mode):
                    state(mode)
                    flags = p.batch.storage["count"].cpu().tolist()
                    if any(row[2] for row in flags):
                        raise RuntimeError(f"First failed transition {mode}: {flags}")

                p.state = audit_state
            target = model.rest.copy()
            for side in (1, 2):
                target[motion["group"] == side] += (
                    motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
                )
            for world in sim.worlds:
                world.set_targets(target)
            sim.step()
            q.append(w.positions())
            trial.append(p.trial[0, public].cpu().numpy().copy())
            row = metrics(w, motion, rest_volume, frame)
            row["gap_max_mm_per_world"] = (
                (
                    (p.trial - p.anchor).norm(dim=-1).max(dim=1).values
                    * 1000
                    / model.units_per_meter
                )
                .cpu()
                .tolist()
            )
            row["trial_negative_tets"] = int(
                (volumes(trial[-1], motion["tet"]) / rest_volume <= 0).sum()
            )
            rows.append(row)
            if frame % 20 == 0 or frame == args.frames:
                print(json.dumps(row), flush=True)
    except Exception as exc:
        status = repr(exc)
        torch.save(
            {
                "trial": p.trial.cpu(),
                "anchor": p.anchor.cpu(),
                "status": p.batch.storage["count"].cpu(),
                "pcg_diagnostic": p.batch.compact_local.pcg.diagnostic.cpu(),
                "radius_control": p.retained_dat.batch.search_cache.control.cpu(),
            },
            args.output / "failure.pt",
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
            substeps=1,
            rf=args.residual_forwarding,
            coarse=False,
            persistent_trial=False,
            dat="radius",
            cache_capacity=sim.runtime_batches[0].search_cache.capacity,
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
