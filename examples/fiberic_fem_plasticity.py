"""Drop a carton and swing a rope with the same Hybrid DAT solver."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from enjade import (
    FiberRodCfg,
    FibericFEM,
    PlaneCfg,
    Plasticity,
    RodMaterial,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
)


def run(output, plastic):
    output.mkdir(parents=True, exist_ok=False)
    law = Plasticity(yield_strain=0.01, yield_angle=0.04) if plastic else None
    settings = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        solver=SolverSettings(inner=5, hybrid_dat_coordinates="unit"),
    )
    rope = SceneCfg(
        fem=FiberRodCfg(
            material=RodMaterial(),
            centerline=np.linspace([0, 0, 0.25], [0.2, 0, 0.25], 12),
            pinned=[0],
            plasticity=law,
        ),
        planes={"floor": PlaneCfg()},
    ).to_model()
    carton = SceneCfg(
        fem=FibericFEM().box(
            [0.15, 0.15, 0.12],
            origin=[0, 0, 0.03],
            plasticity=law,
        ),
        planes={"floor": PlaneCfg()},
        name="carton",
    ).to_model()
    root = Path(__file__).resolve().parents[1] / "build/native"
    report = {
        "aot": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.glob("*/manifest.json")
        }
    }
    for model in (rope, carton):
        model.save(output / f"{model.name}.npz")
        sim = Simulation(model, cfg=settings)
        world = sim.worlds[0]
        initial = world.reference_snapshot()
        sim.enable_graph()
        trajectory = [world.positions()]
        elapsed = []
        for _ in range(24):
            start = perf_counter()
            for _ in range(10):
                sim.step()
            elapsed.append((perf_counter() - start) * 100)
            trajectory.append(world.positions())
        final = world.reference_snapshot()
        angle = final["edge_rest_angle"] - initial["edge_rest_angle"]
        pose = final["tri_poses"] @ np.linalg.inv(initial["tri_poses"])
        values = np.linalg.svd(pose, compute_uv=False)
        if not np.isfinite(trajectory).all() or np.linalg.det(pose).min() <= 0:
            raise RuntimeError("Invalid trajectory or reference metric")
        report[model.name] = {
            "steps": 240,
            "dt": sim.dt,
            "sweeps": sim.sweeps,
            "solver": asdict(sim.effective_pcg_options[0]),
            "plasticity": asdict(law) if law else None,
            "ms_per_step": float(np.median(elapsed[1:])),
            "max_rest_log_strain": float(abs(np.log(values)).max()),
            "max_crease_rad": float(
                abs(np.arctan2(np.sin(angle), np.cos(angle))).max()
            ),
            "min_height": float(np.asarray(trajectory)[:, :, 2].min()),
        }
        np.savez_compressed(
            output / f"{model.name}-trajectory.npz",
            positions=trajectory,
            sample_dt=10 * sim.dt,
            **final,
        )
        print(
            model.name,
            report[model.name]["ms_per_step"],
            report[model.name]["max_crease_rad"],
        )
    (output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--elastic", action="store_true", help="Disable all plastic flow"
    )
    options = parser.parse_args()
    run(options.output, not options.elastic)
