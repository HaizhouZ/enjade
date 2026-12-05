"""Run an independent continuous TileLang scene, headless or with viser."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade import Model, Simulation, SimulationCfg, tetrahedron
from enjade.model.scene import cloth


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", choices=["cloth", "drop", "tet"], default="cloth")
    p.add_argument("--model", type=Path, help="Load a saved enjade Model NPZ")
    p.add_argument("--length-unit", choices=("m", "cm"), default="cm")
    p.add_argument("--resolution", type=int, default=9)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--dt", type=float, default=1 / 240)
    p.add_argument("--sweeps", type=int, default=10)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--viser", action="store_true")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    model = (
        tetrahedron()
        if args.scene == "tet"
        else cloth(args.resolution, pinned=args.scene == "cloth")
    )
    if args.model:
        model = Model.load(args.model)
    model = model.to_length_unit(args.length_unit)
    model.contact.capacity = args.capacity
    if args.steps < 1 or args.worlds < 1:
        p.error("steps and worlds must be positive")
    begin = time.perf_counter()
    sim = Simulation(
        model, cfg=SimulationCfg(dt=args.dt, sweeps=args.sweeps), num_envs=args.worlds,
    )
    if not args.no_graph:
        sim.enable_graph()
    startup = time.perf_counter() - begin
    if args.viser:
        sim.view(port=args.port, graph=not args.no_graph)
        return
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    states = [[w.positions() for w in sim.worlds]]
    times = []
    # First step is separate: lazy module loading is not steady-state throughput.
    first = sim.step()
    states.append([w.positions() for w in sim.worlds])
    for _ in range(args.steps - 1):
        times.append(sim.step())
        states.append([w.positions() for w in sim.worlds])
    seconds = [r["complete_seconds"] for r in times]
    report = dict(
        scene=args.scene,
        length_unit=model.length_unit,
        worlds=args.worlds,
        pipeline=sim.pipeline,
        vertices=len(model.rest),
        dt=args.dt,
        sweeps=args.sweeps,
        steps=args.steps,
        startup_seconds=startup,
        first_step=first,
        complete_step_ms_p50=float(np.median(seconds) * 1e3) if seconds else None,
        world_steps_per_second=args.worlds
        * len(seconds)
        / sum(seconds)
        if seconds
        else None,
        final_min_z_m=[
            float(w.positions()[:, 2].min() / model.units_per_meter) for w in sim.worlds
        ],
        scope="Continuous dynamics including TileLang collision/contact refresh, physics, host submission and status readback. Excludes trajectory export and rendering. Not historical grasp validation.",
    )
    if args.output:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            args.output / "trajectory.npz",
            q=np.asarray(states),
            units_per_meter=model.units_per_meter,
            length_unit=model.length_unit,
            tri=model.data["tri_indices"],
            dt=args.dt,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
