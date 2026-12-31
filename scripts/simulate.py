"""Run an independent continuous EnJade scene, headless or with viser."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade import Model, Simulation, SimulationCfg
from enjade import MeshCfg, PlaneCfg, SceneCfg
from enjade.backend.runtime import host_array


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
    if args.steps < 1 or args.worlds < 1:
        p.error("steps and worlds must be positive")
    if args.model:
        model = Model.load(args.model)
    else:
        if args.scene == "tet":
            mesh = MeshCfg(positions=[[0, 0, .15], [.06, 0, .15], [0, .06, .15], [0, 0, .21]],
                           tets=[[0, 1, 2, 3]], mass=.005)
        else:
            from enjade.core.layout.mesh import grid

            n = args.resolution
            if n < 2:
                p.error("resolution must be at least two")
            q, tri = grid((-.12, -.12, .2), n, .24, alternating=False)
            mesh = MeshCfg(positions=q, triangles=tri, mass=.02 / len(q), collision_thickness=.0005,
                           pinned=[0, n - 1] if args.scene == "cloth" else [])
        model = SceneCfg(fem=mesh, planes={"floor": PlaneCfg()}, name=args.scene).to_model()
    model = model.to_length_unit(args.length_unit)
    model.contact.capacity = args.capacity
    begin = time.perf_counter()
    sim = Simulation(
        model, cfg=SimulationCfg(dt=args.dt, sweeps=args.sweeps), num_envs=args.worlds,
    )
    if args.no_graph:
        sim.graph = None
    elif sim.graph is None:
        sim.enable_graph()
    startup = time.perf_counter() - begin
    if args.viser:
        sim.view(port=args.port, graph=not args.no_graph)
        return
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    states = [sim.positions()] if args.output else None
    seconds = []
    for step in range(args.steps):
        timing = sim.step()
        if step == 0:
            first = timing  # Exclude lazy loading from steady-state timing.
        else:
            seconds.append(timing["complete_seconds"])
        if states is not None:
            states.append(sim.positions())
    final = states[-1] if states is not None else sim.positions()
    report = dict(
        scene=args.scene,
        length_unit=model.length_unit,
        worlds=args.worlds,
        pipeline="cuda_graph" if sim.graph is not None else "eager",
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
            float(q[:, 2].min() / model.units_per_meter) for q in final
        ],
        scope="Continuous dynamics including collision/contact refresh, physics, host submission and status readback. Excludes trajectory export and rendering. Not historical grasp validation.",
    )
    if args.output:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            args.output / "trajectory.npz",
            q=np.asarray(states),
            units_per_meter=model.units_per_meter,
            length_unit=model.length_unit,
            tri=host_array(model.data.tri_indices),
            dt=args.dt,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
