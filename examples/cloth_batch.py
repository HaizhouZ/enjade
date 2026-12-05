"""Drop the same cloth in several GPU environments and read its height."""

import argparse

from enjade import ClothCfg, PlaneCfg, SceneCfg, ShellMaterial, Simulation, SimulationCfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4, help="Number of cloth environments")
    parser.add_argument("--steps", type=int, default=10, help="Number of simulation steps")
    parser.add_argument("--viewer", action="store_true", help="Open the scene in Viser")
    args = parser.parse_args()

    scene = SceneCfg(
        planes={"floor": PlaneCfg()},
        cloth={"towel": ClothCfg(
            material=ShellMaterial(young=1e5, density=500, thickness=0.001), position=(0, 0, 0.15)
        )},
    )
    cfg = SimulationCfg(dt=1 / 120, sweeps=5)
    cfg.solver.inner = 10
    sim = Simulation(scene, cfg=cfg, num_envs=args.envs)
    if args.viewer:
        sim.view()
        return

    run = sim.capture_run()
    run.launch(args.steps)
    status = run.result()
    if status["error"]:
        raise RuntimeError(f"Simulation failed at step {status['failed_frame']}")

    heights = sim.positions("towel")[..., 2].mean(axis=1)
    print(f"Mean towel height per environment (m) after {sim.time:.3f} s")
    print(heights)


if __name__ == "__main__":
    main()
