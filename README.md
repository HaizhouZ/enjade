# EnJade

[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-059669.svg)](https://haizhouz.github.io/enjade/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

EnJade simulates contact between deformable objects and articulated robots on NVIDIA GPUs. It combines a coupled dynamics solve with displacement truncation (DAT). You can step one scene interactively or run independent worlds on concurrent GPU streams.

## Install

From the repository root, with a Python 3.13 environment active:

```bash
python -m pip install '.[viewer]'
```

For headless use, run `python -m pip install .`. Pip builds and installs EnJade directly from source.

Requires Linux, CUDA Toolkit 13+, and the build toolchain listed in [developer builds](docs/build.md). The build detects the local GPU architecture. See [installation](docs/sphinx/install.rst) for cross-building and using a separate build interpreter.

## Try a scene

```python
from enjade import ClothCfg, PlaneCfg, SceneCfg, Simulation, SimulationCfg

scene = SceneCfg(
    planes={"floor": PlaneCfg()},
    cloth={"towel": ClothCfg(position=(0, 0, 0.15))},
)
cfg = SimulationCfg(dt=1/120, sweeps=5)
cfg.solver.inner = 10
sim = Simulation(scene, cfg=cfg)
sim.view()
```

Open the printed localhost URL. Click **Run** or **Single step**. Drag a free vertex directly in the viewport. Stop the server with Ctrl+C.

For a headless rollout, start a fresh simulation and use the device graph.

```python
from enjade import ClothCfg, PlaneCfg, SceneCfg, Simulation, SimulationCfg

scene = SceneCfg(
    planes={"floor": PlaneCfg()},
    cloth={"towel": ClothCfg(position=(0, 0, 0.15))},
)
sim = Simulation(scene, num_envs=4, cfg=SimulationCfg(dt=1/120))
run = sim.capture_run()
run.launch(10)
status = run.result()
assert status["error"] == 0, status
positions = sim.worlds[0].positions()
```

Each world advances ten steps. The host waits at `result()`. Use `run.reset(env_ids=[1, 3])` to restart selected worlds in place.
Calling `sim.reset()` without arguments rebuilds all worlds and invalidates the run.

## GPU benchmarks

With the [local CUDA build](docs/build.md) and CUDA PyTorch ready, run `./benchmark`.
It runs 17 cloth and Franka cases followed by 8 G1 workloads. The command prints the
new results directory. Use `./benchmark --compare <previous-directory>` to check
throughput, trajectories and solver diagnostics. See the [benchmark guide](experiments/contact/README.md#固定吞吐基准)
for timing windows and individual suites.

## Guides

- [Configure a scene](docs/sphinx/modeling.rst)
- [Create a simulation](docs/sphinx/simulation.rst)
- [Configure the solver](docs/sphinx/configuration.rst)
- [Drag an eight-layer cloth with Hybrid DAT and CCD](examples/folded_cloth_drag.py)
- [Step and read state](docs/sphinx/state.rst)
- [Robots and URDF](docs/sphinx/robots.rst)
- [Viser controls](docs/sphinx/viewer.rst)
- [Parallel environments](docs/sphinx/batch.rst)
- [Mathematical reference](docs/sphinx/mathematics.rst) · [Equations of motion](docs/math/runtime.md) · [Contact](docs/math/contact-complementarity.md) · [Linear solve](docs/math/residual-forwarding-experiment.md)
- [API reference](docs/sphinx/api.rst)
- [Unit tests](tests) and [simulation experiments](experiments/contact/README.md)

Generate the English manual from the repository root in an environment with EnJade's Python dependencies.

```bash
python -m pip install 'sphinx>=8,<9' 'myst-parser>=4,<5'
python -m sphinx -W -b html docs/sphinx build/docs/html
python -m sphinx -W -b doctest docs/sphinx build/docs/doctest
```

Open `build/docs/html/index.html`. The API reference reads the checkout directly.

## Repository

The Python package lives in `src/enjade`. Its model, contact, assembly and solver modules share the runtime in common. The aot module builds and validates native libraries. The [engineering index](docs/README.md) links implementation notes and historical experiments. Examples such as [Franka folding](examples/franka_fold.py) require checkout assets and the robot, test and render extras.

## License

EnJade is released under the **MIT + NO CLAUDE License (MITNC-1.0)** — see [LICENSE](LICENSE) for full terms. Third-party components retain their respective licenses as documented in [THIRD_PARTY.md](THIRD_PARTY.md).
