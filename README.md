# vertex_lab

Independent TileLang experiments for low-latency vertex-based dynamics with per-color DAT.

The first experiment preserves the original material/contact laws and color order while comparing split and fused execution. Collision detection remains external. This is not Moto production or a replacement Newton implementation.

- [Experiment contract](docs/contracts/per-color.md)
- [Mathematical interface](docs/math/per-color.md)
- [Progress and evidence](docs/records/per-color.md)

The prototype uses TileLang for work distribution, color/stage loops and cooperative grid barriers, with inline CUDA helpers preserving the original numerical formulas. Both split and fused paths already retain local force/Hessian intermediates in registers.

On RTX 4060 Laptop, three real 6603-vertex states give **158–170 µs median GPU latency per prepared 8-color sweep**. Across-color fusion saves only **1–2% against the split CUDA Graph**. This excludes prediction, collision detection/refresh, contact preparation/history packing, transfers and rendering. It is not a full timestep or a dynamic grasp validation. See [verified results](docs/records/results.json).

## Reproduce

Requires an existing CUDA-enabled Torch installation, CUDA compiler, and a GPU supporting cooperative launches. The tested environment uses Python 3.11, Torch 2.13.0+cu130, TileLang 0.1.14 and nvcc 13.3 on sm_89. The selected 24-block grid must be checked against residency on other GPUs.

```sh
uv venv --python /home/harper/miniconda3/bin/python --system-site-packages .venv
uv pip install --python .venv/bin/python --no-deps -r requirements-kernel.txt
.venv/bin/python scripts/smoke_grid.py
```

Real-state exports require the original local Newton experimental environment and scene. They are read-only inputs, not bundled dependencies or official upstream Newton behavior:

```sh
OPENBLAS_NUM_THREADS=1 /home/harper/Apps/newton/.venv/bin/python scripts/export_newton_probe.py --output data/native-probes
/home/harper/Apps/newton/.venv/bin/python scripts/export_dat_oracle.py data/native-probes
/home/harper/Apps/newton/.venv/bin/python scripts/export_force_oracle.py data/native-probes/probe_156/sweep.npz
.venv/bin/python tests/check_dat.py data/native-probes
.venv/bin/python tests/check_forces.py data/native-probes/probe_156/sweep.npz
for f in 56 110 156; do
  .venv/bin/python scripts/check_sweep.py data/native-probes/probe_$f/sweep.npz --output results/final-check$f --blocks 24 --threads 256 --lanes 8
  .venv/bin/python scripts/benchmark.py data/native-probes/probe_$f/sweep.npz --output results/final-latency$f --blocks 24 --threads 256 --lanes 8 --repeats 501
done
.venv/bin/python scripts/inspect_resources.py results/final-check56 --output results/final-resources
.venv/bin/python scripts/summarize.py
```

Generated kernels, captures, raw timings and environments are ignored by Git. Compact verified evidence and source hashes are committed. No remote is configured. Numerical source attribution is in [THIRD_PARTY.md](THIRD_PARTY.md).
