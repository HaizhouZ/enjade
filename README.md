# vertex_lab

Independent TileLang experiments for low-latency vertex-based dynamics with per-color DAT.

The first experiment preserves the original material/contact laws and color order while comparing split and fused execution. Collision detection remains external. This is not Moto production or a replacement Newton implementation.

- [Experiment contract](docs/contracts/per-color.md)
- [Mathematical interface](docs/math/per-color.md)
- [Progress and evidence](docs/records/per-color.md)

Local Python environment: `.venv`, Python 3.11, reuses the host Torch installation through system site packages. Runtime dependencies and reproduction commands will be pinned after the compiler smoke test. Generated kernels, captured states, and raw timings stay outside Git; compact verified summaries belong in the record.
