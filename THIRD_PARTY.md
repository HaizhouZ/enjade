# Numerical source provenance

`src/vertex_lab/numerics.cuh` and `src/vertex_lab/tile_math.py`, `src/vertex_lab/tile_runtime.py`, `src/vertex_lab/tile_geometry.py` and reference-shape construction in `src/vertex_lab/model.py` adapt original formulas/branches from:

- Local Newton `newton/_src/solvers/vbd/particle_vbd_kernels.py`, `soft_avbd.py`, and `newton/_src/geometry/kernels.py`. Copyright (c) 2025–2026 The Newton Developers, Apache-2.0. Local material/contact changes are experimental; they are not represented as official upstream behavior.
- NVIDIA Warp `warp/native/intersect.h`, closest edge-pair routine. Copyright (c) NVIDIA CORPORATION & AFFILIATES, Apache-2.0.

Licenses are in `licenses/`. Numerical expressions have been translated to inline CUDA and pure TileLang expressions; schedules, work layout and tests are new. The exporter records hashes of actual local simulation sources. No Warp runtime participates in the TileLang core.
