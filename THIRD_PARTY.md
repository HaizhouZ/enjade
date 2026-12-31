# Numerical source provenance

`src/enjade/backend/math/common.py`, `src/enjade/solver/integration.py`, `src/enjade/contact/contact.py`, the DAT core/geometry/geometry kernels in `src/enjade/contact/`, and reference-shape construction in `src/enjade/model/model.py` adapt original formulas/branches from:

- Local Newton `newton/_src/solvers/vbd/particle_vbd_kernels.py`, `soft_avbd.py`, and `newton/_src/geometry/kernels.py`. Copyright (c) 2025–2026 The Newton Developers, Apache-2.0. Local material/contact changes are experimental; they are not represented as official upstream behavior.
- NVIDIA Warp `warp/native/intersect.h`, closest edge-pair routine. Copyright (c) NVIDIA CORPORATION & AFFILIATES, Apache-2.0.

Licenses are in `licenses/`. Numerical expressions have been translated to CuTe DSL expressions; schedules, work layout and tests are new. No Warp runtime participates in the simulation core.

Spatial median partitioning and complete-identity hashing follow the infrastructure patterns inspected in MotoSim `src/collision/aabb_tree.cpp`, `src/contact/device_active_set.cu` and local Newton `tri_mesh_collision.py`/`soft_avbd.py`. Tree construction, CuTe refit/traversal and atomic-min hash insertion here are new implementations.


The wheel contains project kernels compiled with NVIDIA CUTLASS CuTe DSL and
the project CUDA runtime bridge. CUTLASS DSL and CUDA Python bindings are
separate dependencies with their own license files. CUDA runtime redistribution
review remains a public-release item. The historical TileLang license is retained
in `licenses/TileLang-MIT.txt`; TileLang and TVM libraries are no longer bundled.
Project source is licensed under the MIT + NO CLAUDE License (MITNC-1.0, see
`LICENSE`). Third-party components retain their respective licenses and
attribution requirements.
