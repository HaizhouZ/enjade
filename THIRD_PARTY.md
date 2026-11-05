# Numerical source provenance

`src/vertex_lab/common/math.py`, `src/vertex_lab/solver/integration.py`, `src/vertex_lab/contact/contact.py`, the DAT contact/geometry kernels in `src/vertex_lab/contact/`, and reference-shape construction in `src/vertex_lab/model/model.py` adapt original formulas/branches from:

- Local Newton `newton/_src/solvers/vbd/particle_vbd_kernels.py`, `soft_avbd.py`, and `newton/_src/geometry/kernels.py`. Copyright (c) 2025–2026 The Newton Developers, Apache-2.0. Local material/contact changes are experimental; they are not represented as official upstream behavior.
- NVIDIA Warp `warp/native/intersect.h`, closest edge-pair routine. Copyright (c) NVIDIA CORPORATION & AFFILIATES, Apache-2.0.

Licenses are in `licenses/`. Numerical expressions have been translated to TileLang expressions; schedules, work layout and tests are new. No Warp runtime participates in the TileLang core.

Spatial median partitioning and complete-identity hashing follow the infrastructure patterns inspected in MotoSim `src/collision/aabb_tree.cpp`, `src/contact/device_active_set.cu` and local Newton `tri_mesh_collision.py`/`soft_avbd.py`. Tree construction, TileLang refit/traversal and portable atomic-min hash insertion here are new implementations.


The wheel also bundles native runtime libraries from the installed TileLang 0.1.14
package. Its exact distributed license is retained in `licenses/TileLang-MIT.txt`.
The Apache TVM runtime headers identify Apache-2.0 licensing; a complete upstream
TVM NOTICE and CUDA runtime redistribution audit remains a public-release item.
`apache-tvm-ffi` is installed as a separate dependency with its own license files.
Project source is licensed under Apache-2.0 (see `LICENSE`). Third-party
components retain their respective licenses and attribution requirements.
