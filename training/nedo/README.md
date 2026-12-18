# NeDO training support

This is the training branch of [HaizhouZ/enjade](https://github.com/HaizhouZ/enjade/tree/nedo).
The [companion trainer](https://github.com/HaizhouZ/nedo-enjade) and its
[research records](https://github.com/HaizhouZ/nedo-enjade/tree/main/research)
live separately. Keep training patches on this branch.

## Build a matched pair

1. Build this checkout using [the developer instructions](../../docs/build.md).
   Keep the Ninja build directory and native artifacts intact.
2. From the companion repository, point `ENJADE_ROOT` at this checkout.
   Run `python training/build_pair_contact.py` in a fresh workspace.
   The script copies the source and native artifacts, applies
   [pair_contact.patch](pair_contact.patch) there, builds four affected modules
   and updates the artifact inventory. Keep the base and patched libraries separate.
3. Follow the [training protocol](https://github.com/HaizhouZ/nedo-enjade/tree/main/training/nedo_fb).
   For old runs, use the recorded solver revision, contact patch and trainer together.
   The earlier branch tip was `6e24f50fd49d4968d869edd75363fff3b6a934a3`.
   The first integration of the new scheduler includes production commit `eabdbc0`.

## What the branch adds

* Training-only frame preparation and paged search in the dual-state solver.
  The cloth entry checks its restrictions before frame preparation.
* Prescribed deforming colliders and optional handling of nonmanifold hinges.
  The shared tables and local BVH respect the prescribed-collider mask.
* DLPack ownership fixes and a lifetime regression test.
* A per-pair friction and variable FB scale patch for the isolated build.

Production search still keeps the anchor and terminal BVH buffers distinct.
Run `python -m pytest tests/test_runtime_dlpack.py tests/test_collision_search.py tests/test_mesh_schedule.py`
against the unpatched build. Use the matching trainer for the patched build.
