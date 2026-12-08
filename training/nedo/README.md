# NeDO training support

Build this branch with the [developer build](../../docs/build.md). The branch includes
the incremental BVH anchor fix, DLPack lifetime fix, deforming collider support,
optional nonmanifold hinge handling and access to the dual-state frame stages.

The companion HaizhouZ/nedo-enjade trainer applies pair_contact.patch to an
isolated copy during training/build_pair_contact.py. It rebuilds the four affected
libraries for per-pair friction and variable FB scale. Keep the base build intact.
Validation uses the base runtime. Do not mix the patched headers with base kernels.
