# Franka Panda collision asset

Imported from the existing MotoSim example assets on 2026-10-06. Upstream is Example Robot Data / franka_description; Apache-2.0 license is included. Arm collision meshes are the MotoSim deterministic decimation (at most 48 triangles per link); URDF finger collision boxes are retained. Physics and rendering use the same surfaces.

Seven revolute arm joints, URDF kinematics, masses and inertias are retained. The source second-finger mimic tag is explicitly removed in this derived demo asset: both prismatic fingers have independent symmetric position/velocity commands. This is not an implementation of mechanical mimic coupling. The general URDF loader still rejects unsupported mimic declarations. Joint limits remain in the asset for provenance but are not enforced by VertexLab.

Source URDF SHA256: `551fcba27a05eb40fcd23c3fcbe269a0cb74f2c4698b7658a671fb42a07895ae`.

`franka_pour_targets.npy` contains the 261 × 9 joint target inputs extracted unchanged from the retained successful pour demo (60 Hz keys). It contains controls only, not particle or rigid-body simulation states; the example advances its own state through GPU FK and the coupled solver.
