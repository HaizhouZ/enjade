# Joint block regression fixtures

These files are numerical snapshots for production regression tests, not executable
solver alternatives or benchmark timings.

- `arm.urdf`: small articulated model for parser and joint tests.
- `joint_block_ee_normals.npz`, `joint_block_vt_normal.npz`: accepted-anchor geometry
  exposing near-contact normal orientation; checked by independent cross products.
- `joint_block_franka_rows.npz`: 259 real local inequality rows from the Franka path.
- `joint_block_basis_reuse.npz`: 2,012-row warm-basis fixture with changing budgets.

The LP fixtures are checked for original-row feasibility, box bounds and saved
basis residuals; random mixed problems also compare each block to SciPy HiGHS.
No original trajectory or precomputed solution replaces the live production solve.
