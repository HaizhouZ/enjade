# Preserved per-color map

Positions and accumulated displacements are in meters; forces and contact multipliers in newtons. The collision reference r is fixed between original collision refreshes. Current position x=r+d.

For a color C, evaluate all local forces f and positive local 3×3 blocks H at the same color-entry x, with original inertial target, previous physical-step positions and contact history. For active i in C, use the original determinant branch and update d*_i=d_i+H_i^{-1}f_i; copy other displacements. Prescribed vertices follow the original flags.

Each original vertex–triangle or edge–edge DAT candidate supplies endpoint factors computed from r and the complete d*. For every vertex, t_i=min(1, all valid incident factors), d'_i=t_i d*_i, x'_i=r_i+d'_i. The next color consumes this completed state. The original plane construction, dummy/parallel cases, relaxation and near-plane constants are preserved.

A fusion is equivalent only if color-entry reads, all candidate contributions, and completed per-color state are preserved. Floating-point reassociation can affect contact branches and requires numerical checks; it is not assumed bitwise equivalent.

Material and contact formulas are the native local Newton experiment, not PD, block AVBD, AA or AGIPC. The first version must retain membrane, tet, bending and contact contributions; their source provenance and reference tests are recorded separately.
