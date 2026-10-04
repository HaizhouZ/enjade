# Per-color DAT reference

Positions and displacements use the model length unit (m or cm); mass and time use kg and s. See [unit scaling](units.md). The native VBD collision reference r is fixed between collision refreshes; current position x=r+d. Physical prior positions and inertial targets stay fixed for the physical substep.

For each color C, evaluate forces f and local 3x3 blocks H at current x. On active vertices the original determinant branch adds H^{-1}f to d; otherwise it retains the previous d. Prescribed vertices retain the native particle-flag behavior. Other vertices retain their accumulated displacements.

Each retained VT/EE candidate supplies endpoint factors from r and the complete proposed displacement. For vertex i, t_i=min(1, all incident candidate factors), d'_i=t_i d_i, and x'_i=r_i+d'_i. The original plane construction, dummy/parallel cases, division clamp, relaxation and near-plane constants remain. Publication uses FP32 fused multiply-add. The next color reads the completed state.

Dual-state PCG instead uses the separately authorized [relative-motion DAT acceptance](dual-state-dat.md). Its reference is the accepted anchor, its proposal is trial-anchor, and its retained dynamic-radius search uses this actual proposal. Force/contact laws and RF algebra are unchanged; the independent fixed-plane truncation above remains the native VBD rule.

Truncation only constrains the selected candidate halfspaces. Complete motion coverage, valid separating halfspaces and conservative floating-point bounds would be sufficient for a nonintersection proof; the retained native VBD search and fast FP32 DAT are not such a certificate. Neither path proves tet inversion freedom or nonlinear convergence.
