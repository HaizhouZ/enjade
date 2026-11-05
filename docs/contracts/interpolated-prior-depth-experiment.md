# Interpolated positive prior depth

Isolated FP32 repair candidate, not adopted production mathematics. Native
curved-split remains the baseline and all budgets, controls, contact rows,
normal/interpolation geometry, friction and native history transport stay fixed.

For a mixed soft/rigid row let s be the sign of its soft coefficients,
beta_i=abs(w_i), sum beta_i=1, and R=sum_rigid w_r q_r^old. Using the SAME
frozen row normal n and radius rho, define d_i=rho-n·(s q_i^old+R).
Native prior offset is alpha*max(sum_i beta_i*d_i,0). The sole intervention is
alpha*sum_i beta_i*max(d_i,0). It equals native in exact arithmetic when all
corner prior depths have the same sign, and for single-soft-vertex rows.
Only mixed-sign multiple-soft-corner rows are republished; all others retain
their original bytes, avoiding unrelated FP32 reevaluation.

Evaluate the change as `native_offset + alpha*min(P,N)`, where P and N are
the interpolated positive and negative parts of the corner depths. The identity
P-max(P-N,0)=min(P,N) avoids subtractive loss and preserves the already rounded
native common term. No tolerance-based sign change or clamped negative correction.

Convexity proves the new offset is no smaller than native. This addresses
noncommutation of interpolation and prior-depth clipping, not multiplier
transport or normal-frame differences. On a shared planar normal/witness,
the relaxed boundary becomes the interpolation of nodal relaxed boundaries.
It does not claim cross-row consistency for curved normals or finite patches.

Publish the changed offset into the existing row data before the ordinary
assembly. Reevaluate only affected nonnegative-current-depth active rows,
using the unchanged normal/Coulomb/episode law and consistent force-gated
curvature. Negative-current-depth force stays byte-identical under native's
conditional law. Native endpoint penalty bookkeeping consumes the same changed
offset; no direct lambda/k overwrite. Every geometry/history row and full DAT
coverage stays present; only zero-force numerical membership may shrink.

Use the common fixed-fixture paired runner: native-response disabled control
must reproduce the external original-native trajectory bitwise for200frames
before enabling this intervention. FP32 host arithmetic is an eager diagnostic,
not a production performance claim. No second assembly, extra solve, added
iterations, preconditioner change, area factor or fitted parameter. Independent
algebra checks cover Jensen inequality, constant-sign/single-corner identity,
linear subdivision and a small-weight incompatible-target witness. Preserve
all failures; do not proceed to Franka without all sandwich acceptance.
