# Current physical FB: response matching diagnostic

2026-11-10 user requests current, directly observable Franka mismatch/matching
results instead of historical062 results or toycase substitution. Experimental
only; no production defaults, residual definitions or physical histories change.

Use current post074 physical-force FB, target initial state, full VT/EE, original
model/motion, 5x10, no cap or loaded-force decay. Compare unchanged FB with an
isolated positive-increment-proximity intervention. Do not run AL. A disabled
intervention must retain native dispatch and match its current native control.

For active fn>0, mu>0, Kn,Kt1,Kt2>0, define q=min(Kn,Kt1,Kt2).
Keep the original FB residuals and replace normal denominator dn by w/q and
tangent denominators dtj by 1/q. These only INCREASE denominators: the added
normal proximity is w/q-dn>=0 and tangent proximity is 1/q-dtj>=0.
Both affine intercept and curvature change consistently:
F'_j=f_j+(q/K_j)*(F_j-f_j), K'_j=q.
Do not copy a normal derivative into the tangent residual. Zero-response/free
rows keep the original response; do not erase history or manufacture contact.
The intervention preserves the original contact residual zeros. It is not
claimed to be a verified production remedy or identical to the old062 variant.

Test-only native kernel overrides evaluate the same response in assembly,
work-search and recovery. Everything else uses current build/native artifacts
and pcg_artifacts; no historical binary or alternate solver. Record lowered IR
and compiled kernel source for every used override; disabled installs nothing.
Automatic batch: original and disabled current FB control, one further original,
two matching repeats,420frames. This is first-grasp diagnosis, not full fold or
sandwich production acceptance. Retain failures without tuning. GPU capture and
post-run analysis report real patch displacement, force, response and videos.
