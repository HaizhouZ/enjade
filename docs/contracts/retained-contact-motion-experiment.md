# Retained contact motion diagnostic

User-authorized diagnostic, 2026-11-12; not a production algorithm or fix.

Use current174/175 minmap clamp, fixed model/initial state/fullVT-EE/currentAOT,
300frames5outer10PCG, target initialization, no cap/decay. Native full rollout
must match175. Capture all owned GPU state before frame223. Restore that exact
state independently for native, disabled, single-support and interface branches.

At223/outer2 only, omit the selected published affine force and symmetric
curvature from the primal force-balance assembly. Select support(23,234), or
the explicit66 full supports recorded in175 whose accepted gap exceeds.01mm.
This threshold selects the diagnostic sample only; it is not a runtime gate.
Keep row identities, history, geometry, bulk, all other contacts, DAT and budgets.
Restore the original published response after PCG, before native line-search
and force recovery. Thus the intervention isolates direction construction;
it does not replace the nonlinear merit, physical force law or force history.
Continue the remaining ordinary outers and commit the timestep normally.

Compare actual accepted vertex motion, committed frame displacement/velocity,
sheet motion relative to both plates, and signed contact gap. Do not infer a
physical error solely from a changed direction or from nonzero recorded force.
The isolated clamp is not a closed-fingers sheet-insertion trajectory. Native
and disabled branches must match the captured native frame exactly. Save source,
AOT and full initial-state evidence. No production adoption or clearing force.
