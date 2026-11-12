# Direct bulk inverse experiment
User authorized2026-11-13. Experimental, not production adoption.
Current center-hold fixture/controller, full native contact assembly,5 outer and
10 inner including RF seed and9 updates. No GMRES or parameter changes.
B is the current assembled inertia+material+joints+drives matrix in solve
coordinates, excluding all mesh/plane contact numeric contributions. Apply B^-1
by direct factorization on free DOFs, no dense inverse, shift, or fallback.
A/RHS remain native full contact. Temporarily zero only mesh force/H and plane
active for auxiliary assembly, restore all before solve; verify restored A/RHS,
free DOFs and body basis. Never advance physical state with masked contacts.
Host float64 RF-PCG is an experimental backend: same-backend block inverse control
and bulk inverse candidate isolate preconditioner. Disabled mode delegates native.
Preserve RF reset/history and5×10; singular/indefinite cases are failures.
Check operator symmetry, factor residual, frozen RF oracle before motion claims.
User explicitly requests Franka test. Physical outcome is lift/hold, not residual.
Report arithmetic differences and temporary /dev/shm artifact location.

Explicit isolation variant cloth-bulk: factor only B's full soft-body block,
retain the original full12x12 block inverse for robot bodies. Full A including
soft/body contact remains coupled. This isolates cloth bulk propagation from
altering robot/joint preconditioning. Report separately from full bulk.

User steering: direct full solve replaces PCG (2026-11-13).
Mode direct factors the native full contact A on free DOFs and solves A dx=rhs,
without PCG/RF iterations, shifts or fallback. Five outer remain. Publish the
same soft/body coordinate displacement interface, then original line search,
force recovery and DAT. Report this separate from bulk preconditioner variants.

2026-11-13 user steering: first establish finger/cloth contact before judging direct solve.
Isolated controller variant: keep full direct solve and physics unchanged. During
final descent, lower the command at 5 mm/s up to an additional 3 mm command offset
until both fingers have positive recovered cloth contact with accepted frozen gap
<= 0.05 mm for three consecutive frames. This is a controller command offset, not
permission to penetrate; native contact/DAT remains active. Require bilateral
contact as well as original patch coverage before lift. Log contact count/normal
force/gap and controller displacement. No forced lifting, contact injection, or
solver parameter changes. Disabled controller option must reproduce direct216
prefix. Stop/report if no usable grip rather than weaken the gate.
When bilateral contact is detected during descent, hold the current command;
after three consecutive frames enter close directly. Do not also require reaching
a below-contact positional target. Additional descent accumulates only near the
nominal final approach target, not throughout transit. Lift retains the original
coverage/aperture requirement plus bilateral contact.

2026-11-13 bending diagnosis: compare the same contact-gated controller and
physical scene with the full direct solver versus native RF-PCG (10 inner,
5 outer). The isolated --native-pcg switch selects the existing production
solver without any numerical changes. Its disabled/default path remains the
direct experiment and must reproduce its saved prefix. Compare actual hinge
angles and material compression; no material, controller, or budget tuning.
