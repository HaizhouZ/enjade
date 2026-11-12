# Direct solve after an existing grasp

User authorized 2026-11-13; isolated diagnostic, not production adoption.
Restore the full saved device snapshot from PCG lift experiment223 before its
first lift step. Reconstruct the original application controller by replaying
its saved accepted prefix observations, without advancing physics. Verify its
exported state and first command, and every restored device tensor by checksum.
Use identical model, material, FB/history, complete VT/EE, thickness, dt,
controller law, line search and DAT. Five outer per step in both branches.
Disabled control is native RF-PCG inner10; its first step accepted z and plane
force at every outer and final q/poses must exactly match223 before the candidate
runs. Record later trajectory agreement but do not confuse floating slot order
with changes of contact identity.
The candidate replaces only the inner linear solve by the existing complete
native-system float64 sparse LU and float32 displacement/residual publication.
No shifts, fallback, history reset, force clearing or contact masking. A frozen
native operator/RF check verifies the adapter before the first direct direction.
Continue120steps from the shared state, recording accepted z and ground physical
forces each outer, commands and cloth/finger trajectories. Follow the same ground
vertex identities; distinguish unloading from force reallocation/new loading.
Compare unloading and actual lift before trajectories diverge, and then the full
one-second segment. Better direct unloading is evidence of an inner accuracy
contribution, not proof that nonlinear updates are unnecessary. No direct change
to grasp formation, production defaults, or material parameters.

2026-11-13 user follow-up: keep five outer and increase native PCG iterations.
The --pcg-inner option runs native RF-PCG10/20/50 from the identical223 snapshot.
Rebind the current native PCG entry with the selected runtime inner count, retaining
all buffers, RF logic, complete operator and original stopping rules. Baseline10
must match223 as above. No direct branch in this mode. Record actual configured
inner and first-step per-outer native solution/residual norms, with physical
motion/unloading and timings. No production budget changes.
