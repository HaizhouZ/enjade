# Material source consistency during contact reproduction

Status: proposed runtime check retired before simulation. The typed-operand
guard rejected a newly added, unused plane.recovered argument. Subsequent
read-only IR comparison reproduced every loaded material fingerprint exactly
after removing only that unused parameter, with the function body unchanged.
This resolves the source discrepancy without a runtime replacement. The design
below records the failed attempt; it is not an active execution authorization.

Read-only numerical diagnostic of the current flat sandwich native path. The
loaded material variant (nonanalytic, 6D, shell) fails current-source fingerprint
verification, including fresh-worker retries. A mismatch is not yet proof of a
physical difference. No archived source or AOT may be executed.

Compile only this variant from current source into a new content-addressed file
under build/native/artifacts, without changing the manifest or existing files.
Record its source fingerprint, binary hash and typed operands; require the same
argument order as the currently selected variant. Run through the normal native
binder with this single function substituted in the diagnostic wrapper.

At each material assembly save its output buffers before execution. Execute the
loaded native function, save its outputs, restore the pre-call buffers, execute
the freshly compiled function, compare outputs, then restore the native outputs
byte for byte. Check coefficients, inverses, RHS and active membership; compare
active vertex lists as sets because atomic append order is not semantic. Preserve
diagnostics and restore all output bytes, including unused buffer regions.
The shadow result must never enter PCG, state transitions or histories.

Fixed flat fixture, inertial-target initialization, FP32, dt .01, 5x10 with RF,
no line search, DAT2, one substep. Native and instrumented 200-frame trajectories
must match exactly. Extra assembly serves comparison only, not convergence.
Save all detected coefficient differences with input/output buffers at the first
difference. No production or AOT manifest adoption follows from the check.
