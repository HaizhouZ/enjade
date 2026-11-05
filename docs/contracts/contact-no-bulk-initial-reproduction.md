# No-bulk low-vibration reproduction (isolated experiment)

User goal, 2026-11-04: reproduce the historical low-vibration result, specifically
the primal PCG10 path with no initial bulk solve or final bulk recovery. This is
an experimental diagnostic, not production adoption or restoration of a default.

Run the archived primal-no-bulk runner and its native_pcg dependency as exact
staged copies, using current source/AOT and its original cloth_sandwich builder.
Preserve dt=.01,5 outers,PCG10 with RF, DAT, full detection, retained contact
rows, force recovery/history, and no line search. Disable graph capture as
required by the existing eager experiment. Guard bulk factor/solve/CR operations.
The only arithmetic adaptation is explicit single precision LAPACK for the
original local 3x3/6x6 inverses (NumPy may internally use double precision).

Run target and current-position initialization twice each. The target arm leaves
the frame initialization untouched; record its actual soft trial, inertia,
anchor and body trial/committed values immediately before initial DAT. In the
current-position arm, at that same boundary copy the frame-start anchor to
surface trial and committed rigid poses to rigid trial. Inertial target,
velocities, forces, histories and all following DAT/outer operations stay intact.
Record post-DAT and first-assembly states too. No patch to production or AOT.
This expressly isolates initialization as a diagnostic; it does not make current
positions a permitted production initial-guess option.

Evidence: fresh output, input/source/AOT hashes, exact staged-source hashes,
actual initialization per frame, call counts, complete trajectories and repeats,
consistent late relative-height range and second-difference RMS. Compare the
historical saved no-bulk trajectories, not a different AL or native FBA scene.
A mismatch of historical source/AOT remains a limitation of exact reproduction.
Quietness cannot be declared solely from a scalar: inspect complete trajectory
and matched visualization before declaring goal achieved.
