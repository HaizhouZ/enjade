# NeDO integration study · 2026-12-06
- [x] Check upstream installation, checkpoint and feature requirements.
- [x] Adapt EnJade solver inputs and output to try NeDO in place of PCG.
- [x] Compare against native PCG with matching initial data and report limitations.
References: docs/contracts/pcg.md, docs/math/fb-physical-force.md, upstream inference code.

Tested upstream ef77a7c, checkpoint 2026-12-05, PyTorch 2.13 CUDA 13,
EnJade build/native/{artifacts,pcg_artifacts}. The earlier results below are historical.
All six tests in tests/test_pcg.py passed. Native control uses no adapter.
9x9 square cloth (0.24 m, 20 g), initially flat at 30 mm, two adjacent corners
pinned, gravity, ground, dt 1/240 s, five sweeps, endpoint line search and
Hybrid DAT. Mean eager wall time for steps 2–30 was 1.83 ms with ten PCG
iterations and 9.47 ms with one network evaluation per sweep. Mean drop at
step 30 was 26.105 and 26.202 mm respectively. Includes eager conversion,
residual evaluation and synchronization. No claim about optimized inference.
At step 31, on the five NeDO assemblies, cold PCG achieved relative residuals
0.00814, 0.00522, 0.00447, 0.0261, 0.0191 versus NeDO 1.86, 0.847, 2.10,
0.809, 2.74 before line search. Both evaluated independently using unpacked
A. Native control directions were discarded. Keep PCG as default.
Follow-up: use the paper contact model and native accepted history instead of condensed RHS.

The native backend supersedes the initial condensed-RHS experiment above.
The paper (https://zhoujingyu.com/nedo.pdf, Sec. 3.2, Eqs. 10–11) uses
a cubic potential, smoothed Coulomb friction and truncated updates.
Upstream contact.py parameterizes the cubic coefficient as stiffness/(3 radius).
Same flat 9x9 setup as above. Native NeDO with five fused updates reached
26.012 mm mean drop and 0.943 mm minimum height on step 30. The 29 timed
steps averaged 3.087 ms. Confirmed plane normal and friction gradient signs
under slip. Two offset 5x5 layers 0.7 mm apart gave gradient norm changes
5.615 and 15.712 for isolated VT and EE sets. Six pytest checks passed.
This checks the adapter only, not equivalence of material or contact laws.

Follow-up: retain NeDO dynamics, route geometric acceptance to production
Hybrid DAT or global CCD, and use the shared Viewer solver panel.
User requested minimum overhead for the interactive 41x41 NeDO backend.

Interactive 41x41, 0.37 m free sheet from 0.02 m, 240 Hz, five sweeps,
Hybrid DAT. Replayed optimizer and truncation on stable storage, reused
VT/EE candidates while twice the maximum displacement stays below the
query margin, and moved stepping to a single worker. Eager predictor and
host-side refresh decisions remain. Same Viewer pytest steps 51–500
averaged 3.15 ms (median 3.02, p95 4.45) under concurrent GPU load.
Live WebSocket sample 3.96 simulation seconds / 4.083 real seconds.
Viewer and PCG suites: 16 passed. Solver floats are not bitwise identical.

### Viewer self-contact filtering

The 41 × 41 Viewer snapshot at 68.14 s contained 12 disjoint edge pairs
below the 1 mm separation threshold (minimum 0.804 mm). NeDO's two-ring
filter excluded adjacent endpoints that EnJade keeps. Use one ring in
both the solver config and mesh builder. Replaying positions with zero
velocity and fresh network state, Hybrid DAT returned status 32 on the
stationary predictor. With the aligned filter, one diagnostic CCD step
followed by 60 Hybrid DAT steps completed. No automatic fallback was
added. Both NeDO pytest cases passed with the 2026-12-05 checkpoint.

Requested change: replace NeDO's independent hash search with the existing
EnJade swept contact queue for both truncation methods.
With the upstream detector disabled, both optional NeDO pytest cases passed
(2026-12-05 checkpoint, five sweeps, native EnJade truncation). On the
two-layer gradient probe, VT/EE counts went from 476/1139 to 64/169.
Gradient difference norms stayed at 5.61507 and 15.71218. This does not
establish recovery of the earlier live tangle.

### Analytic plane control for the upstream drift case, 2026-12-07

`build/nedo-plane.udMX` uses the released checkpoint and official
`config.yaml` at 300 Hz and 30 optimizer iterations. The only physical scene
change is to replace the stationary box mesh query with a horizontal
analytic plane that supplies fixed contact normals, zero collider motion
and zero plane offset to the upstream solver. Upstream CUDA Graph, DAT,
contact potentials and network are unchanged. A frozen ground-contact
probe with 20 µm tangential displacement showed a maximum per-component
gradient difference of 2.14e-7 N from the box query.

Two 12.5 s runs had horizontal COM displacement of 0.974 / 0.367 mm at
5 s, 122.09 / 0.819 mm at 10 s, and 652.15 / 1.052 mm at 12.5 s.
Both stayed above the analytic surface. The spontaneous slide can occur
without a collider mesh or closest-triangle switches.

### Inference scale diagnosis, 2026-12-07

In `build/nedo-plane-debug.xT2Z`, a frozen state at the onset of sliding
had a horizontal COM speed of 16.54 mm/s. One step increased it to
23.35 mm/s with upstream CUDA Graph, 22.17 with eager fused inference,
22.45 with eager reference inference, and 21.85 with DAT disabled.
The graph result in the direction of acceleration requires about 55.9 mN
of net horizontal force. The plane friction law at the accepted positions
provides about 0.8 mN in that direction. The residual reflects incomplete
solution of the discrete momentum equation. The diagnostic does not
attribute the remaining mismatch to a physical force.

The loaded checkpoint is unchanged throughout. The upstream optimizer
adds to each coordinate's log step scale on every iteration and preserves
it across timesteps. In the onset snapshot the vertical log scale was
about -817, below the range where float32 exp can give a nonzero step.
Resetting just the vertical scale at that snapshot did not stop the
horizontal acceleration.

In `build/nedo-scale-floor.ZTET`, a local wrapper floors the incoming
step scale at 1 µm before each network update, with no changes to weights,
contact parameters, iteration budget, or timestep. Two runs from rest
gave 0.00822 and 0.00824 mm of COM drift over the same 12.5 s comparison
window, versus 652.15 and 1.05 mm with no floor. The floor is a tested
diagnostic for this scene, and it has not been enabled in production.

### Frozen onset separates direction and scale, 2026-12-07

Pure plane run `build/nedo-onset.VQKn/c` retained 32 consecutive states
around the onset. The horizontal x scale was 0.0000124 µm at frame 919
and 0.00552 µm at frame 931, while COM velocity was effectively constant.
From frozen frame 931, the eager fused replay raised x scale to about
210 µm over 30 iterations. The mass-weighted direction improved in
magnitude from 0.0061 to a peak of 0.0291. COM x velocity changed from
+0.022 to -1.88 mm/s. Keeping the scale at its incoming value gave
+0.021 mm/s, while holding the direction field from the first iteration
gave +0.017 mm/s. Scale growth preceded the motion, and the later
direction and scale feedback both contributed to the jump.

On the settled frozen frame 1201 from `build/nedo-plane-debug.xT2Z/a`,
the vertical controller increment was -0.0578 with all inputs and
+0.9534 with only the preceding-gradient feature channel zeroed.
Removing the preceding accepted displacement channel gave the
same -0.0578. Zeroing all channels gave +0.7292. Channels were
zeroed after feature normalization at the same iterate.

In the frame-931 replay, routing the scale through the reference
network while keeping the fused direction head gave -1.93 mm/s and
210.04 µm final x scale. Zeroing only the preceding accepted displacement
input to this reference scale head gave +0.0209 mm/s and 0.00836 µm.
The direction head still received the original unmasked input. The
ablation identifies two distinct feedback mechanisms on these states and
does not change the production solver.

### Local deformation in the unmodified NeDO tabletop viewer, 2026-12-07

The last available live snapshot after the user's reset is
`build/nedo-official-view.VLXv/view-snapshot.npz`. Vertex 45 reached
11.10 mm above the tabletop. Edge 45–46 reached 1.40 times rest length
while the mean horizontal displacement from the initial cloth was
0.87 mm. The live server did not record the preceding per-vertex history.

Two independent no-input 15 s replays of the same upstream default
settings, box and released checkpoint are in `build/nedo-official-probe.wE4n`.
After settling, the peak horizontal COM drifts were 0.48 and 11.13 mm,
and peak edge-length ratios were 6.53 and 7.34. The larger ratios are
local deformations that a COM-only metric misses.

Run A frame 2021 had edge 1270–1311 at 3.00 times rest length. The
analytic inertia predictor increased its span by 54.2 µm along the edge.
The actual next frame was bitwise identical to the predictor at all
vertices. The first-outer probes reported +0.378 and −1.019 N in net
material force along the edge at the two endpoints, both directed toward
each other. Ground and self-contact axial forces were negligible at
these endpoints. A reconstructed replay of this state set unknown
history gradients and updates to zero for the force probe. The original
log scales were −135, −1457 and −294, so even the maximum learned
increase of 1 per outer cannot make the scales nonzero in float32 within
30 outers. The raw update was zero in that replay. Direct history-free
comparison of recorded positions against the predictor independently
verifies the zero-response behavior. This explains the continuing stretch
in the no-input replay. The initiation of the live viewer's vertex-45 lift
was not recorded.

### Fitting motion warnings, 2026-12-07

Six independent 15 s no-input replays (27,000 frames) at the official
300 Hz / 30-iteration default with the original box collider are stored in
`build/nedo-trigger-fit.LfSi`. The prediction window was 3–30 frames
ahead. Local onset was the first 1.5× edge stretch sustained for five
frames, and whole-cloth onset was the first horizontal COM speed above
10 mm/s sustained for three frames, after the first 0.4 s. Five runs
had local onset and three had whole-cloth onset. Depth-two trees were
trained with one complete trajectory left out at a time.

For local onset, average precision was 0.321 using the current maximum
stretch alone, 0.048 using scale features alone and 0.173 using all
features. For whole-cloth onset, speed alone gave 0.007, scale features
0.040 and all features 0.170. At the stated score cutoff, the all-feature
tree detected two of three sliding onsets, with 131 false-positive
frames across the held-out predictions. The separate scale-recovery
rule predicted two of three sliding onsets, 53–100 ms ahead, with 13
false-alarm episodes. Thresholds for each rule trial used training runs
only. The scale recovery is a useful signal, with insufficient evidence
for a reliable first-onset detector.

A separate one-step check on the two earlier full trajectories uses a
mechanistic condition. For a currently stretched edge (frame maximum
at least 1.5×), require max(log_scale) ≤ −134 and a further >5 µm edge
extension in the inertial predictor. Since the controller can increase
each log scale by at most 1 per outer, float32 output scales remain zero
over 30 outers. The alert predicted a further >5 µm extension in 4971
of 4973 qualifying frames. This is conditional evidence for continued
stretch in this scene. Geometry projection can change the accepted
step, and the test is not a predictor of the first deformation.

### Local dynamics of the NeDO log scale, 2026-12-07

Four frozen plane inputs were replayed with the upstream reference
network in `build/nedo-log-dynamics.21d0`. Central differences in the
three initial log scales (±0.025 and ±0.1) were propagated through the
actual eager dynamics and DAT. The measured Jacobian maps initial
scales to scales after a specified number of updates, at fixed initial
positions, velocities, and history. It does not give the spectrum of
the full state map.

At settled frame 1201, the vertical log scale decreased by 0.0576 per
outer, almost independently of the scale itself. Multiplying both
gradient channels by 0.1 or 10 gave the same controller output because
of normalization by current gradient RMS. At frame 919 the x increment
was about +0.014 per outer, even while the optimizer generated no
effective horizontal response.

At onset frame 931, the full x scale increased by 10.54 log units.
Freezing the previous accepted displacement supplied to the network
reduced the increase to 1.66. Freezing both current and previous
gradient features instead increased it to 16.06. The finite-horizon
x-to-x sensitivity at outer 20 was 4.75 (4.63 at the larger perturbation).
It was 0.35 with the previous-update input held constant and 5.21
(4.75) when gradients were frozen. The largest singular value across
all three log-scale coordinates at outer 20 was 6.38 (6.34), decreasing
to 2.32 (1.76) by outer 30. By frame 932, x had a net log change of
−0.85 over the 30 iterations and the outer-20 x sensitivity was 0.45.
This supports a transient amplification through prior accepted motion
and a braking contribution from changing gradient features for the
specific onset replay.

### Viewer anomaly with the incoming scale floor enabled, 2026-12-07

- [ ] Recover the complete pre-onset frame, including velocity and optimizer history, or reproduce an onset with the same 1 µm floor.
- [ ] Replay the identical state with the native control and with separate interventions on scale recurrence and learned direction.
- [ ] Report the geometric motion and identify which conclusions apply to the live onset.

Keep the scale floor at 1 µm for this diagnostic. The live Viewer export contains
positions and triangles only. It does not contain pre-onset state or history.

Fresh diagnostic outputs are in `build/nedo-floor-replay.MbUk`.
No-drag 41×41 cloth, 0.37 m wide and initialized 20 mm above the plane,
240 Hz, Hybrid DAT, upstream checkpoint 2026-12-05 at ef77a7c, incoming
scale floor 1 µm. Fixed 5 sweeps and a separate replay switching from
5 to 30 at frame 121 both completed 4,800 frames without reproducing
the observed Viewer deformation. The switch frame was chosen for the
diagnostic because the live switch frame was not recorded. A prior
fixed-30 replay with the same configuration completed 4,800 frames.

The new fixed-30 probe replayed frame 480 for 11 frames. Freezing scale
held the applied log scale at the clamped initial value and continued
evaluating the learned direction on the updated state. Freezing direction
held the first direction field and continued evaluating the learned scale
on the updated state. The disabled instrumentation differed from native
by at most 0.162 µm in position and 0.0447 mm/s in local velocity. Peak
local speed was 0.0295 mm/s with the native output, 0.105 mm/s with fixed
scale, 15.43 mm/s with fixed direction, and 109.89 mm/s with both fixed.
The separate switch-run fixed-direction intervention hit search cache
capacity; its native scan completed before that intervention. These
measurements describe an already settled state. The live pre-onset
checkpoint is unavailable and the cause of the live deformation is open.
No production parameter was changed.

### Official scale fix, 2026-12-07

The upstream checkout was updated from `ef77a7c` to `d858433`. Both
the reference and fused heads now floor the **updated** log scale at
−20 before exponentiation and storage. This is about 2.06 nm in the
metre-based adapter. The Viewer experiment separately floors the
**incoming** scale at 1 µm and preserves that setting after Reset.
The logged underflow and runaway replays above used the earlier upstream
revision. Keep those layouts, hypotheses, and measured results tied to
that revision.

The two focused EnJade tests passed with upstream `d858433` and its
released `checkpoints/2026-12-05.pt`. They cover contact handling,
truncation switching and the Viewer drag/reset path. The exact old
Viewer onset was never recorded. The tests leave that onset unverified.
