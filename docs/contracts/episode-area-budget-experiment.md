# Episode-weighted area denominator experiment

Isolated diagnostic under the active contact-discretization goal. No production
change and no claim of continuum contact equivalence or accepted stability.

Baseline is original native contact. Compare fixed-order all-retained-row area
allocation and the same allocation with its denominator weighted by the native
response episode factor. Same saved curved-split model and initialized state;
10ms,5outer,PCG10,RFon,LSoff,DAT2,one substep,6D,200frames,tworepetitions.
All VT/EE detection, geometry, native force history, penalty growth, episode
updates, numeric active set and DAT remain unchanged.

For one material-vertex/body/side group, b_ei is abs(native interpolation),
e_e is the existing positive response episode factor, and A_i is rest area.
The control uses denominator sum_e b_ei. The intervention uses sum_e e_e b_ei.
Row scale remains min_i (A_i/A_ref)/denominator_i, with A_ref=25e-6m².
Scale the existing response force and tangent together; they already include e_e.
Do not multiply by e_e again. Recover raw row history by the same inverse area
conversion as the control. This changes the role of episode in the assembled
system; it is not merely an implementation repair of the native formula.

Effective allocated measure then satisfies sum_e a_e e_e b_ei <= A_i/A_ref.
For a group of only single-node rows, equality holds. If a row's episode tends
to zero in a group with remaining support, its contribution to that group's
normalization tends continuously to zero. If it is the only row, normalization
cancels its episode: this diagnostic does NOT retain native isolated-row fading.
No positive-force/active-set filtering and no additional parameter.

Use canonical FP32 accumulation in both arms. Verify the independent denominator
and effective area budget, unchanged row/history/geometry and response scaling.
Check synthetic single-node partition, equal duplicate subdivision and limiting
zero-measure contribution. Repeated native and fixed-order control trajectories
must match prior archives. Keep the experiment rejected if the actual sandwich
trajectory is not quiet; do not proceed to Franka on a scalar metric alone.
