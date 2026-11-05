# Material-node history experiment

Isolated experiment under the active contact-discretization investigation; not a
production path, not force-preserving transport and not an accepted discretization.

Run the saved native curved-split sandwich with original contact as baseline,
fixed-order all-row area weighting, material-node history only, and both changes.
Each arm runs twice for200frames,10ms,5outer,PCG10,RFon,LSoff,DAT2,one substep,
6D and identical material, geometry and initialized state. Explicit evidence
comparison precedes stepping. No source/AOT production changes or Franka test.

For mixed soft/rigid rows only, define beta=abs(native soft coefficient), and
sign as the soft side of the row. Use the existing per-material-vertex,
opposing-body and shell-side groups. At the end of each outer, compute the
mass-lumped history field

    p_i = sum_e(a_e beta_ei sign_e lambda_e) / sum_e(a_e beta_ei).

Include zero-history rows in both sums; absent groups become zero. a is1 in
the native-weight arm, or the unchanged all-row area scale in the area arm.
Use canonical key order and FP32 arithmetic. This is a projection of row history
onto a material field, not exact preservation of nodal load, total force or work.

At next refresh, before assembly, interpolate that stored field at the NEW row
support: lambda_e = sign_e sum_i beta_ei p_i. Apply original first-outer
alpha*gamma to this stored force and project it onto the current row's Coulomb
cone. Native row history transport has already run and is overwritten for these
mixed rows only. This field interpolation/projection replaces its warmstart;
it does not claim to reproduce native normal transport. Keep native k, episode,
normal, offset, geometry, identities, detection, DAT and all VT/EE rows. Re-evaluate
native F/H and rebuild active numeric membership. Native dual recovery updates
all rows normally, then the field is gathered for the next outer. Rows born
on an already loaded material region may receive history; this is intentional.
No force-dependent denominator, no row filtering, no extra damping parameter.

The area arm scales F/H together and uses the existing inverse recovery unit
conversion. Independent algebra tests must check constant-field reproduction,
zero-row inclusion, duplicate split invariance and state preservation. During
trajectories, check numeric list and unchanged non-force state and geometry.
Compare full trajectories, final cloth/upper-body positions and late relative
motion. A lower scalar motion value alone is not full visual/contact acceptance.
