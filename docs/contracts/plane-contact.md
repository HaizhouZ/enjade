# Analytic plane contact and initial iterate

The direct plane component owns per-vertex activation, physical force and penalty history. FB and minmap evaluate the current signed gap, publish a signed affine force and a full symmetric tangent, and project the recovered force onto the Coulomb disk. A zero force intercept can still contribute curvature. See [contact complementarity](contact-complementarity.md).

At frame entry, plane contact does not change the trial initialization. The dual-state caller owns initialization: soft and dynamic ABD trial begin at the inertial target; anchor retains the previously accepted state. There is no plane-specific initial-guess option. Plane contact participates in the ordinary contact refresh, assembly and DAT stages.

Volume-interior exclusion follows [contact storage](contact-storage.md). Interior
DOFs keep their physical predictor/material solve but neither analytic-plane
force activation nor plane DAT bounds apply to them.

Rigid plane assembly uses a single point/force/tangent preparation, tangent publication, and generalized projection flow. Analytic contacts evaluate per-plane witnesses while mesh contacts accumulate across planes before projection; the branch is selected at compile time, preserving exact 6D/ABD accumulation order and zero-force rules.

Explicit vertex collision half-thickness is subtracted from plane clearance,
including DAT, activation, force evaluation and line-search work.
The plane activation radius is additional to this hard separation.

Plane history uses the same `force_decay` policy as mesh history. When disabled,
a valid loaded contact keeps its transported normal and tangent physical force
at frame entry; no inverse scaling or separate plane correction is applied.
Penalty-history decay, activation and projection retain their own
existing rules. The default is force_decay=False; force_decay=True is an explicit legacy option.

The native complementarity forms prepare a per-plane/per-vertex normal
compliance after current bulk/basis preparation. Soft, 6D and ABD use the same
contact Jacobian reduction; analytic witnesses use their actual current point.
This transient compliance is frozen through assembly, search and recovery.
Area conversion matches mesh rows. Inactive/prescribed-only rows publish zero,
and no plane contact contribution participates in its own bulk scale.

Each plane/vertex history owns only the physical force vector and existing
geometry/penalty metadata. Both complementarity forms consume that vector directly.
By default the tangent disk uses the incoming normal load at assembly and
the recovered load at projection. See the [stage settings](../math/fb-physical-force.md).
Directional compliance is transient and rebuilt from the current bulk diagonal;
it is not a force history. Recovery publishes physical force without conversion.

Use the existing geometric plane detection scope and the selected complementarity law; do not add a trial-gap history reset or post-DAT force clearing.

For activation, evaluate the current accepted anchor witness against the
plane surface offset plus plane contact radius and vertex half-thickness. Search
margin and the optional old-position sampling policy do not enlarge this physical
activation range. Assembly, search and recovery share this frozen active set.

At timestep entry, reassess physical-radius admission independently of previous
activity. During subsequent outer updates, an eligible plane contact that has
activated stays active for the rest of this timestep even after separation.
Use the current witness and ordinary complementarity response to unload; do not
clear or freeze force on separation or add any geometric exit tolerance.

Plane compliance and force recovery may traverse a compact vertex list for
analytic geometry in concurrent multi-environment runs. Build this list from
the union of packed plane-eligible
vertices and analytic sample slots in the batch. Keep the original vertex
indices for all state and output accesses. Vertices excluded by this list
have no plane activation and their compliance buffers remain zero.
