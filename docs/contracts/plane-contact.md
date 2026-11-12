# Analytic plane contact and initial iterate

The projected-AL activity and zero-curvature rules in the next paragraph apply
to `normal_form=al`. Native minmap/FB follows the signed affine response and
post-recovery projection in [normal complementarity](contact-complementarity.md);
its response is not cleared merely because the affine intercept is nonpositive.

The native direct plane component owns per-vertex activation, normal/tangential multipliers, stiffness and prior depth. The projected unilateral force, prior-depth stabilization, Coulomb clamp and AL history law remain unchanged. For a force-bearing contact retain the existing normal/friction tangent. At zero projected force neither rigid bodies nor soft vertices contribute contact curvature. Tangential curvature and physical contact damping remain force-gated; inactive contacts contribute nothing. Identity and multiplier persistence are independent and remain enabled. The all-body zero-force curvature removal was authorized 2026-10-31.

At frame entry, plane contact does not change the trial initialization. The dual-state caller owns initialization: soft and dynamic ABD trial begin at the inertial target; anchor retains the previously accepted state. There is no plane-specific initial-guess option. Plane contact participates in the ordinary contact refresh, assembly and DAT stages.

Volume-interior exclusion follows [contact storage](contact-storage.md). Interior
DOFs keep their physical predictor/material solve but neither analytic-plane
force/AL activation nor plane DAT bounds apply to them.

刚体平面装配只组织一套点/力/切线准备、切线发布和广义投影流程。解析接触按平面取见证点，网格接触保持先累加平面再投影；二者在编译期选择，保持6D/ABD原数值累加顺序与零力规则。

For explicit AL/minmap, the shared friction saturation response in contact-storage applies
to analytic planes, including soft, 6D rigid and ABD assembly, recovery and search.
Normal stiffness is preserved while the saturated tangential coefficient shrinks;
these must not be conflated in the isotropic-plus-normal matrix representation.

Explicit vertex collision half-thickness is subtracted from plane clearance,
including DAT, activation, force evaluation, prior depth and line-search work.
The plane activation radius is additional to this hard separation.

Plane history uses the same `force_decay` policy as mesh history. When disabled,
a valid loaded contact keeps its transported normal and tangent physical force
at frame entry; no inverse scaling or separate plane correction is applied.
Penalty-history decay, prior depth, activation and projection retain their own
existing rules. The default is force_decay=False; force_decay=True is an explicit legacy option.

The native complementarity forms prepare a per-plane/per-vertex normal
compliance after current bulk/basis preparation. Soft, 6D and ABD use the same
contact Jacobian reduction; analytic witnesses use their actual current point.
This transient compliance is frozen through assembly, search and recovery.
Area conversion matches mesh rows. Inactive/prescribed-only rows publish zero,
and no plane contact contribution participates in its own bulk scale.

Each plane/vertex history owns only the physical force vector and existing
geometry/penalty metadata. Both FB components consume that vector directly. The tangent radius uses the
nonnegative current normal affine intercept, just as mesh/analytic contacts do;
it does not replace the tangent history.
Directional compliance is transient and rebuilt from the current bulk diagonal;
it is not a force history. Recovery publishes physical force without conversion.

Use the existing geometric plane detection scope and the selected complementarity law; do not add a trial-gap history reset or post-DAT force clearing.

2026-11-12 activation: evaluate the current accepted anchor witness against the
plane surface offset plus plane contact radius and vertex half-thickness. Search
margin and the optional old-position sampling policy do not enlarge this physical
activation range. Assembly, search and recovery share this frozen active set.

At timestep entry, reassess physical-radius admission independently of previous
activity. During subsequent outer updates, an eligible plane contact that has
activated stays active for the rest of this timestep even after separation.
Use the current witness and ordinary complementarity response to unload; do not
clear or freeze force on separation or add any geometric exit tolerance.
