# Analytic plane contact and initial iterate

The native direct plane component owns per-vertex activation, normal/tangential multipliers, stiffness and prior depth. The projected unilateral force, prior-depth stabilization, Coulomb clamp and AL history law remain unchanged. For a force-bearing contact retain the existing normal/friction tangent. At zero projected force neither rigid bodies nor soft vertices contribute contact curvature. Tangential curvature and physical contact damping remain force-gated; inactive contacts contribute nothing. Identity and multiplier persistence are independent and remain enabled. The all-body zero-force curvature removal was authorized 2026-10-31.

At frame entry, plane contact does not change the trial initialization. The dual-state caller owns initialization: soft and dynamic ABD trial begin at the inertial target; anchor retains the previously accepted state. There is no plane-specific initial-guess option. Plane contact participates in the ordinary contact refresh, assembly and DAT stages.

Volume-interior exclusion follows [contact storage](contact-storage.md). Interior
DOFs keep their physical predictor/material solve but neither analytic-plane
force/AL activation nor plane DAT bounds apply to them.

刚体平面装配只组织一套点/力/切线准备、切线发布和广义投影流程。解析接触按平面取见证点，网格接触保持先累加平面再投影；二者在编译期选择，保持6D/ABD原数值累加顺序与零力规则。
