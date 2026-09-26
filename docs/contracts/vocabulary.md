# Terms

|Term|Meaning|
|---|---|
|per-color DAT|Original divide-and-truncate after each color, including all affected vertices|
|compact2|Default runtime local: two disjoint incidence workers per vertex/world, compact FP16 parameter/geometry storage and FP32 arithmetic; original per-color DAT|
|sweep|One ordered traversal of all vertex colors; not a physical timestep|
|latency|Time for one stated operation to complete; GPU and host-completion scopes reported separately|
|fusion|Same numerical update and ordering with fewer kernel boundaries/intermediate global writes|
|candidate|Full geometric DAT candidate; not synonymous with an active AL contact|
|world|Independent scene topology, material data and evolving simulation/contact state|
|substep|One physical integration interval, containing prediction, configured sweeps and velocity completion|
|step|Public runtime call advancing the configured number of substeps; not synonymous with a solver sweep|
|search cache|Per-world conservative primitive-pair superset, reused only while device-checked spatial coverage/settings remain valid|
|search slack|Coordinate-wise search coverage allowance in meters; never a motion limit or contact thickness|
|DAT reference geometry|Closest-point separation, normal/degenerate branch and plane base at fixed collision reference; excludes displacement-dependent plane placement and factors|
|contracted bending|Evaluation of the existing normalized-skew transpose products directly as vectors; unchanged bending derivative and constitutive law|
|indexed|Diagnostic local schedule that binds bending entry predicates and corner indices once per invocation|
|soa|Diagnostic component-major reference-matrix layout, rebuilt once per physical substep|
|positions|Diagnostic `soa` layout plus a position copy published by each dense apply|
|contiguous|Default logical vertex ordering within each color, with indexed contracted bending and compiler-inferred thread layouts|
|deferred apply|Explicit pipeline storing intermediate colors as reference, proposed displacement and DAT factors, with separate read/write banks and final canonical publication|
|neighborhood|Explicit material-only shared position read sets per logical color tile; dynamic contacts are not part of the plan|
|offsets|Explicit pipeline specialization of immutable packed-field addresses, with evolving values still read from the device|
|cooperative|Explicit supported-backend whole-color-interval scheduling with three grid publication barriers per color and verified residency|
|stream|Explicit element-ordered material contributions written to per-color scratch and gathered in original vertex incidence order|
|assembly|Explicit direct bending-gradient evaluation and substep-prepared tet invariants, preserving the original force/Hessian map|
|bound|Assembly pipeline with stable per-invocation scalar/index values explicitly materialized|
|serial|Diagnostic per-vertex serial incidence accumulation inside a128-vertex TileLang tile; worlds and vertices still execute in parallel|
|contact_serial|Diagnostic per-vertex contact accumulation with unchanged parallel material assembly|
|symmetric|Explicit six-entry symmetric local Hessian assembly; original full-nine-entry calculation remains the oracle|
|four|Diagnostic32-vertex ×4-incidence logical assembly grouping with inferred hardware layout|
|four_symmetric|Diagnostic combination of four-way incidence accumulation and six-entry Hessian storage|
|linearized|Independent experimental pipeline: refresh full element material linearization each sweep, use affine material force through colors, retain original current contact and per-color DAT; not equivalent to native nonlinear VBD|
|element_assembly|Experimental Moto-style fixed element contribution slots and numerical-only reduction into force/diagonal, retaining full factored response; same equation and single vertex update as linearized. FullElementAssembly is the explicit full-matrix comparison|
|physical vertex ordering|Bijection between stable external vertex identities and reordered storage of every vertex field and reference; sorting only a color index list is insufficient|
|DAT component|Connected component of the current candidate-endpoint hypergraph; one candidate cannot span two components|
|endpoint bank|Compact immutable color-entry or distinct next-color position/displacement storage for the complete DAT endpoint set|
|inplace|Experimental one-dispatch color pipeline with immutable endpoint Q banks and complete DAT component workgroup ownership|
|inplace_split|Experimental two-dispatch color pipeline: parallel local proposals/in-place ordinary writes, then endpoint-only DAT/apply|
|incidence|Experimental local access: exact per-incidence corner IDs with component-major per-element material/prior records|
|incidence_expanded|Explicit comparison duplicating material/prior values per incidence; not default|
|element_access|Explicit component-major per-element corner/material/prior storage comparison|
|local_staged|Experimental original material reduction followed by dense vertex contact/inertia/solve with compact color-local scratch|
|DSATUR|User-requested graph coloring: choose maximum distinct neighboring-color count, break ties by static degree then vertex ID; experimental heap implementation|
