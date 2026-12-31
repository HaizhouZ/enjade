# Discrete Cosserat rod

Install the `rod` extra for host geometry and diagnostics. Declare the rod in
`SceneCfg.rods` using `RodCfg`. The simulation captures
the precompiled CuTe DSL section kernels and Hybrid DAT contact in a CUDA
graph. Use `RodMaterial` for a triangular shell with deformable sections.

## Section variables

Each node carries a position $x_i$, orientation $R_i\in SO(3)$ and world
linear and angular velocity. The columns of $R_i$ are the two in-plane
directors and the axial director. Pinning fixes both position and rotation.
A minimal rotation frame initializes each node unless the caller supplies
its own frames. Rotations evolve independently of the centerline.

For rest edge length $l$, let $\phi=\log(R_i^T R_j)^\vee$ and
$R_m=R_i\exp([\phi/2]_\times)$. Use the six components

$$
s=\left(R_m^T(x_j-x_i)/l,\ \phi/l\right),\qquad
E=\tfrac12 l (s-s_0)^T
\operatorname{diag}(kGA,kGA,EA,EI,EI,2GI)(s-s_0).
$$

Here $A=\pi r^2$, $I=\pi r^4/4$, and $k$ is the section shear factor.
The first two components capture shear, the third captures extension.
The last three capture bending about two axes and twist. Each segment
stores its initial measure as $s_0$, including intrinsic curvature.
The kinematics follow [Cosserat rod theory](https://www.cosseratrods.org/cosserat_rods/theory/).
The nodal midpoint discretization and implicit step are specific to this model.

## Integration

The step uses lumped mass and section inertia, frozen world inertia and
an explicit gyroscopic term. A Gauss–Newton iteration minimizes the sum
of elastic energy and quadratic deviations from the inertial predictions.
Angular deviation uses the rotation logarithm relative to the previous pose.
Analytic strain derivatives form a symmetric block tridiagonal system with
six unknowns per node. The iteration count is an upper bound, not a convergence
certificate. Resolve adjacent section angles and angular motion within
a step well below half a turn to avoid ambiguity of the principal logarithm.

Optional positive limits on axial strain, bending magnitude and twist
density shift the respective rest measures after acceptance. This is
idealized perfect plasticity with independent limits. Shear remains elastic.

## GPU integration and section contact

Each scene assembles rod elasticity, contact and other FEM elements in one
PCG system. For a circular section with $k$ markers, let $r_j$ be a marker
offset in world space. Two triples store each physical section increment.
The contact product uses the rigid velocity map and its transpose,

$$
(Ju)_j=\delta c+\delta\theta\times r_j,\qquad
J^T f=\left(\sum_j f_j,\sum_j r_j\times f_j\right).
$$

PCG applies the section tangent plus $J^T H_{contact} J$ without expanding
segment stiffness into marker pairs. The map is the identity on other
materials, so off-diagonal contact terms act in both directions. Remove
the marker inertia from the mesh product and load before adding physical
section inertia. Plastic rest measures change only after acceptance.

Parallel cyclic reduction (PCR) solves the block tridiagonal section
system inside [resident PCG](https://github.com/HaizhouZ/enjade/blob/main/docs/contracts/pcg.md#compact-grids-and-section-coordinates).
For up to 128 sections, later preconditioner applications in the same
Newton sweep reuse the first factorization. Longer chains alternate two
banks of factors. A standalone free rod uses the same PCR levels directly
at each nonlinear update and limits angular updates to 0.5 rad.
Call `download()` to refresh host state.

Before the collision search, project each trial section onto a translation
and a proper rotation. For marker offset $r_j$ of section $i$, its proposed
chord is

$$
d_{ij}=(x_i^*-x_i)+(R_i^*-R_i)r_j.
$$

The contact LP scales all chords of the section by the same $\alpha_i$.
For a contact row with signed weights $w_{ij}$ and normal $n$, the
coefficient of $\alpha_i$ is $\sum_j w_{ij} n^T d_{ij}$. The most
restrictive ground cap applies to the whole section. Intermediate and
terminal passes use this grouping for vertex–triangle and edge–edge rows.
The six mechanical variables define one candidate direction per section.
The LP has one fraction per section and limits the joint PCG direction.
Linear interpolation of a large rotation can shrink a ring when
$0<\alpha_i<1$. Monitor fit_error even with section grouping.

See the [GPU strand example](https://github.com/HaizhouZ/enjade/blob/main/docs/material-usage.md#cosserat-rod-with-independent-section-rotations) for loads,
mixed scenes and plasticity.

## Checks

Run `python -m pytest -q tests/test_cosserat.py`. Tests cover the
rigid motion invariance, four
analytical deformation modes, torque loading, plasticity, free fall, reset
and a ground impact. For a straight 0.2 m rod under end torque $T=2GI(2.5)$,
the predicted equilibrium end rotation is $TL/(2GI)=0.5$ radians.
