# Paired FEM shell interfaces

A bond joins two material triangles. It adds no collision geometry. Shell
elasticity, plasticity, vertex–triangle and edge–edge contact remain those
of the original simulator. Only the two adjacent plies contribute to each
interface. Multiple interfaces can share a ply. The interface is useful
for separation of liners with a distributed adhesive. It does not model a
corrugated web, pore pressure or individual fibre pullout.

## Kinematics and virtual work

Use the three corners of a triangle as quadrature points. Each has weight
$A/3$, where $A$ is the area of the **reference midpoint triangle**.
Let $E$ contain the two current midpoint edges as rows, and let $n$ be
their oriented unit normal. At each paired corner the initial connector
$d_0$ from the lower to the upper face fixes its tangential coordinates
$a$ and normal height $h$.

$$
a = d_0 E_0^T(E_0 E_0^T)^{-1}, \qquad
h = d_0\cdot n_0,\qquad
r = x^+ - x^- - a E - h n .
$$

The tangential term permits stress-free nested shell corners with offsets
along the surfaces. A common rigid rotation rotates $r$ with the faces.
The frozen-damage elastic potential at a corner is

$$
\Psi = \frac{A}{6} K(1-D)\|r\|^2 .
$$

In addition to the opposite connector forces, differentiating the energy
gives terms from the midpoint edges and the unit normal. For area vector
$c=E_1\times E_2$, use $\delta n=(I-nn^T)\delta c/\|c\|$. Both sides get
half of the midpoint contribution. This gives zero total internal force
and torque even under tangential loading. A fully failed pair of faces
has no common frame and contributes no force. Contact remains enabled.

## Irreversible failure

With $r_t=r-(r\cdot n)n$, store the peak effective separation

$$
s = \max_{\tau\le t}\sqrt{\|r_t(\tau)\|^2+
             \max(r(\tau)\cdot n(\tau),0)^2}.
$$

Pure compression of an intact interface is elastic and does not initiate
damage. The scalar model uses the same strength and toughness in shear and
opening. For stiffness $K$ in Pa/m, peak stress $\sigma$ in Pa and fracture
energy $G_c$ in J/m², let $s_0=\sigma/K$ and $s_f=2G_c/\sigma$. For
$s_0<s<s_f$ use

$$
D(s) = \frac{s_f}{s_f-s_0}(1-s_0/s).
$$

Below the interval damage is zero and above it damage is one. The area
under the monotone tensile traction curve is $G_c$. The force uses the
latest accepted configuration. The stored peak also includes the newly
accepted step, before any subsequent unloading.

## Topology and transfer

The FEM cutter already returns each child's parent and a matrix $B$
whose rows locate its corners in the parent. A material patch has a pair
of trace matrices $S^-, S^+$, initially identity. For each pair of child
faces clip the barycentric triangle by the six inequalities
$\lambda S^\pm (B^\pm)^{-1}\ge 0$. For each triangulated piece with
corners $P$ in the old patch, the new traces are

$$
S^\pm_{\rm new}=P S^\pm (B^\pm)^{-1}.
$$

This common subdivision changes interface quadrature only. Evaluating each
side at its trace and scattering forces through the transpose preserves
virtual work without welding the lips or introducing extra nodes. Verify
$\sum_P \det(P) P^T \mathbf{1} = \mathbf{1}$ for every original patch
before publishing the edit. Interpolate the corner **damage** by $P$, then
invert the softening law to recover peak history in its active interval.
This preserves the reference integral of piecewise linear damage. Direct
interpolation of the peak would distort that integral. The transfer alone
does not conserve thresholded fully detached area or elastic energy.
Subsequent opening and contact can change the damage.

Only changed rows of each transfer are retained. Edge tears preserve face
identity. Rod cuts and MPM repacking can change vertex offsets without
changing material faces. The host remaps the current vertex indices on
the next bind. Use `layer.rebind(system)` to inspect history immediately
after several edits without advancing time.

## Numerical scope

Initial plies must have matching connectivity and compatible winding.
The built-in law evaluates the explicit traction on CUDA. Each patch
writes its six vertex contributions separately in FP64. A stable ordering
of these contributions by vertex gives a fixed reduction order. The result
is added to the external command before conversion to the solver's FP32
force array. The original command is restored after the step. The accepted
peak separation is computed on CUDA and copied to the host for inspection
and remeshing. This does not ensure that the iterative solver, contacts or
the complete trajectory are deterministic. Custom laws use NumPy.

Resolve the time scale $\sqrt{\rho_A/K}$ for areal
density $\rho_A$ and check time refinement with the actual shell, loading
and contact settings. A captured individual CUDA solve is supported.
A captured sequence with no host updates omits the traction updates.
The layer owns its history. A mesh export alone cannot resume it.
Near-degenerate traces and vanishing midpoint normals on active faces
remain limitations. See [validation](../records/solid-status.md#分层壳与混合切割).
