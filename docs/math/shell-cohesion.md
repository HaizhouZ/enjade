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

The interface connects existing faces. Losing adhesion releases the
connector forces without splitting either shell or changing connectivity.

## Numerical scope

Initial plies must have matching connectivity and compatible winding.
The CuTe DSL kernels in `solver/cohesive.py` evaluate the explicit
traction and gather forces in separate passes. Each patch writes its
six vertex contributions separately in FP64. A stable ordering
of these contributions by vertex gives a fixed reduction order. The result
is added to the external command before conversion to the solver's FP32
force array. The original command is restored after the step. The accepted
peak separation stays on the GPU until requested for inspection.
This does not ensure that the iterative solver, contacts or
the complete trajectory are deterministic.

Resolve the time scale $\sqrt{\rho_A/K}$ for areal
density $\rho_A$ and check time refinement with the actual shell, loading
and contact settings. Captured scene steps include traction and damage updates.
The layer owns its history. A mesh export alone cannot resume it.
Near-degenerate traces and vanishing midpoint normals on active faces
remain limitations.
