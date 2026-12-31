# Area weighting for shell contact

Set `ContactSettings.reference_area` to a positive area $A_*$ to apportion
shell response across contact rows. The default zero disables weighting.
A vertex $i$ owns one third of the rest area of each incident triangle,
$A_i=\sum_{T\ni i}A_T/3$.

## Partition a vertex's area

For row $e$, let $b_{ei}=|w_{ei}|$. Group the live rows at $i$ by opposing
surface and by the side of the sheet receiving the reaction. The side test
uses the current normal of the first incident triangle. For nonzero
participation, let $G_i(e)$ denote the group containing $e$.

$$
A_e=c_e\sum_{i\in e,\ {\rm soft}}
 A_i\frac{b_{ei}}{\sum_{j\in G_i(e)} b_{ji}}.
$$

$c_e=1$ for soft against rigid and $1/2$ when both sides contribute soft
vertices. A soft plane row uses $A_i$. Pure rigid rows keep unit weight.
Within a group the fractions for one vertex sum to one. Two identical
rows split that vertex's share equally. A retained row with zero force
still participates in the sum.

## Apply the weight once

Let $\omega_e=A_e/A_*$. With stored force $\lambda_e$, the integrated
force is $\omega_e\lambda_e$. This changes the compliance expressed in
stored units. For a physical compliance $s_j$ the same displacement is

$$
s_j(\omega_e\lambda_{ej})=(\omega_e s_j)\lambda_{ej}.
$$

1. Evaluate the [normal and tangential laws](fb-physical-force.md) with
   directional compliances $\omega_e s_j$ and the stored history.
2. Multiply the resulting intercept and curvature by $\omega_e$ when
   publishing the physical response. The friction coefficient stays fixed.
3. Recover and project in physical force units. Convert the recovered
   force back to stored units for the next update.

The weights are fixed for a linear solve. Repartitioning can change the
integrated load at the next assembly. The weights do not enter the
geometric inequalities in [DAT](dual-state-dat.md).

The current trial line search rejects reference-area contact on soft
meshes. Keep `linesearch=False` with this option.

**Implementation.** `interactions/contact/contact_area.py` partitions live rows and
publishes the weighted response. `interactions/contact/recovery.py` converts forces back
to storage units. `World.contact_snapshot` exports physical loads.
