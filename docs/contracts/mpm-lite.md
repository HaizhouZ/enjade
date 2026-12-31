# MPM models and particle-grid transfers

MPM uses the [coupled resident solve](mpm-fem-contact.md). The grid owns
one compact velocity array. Prediction writes it first. After DAT accepts
the motion, the transfer overwrites it with the accepted grid velocities.
The World mass array is authoritative throughout the solve.

Cell slots 2 through 13 hold linear and affine momentum until nodal
prediction finishes. After the solve, those slots hold mean velocity and
its gradient. Mass, volume and constitutive moments remain available for
assembly. Bulk particles update deformation from the cell gradients.
Sheets and lines commit their frame and APIC gradient in the section
kernel. The common gather updates their position and velocity only.

Particle samples follow accepted DAT positions. Pressure-loaded fields and
bulk particles in multi-field transfers gather APIC velocity. Other point
velocities follow accepted displacement divided by the step duration.

Initialization computes masses, material parameters, transfer coefficients
and occupied bins on the GPU. CUDA Graph execution keeps material history,
failure flags and step counters on the device. Explicit snapshots check
finite positions, velocities and frames on the GPU and compute determinants
on demand for plastic materials.

See [MPM Lite](../math/mpm-lite.md) and [Sand](../math/mpm-sand.md).
