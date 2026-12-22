# MPM Lite Usage & Status

The standalone grid VBD path has been removed. MPM constitutive models and particle-to-grid / grid-to-particle transfers live under `model/` and assemble directly into the shared BSR+PCG solver alongside FEM and rigid bodies. Build matching AOT kernels before running (see [Developer Builds](build.md)).

MPM contact uses the shared physical-force complementarity law: `fb` by default, or `ContactSettings(normal_form="minmap")`.

Contact sample points interpolate bilinearly from the four corners of a grid face while preserving initial geometric offsets. Elastic bodies use their input material surface; liquids and sand use particle contact sampling rather than occupied-voxel shells. Material gradients and history use Lite central transfers; in particle-contact mode, sample positions use DAT-accepted positions and velocities equal accepted displacement divided by `dt`.

See the [MPM Lite Contract](contracts/mpm-lite.md) and [MPM Lite Math](math/mpm-lite.md).
