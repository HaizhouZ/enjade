"""CUDA graph bindings for the solid MPM factored grid operator."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, SupportsFloat, SupportsIndex

from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import mpm_kernels, shell_kernels

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from cutlass import cute
    from numpy.typing import DTypeLike

    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import SectionParticles
    from enjade.core.data import AssemblyData, MPMGridData
    from enjade.domains.mpm.particles import MPMAlgo, MPMMaterial, MPMPaper, MPMRod

    class ScratchAllocator(Protocol):
        def __call__(
            self,
            name: str,
            shape: gpu.Shape,
            dtype: DTypeLike = gpu.float32,
            *,
            sparse: bool = False,
            preserve: bool = False,
        ) -> gpu.Tensor: ...


def _material_scalar(law: MPMMaterial, name: str) -> float:
    value: object = getattr(law, name, 0.0)
    if value is None:
        return 0.0
    if not isinstance(value, SupportsFloat):
        raise TypeError(f"Material parameter {name} must be numeric")
    return float(value)


class SectionReturn:
    """Local section state for one material interval on the common APIC grid."""

    span: slice
    law: MPMPaper | MPMRod
    rod: bool
    strain: gpu.Tensor
    plastic: gpu.Tensor
    load: gpu.Tensor
    drift: gpu.Tensor
    omega: gpu.Tensor
    torque: gpu.Tensor
    arclength: npt.NDArray[np.float64]

    def __init__(self, m: MPMAlgo, span: slice, law: MPMPaper | MPMRod) -> None:
        import numpy as np

        from enjade.domains.mpm.particles import MPMRod

        self.span = span
        self.law = law
        self.rod = isinstance(law, MPMRod)
        with allow_host_comm(
            reason="Build the host reference frame for the initial material samples"
        ):
            x = m.x[span].numpy().astype(float)
        if self.rod:
            from enjade.core.layout.cosserat import reference_frames

            if len(x) < 2 or np.any(np.linalg.norm(np.diff(x, axis=0), axis=1) == 0):
                raise ValueError("Expected distinct consecutive rod samples")
            frame = reference_frames(x)
            self.arclength = np.r_[
                0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))
            ]
        else:
            if len(x) < 3:
                raise ValueError("Expected a planar paper patch")
            _, scale, axes = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
            if (
                scale[1] <= np.finfo(np.float32).eps * scale[0]
                or scale[2] > 1.0e-4 * scale[0]
            ):
                raise ValueError("Expected a flat sheet")
            normal = axes[2]
            u: npt.NDArray[np.float64] = np.eye(3)[np.argmin(abs(normal))]
            u -= normal * (u @ normal)
            u /= np.linalg.norm(u)
            frame = np.stack((u, np.cross(normal, u), normal), axis=1)
            frame = np.broadcast_to(frame, (len(x), 3, 3))
        m.F[span].copy_(np.ascontiguousarray(frame.reshape(-1, 9), dtype="f"))
        self.strain = gpu.zeros((len(x), 6))
        self.plastic = self.strain[:0] if self.rod else gpu.zeros_like(self.strain)
        self.load = gpu.zeros_like(m.x[span])
        self.drift = gpu.zeros_like(self.load)
        self.omega = gpu.zeros_like(self.load)
        self.torque = gpu.zeros_like(self.load)
        self._initial = tuple(
            (a, a.clone())
            for a in (
                self.strain,
                self.plastic,
                self.drift,
                self.omega,
                self.torque,
                self.load,
            )
            if len(a)
        )

    @property
    def contact_width(self) -> float:
        from enjade.domains.mpm.particles import MPMPaper, MPMRod

        if self.rod:
            assert isinstance(self.law, MPMRod)
            return -self.law.radius
        assert isinstance(self.law, MPMPaper)
        return self.law.thickness * 0.5

    @property
    def wave_speed(self) -> float:
        return (self.law.young * self.law.density) ** 0.5

    def bind(
        self,
        m: SectionParticles,
        g: MPMGridData[gpu.Tensor],
        d: AssemblyData[gpu.Tensor],
        budget: MeshBudget,
        scratch: ScratchAllocator,
        positions: gpu.Tensor,
        cells: gpu.Tensor,
        tangent: gpu.Tensor,
    ) -> tuple[
        gpu.BoundLaunch,
        tuple[Callable[[], gpu.Tensor | None], ...],
        gpu.BoundLaunch,
        gpu.BoundLaunch,
    ]:
        law, cfg, span = self.law, m.settings, self.span
        predictor, kernel = shell_kernels()
        n = len(self.strain)
        workers = budget.workers(n)
        residual = scratch(f"section_residual_{span.start}", (n, 3))
        prepare = gpu.BoundLaunch(
            predictor.predict,
            workers,
            *(t.cute_flat for t in (m.v[span], m.mass[span], self.load, residual)),
            cfg.dt,
            cfg.spacing,
        )
        normals = (
            m.mass[:0]
            if self.rod
            else scratch(f"sheet_normals_{span.start}", (m.nodes, 3))
        )
        fields = (
            m.x[span],
            m.v[span],
            m.F[span],
            self.drift,
            self.omega,
            self.torque,
            m.G[span],
            m.mass[span],
            m.volume[span],
            g.grid_ids,
            g.mapped[self.span],
            normals,
            m.embedding_state.weights[self.span],
            positions,
            self.strain,
            self.plastic,
            residual,
            cells,
            tangent,
            d.rhs,
            d.inverse,
            m.status,
        )

        from enjade.domains.mpm.particles import MPMPaper, MPMRod

        if self.rod:
            assert isinstance(law, MPMRod)
            thickness, yield_ratio = law.radius, 0.0
        else:
            assert isinstance(law, MPMPaper)
            thickness, yield_ratio = (
                law.thickness,
                (law.yield_stress or 0.0) / law.young,
            )

        def call(stage: int) -> gpu.BoundLaunch:
            return gpu.BoundLaunch(
                kernel.strain(stage, self.rod),
                budget.workers(n, 32),
                *(t.cute_flat for t in fields),
                cfg.dt,
                d.body_dofs,
                cfg.nodes,
                cfg.spacing,
                law.young,
                law.poisson,
                thickness,
                yield_ratio,
            )

        project = () if self.rod else (normals.zero_, call(2))
        return prepare, project, call(0), call(1)

    def reset_pairs(self) -> tuple[tuple[gpu.Tensor, gpu.Tensor], ...]:
        return self._initial


class StableReturn:
    """Commit signed elastic history before any frictional return mapping."""

    def __init__(
        self, m: MPMAlgo, blocks: list[tuple[slice, MPMMaterial, gpu.Tensor]]
    ) -> None:
        from enjade.domains.mpm.particles import PLASTIC_LAWS, MPMClay

        self.skip = gpu.zeros(len(m.F), dtype=gpu.int32, device="cuda")
        self.regions: list[
            tuple[
                int,
                cute.Tensor,
                cute.Tensor,
                cute.Tensor,
                cute.Tensor,
                cute.Tensor,
                int,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                cute.Tensor,
            ]
        ] = []
        for span, law, params in blocks:
            assert span.start is not None and span.stop is not None
            plastic = isinstance(law, PLASTIC_LAWS)
            volume = m.plastic_volume[span] if plastic else m.mass[:0]
            accumulated = m.accumulated[span] if plastic else m.mass[:0]
            if not isinstance(span.start, SupportsIndex) or not isinstance(
                span.stop, SupportsIndex
            ):
                raise TypeError("Material region bounds must be integers")
            start, stop = span.start.__index__(), span.stop.__index__()
            limit = (
                -law.yield_strain
                if isinstance(law, MPMClay)
                else _material_scalar(law, "compression")
            )
            self.regions.append(
                (
                    stop - start,
                    m.F[span].cute_flat,
                    params.cute_flat,
                    volume.cute_flat,
                    self.skip[span].cute_flat,
                    accumulated.cute_flat,
                    int(plastic),
                    limit,
                    _material_scalar(law, "tension"),
                    _material_scalar(law, "pressure_slope"),
                    _material_scalar(law, "work_hardening"),
                    _material_scalar(law, "tensile_limit"),
                    _material_scalar(law, "dilatancy"),
                    _material_scalar(law, "compression_limit"),
                    m.status.cute_flat,
                )
            )

    def bind(self, budget: MeshBudget, *, prepare: bool) -> tuple[gpu.BoundLaunch, ...]:
        kernel = mpm_kernels().mpm_constitutive.kernel.stable_return(prepare)
        return tuple(
            gpu.BoundLaunch(kernel, budget.workers(n), *args)
            for n, *args in self.regions
        )
