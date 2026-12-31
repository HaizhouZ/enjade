"""CuTe Cosserat stepping and section-based Hybrid DAT contact."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cutlass

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fem_kernels

if TYPE_CHECKING:
    from enjade.core.budget import MeshBudget
    from enjade.core.data import IntegrationData


class SectionMotion:
    """Group endpoint inequalities before admitting motion on each ring."""

    def __init__(
        self,
        budget: MeshBudget,
        section: tuple[int, int, gpu.Tensor, int],
        g: IntegrationData[gpu.Tensor],
        plane: gpu.Tensor,
        count: gpu.Tensor,
        cols: gpu.Tensor,
        vals: gpu.Tensor,
        packed: gpu.Tensor,
        unit: gpu.Tensor,
        *,
        prefix: int | None = None,
        grid_samples: int = 0,
    ):
        n, k, self.ring, offset = section
        kernels = fem_kernels().rod.kernel
        shape = tuple(map(cutlass.Int32, (offset, n, k, budget.workers(n, threads=64))))
        self.project = gpu.BoundLaunch(
            kernels.motion,
            self.ring.cute_flat,
            g.anchor.cute_flat,
            g.displacement.cute_flat,
            *shape,
            g.status.cute_flat,
        )
        self.caps = gpu.BoundLaunch(kernels.caps, plane.cute_flat, *shape)
        args = count.cute_flat, cols.cute_flat, vals.cute_flat
        stride = cutlass.Int32(1 if grid_samples or prefix is not None else 3)
        if prefix is None:
            shape = (cutlass.Int32(offset - grid_samples), *shape[1:])
            self.merge = gpu.BoundLaunch(
                kernels.rows,
                *args,
                packed.cute_flat,
                cutlass.Int32(unit.numel()),
                stride,
                *shape,
            )
        else:
            # Scalar columns place moving bodies before marker fractions.
            shape = (cutlass.Int32(prefix + offset), *shape[1:])
            self.merge = gpu.BoundLaunch(kernels.pair_rows, *args, *shape)
            objective = packed[unit.numel() + 9 + prefix + offset :][: n * k].view(n, k)
            objective.fill_(0.0)
            objective[:, 0].fill_(float(k))
        self.scatter = gpu.BoundLaunch(kernels.accept, unit.cute_flat, stride, *shape)
