# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Graph-capturable factor setup for the resident mesh solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import cutlass

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels

if TYPE_CHECKING:
    from enjade.core.budget import MeshBudget
    from enjade.core.data import AssemblyData

    class MultihopInput(Protocol):
        @property
        def assembly(self) -> AssemblyData[gpu.Tensor]: ...
        @property
        def nodes(self) -> int: ...


# One cached factor block uses an index and three FP32 values per scalar row.
# Share these slot counts between the native export list and the grid scheduler.
FULL_FACTOR_SLOTS = 24
PAIRED_FACTOR_SLOTS = 12
PAIRED_LAYOUT = (6, 7)  # body width, forward factor width including the diagonal


class Multihop:
    def __init__(
        self,
        pcg: MultihopInput,
        radius: int,
        neighbors: int = 6,
        budget: MeshBudget | None = None,
    ) -> None:
        if budget is None:
            from enjade.core.budget import MeshBudget

            budget = MeshBudget.device(gpu.device_properties(), 1)
        a = pcg.assembly
        n = pcg.nodes
        if a.is_mpm or a.rhs.dtype != "float32" or a.body_dofs not in (6, 12):
            raise ValueError("Multihop requires the FP32 mesh solver")
        if not 1 <= radius <= 3:
            raise ValueError("Multihop supports search radii 1 to 3")
        if neighbors not in (6, 9):
            raise ValueError("Multihop requires six or nine neighbors")
        self.width = neighbors + 1
        # A status word followed by count, transpose count and columns per row.
        self.index = gpu.empty(1 + n * (66 + self.width), dtype=gpu.int32)
        # Factor blocks including the diagonal, followed by (residual, action, history image) per DOF.
        self.values = gpu.empty(n * (9 * self.width + 9))
        # Share 128-slot hash rows between setup phases. Compact rows
        # encode 15-bit IDs alongside the rounded edge priority.
        compact = neighbors == 6 and radius == 3 and n <= 32768
        self.workspace = gpu.empty(
            n * (267 + (32 if compact else 128)), dtype=gpu.int32
        )
        keys = self.workspace[: 128 * n]
        refs = self.workspace[128 * n : 256 * n]
        diag = self.workspace[256 * n : 267 * n].view("float32")
        extra = self.workspace[267 * n :]
        matrix = tuple(t.cute_flat for t in (keys, refs, diag, extra))
        shape = cutlass.Int32(n), cutlass.Int32(budget.warp_grid(n))
        kernels = solver_kernels().preconditioner.multihop_setup.kernel
        options = self.width, compact, radius == 3
        index, values = self.index.cute_flat, self.values.cute_flat
        soft, stride, depth = map(cutlass.Int32, (a.solver_soft, a.body_dofs, radius))
        self.unpack = gpu.BoundLaunch.from_arguments(
            kernels.solver_multihop_unpack(
                self.width, compact, radius == 3 and self.width == 7
            ),
            lambda: (
                a.rows.cute_flat,
                a.metadata.cute_flat,
                a.coefficients.cute_flat,
                a.inverse.cute_flat,
                a.diagnostic.cute_flat,
                index,
                *matrix,
                soft,
                stride,
                *shape,
            ),
        )
        self.factor = gpu.BoundLaunch.from_arguments(
            kernels.solver_multihop_factor(*options),
            lambda: (
                *matrix,
                a.coefficients.cute_flat,
                index,
                values,
                depth,
                *shape,
            ),
        )
        self.sort_reverse = gpu.BoundLaunch(
            solver_kernels().preconditioner.multihop_sort.kernel.solver_multihop_sort_reverse,
            index,
            cutlass.Int32(self.width),
            *shape,
        )
        self.assembly = a

    def cache_slots(self, blocks: int, sms: int) -> int:
        if blocks <= sms:
            return FULL_FACTOR_SLOTS
        if blocks <= 2 * sms and (self.assembly.body_dofs, self.width) == PAIRED_LAYOUT:
            return PAIRED_FACTOR_SLOTS
        return 0

    def build(self) -> None:
        self.index[:1].zero_()
        self.unpack()
        self.factor()
        self.sort_reverse()
