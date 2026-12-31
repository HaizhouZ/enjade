# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Host source-row data and native launch binding."""

from collections.abc import Callable
from typing import NamedTuple

import cutlass

from enjade.backend import runtime as gpu


class SpatialSourceRows(NamedTuple):
    box: gpu.Tensor
    owner: gpu.Tensor
    joint_cols: gpu.Tensor
    mesh_ids: gpu.Tensor
    mesh_count: gpu.Tensor
    pairs: gpu.Tensor
    points: gpu.Tensor
    modes: gpu.Tensor
    joint_values: gpu.Tensor
    joint_bounds: gpu.Tensor
    caps: gpu.Tensor
    anchor: gpu.Tensor
    trial: gpu.Tensor
    geometry: gpu.Tensor
    coeff: gpu.Tensor
    soft: gpu.Tensor
    xyz: gpu.Tensor
    thickness: gpu.Tensor
    plane_mask: gpu.Tensor
    status: gpu.Tensor
    boxes: cutlass.Int32
    joints: cutlass.Int32
    capacity: cutlass.Int32
    ns: cutlass.Int32
    stride: cutlass.Int32
    gamma: cutlass.Float64
    allowance: cutlass.Float32
    push: cutlass.Float32
    has_plane_mask: cutlass.Boolean
    scalar_cloth: gpu.Tensor


class RowLaunch:
    """Keep tensor owners and packed views alive across conditional graph replay."""

    __slots__ = ("buffers", "grid", "inputs", "program")

    def __init__(
        self,
        program: Callable[..., None],
        *args: gpu.Tensor | cutlass.Numeric,
        blocks: int | cutlass.Int32 | None,
    ) -> None:
        self.program = program
        self.buffers = args
        self.inputs = tuple(
            x.cute_flat if isinstance(x, gpu.Tensor) else x for x in args
        )
        self.grid = () if blocks is None else (cutlass.Int32(blocks),)

    def __call__(self, *handles: int) -> None:
        stream = gpu.current_stream().native_handle
        self.program(
            *self.inputs, *(cutlass.Uint64(h) for h in handles), *self.grid, stream
        )
