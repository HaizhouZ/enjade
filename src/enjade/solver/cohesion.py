"""Deterministic CuTe assembly of paired shell interface forces."""

import cutlass
import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu


class Interface:
    def __init__(self, layer, storage=None, undo=None):
        from enjade.model.mesh import incidence
        from .lifecycle import topology_view

        if storage is None:
            storage = {}

        def scratch(name, shape, dtype=gpu.float32):
            return topology_view(storage, name, shape, dtype, undo=undo)

        self.pairs = layer._indices
        offsets, self.order = incidence(self.pairs, layer._size, scratch=scratch, slot="ply")
        self.rows = scratch("ply_intervals", (layer._size, 2), gpu.int32)
        self.rows[:, 0].copy_(offsets[:-1])
        self.rows[:, 1].copy_(offsets[1:])
        self.shape = layer._layout._shape
        self.geometry = layer._geometry_data
        n = len(self.pairs)
        self.peak = scratch("peak", (n, 3), "float64")
        if self.peak is not layer._peak:
            self.peak.copy_(layer._peak)
        self.values = topology_view(storage, "values", (n, 6, 3), "float64")
        self.error = topology_view(storage, "error", (1,), gpu.int32).zero_()
        self.size = layer._size
        self.extra = None
        # All geometry and history pointers remain stable until a topology rebind.
        from enjade.model.cohesion import CohesiveLaw

        if type(layer.law) is not CohesiveLaw:
            raise TypeError("Expected CohesiveLaw")
        from ._schedule.policy import MeshBudget

        budget = (layer.bound.mesh_budget if layer.bound is not None else
                  MeshBudget.device(gpu.device_properties(), 1))
        self.patch_workers = budget.workers(n)
        self.gather_workers = budget.workers(self.size)

    def evaluate(self, law, x, load=None, external=0.0, *, status=None):
        if (
            x.shape != (self.size, 3)
            or x.dtype not in ("float32", "float64")
            or not x.is_contiguous()
        ):
            raise ValueError("Expected contiguous floating-point shell positions")
        extra = None
        if load is not None:
            if (
                load.shape != x.shape
                or load.dtype != x.dtype
                or not load.is_contiguous()
            ):
                raise ValueError("Expected contiguous floating-point shell forces")
            if not np.isscalar(external) or external != 0:
                if self.extra is None:
                    self.extra = gpu.empty(x.shape, dtype="float64")
                self.extra.copy_(np.broadcast_to(external, x.shape))
                extra = self.extra
        self.error.zero_()
        kernels = programs().solver.cohesive
        double = x.dtype == "float64"
        stream = gpu.current_stream().native_handle
        shape = self.shape if self.shape is not None else self.geometry
        kernels.evaluate(double)(
            x.cute_flat, self.pairs.cute_flat, shape.cute_flat, self.geometry.cute_flat,
            self.peak.cute_flat, self.values.cute_flat, self.error.cute_flat,
            cutlass.Int32(len(self.pairs)), cutlass.Boolean(self.shape is not None),
            cutlass.Boolean(load is None), cutlass.Float64(law.stiffness),
            *map(cutlass.Float64, law.thresholds), cutlass.Int32(self.patch_workers), stream,
        )
        if load is not None:
            kernels.gather(double)(
                load.cute_flat, self.rows.cute_flat, self.order.cute_flat, self.values.cute_flat,
                (extra if extra is not None else self.geometry).cute_flat, self.error.cute_flat,
                cutlass.Boolean(extra is not None), cutlass.Int32(self.size),
                cutlass.Int32(self.gather_workers), stream,
            )
        if status is not None:
            kernels.latch(self.error.cute_flat, status.cute_flat, stream)
            return
        status = self.error.item()
        if status & 1:
            raise ValueError("Invalid cohesive triangle")
        if status & 2:
            raise ValueError("Nonfinite cohesive load")
