"""Unvalidated analytic contact row preparation for an explicitly owned graph.

The caller supplies current candidate/shape data and must pack all owner and
plane rows, certify the full LP, and gate publication. This helper is not a
Simulation backend and does not enable analytic collisions.
"""
from dataclasses import dataclass

import cutlass

from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field, ShapeField
from .cute_library import hybrid_programs


@dataclass(frozen=True, slots=True)
class AnalyticShapeViews:
    """Views into the existing per-world packed contact and integration data."""

    shapes: gpu.Tensor
    data: gpu.Tensor
    vertices: gpu.Tensor
    proxies: gpu.Tensor
    tags: gpu.Tensor
    shape_count: int

    @classmethod
    def from_packed(cls, integers, scalars, header, *, vertex_count):
        if len(integers.shape) != 1 or len(scalars.shape) != 1:
            raise ValueError("Expected flat packed analytic data")
        if len(header) <= max(Field.shape_geometry, Field.vertex_shape):
            raise ValueError("Missing packed analytic header")
        geometry, tags_offset, nv = int(header[Field.shape_geometry]), int(header[Field.vertex_shape]), int(vertex_count)
        if (geometry <= 0 or geometry > len(header)-ShapeField.size or tags_offset <= 0
                or nv < 0 or nv > 2147483647 // 2):
            raise ValueError("Invalid packed analytic metadata")
        count, nvertices = int(header[geometry+ShapeField.count]), int(header[geometry+ShapeField.vertices])
        if count < 1 or count > 2147483647 // 15 or nvertices < 0 or nvertices > 2147483647 // 3:
            raise ValueError("Invalid packed shape dimensions")

        def view(source, offset, length):
            if offset < 0 or length < 0 or offset > source.shape[0] or length > source.shape[0]-offset:
                raise ValueError("Packed analytic view exceeds its source")
            return source[offset:offset+length]

        return cls(
            shapes=view(integers, int(header[geometry+ShapeField.shapes]), 4*count),
            data=view(scalars, int(header[geometry+ShapeField.data]), 15*count),
            vertices=view(scalars, int(header[geometry+ShapeField.points]), 3*nvertices),
            proxies=view(integers, int(header[geometry+ShapeField.proxies]), count),
            tags=view(integers, tags_offset, 2*nv), shape_count=count,
        )


class AnalyticContactLaunch:
    """Prepare dense shape support jobs, select endpoints, and assemble rows."""

    def __init__(self, pairs, geometry, coeff, live, tags, shapes, shape_data,
                 shape_vertices, modes, owner, anchor, trial, soft, chord, cache,
                 status, *, pair_capacity, geometry_stride, soft_vertices, gamma,
                 rigid_margin):
        capacity = int(pair_capacity)
        stride = int(geometry_stride)
        ns = int(soft_vertices)
        if capacity < 1 or capacity > 2147483647 // 56 or stride < 3 or ns < 0:
            raise ValueError("Analytic contact dimensions exceed the Int32 workspace")
        tensors = (pairs, geometry, coeff, live, tags, shapes, shape_data, shape_vertices,
                   modes, owner, anchor, trial, soft, chord, cache, status)
        if any(len(t.shape) != 1 for t in tensors):
            raise ValueError("Analytic contact buffers must be flat tensors")
        nv, nb = owner.shape[0], anchor.shape[0] // 12
        if stride > 2147483647 // capacity or nv > 2147483647 // 12 or nb > 2147483647 // 36:
            raise ValueError("Analytic contact indexing exceeds Int32")
        if (ns > nv or pairs.shape[0] < 5*capacity or geometry.shape[0] < stride*capacity
                or coeff.shape[0] < 8*capacity or live.shape[0] < 1 or tags.shape[0] < 2*nv
                or shapes.shape[0] % 4 or shape_data.shape[0] < 15*(shapes.shape[0]//4)
                or shape_vertices.shape[0] % 3 or modes.shape[0] < 36*nb
                or anchor.shape[0] % 12 or trial.shape[0] < 12*nb or soft.shape[0] < 3*ns
                or chord.shape[0] < 3*nv or cache.shape[0] < 12*(nv-ns) or status.shape[0] < 3):
            raise ValueError("Inconsistent analytic contact buffers")
        self.buffers = []

        def alloc(n, dtype="int32"):
            value = gpu.empty((n,), dtype=dtype)
            self.buffers.append(value)
            return value

        def bind(fn, *args):
            return gpu.BoundLaunch(fn, *(v.as_cute(0) if isinstance(v, gpu.Tensor) else v for v in args))

        id_capacity = 4*capacity
        blocks = max(1, (id_capacity+127)//128)
        self.shape_ids, directions = alloc(2*capacity), alloc(6*capacity, "float32")
        upper = alloc(8*capacity, "float64")
        prefix, keep, totals, offsets = alloc(id_capacity), alloc(id_capacity), alloc(blocks), alloc(blocks)
        self.ids, self.count = alloc(id_capacity), alloc(1)
        self.columns = alloc(14*id_capacity)
        self.values, self.bounds = alloc(14*id_capacity, "float64"), alloc(id_capacity, "float64")
        a = hybrid_programs().assembly
        i, d = cutlass.Int32, cutlass.Float64
        self.jobs = bind(a.analytic_support_jobs, pairs, geometry, tags, live, self.shape_ids,
                         directions, status, i(capacity), i(stride))
        self.support = bind(a.analytic_mode_support, shapes, shape_data, shape_vertices, self.shape_ids,
                            directions, modes, upper, status, i(2*capacity))
        self.select = bind(a.select_analytic_endpoints, pairs, geometry, coeff, chord, owner, anchor, trial,
                           self.shape_ids, upper, live, prefix, keep, totals, offsets, self.ids, self.count,
                           status, i(ns), i(capacity), i(id_capacity), i(stride), d(gamma), d(rigid_margin))
        self.rows = bind(a.analytic_endpoint_rows, self.ids, self.count, pairs, geometry, coeff, anchor, trial,
                         owner, soft, cache, self.shape_ids, upper, self.columns, self.values, self.bounds,
                         status, i(id_capacity), i(ns), i(stride), d(gamma), d(rigid_margin))

    def enqueue(self):
        self.jobs()
        self.support()
        self.select()
        self.rows()


class AnalyticPlaneSupportLaunch:
    """Prepare shape/plane support bounds; the caller owns all plane rows."""

    def __init__(self, shapes, shape_data, shape_vertices, plane_table, anchor,
                 modes, status, *, shape_count, plane_count, plane_stride):
        ns, np, stride = int(shape_count), int(plane_count), int(plane_stride)
        if ns < 1 or np < 1 or stride < 8 or ns > 2147483647 // np:
            raise ValueError("Invalid shape/plane dimensions")
        jobs = ns*np
        if jobs > 2147483647 // 4 or ns > 2147483647 // 15 or stride > 2147483647 // np:
            raise ValueError("Shape/plane support indexing exceeds Int32")
        tensors = (shapes, shape_data, shape_vertices, plane_table, anchor, modes, status)
        if any(len(t.shape) != 1 for t in tensors):
            raise ValueError("Shape/plane buffers must be flat tensors")
        nb = anchor.shape[0] // 12
        if (nb > 2147483647 // 36 or anchor.shape[0] % 12 or shapes.shape[0] < 4*ns
                or shape_data.shape[0] < 15*ns or shape_vertices.shape[0] % 3
                or plane_table.shape[0] < np*stride or modes.shape[0] < 36*nb
                or status.shape[0] < 3):
            raise ValueError("Inconsistent shape/plane support buffers")
        self.buffers = []

        def alloc(n, dtype="int32"):
            value = gpu.empty((n,), dtype=dtype)
            self.buffers.append(value)
            return value

        def bind(fn, *args):
            return gpu.BoundLaunch(fn, *(v.as_cute(0) if isinstance(v, gpu.Tensor) else v for v in args))

        self.shape_ids, directions = alloc(jobs), alloc(3*jobs, "float32")
        pose_modes = alloc(36*nb, "float64")
        self.pose_upper, self.move_upper = alloc(4*jobs, "float64"), alloc(4*jobs, "float64")
        a, i = hybrid_programs().assembly, cutlass.Int32
        self.prepare = bind(a.analytic_plane_inputs, plane_table, anchor, self.shape_ids, directions,
                            pose_modes, status, i(ns), i(np), i(stride), i(nb))
        self.pose = bind(a.analytic_mode_support, shapes, shape_data, shape_vertices, self.shape_ids,
                         directions, pose_modes, self.pose_upper, status, i(jobs))
        self.motion = bind(a.analytic_mode_support, shapes, shape_data, shape_vertices, self.shape_ids,
                           directions, modes, self.move_upper, status, i(jobs))

    def enqueue(self):
        self.prepare()
        self.pose()
        self.motion()


class AnalyticPlaneRowsLaunch:
    """Append shape/plane rows after an existing packed row producer.

    The existing live count is both the append position and the gated output.
    Callers must avoid duplicate plane constraints and certify all packed rows.
    This internal binding has not been device or numerically validated.
    """

    def __init__(self, shapes, shape_data, shape_vertices, proxies, plane_table,
                 anchor, trial, modes, thickness, mask, caps, live, status,
                 bases, values, bounds, *, shape_count, plane_count, plane_stride,
                 soft_vertices, has_mask, gamma, allowance, push):
        ns, np, stride, soft = map(int, (shape_count, plane_count, plane_stride, soft_vertices))
        if soft < 0 or soft > 2147483647 // 3:
            raise ValueError("Invalid soft vertex count")
        flat = (proxies, trial, thickness, mask, caps, live, status, bounds)
        if any(len(t.shape) != 1 for t in flat):
            raise ValueError("Expected flat plane row inputs")
        capacity = bounds.shape[0]
        if (capacity < 1 or capacity > 2147483647 // 14 or len(bases.shape) != 2
                or bases.shape != (capacity, 2) or values.shape != (14, capacity)
                or live.shape != (1,) or status.shape[0] < 3 or proxies.shape[0] < ns
                or trial.shape != anchor.shape or anchor.shape[0] % 12
                or 3*soft+7*(anchor.shape[0]//12) > 2147483647
                or caps.shape[0] < 3*soft+7*(anchor.shape[0]//12)
                or (ns > 0 and np > 0 and ns*np > capacity)):
            raise ValueError("Inconsistent shape/plane row buffers")
        if has_mask and mask.shape[0] < thickness.shape[0]:
            raise ValueError("Plane mask must cover every collision thickness")
        self.support = AnalyticPlaneSupportLaunch(shapes, shape_data, shape_vertices, plane_table,
                                                  anchor, modes, status, shape_count=ns,
                                                  plane_count=np, plane_stride=stride)
        i, d = cutlass.Int32, cutlass.Float64
        args = (shapes, proxies, plane_table, anchor, trial, thickness, mask, caps,
                self.support.pose_upper, self.support.move_upper, status, bases, values, bounds)
        cute_args = tuple(t.as_cute(len(t.shape)-1) for t in args)
        self.append = gpu.BoundLaunch(hybrid_programs().assembly.analytic_plane_rows, *cute_args,
            i(ns), i(np), i(stride), live.as_cute(0), i(soft), i(bool(has_mask)), i(capacity),
            d(gamma), d(allowance), d(push))

    def enqueue(self):
        self.support.enqueue()
        self.append()
