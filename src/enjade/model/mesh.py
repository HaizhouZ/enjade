"""Device model preparation; only explicit inputs and capacity metadata cross host."""

from __future__ import annotations

import math
from typing import Generic, TypeVar

import numpy as np
import cuda.bindings.driver as cuda


from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.common import prepare as device
from enjade.common import runtime as gpu


class NonmanifoldEdge(ValueError):
    """More than two incident faces would share a surface edge."""


class SurfaceTopologyAlgo:
    positions: gpu.Tensor
    triangles: gpu.Tensor
    keys: gpu.Tensor
    representatives: gpu.Tensor
    inverse: gpu.Tensor
    metadata: gpu.Tensor
    output_positions: gpu.Tensor
    output_triangles: gpu.Tensor
    spacing: float

    def __init__(
        self, *, positions=None, triangles=None, keys=None, metadata=None, spacing=0.0
    ):
        if positions is not None:
            if triangles is None or keys is None or metadata is None:
                raise ValueError("Surface topology requires triangles, keys and metadata")
            self.positions, self.triangles = positions, triangles
            self.keys, self.metadata, self.spacing = keys, metadata, spacing


MeshTensor = TypeVar("MeshTensor")


class MeshGeometryData(StateRecord, Generic[MeshTensor], lifetime=Lifetime.WORLD):
    tri_indices: MeshTensor
    tet_indices: MeshTensor
    tri_poses: MeshTensor
    tri_areas: MeshTensor
    edge_indices: MeshTensor
    edge_rest_angle: MeshTensor
    edge_rest_length: MeshTensor
    tet_poses: MeshTensor

    def __init__(self, *, tri_indices=None, tet_indices=None):
        if tri_indices is not None:
            self.tri_indices = tri_indices
        if tet_indices is not None:
            self.tet_indices = tet_indices

class MeshGeometryAlgo(Generic[MeshTensor]):
    data: MeshGeometryData[MeshTensor]

    def __init__(self, data=None):
        self.data = MeshGeometryData() if data is None else data


    def prepare(self: MeshGeometryAlgo[np.ndarray | gpu.Tensor], q, *, omit_nonmanifold_hinges=False):
        q = tensor(q, gpu.float32)
        triangles = tensor(self.data.tri_indices, gpu.int32)
        tets = tensor(self.data.tet_indices, gpu.int32)
        count = len(triangles)
        error = gpu.zeros(1, dtype=gpu.int32)
        if count:
            metadata = gpu.zeros(1, dtype=gpu.int32)
            keys = mesh_edge_keys(triangles)
            reps, inverse = device.unique(keys, metadata, 0)
            edges = int(metadata.numpy()[0])
            reps = reps[:edges]
            first_keys = gpu.empty((edges, 1), dtype=gpu.uint32)
            programs().model.preparation.incidence_keys(reps.as_cute(0), first_keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream))
            permutation = device.order(first_keys)
            second = gpu.zeros((edges, 2), dtype=gpu.int32)
            result = gpu.empty((edges, 4), dtype=gpu.int32)
            kernels = programs().model.preparation
            kernels.mesh_edge_second(
                reps.as_cute(0), inverse.as_cute(0), second.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
            )
            kernels.mesh_edge_publish(
                triangles.as_cute(1), reps.as_cute(0), permutation.as_cute(0), second.as_cute(1), result.as_cute(1), error.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        else:
            edges = 0
            result = gpu.empty((0, 4), dtype=gpu.int32)
        self.data.tri_indices = triangles
        self.data.tet_indices = tets
        self.data.edge_indices = result
        self.data.tri_poses = gpu.empty((count, 2, 2))
        self.data.tri_areas = gpu.empty(count)
        self.data.edge_rest_length = gpu.empty(edges)
        self.data.edge_rest_angle = gpu.empty(edges)
        self.data.tet_poses = gpu.empty((len(tets), 3, 3))
        if max(count, edges, len(tets)):
            programs().model.preparation.mesh_reference(
                q.as_cute(1), error.as_cute(0), self.data.tri_indices.as_cute(1), self.data.tri_poses.as_cute(2), self.data.tri_areas.as_cute(0), self.data.edge_indices.as_cute(1), self.data.edge_rest_length.as_cute(0), self.data.edge_rest_angle.as_cute(0), self.data.tet_indices.as_cute(1), self.data.tet_poses.as_cute(2), cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        status = int(error.numpy()[0])
        if omit_nonmanifold_hinges:
            # mesh_edge_publish already leaves the second opposite vertex unset
            # for an ambiguous hinge. The triangles and collision edge remain.
            status &= ~1
        if status & 1:
            raise NonmanifoldEdge("Nonmanifold surface edge")
        if status & 4:
            raise ValueError("Degenerate rest triangle")
        for bit, message in (
            (2, "Surface winding must be consistent"),
            (8, "Tetrahedra require positive nonzero rest volume"),
        ):
            if status & bit:
                raise ValueError(message)
        return self.data


def tensor(value, dtype=None):
    if isinstance(value, gpu.Tensor):
        if dtype is None or np.dtype(value.dtype) == np.dtype(dtype):
            return value
        result = gpu.empty(value.shape, dtype=dtype)
        if value.numel():
            source, target = np.dtype(value.dtype), np.dtype(dtype)
            casts = programs().common.storage.cast
            if source == np.float64 and target == np.float32:
                cast = casts.float64.float32
            elif source == np.float32 and target == np.float64:
                cast = casts.float32.float64
            elif source == np.int64 and target == np.int32:
                cast = casts.int64.int32
            elif source == np.int32 and target == np.float32:
                cast = casts.int32.float32
            elif source == np.int32 and target == np.uint16:
                cast = casts.int32.uint16
            elif source == np.int32 and target == np.uint32:
                cast = casts.int32.uint32
            else:
                raise TypeError(f"Unsupported storage conversion: {source} to {target}")
            source_view, target_view = value.view(-1), result.view(-1)
            cast(source_view.cute_pointer,
                 target_view.cute_pointer,
                 source_view.numel(), source_view.strides[0], target_view.strides[0],
                 cuda.CUstream(gpu.current_stream().cuda_stream))
        return result
    return gpu.tensor(value, dtype=dtype)


def concatenate(values, axis=0):
    if axis != 0:
        raise ValueError("Model concatenation uses the leading dimension")
    return gpu.cat([tensor(v) for v in values])


def scale(value, factor):
    result = tensor(value, gpu.float32).clone()
    if result.numel():
        flat = result.view(-1)
        programs().model.preparation.scale.float32(flat.as_cute(0), float(factor), cuda.CUstream(gpu.current_stream().cuda_stream))
    return result


def arange(n, *, reverse=False):
    result = gpu.empty(n, dtype=gpu.int32)
    if n:
        programs().common.storage.range(
            result.cute_pointer, n, result.strides[0],
            int(reverse), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return result


def incidence(rows, n):
    rows = tensor(rows, gpu.int32)
    if not rows.numel():
        return gpu.zeros(n + 1, dtype=gpu.int32), gpu.empty(0, dtype=gpu.int32)
    keys = gpu.empty((rows.numel(), 1), dtype=gpu.uint32)
    flat = rows.view(-1)
    programs().model.preparation.incidence_keys(flat.as_cute(0), keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream))
    permutation = device.order(keys)
    offsets = gpu.zeros(n + 1, dtype=gpu.int32)
    programs().model.preparation.incidence_offsets(flat.as_cute(0), offsets.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
    offsets = device.scan(offsets)
    # Negative indices sort to the end and are unreachable through offsets.
    return offsets, permutation


def mesh_edge_keys(triangles):
    """Encode directed triangle edges for the shared GPU topology builders."""
    keys = gpu.empty((3 * len(triangles), 2), dtype=gpu.uint32)
    if len(triangles):
        programs().model.preparation.surface_keys(
            triangles.as_cute(1), keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return keys


def validate_into(value, error, lower, upper, binary=0):
    if lower > upper or lower == float("inf") or upper == float("-inf"):
        error[0] = 1
        return
    dtype = np.dtype(value.dtype)
    kernels = programs().model.preparation
    if np.issubdtype(dtype, np.integer):
        minimum, maximum = -(1 << 63), (1 << 63) - 1
        low = minimum if lower == float("-inf") else max(minimum, math.ceil(lower))
        high = maximum if upper == float("inf") else min(maximum, math.floor(upper))
        if low > maximum or high < minimum:
            error[0] = 1
            return
        if dtype == np.int32:
            selected = kernels.validate_integer.int32
        elif dtype == np.int64:
            selected = kernels.validate_integer.int64
        else:
            raise TypeError("Unsupported integer validation dtype")
        value = value.contiguous().view(-1)
        selected(
            value.as_cute(0), error.as_cute(0), low, high, binary,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    else:
        value = tensor(value, gpu.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            low, high = np.float32(lower), np.float32(upper)
        if float(low) < lower:
            low = np.nextafter(low, np.float32("inf"))
        if float(high) > upper:
            high = np.nextafter(high, np.float32("-inf"))
        value = value.contiguous().view(-1)
        kernels.validate.float32(
            value.as_cute(0), error.as_cute(0), float(low), float(high), binary,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )


def validate_array(value, *, lower=float("-inf"), upper=float("inf")):
    value = tensor(value)
    if not value.numel():
        return
    error = gpu.zeros(1, dtype=gpu.int32)
    validate_into(value, error, lower, upper)
    if int(error.numpy()[0]):
        raise ValueError("Invalid model array: nonfinite or out of range")


def offset_indices(rows, offset):
    rows = tensor(rows, gpu.int32)
    result = gpu.empty_like(rows)
    if not len(rows):
        return result
    programs().model.preparation.offset_indices(rows.as_cute(1), result.as_cute(1), offset, cuda.CUstream(gpu.current_stream().cuda_stream))
    return result


def rigid_edges(triangles, offset):
    triangles = tensor(triangles, gpu.int32)
    if not len(triangles):
        return gpu.empty((0, 4), dtype=gpu.int32)
    keys = mesh_edge_keys(triangles)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    reps, _ = device.unique(keys, metadata, 0)
    count = int(metadata.numpy()[0])
    result = gpu.empty((count, 4), dtype=gpu.int32)
    reps = reps[:count]
    programs().model.preparation.rigid_edges(
        keys.as_cute(1), reps.as_cute(0), result.as_cute(1), offset,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return result


def _lumped_mass(q, elements, density, kernel):
    """Accumulate incident element masses in stable vertex order on device."""
    validate_array(elements, lower=0, upper=len(q) - 1)
    offsets, entries = incidence(elements, len(q))
    mass = gpu.empty(len(q))
    kernel(
        q.as_cute(1), elements.as_cute(1), offsets.as_cute(0), entries.as_cute(0),
        mass.as_cute(0), float(density), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    validate_array(mass, lower=1e-45)
    return mass


def shell_mass(q, faces, density):
    return _lumped_mass(tensor(q, "float32"), tensor(faces, gpu.int32), density,
                       programs().model.preparation.shell_mass)


def solid_mass(q, tets, density):
    preparation = programs().model.preparation
    if not hasattr(preparation, "solid_mass"):
        raise RuntimeError("Rebuild EnJade native artifacts for tetrahedral density support")
    return _lumped_mass(q, tets, density, preparation.solid_mass)


def gather(value, order):
    value, order = tensor(value), tensor(order, gpu.int32)
    shape = (len(order), *value.shape[1:])
    result = gpu.empty(shape, dtype=value.dtype)
    if not result.numel():
        return result
    if np.dtype(value.dtype) == np.float32:
        gather_kernel = programs().common.storage.gather.float32
    elif np.dtype(value.dtype) == np.int32:
        gather_kernel = programs().common.storage.gather.int32
    else:
        raise TypeError(f"Unsupported gather dtype: {value.dtype}")
    source_view = value.view(len(value), -1)
    target_view = result.view(len(order), -1)
    gather_kernel(
        source_view.cute_pointer,
        order.cute_pointer,
        target_view.cute_pointer,
        source_view.shape[0], source_view.shape[1], order.shape[0],
        source_view.strides[0], source_view.strides[1], order.strides[0],
        target_view.strides[0], target_view.strides[1],
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return result


def equal(first, second):
    first, second = tensor(first), tensor(second)
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if not first.numel():
        return True
    error = gpu.zeros(1, dtype=gpu.int32)
    if np.dtype(first.dtype) == np.float32:
        selected_program = programs().model.preparation.equal.float32
    elif first.dtype == gpu.int32:
        selected_program = programs().model.preparation.equal.int32
    else:
        raise TypeError("Unsupported storage dtype")
    first, second = first.contiguous().view(-1), second.contiguous().view(-1)
    selected_program(
        first.as_cute(0), second.as_cute(0), error.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return not int(error.numpy()[0])


def select_rows(rows, mask):
    rows, mask = tensor(rows), tensor(mask, gpu.int32)
    if not len(rows):
        return rows
    prefix = device.scan(mask)
    metadata = gpu.zeros(4, dtype=gpu.int32)
    order = gpu.empty(len(mask), dtype=gpu.int32)
    programs().model.preparation.pack_vertices(mask.as_cute(0), prefix.as_cute(0), order.as_cute(0), metadata.as_cute(0), 0, cuda.CUstream(gpu.current_stream().cuda_stream))
    count = int(metadata.numpy()[0])
    return gather(rows, order[:count])


def sum_value(value):
    value = tensor(value, gpu.float32).contiguous().view(-1)
    if not value.numel():
        return 0.0
    while len(value) > 1:
        result = gpu.empty((len(value) + 127) // 128, dtype="float32")
        programs().model.preparation.sum.float32(
            value.as_cute(0), result.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        value = result
    return float(value.numpy()[0])


def translate(q, position):
    q = tensor(q, "float32")
    result = gpu.empty_like(q)
    translation = tensor(position, "float32")
    programs().model.preparation.translate(
        q.as_cute(1), translation.as_cute(0), result.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return result


def tet_boundary(tets):
    tets = tensor(tets, gpu.int32)
    faces = gpu.empty((4 * len(tets), 3), dtype=gpu.int32)
    keys = gpu.empty(faces.shape, dtype=gpu.uint32)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    flags = gpu.zeros(len(faces), dtype=gpu.int32)
    error = gpu.zeros(1, dtype=gpu.int32)
    programs().model.preparation.tet_boundary_faces(
        tets.as_cute(1), faces.as_cute(1), keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    reps, inverse = device.unique(keys, metadata, 0)
    count = int(metadata.numpy()[0])
    counts = gpu.zeros(count, dtype=gpu.int32)
    kernels = programs().model.preparation
    kernels.tet_boundary_count(
        inverse.as_cute(0), counts.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    kernels.tet_boundary_keep(
        reps.as_cute(0), inverse.as_cute(0), counts.as_cute(0), flags.as_cute(0), error.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    if int(error.numpy()[0]):
        raise ValueError("Nonmanifold tetrahedral boundary")
    return select_rows(faces, flags)


def broadcast(values, rows, dtype=gpu.float32):
    values = tensor(values, dtype).view(-1)
    result = gpu.empty((rows, len(values)), dtype=dtype)
    if rows:
        if np.dtype(dtype) == np.float32:
            selected_program = programs().model.preparation.broadcast.float32
        elif dtype == gpu.int32:
            selected_program = programs().model.preparation.broadcast.int32
        else:
            raise TypeError("Unsupported storage dtype")
        selected_program(
            values.as_cute(0), result.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return result


def pins(n, values):
    flags = gpu.ones(n, dtype=gpu.int32)
    values = tensor(values, gpu.int32)
    if len(values):
        validate_array(values, lower=0, upper=n - 1)
        programs().model.preparation.pins(
            values.as_cute(0), flags.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return flags


def planes(values):
    raw = tensor(values, "float32").view(-1, 4)
    result = gpu.empty(raw.shape)
    if len(raw):
        programs().model.preparation.normalize_planes(
            raw.as_cute(1), result.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return result


def scale_planes(value, factor):
    result = tensor(value, gpu.float32).clone()
    if len(result):
        programs().model.preparation.scale_planes(
            result.as_cute(1), float(factor),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
    return result


def grid(origin, n, size, *, alternating=True):
    q = gpu.empty((n * n, 3), dtype="float32")
    triangles = gpu.empty((2 * (n - 1) ** 2, 3), dtype=gpu.int32)
    programs().model.preparation.grid(
        q.as_cute(1), triangles.as_cute(1), n,
        float(size),
        float(origin[0]), float(origin[1]), float(origin[2]),
        alternating,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    return q, triangles
