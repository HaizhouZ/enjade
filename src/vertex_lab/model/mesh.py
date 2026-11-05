"""Device model preparation; only explicit inputs and capacity metadata cross host."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np


from vertex_lab.aot.dispatch import programs
from vertex_lab.common import prepare as device
from vertex_lab.common import runtime as gpu


if TYPE_CHECKING:
    from tvm.tirx import Buffer



class SurfaceTopologyAlgo:
    positions: gpu.Tensor | Buffer
    triangles: gpu.Tensor | Buffer
    keys: gpu.Tensor | Buffer
    representatives: gpu.Tensor | Buffer
    inverse: gpu.Tensor | Buffer
    metadata: gpu.Tensor | Buffer
    output_positions: gpu.Tensor | Buffer
    output_triangles: gpu.Tensor | Buffer
    spacing: float

    def __init__(
        self, *, positions=None, triangles=None, keys=None, metadata=None, spacing=0.0
    ):
        if positions is not None:
            self.positions, self.triangles = positions, triangles
            self.keys, self.metadata, self.spacing = keys, metadata, spacing






class MeshGeometryData:
    tri_indices: np.ndarray | gpu.Tensor | Buffer
    tet_indices: np.ndarray | gpu.Tensor | Buffer
    tri_poses: np.ndarray | gpu.Tensor | Buffer
    tri_areas: np.ndarray | gpu.Tensor | Buffer
    edge_indices: np.ndarray | gpu.Tensor | Buffer
    edge_rest_angle: np.ndarray | gpu.Tensor | Buffer
    edge_rest_length: np.ndarray | gpu.Tensor | Buffer
    tet_poses: np.ndarray | gpu.Tensor | Buffer

    def __init__(self, *, tri_indices=None, tet_indices=None):
        if tri_indices is not None:
            self.tri_indices = tri_indices
        if tet_indices is not None:
            self.tet_indices = tet_indices

class MeshGeometryAlgo:
    data: MeshGeometryData

    def __init__(self, data=None):
        self.data = MeshGeometryData() if data is None else data



    def prepare(self, q):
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
            programs().model.preparation.incidence_keys(reps, first_keys)
            permutation = device.order(first_keys)
            second = gpu.zeros((edges, 2), dtype=gpu.int32)
            result = gpu.empty((edges, 4), dtype=gpu.int32)
            kernels = programs().model.preparation
            kernels.mesh_edge_second(reps, inverse, second)
            kernels.mesh_edge_publish(
                triangles, reps, permutation, second, result, error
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
            programs().model.preparation.bind_kernel_mesh_reference(self)(q, error)
        status = int(error.numpy()[0])
        for bit, message in (
            (1, "Nonmanifold surface edge"),
            (2, "Surface winding must be consistent"),
            (4, "Degenerate rest triangle"),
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
            cast(value.view(-1), result.view(-1))
        return result
    return gpu.tensor(value, dtype=dtype)


def concatenate(values, axis=0):
    if axis != 0:
        raise ValueError("Model concatenation uses the leading dimension")
    return gpu.cat([tensor(v) for v in values])


def scale(value, factor):
    result = tensor(value, gpu.float32).clone()
    if result.numel():
        programs().model.preparation.scale.float32(result.view(-1), float(factor))
    return result


def arange(n, *, reverse=False):
    result = gpu.empty(n, dtype=gpu.int32)
    if n:
        programs().common.storage.range(result, int(reverse))
    return result


def incidence(rows, n):
    rows = tensor(rows, gpu.int32)
    if not rows.numel():
        return gpu.zeros(n + 1, dtype=gpu.int32), gpu.empty(0, dtype=gpu.int32)
    keys = gpu.empty((rows.numel(), 1), dtype=gpu.uint32)
    programs().model.preparation.incidence_keys(rows.view(-1), keys)
    permutation = device.order(keys)
    offsets = gpu.zeros(n + 1, dtype=gpu.int32)
    programs().model.preparation.incidence_offsets(rows.view(-1), offsets)
    offsets = device.scan(offsets)
    # Negative indices sort to the end and are unreachable through offsets.
    return offsets, permutation


def mesh_edge_keys(triangles):
    """Encode directed triangle edges for the shared GPU topology builders."""
    keys = gpu.empty((3 * len(triangles), 2), dtype=gpu.uint32)
    if len(triangles):
        programs().model.preparation.surface_keys(triangles, keys)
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
        selected(value.contiguous().view(-1), error, low, high, binary)
    else:
        value = tensor(value, gpu.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            low, high = np.float32(lower), np.float32(upper)
        if float(low) < lower:
            low = np.nextafter(low, np.float32("inf"))
        if float(high) > upper:
            high = np.nextafter(high, np.float32("-inf"))
        kernels.validate.float32(
            value.contiguous().view(-1), error, float(low), float(high), binary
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
    programs().model.preparation.offset_indices(rows, result, offset)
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
    programs().model.preparation.rigid_edges(keys, reps[:count], result, offset)
    return result


def shell_mass(q, faces, density):
    q, faces = tensor(q, "float32"), tensor(faces, gpu.int32)
    offsets, entries = incidence(faces, len(q))
    mass = gpu.empty(len(q))
    programs().model.preparation.shell_mass(
        q, faces, offsets, entries, mass, float(density)
    )
    validate_array(mass, lower=1e-45)
    return mass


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
    gather_kernel(value.view(len(value), -1), order, result.view(len(order), -1))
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
    selected_program(first.contiguous().view(-1), second.contiguous().view(-1), error)
    return not int(error.numpy()[0])


def select_rows(rows, mask):
    rows, mask = tensor(rows), tensor(mask, gpu.int32)
    if not len(rows):
        return rows
    prefix = device.scan(mask)
    metadata = gpu.zeros(4, dtype=gpu.int32)
    order = gpu.empty(len(mask), dtype=gpu.int32)
    programs().model.preparation.pack_vertices(mask, prefix, order, metadata, 0)
    count = int(metadata.numpy()[0])
    return gather(rows, order[:count])


def sum_value(value):
    value = tensor(value, gpu.float32).contiguous().view(-1)
    if not value.numel():
        return 0.0
    while len(value) > 1:
        result = gpu.empty((len(value) + 127) // 128, dtype="float32")
        programs().model.preparation.sum.float32(value, result)
        value = result
    return float(value.numpy()[0])


def translate(q, position):
    q = tensor(q, "float32")
    result = gpu.empty_like(q)
    programs().model.preparation.translate(q, tensor(position, "float32"), result)
    return result


def tet_boundary(tets):
    tets = tensor(tets, gpu.int32)
    faces = gpu.empty((4 * len(tets), 3), dtype=gpu.int32)
    keys = gpu.empty(faces.shape, dtype=gpu.uint32)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    flags = gpu.empty(len(faces), dtype=gpu.int32)
    error = gpu.zeros(1, dtype=gpu.int32)
    programs().model.preparation.tet_boundary_faces(tets, faces, keys)
    reps, inverse = device.unique(keys, metadata, 0)
    count = int(metadata.numpy()[0])
    counts = gpu.zeros(count, dtype=gpu.int32)
    kernels = programs().model.preparation
    kernels.tet_boundary_count(inverse, counts)
    kernels.tet_boundary_keep(reps[:count], inverse, counts, flags, error)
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
        selected_program(values, result)
    return result


def pins(n, values):
    flags = gpu.ones(n, dtype=gpu.int32)
    values = tensor(values, gpu.int32)
    if len(values):
        validate_array(values, lower=0, upper=n - 1)
        programs().model.preparation.pins(values, flags)
    return flags


def planes(values):
    raw = tensor(values, "float32").view(-1, 4)
    result = gpu.empty(raw.shape)
    if len(raw):
        programs().model.preparation.normalize_planes(raw, result)
    return result


def scale_planes(value, factor):
    result = tensor(value, gpu.float32).clone()
    if len(result):
        programs().model.preparation.scale_planes(result, float(factor))
    return result


def grid(origin, n, size, *, alternating=True):
    q = gpu.empty((n * n, 3), dtype="float32")
    triangles = gpu.empty((2 * (n - 1) ** 2, 3), dtype=gpu.int32)
    programs().model.preparation.grid(alternating=alternating)(
        q, triangles, n, float(size), *map(float, origin)
    )
    return q, triangles


