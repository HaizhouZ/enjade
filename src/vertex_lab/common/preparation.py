"""GPU preparation primitives; host loops depend only on input extents."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu


def order(keys):
    operation = Order(keys)
    operation()
    return operation.result


class Order:
    """A reusable fixed-extent stable sort, including capture-owned scratch."""

    def __init__(self, keys, *, initializer=None):
        n = keys.shape[0]
        self.result = current = gpu.empty(n, dtype=gpu.int32)
        self.scratch = scratch = gpu.empty_like(current)
        self.calls = []
        if n:
            packed = keys.ndim == 1
            values = keys.view(n, 1) if packed else keys
            block = kernel("common.preparation_kernels.block_order_program", packed)
            merge = kernel("common.preparation_kernels.merge_program", packed)
            self.calls.append(
                (block, (values, current))
                if initializer is None
                else (initializer[0], (*initializer[1], keys, current))
            )
            for bit in range(7, (n - 1).bit_length()):
                self.calls.append((merge, (values, current, scratch, 1 << bit)))
                current, scratch = scratch, current
            self.result = current

    def __call__(self):
        for program, args in self.calls:
            program(*args)


class Scan:
    """Reusable inclusive scan; allocation and recursion occur only at setup."""

    def __init__(self, values):
        n = len(values)
        self.result = gpu.empty_like(values)
        self.calls = []
        if n:
            totals = gpu.empty((n + 127) // 128, dtype=gpu.int32)
            self.calls.append(
                (
                    kernel("common.preparation_kernels.scan_program", "local"),
                    (values, self.result, totals),
                )
            )
            if len(totals) > 1:
                prefix = Scan(totals)
                self.calls.extend(prefix.calls)
                self.calls.append(
                    (
                        kernel("common.preparation_kernels.scan_program", "add"),
                        (values, self.result, prefix.result),
                    )
                )

    def __call__(self):
        for program, args in self.calls:
            program(*args)


def scan(values):
    operation = Scan(values)
    operation()
    return operation.result


def unique(keys, metadata, offset, *, exclude_sentinel=False):
    n = keys.shape[0]
    representatives = gpu.empty(n, dtype=gpu.int32)
    inverse = gpu.empty_like(representatives)
    if n:
        permutation = order(keys)
        flags = gpu.empty_like(inverse)
        args = (
            keys,
            permutation,
            flags,
            representatives,
            inverse,
            metadata,
            offset,
            int(exclude_sentinel),
        )
        kernel("common.preparation_kernels.unique_program", "flags")(*args)
        prefix = scan(flags)
        kernel("common.preparation_kernels.unique_program", "publish")(
            keys,
            permutation,
            prefix,
            representatives,
            inverse,
            metadata,
            offset,
            int(exclude_sentinel),
        )
    return representatives, inverse


class Initialization:
    """One preparation transaction; immutable results shared, live state never shared."""

    def __init__(self):
        self.inputs = {}
        self.results = {}
        self.serial = 0
        self.statistics = {}

    def identify(self, model, q, dt, capacity):
        from dataclasses import asdict
        import numpy as np
        from vertex_lab.model.preparation import concatenate, equal, tensor

        values = [q, model.rest, *model.data.values()]
        shapes = []
        for body in model.bodies:
            values.extend(
                (body.points, body.triangles, body.collision_surface, body.translation)
            )
            for shape in (*body.primitives, *body.convex_parts):
                if hasattr(shape, "kind"):
                    shapes.append(shape.kind)
                    values.extend((shape.size, shape.translation, shape.rotation))
                else:
                    shapes.append(tuple(len(face) for face in shape.faces))
                    values.extend((shape.vertices, *shape.faces))
        typed = []
        for value in values:
            dtype = (
                np.dtype(value.dtype)
                if hasattr(value, "dtype")
                else np.asarray(value).dtype
            )
            value = tensor(value, "int32" if dtype.kind in "iu" else "float32")
            typed.append(value.contiguous().view("int32").view(-1))
        schema = tuple((tuple(value.shape), str(value.dtype)) for value in values)
        key = (
            schema,
            tuple(model.data),
            tuple(shapes),
            dt,
            capacity,
            model.length_unit,
            tuple(asdict(model.contact).values()),
            tuple((j.parent, j.child, j.collide_connected) for j in model.joints),
        )
        words = concatenate(typed)
        for previous, token in self.inputs.get(key, ()):
            if equal(words, previous):
                return token
        token = self.serial
        self.serial += 1
        self.inputs.setdefault(key, []).append((words, token))
        return token

    def get(self, kind, key, build, *, reuse=None):
        key = (kind, key)
        if key not in self.results:
            self.results[key] = build()
            self.statistics[kind] = self.statistics.get(kind, 0) + 1
        elif reuse is not None:
            reuse()
        return self.results[key]

    def tree(self, rest, primitives, kind, build):
        from vertex_lab.model.preparation import concatenate, equal, tensor

        rest, primitives = tensor(rest, "float32"), tensor(primitives, "int32")
        words = concatenate(
            [rest.contiguous().view("int32").view(-1), primitives.contiguous().view(-1)]
        )
        key = ("geometry", kind, rest.shape, primitives.shape)
        for previous, token in self.inputs.get(key, ()):
            if equal(words, previous):
                return self.get("bvh", token, build)
        token = self.serial
        self.serial += 1
        self.inputs.setdefault(key, []).append((words, token))
        return self.get("bvh", token, build)

    def finish(self):
        self.inputs.clear()
        self.results.clear()
