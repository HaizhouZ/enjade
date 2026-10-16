"""Device model preparation; only explicit inputs and capacity metadata cross host."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common import preparation as device


def operation(name, *choices):
    return kernel("model.preparation_kernels." + name + "_program", *choices)


def tensor(value, dtype=None):
    if isinstance(value, gpu.Tensor):
        if dtype is None or value.dtype == dtype:
            return value
        result = gpu.empty(value.shape, dtype=dtype)
        if value.numel():
            kernel("common.storage_kernels.cast_program", value.dtype, dtype)(
                value.view(-1), result.view(-1)
            )
        return result
    return gpu.tensor(value, dtype=dtype)


def concatenate(values, axis=0):
    if axis != 0:
        raise ValueError("Model concatenation uses the leading dimension")
    return gpu.cat([tensor(v) for v in values])


def scale(value, factor):
    result = tensor(value).clone()
    if result.numel():
        operation("scale", result.dtype)(result.view(-1), float(factor))
    return result


def arange(n, *, reverse=False):
    result = gpu.empty(n, dtype=gpu.int32)
    if n:
        kernel("common.storage_kernels.range_program")(result, int(reverse))
    return result


def incidence(rows, n):
    rows = tensor(rows, gpu.int32)
    if not rows.numel():
        return gpu.zeros(n + 1, dtype=gpu.int32), gpu.empty(0, dtype=gpu.int32)
    keys = gpu.empty((rows.numel(), 1), dtype=gpu.uint32)
    operation("incidence", "keys")(rows.view(-1), keys, gpu.empty(0, dtype=gpu.int32))
    permutation = device.order(keys)
    offsets = gpu.zeros(n + 1, dtype=gpu.int32)
    operation("incidence", "offsets")(rows.view(-1), keys, offsets)
    offsets = device.scan(offsets)
    # Only the final capacity count is exported; incidence stays on device.
    count = int(offsets[-1:].numpy()[0])
    return offsets, permutation[:count]


def body_initialization(bodies, angular, raw_pose):
    operation("body_initial")(
        raw_pose, angular, bodies.rdot, bodies.chunks, bodies.ranges, bodies.soft_n
    )


def joint_initialization(joints, raw_pose, raw_frames):
    metadata = gpu.zeros(1, dtype=gpu.int32)
    operation("joint_initial")(
        raw_pose, raw_frames, joints.ids, joints.values, metadata
    )
    if int(metadata.numpy()[0]):
        raise ValueError("Singular revolute joint frame")
    n = joints.bodies.count
    offsets, entries = incidence(joints.ids[:, :2].contiguous(), n)
    joints.offsets, joints.entries = offsets, entries


def contact_areas(model):
    n, soft = len(model.rest), model.soft_vertex_count
    tri = tensor(model.data["tri_indices"], gpu.int32)
    offsets, entries = incidence(tri, n)
    parent = arange(soft)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    labels = gpu.empty(n, dtype=gpu.int32)
    if soft:
        operation("components")(tri, parent)
        keys = gpu.empty((soft, 1), dtype=gpu.uint32)
        operation("component_keys")(parent, keys)
        _, inverse = device.unique(keys, metadata, 0)
        labels[:soft].copy_(inverse)
    area = gpu.empty(n)
    error = gpu.zeros(1, dtype=gpu.int32)
    owners = tensor(
        model.data.get("vertex_body", gpu.full((n,), -1, dtype=gpu.int32)), gpu.int32
    )
    operation("contact_area_initial")(
        tensor(model.data["tri_areas"]),
        offsets,
        entries,
        labels,
        owners,
        metadata,
        area,
        labels,
        error,
        soft,
        model.contact.reference_area,
    )
    if int(error.numpy()[0]):
        raise ValueError("Area-weighted soft vertices must belong to a shell surface")
    return area, labels


def mesh_geometry(q, triangles, tets):
    q, triangles, tets = (
        tensor(q, gpu.float32),
        tensor(triangles, gpu.int32),
        tensor(tets, gpu.int32),
    )
    count = len(triangles)
    keys = gpu.empty((3 * count, 2), dtype=gpu.uint32)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    dummy = gpu.empty(0, dtype=gpu.int32)
    error = gpu.zeros(1, dtype=gpu.int32)
    if count:
        operation("mesh_edges", "keys")(
            triangles,
            keys,
            dummy,
            gpu.empty(3 * count, dtype=gpu.int32),
            dummy,
            gpu.empty((0, 2), dtype=gpu.int32),
            gpu.empty((0, 4), dtype=gpu.int32),
            error,
        )
        reps, inverse = device.unique(keys, metadata, 0)
        edges = int(metadata.numpy()[0])
        reps = reps[:edges]
        first_keys = gpu.empty((edges, 1), dtype=gpu.uint32)
        operation("representative_keys")(reps, first_keys)
        permutation = device.order(first_keys)
        second = gpu.zeros((edges, 2), dtype=gpu.int32)
        result = gpu.empty((edges, 4), dtype=gpu.int32)
        inputs = (triangles, keys, reps, inverse, permutation, second, result, error)
        operation("mesh_edges", "second")(*inputs)
        operation("mesh_edges", "publish")(*inputs)
    else:
        edges = 0
        result = gpu.empty((0, 4), dtype=gpu.int32)
    poses, areas = gpu.empty((count, 2, 2)), gpu.empty(count)
    lengths, angles = gpu.empty(edges), gpu.empty(edges)
    tet_poses = gpu.empty((len(tets), 3, 3))
    if max(count, edges, len(tets)):
        operation("mesh_reference")(
            q, triangles, result, tets, poses, areas, lengths, angles, tet_poses, error
        )
    status = int(error.numpy()[0])
    for bit, message in (
        (1, "Nonmanifold surface edge"),
        (2, "Surface winding must be consistent"),
        (4, "Degenerate rest triangle"),
        (8, "Tetrahedra require positive nonzero rest volume"),
    ):
        if status & bit:
            raise ValueError(message)
    return dict(
        tri_poses=poses,
        tri_areas=areas,
        edge_indices=result,
        edge_rest_angle=angles,
        edge_rest_length=lengths,
        tet_poses=tet_poses,
    )


def validate_array(value, *, lower=float("-inf"), upper=float("inf")):
    value = tensor(value)
    if not value.numel():
        return
    error = gpu.zeros(1, dtype=gpu.int32)
    operation("validate", value.dtype)(
        value.contiguous().view(-1), error, lower, upper, 0
    )
    if int(error.numpy()[0]):
        raise ValueError("Invalid model array: nonfinite or out of range")


def validate_model(model):
    n = len(model.rest)
    if not n and not model.bodies:
        raise ValueError("Expected at least one vertex or body")
    model.contact.validate()
    _ = model.units_per_meter
    for body in model.bodies:
        body.validate()
    for joint in model.joints:
        joint.validate(model.bodies)
    for key in ("collision_vertex_mask", "dat_group"):
        if key in model.data:
            value = model.data[key]
            if value.shape != (n,):
                raise ValueError(f"Invalid {key} shape")
            if key == "dat_group" and str(value.dtype) not in (
                "int8",
                "uint8",
                "int16",
                "uint16",
                "int32",
                "uint32",
                "int64",
                "uint64",
            ):
                raise ValueError("DAT group ownership must use integers")
    error = gpu.zeros(1, dtype=gpu.int32)
    if n:
        operation("validate", "float32")(
            tensor(model.rest, gpu.float32).view(-1),
            error,
            float("-inf"),
            float("inf"),
            0,
        )
    if len(model.planes):
        operation("validate_planes")(tensor(model.planes, gpu.float32), error)
    for key, value in model.data.items():
        # Raw model files can contain small integers or binary boolean masks.
        # Convert their upload representation, then validate on the device.
        checked = tensor(
            value,
            "float64"
            if not isinstance(value, gpu.Tensor)
            and str(value.dtype) not in ("int32", "float32", "float64")
            else None,
        )
        if not checked.numel():
            continue
        lower, upper = float("-inf"), float("inf")
        if key == "particle_mass":
            lower = 0.0
        elif key == "collision_vertex_mask":
            lower, upper = 0.0, 1.0
        elif key == "excluded_body_pairs":
            if value.shape[1:] != (2,) or str(value.dtype) != "int32":
                raise ValueError("Expected int32 excluded body pairs")
            lower, upper = 0.0, float(len(model.bodies) - 1)
        elif key == "dat_group":
            lower, upper = 0.0, float(n - 1)
        operation("validate", checked.dtype)(
            checked.contiguous().view(-1),
            error,
            lower,
            upper,
            int(key == "collision_vertex_mask"),
        )
    for key, width in (("tri_indices", 3), ("tet_indices", 4), ("edge_indices", 4)):
        rows = tensor(model.data[key], gpu.int32)
        if rows.shape[1:] != (width,):
            raise ValueError(f"Invalid {key} shape")
        if len(rows):
            operation("validate_indices")(
                rows, error, model.soft_vertex_count, -1 if key == "edge_indices" else 0
            )
    for key in ("particle_mass", "particle_flags"):
        if model.data[key].shape != (n,):
            raise ValueError(f"Invalid {key} shape")
    ranges = [model.soft_vertex_count]
    for body in model.bodies:
        ranges.append(ranges[-1] + len(body.points))
    expected = concatenate(
        [
            tensor(model.rest, gpu.float32)[: model.soft_vertex_count],
            *(body_points(body) for body in model.bodies),
        ]
    )
    if n:
        operation("validate_ownership")(
            tensor(
                model.data.get("vertex_body", gpu.full(n, -1, dtype=gpu.int32)),
                gpu.int32,
            ),
            tensor(ranges, gpu.int32),
            tensor(model.data["particle_mass"], gpu.float32),
            tensor(model.data["particle_flags"], gpu.int32),
            tensor(model.rest, gpu.float32),
            expected,
            tensor(model.data.get("dat_group", arange(n)), gpu.int32),
            error,
            model.soft_vertex_count,
            int("dat_group" in model.data),
            float(1e-7 * model.units_per_meter),
        )

    if model.bodies:
        for rows in (model.surface_triangles, model.surface_edges[:, 2:]):
            validate_array(tensor(rows, gpu.int32), lower=0, upper=n - 1)
    if int(error.numpy()[0]):
        raise ValueError("Invalid model geometry, material, ownership or indices")


def offset_indices(rows, offset):
    rows = tensor(rows, gpu.int32)
    result = gpu.empty_like(rows)
    if not len(rows):
        return result
    dummy = gpu.empty((0, 3))
    operation("append_body", "indices")(
        dummy, gpu.empty(7), dummy, rows, result, offset
    )
    return result


def body_points(body):
    points = tensor(body.points, gpu.float32)
    result = gpu.empty_like(points)
    if not len(points):
        return result
    pose = tensor([*body.translation, *body.quaternion], gpu.float32)
    dummy = gpu.empty((0, 3), dtype=gpu.int32)
    operation("append_body", "points")(points, pose, result, dummy, dummy, 0)
    return result


def rigid_edges(triangles, offset):
    triangles = tensor(triangles, gpu.int32)
    if not len(triangles):
        return gpu.empty((0, 4), dtype=gpu.int32)
    keys = gpu.empty((3 * len(triangles), 2), dtype=gpu.uint32)
    dummy = gpu.empty(0, dtype=gpu.int32)
    operation("mesh_edges", "keys")(
        triangles,
        keys,
        dummy,
        gpu.empty(3 * len(triangles), dtype=gpu.int32),
        dummy,
        gpu.empty((0, 2), dtype=gpu.int32),
        gpu.empty((0, 4), dtype=gpu.int32),
        gpu.zeros(1, dtype=gpu.int32),
    )
    metadata = gpu.zeros(1, dtype=gpu.int32)
    reps, _ = device.unique(keys, metadata, 0)
    count = int(metadata.numpy()[0])
    result = gpu.empty((count, 4), dtype=gpu.int32)
    operation("rigid_edges")(keys, reps[:count], result, offset)
    return result


def shell_mass(q, faces, density):
    q, faces = tensor(q, "float64"), tensor(faces, gpu.int32)
    offsets, entries = incidence(faces, len(q))
    mass = gpu.empty(len(q))
    operation("shell_mass")(q, faces, offsets, entries, mass, float(density))
    validate_array(mass, lower=1e-45)
    return mass


def plate_bending(model, modulus, damping=0.0):
    tri = tensor(model.data["tri_indices"], gpu.int32)
    offsets, entries = incidence(tri, len(model.rest))
    properties = tensor(model.data["edge_bending_properties"], gpu.float32)
    operation("plate_bending")(
        tri,
        tensor(model.data["edge_indices"], gpu.int32),
        model.data["tri_areas"],
        model.data["edge_rest_length"],
        offsets,
        entries,
        properties,
        float(modulus),
        float(damping),
    )
    model.data["edge_bending_properties"] = properties


def gather(value, order):
    value, order = tensor(value), tensor(order, gpu.int32)
    shape = (len(order), *value.shape[1:])
    result = gpu.empty(shape, dtype=value.dtype)
    if not result.numel():
        return result
    kernel("common.storage_kernels.gather_program", value.dtype)(
        value.view(len(value), -1), order, result.view(len(order), -1)
    )
    return result


def equal(first, second):
    first, second = tensor(first), tensor(second)
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if not first.numel():
        return True
    error = gpu.zeros(1, dtype=gpu.int32)
    operation("equal", first.dtype)(
        first.contiguous().view(-1), second.contiguous().view(-1), error
    )
    return not int(error.numpy()[0])


def collision_mask(model):
    n = len(model.rest)
    mask = gpu.empty(n, dtype=gpu.int32)
    empty_candidates = gpu.empty((0, 5), dtype=gpu.int32)
    args = (
        tensor(model.data["tet_indices"], gpu.int32),
        tensor(model.collision_triangles, gpu.int32),
        tensor(model.collision_edges, gpu.int32),
        empty_candidates,
        tensor(
            model.data.get("collision_vertex_mask", gpu.ones(n, dtype=gpu.int32)),
            gpu.int32,
        ),
        mask,
        gpu.empty(n, dtype=gpu.int32),
        model.soft_vertex_count,
    )
    for phase in range(4):
        operation("pack_membership")(*args, phase)
    return mask


def contact_dofs(model):
    if not len(model.rest):
        return max(1, 6 * len(model.bodies))
    mask = collision_mask(model)
    prefix = device.scan(mask)
    counts = gpu.empty(4, dtype=gpu.int32)
    operation("contact_counts")(prefix, counts, model.soft_vertex_count)
    values = counts.numpy().tolist()
    return max(1, 3 * values[0] + max(6 * len(model.bodies), values[1]))


def select_rows(rows, mask):
    rows, mask = tensor(rows), tensor(mask, gpu.int32)
    prefix = device.scan(mask)
    metadata = gpu.zeros(4, dtype=gpu.int32)
    order = gpu.empty(len(mask), dtype=gpu.int32)
    operation("pack_vertices")(mask, prefix, order, metadata, 0)
    count = int(metadata.numpy()[0])
    return gather(rows, order[:count])


def collision_surfaces(model):
    if not model.analytic_collision:
        return model.surface_triangles, model.surface_edges
    soft = model.soft_vertex_count
    triangles = tensor(model.surface_triangles, gpu.int32)
    flags = gpu.empty(len(triangles), dtype=gpu.int32)
    operation("soft_faces")(triangles, flags, soft)
    pieces = [select_rows(triangles, flags)]
    start = soft
    for body in model.bodies:
        pieces.append(offset_indices(body.collision_surface, start))
        start += len(body.points)
    from vertex_lab.model.primitive import geometry_routes

    proxies, _ = geometry_routes(model)
    proxy_faces = gpu.empty((len(proxies), 3), dtype=gpu.int32)
    operation("proxy_faces")(proxies, proxy_faces)
    native = concatenate(pieces)
    keys = gpu.empty((3 * len(native), 2), dtype=gpu.uint32)
    dummy = gpu.empty(0, dtype=gpu.int32)
    if len(native):
        operation("mesh_edges", "keys")(
            native,
            keys,
            dummy,
            gpu.empty(3 * len(native), dtype=gpu.int32),
            dummy,
            gpu.empty((0, 2), dtype=gpu.int32),
            gpu.empty((0, 4), dtype=gpu.int32),
            gpu.zeros(1, dtype=gpu.int32),
        )
    edges = tensor(model.surface_edges, gpu.int32)
    flags = gpu.empty(len(edges), dtype=gpu.int32)
    operation("collision_edges")(edges, keys, device.order(keys), flags, soft)
    return concatenate([native, proxy_faces]), select_rows(edges, flags)


def sum_value(value):
    value = tensor(value).contiguous().view(-1)
    if not value.numel():
        return 0.0
    while len(value) > 1:
        result = gpu.empty((len(value) + 127) // 128, dtype="float64")
        operation("sum", value.dtype)(value, result)
        value = result
    return float(value.numpy()[0])


def translate(q, position):
    q = tensor(q, "float64")
    result = gpu.empty_like(q)
    operation("translate")(q, tensor(position, "float64"), result)
    return result


def tet_boundary(tets):
    tets = tensor(tets, gpu.int32)
    faces = gpu.empty((4 * len(tets), 3), dtype=gpu.int32)
    keys = gpu.empty(faces.shape, dtype=gpu.uint32)
    metadata = gpu.zeros(1, dtype=gpu.int32)
    dummy = gpu.empty(0, dtype=gpu.int32)
    flags = gpu.empty(len(faces), dtype=gpu.int32)
    error = gpu.zeros(1, dtype=gpu.int32)
    operation("tet_boundary", "faces")(
        tets,
        faces,
        keys,
        dummy,
        gpu.empty(len(faces), dtype=gpu.int32),
        dummy,
        flags,
        error,
    )
    reps, inverse = device.unique(keys, metadata, 0)
    count = int(metadata.numpy()[0])
    counts = gpu.zeros(count, dtype=gpu.int32)
    args = (tets, faces, keys, reps[:count], inverse, counts, flags, error)
    operation("tet_boundary", "count")(*args)
    operation("tet_boundary", "keep")(*args)
    if int(error.numpy()[0]):
        raise ValueError("Nonmanifold tetrahedral boundary")
    return select_rows(faces, flags)


def reorder_model(source):
    n = len(source.rest)
    parent = arange(n)
    fields = ("tri_indices", "tet_indices", "edge_indices")
    operation("reorder_roots")(
        *(tensor(source.data[key], gpu.int32) for key in fields), parent
    )
    q = tensor(source.rest, gpu.float32)
    extent = gpu.empty((2, 3), dtype="float64")
    operation("reorder_extent")(q, extent)
    keys = gpu.empty((n, 3), dtype=gpu.uint32)
    operation("reorder_keys")(q, parent, extent, keys)
    order = device.order(keys)
    inverse = gpu.empty(n, dtype=gpu.int32)
    dummy = gpu.empty((0, 1), dtype=gpu.int32)
    operation("remap", "inverse")(order, inverse, dummy, dummy)
    model = source.clone()
    model.rest = gather(q, order)
    for key in ("particle_mass", "particle_flags", "collision_vertex_mask"):
        if key in source.data:
            model.data[key] = gather(source.data[key], order)
    if "dat_group" in source.data:
        result = gpu.empty((n, 1), dtype=gpu.int32)
        operation("remap", "groups")(
            order,
            inverse,
            tensor(source.data["dat_group"], gpu.int32).view(n, 1),
            result,
        )
        model.data["dat_group"] = result.view(n)
    for key in (*fields, "surface_tri_indices", "surface_edge_indices"):
        if key in source.data:
            rows = tensor(source.data[key], gpu.int32)
            result = gpu.empty_like(rows)
            if len(rows):
                operation("remap", "indices")(order, inverse, rows, result)
            model.data[key] = result
    return model, order, inverse


def broadcast(values, rows, dtype=gpu.float32):
    values = tensor(values, dtype).view(-1)
    result = gpu.empty((rows, len(values)), dtype=dtype)
    if rows:
        operation("broadcast", dtype)(values, result)
    return result


def pins(n, values):
    flags = gpu.ones(n, dtype=gpu.int32)
    values = tensor(values, gpu.int32)
    if len(values):
        validate_array(values, lower=0, upper=n - 1)
        operation("pins")(values, flags)
    return flags


def planes(values):
    raw = tensor(values, "float64").view(-1, 4)
    result = gpu.empty(raw.shape)
    if len(raw):
        operation("planes", "normalize")(raw, result, 1.0)
    return result


def scale_planes(value, factor):
    result = tensor(value, gpu.float32).clone()
    if len(result):
        operation("planes", "scale")(
            gpu.empty(result.shape, dtype="float64"), result, float(factor)
        )
    return result


def grid(origin, n, size, *, alternating=True):
    q = gpu.empty((n * n, 3), dtype="float64")
    triangles = gpu.empty((2 * (n - 1) ** 2, 3), dtype=gpu.int32)
    operation("grid", alternating)(q, triangles, n, float(size), *map(float, origin))
    return q, triangles
