"""Model-owned initialization; the physical solver kernels are unchanged."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.device import key_lower_bound
from vertex_lab.common.fields import Field
from vertex_lab.common.views import local_arrays
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.scene import ModelData


bodies = T.dynamic("bodies")
candidates = T.dynamic("candidates")
chunks = T.dynamic("chunks")
corners = T.dynamic("corners")
edges = T.dynamic("edges")
entries = T.dynamic("entries")
faces = T.dynamic("faces")
groups = T.dynamic("groups")
incidences = T.dynamic("incidences")
joints = T.dynamic("joints")
n = T.dynamic("n")
packed_n = T.dynamic("packed_n")
pins = T.dynamic("pins")
points = T.dynamic("points")
rows = T.dynamic("rows")
routes = T.dynamic("routes")
shapes = T.dynamic("shapes")
tets = T.dynamic("tets")
triangles = T.dynamic("triangles")
vertices = T.dynamic("vertices")
width = T.dynamic("width")
worlds = T.dynamic("worlds")


class Model:
    _aot_prune_unused = True
    def _configure(self):
        self.data = ModelData()
        self.data.tri_indices = T.Tensor((triangles, 3), "int32")
        self.data.tri_areas = T.Tensor((triangles,), "float32")
        self.data.edge_indices = T.Tensor((edges, 4), "int32")
        self.data.edge_rest_length = T.Tensor((edges,), "float32")
        self.data.edge_bending_properties = T.Tensor((edges, 2), "float32")

    @variants((), bind=True)
    def components(
        self,
        Parent: T.Tensor((vertices,), "int32") = None,
    ):
        with T.Kernel(T.max(T.ceildiv(triangles, 128), 1), threads=128) as _block:
            for _lane in T.Parallel(128):
                triangle = _block * 128 + _lane
                if triangle < triangles:
                    for corner in T.unroll(1, 3):
                        a = T.alloc_var("int32", init=self.data.tri_indices[triangle, 0])
                        b = T.alloc_var(
                            "int32", init=self.data.tri_indices[triangle, corner]
                        )
                        done = T.alloc_var("bool", init=False)
                        while not done:
                            while Parent[a] != a:
                                a = Parent[a]
                            while Parent[b] != b:
                                b = Parent[b]
                            if a == b:
                                done = True
                            else:
                                high, low = T.max(a, b), T.min(a, b)
                                old = T.atomic_min(Parent[high], low, return_prev=True)
                                if old == high:
                                    done = True
                                else:
                                    a, b = old, low

    @variants((), bind=True)
    def contact_area_initial(
        self,
        Offsets: T.Tensor((n + 1,), "int32") = None,
        Entries: T.Tensor((incidences,), "int32") = None,
        Owners: T.Tensor((n,), "int32") = None,
        Meta: T.Tensor((1,), "int32") = None,
        Result: T.Tensor((n,), "float32") = None,
        Labels: T.Tensor((n,), "int32") = None,
        Error: T.Tensor((1,), "int32") = None,
        soft: T.int32 = None,
        reference: T.float32 = None,
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
            for _lane in T.Parallel(128):
                vertex = _block * 128 + _lane
                if vertex < n:
                    if vertex < soft:
                        value = T.alloc_var("float32", init=0)
                        entry = T.alloc_var("int32", init=Offsets[vertex])
                        while entry < Offsets[vertex + 1]:
                            value += T.float32(self.data.tri_areas[Entries[entry] // 3]) / 3
                            entry += 1
                        if value <= 0:
                            T.atomic_or(Error[0], 1)
                        Result[vertex] = T.float32(value / reference)
                    else:
                        Result[vertex] = 1
                        Labels[vertex] = Meta[0] + Owners[vertex]

    @variants((), bind=True)
    def plate_bending_kernel(
        self,
        Offsets: T.Tensor((n + 1,), "int32") = None,
        Entries: T.Tensor((3 * triangles,), "int32") = None,
        modulus: T.float32 = None,
        damping: T.float32 = None,
    ):
        with T.Kernel(T.max(T.ceildiv(edges, 128), 1), threads=128) as _block:
            for _lane in T.Parallel(128):
                edge = _block * 128 + _lane
                if edge < edges:
                    if self.data.edge_indices[edge, 1] >= 0:
                        u, v = self.data.edge_indices[edge, 2], self.data.edge_indices[edge, 3]
                        area = T.alloc_var("float32", init=0)
                        entry = T.alloc_var("int32", init=Offsets[u])
                        while entry < Offsets[u + 1]:
                            triangle = Entries[entry] // 3
                            contains = T.alloc_var("bool", init=False)
                            for i in T.unroll(3):
                                contains = (
                                    contains or self.data.tri_indices[triangle, i] == v
                                )
                            if contains:
                                area += T.float32(self.data.tri_areas[triangle])
                            entry += 1
                        self.data.edge_bending_properties[edge, 0] = T.float32(
                            modulus * T.float32(self.data.edge_rest_length[edge]) / area
                        )
                    self.data.edge_bending_properties[edge, 1] = T.float32(
                        self.data.edge_bending_properties[edge, 0] * T.float32(damping)
                    )

globals().update(export_methods(Model))


@variants(("float32",))
@T.prim_func(eager_jit=True)
def scale_program(
    dtype,
    A: T.handle,
    factor: T.float32,
):
    A = T.match_buffer(A, (n,), dtype)
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                A[index] = A[index] * T.Cast(dtype, factor)


@variants(())
@T.prim_func(eager_jit=True)
def incidence_keys_program(
    Rows: T.Tensor((rows,), "int32"),
    Keys: T.Tensor((rows, 1), "uint32"),
):
    with T.Kernel(T.max(T.ceildiv(rows, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < rows:
                Keys[index, 0] = T.uint32(Rows[index])


@variants(())
@T.prim_func(eager_jit=True)
def incidence_offsets_program(
    Rows: T.Tensor((rows,), "int32"),
    Offsets: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(rows, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < rows:
                vertex = Rows[index]
                if vertex >= 0:
                    T.atomic_add(Offsets[vertex + 1], 1)


@variants(())
@T.prim_func(eager_jit=True)
def component_keys_program(
    Parent: T.Tensor((n,), "int32"),
    Keys: T.Tensor((n, 1), "uint32"),
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                root = T.alloc_var("int32", init=index)
                while Parent[root] != root:
                    root = Parent[root]
                Keys[index, 0] = T.uint32(root)


@variants(())
@T.prim_func(eager_jit=True)
def topology_keys_program(
    Edges: T.Tensor((edges, 4), "int32"),
    Keys: T.Tensor((edges, 2), "uint32"),
):
    with T.Kernel(T.ceildiv(edges, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < edges:
                u, v = Edges[index, 2], Edges[index, 3]
                Keys[index, 0], Keys[index, 1] = (
                    T.uint32(T.min(u, v)),
                    T.uint32(T.max(u, v)),
                )


@variants(())
@T.prim_func(eager_jit=True)
def topology_features_program(
    Triangles: T.Tensor((triangles, 3), "int32"),
    Keys: T.Tensor((edges, 2), "uint32"),
    Order: T.Tensor((edges,), "int32"),
    Features: T.Tensor((3 + 3 * triangles,), "int32"),
    Error: T.Tensor((1,), "int32"),
    vertex_count: T.int32,
):
    with T.Kernel(
        T.ceildiv(T.max(T.max(edges, triangles), 1), 128), threads=128
    ) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index == 0:
                Features[0], Features[1], Features[2] = (
                    vertex_count,
                    vertex_count + edges,
                    vertex_count + edges + triangles,
                )
            if index < edges and index > 0:
                prev, curr = Order[index - 1], Order[index]
                if Keys[prev, 0] == Keys[curr, 0] and Keys[prev, 1] == Keys[curr, 1]:
                    T.atomic_or(Error[0], 1)
            if index < triangles:
                proxy = (
                    Triangles[index, 0] == Triangles[index, 1]
                    and Triangles[index, 0] == Triangles[index, 2]
                )
                for h in T.unroll(3):
                    u, v = (
                        Triangles[index, (h + 1) % 3],
                        Triangles[index, (h + 2) % 3],
                    )
                    low, high = T.uint32(T.min(u, v)), T.uint32(T.max(u, v))
                    begin = key_lower_bound(Keys, Order, low, high)
                    result = T.alloc_var("int32", init=-1)
                    if not proxy:
                        if begin < edges:
                            row = Order[begin]
                            if Keys[row, 0] == low and Keys[row, 1] == high:
                                result = vertex_count + row
                        if result < 0:
                            T.atomic_or(Error[0], 2)
                    Features[3 + 3 * index + h] = result


@variants(())
@T.prim_func(eager_jit=True)
def membership_initialize_geometry_program(
    Mask: T.Tensor((n,), "int32"),
    soft: T.int32,
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                Mask[index] = T.int32(index < soft)


@variants(())
@T.prim_func(eager_jit=True)
def membership_tetrahedra_program(
    Tet: T.Tensor((tets, 4), "int32"),
    Mask: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.ceildiv(tets, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < tets:
                for h in T.unroll(4):
                    Mask[Tet[index, h]] = 0


@variants(())
@T.prim_func(eager_jit=True)
def membership_geometry_surface_program(
    Tri: T.Tensor((triangles, 3), "int32"),
    Edge: T.Tensor((edges, 4), "int32"),
    Mask: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.ceildiv(T.max(triangles, edges), 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < triangles:
                for h in T.unroll(3):
                    Mask[Tri[index, h]] = 1
            if index < edges:
                for h in T.unroll(2):
                    vertex = Edge[index, h + 2]
                    if vertex >= 0:
                        Mask[vertex] = 1


@variants(())
@T.prim_func(eager_jit=True)
def membership_explicit_program(
    Explicit: T.Tensor((n,), "int32"),
    Mask: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                Mask[index] = Mask[index] & Explicit[index]


@variants(())
@T.prim_func(eager_jit=True)
def pack_vertices_program(
    Mask: T.Tensor((n,), "int32"),
    Prefix: T.Tensor((n,), "int32"),
    Vertices: T.Tensor((n,), "int32"),
    Meta: T.Tensor((4,), "int32"),
    slot: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                if Mask[index] != 0:
                    Vertices[Prefix[index] - 1] = index
                if index == n - 1:
                    Meta[slot] = Prefix[index]


@variants(())
@T.prim_func(eager_jit=True)
def mesh_edge_second_program(
    Reps: T.Tensor((edges,), "int32"),
    Inverse: T.Tensor((3 * triangles,), "int32"),
    Second: T.Tensor((edges, 2), "int32"),
):
    with T.Kernel(T.ceildiv(3 * triangles, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < 3 * triangles:
                group = Inverse[index]
                if index != Reps[group]:
                    T.atomic_max(Second[group, 0], index)
                    T.atomic_add(Second[group, 1], 1)


@variants(())
@T.prim_func(eager_jit=True)
def mesh_edge_publish_program(
    Tri: T.Tensor((triangles, 3), "int32"),
    Reps: T.Tensor((edges,), "int32"),
    Order: T.Tensor((edges,), "int32"),
    Second: T.Tensor((edges, 2), "int32"),
    Result: T.Tensor((edges, 4), "int32"),
    Error: T.Tensor((1,), "int32"),
):
    with T.Kernel(T.ceildiv(edges, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < edges:
                group = Order[index]
                first = Reps[group]
                t, h = first // 3, first % 3
                u, v = Tri[t, h], Tri[t, (h + 1) % 3]
                Result[index, 0] = Tri[t, (h + 2) % 3]
                Result[index, 1] = -1
                Result[index, 2], Result[index, 3] = u, v
                if Second[group, 1] > 1:
                    T.atomic_or(Error[0], 1)
                if Second[group, 1] == 1:
                    other = Second[group, 0]
                    t2, h2 = other // 3, other % 3
                    if Tri[t2, h2] != v or Tri[t2, (h2 + 1) % 3] != u:
                        T.atomic_or(Error[0], 2)
                    Result[index, 1] = Tri[t2, (h2 + 2) % 3]


@variants(("float32",))
@T.prim_func(eager_jit=True)
def validate_program(
    dtype,
    A: T.handle,
    Error: T.Tensor((1,), "int32"),
    lower: T.float32,
    upper: T.float32,
    binary: T.int32,
):
    A = T.match_buffer(A, (n,), dtype)
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                value = T.float32(A[index])
                if (
                    not T.isfinite(value)
                    or value < lower
                    or value > upper
                    or (binary != 0 and value != 0 and value != 1)
                ):
                    T.atomic_or(Error[0], 1)


@variants(("int32",), ("int64",))
@T.prim_func(eager_jit=True)
def validate_integer_program(
    dtype,
    A: T.handle,
    Error: T.Tensor((1,), "int32"),
    lower: T.int64,
    upper: T.int64,
    binary: T.int32,
):
    A = T.match_buffer(A, (n,), dtype)
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                value = T.int64(A[index])
                if (
                    value < lower
                    or value > upper
                    or (binary != 0 and value != 0 and value != 1)
                ):
                    T.atomic_or(Error[0], 1)


index_error_n = T.dynamic("index_error_n")


@variants(())
@T.prim_func(eager_jit=True)
def validate_indices_program(
    Rows: T.Tensor((rows, width), "int32"),
    Error: T.Tensor((index_error_n,), "int32"),
    vertices: T.int32,
    lower: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(rows, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < rows:
                missing = T.alloc_var("bool", init=False)
                for i in T.serial(width):
                    value = Rows[index, i]
                    missing = missing or value < 0
                    if value < lower or value >= vertices:
                        T.atomic_or(Error[0], 1)
                    if value >= 0:
                        for j in T.serial(i):
                            if Rows[index, j] == value:
                                T.atomic_or(Error[0], 1)
                if lower < 0 and index_error_n > 1 and missing:
                    T.atomic_add(Error[1], 1)


@variants(())
@T.prim_func(eager_jit=True)
def body_points_program(
    Points: T.Tensor((n, 3), "float32"),
    Pose: T.Tensor((7,), "float32"),
    Result: T.Tensor((n, 3), "float32"),
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                q = T.alloc_local((4,), "float32")
                r = T.alloc_local((3, 3), "float32")
                for i in T.unroll(4):
                    q[i] = T.float32(Pose[3 + i])
                quaternion_matrix(q, r)
                for i in T.unroll(3):
                    value = T.alloc_var("float32", init=0)
                    for j in T.unroll(3):
                        value += T.float32(Points[index, j]) * r[i, j]
                    Result[index, i] = T.float32(value + T.float32(Pose[i]))


@variants(())
@T.prim_func(eager_jit=True)
def offset_indices_program(
    Rows: T.Tensor((rows, width), "int32"),
    Indices: T.Tensor((rows, width), "int32"),
    offset: T.int32,
):
    with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < rows:
                for i in T.serial(width):
                    value = Rows[index, i]
                    Indices[index, i] = T.if_then_else(value < 0, value, value + offset)


@variants(())
@T.prim_func(eager_jit=True)
def rigid_edges_program(
    Keys: T.Tensor((corners, 2), "uint32"),
    Reps: T.Tensor((edges,), "int32"),
    Edges: T.Tensor((edges, 4), "int32"),
    offset: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(edges, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < edges:
                Edges[index, 0], Edges[index, 1] = -1, -1
                Edges[index, 2] = T.int32(Keys[Reps[index], 0]) + offset
                Edges[index, 3] = T.int32(Keys[Reps[index], 1]) + offset


@variants(())
@T.prim_func(eager_jit=True)
def shell_mass_program(
    Q: T.Tensor((n, 3), "float32"),
    Tri: T.Tensor((triangles, 3), "int32"),
    Offsets: T.Tensor((n + 1,), "int32"),
    Entries: T.Tensor((entries,), "int32"),
    Mass: T.Tensor((n,), "float32"),
    density: T.float32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            vertex = _block * 128 + _lane
            if vertex < n:
                value = T.alloc_var("float32", init=0)
                # np.add.at originally visits corners before triangles.
                for corner in T.serial(3):
                    entry = T.alloc_var("int32", init=Offsets[vertex])
                    while entry < Offsets[vertex + 1]:
                        encoded = Entries[entry]
                        if encoded % 3 == corner:
                            triangle = encoded // 3
                            u, v = local_arrays(2, (3,), "float32")
                            square = T.alloc_var("float32", init=0)
                            for i in T.unroll(3):
                                u[i] = Q[Tri[triangle, 1], i] - Q[Tri[triangle, 0], i]
                                v[i] = Q[Tri[triangle, 2], i] - Q[Tri[triangle, 0], i]
                            for i in T.unroll(3):
                                j, k = (i + 1) % 3, (i + 2) % 3
                                cross = u[j] * v[k] - u[k] * v[j]
                                square += cross * cross
                            value += T.sqrt(square) / 2 * density / 3
                        entry += 1
                Mass[vertex] = T.float32(value)


@variants(("float32",), ("int32",))
@T.prim_func(eager_jit=True)
def equal_program(
    dtype,
    A: T.handle,
    B: T.handle,
    Error: T.Tensor((1,), "int32"),
):
    A = T.match_buffer(A, (n,), dtype)
    B = T.match_buffer(B, (n,), dtype)
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                if A[index] != B[index]:
                    T.atomic_or(Error[0], 1)


@variants(())
@T.prim_func(eager_jit=True)
def collision_filter_program(
    Ids: T.Tensor((joints, 3), "int32"),
    Filter: T.Tensor((bodies, bodies), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(joints, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < joints:
                parent, child = Ids[index, 0], Ids[index, 1]
                if parent >= 0 and Ids[index, 2] == 0:
                    Filter[parent, child], Filter[child, parent] = 1, 1


@variants(())
@T.prim_func(eager_jit=True)
def contact_counts_program(
    Prefix: T.Tensor((n,), "int32"), Counts: T.Tensor((4,), "int32"), soft: T.int32
):
    with T.Kernel(1, threads=32):
        for lane in T.Parallel(1):
            Counts[0] = T.if_then_else(soft > 0, Prefix[T.max(soft - 1, 0)], 0)
            Counts[1] = Prefix[n - 1] - Counts[0]
            Counts[2], Counts[3] = 0, 0


@variants(())
@T.prim_func(eager_jit=True)
def soft_faces_program(
    Tri: T.Tensor((n, 3), "int32"),
    Flags: T.Tensor((n,), "int32"),
    soft: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                Flags[index] = T.int32(Tri[index, 0] < soft)


@variants(())
@T.prim_func(eager_jit=True)
def proxy_faces_program(
    Proxies: T.Tensor((n,), "int32"),
    Tri: T.Tensor((n, 3), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                for i in T.unroll(3):
                    Tri[index, i] = Proxies[index]


@variants(())
@T.prim_func(eager_jit=True)
def collision_edges_program(
    Edges: T.Tensor((n, 4), "int32"),
    Keys: T.Tensor((corners, 2), "uint32"),
    Order: T.Tensor((corners,), "int32"),
    Flags: T.Tensor((n,), "int32"),
    soft: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                u, v = Edges[index, 2], Edges[index, 3]
                low, high = T.uint32(T.min(u, v)), T.uint32(T.max(u, v))
                begin = key_lower_bound(Keys, Order, low, high)
                found = T.alloc_var("bool", init=u < soft)
                if begin < corners:
                    row = Order[begin]
                    found = found or (Keys[row, 0] == low and Keys[row, 1] == high)
                Flags[index] = T.int32(found)


@variants(())
@T.prim_func(eager_jit=True)
def shape_routes_mark_program(
    Tri: T.Tensor((triangles, 3), "int32"),
    Mask: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(triangles, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < triangles:
                for i in T.unroll(3):
                    Mask[Tri[index, i]] = 0


@variants(())
@T.prim_func(eager_jit=True)
def shape_routes_publish_program(
    Mask: T.Tensor((n,), "int32"),
    Prefix: T.Tensor((n,), "int32"),
    Samples: T.Tensor((routes, 2), "int32"),
    Plane: T.Tensor((n, 2), "int32"),
    Proxies: T.Tensor((routes,), "int32"),
    offset: T.int32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                Plane[index, 0], Plane[index, 1] = -1, -1
                if Mask[index] != 0:
                    Plane[index, 0], Plane[index, 1] = -2, -2
                    route = Prefix[index] - 1
                    if route < routes:
                        Plane[index, 0], Plane[index, 1] = (
                            Samples[route, 0],
                            Samples[route, 1],
                        )
                        Proxies[route] = offset + index


@variants(())
@T.prim_func(eager_jit=True)
def polygon_points_program(
    Raw: T.Tensor((points, 3), "float32"),
    Owners: T.Tensor((points,), "int32"),
    Data: T.Tensor((shapes, 15), "float32"),
    Result: T.Tensor((points, 3), "float32"),
):
    with T.Kernel(T.max(T.ceildiv(points, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < points:
                shape = Owners[index]
                for i in T.unroll(3):
                    value = T.alloc_var("float32", init=T.float32(Raw[index, i]))
                    if shape >= 0:
                        value = 0
                        for j in T.unroll(3):
                            value += (
                                T.float32(Raw[index, j])
                                * T.float32(Data[shape, 12 + j])
                                * T.float32(Data[shape, 3 + 3 * i + j])
                            )
                        value += T.float32(Data[shape, i])
                    Result[index, i] = T.float32(value)


@variants(())
@T.prim_func(eager_jit=True)
def polygon_normals_program(
    Points: T.Tensor((points, 3), "float32"),
    Faces: T.Tensor((faces, 2), "int32"),
    Corners: T.Tensor((corners,), "int32"),
    Normals: T.Tensor((faces, 3), "float32"),
):
    with T.Kernel(T.max(T.ceildiv(faces, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < faces:
                start, count = Faces[index, 0], Faces[index, 1]
                center, normal = local_arrays(2, (3,), "float32")
                for i in T.unroll(3):
                    center[i], normal[i] = 0, 0
                    h = T.alloc_var("int32", init=0)
                    while h < count:
                        center[i] += T.float32(Points[Corners[start + h], i])
                        h += 1
                    center[i] /= T.float32(T.max(count, 1))
                h = T.alloc_var("int32", init=0)
                while h < count:
                    a, b = Corners[start + h], Corners[start + (h + 1) % count]
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        normal[i] += (T.float32(Points[a, j]) - center[j]) * (
                            T.float32(Points[b, k]) - center[k]
                        ) - (T.float32(Points[a, k]) - center[k]) * (
                            T.float32(Points[b, j]) - center[j]
                        )
                    h += 1
                square = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    square += normal[i] * normal[i]
                for i in T.unroll(3):
                    Normals[index, i] = T.if_then_else(
                        count > 0,
                        T.float32(normal[i] / T.sqrt(square)),
                        T.float32(0),
                    )


@variants(())
@T.prim_func(eager_jit=True)
def shape_radii_program(
    Shapes: T.Tensor((shapes, 4), "int32"),
    Data: T.Tensor((shapes, 15), "float32"),
    Vertices: T.Tensor((points, 3), "float32"),
    Radii: T.Tensor((shapes,), "float32"),
):
    with T.Kernel(T.max(T.ceildiv(shapes, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < shapes:
                kind = Shapes[index, 0]
                t = T.alloc_local((3,), "float32")
                for i in T.unroll(3):
                    t[i] = 0
                    for j in T.unroll(3):
                        t[i] += T.float32(Data[index, 3 + 3 * j + i]) * T.float32(
                            Data[index, j]
                        )
                radius = T.alloc_var("float32", init=0)
                size0, size1 = (
                    T.float32(Data[index, 12]),
                    T.float32(Data[index, 13]),
                )
                if kind == 0:
                    radius = T.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + size0
                elif kind == 1:
                    for i in T.unroll(3):
                        value = T.abs(t[i]) + T.float32(Data[index, 12 + i])
                        radius += value * value
                    radius = T.sqrt(radius)
                elif kind == 2:
                    z = T.abs(t[2]) + size1
                    radius = T.sqrt(t[0] * t[0] + t[1] * t[1] + z * z) + size0
                elif kind == 3:
                    radial = T.sqrt(t[0] * t[0] + t[1] * t[1]) + size0
                    z = T.abs(t[2]) + size1
                    radius = T.sqrt(radial * radial + z * z)
                else:
                    vertex = T.alloc_var("int32", init=0)
                    while vertex < Shapes[index, 3]:
                        square = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            value = Vertices[Shapes[index, 2] + vertex, i]
                            square += value * value
                        radius = T.max(radius, T.float32(T.sqrt(square)))
                        vertex += 1
                if kind < 4:
                    radius *= T.float32(1.00000095367431640625)
                Radii[index] = T.nextafter(T.float32(radius), T.infinity("float32"))


@variants(())
@T.prim_func(eager_jit=True)
def shape_tags_native_program(
    Tri: T.Tensor((triangles, 3), "int32"),
    Tags: T.Tensor((n, 2), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(triangles, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < triangles:
                for h in T.unroll(3):
                    Tags[Tri[index, h], 0] = -1


@variants(())
@T.prim_func(eager_jit=True)
def shape_tags_proxy_program(
    Shapes: T.Tensor((shapes, 4), "int32"),
    Proxies: T.Tensor((shapes,), "int32"),
    Radii: T.Tensor((shapes,), "float32"),
    Origins: T.Tensor((bodies, 3), "float32"),
    Rest: T.Tensor((n, 3), "float32"),
    Tags: T.Tensor((n, 2), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(shapes, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < shapes:
                proxy, body = Proxies[index], Shapes[index, 1]
                square = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    value = Rest[proxy, i] - Origins[body, i]
                    square += value * value
                extent = T.nextafter(
                    Radii[index] + T.sqrt(square), T.infinity("float32")
                )
                Tags[proxy, 0] = index + 1
                Tags[proxy, 1] = T.reinterpret("int32", extent)


@variants(("float32",))
@T.prim_func(eager_jit=True)
def sum_program(
    dtype,
    A: T.handle,
    Result: T.Tensor((T.ceildiv(n, 128),), "float32"),
):
    A = T.match_buffer(A, (n,), dtype)
    with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
        values = T.alloc_fragment((128,), "float32")
        result = T.alloc_fragment((1,), "float32")
        for lane in T.Parallel(128):
            index = block * 128 + lane
            values[lane] = T.if_then_else(index < n, T.float32(A[index]), T.float32(0))
        T.reduce_sum(values, result)
        for once in T.Parallel(1):
            Result[block] = result[0]


@variants(())
@T.prim_func(eager_jit=True)
def translate_program(
    Q: T.Tensor((n, 3), "float32"),
    Translation: T.Tensor((3,), "float32"),
    Result: T.Tensor((n, 3), "float32"),
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                for i in T.unroll(3):
                    Result[index, i] = Q[index, i] + Translation[i]


@variants(())
@T.prim_func(eager_jit=True)
def tet_boundary_faces_program(
    Tet: T.Tensor((tets, 4), "int32"),
    Faces: T.Tensor((4 * tets, 3), "int32"),
    Keys: T.Tensor((4 * tets, 3), "uint32"),
):
    with T.Kernel(T.max(T.ceildiv(4 * tets, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < 4 * tets:
                f, t = index % 4, index // 4
                u = T.if_then_else(f == 3, 1, 0)
                v = T.if_then_else(
                    f == 0,
                    2,
                    T.if_then_else(f == 1, 1, T.if_then_else(f == 2, 3, 2)),
                )
                w = T.if_then_else(f == 0, 1, T.if_then_else(f == 2, 2, 3))
                x, y, z = Tet[t, u], Tet[t, v], Tet[t, w]
                Faces[index, 0], Faces[index, 1], Faces[index, 2] = x, y, z
                low, high = T.min(x, T.min(y, z)), T.max(x, T.max(y, z))
                Keys[index, 0], Keys[index, 1], Keys[index, 2] = (
                    T.uint32(low),
                    T.uint32(x + y + z - low - high),
                    T.uint32(high),
                )


@variants(())
@T.prim_func(eager_jit=True)
def tet_boundary_count_program(
    Inverse: T.Tensor((4 * tets,), "int32"),
    Counts: T.Tensor((groups,), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(4 * tets, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < 4 * tets:
                T.atomic_add(Counts[Inverse[index]], 1)


@variants(())
@T.prim_func(eager_jit=True)
def tet_boundary_keep_program(
    Reps: T.Tensor((groups,), "int32"),
    Inverse: T.Tensor((4 * tets,), "int32"),
    Counts: T.Tensor((groups,), "int32"),
    Keep: T.Tensor((4 * tets,), "int32"),
    Error: T.Tensor((1,), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(4 * tets, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < 4 * tets:
                group = Inverse[index]
                Keep[index] = T.int32(Counts[group] == 1 and Reps[group] == index)
                if Counts[group] > 2:
                    T.atomic_or(Error[0], 1)


@variants(("float32",), ("int32",))
@T.prim_func(eager_jit=True)
def broadcast_program(
    dtype,
    Values: T.handle,
    Result: T.handle,
):
    Values = T.match_buffer(Values, (width,), dtype)
    Result = T.match_buffer(Result, (rows, width), dtype)
    with T.Kernel(T.max(T.ceildiv(rows * width, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < rows * width:
                Result[index // width, index % width] = Values[index % width]


@variants(())
@T.prim_func(eager_jit=True)
def pins_program(
    Pins: T.Tensor((pins,), "int32"),
    Flags: T.Tensor((n,), "int32"),
):
    with T.Kernel(T.max(T.ceildiv(pins, 128), 1), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < pins:
                Flags[Pins[index]] = 0


@variants(())
@T.prim_func(eager_jit=True)
def normalize_planes_program(
    Raw: T.Tensor((n, 4), "float32"),
    Planes: T.Tensor((n, 4), "float32"),
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                square = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    square += Raw[index, i] * Raw[index, i]
                for i in T.unroll(4):
                    Planes[index, i] = T.float32(Raw[index, i] / T.sqrt(square))


@variants(())
@T.prim_func(eager_jit=True)
def scale_planes_program(
    Planes: T.Tensor((n, 4), "float32"),
    factor: T.float32,
):
    with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
        for lane in T.Parallel(128):
            index = block * 128 + lane
            if index < n:
                Planes[index, 3] *= factor


@variants(())
@T.prim_func(eager_jit=True)
def validate_ownership_program(
    Owners: T.Tensor((n,), "int32"),
    Ranges: T.Tensor((bodies + 1,), "int32"),
    Mass: T.Tensor((n,), "float32"),
    Flags: T.Tensor((n,), "int32"),
    Rest: T.Tensor((n, 3), "float32"),
    Expected: T.Tensor((n, 3), "float32"),
    Groups: T.Tensor((n,), "int32"),
    Error: T.Tensor((1,), "int32"),
    soft: T.int32,
    check_groups: T.int32,
    tolerance: T.float32,
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                if check_groups != 0:
                    group = Groups[index]
                    if group < 0 or group >= n:
                        T.atomic_or(Error[0], 1)
                    elif Groups[group] != group:
                        T.atomic_or(Error[0], 1)
                if index < soft:
                    if Owners[index] != -1:
                        T.atomic_or(Error[0], 1)
                else:
                    owner = T.alloc_var("int32", init=0)
                    while owner < bodies and index >= Ranges[owner + 1]:
                        owner += 1
                    if Owners[index] != owner or Mass[index] != 0 or Flags[index] != 0:
                        T.atomic_or(Error[0], 1)
                    for i in T.unroll(3):
                        if T.abs(
                            Rest[index, i] - Expected[index, i]
                        ) > tolerance + T.float32(1e-6) * T.abs(Expected[index, i]):
                            T.atomic_or(Error[0], 1)


@variants(())
@T.prim_func(eager_jit=True)
def validate_planes_program(
    Planes: T.Tensor((n, 4), "float32"),
    Error: T.Tensor((1,), "int32"),
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                square = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    square += Planes[index, i] * Planes[index, i]
                if not T.abs(T.sqrt(square) - T.float32(1)) <= T.float32(1.1e-5):
                    T.atomic_or(Error[0], 1)


@variants(())
@T.prim_func(eager_jit=True)
def drag_force_program(
    Q: T.Tensor((n, 3), "float32"),
    Integers: T.Tensor((packed_n,), "int32"),
    Force: T.Tensor((n, 3), "float32"),
    vertex: T.int32,
    gain: T.float32,
    x: T.float32,
    y: T.float32,
    z: T.float32,
):
    with T.Kernel(T.ceildiv(n, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < n:
                for i in T.unroll(3):
                    value = T.alloc_var("float32", init=0)
                    if (
                        index == vertex
                        and (Integers[Integers[Field.particle_flags] + vertex] & 1) != 0
                    ):
                        target = x if i == 0 else y if i == 1 else z
                        value = gain * (target - Q[index, i])
                    Force[index, i] = value


@variants(())
@T.prim_func(eager_jit=True)
def scale_columns_program(
    Values: T.Tensor((rows, width), "float32"),
    columns: T.int32,
    factor: T.float32,
):
    with T.Kernel(T.ceildiv(rows, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < rows:
                for i in T.serial(columns):
                    Values[index, i] *= factor


@variants(())
@T.prim_func(eager_jit=True)
def validate_matrices_program(
    Values: T.Tensor((rows, width, width), "float32"),
    Error: T.Tensor((1,), "int32"),
):
    with T.Kernel(T.ceildiv(rows, 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < rows:
                det = T.alloc_var("float32", init=0)
                if width == 2:
                    det = (
                        Values[index, 0, 0] * Values[index, 1, 1]
                        - Values[index, 0, 1] * Values[index, 1, 0]
                    )
                else:
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        det += Values[index, 0, i] * (
                            Values[index, 1, j] * Values[index, 2, k]
                            - Values[index, 1, k] * Values[index, 2, j]
                        )
                if not det > 0:
                    T.atomic_or(Error[0], 1)


@variants((False,), (True,))
@T.prim_func(eager_jit=True)
def grid_program(
    alternating: bool,
    Q: T.Tensor((vertices, 3), "float32"),
    Tri: T.Tensor((triangles, 3), "int32"),
    resolution: T.int32,
    size: T.float32,
    x: T.float32,
    y: T.float32,
    z: T.float32,
):
    with T.Kernel(T.ceildiv(T.max(vertices, triangles), 128), threads=128) as _block:
        for _lane in T.Parallel(128):
            index = _block * 128 + _lane
            if index < vertices:
                step = size / T.float32(resolution - 1)
                for axis in T.unroll(2):
                    i = index % resolution if axis == 0 else index // resolution
                    origin = x if axis == 0 else y
                    position = T.alloc_var(
                        "float32",
                        init=T.ieee_add(origin, T.ieee_mul(T.float32(i), step)),
                    )
                    if not alternating:
                        if i == resolution - 1:
                            position = size / 2
                    Q[index, axis] = position
                Q[index, 2] = z
            if index < triangles:
                cell, side = index // 2, index % 2
                i, j = cell % (resolution - 1), cell // (resolution - 1)
                a = j * resolution + i
                b, d, c = a + 1, a + resolution, a + resolution + 1
                if alternating and ((i + j) & 1) != 0:
                    Tri[index, 0] = T.if_then_else(side == 0, a, b)
                    Tri[index, 1] = T.if_then_else(side == 0, b, c)
                    Tri[index, 2] = d
                else:
                    Tri[index, 0] = a
                    Tri[index, 1] = T.if_then_else(side == 0, b, c)
                    Tri[index, 2] = T.if_then_else(side == 0, c, d)
