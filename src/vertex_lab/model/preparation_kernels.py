"""Model-owned initialization; the physical solver kernels are unchanged."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.model.body_math import quaternion_matrix


@variants(
    ("float64", "float32"),
    ("float32", "float64"),
    ("int64", "int32"),
    ("int32", "float32"),
)
def cast_program(source, target):
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n,), source), B: T.Tensor((n,), target)):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < n:
                    B[index] = T.Cast(target, A[index])

    return main


@variants(("float32",), ("float64",))
def scale_program(dtype):
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n,), dtype), factor: T.float64):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < n:
                    A[index] = A[index] * T.Cast(dtype, factor)

    return main


@variants(())
def range_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(A: T.Tensor((n,), "int32"), reverse: T.int32):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < n:
                    A[index] = T.if_then_else(reverse != 0, n - 1 - index, index)

    return main


@variants(("keys",), ("offsets",))
def incidence_program(mode):
    n, rows = T.dynamic("n rows")

    @T.prim_func
    def main(
        Rows: T.Tensor((rows,), "int32"),
        Keys: T.Tensor((rows, 1), "uint32"),
        Offsets: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(T.max(T.ceildiv(rows, 128), 1), threads=128) as block:
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < rows:
                    vertex = Rows[index]
                    if mode == "keys":
                        Keys[index, 0] = T.Cast("uint32", vertex)
                    elif vertex >= 0:
                        T.atomic_add(Offsets[vertex + 1], 1)

    return main


@variants(())
def body_initial_program():
    worlds, bodies, chunks = T.dynamic("worlds bodies chunks")

    @T.prim_func
    def main():
        a = arguments(
            Pose=T.Tensor((worlds, bodies, 7), "float64"),
            Angular=T.Tensor((worlds, bodies, 3), "float32"),
            Rate=T.Tensor((worlds, bodies, 3, 3), "float32"),
            Chunks=T.Tensor((chunks, 3), "int32"),
            Ranges=T.Tensor((bodies + 1,), "int32"),
            soft=T.int32,
        )
        with T.Kernel(bodies, worlds, threads=32) as (body, world):
            for lane in T.Parallel(32):
                if lane == 0:
                    q = T.alloc_local((4,), "float64")
                    r = T.alloc_local((3, 3), "float64")
                    for k in T.unroll(4):
                        q[k] = a.Pose[world, body, k + 3]
                    quaternion_matrix(q, r)
                    for i, j in T.grid(3, 3):
                        # The source skew matrix is formed in FP32, then matmul
                        # promotes to FP64. Preserve that operand boundary.
                        k, h = (i + 1) % 3, (i + 2) % 3
                        a.Rate[world, body, i, j] = T.float32(
                            -T.float64(a.Angular[world, body, h]) * r[k, j]
                            + T.float64(a.Angular[world, body, k]) * r[h, j]
                        )
                for index in T.serial(a.Ranges[body] + lane, a.Ranges[body + 1], 32):
                    a.Chunks[index, 0] = body
                    a.Chunks[index, 1] = a.soft + index
                    a.Chunks[index, 2] = a.soft + index + 1

    return main


@variants(())
def joint_initial_program():
    worlds, bodies, joints = T.dynamic("worlds bodies joints")

    @T.prim_func
    def main():
        a = arguments(
            Pose=T.Tensor((worlds, bodies, 7), "float64"),
            Frames=T.Tensor((worlds, joints, 2, 7), "float64"),
            Ids=T.Tensor((joints, 3), "int32"),
            State=T.Tensor((worlds, joints, 3), "float32"),
            Error=T.Tensor((1,), "int32"),
        )
        with T.Kernel(T.max(T.ceildiv(joints, 32), 1), worlds, threads=32) as (
            block,
            world,
        ):
            for lane in T.Parallel(32):
                joint = block * 32 + lane
                if joint < joints:
                    axes = T.alloc_local((2, 3, 3), "float64")
                    points = T.alloc_local((2, 3), "float64")
                    for side in T.unroll(2):
                        body = a.Ids[joint, side]
                        q = T.alloc_local((4,), "float64")
                        r = T.alloc_local((3, 3), "float64")
                        u = T.alloc_local((3, 3), "float64")
                        for k in T.unroll(4):
                            q[k] = T.if_then_else(
                                body >= 0,
                                a.Pose[world, T.max(body, 0), k + 3],
                                T.float64(k == 0),
                            )
                        quaternion_matrix(q, r)
                        for k in T.unroll(4):
                            q[k] = a.Frames[world, joint, side, k + 3]
                        quaternion_matrix(q, u)
                        for i in T.unroll(3):
                            value = T.alloc_var("float64", init=0)
                            for k in T.unroll(3):
                                value += r[i, k] * a.Frames[world, joint, side, k]
                            points[side, i] = value + T.if_then_else(
                                body >= 0,
                                a.Pose[world, T.max(body, 0), i],
                                T.float64(0),
                            )
                            for k in T.unroll(3):
                                axes[side, i, k] = 0
                                for h in T.unroll(3):
                                    axes[side, i, k] += r[i, h] * u[h, k]
                    coordinate = T.alloc_var("float64", init=0)
                    if a.Ids[joint, 2] == 1:
                        x = T.alloc_var("float64", init=0)
                        y = T.alloc_var("float64", init=0)
                        for i in T.unroll(3):
                            x += axes[0, i, 0] * axes[1, i, 0]
                            y += axes[0, i, 1] * axes[1, i, 0]
                        if x * x + y * y < 1e-10:
                            T.atomic_or(a.Error[0], 1)
                        coordinate = T.atan2(y, x)
                    elif a.Ids[joint, 2] == 2:
                        for i in T.unroll(3):
                            coordinate += axes[0, i, 2] * (points[1, i] - points[0, i])
                    a.State[world, joint, 0] = T.float32(coordinate)
                    a.State[world, joint, 1] = T.float32(coordinate)
                    a.State[world, joint, 2] = 0

    return main


@variants(())
def components_program():
    vertices, triangles = T.dynamic("vertices triangles")

    @T.prim_func
    def main(
        Tri: T.Tensor((triangles, 3), "int32"), Parent: T.Tensor((vertices,), "int32")
    ):
        with T.Kernel(T.max(T.ceildiv(triangles, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                triangle = block * 128 + lane
                if triangle < triangles:
                    for corner in T.unroll(1, 3):
                        a = T.alloc_var("int32", init=Tri[triangle, 0])
                        b = T.alloc_var("int32", init=Tri[triangle, corner])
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

    return main


@variants(())
def component_keys_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Parent: T.Tensor((n,), "int32"), Keys: T.Tensor((n, 1), "uint32")):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    root = T.alloc_var("int32", init=index)
                    while Parent[root] != root:
                        root = Parent[root]
                    Keys[index, 0] = T.uint32(root)

    return main


@variants(())
def contact_area_initial_program():
    n, triangles, incidences, bodies = T.dynamic("n triangles incidences bodies")

    @T.prim_func
    def main():
        a = arguments(
            Areas=T.Tensor((triangles,), "float32"),
            Offsets=T.Tensor((n + 1,), "int32"),
            Entries=T.Tensor((incidences,), "int32"),
            Components=T.Tensor((n,), "int32"),
            Owners=T.Tensor((n,), "int32"),
            Meta=T.Tensor((1,), "int32"),
            Result=T.Tensor((n,), "float32"),
            Labels=T.Tensor((n,), "int32"),
            Error=T.Tensor((1,), "int32"),
            soft=T.int32,
            reference=T.float64,
        )
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                vertex = block * 128 + lane
                if vertex < n:
                    if vertex < a.soft:
                        value = T.alloc_var("float64", init=0)
                        entry = T.alloc_var("int32", init=a.Offsets[vertex])
                        while entry < a.Offsets[vertex + 1]:
                            value += T.float64(a.Areas[a.Entries[entry] // 3]) / 3
                            entry += 1
                        if value <= 0:
                            T.atomic_or(a.Error[0], 1)
                        a.Result[vertex] = T.float32(value / a.reference)
                        a.Labels[vertex] = a.Components[vertex]
                    else:
                        a.Result[vertex] = 1
                        a.Labels[vertex] = a.Meta[0] + a.Owners[vertex]

    return main


@variants(("keys",), ("features",))
def topology_program(mode):
    edges, triangles, vertices = T.dynamic("edges triangles vertices")

    @T.prim_func
    def main():
        a = arguments(
            Edges=T.Tensor((edges, 4), "int32"),
            Triangles=T.Tensor((triangles, 3), "int32"),
            Keys=T.Tensor((edges, 2), "uint32"),
            Order=T.Tensor((edges,), "int32"),
            Features=T.Tensor((3 + 3 * triangles,), "int32"),
            Error=T.Tensor((1,), "int32"),
            vertices=T.int32,
        )
        with T.Kernel(
            T.ceildiv(
                edges if mode == "keys" else T.max(T.max(edges, triangles), 1), 128
            ),
            threads=128,
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "keys":
                    if index < edges:
                        u, v = a.Edges[index, 2], a.Edges[index, 3]
                        a.Keys[index, 0], a.Keys[index, 1] = (
                            T.uint32(T.min(u, v)),
                            T.uint32(T.max(u, v)),
                        )
                else:
                    if index == 0:
                        a.Features[0], a.Features[1], a.Features[2] = (
                            a.vertices,
                            a.vertices + edges,
                            a.vertices + edges + triangles,
                        )
                    if index < edges and index > 0:
                        prev, curr = a.Order[index - 1], a.Order[index]
                        if (
                            a.Keys[prev, 0] == a.Keys[curr, 0]
                            and a.Keys[prev, 1] == a.Keys[curr, 1]
                        ):
                            T.atomic_or(a.Error[0], 1)
                    if index < triangles:
                        proxy = (
                            a.Triangles[index, 0] == a.Triangles[index, 1]
                            and a.Triangles[index, 0] == a.Triangles[index, 2]
                        )
                        for h in T.unroll(3):
                            u, v = (
                                a.Triangles[index, (h + 1) % 3],
                                a.Triangles[index, (h + 2) % 3],
                            )
                            low, high = T.uint32(T.min(u, v)), T.uint32(T.max(u, v))
                            begin = T.alloc_var("int32", init=0)
                            end = T.alloc_var("int32", init=edges)
                            while begin < end:
                                middle = (begin + end) // 2
                                row = a.Order[middle]
                                before = a.Keys[row, 0] < low or (
                                    a.Keys[row, 0] == low and a.Keys[row, 1] < high
                                )
                                if before:
                                    begin = middle + 1
                                else:
                                    end = middle
                            result = T.alloc_var("int32", init=-1)
                            if not proxy:
                                if begin < edges:
                                    row = a.Order[begin]
                                    if a.Keys[row, 0] == low and a.Keys[row, 1] == high:
                                        result = a.vertices + row
                                if result < 0:
                                    T.atomic_or(a.Error[0], 2)
                            a.Features[3 + 3 * index + h] = result

    return main


@variants(())
def pack_membership_program():
    n, tets, triangles, edges, candidates = T.dynamic(
        "n tets triangles edges candidates"
    )

    @T.prim_func
    def main():
        a = arguments(
            Tet=T.Tensor((tets, 4), "int32"),
            Tri=T.Tensor((triangles, 3), "int32"),
            Edge=T.Tensor((edges, 4), "int32"),
            Candidates=T.Tensor((candidates, 5), "int32"),
            Explicit=T.Tensor((n,), "int32"),
            Mask=T.Tensor((n,), "int32"),
            DatMask=T.Tensor((n,), "int32"),
            soft=T.int32,
            phase=T.int32,
        )
        with T.Kernel(
            T.ceildiv(
                T.max(T.max(T.max(n, tets), T.max(triangles, edges)), candidates), 128
            ),
            threads=128,
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if a.phase == 0:
                    if index < n:
                        a.Mask[index] = T.int32(index < a.soft)
                        a.DatMask[index] = 0
                elif a.phase == 1:
                    if index < tets:
                        for h in T.unroll(4):
                            a.Mask[a.Tet[index, h]] = 0
                elif a.phase == 2:
                    if index < triangles:
                        for h in T.unroll(3):
                            a.Mask[a.Tri[index, h]] = 1
                    if index < edges:
                        for h in T.unroll(2):
                            vertex = a.Edge[index, h + 2]
                            if vertex >= 0:
                                a.Mask[vertex] = 1
                    if index < candidates:
                        for h in T.unroll(4):
                            a.DatMask[a.Candidates[index, h + 1]] = 1
                else:
                    if index < n:
                        a.Mask[index] = a.Mask[index] & a.Explicit[index]

    return main


@variants(())
def pack_vertices_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Mask: T.Tensor((n,), "int32"),
        Prefix: T.Tensor((n,), "int32"),
        Vertices: T.Tensor((n,), "int32"),
        Meta: T.Tensor((4,), "int32"),
        slot: T.int32,
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    if Mask[index] != 0:
                        Vertices[Prefix[index] - 1] = index
                    if index == n - 1:
                        Meta[slot] = Prefix[index]

    return main


@variants(("keys",), ("second",), ("publish",))
def mesh_edges_program(mode):
    triangles, edges = T.dynamic("triangles edges")

    @T.prim_func
    def main():
        a = arguments(
            Tri=T.Tensor((triangles, 3), "int32"),
            Keys=T.Tensor((3 * triangles, 2), "uint32"),
            Reps=T.Tensor((edges,), "int32"),
            Inverse=T.Tensor((3 * triangles,), "int32"),
            Order=T.Tensor((edges,), "int32"),
            Second=T.Tensor((edges, 2), "int32"),
            Result=T.Tensor((edges, 4), "int32"),
            Error=T.Tensor((1,), "int32"),
        )
        with T.Kernel(
            T.ceildiv(edges if mode == "publish" else 3 * triangles, 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "keys":
                    if index < 3 * triangles:
                        t, h = index // 3, index % 3
                        u, v = a.Tri[t, h], a.Tri[t, (h + 1) % 3]
                        a.Keys[index, 0], a.Keys[index, 1] = (
                            T.uint32(T.min(u, v)),
                            T.uint32(T.max(u, v)),
                        )
                elif mode == "second":
                    if index < 3 * triangles:
                        group = a.Inverse[index]
                        if index != a.Reps[group]:
                            T.atomic_max(a.Second[group, 0], index)
                            T.atomic_add(a.Second[group, 1], 1)
                else:
                    if index < edges:
                        group = a.Order[index]
                        first = a.Reps[group]
                        t, h = first // 3, first % 3
                        u, v = a.Tri[t, h], a.Tri[t, (h + 1) % 3]
                        a.Result[index, 0] = a.Tri[t, (h + 2) % 3]
                        a.Result[index, 1] = -1
                        a.Result[index, 2], a.Result[index, 3] = u, v
                        if a.Second[group, 1] > 1:
                            T.atomic_or(a.Error[0], 1)
                        if a.Second[group, 1] == 1:
                            other = a.Second[group, 0]
                            t2, h2 = other // 3, other % 3
                            if a.Tri[t2, h2] != v or a.Tri[t2, (h2 + 1) % 3] != u:
                                T.atomic_or(a.Error[0], 2)
                            a.Result[index, 1] = a.Tri[t2, (h2 + 2) % 3]

    return main


@variants(())
def representative_keys_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Reps: T.Tensor((n,), "int32"), Keys: T.Tensor((n, 1), "uint32")):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    Keys[index, 0] = T.uint32(Reps[index])

    return main


@variants(())
def mesh_reference_program():
    n, triangles, edges, tets = T.dynamic("n triangles edges tets")

    @T.prim_func
    def main():
        a = arguments(
            Q=T.Tensor((n, 3), "float32"),
            Tri=T.Tensor((triangles, 3), "int32"),
            Edge=T.Tensor((edges, 4), "int32"),
            Tet=T.Tensor((tets, 4), "int32"),
            Poses=T.Tensor((triangles, 2, 2), "float32"),
            Areas=T.Tensor((triangles,), "float32"),
            Lengths=T.Tensor((edges,), "float32"),
            Angles=T.Tensor((edges,), "float32"),
            TetPoses=T.Tensor((tets, 3, 3), "float32"),
            Error=T.Tensor((1,), "int32"),
        )
        with T.Kernel(
            T.ceildiv(T.max(T.max(triangles, edges), tets), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < triangles:
                    u = T.alloc_local((3,), "float64")
                    v = T.alloc_local((3,), "float64")
                    cross = T.alloc_local((3,), "float64")
                    square = T.alloc_var("float64", init=0)
                    product = T.alloc_var("float64", init=0)
                    cross_square = T.alloc_var("float64", init=0)
                    for i in T.unroll(3):
                        u[i] = T.float64(a.Q[a.Tri[index, 1], i]) - T.float64(
                            a.Q[a.Tri[index, 0], i]
                        )
                        v[i] = T.float64(a.Q[a.Tri[index, 2], i]) - T.float64(
                            a.Q[a.Tri[index, 0], i]
                        )
                        square += u[i] * u[i]
                        product += u[i] * v[i]
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        cross[i] = u[j] * v[k] - u[k] * v[j]
                        cross_square += cross[i] * cross[i]
                    length, area2 = T.sqrt(square), T.sqrt(cross_square)
                    if area2 < 1e-12:
                        T.atomic_or(a.Error[0], 4)
                    a.Poses[index, 0, 0] = T.float32(T.float64(1) / length)
                    a.Poses[index, 0, 1] = T.float32(-product / (length * area2))
                    a.Poses[index, 1, 0] = 0
                    a.Poses[index, 1, 1] = T.float32(length / area2)
                    a.Areas[index] = T.float32(area2 * T.float64(0.5))
                if index < edges:
                    ev = T.alloc_local((3,), "float64")
                    n1 = T.alloc_local((3,), "float64")
                    n2 = T.alloc_local((3,), "float64")
                    square = T.alloc_var("float64", init=0)
                    for i in T.unroll(3):
                        ev[i] = T.float64(a.Q[a.Edge[index, 3], i]) - T.float64(
                            a.Q[a.Edge[index, 2], i]
                        )
                        square += ev[i] * ev[i]
                    length = T.sqrt(square)
                    a.Lengths[index] = T.float32(length)
                    a.Angles[index] = 0
                    if a.Edge[index, 0] >= 0 and a.Edge[index, 1] >= 0:
                        vectors = T.alloc_local((4, 3), "float32")
                        for i in T.unroll(3):
                            vectors[0, i] = (
                                a.Q[a.Edge[index, 2], i] - a.Q[a.Edge[index, 0], i]
                            )
                            vectors[1, i] = (
                                a.Q[a.Edge[index, 3], i] - a.Q[a.Edge[index, 0], i]
                            )
                            vectors[2, i] = (
                                a.Q[a.Edge[index, 3], i] - a.Q[a.Edge[index, 1], i]
                            )
                            vectors[3, i] = (
                                a.Q[a.Edge[index, 2], i] - a.Q[a.Edge[index, 1], i]
                            )
                        square1 = T.alloc_var("float64", init=0)
                        square2 = T.alloc_var("float64", init=0)
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            n1[i] = T.float64(
                                T.float32(
                                    T.float32(vectors[0, j] * vectors[1, k])
                                    - T.float32(vectors[0, k] * vectors[1, j])
                                )
                            )
                            n2[i] = T.float64(
                                T.float32(
                                    T.float32(vectors[2, j] * vectors[3, k])
                                    - T.float32(vectors[2, k] * vectors[3, j])
                                )
                            )
                            square1 += n1[i] * n1[i]
                            square2 += n2[i] * n2[i]
                        for i in T.unroll(3):
                            n1[i] /= T.sqrt(square1)
                            n2[i] /= T.sqrt(square2)
                        sine = T.alloc_var("float64", init=0)
                        cosine = T.alloc_var("float64", init=0)
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            sine += (n1[j] * n2[k] - n1[k] * n2[j]) * (ev[i] / length)
                            cosine += n1[i] * n2[i]
                        a.Angles[index] = T.float32(
                            T.atan2(
                                sine, T.min(T.float64(1), T.max(T.float64(-1), cosine))
                            )
                        )
                if index < tets:
                    dm = T.alloc_local((3, 3), "float64")
                    cof = T.alloc_local((3, 3), "float64")
                    for i, j in T.grid(3, 3):
                        dm[i, j] = T.float64(a.Q[a.Tet[index, j + 1], i]) - T.float64(
                            a.Q[a.Tet[index, 0], i]
                        )
                    for i, j in T.grid(3, 3):
                        cof[i, j] = (
                            dm[(i + 1) % 3, (j + 1) % 3] * dm[(i + 2) % 3, (j + 2) % 3]
                            - dm[(i + 1) % 3, (j + 2) % 3]
                            * dm[(i + 2) % 3, (j + 1) % 3]
                        )
                    det = (
                        dm[0, 0] * cof[0, 0]
                        + dm[0, 1] * cof[0, 1]
                        + dm[0, 2] * cof[0, 2]
                    )
                    if det <= 1e-12:
                        T.atomic_or(a.Error[0], 8)
                    for i, j in T.grid(3, 3):
                        a.TetPoses[index, i, j] = T.float32(cof[j, i] / det)

    return main


@variants(("float32",), ("float64",), ("int32",))
def validate_program(dtype):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        A: T.Tensor((n,), dtype),
        Error: T.Tensor((1,), "int32"),
        lower: T.float64,
        upper: T.float64,
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    value = T.float64(A[index])
                    if (
                        not T.call_extern("bool", "isfinite", value)
                        or value < lower
                        or value > upper
                    ):
                        T.atomic_or(Error[0], 1)

    return main


@variants(())
def validate_indices_program():
    rows, width = T.dynamic("rows width")

    @T.prim_func
    def main(
        Rows: T.Tensor((rows, width), "int32"),
        Error: T.Tensor((1,), "int32"),
        vertices: T.int32,
        lower: T.int32,
    ):
        with T.Kernel(T.max(T.ceildiv(rows, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < rows:
                    for i in T.serial(width):
                        value = Rows[index, i]
                        if value < lower or value >= vertices:
                            T.atomic_or(Error[0], 1)
                        if value >= 0:
                            for j in T.serial(i):
                                if Rows[index, j] == value:
                                    T.atomic_or(Error[0], 1)

    return main


@variants(("points",), ("indices",))
def append_body_program(mode):
    n, rows, width = T.dynamic("n rows width")

    @T.prim_func
    def main():
        a = arguments(
            Points=T.Tensor((n, 3), "float32"),
            Pose=T.Tensor((7,), "float32"),
            Result=T.Tensor((n, 3), "float32"),
            Rows=T.Tensor((rows, width), "int32"),
            Indices=T.Tensor((rows, width), "int32"),
            offset=T.int32,
        )
        with T.Kernel(
            T.ceildiv(n if mode == "points" else rows, 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "points":
                    if index < n:
                        q = T.alloc_local((4,), "float64")
                        r = T.alloc_local((3, 3), "float64")
                        for i in T.unroll(4):
                            q[i] = T.float64(a.Pose[3 + i])
                        quaternion_matrix(q, r)
                        for i in T.unroll(3):
                            value = T.alloc_var("float64", init=0)
                            for j in T.unroll(3):
                                value += T.float64(a.Points[index, j]) * r[i, j]
                            a.Result[index, i] = T.float32(value + T.float64(a.Pose[i]))
                else:
                    if index < rows:
                        for i in T.serial(width):
                            value = a.Rows[index, i]
                            a.Indices[index, i] = T.if_then_else(
                                value < 0, value, value + a.offset
                            )

    return main


@variants(())
def rigid_edges_program():
    edges, corners = T.dynamic("edges corners")

    @T.prim_func
    def main(
        Keys: T.Tensor((corners, 2), "uint32"),
        Reps: T.Tensor((edges,), "int32"),
        Edges: T.Tensor((edges, 4), "int32"),
        offset: T.int32,
    ):
        with T.Kernel(T.max(T.ceildiv(edges, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < edges:
                    Edges[index, 0], Edges[index, 1] = -1, -1
                    Edges[index, 2] = T.int32(Keys[Reps[index], 0]) + offset
                    Edges[index, 3] = T.int32(Keys[Reps[index], 1]) + offset

    return main


@variants(())
def shell_mass_program():
    n, triangles, entries = T.dynamic("n triangles entries")

    @T.prim_func
    def main():
        a = arguments(
            Q=T.Tensor((n, 3), "float64"),
            Tri=T.Tensor((triangles, 3), "int32"),
            Offsets=T.Tensor((n + 1,), "int32"),
            Entries=T.Tensor((entries,), "int32"),
            Mass=T.Tensor((n,), "float32"),
            density=T.float64,
        )
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                vertex = block * 128 + lane
                if vertex < n:
                    value = T.alloc_var("float64", init=0)
                    # np.add.at originally visits corners before triangles.
                    for corner in T.serial(3):
                        entry = T.alloc_var("int32", init=a.Offsets[vertex])
                        while entry < a.Offsets[vertex + 1]:
                            encoded = a.Entries[entry]
                            if encoded % 3 == corner:
                                triangle = encoded // 3
                                u = T.alloc_local((3,), "float64")
                                v = T.alloc_local((3,), "float64")
                                square = T.alloc_var("float64", init=0)
                                for i in T.unroll(3):
                                    u[i] = (
                                        a.Q[a.Tri[triangle, 1], i]
                                        - a.Q[a.Tri[triangle, 0], i]
                                    )
                                    v[i] = (
                                        a.Q[a.Tri[triangle, 2], i]
                                        - a.Q[a.Tri[triangle, 0], i]
                                    )
                                for i in T.unroll(3):
                                    j, k = (i + 1) % 3, (i + 2) % 3
                                    cross = u[j] * v[k] - u[k] * v[j]
                                    square += cross * cross
                                value += T.sqrt(square) / 2 * a.density / 3
                            entry += 1
                    a.Mass[vertex] = T.float32(value)

    return main


@variants(())
def plate_bending_program():
    triangles, edges, n = T.dynamic("triangles edges n")

    @T.prim_func
    def main():
        a = arguments(
            Tri=T.Tensor((triangles, 3), "int32"),
            Edge=T.Tensor((edges, 4), "int32"),
            Areas=T.Tensor((triangles,), "float32"),
            Lengths=T.Tensor((edges,), "float32"),
            Offsets=T.Tensor((n + 1,), "int32"),
            Entries=T.Tensor((3 * triangles,), "int32"),
            Properties=T.Tensor((edges, 2), "float32"),
            modulus=T.float64,
            damping=T.float64,
        )
        with T.Kernel(T.max(T.ceildiv(edges, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                edge = block * 128 + lane
                if edge < edges:
                    if a.Edge[edge, 1] >= 0:
                        u, v = a.Edge[edge, 2], a.Edge[edge, 3]
                        area = T.alloc_var("float64", init=0)
                        entry = T.alloc_var("int32", init=a.Offsets[u])
                        while entry < a.Offsets[u + 1]:
                            triangle = a.Entries[entry] // 3
                            contains = T.alloc_var("bool", init=False)
                            for i in T.unroll(3):
                                contains = contains or a.Tri[triangle, i] == v
                            if contains:
                                area += T.float64(a.Areas[triangle])
                            entry += 1
                        a.Properties[edge, 0] = T.float32(
                            a.modulus * T.float64(a.Lengths[edge]) / area
                        )
                    a.Properties[edge, 1] = T.float32(
                        a.Properties[edge, 0] * T.float32(a.damping)
                    )

    return main


@variants(("float32",), ("int32",))
def gather_program(dtype):
    rows, width, count = T.dynamic("rows width count")

    @T.prim_func
    def main(
        A: T.Tensor((rows, width), dtype),
        Order: T.Tensor((count,), "int32"),
        B: T.Tensor((count, width), dtype),
    ):
        with T.Kernel(T.max(T.ceildiv(count * width, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < count * width:
                    B[index // width, index % width] = A[
                        Order[index // width], index % width
                    ]

    return main


@variants(("float32",), ("int32",))
def equal_program(dtype):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        A: T.Tensor((n,), dtype),
        B: T.Tensor((n,), dtype),
        Error: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    if A[index] != B[index]:
                        T.atomic_or(Error[0], 1)

    return main


@variants(())
def collision_filter_program():
    joints, bodies = T.dynamic("joints bodies")

    @T.prim_func
    def main(
        Ids: T.Tensor((joints, 3), "int32"), Filter: T.Tensor((bodies, bodies), "int32")
    ):
        with T.Kernel(T.max(T.ceildiv(joints, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < joints:
                    parent, child = Ids[index, 0], Ids[index, 1]
                    if parent >= 0 and Ids[index, 2] == 0:
                        Filter[parent, child], Filter[child, parent] = 1, 1

    return main


@variants(())
def contact_counts_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Prefix: T.Tensor((n,), "int32"), Counts: T.Tensor((4,), "int32"), soft: T.int32
    ):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                Counts[0] = T.if_then_else(soft > 0, Prefix[T.max(soft - 1, 0)], 0)
                Counts[1] = Prefix[n - 1] - Counts[0]
                Counts[2], Counts[3] = 0, 0

    return main


@variants(())
def soft_faces_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Tri: T.Tensor((n, 3), "int32"), Flags: T.Tensor((n,), "int32"), soft: T.int32
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    Flags[index] = T.int32(Tri[index, 0] < soft)

    return main


@variants(())
def proxy_faces_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Proxies: T.Tensor((n,), "int32"), Tri: T.Tensor((n, 3), "int32")):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    for i in T.unroll(3):
                        Tri[index, i] = Proxies[index]

    return main


@variants(())
def collision_edges_program():
    n, corners = T.dynamic("n corners")

    @T.prim_func
    def main(
        Edges: T.Tensor((n, 4), "int32"),
        Keys: T.Tensor((corners, 2), "uint32"),
        Order: T.Tensor((corners,), "int32"),
        Flags: T.Tensor((n,), "int32"),
        soft: T.int32,
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    u, v = Edges[index, 2], Edges[index, 3]
                    low, high = T.uint32(T.min(u, v)), T.uint32(T.max(u, v))
                    begin = T.alloc_var("int32", init=0)
                    end = T.alloc_var("int32", init=corners)
                    while begin < end:
                        middle = (begin + end) // 2
                        row = Order[middle]
                        before = Keys[row, 0] < low or (
                            Keys[row, 0] == low and Keys[row, 1] < high
                        )
                        if before:
                            begin = middle + 1
                        else:
                            end = middle
                    found = T.alloc_var("bool", init=u < soft)
                    if begin < corners:
                        row = Order[begin]
                        found = found or (Keys[row, 0] == low and Keys[row, 1] == high)
                    Flags[index] = T.int32(found)

    return main


@variants(("mark",), ("publish",))
def shape_routes_program(mode):
    n, triangles, routes = T.dynamic("n triangles routes")

    @T.prim_func
    def main(
        Tri: T.Tensor((triangles, 3), "int32"),
        Mask: T.Tensor((n,), "int32"),
        Prefix: T.Tensor((n,), "int32"),
        Samples: T.Tensor((routes, 2), "int32"),
        Plane: T.Tensor((n, 2), "int32"),
        Proxies: T.Tensor((routes,), "int32"),
        offset: T.int32,
    ):
        with T.Kernel(
            T.max(T.ceildiv(triangles if mode == "mark" else n, 128), 1), threads=128
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "mark":
                    if index < triangles:
                        for i in T.unroll(3):
                            Mask[Tri[index, i]] = 0
                else:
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

    return main


@variants(())
def polygon_points_program():
    points, shapes = T.dynamic("points shapes")

    @T.prim_func
    def main(
        Raw: T.Tensor((points, 3), "float32"),
        Owners: T.Tensor((points,), "int32"),
        Data: T.Tensor((shapes, 15), "float32"),
        Result: T.Tensor((points, 3), "float32"),
    ):
        with T.Kernel(T.max(T.ceildiv(points, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < points:
                    shape = Owners[index]
                    for i in T.unroll(3):
                        value = T.alloc_var("float64", init=T.float64(Raw[index, i]))
                        if shape >= 0:
                            value = 0
                            for j in T.unroll(3):
                                value += (
                                    T.float64(Raw[index, j])
                                    * T.float64(Data[shape, 12 + j])
                                    * T.float64(Data[shape, 3 + 3 * i + j])
                                )
                            value += T.float64(Data[shape, i])
                        Result[index, i] = T.float32(value)

    return main


@variants(())
def polygon_normals_program():
    points, faces, corners = T.dynamic("points faces corners")

    @T.prim_func
    def main(
        Points: T.Tensor((points, 3), "float32"),
        Faces: T.Tensor((faces, 2), "int32"),
        Corners: T.Tensor((corners,), "int32"),
        Normals: T.Tensor((faces, 3), "float32"),
    ):
        with T.Kernel(T.max(T.ceildiv(faces, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < faces:
                    start, count = Faces[index, 0], Faces[index, 1]
                    center = T.alloc_local((3,), "float64")
                    normal = T.alloc_local((3,), "float64")
                    for i in T.unroll(3):
                        center[i], normal[i] = 0, 0
                        h = T.alloc_var("int32", init=0)
                        while h < count:
                            center[i] += T.float64(Points[Corners[start + h], i])
                            h += 1
                        center[i] /= T.float64(T.max(count, 1))
                    h = T.alloc_var("int32", init=0)
                    while h < count:
                        a, b = Corners[start + h], Corners[start + (h + 1) % count]
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            normal[i] += (T.float64(Points[a, j]) - center[j]) * (
                                T.float64(Points[b, k]) - center[k]
                            ) - (T.float64(Points[a, k]) - center[k]) * (
                                T.float64(Points[b, j]) - center[j]
                            )
                        h += 1
                    square = T.alloc_var("float64", init=0)
                    for i in T.unroll(3):
                        square += normal[i] * normal[i]
                    for i in T.unroll(3):
                        Normals[index, i] = T.if_then_else(
                            count > 0,
                            T.float32(normal[i] / T.sqrt(square)),
                            T.float32(0),
                        )

    return main


@variants(())
def shape_radii_program():
    shapes, points = T.dynamic("shapes points")

    @T.prim_func
    def main(
        Shapes: T.Tensor((shapes, 4), "int32"),
        Data: T.Tensor((shapes, 15), "float32"),
        Vertices: T.Tensor((points, 3), "float32"),
        Radii: T.Tensor((shapes,), "float32"),
    ):
        with T.Kernel(T.max(T.ceildiv(shapes, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < shapes:
                    kind = Shapes[index, 0]
                    t = T.alloc_local((3,), "float64")
                    for i in T.unroll(3):
                        t[i] = 0
                        for j in T.unroll(3):
                            t[i] += T.float64(Data[index, 3 + 3 * j + i]) * T.float64(
                                Data[index, j]
                            )
                    radius = T.alloc_var("float64", init=0)
                    size0, size1 = (
                        T.float64(Data[index, 12]),
                        T.float64(Data[index, 13]),
                    )
                    if kind == 0:
                        radius = T.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + size0
                    elif kind == 1:
                        for i in T.unroll(3):
                            value = T.abs(t[i]) + T.float64(Data[index, 12 + i])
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
                            radius = T.max(radius, T.float64(T.sqrt(square)))
                            vertex += 1
                    if kind < 4:
                        radius *= T.float64(1.00000095367431640625)
                    Radii[index] = T.call_extern(
                        "float", "nextafterf", T.float32(radius), T.infinity("float32")
                    )

    return main


@variants(("native",), ("proxy",))
def shape_tags_program(mode):
    n, triangles, shapes, bodies = T.dynamic("n triangles shapes bodies")

    @T.prim_func
    def main():
        a = arguments(
            Tri=T.Tensor((triangles, 3), "int32"),
            Shapes=T.Tensor((shapes, 4), "int32"),
            Proxies=T.Tensor((shapes,), "int32"),
            Radii=T.Tensor((shapes,), "float32"),
            Origins=T.Tensor((bodies, 3), "float32"),
            Rest=T.Tensor((n, 3), "float32"),
            Tags=T.Tensor((n, 2), "int32"),
        )
        with T.Kernel(
            T.max(T.ceildiv(triangles if mode == "native" else shapes, 128), 1),
            threads=128,
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "native":
                    if index < triangles:
                        for h in T.unroll(3):
                            a.Tags[a.Tri[index, h], 0] = -1
                else:
                    if index < shapes:
                        proxy, body = a.Proxies[index], a.Shapes[index, 1]
                        square = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            value = a.Rest[proxy, i] - a.Origins[body, i]
                            square += value * value
                        extent = T.call_extern(
                            "float",
                            "nextafterf",
                            a.Radii[index] + T.sqrt(square),
                            T.infinity("float32"),
                        )
                        a.Tags[proxy, 0] = index + 1
                        a.Tags[proxy, 1] = T.reinterpret("int32", extent)

    return main


@variants(("float32",), ("float64",))
def sum_program(dtype):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        A: T.Tensor((n,), dtype), Result: T.Tensor((T.ceildiv(n, 128),), "float64")
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            values = T.alloc_fragment((128,), "float64")
            result = T.alloc_fragment((1,), "float64")
            for lane in T.Parallel(128):
                index = block * 128 + lane
                values[lane] = T.if_then_else(
                    index < n, T.float64(A[index]), T.float64(0)
                )
            T.reduce_sum(values, result)
            for once in T.Parallel(1):
                Result[block] = result[0]

    return main


@variants(())
def translate_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Q: T.Tensor((n, 3), "float64"),
        Translation: T.Tensor((3,), "float64"),
        Result: T.Tensor((n, 3), "float64"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    for i in T.unroll(3):
                        Result[index, i] = Q[index, i] + Translation[i]

    return main


@variants(("faces",), ("count",), ("keep",))
def tet_boundary_program(mode):
    tets, groups = T.dynamic("tets groups")
    faces = 4 * tets

    @T.prim_func
    def main():
        a = arguments(
            Tet=T.Tensor((tets, 4), "int32"),
            Faces=T.Tensor((faces, 3), "int32"),
            Keys=T.Tensor((faces, 3), "uint32"),
            Reps=T.Tensor((groups,), "int32"),
            Inverse=T.Tensor((faces,), "int32"),
            Counts=T.Tensor((groups,), "int32"),
            Keep=T.Tensor((faces,), "int32"),
            Error=T.Tensor((1,), "int32"),
        )
        with T.Kernel(T.max(T.ceildiv(faces, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < faces:
                    if mode == "faces":
                        f, t = index % 4, index // 4
                        u = T.if_then_else(f == 3, 1, 0)
                        v = T.if_then_else(
                            f == 0,
                            2,
                            T.if_then_else(f == 1, 1, T.if_then_else(f == 2, 3, 2)),
                        )
                        w = T.if_then_else(f == 0, 1, T.if_then_else(f == 2, 2, 3))
                        x, y, z = a.Tet[t, u], a.Tet[t, v], a.Tet[t, w]
                        a.Faces[index, 0], a.Faces[index, 1], a.Faces[index, 2] = (
                            x,
                            y,
                            z,
                        )
                        low, high = T.min(x, T.min(y, z)), T.max(x, T.max(y, z))
                        a.Keys[index, 0], a.Keys[index, 1], a.Keys[index, 2] = (
                            T.uint32(low),
                            T.uint32(x + y + z - low - high),
                            T.uint32(high),
                        )
                    elif mode == "count":
                        T.atomic_add(a.Counts[a.Inverse[index]], 1)
                    else:
                        group = a.Inverse[index]
                        a.Keep[index] = T.int32(
                            a.Counts[group] == 1 and a.Reps[group] == index
                        )
                        if a.Counts[group] > 2:
                            T.atomic_or(a.Error[0], 1)

    return main


@T.macro
def union_rows(Rows, Parent):
    for row in T.serial(Rows.shape[0]):
        first = T.alloc_var("int32", init=-1)
        for h in T.serial(Rows.shape[1]):
            vertex = Rows[row, h]
            if vertex >= 0:
                if first < 0:
                    first = vertex
                else:
                    a = T.alloc_var("int32", init=vertex)
                    b = T.alloc_var("int32", init=first)
                    while Parent[a] != a:
                        Parent[a] = Parent[Parent[a]]
                        a = Parent[a]
                    while Parent[b] != b:
                        Parent[b] = Parent[Parent[b]]
                        b = Parent[b]
                    Parent[a] = b


@variants(())
def reorder_roots_program():
    n, nt, nz, ne = T.dynamic("n nt nz ne")

    @T.prim_func
    def main(
        Tri: T.Tensor((nt, 3), "int32"),
        Tet: T.Tensor((nz, 4), "int32"),
        Edge: T.Tensor((ne, 4), "int32"),
        Parent: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            for once in T.Parallel(1):
                union_rows(Tri, Parent)
                union_rows(Tet, Parent)
                union_rows(Edge, Parent)

    return main


@variants(())
def reorder_extent_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Q: T.Tensor((n, 3), "float32"), Extent: T.Tensor((2, 3), "float64")):
        with T.Kernel(1, threads=128):
            low = T.alloc_fragment((3, 128), "float64")
            high = T.alloc_fragment((3, 128), "float64")
            result_low = T.alloc_fragment((3,), "float64")
            result_high = T.alloc_fragment((3,), "float64")
            T.fill(low, T.infinity("float64"))
            T.fill(high, -T.infinity("float64"))
            for block in T.serial(T.ceildiv(n, 128)):
                for k, lane in T.Parallel(3, 128):
                    index = block * 128 + lane
                    if index < n:
                        low[k, lane] = T.min(low[k, lane], T.float64(Q[index, k]))
                        high[k, lane] = T.max(high[k, lane], T.float64(Q[index, k]))
            T.reduce_min(low, result_low, dim=1)
            T.reduce_max(high, result_high, dim=1)
            for k in T.Parallel(3):
                Extent[0, k], Extent[1, k] = result_low[k], result_high[k]

    return main


@variants(())
def reorder_keys_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Q: T.Tensor((n, 3), "float32"),
        Parent: T.Tensor((n,), "int32"),
        Extent: T.Tensor((2, 3), "float64"),
        Keys: T.Tensor((n, 3), "uint32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    root = T.alloc_var("int32", init=index)
                    while Parent[root] != root:
                        root = Parent[root]
                    quantized = T.alloc_local((3,), "uint64")
                    for i in T.unroll(3):
                        quantized[i] = T.Cast(
                            "uint64",
                            T.floor(
                                (T.float64(Q[index, i]) - Extent[0, i])
                                / T.max(Extent[1, i] - Extent[0, i], T.float64(1e-30))
                                * T.float64(4095)
                            ),
                        )
                    morton = T.alloc_var("uint64", init=0)
                    for bit in T.serial(12):
                        for axis in T.unroll(3):
                            morton = morton | (
                                ((quantized[axis] >> bit) & T.uint64(1))
                                << (3 * bit + axis)
                            )
                    Keys[index, 0], Keys[index, 1], Keys[index, 2] = (
                        T.uint32(root),
                        T.uint32(morton >> 32),
                        T.uint32(morton & T.uint64(0xFFFFFFFF)),
                    )

    return main


@variants(("inverse",), ("indices",), ("groups",))
def remap_program(mode):
    n, rows, width = T.dynamic("n rows width")

    @T.prim_func
    def main(
        Order: T.Tensor((n,), "int32"),
        Inverse: T.Tensor((n,), "int32"),
        Rows: T.Tensor((rows, width), "int32"),
        Result: T.Tensor((rows, width), "int32"),
    ):
        with T.Kernel(
            T.max(T.ceildiv(n if mode == "inverse" else rows, 128), 1), threads=128
        ) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if mode == "inverse":
                    if index < n:
                        Inverse[Order[index]] = index
                else:
                    if index < rows:
                        for h in T.serial(width):
                            vertex = Rows[
                                Order[index] if mode == "groups" else index, h
                            ]
                            Result[index, h] = T.if_then_else(
                                vertex < 0, -1, Inverse[T.max(vertex, 0)]
                            )

    return main


@variants(("float32",), ("int32",))
def broadcast_program(dtype):
    rows, width = T.dynamic("rows width")

    @T.prim_func
    def main(Values: T.Tensor((width,), dtype), Result: T.Tensor((rows, width), dtype)):
        with T.Kernel(T.max(T.ceildiv(rows * width, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < rows * width:
                    Result[index // width, index % width] = Values[index % width]

    return main


@variants(())
def pins_program():
    pins, n = T.dynamic("pins n")

    @T.prim_func
    def main(Pins: T.Tensor((pins,), "int32"), Flags: T.Tensor((n,), "int32")):
        with T.Kernel(T.max(T.ceildiv(pins, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < pins:
                    Flags[Pins[index]] = 0

    return main


@variants(("normalize",), ("scale",))
def planes_program(mode):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Raw: T.Tensor((n, 4), "float64"),
        Planes: T.Tensor((n, 4), "float32"),
        factor: T.float32,
    ):
        with T.Kernel(T.max(T.ceildiv(n, 128), 1), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    if mode == "normalize":
                        square = T.alloc_var("float64", init=0)
                        for i in T.unroll(3):
                            square += Raw[index, i] * Raw[index, i]
                        for i in T.unroll(4):
                            Planes[index, i] = T.float32(Raw[index, i] / T.sqrt(square))
                    else:
                        Planes[index, 3] *= factor

    return main


@variants(())
def validate_ownership_program():
    n, bodies = T.dynamic("n bodies")

    @T.prim_func
    def main():
        a = arguments(
            Owners=T.Tensor((n,), "int32"),
            Ranges=T.Tensor((bodies + 1,), "int32"),
            Mass=T.Tensor((n,), "float32"),
            Flags=T.Tensor((n,), "int32"),
            Rest=T.Tensor((n, 3), "float32"),
            Expected=T.Tensor((n, 3), "float32"),
            Groups=T.Tensor((n,), "int32"),
            Error=T.Tensor((1,), "int32"),
            soft=T.int32,
            check_groups=T.int32,
            tolerance=T.float32,
        )
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    if a.check_groups != 0:
                        group = a.Groups[index]
                        if group < 0 or group >= n:
                            T.atomic_or(a.Error[0], 1)
                        elif a.Groups[group] != group:
                            T.atomic_or(a.Error[0], 1)
                    if index < a.soft:
                        if a.Owners[index] != -1:
                            T.atomic_or(a.Error[0], 1)
                    else:
                        owner = T.alloc_var("int32", init=0)
                        while owner < bodies and index >= a.Ranges[owner + 1]:
                            owner += 1
                        if (
                            a.Owners[index] != owner
                            or a.Mass[index] != 0
                            or a.Flags[index] != 0
                        ):
                            T.atomic_or(a.Error[0], 1)
                        for i in T.unroll(3):
                            if T.abs(
                                a.Rest[index, i] - a.Expected[index, i]
                            ) > a.tolerance + T.float32(1e-6) * T.abs(
                                a.Expected[index, i]
                            ):
                                T.atomic_or(a.Error[0], 1)

    return main


@variants(())
def validate_planes_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(Planes: T.Tensor((n, 4), "float32"), Error: T.Tensor((1,), "int32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    square = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        square += Planes[index, i] * Planes[index, i]
                    if not T.abs(T.sqrt(square) - T.float32(1)) <= T.float32(1.1e-5):
                        T.atomic_or(Error[0], 1)

    return main


@variants(())
def drag_force_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Q: T.Tensor((n, 3), "float32"),
        Flags: T.Tensor((n,), "int32"),
        Order: T.Tensor((n,), "int32"),
        Force: T.Tensor((n, 3), "float32"),
        vertex: T.int32,
        gain: T.float32,
        x: T.float32,
        y: T.float32,
        z: T.float32,
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < n:
                    for i in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        if index == Order[vertex] and (Flags[vertex] & 1) != 0:
                            target = x if i == 0 else y if i == 1 else z
                            value = gain * (target - Q[index, i])
                        Force[index, i] = value

    return main


@variants(())
def scale_columns_program():
    rows, width = T.dynamic("rows width")

    @T.prim_func
    def main(
        Values: T.Tensor((rows, width), "float32"), columns: T.int32, factor: T.float32
    ):
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < rows:
                    for i in T.serial(columns):
                        Values[index, i] *= factor

    return main


@variants(())
def validate_matrices_program():
    rows, width = T.dynamic("rows width")

    @T.prim_func
    def main(
        Values: T.Tensor((rows, width, width), "float32"),
        Error: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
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

    return main


@variants((False,), (True,))
def grid_program(alternating):
    vertices, triangles = T.dynamic("vertices triangles")

    @T.prim_func
    def main(
        Q: T.Tensor((vertices, 3), "float64"),
        Tri: T.Tensor((triangles, 3), "int32"),
        resolution: T.int32,
        size: T.float64,
        x: T.float64,
        y: T.float64,
        z: T.float64,
    ):
        with T.Kernel(T.ceildiv(T.max(vertices, triangles), 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                if index < vertices:
                    step = size / T.float64(resolution - 1)
                    for axis in T.unroll(2):
                        i = index % resolution if axis == 0 else index // resolution
                        origin = x if axis == 0 else y
                        position = T.alloc_var(
                            "float64",
                            init=T.call_extern(
                                "float64",
                                "__dadd_rn",
                                origin,
                                T.call_extern(
                                    "float64", "__dmul_rn", T.float64(i), step
                                ),
                            ),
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

    return main
