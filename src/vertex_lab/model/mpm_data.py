"""Fixed-capacity grid identity and dependent-surface records for BSR coupling."""

from vertex_lab.common.arguments import Struct, Tensor


class MpmGrid(Struct):
    integers = Tensor("Integers", "ni", "int32")
    scalars = Tensor("Scalars", "nf")
    positions = Tensor("Positions", "geometry_n 3")
    velocity = Tensor("Velocity", "geometry_n 3")
    target = Tensor("Target", "geometry_n 3")
    displacement = Tensor("Displacement", "geometry_n 3")
    solver_displacement = Tensor("SolverDisplacement", "geometry_nodes 3 1")
    mass = Tensor("GridMass", "grid_n")
    grid_velocity = Tensor("GridVelocity", "grid_n 3")
    grid_target = Tensor("GridTarget", "grid_n 3")
    full_positions = Tensor("FullPositions", "grid_n 3")
    full_displacement = Tensor("FullDisplacement", "grid_n 3")
    flags = Tensor("GridFlags", lambda d: (d.grid_n + 1,), "int32")
    prefix = Tensor("GridPrefix", lambda d: (d.grid_n + 1,), "int32")
    grid_ids = Tensor("GridIds", "grid_capacity", "int32")
    grid_map = Tensor("GridMap", "grid_n", "int32")
    ids = Tensor("EmbeddingIds", "surface 4", "int32")
    weights = Tensor("EmbeddingWeights", "surface 4")
    mapped = Tensor("EmbeddingMapped", "surface 4", "int32")
    keys = Tensor("EmbeddingKeys", lambda d: (4 * d.surface, 1), "uint32")
    embedding_counts = Tensor(
        "EmbeddingCounts", lambda d: (d.grid_capacity + 1,), "int32"
    )
    embedding_offsets = Tensor(
        "EmbeddingOffsets", lambda d: (d.grid_capacity + 1,), "int32"
    )
    embedding_sources = Tensor("EmbeddingSources", lambda d: (4 * d.surface,), "int32")
    initial = Tensor("SurfaceInitial", "surface 3")
    prior = Tensor("SurfacePrior", "surface 3")
    stretch = Tensor("Stretch", "cells 9")
    centers = Tensor("Centers", "cells 23")
    cache = Tensor("BulkCache", "cells 90")
    status = Tensor("MpmStatus", "1", "int32")
    counts = Tensor("Counts", "1 3", "int32")
    bits = Tensor("GridBits", lambda d: (d.nodes, (d.nodes + 31) // 32), "uint32")
    degrees = Tensor("GridDegrees", lambda d: (d.nodes + 1,), "int32")
    offsets = Tensor("GridOffsets", lambda d: (d.nodes + 1,), "int32")
    layout = Tensor("MpmLayout", "3", "int32")
    body_rhs = Tensor("BodyRhs", lambda d: (3 * d.geometry_nodes,))
    solution = Tensor("Solution", lambda d: (3 * d.nodes,))
    rhs = Tensor("GridRhs", lambda d: (3 * d.nodes,))
    residual = Tensor("Residual", lambda d: (3 * d.nodes,))
    error = Tensor("Error", "1", "int32")


def dimensions():
    import tilelang.language as T

    return dict(
        zip(
            (
                "ni nf geometry_n geometry_nodes nodes grid_n grid_capacity surface cells"
            ).split(),
            T.dynamic(
                "ni nf geometry_n geometry_nodes nodes grid_n grid_capacity surface cells"
            ),
        )
    )


def parameters():
    import tilelang.language as T
    from vertex_lab.common.arguments import arguments

    return arguments(nn=T.int32, h=T.float32, dt=T.float32, boundary=T.int32)


class MpmSurface(Struct):
    positions = Tensor("Positions", "vertices 3")
    triangles = Tensor("Triangles", "triangles 3", "int32")
    keys = Tensor("Keys", lambda d: (3 * d.triangles, 2), "uint32")
    representatives = Tensor("Representatives", "edges", "int32")
    inverse = Tensor("Inverse", lambda d: (3 * d.triangles,), "int32")
    counts = Tensor("Counts", "edges", "int32")
    metadata = Tensor("Metadata", "3", "int32")
    output_positions = Tensor("OutputPositions", "output_vertices 3")
    output_triangles = Tensor("OutputTriangles", "output_triangles 3", "int32")
