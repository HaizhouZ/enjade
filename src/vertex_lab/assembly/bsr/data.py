"""Device assembly records; each stage declares only its own operands."""

from vertex_lab.common.arguments import Struct, Tensor


class AssemblyData(Struct):
    integers = Tensor("Integers", "ni", "int32")
    scalars = Tensor("Scalars", "nf")
    positions = Tensor("Positions", "geometry_n 3")
    aligned = Tensor("Aligned", "geometry_n 4")
    elements = Tensor("Elements", "elements 17", "uint32")
    offsets = Tensor("Offsets", lambda d: (d.soft + 1,), "int32")
    incidence = Tensor("Incidence", "incidence", "int32")
    factors = Tensor("Factors", "32 elements")
    forces = Tensor("Forces", "12 elements")
    active = Tensor("Active", lambda d: (d.soft + 1,), "int32")
    pairs = Tensor("Pairs", "tasks 2", "int32")
    contributions = Tensor("Contributions", lambda d: (d.tasks + 1,), "int32")
    sources = Tensor("Sources", "sources", "int32")
    destinations = Tensor("Destinations", "tasks 6", "int32")
    rows = Tensor("Rows", lambda d: (4 * d.nodes + 1,), "int32")
    metadata = Tensor("Metadata", "capacity 2", "int32")
    coefficients = Tensor("Coefficients", "coefficients")
    inverse = Tensor("Inverse", lambda d: (3 * d.nodes, 6))
    rhs = Tensor("Rhs", lambda d: (3 * d.nodes,))
    residual = Tensor("Residual", lambda d: (3 * d.nodes,))
    error = Tensor("Error", "1", "int32")
    counts = Tensor("Counts", "3", "int32")
    control = Tensor("Control", "4", "int32")
    keys = Tensor("Keys", "2 cap", "int32")
    ids = Tensor("Ids", "4 cap", "int32")
    weights = Tensor("Weights", "4 cap")
    contact_data = Tensor("ContactData", "contact_fields cap")
    inputs = Tensor("Inputs", "cap 20")
    contact_rows = Tensor("ContactRows", "cap", "int32")
    contact_offsets = Tensor("ContactOffsets", lambda d: (d.geometry_n + 1,), "int32")
    contact_ends = Tensor("ContactEnds", "geometry_n", "int32")
    contact_sources = Tensor("ContactSources", lambda d: (8 * d.cap,), "int32")
    births = Tensor("Births", lambda d: (4 * d.cap,), "int32")
    corner_counts = Tensor("CornerCounts", lambda d: (d.geometry_n + 1,), "int32")
    rank = Tensor("Rank", lambda d: (4 * d.cap,), "int32")
    cursor = Tensor("Cursor", "geometry_n", "int32")
    corner_work = Tensor("CornerWork", lambda d: (8 * d.cap,), "int32")
    old_offsets = Tensor("OldOffsets", lambda d: (2 * d.geometry_n,), "int32")
    reserve = Tensor("Reserve", lambda d: (4 * d.geometry_n,), "int32")
    arena = Tensor("Arena", "arena", "int8")
    row_arena = Tensor("RowArena", "row_arena", "int8")
    bits = Tensor("Bits", lambda d: (d.nodes, (d.nodes + 31) // 32), "uint32")
    degrees = Tensor("Degrees", "nodes", "int32")
    material_rows = Tensor("MaterialRows", lambda d: (d.soft + 1,), "int32")
    material_cols = Tensor("MaterialCols", "material_columns", "int32")
    seen = Tensor("Seen", "cap", "int32")
    previous = Tensor("Previous", "cap", "int32")
    free = Tensor("Free", "cap", "int32")
    free_count = Tensor("FreeCount", "1", "int32")
    plane_counts = Tensor("PlaneCounts", "1", "int32")
    plane_state = Tensor(
        "PlaneState", lambda d: (d.planes, d.geometry_n, 8 if d.analytic else 4)
    )
    plane_active = Tensor("PlaneActive", "planes geometry_n", "int32")
    plane_depth = Tensor("PlaneDepth", "planes geometry_n")
    plane_table = Tensor("PlaneTable", "planes 22")
    pose = Tensor("Pose", "bodies 7")
    body_mass = Tensor("BodyMass", "bodies 10")
    body_mode = Tensor("BodyMode", "bodies", "int32")
    body_inverse = Tensor("BodyInverse", "bodies 6 6")
    body_ranges = Tensor("BodyRanges", lambda d: (d.bodies + 1,), "int32")
    body_partial = Tensor("BodyPartial", "chunks 27")
    joint_ids = Tensor("JointIds", "joints 3", "int32")
    joint_jacobian = Tensor("JointJacobian", "joints 13 12")
    joint_weight = Tensor("JointWeight", "joints 13")
    joint_offsets = Tensor("JointOffsets", lambda d: (d.bodies + 1,), "int32")
    joint_entries = Tensor("JointEntries", "joint_entries", "int32")
    joint_partial = Tensor("JointPartial", "joint_rows 27")


def dimensions():
    import tilelang.language as T

    return {
        name: T.dynamic(name)
        for name in (
            "ni nf geometry_n soft nodes elements incidence tasks sources capacity coefficients "
            "cap contact_fields arena row_arena material_columns planes bodies chunks joints "
            "joint_entries joint_rows"
        ).split()
    }


class MaterialHistory(Struct):
    membrane = Tensor("MembraneHistory", "membrane_history 4")
    bending = Tensor("BendingHistory", "bending_history 2")
