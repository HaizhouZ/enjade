"""Solver-owned vector and state layouts; no runtime compiler dependency."""

from vertex_lab.common.arguments import Struct, Tensor, WorldBuffers


class SolverVectors(Struct):
    residual = Tensor("PcgResidual", "size 3 worlds")
    direction = Tensor("PcgDirection", "size 3 worlds")
    action = Tensor("PcgAction", "size 3 worlds")
    displacement = Tensor("PcgDisplacement", "size 3 worlds")
    products = Tensor("PcgProducts", "1 products worlds")
    diagnostic = Tensor("PcgDiagnostic", "worlds 3", "int32")
    history = Tensor(
        "RFHistory", lambda d: (d.size, 3, d.worlds) if d.rf else (1, 1, 1)
    )
    image = Tensor("RFImage", lambda d: (d.size, 3, d.worlds) if d.rf else (1, 1, 1))
    seed = Tensor("RFSeed", lambda d: (3, d.products, d.worlds) if d.rf else (1, 1, 1))


class BsrOperator(Struct):
    rows = Tensor("Rows", lambda d: (4 * d.nodes + 1,), "int32")
    metadata = Tensor("Metadata", "capacity 2", "int32")
    coefficients = Tensor("Coefficients", "coefficient_count")
    bounds = Tensor("Bounds", lambda d: (d.blocks + 1,), "int32")
    inverse = Tensor("Inverse", "dofs 6")
    unit_start = Tensor("UnitStart", "dofs", "int32")
    unit_size = Tensor("UnitSize", "dofs", "int32")
    cache_control = Tensor("CacheControl", "1", "int32")


class PcgWorkspace(Struct):
    rhs = Tensor("Rhs", "dofs")
    history = Tensor("History", "dofs")
    exchange = Tensor("Exchange", "dofs")
    work = Tensor("Work", lambda d: (2, 5, d.blocks))
    solution = Tensor("Solution", "dofs")
    residual = Tensor("Residual", "dofs")
    soft_solution = Tensor("SoftSolution", "geometry_n 3")
    error = Tensor("Error", "1", "int32")


class SoftState(WorldBuffers):
    displacement = Tensor("D", "worlds n 3")
    factors = Tensor("Factors", "worlds n")
    aligned = Tensor("Q32", "n worlds 4")
    trial = Tensor("Trial", "worlds n 3")
    anchor = Tensor("Anchor", "worlds n 3")
    target = Tensor("Target", "worlds n 3")
    velocity = Tensor("Velocity", "worlds n 3")
    status = Tensor("Status", "worlds 3", "int32")
    diagnostic = Tensor("Diagnostic", "worlds 3", "int32")
    plane_table = Tensor("PlaneTable", "worlds plane_storage 22")


class IntegrationState(Struct):
    integers = SoftState.integers.renamed("ArgAllI")
    scalars = SoftState.scalars.renamed("ArgAllF")
    positions = SoftState.positions.renamed("ArgAllQ")
    displacement = SoftState.displacement.renamed("ArgAllD")
    velocity = SoftState.velocity.renamed("ArgAllV")
    force = Tensor("ArgAllForce", "worlds n 3")
    target = SoftState.target.renamed("ArgAllTarget")
    factors = SoftState.factors.renamed("ArgAllFactors")
    gravity = Tensor("ArgAllgravity", "worlds 3")


class RunRecording(Struct):
    positions = Tensor("Positions", "frames n 3")
    poses = Tensor("Poses", "frames bodies 7")
    controls = Tensor("Controls", "frames joints 5")
    joint_states = Tensor("JointStates", "frames joints 3")
    joint_errors = Tensor("JointErrors", "frames joints 12")
    body_loads = Tensor("BodyLoads", "frames bodies")
    body_forces = Tensor("BodyForces", "frames bodies 3")
    body_contacts = Tensor("BodyContacts", "frames bodies", "int32")
    plane_load = Tensor("PlaneLoad", "frames 1")
