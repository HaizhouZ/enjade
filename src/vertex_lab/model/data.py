"""Rigid component layouts, used by kernels and their runtime owners."""

from types import SimpleNamespace

from vertex_lab.common.arguments import Struct, Tensor


class RigidSystem(Struct):
    pose = Tensor("BodyPose", "worlds bodies 7")
    params = Tensor("BodyParams", "worlds bodies 10")
    mass_matrix = Tensor("BodyMassMatrix", "bodies 10 worlds")
    mode = Tensor("BodyMode", "bodies", "int32")
    ranges = Tensor("BodyRanges", lambda d: (d.bodies + 1,), "int32")
    partial = Tensor("BodyPartial", "worlds chunks 27")
    inertia = Tensor("BodyTargetInertia", "worlds bodies 12")
    inverse = Tensor("BodyInverse", "bodies 6 6 worlds")
    prior = Tensor("BodyPrior", "worlds bodies 7")
    chunks = Tensor("BodyChunks", "chunks 3", "int32")
    plane_tangent = Tensor("BodyPlaneTangent", "worlds plane_vertices plane_channels")


class JointSystem(Struct):
    partial = Tensor("JointPartial", "worlds joint_rows 27")
    offsets = Tensor("JointOffsets", lambda d: (d.bodies + 1,), "int32")
    entries = Tensor("JointEntries", "joint_entries", "int32")
    ids = Tensor("JointIds", "joints 3", "int32")
    jacobian = Tensor("JointJacobian", "worlds joints 13 12")
    weight = Tensor("JointWeight", "worlds joints 13")


class BodyState(Struct):
    mode = Tensor("Mode", "bodies", "int32")
    committed = Tensor("Committed", "worlds bodies 7")
    prior = Tensor("Prior", "worlds bodies 7")
    trial = Tensor("Trial", "worlds bodies 7")
    anchor = Tensor("Anchor", "worlds bodies 7")
    target = Tensor("Target", "worlds bodies 7")
    velocity = Tensor("Velocity", "worlds bodies 3")
    rdot = Tensor("Rdot", "worlds bodies 3 3")
    inertia = Tensor("Inertia", "worlds bodies 12")
    motion = Tensor("Motion", "worlds bodies 6")
    factor = Tensor("Factor", "worlds bodies")
    gravity = Tensor("Gravity", "worlds 3")
    force = Tensor("Force", "worlds bodies 3")
    params = Tensor("Params", "worlds bodies 10")


BODY_TRANSITION_NAMES = dict(
    trial="BodyTrial",
    anchor="BodyAnchor",
    target="BodyTarget",
    velocity="BodyVelocity",
    factor="BodyFactor",
)


class BodySurface(Struct):
    integers = Tensor("I", "worlds ni", "int32")
    scalars = Tensor("F", "worlds nf")
    pose = Tensor("Pose", "worlds bodies 7")
    points = Tensor("Local", "proxies 3 worlds")
    motion = Tensor("Motion", "worlds bodies 6")
    curve = Tensor("Curve", "worlds n 5")
    positions = Tensor("Q", "worlds n 3")
    aligned = Tensor("Q32", "n worlds 4")
    displacement = Tensor("D", "worlds n 3")
    surface = Tensor("Surface", "worlds n 3")

    @classmethod
    def at(cls, state, body, points, curve, pose, surface):
        return cls(
            integers=state.integers,
            scalars=state.scalars,
            pose=pose,
            points=points,
            motion=body.motion,
            curve=curve,
            positions=state.positions,
            aligned=state.aligned,
            displacement=state.displacement,
            surface=surface,
        )


class JointState(Struct):
    ids = Tensor("Ids", "joints 3", "int32")
    frames = Tensor("Frames", "worlds joints 2 7")
    params = Tensor("Params", "worlds joints 3")
    control = Tensor("Control", "worlds joints 5")
    values = Tensor("State", "worlds joints 3")
    multiplier = Tensor("Multiplier", "worlds joints 12")
    jacobian = Tensor("Jacobian", "worlds joints 13 12")
    weight = Tensor("Weight", "worlds joints 13")
    response = Tensor("Response", "worlds joints 13")
    error = Tensor("Error", "worlds joints 12")
    partial = Tensor("Partial", lambda d: (d.worlds, 2 * d.joints, 27))


class MaterialData(Struct):
    membrane_geometry = Tensor("Geo0", lambda d: (d.geo_counts[0], d.worlds, 4))
    membrane_coefficients = Tensor("Mat0", lambda d: (d.mat_counts[0], d.worlds, 4))
    membrane_tail = Tensor("Mat0Tail", lambda d: (d.mat_counts[0], d.worlds, 2))
    membrane_geometry_ids = Tensor("GRep0", lambda d: (d.geo_counts[0],), "int32")
    membrane_material_ids = Tensor("MRep0", lambda d: (d.mat_counts[0],), "int32")
    membrane_area = Tensor("Geo0Tail", lambda d: (d.geo_counts[0], d.worlds))
    bending_geometry = Tensor("Geo1", lambda d: (d.geo_counts[1], d.worlds, 2))
    bending_coefficients = Tensor("Mat1", lambda d: (d.mat_counts[1], d.worlds, 2))
    bending_tail = Tensor(
        "Mat1Tail", lambda d: (d.mat_counts[1], d.worlds, 1), "uint32"
    )
    bending_geometry_ids = Tensor("GRep1", lambda d: (d.geo_counts[1],), "int32")
    bending_material_ids = Tensor("MRep1", lambda d: (d.mat_counts[1],), "int32")
    tet_geometry = Tensor("Geo2", lambda d: (d.geo_counts[2], d.worlds, 8))
    tet_coefficients = Tensor("Mat2", lambda d: (d.mat_counts[2], d.worlds, 4))
    tet_tail = Tensor("Mat2Tail", lambda d: (d.mat_counts[2], d.worlds, 2))
    tet_geometry_ids = Tensor("GRep2", lambda d: (d.geo_counts[2],), "int32")
    tet_material_ids = Tensor("MRep2", lambda d: (d.mat_counts[2],), "int32")
    tet_volume = Tensor("Geo2Tail", lambda d: (d.geo_counts[2], d.worlds))
    counts = Tensor("MaterialCounts", (3, 3), "int32")
    geometry_scale = Tensor("GeometryScale", (5,))
    material_scale = Tensor("MaterialScale", (3, 6))

    def elastic(self, kind):
        prefix = "membrane" if kind == 0 else "tet"
        return SimpleNamespace(
            coefficients=getattr(self, prefix + "_coefficients"),
            tail=getattr(self, prefix + "_tail"),
            scales=self.material_scale,
            kind=kind,
        )


class MaterialHistory(Struct):
    membrane = Tensor("Prior0", lambda d: (d.element_counts[0], d.worlds, 4))
    bending = Tensor("Prior1", lambda d: (d.element_counts[1], d.worlds, 2))
    tet = Tensor("Prior2", lambda d: (d.element_counts[2], d.worlds, 4))
    tet_tail = Tensor("Prior2Tail", lambda d: (d.element_counts[2], d.worlds, 2))


class ParticleState(Struct):
    positions = Tensor("X", "n 3")
    velocity = Tensor("V", "n 3")
    deformation = Tensor("F", "n 9")
    gradient = Tensor("G", "n 9")
    mass = Tensor("M", "n")
    volume = Tensor("Vol", "n")
    plastic_volume = Tensor("Jp", "n")
    status = Tensor("Status", (1,), "int32")


class GridState(Struct):
    centers = Tensor("C", "cells 23")
    stress = Tensor("S", "cells 9")
    center_velocity = Tensor("CV", "cells 12")
    mass = Tensor("M", "nodes")
    target = Tensor("Target", "nodes 3")
    velocity = Tensor("V", "nodes 3")


class JointDrive(Struct):
    keys = Tensor("Keys", "keys", "float64")
    targets = Tensor("Targets", "keys joints", "float64")
    descendants = Tensor("Descendants", lambda d: (d.joints, d.bodies + 1), "int32")
    masses = Tensor("Masses", "worlds bodies", "float64")
    gravity = Tensor("Gravity", "worlds 3", "float64")
    clock = Tensor("Clock", (4,), "int32")
    pose = Tensor("Pose", "worlds bodies 7")
