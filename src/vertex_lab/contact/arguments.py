# ruff: noqa: E741
"""Compile-time contact arguments. Device calls retain their flat tensor ABI."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import tilelang.language as T

from vertex_lab.common.arguments import Struct, Tensor, WorldBuffers, arguments, view


def slot_arguments(worlds, n, ni, nf, cap, mode, analytic=False):
    types = dict(
        I=T.Tensor((worlds, ni), "int32"),
        F=T.Tensor((worlds, nf), "float32"),
        Q=T.Tensor((worlds, n, 3), "float32"),
        Counts=T.Tensor((worlds, 3), "int32"),
        Settings=T.Tensor((worlds, 14), "float32"),
        Keys=T.Tensor((worlds, 2, cap), "int32"),
        Ids=T.Tensor((worlds, 4, cap), "int32"),
        Weights=T.Tensor((worlds, 4, cap), "float32"),
        Data=T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State=T.Tensor((worlds, cap, 8), "float32"),
        Seen=T.Tensor((worlds, cap), "int32"),
        Free=T.Tensor((worlds, cap), "int32"),
        FreeCount=T.Tensor((worlds,), "int32"),
        Previous=T.Tensor((worlds, cap), "int32"),
        Control=T.Tensor((worlds, 4), "int32"),
        Rows=T.Tensor((worlds, cap), "int32"),
        Births=T.Tensor((worlds, cap), "int32"),
        Degrees=T.Tensor((worlds, n + 1), "int32"),
        Cursor=T.Tensor((worlds, n), "int32"),
        ResponseHeads=T.Tensor((worlds, 4 * cap + 2), "int32"),
        ResponseGeometry=T.Tensor(
            (worlds, cap, T.dynamic("response_geometry_fields")), "float32"
        ),
        BodyPose=T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior=T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        first=T.int32,
    )

    fields = {
        "clear_reset": "I Counts Control Degrees Cursor",
        "finish": "I F Q Counts Settings Ids Weights Data State Previous Control Rows",
        "birth": "I F Counts Settings Keys Ids Weights Data State Seen Free FreeCount Control Rows Births Degrees ResponseHeads ResponseGeometry first",
    }[mode].split()
    if mode == "birth" or (analytic and mode == "finish"):
        fields.append("BodyPose")
    if analytic and mode == "birth":
        fields.append("BodyPrior")
    return arguments(**{name: dtype for name, dtype in types.items() if name in fields})


def geometry_world(batch, world, extents):
    from vertex_lab.common.types import GeometryState

    n, ni, nf, cap = extents
    return GeometryState(
        T.make_tensor(
            batch.integers.access_ptr("rw", offset=world * ni), (ni,), "int32"
        ),
        T.make_tensor(
            batch.scalars.access_ptr("rw", offset=world * nf), (nf,), "float32"
        ),
        T.make_tensor(
            batch.positions.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
        ),
        T.make_tensor(batch.count.access_ptr("rw", offset=world * 3), (3,), "int32"),
        T.make_tensor(
            batch.keys.access_ptr("rw", offset=world * cap * 2), (cap, 2), "int32"
        ),
        T.make_tensor(
            batch.settings.access_ptr("rw", offset=world * 14), (14,), "float32"
        ),
        batch.dat_geometry,
        batch.pose,
        batch.motion,
    )


def shape_arrays(I, F, meta, *names):
    """One definition of the packed primitive geometry tables."""
    from vertex_lab.common.fields import Field
    from vertex_lab.common.fields import ShapeField as S

    layouts = {
        "shapes": (I, I[meta + S.shapes], (I[meta + S.count], 4), "int32"),
        "data": (F, I[meta + S.data], (I[meta + S.count], 15), "float32"),
        "vertices": (F, I[meta + S.points], (I[meta + S.vertices], 3), "float32"),
        "radii": (F, I[meta + S.radii], (I[meta + S.count],), "float32"),
        "triangles": (
            I,
            I[Field.surface_tri_indices],
            (I[meta + S.triangles], 3),
            "int32",
        ),
    }

    def table(name):
        buffer, offset, shape, dtype = layouts[name]
        return view(buffer, shape, offset=offset, dtype=dtype)

    return SimpleNamespace(**{name: table(name) for name in names})


@dataclass(frozen=True)
class MotionBounds:
    integers: Any
    displacement: Any
    world: Any
    curved: bool
    analytic: bool


def packet4(destination, source, store=False):
    if store:
        value = source.buffer.vload(source.indices, "float32x4")
        T.evaluate(T.stg128(destination, T.reinterpret(value, "uint32x4")))
    else:
        value = T.reinterpret(T.ldg128(source), "float32x4")
        statement = destination.buffer.vstore(destination.indices, value)
        T.buffer_store(statement.buffer, statement.value, statement.indices)


@dataclass(frozen=True)
class ContactGeometry:
    ids: Any
    weights: Any
    normal: Any
    points: Any = None
    distance: Any = None
    status: Any = None
    key: Any = None


def slot_views(record):
    from dataclasses import fields

    from vertex_lab.common.types import ContactSlots

    return ContactSlots(
        **{f.name: getattr(record, f.name.title()) for f in fields(ContactSlots)}
    )


@dataclass(frozen=True)
class DatPair:
    kind: Any
    coefficients: Any
    gaps: Any
    owners: Any
    ids: Any = None
    normal: Any = None


@dataclass(frozen=True)
class ShapeState:
    tables: Any
    pose: Any
    positions: Any = None
    motion: Any = None


class AssemblyContacts(Struct):
    ids = Tensor("SlotIds", "worlds 4 cap", "int32")
    weights = Tensor("SlotWeights", "worlds 4 cap")
    data = Tensor("ContactData", lambda d: (d.worlds, 32 if d.analytic else 16, d.cap))
    response = Tensor("ContactResponse", "worlds 5 cap")
    inputs = Tensor("ContactInputs", "worlds cap 20")
    sources = Tensor("ContactSources", lambda d: (d.worlds, 8 * d.cap), "int32")
    ends = Tensor("ContactEnds", "worlds n", "int32")


class GeometryBuffers(WorldBuffers):
    count = Tensor("Count", "worlds 3", "int32")
    keys = Tensor("Keys", "worlds cap 2", "int32")
    settings = Tensor("Settings", "worlds 14")


class SlotBuffers(Struct):
    keys = Tensor("Keys", "worlds 2 cap", "int32")
    ids = Tensor("Ids", "worlds 4 cap", "int32")
    weights = Tensor("Weights", "worlds 4 cap")
    data = Tensor("Data", "worlds contact_fields cap")
    state = Tensor("State", "worlds cap 8")
    seen = Tensor("Seen", "worlds cap", "int32")
    control = Tensor("Control", "worlds 4", "int32")
    rows = Tensor("Rows", "worlds cap", "int32")
    births = Tensor("Births", "worlds cap", "int32")
    degrees = Tensor("Degrees", lambda d: (d.worlds, d.n + 1), "int32")
    previous = Tensor("Previous", "worlds cap", "int32")
