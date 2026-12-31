"""Immutable borrowed shape views for the contact and sweep stages."""

from __future__ import annotations

from dataclasses import dataclass, replace

from cutlass.cute import Float, Integer
from kCuteDSL.contracts import ContractBase
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.features.spec import ShapeTableSpec


@dataclass(frozen=True)
class ShapeStateData(ContractBase):
    """Borrow packed shape tables and scene tensors without raw device views."""

    pose: GMemRead[F32]
    shapes: PackedShapeIntegers
    data: PackedShapeScalars
    pose_extent: int | Integer
    triangle_count: int | Integer
    positions: GMemRead[F32] | None = None
    triangles: PackedShapeIntegers | None = None
    motion: GMemRead[F32] | None = None
    vertices: PackedShapeScalars | None = None
    radii: PackedShapeScalars | None = None
    packed: tuple[GMemRead[I32], GMemRead[F32]] | None = None

    def with_pose(self, pose: GMemRead[F32]) -> ShapeStateData:
        return replace(self, pose=pose)

    @classmethod
    def from_packed(
        cls,
        I: GMemRead[I32],
        F: GMemRead[F32],
        pose: GMemRead[F32],
        pose_extent: int | Integer,
        *,
        positions: GMemRead[F32] | None = None,
        motion: GMemRead[F32] | None = None,
        extended: bool = True,
    ) -> ShapeStateData:
        """Borrow triangle connectivity or swept support from fixed packed offsets."""
        meta = I.load(Field.shape_geometry)
        shapes = PackedShapeIntegers(
            ShapeTableSpec(S.shape_stride), I, I.load(meta + S.shapes)
        )
        data = PackedShapeScalars(
            ShapeTableSpec(S.data_stride), F, I.load(meta + S.data)
        )
        vertices = PackedShapeScalars(ShapeTableSpec(3), F, I.load(meta + S.points))
        triangle_count = I.load(meta + S.triangles)
        if motion is not None:
            radii = PackedShapeScalars(ShapeTableSpec(1), F, I.load(meta + S.radii))
            return cls(
                pose,
                shapes,
                data,
                pose_extent,
                triangle_count,
                motion=motion,
                vertices=vertices,
                radii=radii,
            )
        triangles = PackedShapeIntegers(
            ShapeTableSpec(3), I, I.load(Field.surface_tri_indices)
        )
        return cls(
            pose,
            shapes,
            data,
            pose_extent,
            triangle_count,
            positions=positions,
            triangles=triangles,
            vertices=vertices,
            packed=(I, F) if extended else None,
        )


@dataclass(frozen=True)
class MotionBoundsData(ContractBase):
    integers: CuteTensorLike
    displacement: CuteTensorLike
    world: Integer | int
    curved: bool
    analytic: bool


@dataclass(frozen=True)
class ContactGeometryData(ContractBase):
    ids: CuteTensorLike | None
    weights: CuteTensorLike
    normal: CuteTensorLike
    points: CuteTensorLike | None = None
    distance: CuteTensorLike | None = None
    status: CuteTensorLike | None = None
    key: CuteTensorLike | None = None


class PackedShapeIntegers(KernelComponent[ShapeTableSpec]):
    """Borrow a row-major integer table inside the packed geometry buffer."""

    def __init__(
        self,
        spec: ShapeTableSpec,
        source: GMemRead[I32],
        offset: int | Integer,
        stride: int | Integer | None = None,
    ) -> None:
        super().__init__(spec, source, offset, stride)
        self._source = source
        self._offset = offset
        self._stride = spec.columns if stride is None else stride

    @cute.jit
    def load(self, row: int | Integer, column: int | Integer = 0) -> int | Integer:
        return self._source.load(self._offset + row * self._stride + column)


class PackedShapeScalars(KernelComponent[ShapeTableSpec]):
    """Borrow a row-major float table inside the packed geometry buffer."""

    def __init__(
        self,
        spec: ShapeTableSpec,
        source: GMemRead[F32],
        offset: int | Integer,
        stride: int | Integer | None = None,
    ) -> None:
        super().__init__(spec, source, offset, stride)
        self._source = source
        self._offset = offset
        self._stride = spec.columns if stride is None else stride

    @cute.jit
    def load(self, row: int | Integer, column: int | Integer = 0) -> float | Float:
        return self._source.load(self._offset + row * self._stride + column)


class PackedPoseWindow(KernelComponent[ShapeTableSpec]):
    """Borrow one packed world of pose rows while keeping a leading world axis."""

    def __init__(
        self,
        spec: ShapeTableSpec,
        source: GMemRead[F32],
        world: int | Integer,
        bodies: int | Integer,
        width: int | Integer,
    ) -> None:
        super().__init__(spec, source, world, bodies, width)
        self._source = source
        self._world = world
        self._bodies = bodies
        self._width = width

    def __getitem__(
        self, coord: tuple[int | Integer, int | Integer, int | Integer]
    ) -> float | Float:
        _, body, field = coord
        return self._source.load(
            (0, 0, (self._world * self._bodies + body) * self._width + field)
        )


class PackedPositionWindow(KernelComponent[ShapeTableSpec]):
    """Borrow one world's contiguous XYZ rows while retaining its world offset."""

    def __init__(
        self, spec: ShapeTableSpec, source: GMemRead[F32], world: int | Integer
    ) -> None:
        super().__init__(spec, source, world)
        self._source = source
        self._world = world

    def __getitem__(
        self, coord: tuple[int | Integer, int | Integer, int | Integer]
    ) -> float | Float:
        _, vertex, axis = coord
        return self._source.load((self._world, 0, 3 * vertex + axis))
