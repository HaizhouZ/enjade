"""Plane history and live-contact classification for a vertex."""

from cutlass.cute import Boolean, Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.math.common import nextafter
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.distance.common import plane_sample, transform_point
from enjade.core.geometry.response.common import plane_boundary, warmstart_force
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.vertex.plane_completion.spec import PlaneCompletionSpec


class PlaneCompletion(KernelComponent[PlaneCompletionSpec]):
    def __init__(
        self,
        spec: PlaneCompletionSpec,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        active: GMemReadWrite[I32],
        previous_normals: GMemWrite[F32],
        recovered: GMemRead[F32],
        state: GMemReadWrite[F32],
        table: GMemRead[F32],
        pose: GMemRead[F32] | None,
        prior: GMemRead[F32] | None,
        planes: Int32,
        pose_extent: Int32,
        prior_extent: Int32,
        flags: StatusFlags[OwnerSpec],
    ) -> None:
        super().__init__(
            spec,
            integers,
            scalars,
            active,
            previous_normals,
            recovered,
            state,
            table,
            *((pose,) if pose is not None else ()),
            *((prior,) if prior is not None else ()),
            planes,
            pose_extent,
            prior_extent,
            flags,
        )
        self.integers, self.scalars = integers, scalars
        self.active, self.previous_normals, self.recovered = (
            active,
            previous_normals,
            recovered,
        )
        self.state, self.table, self.pose, self.prior = state, table, pose, prior
        self.planes, self.pose_extent, self.prior_extent, self.flags = (
            planes,
            pose_extent,
            prior_extent,
            flags,
        )

    @cute.jit
    def complete(
        self,
        prediction: bool | Boolean,
        position: CuteTensorLike,
        vertex: Int32,
        world: Int32,
        live_planes: CuteTensorLike,
    ) -> None:
        I, F = self.integers, self.scalars
        Pose, Prior = self.pose, self.prior
        planes = self.planes
        arg_plane_active = self.active
        arg_plane_previous_normals = self.previous_normals
        arg_plane_recovered = self.recovered
        arg_plane_state = self.state
        arg_plane_table = self.table
        if cutlass.const_expr(Pose is not None):
            assert Pose is not None and Prior is not None
            assert Prior is not None
        live_planes[0] = 0
        if not prediction and vertex == 0:
            for plane in cutlass.range(planes):
                for k in cutlass.range_constexpr(3):
                    arg_plane_previous_normals.store(
                        arg_plane_table.load((world, plane, k)), (world, plane, k)
                    )
        eligible = cutlass.Boolean(
            cutlass.Int32(I.load((0, Field.collision_vertex_mask))) == 0
            or cutlass.Int32(
                I.load(
                    (
                        world,
                        cutlass.Int32(I.load((0, Field.collision_vertex_mask)))
                        + vertex,
                    )
                )
            )
            > 0
        )
        shape = cutlass.Int32(-1)
        if cutlass.const_expr(Pose is not None):
            assert Pose is not None and Prior is not None
            meta = cutlass.Int32(I.load((world, Field.shape_geometry)))
            shape = cutlass.Int32(
                I.load(
                    (
                        world,
                        cutlass.Int32(I.load((world, meta + S.plane_map))) + 2 * vertex,
                    )
                )
            )
            eligible = eligible if shape == -1 else shape >= 0
        if eligible:
            for plane in cutlass.range(planes):
                st = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                was_active = cutlass.Int32(
                    arg_plane_active.load((plane, vertex, world))
                )
                for k in cutlass.range_constexpr(4):
                    st[k] = cutlass.Float32(
                        arg_plane_state.load((plane, vertex, k, world))
                    )
                body = cutlass.Int32(-1)
                point, previous, local = local_arrays(3)
                for k in cutlass.range_constexpr(3):
                    point[k] = cutlass.Float32(position[k])
                    previous[k] = cutlass.Float32(
                        F.load(
                            (
                                world,
                                cutlass.Int32(I.load((0, Field.old_q)))
                                + 3 * vertex
                                + k,
                            )
                        )
                    )
                if cutlass.const_expr(Pose is not None):
                    assert Pose is not None and Prior is not None
                    shape_active = shape >= 0
                    if shape_active:
                        body = cutlass.Int32(
                            I.load(
                                (
                                    world,
                                    cutlass.Int32(I.load((0, Field.vertex_body)))
                                    + vertex,
                                )
                            )
                        )
                        if (
                            cutlass.Float32(
                                arg_plane_state.load((plane, vertex, 7, world))
                            )
                            > 0
                        ):
                            for k in cutlass.range_constexpr(3):
                                local[k] = cutlass.Float32(
                                    arg_plane_state.load((plane, vertex, 4 + k, world))
                                )
                            transform_point(
                                Pose, world, body, local, point, self.pose_extent
                            )
                            transform_point(
                                Prior, world, body, local, previous, self.prior_extent
                            )
                if not prediction:
                    table, active = (arg_plane_table, arg_plane_active)
                    if cutlass.Int32(active.load((plane, vertex, world))) != 0:
                        for k in cutlass.range_constexpr(3):
                            st[k] = cutlass.Float32(
                                arg_plane_recovered.load((plane, vertex, k, world))
                            )
                            if not abs(cutlass.Float32(st[k])) < cutlass.Float32(
                                float("inf")
                            ):
                                self.flags.set(world, cutlass.Int32(2))
                sample_live = cutlass.Boolean(eligible)
                if cutlass.const_expr(Pose is not None):
                    assert Pose is not None and Prior is not None
                    shape_active = shape >= 0
                    if shape_active:
                        normal = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        available = cute.make_rmem_tensor(
                            cute.make_layout((1,)), cutlass.Int32
                        )
                        for k in cutlass.range_constexpr(3):
                            normal[k] = cutlass.Float32(
                                arg_plane_table.load((world, plane, k))
                            )
                        plane_sample(
                            I,
                            F,
                            Pose,
                            world,
                            vertex,
                            normal,
                            local,
                            available,
                            self.pose_extent,
                        )
                        sample_live = cutlass.Int32(available[0]) > 0
                        arg_plane_state.store(
                            cutlass.Float32(available[0]), (plane, vertex, 7, world)
                        )
                        if sample_live:
                            for k in cutlass.range_constexpr(3):
                                arg_plane_state.store(
                                    cutlass.Float32(local[k]),
                                    (plane, vertex, 4 + k, world),
                                )
                            transform_point(
                                Pose, world, body, local, point, self.pose_extent
                            )
                            transform_point(
                                Prior, world, body, local, previous, self.prior_extent
                            )
                table, active = (arg_plane_table, arg_plane_active)
                thickness = cutlass.Float32(
                    F.load(
                        (
                            world,
                            cutlass.Int32(I.load((0, Field.collision_thickness)))
                            + vertex,
                        )
                    )
                )
                boundary = (
                    plane_boundary(
                        table,
                        world,
                        plane,
                        vertex,
                        I.load((0, Field.soft_vertex_count)),
                        self.spec.cloth_fb,
                    )
                    + thickness
                )
                admission = cutlass.Float32(0.0)
                if cutlass.const_expr(self.spec.cloth_fb):
                    dist = -boundary
                    if vertex >= I.load((0, Field.soft_vertex_count)):
                        admission = cutlass.Float32(0.0005)
                else:
                    dist = -nextafter(boundary, cutlass.Float32(float("inf")))
                for k in cutlass.range_constexpr(3):
                    current_position = (
                        cutlass.Float32(point[k])
                        if Pose is not None
                        else cutlass.Float32(position[k])
                    )
                    dist += (
                        cutlass.Float32(table.load((world, plane, k)))
                        * current_position
                    )
                contact_eligible = (
                    cutlass.Int32(I.load((0, Field.collision_vertex_mask))) == 0
                    or cutlass.Int32(
                        I.load(
                            (
                                world,
                                cutlass.Int32(I.load((0, Field.collision_vertex_mask)))
                                + vertex,
                            )
                        )
                    )
                    > 0
                )
                if cutlass.const_expr(Pose is not None):
                    assert Pose is not None and Prior is not None
                    contact_eligible = sample_live
                live = (
                    contact_eligible
                    and (
                        cutlass.Int32(
                            I.load(
                                (
                                    world,
                                    cutlass.Int32(I.load((0, Field.particle_flags)))
                                    + vertex,
                                )
                            )
                        )
                        & 1
                        != 0
                        or (
                            cutlass.Int32(I.load((0, Field.body_count))) > 0
                            and vertex
                            >= cutlass.Int32(I.load((0, Field.soft_vertex_count)))
                        )
                    )
                    and (dist <= admission or (not prediction and was_active != 0))
                )
                if live:
                    live_planes[0] += 1
                    old, refresh_normal = local_arrays(2)
                    for k in cutlass.range_constexpr(3):
                        old[k] = (
                            cutlass.Float32(table.load((world, plane, 4 + k)))
                            if prediction != 0
                            else cutlass.Float32(table.load((world, plane, k)))
                        )
                        refresh_normal[k] = cutlass.Float32(
                            table.load((world, plane, k))
                        )
                    mu = cutlass.Float32(table.load((world, plane, 8)))
                    warmstart_force(
                        st,
                        old,
                        refresh_normal,
                        cutlass.Int32(active.load((plane, vertex, world))) != 0,
                        prediction == 1,
                        (
                            mu,
                            cutlass.Float32(table.load((world, plane, 10))),
                            cutlass.Float32(table.load((world, plane, 12))),
                        ),
                        st,
                        cutlass.Int32(I.load((0, Field.preserve_contact_force))) != 0,
                    )
                    active.store(1, (plane, vertex, world))
                else:
                    active.store(0, (plane, vertex, world))
                if (
                    not prediction
                    and was_active != 0
                    or cutlass.Int32(arg_plane_active.load((plane, vertex, world))) != 0
                ):
                    for k in cutlass.range_constexpr(4):
                        arg_plane_state.store(
                            cutlass.Float32(st[k]), (plane, vertex, k, world)
                        )
