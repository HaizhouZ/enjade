"""Bind the bounded spatial LP to a deformable or articulated mesh using live DAT buffers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np
from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import core_kernels, solver_kernels
from enjade.core.fields.spec import Field
from enjade.solver.hybrid_dat.dat_joint import RowLaunch

if TYPE_CHECKING:
    import numpy.typing as npt

    from enjade.core.capabilities import (
        BoundaryParticles,
        BoundarySettings,
        SearchContact,
        SearchGeometry,
        SearchLayout,
        SearchModelData,
        SearchPlanes,
    )
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.joints import JointModel
    from enjade.core.layout.rigid_data import RigidBodyStateData
    from enjade.solver.assembly.bsr.step import (
        AssemblyParticles,
        GridContactSettings,
        GridGeometryData,
        MPMSettingsView,
    )
    from enjade.solver.hybrid_dat.grid import (
        GridDATState,
        LocalGridDAT,
        MixedGridModel,
        MixedGridSolver,
    )
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep
    from enjade.solver.hybrid_dat.rows import JointTables
    from enjade.solver.hybrid_dat.sections import SectionMotion

    class SpatialParticleSettings(MPMSettingsView, BoundarySettings, Protocol):
        @property
        def local_dat(self) -> bool: ...

    class SpatialParticles(AssemblyParticles, BoundaryParticles, Protocol):
        @property
        def settings(self) -> SpatialParticleSettings: ...

    class SpatialData(SearchModelData, GridGeometryData, Protocol):
        @property
        def dat_group(self) -> gpu.Tensor | npt.NDArray[np.generic] | None: ...
        @property
        def vertex_body(self) -> gpu.Tensor | npt.NDArray[np.generic] | None: ...
        @property
        def tri_indices(self) -> gpu.Tensor | npt.NDArray[np.generic]: ...
        @property
        def tet_indices(self) -> gpu.Tensor | npt.NDArray[np.generic]: ...

    class SpatialContact(SearchContact, GridContactSettings, Protocol):
        @property
        def dat_bound_push(self) -> float: ...

    class SpatialModel(SearchGeometry, MixedGridModel, Protocol):
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def planes(self) -> SearchPlanes: ...
        @property
        def data(self) -> SpatialData: ...
        @property
        def contact(self) -> SpatialContact: ...
        @property
        def mpm(self) -> SpatialParticles | None: ...
        @property
        def joints(self) -> Sequence[JointModel]: ...
        @property
        def rod_sections(self) -> tuple[int, int, gpu.Tensor, int] | None: ...
        @property
        def mpm_point_pairs(self) -> bool: ...

    class SpatialDAT(GridDATState, Protocol):
        @property
        def search_builder(self) -> object | None: ...

        initializers: tuple[Callable[[], object], ...]

        def terminal_search(self) -> Self: ...

    class SpatialSolver[DatT: SpatialDAT](MixedGridSolver, Protocol):
        @property
        def dat(self) -> DatT: ...
        @dat.setter
        def dat(self, value: DatT) -> None: ...
        @property
        def before_outer(self) -> tuple[Callable[[], object], ...]: ...
        @before_outer.setter
        def before_outer(self, value: tuple[Callable[[], object], ...]) -> None: ...

        joint_acceptance: JointBlockStep | None
        point_calls: tuple[gpu.BoundLaunch, ...]
        section_accept: Callable[[bool], object] | None

        @property
        def point_publish(self) -> tuple[gpu.BoundLaunch, ...]: ...
        def accept(self, reset: bool) -> None: ...

    class PointScheduleDAT(Protocol):
        @property
        def search(self) -> dict[bool, tuple[Callable[[], object], ...]]: ...

    class PointScheduleSolver(Protocol):
        local_grid_accept: tuple[Callable[[], object], ...]
        final_accept: Callable[[bool], None] | None

        @property
        def dat(self) -> PointScheduleDAT: ...
        @property
        def before_outer(self) -> tuple[Callable[[], object], ...]: ...


def allocate_rows(
    rows: int, *, local: bool, storage: gpu.Tensor | None = None
) -> tuple[gpu.Tensor, gpu.Tensor, gpu.Tensor, gpu.Tensor]:
    """LP inputs in admission order. Expanded grid rows also store 14 node IDs."""
    width = 16 if local else 2
    if width * rows >= 1 << 31:
        raise ValueError("Hybrid DAT exceeds encoded row capacity")
    sparse = rows >= 1 << 20
    cols = gpu.empty(width * rows, dtype=gpu.int32, sparse=sparse)
    values = (
        storage[: 28 * rows].view("float64")
        if storage is not None
        else gpu.empty(14 * rows, dtype="float64", sparse=sparse)
    )
    bounds = gpu.empty(rows, dtype="float64", sparse=sparse)
    return cols, values, bounds, gpu.zeros(1, dtype=gpu.int32)


def final_row_capacity(model: SearchGeometry, capacity: int) -> int:
    from enjade.solver.hybrid_dat.joint_dat import JOINT_ROWS

    assert model.data.vertex_body is not None
    rigid_vertices = len(model.data.vertex_body) - model.soft_vertex_count
    joint_rows = sum(JOINT_ROWS[joint.kind][1] for joint in model.joints)
    return 6 * rigid_vertices + joint_rows + 4 * capacity


def box_rows(soft: int, counts: tuple[int, ...]) -> npt.NDArray[np.int32]:
    """Keep body, sign, vertex, axis order without scanning all vertices per body."""
    rows = np.empty((6 * sum(counts), 2), dtype=np.int32)
    axes = np.array([[1, 2, 3], [-1, -2, -3]], dtype=np.int32)[:, None, :]
    start = 0
    for count in counts:
        stop = start + count
        block = rows[6 * start : 6 * stop].reshape(2, count, 3, 2)
        block[..., 0] = np.arange(soft + start, soft + stop, dtype=np.int32)[:, None]
        block[..., 1] = axes
        start = stop
    return rows


def _rigid_surface(
    world: SearchLayout, rigid: RigidBodyStateData[gpu.Tensor], soft: int
) -> tuple[gpu.Tensor, gpu.Tensor]:
    from enjade.core.layout.mesh import tensor

    counts = tuple(body.slot_count for body in world.model.bodies)
    # The rigid surface allocator shares points only after checking their exact
    # layout and values. Box rows also depend on the soft vertex prefix.
    key = (rigid.points, soft, counts)
    cache = world.preparation.spatial_surfaces
    if key not in cache:
        rest = tensor(rigid.points, "float64")
        cache[key] = rest, gpu.tensor(box_rows(soft, counts))
    return cache[key]


class MeshSpatial:
    final_dat: SpatialDAT | None = None

    def __init__[DatT: SpatialDAT](
        self,
        solver: SpatialSolver[DatT],
        model: SpatialModel,
        tables: JointTables,
        *,
        ratio_probe: int,
        final_ubt: bool,
        cloth_final_lp: str,
    ) -> None:
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        if g.displacement.shape[0] != 1 or (
            model.data.dat_group is not None and model.mpm is None
        ):
            raise ValueError(
                "Mesh Hybrid DAT requires a single world and independent points"
            )
        if j is None:
            if model.joints or any(b.mode != "static" for b in model.bodies):
                raise ValueError(
                    "Point-only Hybrid DAT requires stationary mesh obstacles"
                )
            # Fixed surface vertices have zero chord and no rigid motion modes.
            ns, nb = nv, 0
        if (j is not None or len(model.planes)) and not model.single_ground_plane:
            raise ValueError(
                "Mesh Hybrid DAT currently requires one horizontal plane at z=0"
            )
        self.buffers: list[gpu.Tensor] = []

        def hold(buffer: gpu.Tensor) -> gpu.Tensor:
            self.buffers.append(buffer)
            return buffer

        def array(
            data: npt.ArrayLike
            | Sequence[float | np.float32 | np.float64]
            | Sequence[Sequence[float | np.float32 | np.float64]],
            dtype: str,
        ) -> gpu.Tensor:
            return hold(gpu.tensor(np.asarray(data, dtype)))

        def empty(shape: gpu.Shape, dtype: str) -> gpu.Tensor:
            return hold(gpu.empty(shape, dtype=dtype))

        c = dat.candidates
        world = solver.dat.search_data.world
        budget = world.mesh_budget
        assert budget is not None
        header = world.header
        capacity = int(dat.search_data.capacity)
        stride = c.Geometry.shape[-1]
        gamma = float(np.float32(model.contact.dat_gamma))
        delta, status = g.displacement, g.status
        a, t = (j.rigid.anchor, j.rigid.trial) if j is not None else (g.anchor, g.trial)
        modes = empty((max(nb, 1), 4, 3, 3), "float64")
        if nb:
            assert j is not None and model.data.vertex_body is not None
            # Model.validate checks the owner order before World packs it.
            if model.data.vertex_body.shape != (nv,) or j.rigid.points.shape != (
                nv - ns,
                3,
                1,
            ):
                raise ValueError(
                    "Mesh Hybrid DAT requires contiguous body vertices in body order"
                )
            offset = int(header[Field.vertex_body])
            owner = g.integers[0, offset : offset + nv]
            ranges = j.rigid.ranges
            rest, faces = _rigid_surface(world, j.rigid, ns)
            fixed = array([b.mode == "static" for b in model.bodies], "i")
        else:
            owner = hold(gpu.full(nv, -1, dtype=gpu.int32))
            ranges = hold(gpu.zeros(1, dtype=gpu.int32))
            faces = empty((0, 2), "int32")
            rest, fixed = modes, owner
        # Tetrahedral surface vertices and static mesh proxies keep their existing modes.
        scalar_cloth = hold(gpu.zeros((max(1, nv),), dtype=gpu.int32))
        if cloth_final_lp == "scalar" and model.soft_vertex_count:
            from enjade.core.layout.mesh import tensor

            stream = gpu.current_stream().native_handle
            kernels = core_kernels().layout.mesh_init.kernel
            triangles = tensor(model.data.tri_indices, gpu.int32)
            tets = tensor(model.data.tet_indices, gpu.int32)
            if len(triangles):
                edges = gpu.empty((0, 4), dtype=gpu.int32)
                kernels.membership_geometry_surface(
                    triangles.as_cute(1),
                    edges.as_cute(1),
                    scalar_cloth.as_cute(0),
                    stream,
                )
            if len(tets):
                kernels.membership_tetrahedra(
                    tets.as_cute(1), scalar_cloth.as_cute(0), stream
                )
            if nv > model.soft_vertex_count:
                scalar_cloth[model.soft_vertex_count :].fill_(0)
        if model.mpm is not None:
            group = model.mpm.fem_offset
            assert isinstance(model.data.dat_group, gpu.Tensor)
            with allow_host_comm(
                reason="Validate plane and contact group layouts at bind time"
            ):
                invalid_groups = not np.array_equal(
                    model.data.dat_group.numpy()[group:], np.arange(group, ns)
                )
            if invalid_groups:
                raise ValueError("MPM Hybrid DAT requires independent FEM vertices")
            scalar_cloth[:group].fill_(1)
        desc, frames, joint_cols = tables
        desc, frames = array(desc, "i"), array(frames, "d")
        nj = len(joint_cols)
        jc = array(joint_cols + 3 * ns, "i")
        jv, jh = empty((nj, 14), "float64"), empty((nj,), "float64")
        n = 3 * ns + 7 * nb
        packed = hold(gpu.zeros((2 * n + 9,)))
        packed[:n].fill_(1.0)
        caps = empty((n,), "float64")
        unit = empty((n,), "float32")
        words = (capacity + 7) // 8
        # Scatter has consumed Raw before final selection. The next search
        # reconstructs it from Canonical and the new query results.
        ids = dat.search_data.Raw.view(4 * capacity)
        self.live_count = c.I[0, Field.candidate_count : Field.candidate_count + 1]
        plane = dat.iteration.Caps
        mask_offset = int(header[Field.collision_vertex_mask])
        rows = faces.shape[0] + nj + ids.shape[0]
        local = model.mpm is not None
        self.local_grid: LocalGridDAT | None = None
        self.preclip: Callable[[], None] | None = None
        lp = allocate_rows(
            rows, local=local, storage=j.row_storage if j is not None else None
        )
        self.buffers.extend(lp)
        cols, vals, bounds, count = lp
        prefix = None if local else empty((words + 1,), "int32")
        if local:
            self.selected_count = count
        else:
            assert prefix is not None
            self.selected_count = prefix[-1:]
        tolerance = 8e-7 * float(np.float32(model.units_per_meter))
        import cutlass

        from enjade.solver.hybrid_dat import dat_joint as dat_kernels
        from enjade.solver.hybrid_dat.dat_rows import bind_admission

        i32, f32 = cutlass.Int32, cutlass.Float32
        scalars = g.scalars.view(-1)
        src = dat_kernels.SpatialSourceRows(
            faces,
            owner,
            jc,
            ids,
            self.selected_count,
            c.I.view(-1)[g.integers.shape[1] :],
            rest,
            modes,
            jv,
            jh,
            caps,
            a,
            t,
            c.Geometry,
            c.Coefficients,
            delta,
            g.positions,
            scalars[int(header[Field.collision_thickness]) :],
            c.I.view(-1)[mask_offset:],
            status,
            i32(faces.shape[0]),
            i32(nj),
            i32(ids.numel()),
            i32(ns),
            i32(stride),
            cutlass.Float64(gamma),
            f32(float(tolerance)),
            f32(model.contact.dat_bound_push * model.units_per_meter),
            cutlass.Boolean(bool(mask_offset)),
            scalar_cloth,
        )
        cache = empty((max(1, 12 * (nv - ns)),), "float64")
        chords = vals if vals.numel() >= 3 * nv else empty((3 * nv,), "float64")
        upper, flip = empty((n,), "float64"), empty((n,), "int32")
        chord_threads = ((ns + nb + 31) // 32) * 32 + 12 * (nv - ns)
        self.stages: list[Callable[[], object]] = []
        self.rod: SectionMotion | None = None
        if model.rod_sections is not None:
            from enjade.solver.hybrid_dat.sections import SectionMotion

            if ratio_probe != 3 or cloth_final_lp != "scalar":
                raise ValueError("Cosserat sections require scalar unit DAT")
            self.rod = SectionMotion(
                budget,
                model.rod_sections,
                g,
                plane,
                count,
                cols,
                vals,
                packed,
                unit,
            )
            self.stages.append(self.rod.caps)
        if nb:
            self.stages.append(
                RowLaunch(
                    solver_kernels().hybrid_dat.admission.kernel.decompose_velocity,
                    a,
                    t,
                    i32(nb),
                    modes,
                    status,
                    blocks=(nb + 3) // 4,
                )
            )
        self.stages.append(
            RowLaunch(
                solver_kernels().hybrid_dat.joint_sources.kernel.prepare_point_modes,
                *src,
                plane,
                fixed,
                i32(nb),
                i32(nv - ns),
                caps,
                packed,
                cache,
                chords,
                blocks=(chord_threads + 127) // 128,
            )
        )
        if nj:
            self.stages.append(
                RowLaunch(
                    solver_kernels().hybrid_dat.joint_sources.kernel.joint_rows,
                    a,
                    t,
                    modes,
                    desc,
                    frames,
                    status,
                    jv,
                    jh,
                    blocks=desc.shape[0],
                )
            )
        if local:
            from enjade.solver.hybrid_dat.grid import GridLimits, LocalGridDAT

            if budget.needs_grid_preclip(model):
                self.preclip = GridLimits(solver, model, spatial=True).preclip

            self.local_grid = LocalGridDAT(solver, model, lp, unit, cloth=scalar_cloth)
            self.stages.append(self.local_grid.rows)
        else:
            assert prefix is not None
            masks = empty((words,), "uint32")
            totals = empty((512,), "int32")
            self.stages.extend(
                (
                    RowLaunch(
                        solver_kernels().hybrid_dat.joint_sources.kernel.spatial_select_prepared,
                        *src,
                        chords,
                        self.live_count,
                        i32(capacity),
                        masks,
                        prefix,
                        totals,
                        ids,
                        blocks=None,
                    ),
                    RowLaunch(
                        solver_kernels().hybrid_dat.joint_sources.kernel.spatial_pack_cached_velocity,
                        *src,
                        count,
                        cols,
                        vals,
                        bounds,
                        cache,
                        blocks=None,
                    ),
                )
            )
        self.stages.append(
            RowLaunch(
                solver_kernels().hybrid_dat.joint_sources.kernel.prepare_objective,
                a,
                t,
                cache,
                ranges,
                delta,
                caps,
                i32(ns),
                i32(nb),
                upper,
                flip,
                packed,
                count,
                cols,
                vals,
                bounds,
                i32(ratio_probe),
                scalar_cloth,
                i32(budget.share),
                blocks=None,
            )
        )
        if self.rod is not None:
            self.stages.append(self.rod.merge)
        if final_ubt:
            tightened = empty((n,), "float32")
            tighten = RowLaunch(
                solver_kernels().hybrid_dat.admission.kernel.tighten_final,
                count,
                cols,
                vals,
                bounds,
                packed,
                tightened,
                blocks=min(32, budget.share),
            )

            def apply_ubt() -> None:
                tightened.copy_(packed[:n])
                tighten()
                packed[:n].copy_(tightened)

            self.stages.append(apply_ubt)
        self.admission, solve_lp = bind_admission(
            *lp, packed, unit, status, tolerance, budget=budget
        )
        self.stages.extend(
            [
                solve_lp,
                RowLaunch(
                    solver_kernels().hybrid_dat.admission.kernel.restore_ratios,
                    unit,
                    upper,
                    flip,
                    i32(n),
                    blocks=budget.workers(n),
                ),
                RowLaunch(
                    solver_kernels().hybrid_dat.admission.kernel.accept_spatial_motion,
                    unit,
                    caps,
                    a,
                    t,
                    modes,
                    delta,
                    i32(ns),
                    i32(nb),
                    status,
                    delta,
                    g.factors,
                    a,
                    scalar_cloth,
                    blocks=(max(3 * ns, 12 * nb) + 127) // 128,
                ),
            ]
        )
        if self.rod is not None:
            self.stages.insert(-1, self.rod.scatter)
        if self.local_grid is not None:
            self.stages.append(self.local_grid.lift)
        if j is not None:
            j.bind_maximal_path(model)
            j.disable_rows()
            j.solve = self.solve
            j.call_publish = lambda: None
        self.row_count = count

    def solve(self) -> None:
        for launch in self.stages:
            launch()


def bind_point_schedule(
    solver: PointScheduleSolver,
    terminal: PointScheduleDAT,
    prepare: tuple[Callable[[], object], ...],
    solve: tuple[Callable[[], object], ...],
    publish: tuple[Callable[[], object], ...],
    intermediate: tuple[Callable[[], object], ...],
) -> None:
    """Share the sweep, admission and publication order across point and grid layouts."""
    search = terminal.search[False]
    if intermediate:
        solver.local_grid_accept = (
            *prepare,
            *solver.dat.search[False],
            search[-1],
            *intermediate,
            *publish,
        )
    stages = (*solver.before_outer, *prepare, *search, *solve, *publish)

    def accept(reset: bool) -> None:
        for stage in stages:
            stage()

    solver.final_accept = accept


def bind_final_dual[DatT: SpatialDAT](
    solver: SpatialSolver[DatT],
    model: SpatialModel,
    tables: JointTables,
    *,
    ratio_probe: int = 0,
    final_ubt: bool = False,
    cloth_final_lp: str = "scalar",
) -> MeshSpatial:
    """Share the live state and attach the component LP only to final acceptance."""
    from copy import copy

    final = copy(solver)
    final.dat = solver.dat.terminal_search()
    final.joint_acceptance = copy(solver.joint_acceptance)
    final.point_calls = ()
    dual = MeshSpatial(
        final,
        model,
        tables,
        ratio_probe=ratio_probe,
        final_ubt=final_ubt,
        cloth_final_lp=cloth_final_lp,
    )
    # Use the same motion preparation for intermediate and terminal searches.
    # Grid projection must precede the swept box expansion on both paths.
    project = (dual.rod.project,) if dual.rod is not None else ()
    preclip = (dual.preclip,) if dual.preclip is not None else ()
    cover = (dual.local_grid.cover,) if dual.local_grid is not None else ()
    final.dat.initializers = (*preclip, *final.dat.initializers, *cover)
    if final.joint_acceptance is None:
        dual.final_dat = final.dat  # Bound search kernels hold weak references.
        solver.before_outer = (*solver.before_outer, *project)
        intermediate = (
            (dual.solve,)
            if dual.rod is not None
            else (dual.local_grid.intermediate,)
            if dual.local_grid is not None
            else ()
        )
        bind_point_schedule(
            solver,
            final.dat,
            final.dat.initializers,
            (dual.solve,),
            solver.point_publish,
            intermediate,
        )
    else:
        if dual.rod is not None:
            # Always use the coupled spatial LP for these sections, including
            # the intermediate sweeps of a moving articulated scene.
            final.dat.initializers = (*project, *final.dat.initializers)
            solver.section_accept = final.accept
        solver.final_accept = final.accept
    return dual
