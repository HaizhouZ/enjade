"""CUDA graph bindings for the solid MPM factored grid operator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Protocol

from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fluid_solid_kernels, mpm_kernels
from enjade.core.fields.spec import SHELL_ROWS, Field
from enjade.core.geometry.contact import ContactModel
from enjade.core.layout.plan import material_ranges
from enjade.core.state import BindingOwner

if TYPE_CHECKING:
    from enjade.core.capabilities import ContactStages
    from enjade.core.contracts import DATReport
    from enjade.core.data import IntegrationData
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.contact_data import (
        ContactCandidatesData,
        DATIterationData,
        SearchData,
    )
    from enjade.core.layout.data import TransitionPhase
    from enjade.core.layout.joints import JointModel
    from enjade.core.layout.rigid_data import RigidBodyStateData
    from enjade.solver.assembly.bsr.step import AssemblyAlgo, GridModel, GridWorld
    from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

    class LocalDATState(Protocol):
        @property
        def candidates(self) -> ContactCandidatesData[gpu.Tensor]: ...
        @property
        def iteration(self) -> DATIterationData[gpu.Tensor]: ...
        @property
        def search_data(self) -> SearchData[gpu.Tensor]: ...
        @property
        def body(self) -> RigidBodyStateData[gpu.Tensor]: ...
        @property
        def refinement_rounds(self) -> int: ...

    class LocalSolver(Protocol):
        @property
        def dat(self) -> LocalDATState: ...
        @property
        def assembly(self) -> AssemblyAlgo | MPMAssemblyAlgo: ...
        @property
        def integration(self) -> IntegrationData[gpu.Tensor]: ...

    class RefinementKernels(Protocol):
        @property
        def initialize_dat(self) -> gpu.NativeKernel: ...
        @property
        def initialize_refinement(self) -> gpu.NativeKernel: ...
        def planes(self, analytic: bool) -> gpu.NativeKernel: ...

    class GridDATState(LocalDATState, Protocol):
        @property
        def refinement(self) -> RefinementKernels: ...
        @property
        def propagation(self) -> tuple[Callable[[], object], ...]: ...
        @property
        def plane_count(self) -> int: ...
        @property
        def integration(self) -> IntegrationData[gpu.Tensor]: ...
        @property
        def search(self) -> dict[bool, tuple[Callable[[], object], ...]]: ...
        def terminal_search(self) -> GridDATState: ...
        def bind(
            self, kernel: gpu.NativeKernel, *scalars: object
        ) -> gpu.BoundLaunch: ...
        def refine(self) -> None: ...
        def search_chord(self, reset: bool, *, prescribed: bool = False) -> None: ...
        def advance(self, reset: bool, *, prescribed: bool = False) -> None: ...

    class GridSolver(LocalSolver, Protocol):
        @property
        def dat(self) -> GridDATState: ...
        @property
        def contact(self) -> ContactStages: ...
        @property
        def plane_count(self) -> int: ...
        @property
        def plane_table(self) -> gpu.Tensor: ...

    class MixedGridSolver(GridSolver, Protocol):
        grid_limits: GridLimits | None
        dat_counters: tuple[gpu.Tensor, ...]
        local_grid_accept: tuple[Callable[[], object], ...]
        final_accept: Callable[[bool], None] | None

        @property
        def before_outer(self) -> tuple[Callable[[], object], ...]: ...
        @property
        def transitions(
            self,
        ) -> dict[TransitionPhase, tuple[Callable[[], object], ...]]: ...

    class MixedGridModel(GridModel, Protocol):
        @property
        def joints(self) -> Sequence[JointModel]: ...
        @property
        def units_per_meter(self) -> float: ...
        @property
        def rod_sections(self) -> tuple[int, int, gpu.Tensor, int] | None: ...

    class MotionModel(Protocol):
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def joints(self) -> Sequence[JointModel]: ...


class SolidGrid(BindingOwner):
    grid_only: bool
    predict: tuple[Callable[[], None | gpu.Tensor], ...]
    begin: tuple[Callable[[], None | gpu.Tensor], ...]
    commit: tuple[Callable[[], None | gpu.Tensor], ...]
    load: gpu.BoundLaunch

    def __init__(
        self, assembly: MPMAssemblyAlgo, grid_only: bool, w: GridWorld
    ) -> None:
        assert w.mesh_budget is not None
        m, g, d = assembly.mpm, assembly.grid, assembly.data
        cfg = m.settings
        self.grid_only = grid_only
        count = sum(len(section.strain) for section in m.sections)
        self.shell_rows = SHELL_ROWS * count
        self.sorted_transfer = w.mesh_budget.bin_transfer(m)
        total = len(d.solution)
        # Bulk descriptors occupy the prefix. Each reduced quadrature
        # point appends a warp of stencil indices and factored modes.
        bulk_size = m.nodes * 18 if m.bulk is not None else 0
        size = 32 * (3 * SHELL_ROWS + 5)
        self.cells = w.scratch(
            "grid_cells",
            (m.nodes * 9 + 32 * count,) if count else (m.nodes, 9),
            gpu.int32,
        )
        self.tangent = w.scratch(
            "grid_tangent", (bulk_size + count * size,) if count else (m.nodes, 18)
        )
        history = assembly.contact_history
        inputs = assembly.contact_inputs
        assert history is not None and inputs is not None
        plane = assembly.plane if assembly.call_plane_blocks is not None else None
        self.sparse = int(not grid_only or plane is not None)
        self.support_grid = w.mesh_budget.warp_grid(total)
        blocks = w.mesh_budget.workers(m.nodes)
        kernels = mpm_kernels().mpm_grid_assembly.kernel.assemble
        # Absent operands use descriptors from existing arrays of the same
        # type. Only stages with live operands are submitted.
        fields = (
            cfg.nodes,
            m.nodes,
            total,
            d.body_dofs,
            int(grid_only),
            self.sparse,
            cfg.spacing,
            cfg.dt,
            *(
                t.cute_flat
                for t in (
                    g.grid_ids,
                    g.grid_map,
                    g.layout,
                    w.integers,
                    m.status,
                    d.diagnostic,
                    d.rows,
                    d.metadata,
                    d.coefficients,
                    w.scalars,
                    m.parameters,
                    m.centers,
                    w.position_data,
                    m.grid_v,
                    d.inverse,
                    d.rhs,
                    d.bulk_diagonal,
                    self.cells,
                    self.tangent,
                    history.control,
                    history.rows,
                    g.mapped,
                    inputs,
                )
            ),
            inputs.shape[1],
            inputs.strides[1],
            m.surface,
            0 if plane is None else plane.active.shape[0],
            0 if plane is None else plane.active.strides[0],
            (total + 31) // 32,
            g.bits.cute_flat,
            (g.layout if plane is None else plane.active).cute_flat,
            material_ranges(assembly.material.rows),
            assembly.material.columns.cute_flat,
            g.degrees.cute_flat,
            assembly.grid_words,
            len(d.metadata),
            assembly.row_scan.result.cute_flat,
        )

        def bind(stage: int, workers: int = blocks) -> gpu.BoundLaunch:
            return gpu.BoundLaunch(
                kernels(stage, m.field_count > 1 and stage == 0), workers, *fields
            )

        self.pressure, self.pressure_count = m.mass[:0], m.status[:0]
        self.sweep = self.pressure_calls = self.begin = self.pair_limits = ()
        implicit = ContactModel.MPM_IMPLICIT in w.contact_models
        external = (
            implicit
            and m.implicit_boundary
            and bool({ContactModel.ANALYTIC, ContactModel.VT} & w.contact_models)
        )
        pairs_enabled = ContactModel.PP in w.contact_models
        inter_field = pairs_enabled and m.field_count > 1
        boundary = external or (m.implicit_boundary and inter_field)
        self.loaded_fields = (
            w.scratch("pressure_fields", (m.field_count,), gpu.int32)
            if external or inter_field
            else m.status[:0]
        )
        section = (
            w.scratch("grid_sections", (len(m.centers), 8))
            if boundary and m.sections
            else m.mass[:0]
        )
        self.arc = m.mass[:0]
        if m.sections:
            self.begin = self._split_fields(assembly, section, w)
        if implicit:
            pairs = (
                w.mesh_budget.grid_pairs(len(m.x), w.model.contact.capacity)
                if pairs_enabled
                else 0
            )
            capacity = 3 * pairs + (inputs.shape[1] if external else 0)
            self.pressure = w.scratch("grid_pressure", (capacity, 12, 4))
            self.pressure_count = w.scratch("grid_pressure_count", (1,), gpu.int32)
            self.pressure_calls = (self.pressure_count.zero_,)
            if len(self.loaded_fields):
                self.begin += (self.loaded_fields.zero_,)
            if pairs_enabled:
                self._bind_fields(assembly, pairs, section, w)
        self.begin += (bind(0),)
        if external:
            self._bind_pressure(assembly, section, w)
        self._inertia = bind(1)
        self._publish = bind(3)
        self.load = bind(5)
        if grid_only:
            self.pattern = (bind(4, self.support_grid),) if plane is not None else ()
        else:
            assert w.contact_grid is not None
            self.pattern = (
                bind(6, self.support_grid),
                bind(7, w.contact_grid),
                bind(8, self.support_grid),
                assembly.row_scan,
                bind(9, self.support_grid),
            )
        calls = [bind(2)] if m.bulk is not None else []
        cell = m.nodes * 9
        predict: list[Callable[[], gpu.Tensor | None]] = []
        project: list[Callable[[], gpu.Tensor | None]] = []
        commit: list[Callable[[], gpu.Tensor | None]] = []
        for section in m.sections:
            n = len(section.strain)
            prepare, projection, apply, finish = section.bind(
                m,
                g,
                d,
                w.mesh_budget,
                w.scratch,
                w.position_data,
                self.cells[cell : cell + 32 * n],
                self.tangent[bulk_size : bulk_size + size * n],
            )
            predict.append(prepare)
            project.extend(projection)
            calls.append(apply)
            commit.append(finish)
            bulk_size += size * n
            cell += 32 * n
        self.predict = tuple(predict)
        self.begin += tuple(project)
        self.commit = tuple(commit)
        self._tangents = tuple(calls)

    def _bind_fields(
        self,
        assembly: MPMAssemblyAlgo,
        capacity: int,
        section: gpu.Tensor,
        w: GridWorld,
    ) -> None:
        assert w.mesh_budget is not None
        m, d = assembly.mpm, assembly.data
        cfg, budget = m.settings, w.mesh_budget
        size = len(m.x)
        kernels = mpm_kernels().mpm_slide.kernel
        radii = w.model.data.collision_thickness[m.nodes : m.nodes + size]
        assert isinstance(radii, gpu.Tensor)
        ids, weights = assembly.grid.mapped, m.embedding_state.weights
        self.pair_count = count = w.scratch("patch_count", (1,), gpu.int32)
        self.pairs = patches = w.scratch("field_patches", (capacity, 14))
        probes = w.scratch(
            "grid_probes",
            (size * m.field_count if m.field_count > 1 and m.implicit_boundary else 0,),
            "uint64",
        )
        if len(probes):
            self.begin += (
                gpu.BoundLaunch(
                    mpm_kernels().mpm_boundary.kernel.field_boundary,
                    budget.workers(capacity, 128),
                    m.field_count,
                    cfg.nodes,
                    cfg.spacing,
                    *(
                        t.cute_flat
                        for t in (
                            m.x,
                            radii,
                            m.offsets,
                            m.grid_map,
                            m.centers,
                            section,
                            probes,
                            patches,
                            count,
                        )
                    ),
                ),
            )
        heads = w.scratch("point_bins", (cfg.nodes**3,), gpu.int32)
        links = w.scratch("point_links", (size,), gpu.int32)
        degree = w.scratch("point_degree", (size,), gpu.int32)
        reach = w.scratch("point_reach", (3,), gpu.int32)
        motion = w.scratch("point_chord", (size, 3))
        alpha = w.scratch("grid_alpha", (m.nodes,), gpu.uint32)
        g = assembly.integration

        def bind(stage: int) -> gpu.BoundLaunch:
            x = m.x if stage < 3 else assembly.surface_positions
            args = (
                x,
                m.v,
                radii,
                m.mass,
                w.settings,
                heads,
                links,
                degree,
                reach,
                motion,
                patches,
                count,
                ids,
                weights,
                g.displacement,
                probes,
                alpha,
                m.status,
            )
            return gpu.BoundLaunch(
                kernels.patches(stage),
                budget.workers(size),
                cfg.nodes,
                m.offsets.cute_flat,
                m.initial_x.cute_flat,
                self.arc.cute_flat,
                cfg.spacing,
                cfg.dt,
                w.model.contact.dat_gamma,
                *(t.cute_flat for t in args),
            )

        reset = (partial(heads.fill_, -1), reach.zero_)
        clear = (probes.zero_,) if len(probes) else ()
        self.sweep = (count.zero_, *clear, *reset, bind(0), bind(1), bind(2))
        self.pair_limits = (*reset, bind(3), bind(4))
        self.pressure_calls += (
            gpu.BoundLaunch(
                kernels.response,
                budget.workers(size),
                d.body_dofs,
                cfg.nodes,
                cfg.spacing,
                *(
                    t.cute_flat
                    for t in (
                        m.x,
                        w.position_data,
                        m.grid_ids,
                        ids,
                        weights,
                        w.settings,
                        w.integers,
                        patches,
                        count,
                        m.status,
                        d.bulk_diagonal,
                        self.pressure,
                        m.offsets,
                        self.pressure_count,
                        self.loaded_fields,
                        d.rhs,
                        d.inverse,
                    )
                ),
            ),
        )

    def _split_fields(
        self, assembly: MPMAssemblyAlgo, section: gpu.Tensor, w: GridWorld
    ) -> tuple[Callable[[], None | gpu.Tensor], ...]:
        import numpy as np

        assert w.mesh_budget is not None
        m, g = assembly.mpm, assembly.grid
        cfg, budget = m.settings, w.mesh_budget
        parts: list[np.ndarray[tuple[int, int], np.dtype[np.float32]]] = []
        arc = np.full(len(m.x), -2.0, np.float32)
        for line in m.sections:
            part = np.empty((len(line.strain), 4), np.float32)
            part.view(np.int32)[:, 0] = np.arange(line.span.start, line.span.stop)
            part.view(np.int32)[:, 1] = np.arange(line.span.start, line.span.stop)
            part[:, 2] = line.contact_width
            part[:, 3] = line.wave_speed
            arc[line.span] = line.arclength if line.rod else -1.0
            parts.append(part)
        self.arc = gpu.tensor(arc)
        info = gpu.tensor(np.vstack(parts))
        count = len(info)
        cells = self.cells[9 * m.nodes : 9 * m.nodes + 32 * count]
        heads = w.scratch("section_heads", (m.nodes,), gpu.int32)
        links = w.scratch("section_bins", (32 * count,), gpu.int32)
        weights = w.scratch("section_weights", (32 * count,))
        extra = w.scratch("section_extra", (1,), gpu.int32)
        kernels = mpm_kernels().mpm_slide.kernel

        return (
            *((section.zero_,) if len(section) else ()),
            partial(heads.fill_, -1),
            extra.zero_,
            gpu.BoundLaunch(
                kernels.bin_nodes,
                budget.workers(count, 32),
                m.field_count,
                cfg.nodes,
                cfg.spacing,
                *(
                    t.cute_flat
                    for t in (
                        m.x,
                        info,
                        m.offsets,
                        g.grid_map,
                        links,
                        weights,
                        cells,
                        m.mass,
                        m.F,
                        heads,
                        section,
                    )
                ),
            ),
            gpu.BoundLaunch(
                kernels.split,
                budget.workers(m.nodes),
                cfg.spacing,
                *(
                    t.cute_flat
                    for t in (
                        info,
                        self.arc,
                        m.initial_x,
                        m.x,
                        m.v,
                        m.G,
                        m.mass,
                        heads,
                        links,
                        weights,
                        cells,
                        g.grid_ids,
                        g.grid_map,
                        g.layout,
                        w.position_data,
                        w.velocity,
                        w.target,
                        w.integers,
                        w.scalars,
                        extra,
                        m.status,
                    )
                ),
            ),
            gpu.BoundLaunch(
                kernels.publish,
                budget.workers(count),
                *(
                    t.cute_flat
                    for t in (
                        info,
                        cells,
                        g.grid_ids,
                        g.mapped,
                        m.embedding_state.weights,
                        w.velocity,
                        g.layout,
                        extra,
                    )
                ),
            ),
        )

    def _bind_pressure(
        self, assembly: MPMAssemblyAlgo, section: gpu.Tensor, w: GridWorld
    ) -> None:
        assert w.mesh_budget is not None
        a = assembly
        m, d, b = a.mpm, a.data, a.body
        budget, cfg = w.mesh_budget, m.settings
        faces = w.model.collision_triangles()
        # Quadrature lives only in the pressure operator, outside the BVH and DAT.
        native = len(w.position_data)
        external = w.position_data[m.fem_offset :]
        extra, owners, local = m.mass[:0], m.status[:0], m.mass[:0]
        points = b.points if d.body_dofs == 12 else m.mass[:0]
        trial = ()
        if w.model.analytic_collision:
            from enjade.core.geometry.surfaces import body_surfaces
            from enjade.core.layout.mesh import concatenate, tensor

            xyz, ids, tri = body_surfaces(w.model.bodies, cfg.spacing, offset=native)
            local, owners = tensor(xyz), tensor(ids)
            faces = concatenate([tensor(faces, gpu.int32), tensor(tri)])
            if d.body_dofs == 12:
                points = concatenate([points.view(-1, 3), local])
            extra = w.scratch("tool_positions", local.shape)

        assert isinstance(faces, gpu.Tensor)
        assert a.contact_inputs is not None
        start_pos = w.scratch("grid_tool_start", (len(external) + len(extra), 3))
        # Native vertices are already available in the trial position buffer.
        # Only analytic quadrature points require a pose transform.
        committed = (
            (partial(start_pos[: len(external)].copy_, external),)
            if len(external)
            else ()
        )
        if len(extra):

            def transform(pose: gpu.Tensor, output: gpu.Tensor) -> gpu.BoundLaunch:
                return gpu.BoundLaunch(
                    fluid_solid_kernels().coupling_ops.kernel.boundary,
                    output.cute_flat,
                    local.cute_flat,
                    owners.cute_flat,
                    pose.cute_flat,
                    m.x.cute_flat,
                    0,
                    len(local),
                    pose.shape[-1],
                    budget.workers(len(local)),
                )

            committed += (transform(b.committed, start_pos[len(external) :]),)
            trial = (transform(b.trial, extra),)
        self.pressure_load = w.scratch("grid_tool_load", start_pos.shape)
        patches = w.scratch("grid_boundary", (a.contact_inputs.shape[1], 15))
        count = w.scratch("grid_boundary_count", (1,), gpu.int32)
        area = w.scratch("grid_boundary_area", (m.nodes, 3))
        sample = gpu.BoundLaunch(
            mpm_kernels().mpm_sample.kernel.sample_tool,
            budget.workers(len(faces), 128),
            m.field_count,
            cfg.nodes,
            cfg.spacing,
            cfg.dt,
            native,
            m.fem_offset,
            *(
                t.cute_flat
                for t in (
                    owners,
                    section,
                    faces,
                    start_pos,
                    m.centers,
                    m.grid_map,
                    w.integers,
                    m.parameters,
                    patches,
                    count,
                    area,
                    m.status,
                )
            ),
        )
        self.begin += (*committed, count.zero_, area.zero_, sample)
        args = (
            start_pos,
            w.position_data,
            w.settings,
            faces,
            extra,
            d.rows,
            d.coefficients,
            m.grid_map,
            a.grid.layout,
            w.integers,
            d.bulk_diagonal,
            b.trial,
            b.mode,
            points,
            self.pressure,
            m.status,
            patches,
            count,
            area,
            self.pressure_load,
            self.loaded_fields,
            d.metadata,
            b.basis if d.body_dofs == 12 else m.mass[:0],
            d.rhs,
            d.inverse,
            self.pressure_count,
        )
        self.pressure_calls += (
            *trial,
            self.pressure_load.zero_,
            gpu.BoundLaunch(
                mpm_kernels().mpm_pressure.kernel.pressure(d.body_dofs),
                budget.workers(a.contact_inputs.shape[1]),
                cfg.nodes,
                cfg.spacing,
                m.fem_offset,
                d.soft,
                native,
                owners.cute_flat,
                *(t.cute_flat for t in args),
            ),
        )

    def validate_bindings(self):
        if (
            not self.begin
            or not self._tangents
            or not all(map(callable, self.begin + self._tangents))
        ):
            raise RuntimeError("Missing grid topology or tangent assembly")

    def prepare(self):
        self._inertia()
        for tangent in self._tangents:
            tangent()
        self._publish()


def motion_groups(model: MotionModel) -> tuple[list[int], list[int], list[int]]:
    """Connected moving rigid bodies follow their joint trajectory together."""
    parent = list(range(len(model.bodies)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for joint in model.joints:
        i, j = joint.parent, joint.child
        # A shared stationary support does not tie independent branches.
        if (
            i >= 0
            and model.bodies[i].mode != "static"
            and model.bodies[j].mode != "static"
        ):
            parent[root(i)] = root(j)
    groups: dict[int, int] = {}
    group_of: list[int] = []
    members: list[list[int]] = []
    for i in range(len(parent)):
        group = groups.setdefault(root(i), len(groups))
        if group == len(members):
            members.append([])
        members[group].append(i)
        group_of.append(group)
    offsets = [0]
    for ids in members:
        offsets.append(offsets[-1] + len(ids))
    return group_of, offsets, [i for ids in members for i in ids]


class LocalGridDAT:
    """Use one acceptance variable per grid node in every Hybrid DAT sweep."""

    final_dat: GridDATState

    def __init__(
        self,
        solver: LocalSolver,
        model: GridModel,
        lp: tuple[gpu.Tensor, gpu.Tensor, gpu.Tensor, gpu.Tensor],
        unit: gpu.Tensor,
        *,
        cloth: gpu.Tensor | None = None,
        packed: gpu.Tensor | None = None,
        groups: tuple[list[int], list[int], list[int]] | None = None,
    ) -> None:
        cols, vals, bounds, count = lp
        from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

        m = model.mpm
        assert m is not None and isinstance(solver.assembly, MPMAssemblyAlgo)
        dat = solver.dat
        c = dat.candidates
        g = solver.integration
        # Scatter has finished with Raw. The next search restores its contents.
        ids = dat.search_data.Raw.view(4 * int(dat.search_data.capacity))
        live = c.I[0, Field.candidate_count : Field.candidate_count + 1]
        pairs = c.I[0, g.integers.shape[1] :]
        self.buffers = (
            solver.assembly.grid.mapped,
            m.embedding_state.weights,
            dat.search_data.coverage,
            g.displacement,
            pairs,
            live,
            c.Geometry,
            c.Coefficients,
            cloth,
            g.status,
            ids,
            count,
            cols,
            vals,
            bounds,
            unit,
            gpu.empty_like(unit),
            g.factors,
        )
        import cutlass

        zero_i, zero_f = m.status[:0], m.mass[:0]
        self.radius = gpu.empty(m.surface)
        self.passes = dat.refinement_rounds + 1
        world = solver.dat.search_data.world
        budget = world.mesh_budget
        assert budget is not None and world.contact_grid is not None
        mixed = packed is not None
        group_count = 0
        soft, vertices = 0, 0
        n = model.soft_vertex_count
        if mixed:
            assert groups is not None
            # Dependent samples have no LP columns. Body caps follow all
            # geometric vertices in DAT, while the LP groups connected bodies.
            base = int(world.header[Field.vertex_body])
            group_count = len(groups[1]) - 1
            soft, vertices, n = model.soft_vertex_count, world.n, unit.numel()
            motion = (
                g.integers[0, base:],
                dat.iteration.Caps,
                dat.body.factor,
                packed,
                *(gpu.tensor(data, dtype="int32") for data in groups),
                dat.body.ranges if group_count else count,
                gpu.empty(max(1, group_count)),
                g.positions,
                dat.body.anchor,
                dat.body.motion if dat.body.motion.shape[-1] == 6 else zero_f,
            )
        else:
            motion = (zero_i, zero_f, zero_f, zero_f, *(zero_i,) * 4, *(zero_f,) * 4)
        independent = n - (m.nodes if mixed else m.fem_offset)
        self.workers, self.patch = budget.local_rows(
            world.contact_grid,
            m.surface,
            independent,
            n,
            gpu.device_properties(m.x.device).shared_memory_per_block,
        )
        kernels = mpm_kernels().mpm_chords.kernel
        header = (
            m.nodes,
            m.fem_offset,
            n,
            c.Geometry.shape[1],
            c.Geometry.shape[2],
            model.contact.dat_gamma,
            *((zero_i if t is None else t).cute_flat for t in self.buffers[:15]),
        )
        footer = (
            g.factors.cute_flat,
            soft,
            vertices,
            group_count,
            *(t.cute_flat for t in motion),
            self.radius.cute_flat,
            float(dat.search_data.slack),
            self.passes,
        )
        x, y = unit.cute_flat, self.buffers[16].cute_flat

        def bind(
            stage: int, blocks: int, flag: bool = False, swap: bool = False
        ) -> gpu.BoundLaunch:
            return gpu.BoundLaunch(
                kernels.local(stage),
                blocks,
                *header,
                *((y, x) if swap else (x, y)),
                *footer,
                int(flag),
            )

        self._count = count
        self._cover = bind(0, budget.workers(m.surface))
        self._lift = bind(10, budget.workers(m.surface))
        self._groups = ()
        if group_count:
            self._groups = tuple(
                bind(1, budget.warp_grid(group_count), terminal)
                for terminal in (False, True)
            )
        blocks = budget.workers(n)
        if mixed:
            self._cost = bind(2, blocks)
            self._final_accept = bind(9, blocks)
        self._small = self.workers == 1
        self._select = tuple(
            bind(3 if self._small else 4, self.workers, terminal)
            for terminal in (False, True)
        )
        if not self._small:
            self._pack = tuple(
                bind(5, self.workers, terminal) for terminal in (False, True)
            )
        self.branch = None
        if self.patch:
            self._relax_patch = bind(6 if self._small else 7, 1)
        else:
            if mixed:
                self.branch = gpu.conditional_stream()
                self._has_rows = gpu.BoundLaunch(
                    mpm_kernels().mpm_state.kernel.has_rows,
                    count.cute_flat,
                    cutlass.Uint64(0),
                )
            self._zero = bind(11, blocks)
            self._passes = tuple(
                (bind(11, blocks, True, not swap), bind(8, self.workers, False, swap))
                for swap in (False, True)
            )
            self._accept = tuple(
                bind(9, blocks, gated, bool(self.passes % 2)) for gated in (False, True)
            )

    def cover(self) -> None:
        self._cover()

    def _build_rows(self, terminal: bool, gated: bool = False) -> None:
        if self._groups:
            self._groups[terminal]()
        if terminal and hasattr(self, "_cost"):
            self._cost()
        if not self._small:
            self._count.zero_()
        self._select[terminal]()
        if not self._small and not gated:
            self._pack[terminal]()

    def _relax(self) -> None:
        self._zero()
        for step in range(self.passes):
            reset, relax = self._passes[step % 2]
            reset()
            relax()

    def intermediate(self) -> None:
        gated = self.branch is not None and gpu.is_current_stream_capturing()
        if self._small and self.patch:
            if self._groups:
                self._groups[0]()
        else:
            self._build_rows(False, gated)
        if self.patch:
            self._relax_patch()
        else:
            if gated:
                with gpu.conditional(
                    gpu.ConditionalMode.IF, self.branch, self._has_rows.with_handle
                ):
                    if not self._small:
                        self._pack[0]()
                    self._relax()
            else:
                self._relax()
            self._accept[gated]()
        self._lift()

    def rows(self) -> None:
        self._build_rows(True)

    def lift(self) -> None:
        if hasattr(self, "_final_accept"):
            self._final_accept()
        self._lift()


class SparseTransfer:
    """Single ordered scan over occupancy words."""

    def __init__(self, a: MPMAssemblyAlgo, w: GridWorld) -> None:
        from enjade.core.prepare import ScanAlgo

        assert w.mesh_budget is not None
        m, g = a.mpm, a.grid
        cfg = m.settings
        count = (cfg.nodes**3 * m.field_count + 31) // 32
        self.mask = w.scratch("grid_mask", (count,), gpu.uint32)
        prefix = w.scratch("grid_prefix", (count + 1,), gpu.int32)
        prefix[:1].zero_()
        self.scan = ScanAlgo(prefix)
        self.bins = None
        self.indices = ()
        if a.solid_grid.sorted_transfer:
            self.bins = ScanAlgo(
                w.scratch("grid_bins", ((cfg.nodes - 1) ** 3 + 1,), gpu.int32)
            )
            self.indices = (
                self.bins.values,
                self.bins.result,
                w.scratch("grid_order", (len(m.x),), gpu.int32),
                w.scratch("grid_slot", (len(m.x),), gpu.int32),
            )
        # A zero-length descriptor records the absence of an optional field.
        zero_i, zero_f = m.status[:0], m.mass[:0]
        fields = (
            m.offsets.cute_flat,
            cfg.nodes,
            len(m.x),
            m.nodes,
            cfg.boundary,
            int(m.bulk is not None),
            a.data.solver_soft - m.nodes,
            a.data.bodies * (a.data.body_dofs // 3),
            cfg.spacing,
            cfg.dt,
            m.material_hardening,
            *cfg.gravity,
            *(
                t.cute_flat
                for t in (
                    m.x,
                    m.v,
                    m.F,
                    m.G,
                    m.mass,
                    m.volume,
                    getattr(m, "plastic_volume", zero_f),
                    m.centers,
                    m.grid_v,
                    w.force,
                    w.position_data,
                    w.target,
                    w.velocity,
                    m.surface_initial,
                    g.grid_ids,
                    g.grid_map,
                    g.layout,
                    w.integers,
                    m.status,
                    a.integration.status,
                    m.embedding_state.ids,
                    g.mapped,
                    w.scalars,
                    m.embedding_state.weights,
                    self.mask,
                    self.scan.values,
                    self.scan.result,
                )
            ),
            *(t.cute_flat for t in (self.indices or (zero_i,) * 4)),
            (zero_f if m.coefficients is None else m.coefficients).cute_flat,
            a.solid_grid.loaded_fields.cute_flat,
        )
        budget = w.mesh_budget
        kernels = mpm_kernels().mpm_apic.kernel.transfer

        def bind(
            stage: int, jobs: int | None = None, lanes: int = 1
        ) -> gpu.BoundLaunch:
            if jobs is None:
                jobs = len(m.x)
            use_pressure = len(a.solid_grid.loaded_fields) > 0 and (
                stage == 10
                or (m.implicit_boundary and m.bulk is not None and stage in (2, 6))
            )
            kernel = kernels(
                stage, use_pressure, m.field_count > 1 and stage not in (3, 4, 5)
            )
            return gpu.BoundLaunch(kernel, budget.workers(jobs, lanes), *fields)

        self._clear = (bind(0, m.nodes), *a.solid_grid.sweep)
        scatter = bind(1 if self.bins else 2)
        self._mark = bind(11, len(m.x), 32) if m.field_count > 1 else scatter
        self._deposit = (scatter,) if m.field_count > 1 else ()
        self._words, self._compact = bind(3, count), bind(4, count)
        if self.bins:
            self._order, self._gather_centers = bind(5), bind(6, m.nodes, 32)
        self._nodes = bind(7, m.nodes)
        surface = max(m.nodes, m.surface)
        self._surface, self.finish = bind(8, surface), bind(9, surface)
        self.gather = bind(10)

    def begin(self) -> None:
        for launch in self._clear:
            launch()
        self.mask.zero_()
        if self.bins:
            self.bins.values.zero_()
        self._mark()
        self._words()
        self.scan()
        self._compact()
        for launch in self._deposit:
            launch()
        if self.bins:
            self.bins()
            self._order()
            self._gather_centers()
        self._nodes()
        self._surface()


class GridLimits:
    spatial: bool
    row_schedule: dict[str, int | bool]
    """Project analytic and mixed contact rows before DAT verifies the modified chord."""

    def __init__(
        self, solver: GridSolver, model: GridModel, *, spatial: bool = False
    ) -> None:
        from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

        m = model.mpm
        assert m is not None and isinstance(solver.assembly, MPMAssemblyAlgo)
        dat = solver.dat
        c = dat.candidates
        g = solver.integration
        self.mesh = solver.contact.mesh_contacts and bool(model.bodies or m.fem_count)
        grid, world = solver.assembly.grid, solver.dat.search_data.world
        assert world.mesh_budget is not None
        self.pair_limits = solver.assembly.solid_grid.pair_limits
        alpha = world.scratch("grid_alpha", (m.nodes,), gpu.uint32)
        self.planes = solver.plane_count
        self.prepass: gpu.BoundLaunch | None = None
        self.branch: gpu.Stream | None = None
        self.spatial = spatial
        if (
            not spatial
            and self.mesh
            and dat.refinement_rounds
            and dat.search_data.world.contact_cache is None
        ):
            self.prepass = dat.bind(dat.refinement.initialize_refinement, 0)
            self.branch = gpu.conditional_stream()
        capacity = c.Geometry.shape[1] if self.mesh and not spatial else 0
        fields = (
            c.Geometry.shape[2],
            model.contact.dat_gamma,
            *(
                t.cute_flat
                for t in (
                    grid.mapped,
                    c.I,
                    m.embedding_state.weights,
                    alpha,
                    solver.plane_table,
                    g.scalars,
                    c.Geometry,
                    c.Coefficients,
                    g.positions,
                    g.displacement,
                )
            ),
            g.integers.cute_flat,
            g.status.cute_flat,
        )
        kernels = mpm_kernels().mpm_limits.kernel.limits
        workers = world.mesh_budget.workers

        def bind(stage: int, blocks: int) -> gpu.BoundLaunch:
            return gpu.BoundLaunch(
                kernels(stage),
                blocks,
                m.nodes,
                m.surface,
                self.planes,
                solver.plane_table.strides[1],
                capacity,
                *fields,
            )

        p, b = workers(m.surface), workers(m.nodes)
        self._reset = bind(0, b)
        if self.planes:
            self._plane = bind(1, p)
        if capacity:
            assert world.response_grid is not None
            self._mesh = bind(2, world.response_grid)
        self._apply, self._relift = bind(3, b), bind(4, p)

    def project(self, preclip: bool = False) -> None:
        self._reset()
        for call in self.pair_limits:
            call()
        if self.planes:
            self._plane()
        if hasattr(self, "_mesh") and not preclip:
            self._mesh()
        self._apply()
        self._relift()

    def preclip(self) -> None:
        if self.planes or self.pair_limits:
            self.project(self.prepass is not None)

    def advance(self, dat: GridDATState, reset: bool) -> None:
        if self.prepass is None:
            if self.mesh:
                dat.advance(reset)
            self.project()
            dat.advance(reset)
            return
        # Clip analytic planes before the first VT/EE query. If no pair
        # limits this chord, publish its verified motion directly. Otherwise
        # re-search the entire lifted chord and refine the second query.
        self.preclip()
        dat.search_chord(reset)

        def limit_and_verify() -> None:
            self.project()
            dat.search_chord(reset)
            dat.refine()

        if gpu.is_current_stream_capturing():
            with gpu.conditional(
                gpu.ConditionalMode.IF, self.branch, self.prepass.with_handle
            ):
                limit_and_verify()
        else:
            self.prepass()
            with allow_host_comm(
                reason="Read the eager DAT branch predicate outside graph capture"
            ):
                has_candidates = dat.candidates.ActiveCount.item()
            if has_candidates:
                limit_and_verify()
        for stage in dat.propagation:
            stage()


def bind_mixed_dat(
    solver: MixedGridSolver, model: MixedGridModel, record_stats: bool
) -> Callable[[], DATReport]:
    """Use the Hybrid DAT admission graph on independent grid, FEM and rigid chords."""
    from enjade.core.layout.data import TransitionPhase
    from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo
    from enjade.solver.hybrid_dat.bounded_admission import Admission, direct_passes
    from enjade.solver.hybrid_dat.dat_rows import bind_admission
    from enjade.solver.hybrid_dat.spatial import (
        allocate_rows,
        bind_point_schedule,
    )

    m = model.mpm
    assert m is not None and isinstance(solver.assembly, MPMAssemblyAlgo)
    assert solver.grid_limits is not None
    dat = solver.dat
    g = solver.integration
    groups = motion_groups(model)
    group_count = len(groups[1]) - 1
    n = m.nodes + model.soft_vertex_count - m.fem_offset + group_count
    lp = allocate_rows(4 * int(dat.search_data.capacity), local=True)
    packed = gpu.zeros(2 * n + 9)
    unit = gpu.empty(n)
    grid = LocalGridDAT(solver, model, lp, unit, packed=packed, groups=groups)
    solver.grid_limits.row_schedule = {
        "row_grid": grid.workers,
        "shared_relaxation": bool(grid.patch),
    }
    admission, solve_lp = bind_admission(
        *lp,
        packed,
        unit,
        g.status,
        8e-7 * model.units_per_meter,
        budget=solver.assembly.budget,
    )
    grid.final_dat = dat.terminal_search()
    publish = solver.transitions[TransitionPhase.ANCHOR_ACCEPT]
    # The grid preclip bounds every closing contribution independently.
    # A second scalar plane reduction over embedded samples targets an
    # unused owner. Keep native cap generation for every independent point.
    init = (dat.bind(dat.refinement.initialize_dat),)
    if dat.plane_count and (m.fem_count or model.bodies):
        init += (
            dat.bind(
                dat.refinement.planes(False),
                dat.plane_count,
                len(model.bodies),
                m.fem_offset,
                dat.integration.factors.shape[1],
            ),
        )
    project = caps = merge = scatter = ()
    if model.rod_sections is not None:
        from enjade.solver.hybrid_dat.sections import SectionMotion

        cols, values, _, count = lp
        assert solver.assembly.budget is not None
        rod = SectionMotion(
            solver.assembly.budget,
            model.rod_sections,
            g,
            dat.iteration.Caps,
            count,
            cols,
            values,
            packed,
            unit,
            grid_samples=m.surface,
        )
        project, caps, merge, scatter = (
            (rod.project,),
            (rod.caps,),
            (rod.merge,),
            (rod.scatter,),
        )
    prepare = (*project, solver.grid_limits.preclip, *init, *caps, grid.cover)
    solve = (grid.rows, *merge, solve_lp, *scatter, grid.lift)
    bind_point_schedule(
        solver,
        grid.final_dat,
        prepare,
        solve,
        publish,
        solve if project else (grid.intermediate,),
    )
    if record_stats:
        solver.dat_counters = (*admission.counters, lp[-1])

    def report() -> DATReport:
        result: DATReport = {
            "dat_solver": "local mixed grid DAT, final spatial dual",
            "lp_coordinates": "unit",
            "cloth_final_lp": "scalar",
            "lp_columns": n,
            "rigid_columns": group_count,
            "section_projection": bool(project),
            "intermediate_block_jacobi_sweeps": 0 if project else grid.passes,
        }
        if record_stats:
            with allow_host_comm(
                reason="Collect final grid projection statistics on request"
            ):
                result.update(
                    final_rows=int(lp[-1].item()),
                    final_direct_passes=direct_passes(admission),
                    final_route=Admission(
                        int(admission.admission_state.numpy()[0])
                    ).name,
                )
        return result

    return report
