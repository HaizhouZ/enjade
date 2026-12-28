"""CUDA graph bindings for the solid MPM factored grid operator."""

from types import SimpleNamespace

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.state import BindingOwner
from enjade.common.fields import Field


class SolidGrid(BindingOwner):
    def __init__(self, assembly, grid_only):
        m, g, d, w = assembly.mpm, assembly.grid, assembly.data, assembly.world
        cfg = m.settings
        self.grid_only = grid_only
        self.sorted_transfer = w.mesh_budget.bin_transfer(m)
        total = len(d.solution)
        self.cells = gpu.empty((m.nodes, 9), dtype=gpu.int32)
        self.tangent = gpu.empty((m.nodes, 18))
        m.loaded.zero_()
        history = assembly.contact_history
        inputs = assembly.contact_inputs
        plane = assembly.plane if assembly.call_plane_blocks is not None else None
        self.adjacent = self.roots = None
        self.bonds = ()
        self.point_ids = m.point_ids
        if m.fracture is not None:
            self.bonds = m.fracture.bonds
            self.adjacent = m.fracture.adjacent
            self.roots = m.fracture.roots
        elif m.ligament is not None:
            count = len(m.ligament.edges)
            if len(m.x) + 1 + 2 * count >= 2**31:
                raise ValueError("Too many particle connections for 32-bit indices")
            self.bonds = (
                gpu.empty((count, 2), dtype=gpu.int32),
                gpu.empty((count, 2)),
                gpu.empty((count, 4)),
                gpu.empty(1, dtype=gpu.int32),
            )
            self.adjacent = gpu.empty(len(m.x) + 1 + 2 * count, dtype=gpu.int32)
            self.roots = gpu.empty(m.fields, dtype=gpu.int32)
            self.update_ligament(m.ligament, len(m.x))
        self.args = a = SimpleNamespace(
            cap=m.nodes, embedded=m.surface, grid_only=int(grid_only),
            surface=m.surface if grid_only and m.skin_count else 0,
            sparse=int(not grid_only or plane is not None), contact_cap=inputs.shape[1],
            stride=inputs.strides[1], bonds=len(self.bonds[0]) if self.bonds else 0,
            dt=cfg.dt, support_grid=w.mesh_budget.warp_grid(total),
        )
        blocks = w.mesh_budget.workers(m.nodes)
        kernels = programs().solver.mpm_assembly.assemble
        # Absent operands use descriptors from existing arrays of the same
        # type. Only stages with live operands are submitted.
        fields = (
            cfg.nodes, a.cap, total, d.body_dofs, a.grid_only, a.sparse, cfg.spacing, a.dt,
            *(t.cute_flat for t in (
                g.grid_ids, g.grid_map, g.layout, w.integers, m.status, d.diagnostic,
                d.rows, d.metadata, d.coefficients, w.scalars, m.parameters, m.centers,
                w.position_data, m.grid_v, m.loaded, d.inverse, d.rhs, d.bulk_diagonal,
                self.cells, self.tangent, history.control, history.rows, g.mapped,
                inputs, m.embedding_state.weights,
            )),
            a.surface, a.contact_cap, a.stride, a.embedded,
            0 if plane is None else plane.active.shape[0],
            0 if plane is None else plane.active.strides[0], (total + 31) // 32,
            *(t.cute_flat for t in (g.bits, g.layout if plane is None else plane.active,
                                    assembly.material.rows, assembly.material.columns, g.degrees)),
            assembly.grid_words, len(d.metadata), assembly.row_scan.result.cute_flat,
            *(t.cute_flat for t in (self.bonds or (g.layout, d.rhs, d.rhs, g.layout))),
        )

        def bind(stage, workers=blocks):
            return gpu.BoundLaunch(kernels(stage), workers, *fields)

        self.begin = bind(0)
        self._inertia = bind(1)
        self._tangent = bind(2)
        if a.bonds:
            self._ligament = bind(3, w.mesh_budget.workers(min(total, a.bonds)))
        self._publish = bind(4)
        if a.surface:
            self._surface = bind(5, w.response_grid)
        if a.sparse:
            self._clear = bind(6, a.support_grid)
        self.load = bind(7)
        self._reset = bind(8, a.support_grid)
        self._mark = bind(9, w.contact_grid)
        self._count = bind(10, a.support_grid)
        self.columns = bind(11, a.support_grid)

    def update_ligament(self, links, particles):
        """Refresh a shrinking link set at fixed graph addresses between steps."""
        import numpy as np

        ends, law, _, live = self.bonds
        roots = np.arange(len(self.roots), dtype=np.int32)
        count = 0 if links is None else len(links.edges)
        if count > len(ends):
            raise ValueError("More links require rebuilding the grid")
        if count:
            # Pack both directions for symmetric contact queries. Offsets
            # and columns share an allocation that can shrink logically.
            src = links.edges.ravel()
            dst = links.edges[:, ::-1].ravel()
            degree = np.bincount(src, minlength=particles)
            offsets = np.r_[0, degree.cumsum()] + particles + 1
            csr = np.r_[offsets, dst[np.argsort(src)]].astype(np.int32)
            roots[: len(links.roots)] = links.roots
            samples = links.edges
            if self.point_ids is not None:
                samples = np.searchsorted(self.point_ids, samples)
                if (samples >= len(self.point_ids)).any() or not np.array_equal(
                    self.point_ids[samples], links.edges
                ):
                    raise ValueError("Ligaments require exposed particle endpoints")
            ends[:count].copy_(samples.astype(np.int32, copy=False))
            law[:count].copy_(links.law)
            self.adjacent[: len(csr)].copy_(csr)
        else:
            self.adjacent[: particles + 1].zero_()
        self.roots.copy_(roots)
        live.fill_(count)

    def validate_bindings(self):
        if not callable(self.begin) or not callable(self._tangent):
            raise RuntimeError("Missing grid topology or tangent assembly")

    def prepare(self):
        self._inertia()
        self._tangent()
        if self.args.bonds:
            self._ligament()
        self._publish()

    def support(self):
        self._reset()
        self._mark()
        self._count()

    def contacts(self):
        if self.args.surface:
            self._surface()
        if self.args.sparse:
            self._clear()


class StableReturn:
    """Commit signed elastic history before any frictional return mapping."""

    def __init__(self, m, blocks):
        from enjade.model.particles import MPMClay, MPMSnow, MPMSand

        self.skip = gpu.zeros(len(m.F), dtype=gpu.int32, device="cuda")
        self.regions = []
        for span, law, params in blocks:
            plastic = m.plastic_volume[span] if isinstance(law, (MPMSand, MPMSnow, MPMClay)) else None
            limit = -law.yield_strain if isinstance(law, MPMClay) else getattr(law, "compression", 0)
            self.regions.append((
                span.stop - span.start,
                *(t.cute_flat for t in (m.F[span], params, params if plastic is None else plastic,
                                          m.status, self.skip[span], m.accumulated[span])),
                int(plastic is not None), limit, getattr(law, "tension", 0),
                getattr(law, "pressure_slope", 0), getattr(law, "work_hardening", 0),
                getattr(law, "tensile_limit", None) or 0, getattr(law, "dilatancy", 0),
                getattr(law, "compression_limit", None) or 0,
            ))
        self.bind(m.budget)

    def bind(self, budget):
        kernel = programs().solver.mpm_constitutive.stable_return
        self.calls = tuple(
            tuple(gpu.BoundLaunch(kernel(prepare), budget.workers(n), *args) for n, *args in self.regions)
            for prepare in (False, True)
        )

    def prepare(self):
        self(True)

    def __call__(self, prepare=False):
        for call in self.calls[prepare]:
            call()


def _motion_groups(model):
    """Connected moving rigid bodies follow their joint trajectory together."""
    parent = list(range(len(model.bodies)))

    def root(i):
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
    groups = {}
    group_of = []
    members = []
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

    def __init__(self, solver, model, lp, unit, *, cloth=None, packed=None, groups=None):
        cols, vals, bounds, count = lp
        m = model.mpm
        dat = solver.dat
        c = dat.candidates
        g = solver.integration
        # Scatter has finished with Raw. The next search restores its contents.
        ids = dat.search_data.Raw.view(4 * int(dat.search_data.capacity))
        live = c.I[0, Field.candidate_count : Field.candidate_count + 1]
        pairs = c.I[0, g.integers.shape[1] :]
        self.buffers = (
            solver.assembly.grid.mapped, m.embedding_state.weights, dat.search_data.coverage,
            g.displacement, pairs, live, c.Geometry, c.Coefficients, cloth, g.status,
            ids, count, cols, vals, bounds, unit, gpu.empty_like(unit), g.factors,
        )
        import cutlass

        zero_i, zero_f = m.status[:0], m.mass[:0]
        self.radius = gpu.empty(m.surface)
        self.passes = dat.refinement_rounds + 1
        world = solver.assembly.world
        budget = world.mesh_budget
        mixed = packed is not None
        group_count = 0
        soft, vertices = 0, 0
        n = model.soft_vertex_count
        if mixed:
            # Dependent samples have no LP columns. Body caps follow all
            # geometric vertices in DAT, while the LP groups connected bodies.
            base = int(world.header[Field.vertex_body])
            group_count = len(groups[1]) - 1
            soft, vertices, n = model.soft_vertex_count, world.n, unit.numel()
            motion = (
                g.integers[0, base:], dat.iteration.Caps, dat.body.factor, packed,
                *(gpu.tensor(data, dtype="int32") for data in groups),
                dat.body.ranges if group_count else count, gpu.empty(max(1, group_count)),
                g.positions, dat.body.anchor,
                dat.body.motion if dat.body.motion.shape[-1] == 6 else zero_f,
            )
        else:
            motion = (zero_i, zero_f, zero_f, zero_f, *(zero_i,) * 4, *(zero_f,) * 4)
        independent = n - (m.nodes if mixed else m.fem_offset)
        self.workers, self.patch = budget.local_rows(
            world.contact_grid, m.surface, independent, n,
            gpu.device_properties(m.x.device).shared_memory_per_block,
        )
        kernels = programs().solver.mpm_local
        header = (
            m.nodes, m.fem_offset, n, c.Geometry.shape[1], c.Geometry.shape[2], model.contact.dat_gamma,
            *((zero_i if t is None else t).cute_flat for t in self.buffers[:15]),
        )
        footer = (
            g.factors.cute_flat, soft, vertices, group_count,
            *((zero_f if t is None else t).cute_flat for t in motion),
            self.radius.cute_flat, float(dat.search_data.slack), self.passes,
        )
        x, y = unit.cute_flat, self.buffers[16].cute_flat

        def bind(stage, blocks, flag=False, swap=False):
            return gpu.BoundLaunch(
                kernels.local(stage), blocks, *header, *((y, x) if swap else (x, y)), *footer, int(flag),
            )

        self._count = count
        self._cover = bind(0, budget.workers(m.surface))
        self._lift = bind(10, budget.workers(m.surface))
        self._groups = ()
        if group_count:
            self._groups = tuple(bind(1, budget.warp_grid(group_count), terminal) for terminal in (False, True))
        blocks = budget.workers(n)
        if mixed:
            self._cost = bind(2, blocks)
            self._final_accept = bind(9, blocks)
        self._small = self.workers == 1
        self._select = tuple(bind(3 if self._small else 4, self.workers, terminal) for terminal in (False, True))
        if not self._small:
            self._pack = tuple(bind(5, self.workers, terminal) for terminal in (False, True))
        self.branch = None
        if self.patch:
            self._relax_patch = bind(6 if self._small else 7, 1)
        else:
            if mixed:
                self.branch = gpu.conditional_stream()
                self._has_rows = gpu.BoundLaunch(kernels.has_rows, count.cute_flat, cutlass.Uint64(0))
            self._zero = bind(11, blocks)
            self._passes = tuple(
                (bind(11, blocks, True, not swap), bind(8, self.workers, False, swap))
                for swap in (False, True)
            )
            self._accept = tuple(bind(9, blocks, gated, self.passes % 2) for gated in (False, True))

    def cover(self):
        self._cover()

    def _build_rows(self, terminal, gated=False):
        if self._groups:
            self._groups[terminal]()
        if terminal and hasattr(self, "_cost"):
            self._cost()
        if not self._small:
            self._count.zero_()
        self._select[terminal]()
        if not self._small and not gated:
            self._pack[terminal]()

    def _relax(self):
        self._zero()
        for step in range(self.passes):
            reset, relax = self._passes[step % 2]
            reset()
            relax()

    def intermediate(self):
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
                with gpu.conditional(gpu.ConditionalMode.IF, self.branch, self._has_rows.with_handle):
                    if not self._small:
                        self._pack[0]()
                    self._relax()
            else:
                self._relax()
            self._accept[gated]()
        self._lift()

    def rows(self):
        self._build_rows(True)

    def lift(self):
        if hasattr(self, "_final_accept"):
            self._final_accept()
        self._lift()


class SparseTransfer:
    """Single ordered scan over occupancy words, shared by all fracture fields."""

    def __init__(self, a):
        from enjade.common.prepare import ScanAlgo

        m, g, w = a.mpm, a.grid, a.world
        cfg = m.settings
        count = (cfg.nodes**3 * m.fields + 31) // 32
        m.centers.zero_()
        self.mask = gpu.empty(count, dtype=gpu.uint32)
        self.scan = ScanAlgo(gpu.zeros(count + 1, dtype=gpu.int32))
        self.contact = (None,) * 7
        if m.point_fields is not None and cfg.particle_radius_ratio:
            self.contact = tuple(
                gpu.empty(size, dtype=gpu.int32)
                for size in (cfg.nodes**3, cfg.nodes**3, len(m.x), len(m.x), 1)
            ) + (gpu.empty(len(m.x)), gpu.empty_like(m.v))
        self.bins = None
        self.indices = ()
        if a.solid_grid.sorted_transfer:
            self.bins = ScanAlgo(
                gpu.empty(m.fields * (cfg.nodes - 1) ** 3 + 1, dtype=gpu.int32)
            )
            self.indices = (
                self.bins.values,
                self.bins.result,
                gpu.empty(len(m.x), dtype=gpu.int32),
                gpu.empty(len(m.x), dtype=gpu.int32),
            )
        self.recovery = ()
        if cfg.recover_overlap and self.contact[0] is not None:
            self.recovery = (
                a.integration.displacement,
                gpu.empty(m.point_count, dtype=gpu.int32),
                gpu.empty(m.nodes, dtype=gpu.int32),
                gpu.empty((m.nodes, 3)),
            )
        # A zero-length descriptor records the absence of an optional field.
        zero_i, zero_f = m.status[:0], m.mass[:0]
        skin = m.sample_labels
        point_map = m.particle_sample_map()
        fields = (
            cfg.nodes, len(m.x), m.surface, m.nodes, cfg.boundary, int(not m.skin_count),
            m.fem_count, a.data.bodies * (a.data.body_dofs // 3), cfg.spacing, cfg.dt,
            getattr(m.material, "hardening", 0.0), *cfg.gravity,
            *(t.cute_flat for t in (
                m.x, m.v, m.F, m.G, m.mass, m.volume, getattr(m, "plastic_volume", zero_f),
                m.centers, m.grid_mass, m.target, m.grid_v, w.position_data, w.target,
                w.velocity, m.surface_initial, g.grid_ids, g.grid_map, g.layout, w.integers,
                m.status, a.integration.status, m.embedding_state.ids, g.mapped,
                m.labels if m.labels is not None else zero_i, skin if skin is not None else zero_i, point_map,
                w.scalars, m.embedding_state.weights, m.loaded, self.mask, self.scan.values,
                self.scan.result, *(self.contact if self.contact[0] is not None else (zero_i,) * 5 + (zero_f,) * 2),
            )),
            cfg.particle_radius_ratio,
            *(t.cute_flat for t in (self.indices or (zero_i,) * 4)),
            m.material.young if self.recovery else 0.0, m.material.poisson,
            *(t.cute_flat for t in (self.recovery or (zero_f, zero_i, zero_i, zero_f))),
            (zero_i if a.solid_grid.adjacent is None else a.solid_grid.adjacent).cute_flat,
            (zero_f if m.coefficients is None else m.coefficients).cute_flat,
        )
        budget = w.mesh_budget
        kernels = programs().solver.mpm_transfer.transfer

        def bind(stage, jobs=len(m.x), lanes=1):
            return gpu.BoundLaunch(kernels(stage), budget.workers(jobs, lanes), *fields)

        self._clear = bind(0, m.nodes)
        if self.contact[0] is not None:
            self._index, self._degree, self._impact = bind(1), bind(2), bind(3)
        self._scatter = bind(4 if self.bins else 5)
        self._words, self._compact = bind(6, count), bind(7, count)
        if self.bins:
            self._order, self._gather_centers = bind(8), bind(9, m.nodes, 32)
        self._nodes = bind(10, m.nodes)
        surface = max(m.nodes, m.surface)
        self._surface, self.finish = bind(11, surface), bind(12, surface)
        self.gather = bind(13)
        if self.recovery:
            self._recover, self._apply = bind(14), bind(15, m.nodes)

    def begin(self):
        self._clear()
        self.mask.zero_()
        if self.contact[0] is not None:
            self.contact[0].fill_(-1)
            self.contact[1].fill_(-1)
            self.contact[4].zero_()
            self._index()
            self._degree()
            self._impact()
        if self.bins:
            self.bins.values.zero_()
        self._scatter()
        self._words()
        if self.bins:
            self.bins()
        self.scan()
        self._compact()
        if self.bins:
            self._order()
            self._gather_centers()
        self._nodes()
        if self.recovery:
            self.recovery[2].zero_()
        self._surface()

    def recover(self):
        self.recovery[3].zero_()
        self._recover()
        self._apply()


class GridLimits:
    """Project analytic and mixed contact rows before DAT verifies the modified chord."""

    def __init__(self, solver, model, *, spatial=False):
        m = model.mpm
        dat = solver.dat
        c = dat.candidates
        g = solver.integration
        cfg = m.settings
        self.mesh = solver.contact.mesh_contacts and bool(model.bodies or m.fem_count)
        labels = m.point_fields
        zero_i, zero_f = m.status[:0], m.mass[:0]
        self.bins = None
        if labels is not None:
            self.bins = tuple(
                gpu.empty(n, dtype=gpu.int32)
                for n in (cfg.nodes**3, cfg.nodes**3, m.point_count, 1)
            ) + (gpu.empty(m.point_count),)
        # A remote FEM mesh must not change the free translation mode.
        # With mesh history or active DAT rows, the device skips the
        # correction, preserving the external contact reaction.
        isolated = (
            labels is not None and not m.skin_count
            and not solver.plane_count
            and (self.mesh or not (model.bodies or m.fem_count))
        )
        parent = gpu.empty(m.fields + 1, dtype=gpu.int32) if isolated else zero_i
        residual = gpu.empty(m.fields * 10) if isolated else zero_f
        grid, solid, world = solver.assembly.grid, solver.assembly.solid_grid, solver.assembly.world
        self.gamma = model.contact.dat_gamma
        self.planes = solver.plane_count
        self.recovery = getattr(solver.assembly, "overlap_transfer", None)
        self.prepass = None
        self.spatial = spatial
        if not spatial and self.mesh and dat.refinement_rounds and dat.search_data.world.contact_cache is None:
            self.prepass = dat._bind("initialize_refinement", (), 0)
            self.branch = gpu.conditional_stream()
        count = len(m.x) if m.skin_count else 0
        capacity = c.Geometry.shape[1] if self.mesh and not spatial else 0
        fields = (
            c.Geometry.shape[2], cfg.spacing, self.gamma,
            *(t.cute_flat for t in (
                grid.mapped, zero_i if labels is None else labels, c.I,
                *(self.bins or (zero_i, zero_i, zero_i, zero_i, zero_f)),
                m.embedding_state.weights, gpu.empty(m.nodes, dtype=gpu.uint32),
                solver.plane_table, g.scalars, c.Geometry, c.Coefficients,
                g.positions, g.displacement, g.status, grid.grid_map,
                zero_i if m.labels is None else m.labels, m.x,
            )),
            count,
            *(t.cute_flat for t in (grid.grid_ids, grid.layout, parent, g.integers, m.mass, residual, m.v)),
            cfg.dt, *cfg.gravity,
            *(t.cute_flat for t in (
                zero_i if solid.adjacent is None else solid.adjacent,
                zero_i if solid.roots is None else solid.roots,
                solver.assembly.contact_history.control if self.mesh else zero_i,
            )),
        )
        kernels = programs().solver.mpm_limits.limits
        workers = world.mesh_budget.workers

        def bind(stage, blocks, mesh_rows=capacity):
            return gpu.BoundLaunch(
                kernels(stage), blocks, m.nodes, m.surface, self.planes, solver.plane_table.strides[1],
                cfg.nodes, m.fields, mesh_rows, *fields,
            )

        p, b = workers(m.surface), workers(m.nodes)
        self._reset = bind(0, b)
        if self.planes:
            self._plane = bind(1, p)
            if count:
                self._interior = bind(2, workers(count))
        if capacity:
            self._mesh = bind(3, world.response_grid)
        if self.bins:
            self._index, self._pair = bind(4, p), bind(5, p)
        self._apply = bind(6, max(b, workers(m.fields)))
        self._relift = bind(7, max(p, b)) if isolated else bind(8, p)
        self._islands = ()
        if isolated:
            self._islands = (bind(9, 1), bind(10, max(p, b)))
        self._preapply, self._prelift = self._apply, self._relift
        if self.prepass is not None and isolated:
            self._preapply = bind(6, max(b, workers(m.fields)), 0)
            self._prelift = bind(7, max(p, b), 0)

    def project(self, preclip=False):
        self._reset()
        if self.planes:
            self._plane()
            if hasattr(self, "_interior"):
                self._interior()
        if hasattr(self, "_mesh") and not preclip:
            self._mesh()
        if self.bins:
            self.bins[0].fill_(-1)
            self.bins[1].fill_(-1)
            self.bins[3].zero_()
            self._index()
            self._pair()
        if preclip:
            self._preapply()
            self._prelift()
        else:
            self._apply()
            self._relift()
        for stage in self._islands:
            stage()

    def preclip(self):
        if self.recovery is not None:
            self.recovery.recover()
        if self.planes or self.bins:
            self.project(self.prepass is not None)

    def advance(self, dat, reset):
        if self.prepass is None:
            if self.mesh:
                dat.advance(reset)
            if self.recovery is not None:
                self.recovery.recover()
            self.project()
            dat.advance(reset)
            return
        # Clip analytic planes before the first VT/EE query. If no pair
        # limits this chord, publish its verified motion directly. Otherwise
        # re-search the entire lifted chord and refine the second query.
        self.preclip()
        dat.search_chord(reset)

        def limit_and_verify():
            self.project()
            dat.search_chord(reset)
            dat._refine()

        if gpu.is_current_stream_capturing():
            with gpu.conditional(
                gpu.ConditionalMode.IF, self.branch, self.prepass.with_handle
            ):
                limit_and_verify()
        else:
            self.prepass()
            if dat.candidates.ActiveCount.item():
                limit_and_verify()
        for stage in dat.propagation:
            stage()


def bind_material_load(w):
    """Gather rigid contact loads on particles only for registered damage."""
    m = w.mpm
    c = w.contact_snapshot(device="cuda")
    state = m.fracture
    dst = gpu.empty_like(m.x)
    grid = gpu.empty_like(m.grid_v)
    contacts = "rows" in c
    if contacts:
        fields = (
            m.settings.nodes, m.settings.spacing, m.settings.dt, m.nodes, w.model.soft_vertex_count,
            *(t.cute_flat for t in (
                c["control"], c["rows"], c["ids"], c["weights"], c["state"],
                c.get("area_weight", m.mass[:0]), m.embedding_state.ids, m.embedding_state.weights,
                grid, m.grid_mass, m.x, m.v, m.mass, m.labels if m.labels is not None else m.status[:0], dst,
            )),
        )
        kernel = programs().solver.mpm_transfer.project_load
        scatter = gpu.BoundLaunch(kernel(0), w.contact_grid, *fields)
        gather = gpu.BoundLaunch(kernel(1), m.budget.workers(len(m.x)), *fields)

    else:
        dst.zero_()
    pose = w.body_pose if w.model.bodies else None
    graph = gpu.zeros((m.fields, m.fields), dtype=gpu.int32)
    ends, law, _, live = state.bonds
    fields = (
        m.settings.dt, m.nodes, m.settings.spacing,
        *(t.cute_flat for t in (
            dst, m.x, m.v, m.F, *state.reference, state.owners, state.proxies,
            c.get("rows", m.status[:0]), c.get("control", m.status[:0]), c.get("ids", m.status[:0]),
            c.get("weights", m.mass[:0]), c.get("state", m.mass[:0]), c.get("area_weight", m.mass[:0]),
            w.position_data, w.velocity, state.motion, c.get("data", m.mass[:0]),
            pose if pose is not None else m.mass[:0],
        )), pose.shape[-1] if pose is not None else 7, w.model.soft_vertex_count, state.relaxation,
        *(t.cute_flat for t in (
            state.patch, state.moment, state.frame, state.profile, state.storage, state.seed,
            state.used, state.band, state.rest, state.share, state.degree, live, ends, law,
            state.adjacent, graph, state.roots, m.labels, state.samples, w.integers,
            state.totals, state.events, w.count,
            w.plane_history.active if w.plane_history is not None else m.status[:0],
        )), w.n,
    )
    n, edges = len(m.x), state.capacity
    jobs = (len(state.motion), n, n, 1, n, n, edges, n, edges, edges, n, m.surface, 1, n, n)
    kernel = programs().solver.mpm_transfer.fracture
    launch = [gpu.BoundLaunch(kernel(i), m.budget.workers(j), *fields) for i,j in enumerate(jobs)]
    launch = launch[:13] + launch[13:15] * (state.support-1) + [launch[13]]
    launch[11]()  # Only original collision samples start active.

    def update():
        if contacts:
            grid.zero_()
            scatter()
            gather()
        graph.zero_()
        state.seed.zero_()
        state.moment.zero_()
        state.profile.zero_()
        state.degree.zero_()
        for stage in launch:
            stage()

    return update


def publish_fields(m, count):
    state = m.fracture
    edges = state.reference[5]
    programs().solver.mpm_transfer.publish_fields(
        m.budget.workers(max(len(m.x), state.capacity)),
        *(t.cute_flat for t in (m.labels, state.samples, edges, state.band, state.rest)),
        gpu.current_stream().native_handle,
    )
    state.events[4:5].fill_(count)
    # Explicit edits redefine the reset topology, unlike dynamic damage.
    state.initial_samples.copy_(state.samples)
    state.initial_count = count
    state.used.fill_(count)
    state.initial_band = state.band.clone()
    state.initial_rest = state.rest.clone()


def cut_fields(m, p, normal):
    """Classify on device without publishing labels into a captured world."""
    # A single event allocation keeps the tentative labels alive through
    # commit. Read only the count on a miss or a field-capacity overflow.
    n = len(m.x)
    scratch = gpu.empty(2 * n + 2 * m.fields + 1, dtype=gpu.int32)
    labels = scratch[:n].copy_(m.labels)
    side = scratch[n : 2 * n]
    lookup = scratch[2 * n : -1]
    report = scratch[-1:]
    import cutlass

    lookup.zero_()
    fields = (
        *(t.cute_flat for t in (m.x, labels, side, lookup, report)),
        *map(cutlass.Float64, (*p, *normal)),
    )
    blocks = m.budget.workers(n)
    kernel = programs().solver.mpm_transfer.cut
    for stage, workers in enumerate((blocks, 1, blocks)):
        gpu.BoundLaunch(kernel(stage), workers, *fields)()
    return int(report.item()), side, labels


def bind_mixed_dat(solver, model, record_stats):
    """Use the Hybrid DAT admission graph on independent grid, FEM and rigid chords."""
    from enjade.contact.dat_joint import bind_program
    from enjade.contact.dat_rows import bind_admission
    from enjade.model.data import TransitionPhase
    from enjade.solver._hybrid_dat.bounded_admission import Admission, direct_passes
    from enjade.solver._hybrid_dat.spatial import allocate_rows, terminal_search

    m = model.mpm
    dat = solver.dat
    g = solver.integration
    groups = _motion_groups(model)
    group_count = len(groups[1]) - 1
    n = m.nodes + m.fem_count + group_count
    lp = allocate_rows(4 * int(dat.search_data.capacity), local=True)
    packed = gpu.zeros(2 * n + 9)
    unit = gpu.empty(n)
    grid = LocalGridDAT(solver, model, lp, unit, packed=packed, groups=groups)
    solver.grid_limits.row_schedule = {
        "row_grid": grid.workers,
        "shared_relaxation": bool(grid.patch),
    }
    admission, solve_lp = bind_admission(
        *lp, packed, unit, g.status, 8e-7 * model.units_per_meter, bind_program,
        budget=solver.contact.world_group[0].mesh_budget,
    )
    grid.final_dat = terminal_search(dat)
    terminal = grid.final_dat.search[False]
    publish = solver.transitions[TransitionPhase.ANCHOR_ACCEPT]
    # The grid preclip bounds every closing contribution independently.
    # A second scalar plane reduction over embedded samples targets an
    # unused owner. Keep native cap generation for every independent point.
    init = (dat._bind("initialize_dat"),)
    if dat.plane_count and (m.fem_count or model.bodies):
        init += (
            dat._bind(
                "planes", (False,), dat.plane_count, len(model.bodies), m.fem_offset
            ),
        )
    project = caps = merge = scatter = ()
    if model.rod_sections is not None:
        from .rod import SectionMotion

        cols, values, _, count = lp
        rod = SectionMotion(solver.assembly.world.mesh_budget, model.rod_sections, g,
                            dat.iteration.Caps, count, cols, values, packed, unit, grid_samples=m.surface)
        project, caps, merge, scatter = (rod.project,), (rod.caps,), (rod.merge,), (rod.scatter,)
    prepare = (*project, solver.grid_limits.preclip, *init, *caps, grid.cover)
    solve = (grid.rows, *merge, solve_lp, *scatter, grid.lift)
    solver.local_grid_accept = (
        *prepare,
        *dat.search[False],
        terminal[-1],
        *(solve if project else (grid.intermediate,)),
        *publish,
    )
    # Force the terminal VT/EE query. Both searches see the complete
    # expanded sample sweep as well as the original rigid curve bounds.
    stages = (
        *solver.before_outer,
        *prepare,
        *terminal,
        *solve,
        *publish,
    )

    def accept(reset):
        for stage in stages:
            stage()

    solver.final_accept = accept

    def report():
        result = {
            "dat_solver": "local mixed grid DAT, final spatial dual",
            "lp_coordinates": "unit",
            "lp_columns": n,
            "rigid_columns": group_count,
            "section_projection": bool(project),
            "intermediate_block_jacobi_sweeps": 0 if project else grid.passes,
        }
        if record_stats:
            result.update(
                final_rows=int(lp[-1].item()),
                final_direct_passes=direct_passes(admission),
                final_route=Admission(int(admission.admission_state.numpy()[0])).name,
            )
        return result

    return report
