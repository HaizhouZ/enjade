"""CUDA graph bindings for the solid MPM factored grid operator."""

import ctypes as ct
from functools import lru_cache, partial

from enjade.aot.dispatch import native_fields, native_pointers, solver_library
from enjade.common import runtime as gpu
from enjade.common.fields import Field


class _Args(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "n cap total flags mass inertia grid_only sparse"),
        (ct.c_float, "h dt"),
        (
            ct.c_void_p,
            "ids map layout ints status diagnostic rows meta coeff scalars param",
        ),
        (
            ct.c_void_p,
            "centers pos grid_v loaded inv rhs bulk solution",
        ),
        (ct.c_void_p, "cells tangent r p ap z sum control slots mapped inputs weights"),
        (
            ct.c_int,
            "surface contact_cap stride embedded owners planes plane_pitch",
        ),
        (ct.c_int, "words"),
        (ct.c_void_p, "bits active fem_rows fem_cols degrees"),
        (ct.c_int, "packed entries"),
        (ct.c_void_p, "scan"),
        (ct.c_int, "bonds"),
        (ct.c_void_p, "ends law axis live_bonds"),
        (ct.c_int, "support_grid product_grid contact_grid response_grid"),
    )


@lru_cache
def _library():
    ptr, i, f = ct.c_void_p, ct.c_int, ct.c_float
    lib = solver_library(
        "mpm_grid",
        mpm_grid=(ct.POINTER(_Args), i, i, ptr),
        mpm_local=(ct.POINTER(_Local), i, i, ptr),
        mpm_transfer=(ct.POINTER(_Transfer), i, i, ptr),
        mpm_limits=(ct.POINTER(_Limits), i, ptr),
        mpm_cut=(ct.POINTER(_Blade), i, ptr),
        mpm_stable_return_v3=[i] + [ptr] * 5 + [f, f, ptr] + [f] * 5 + [i, ptr],
    )
    if lib.mpm_grid_args_size() != ct.sizeof(_Args):
        raise RuntimeError("Rebuild the MPM grid module for this solver ABI")
    if lib.mpm_local_size() != ct.sizeof(_Local):
        raise RuntimeError("Rebuild the MPM grid module for local DAT")
    return lib


class SolidGrid:
    def __init__(self, assembly, grid_only):
        m, g, d, w = assembly.mpm, assembly.grid, assembly.data, assembly.world
        cfg = m.settings
        self.grid_only = grid_only
        self.sorted_transfer = False
        self.launch = _library().mpm_grid
        total = len(d.solution)
        self.cells = gpu.empty((m.nodes, 9), dtype=gpu.int32)
        self.tangent = gpu.empty((m.nodes, 18))
        m.loaded.zero_()
        history = assembly.contact_history
        inputs = assembly.contact_inputs
        plane = assembly.plane if assembly.call_plane_blocks is not None else None
        self.adjacent = self.roots = None
        self.bonds = ()
        if m.ligament is not None:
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
        self.args = _Args(
            cfg.nodes,
            m.nodes,
            total,
            Field.particle_flags,
            Field.particle_mass,
            Field.inertia,
            grid_only,
            not grid_only or assembly.call_plane_blocks is not None,
            cfg.spacing,
            cfg.dt,
            *native_pointers(
                g.grid_ids, g.grid_map, g.layout, w.integers, m.status, d.diagnostic,
                d.rows, d.metadata, d.coefficients, w.scalars, m.parameters, m.centers,
                w.position_data, m.grid_v, m.loaded, d.inverse, d.rhs, d.bulk_diagonal,
                d.solution, self.cells, self.tangent,
            ),
            None, None, None, None, None,  # Bound by PCGAlgo after assembly
            *native_pointers(history.control, history.rows, g.mapped, inputs, m.embedding_state.weights),
            m.surface if grid_only and not m.particle_contacts else 0,
            inputs.shape[1],
            inputs.strides[1],
            m.surface,
            Field.vertex_body,
            0 if plane is None else plane.active.shape[0],
            0 if plane is None else plane.active.strides[0],
            (total + 31) // 32,
            *native_pointers(g.bits, None if plane is None else plane.active,
                             assembly.material.rows, assembly.material.columns, g.degrees),
            assembly.grid_words,
            len(d.metadata),
            assembly.row_scan.result.data_ptr(),
            len(self.bonds[0]) if self.bonds else 0,
            *(native_pointers(*self.bonds) or (None,) * 4),
            w.mesh_budget.warp_grid(total),
            w.mesh_budget.warp_grid(total + (m.nodes + 31) // 32),
            w.contact_grid,
            w.response_grid,
        )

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
            ends[:count].copy_(links.edges)
            law[:count].copy_(links.law)
            self.adjacent[: len(csr)].copy_(csr)
        else:
            self.adjacent[: particles + 1].zero_()
        self.roots.copy_(roots)
        live.fill_(count)

    def bind_pcg(self, workspace, inner):
        self.args.r = workspace.residual.data_ptr()
        self.args.p = workspace.direction.data_ptr()
        self.args.ap = workspace.product.data_ptr()
        self.args.z = workspace.preconditioned.data_ptr()
        self.args.sum = workspace.sums.data_ptr()
        return partial(self._run, 3, inner)

    def _run(self, stage, inner=0):
        self.launch(
            ct.byref(self.args), stage, inner, gpu.current_stream().cuda_stream
        )

    def begin(self):
        self._run(0)

    def prepare(self):
        self._run(1)

    def columns(self):
        self._run(8)

    def support(self):
        self._run(6)

    def contacts(self):
        self._run(2)

    def load(self):
        self._run(5)


class StableReturn:
    """Commit signed elastic history before any frictional return mapping."""

    def __init__(self, m):
        from enjade.model.particles import MPMClay, MPMSnow

        material = m.material
        self.limits = (0.0, 0.0)
        if isinstance(material, MPMSnow):
            self.limits = (material.compression, material.tension)
        elif isinstance(material, MPMClay):
            self.limits = (-material.yield_strain, 0.0)
        self.history = (
            m.accumulated.data_ptr(),
            getattr(material, "pressure_slope", 0),
            getattr(material, "work_hardening", 0),
            getattr(material, "tensile_limit", None) or 0,
            getattr(material, "dilatancy", 0),
            getattr(material, "compression_limit", None) or 0,
        )
        self.call = _library().mpm_stable_return_v3
        self.skip = gpu.zeros(len(m.F), dtype=gpu.int32, device="cuda")
        self.args = (
            len(m.F),
            *native_pointers(m.F, m.parameters, getattr(m, "plastic_volume", None), m.status, self.skip),
        )

    def prepare(self):
        self(True)

    def __call__(self, prepare=False):
        self.call(
            *self.args,
            *self.limits,
            *self.history,
            prepare,
            gpu.current_stream().cuda_stream,
        )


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


class _MixedMotion(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "soft vertices groups"),
        (ct.c_void_p, "owners caps body_factor packed group_of offsets members ranges"),
        (ct.c_void_p, "group_cap positions anchor motion"),
    )


class _Local(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "first last n capacity stride"),
        (ct.c_float, "gamma"),
        (
            ct.c_void_p,
            "mapped weights coverage delta pairs live normal coeff cloth status",
        ),
        (ct.c_void_p, "ids count cols values bounds unit next factor"),
        (_MixedMotion, "mix"),
        (ct.c_uint64, "branch"),
        (ct.c_void_p, "radius"),
        (ct.c_float, "slack"),
        (ct.c_int, "workers patch"),
    )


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
        self.args = _Local(
            m.nodes,
            m.fem_offset,
            model.soft_vertex_count,
            c.Geometry.shape[1],
            c.Geometry.shape[2],
            model.contact.dat_gamma,
            *native_pointers(*self.buffers),
        )
        self.radius = gpu.empty(m.surface)
        self.args.radius = self.radius.data_ptr()
        self.args.slack = float(dat.search_data.slack)
        self.passes = dat.refinement_rounds + 1
        if packed is not None:
            # The LP has no columns for dependent particle/skin samples.
            # DAT indexes body caps after all geometric vertices.
            world = solver.contact.world_group[0]
            base = int(world.header[Field.vertex_body])
            group_count = len(groups[1]) - 1
            self.motion_buffers = (
                g.integers[0, base:],
                dat.iteration.Caps,
                dat.body.factor,
                packed,
                *(gpu.tensor(data, dtype="int32") for data in groups),
                dat.body.ranges if group_count else count,
                gpu.empty(max(1, group_count)),
                g.positions,
                dat.body.anchor,
                dat.body.motion if dat.body.motion.shape[-1] == 6 else None,
            )
            self.args.n = unit.numel()
            self.args.mix = _MixedMotion(
                model.soft_vertex_count,
                world.n,
                group_count,
                *native_pointers(*self.motion_buffers),
            )
        self.call = _library().mpm_local
        w = solver.assembly.world
        independent = self.args.n - (m.nodes if packed is not None else m.fem_offset)
        self.args.workers, self.args.patch = w.mesh_budget.local_rows(
            w.contact_grid,
            m.surface,
            independent,
            self.args.n,
            gpu.device_properties(m.x.device).shared_memory_per_block,
        )
        self.branch = (
            gpu.conditional_stream()
            if packed is not None and not self.args.patch
            else None
        )

    def _run(self, stage, branch=0):
        self.args.branch = branch
        self.call(
            ct.byref(self.args),
            stage,
            self.passes,
            gpu.current_stream().cuda_stream,
        )

    def cover(self):
        self._run(0)

    def intermediate(self):
        if self.branch is not None and gpu.is_current_stream_capturing():
            with gpu.conditional(
                gpu.ConditionalMode.IF, self.branch, lambda h: self._run(4, h)
            ):
                self._run(5)
            self._run(6)
        else:
            self._run(1)

    def rows(self):
        self._run(2)

    def lift(self):
        self._run(3)


class _Transfer(ct.Structure):
    _fields_ = native_fields(
        (
            ct.c_int,
            "n count surface cap fields boundary flags mass particle fem bodies",
        ),
        (ct.c_float, "h dt hardening gx gy gz"),
        (ct.c_void_p, "x v F G mass_array vol jp centers grid_mass target grid_v pos"),
        (ct.c_void_p, "world_target velocity initial ids map layout ints status"),
        (
            ct.c_void_p,
            "solver_status embedding mapped labels skin scalars weights loaded",
        ),
        (ct.c_void_p, "mask prefix scan head owner next degree reach extent impact"),
        (ct.c_float, "radius"),
        (ct.c_void_p, "bins starts order slot"),
        (ct.c_float, "contact_young"),
        (ct.c_void_p, "delta penetrations valence correction adjacent"),
    )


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
        self.call = _library().mpm_transfer
        self.contact = (None,) * 7
        if m.particle_contacts and m.fields > 1 and cfg.particle_radius_ratio:
            self.contact = tuple(
                gpu.empty(size, dtype=gpu.int32)
                for size in (cfg.nodes**3, cfg.nodes**3, len(m.x), len(m.x), 1)
            ) + (gpu.empty(len(m.x)), gpu.empty_like(m.v))
        self.bins = None
        self.indices = ()
        a.solid_grid.sorted_transfer = w.mesh_budget.bin_transfer(m)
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
                gpu.empty(len(m.x), dtype=gpu.int32),
                gpu.empty(m.nodes, dtype=gpu.int32),
                gpu.empty((m.nodes, 3)),
            )
        self.args = _Transfer(
            cfg.nodes,
            len(m.x),
            m.surface,
            m.nodes,
            m.fields,
            cfg.boundary,
            Field.particle_flags,
            Field.particle_mass,
            m.particle_contacts,
            m.fem_count,
            a.data.bodies,
            cfg.spacing,
            cfg.dt,
            getattr(m.material, "hardening", 0),
            *cfg.gravity,
            *native_pointers(
                m.x, m.v, m.F, m.G, m.mass, m.volume, getattr(m, "plastic_volume", None),
                m.centers, m.grid_mass, m.target, m.grid_v, w.position_data, w.target,
                w.velocity, m.surface_initial, g.grid_ids, g.grid_map, g.layout, w.integers,
                m.status, a.integration.status, m.embedding_state.ids, g.mapped, m.labels,
                m.labels if m.particle_contacts else m.skin_labels, w.scalars,
                m.embedding_state.weights, m.loaded, self.mask, self.scan.values,
                self.scan.result, *self.contact,
            ),
            cfg.particle_radius_ratio,
            *(native_pointers(*self.indices) or (None,) * 4),
            m.material.young if self.recovery else 0.0,
            *(native_pointers(*self.recovery) or (None,) * 4),
            *native_pointers(a.solid_grid.adjacent),
        )

    def stage(self, i):
        self.call(
            ct.byref(self.args),
            i,
            ct.sizeof(self.args),
            gpu.current_stream().cuda_stream,
        )

    def begin(self):
        self.stage(0)
        if self.bins:
            self.bins()
        self.scan()
        self.stage(1)

    def finish(self):
        self.stage(2)

    def gather(self):
        self.stage(3)


class _Limits(ct.Structure):
    _fields_ = native_fields(
        (
            ct.c_int,
            "cap surface planes stride n fields capacity normal_stride live pairs",
        ),
        (ct.c_int, "thick"),
        (ct.c_float, "h gamma"),
        (
            ct.c_void_p,
            "mapped labels ints head owner next reach extent w alpha plane scalars",
        ),
        (ct.c_void_p, "normal coeff q delta status map material particles"),
        (ct.c_int, "count"),
        (ct.c_void_p, "ids layout parent state"),
        (ct.c_int, "flags"),
        (ct.c_void_p, "mass residual velocity"),
        (ct.c_float, "dt gx gy gz"),
        (ct.c_void_p, "adjacent roots control"),
        (ct.c_int, "workers"),
    )


class GridLimits:
    """Project analytic and mixed contact rows before DAT verifies the modified chord."""

    def __init__(self, solver, model, *, spatial=False):
        m = model.mpm
        dat = solver.dat
        c = dat.candidates
        g = solver.integration
        cfg = m.settings
        self.mesh = solver.contact.mesh_contacts and bool(model.bodies or m.fem_count)
        self.call = _library().mpm_limits
        labels = m.labels if m.particle_contacts else None
        bins = (
            (None,) * 5
            if labels is None
            else tuple(
                gpu.empty(n, dtype=gpu.int32)
                for n in (cfg.nodes**3, cfg.nodes**3, m.surface, 1)
            )
            + (gpu.empty(m.surface),)
        )
        self.buffers = (
            solver.assembly.grid.mapped,
            labels,
            c.I,
            *bins,
            m.embedding_state.weights,
            gpu.empty(m.nodes),
            solver.plane_table,
            g.scalars,
            c.Geometry,
            c.Coefficients,
            g.positions,
            g.displacement,
            g.status,
            solver.assembly.grid.grid_map,
            m.labels,
            m.x,
        )
        # A remote FEM mesh must not change the free translation mode.
        # With mesh history or active DAT rows, the device skips the
        # correction, preserving the external contact reaction.
        isolated = (
            labels is not None
            and not solver.plane_count
            and (self.mesh or not (model.bodies or m.fem_count))
        )
        self.parent = gpu.empty(m.fields + 1, dtype=gpu.int32) if isolated else None
        self.residual = gpu.empty(m.fields * 10) if isolated else None
        world = solver.assembly.world
        self.args = _Limits(
            m.nodes,
            m.surface,
            solver.plane_count,
            solver.plane_table.strides[1],
            cfg.nodes,
            m.fields,
            c.Geometry.shape[1] if self.mesh else 0,
            c.Geometry.shape[2],
            Field.candidate_count,
            Field.dat_candidates,
            Field.collision_thickness,
            cfg.spacing,
            model.contact.dat_gamma,
            *native_pointers(*self.buffers),
            len(m.x) if not m.particle_contacts else 0,
            *native_pointers(solver.assembly.grid.grid_ids, solver.assembly.grid.layout,
                             self.parent, g.integers),
            Field.particle_flags,
            *native_pointers(m.mass, self.residual, m.v),
            cfg.dt,
            *cfg.gravity,
            *native_pointers(solver.assembly.solid_grid.adjacent, solver.assembly.solid_grid.roots,
                             solver.assembly.contact_history.control if self.mesh else None),
            world.response_grid,
        )
        self.recovery = getattr(solver.assembly, "overlap_transfer", None)
        self.prepass = None
        self.spatial = spatial
        if spatial:
            self.args.capacity = 0
            return
        if (
            self.mesh
            and dat.refinement_rounds
            and dat.search_data.world.contact_cache is None
        ):
            self.prepass = dat._bind("initialize_refinement", (), 0)
            self.branch = gpu.conditional_stream()
            self.planes = _Limits.from_buffer_copy(self.args)
            self.planes.capacity = 0

    def project(self, args):
        self.call(
            ct.byref(args), ct.sizeof(args), gpu.current_stream().cuda_stream
        )

    def preclip(self):
        if self.recovery is not None:
            self.recovery.stage(4)
        args = self.planes if self.prepass is not None else self.args
        if args.planes or args.labels:
            self.project(args)

    def advance(self, dat, reset):
        if self.prepass is None:
            if self.mesh:
                dat.advance(reset)
            if self.recovery is not None:
                self.recovery.stage(4)
            self.project(self.args)
            dat.advance(reset)
            return
        # Clip analytic planes before the first VT/EE query. If no pair
        # limits this chord, publish its verified motion directly. Otherwise
        # re-search the entire lifted chord and refine the second query.
        self.preclip()
        dat.search_chord(reset)

        def limit_and_verify():
            self.project(self.args)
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


class _Blade(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "count fields"),
        (ct.c_double * 6, "plane"),
        (ct.c_void_p, "x labels side lookup report"),
    )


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
    args = _Blade(
        len(m.x),
        m.fields,
        (ct.c_double * 6)(*p, *normal),
        m.x.data_ptr(),
        labels.data_ptr(),
        side.data_ptr(),
        lookup.data_ptr(),
        report.data_ptr(),
    )
    call = _library().mpm_cut
    call(ct.byref(args), ct.sizeof(args), gpu.current_stream().cuda_stream)
    return int(report.item()), side, labels


def bind_mixed_dat(solver, model, record_stats):
    """Use the Hybrid DAT admission graph on independent grid, FEM and rigid chords."""
    from enjade.contact.dat_joint import bind_program
    from enjade.contact.dat_rows import bind_admission
    from enjade.model.data import TransitionPhase
    from enjade.solver._hybrid_dat.bounded_admission import Admission, direct_passes
    from enjade.solver._hybrid_dat.spatial import allocate_rows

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
        "row_grid": grid.args.workers,
        "shared_relaxation": bool(grid.args.patch),
    }
    admission, solve_lp = bind_admission(
        *lp, packed, unit, g.status, 8e-7 * model.units_per_meter, bind_program
    )
    header = dat._bind("header", (), dat.search_data.capacity, refresh=True)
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
    prepare = (solver.grid_limits.preclip, *init, grid.cover)
    solver.local_grid_accept = (
        *prepare,
        *dat.search[False],
        header,
        grid.intermediate,
        *publish,
    )
    # Force the terminal VT/EE query. Both searches see the complete
    # expanded sample sweep as well as the original rigid curve bounds.
    stages = (
        *solver.before_outer,
        *prepare,
        *dat.search[True],
        header,
        grid.rows,
        solve_lp,
        grid.lift,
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
            "intermediate_block_jacobi_sweeps": grid.passes,
        }
        if record_stats:
            result.update(
                final_rows=int(lp[-1].item()),
                final_direct_passes=direct_passes(admission),
                final_route=Admission(int(admission.admission_state.numpy()[0])).name,
            )
        return result

    return report
