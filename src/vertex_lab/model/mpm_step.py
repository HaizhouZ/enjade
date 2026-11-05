"""MPM assembly runtime and scheduling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vertex_lab.aot.dispatch import programs
from vertex_lab.assembly.bsr.step import AssemblyAlgo
from vertex_lab.common import prepare as device
from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    from tvm.tirx import Buffer


@dataclass
class MPMGridData:
    full_positions: gpu.Tensor | Buffer
    full_displacement: gpu.Tensor | Buffer
    flags: gpu.Tensor | Buffer
    grid_ids: gpu.Tensor | Buffer
    grid_map: gpu.Tensor | Buffer
    mapped: gpu.Tensor | Buffer
    keys: gpu.Tensor | Buffer
    embedding_counts: gpu.Tensor | Buffer
    bits: gpu.Tensor | Buffer
    degrees: gpu.Tensor | Buffer
    layout: gpu.Tensor | Buffer


class MPMAssemblyAlgo(AssemblyAlgo):
    def __init__(self, mpm=None):
        if mpm is None:
            from vertex_lab.solver.data import AssemblyData

            self.data = AssemblyData()
            return
        from vertex_lab.model.particles import MPMLiquid

        self.mpm = mpm
        w, m = self.world, mpm
        m.embedding_state.positions = w.position_data[m.nodes : m.nodes + m.surface]
        if len(w.model.data.tet_indices):
            raise ValueError("MPM coupling with tetrahedral FEM is not supported")
        cfg = m.settings
        size, surface = m.nodes, m.surface
        grid_n = cfg.nodes**3
        nodes = size + m.fem_count + 2 * self.data.bodies
        properties = gpu.device_properties(m.x.device)
        blocks = max(properties.multi_processor_count, (3 * nodes + 281) // 282)
        resident = (
            blocks + properties.multi_processor_count - 1
        ) // properties.multi_processor_count
        if resident > min(3, properties.max_threads_per_sm // 288):
            raise ValueError("MPM active DOF capacity exceeds cooperative residency")
        shared = min(
            properties.shared_memory_per_block_optin,
            properties.shared_memory_per_sm // resident,
        )
        self.data.blocks = blocks
        self.data.cache_blocks = 2048
        while 2048 + 40 * self.data.cache_blocks > shared:
            self.data.cache_blocks //= 2
        capacity = nodes * nodes
        if 9 * capacity >= 1 << 29:
            raise ValueError("Grid BSR references exceed the encoded range")
        self.data.rows = gpu.zeros(4 * nodes + 1, dtype=gpu.int32)
        self.data.metadata = gpu.empty((capacity, 2), dtype=gpu.int32)
        self.data.coefficients = gpu.empty(9 * capacity)
        self.data.inverse = gpu.empty((3 * nodes, 6))
        self.data.bounds = gpu.empty(blocks + 1, dtype=gpu.int32)
        self.data.unit_start = gpu.empty(3 * nodes, dtype=gpu.int32)
        self.data.unit_size = gpu.empty(3 * nodes, dtype=gpu.int32)
        self.data.cache_control = gpu.full(1, self.data.cache_blocks, dtype=gpu.int32)
        self.data.rhs = gpu.empty(3 * nodes)
        self.data.solution = gpu.zeros((nodes, 3, 1))
        self.data.solver_soft = size + m.fem_count
        # Geometry incidence is independent of the packed solve numbering.
        n = self.local.n
        self.data.row_pool = 0
        cap = self.local.cap
        self.data.contact_pool = 1 << ((8 * cap).bit_length() - 1)
        reserve = self.data.contact_pool // (2 * n) if n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        self.data.contact_sources = gpu.empty((1, 8 * cap), dtype=gpu.int32)
        self.data.contact_ends = gpu.empty((1, n), dtype=gpu.int32)
        self.data.reserve = gpu.empty(4 * n, dtype=gpu.int32)
        self.data.arena = gpu.empty(2 * self.data.contact_pool // 8, dtype=gpu.int8)
        self.data.factors = gpu.empty((32, self.data.nt))
        self.data.forces = gpu.empty((12, self.data.nt))
        preparation = programs().assembly.bsr.runtime
        preparation.bind_kernel_arena(self, False)(n * reserve)
        preparation.bind_kernel_intervals(self)(reserve, 0)
        self.bind(indices_only=True)
        flags = gpu.empty(grid_n + 1, dtype=gpu.int32)
        keys = gpu.empty((4 * surface, 1), dtype=gpu.uint32)
        embedding_counts = gpu.zeros(size + 1, dtype=gpu.int32)
        degrees = gpu.empty(nodes + 1, dtype=gpu.int32)
        self.grid_scan = device.ScanAlgo(flags)
        self.embedding_order = device.OrderAlgo(keys)
        self.embedding_scan = device.ScanAlgo(embedding_counts)
        self.row_scan = device.ScanAlgo(degrees)
        self.grid = MPMGridData(
            full_positions=gpu.empty((grid_n, 3)),
            full_displacement=gpu.empty((grid_n, 3)),
            flags=flags,
            grid_ids=gpu.full(size, -1, dtype=gpu.int32),
            grid_map=gpu.full(grid_n, -1, dtype=gpu.int32),
            mapped=gpu.empty_like(m.embedding_state.ids),
            keys=keys,
            embedding_counts=embedding_counts,
            layout=gpu.zeros(3, dtype=gpu.int32),
            bits=gpu.empty((nodes, (nodes + 31) // 32), dtype=gpu.uint32),
            degrees=degrees,
        )
        if not self.data.bodies:
            self.body.mode = gpu.zeros((0,), dtype="int32")
            self.body.mass_matrix = gpu.zeros((0, 10, 1), dtype="float32")
            self.body.inverse = gpu.zeros((0, 6, 6, 1), dtype="float32")
            self.body.ranges = gpu.zeros((1,), dtype="int32")
            self.body.partial = gpu.zeros((1, 0, 27), dtype="float32")
            self.joints.cross = gpu.zeros((1, 0, 6, 6), dtype="float32")
            self.joints.partial = gpu.zeros((1, 0, 27), dtype="float32")
        self.factor_call = (
            programs().assembly.bsr.runtime.bind_kernel_factors(self, False)
            if self.data.nt
            else None
        )
        self.allocate_fraction()
        programs().model.mpm_solver.bind_mpmassemblyalgo(
            self, w.model.analytic_collision
        )

        load = m.load
        if m.particle_contacts:
            load = programs().model.mpm_lite.bind_kernel_load_particles(
                m, isinstance(m.material, MPMLiquid), True
            )
        embedding = programs().model.mpm_lite.bind_kernel_embedding(m.embedding_state)
        self.transfer_in = (*m.unload, embedding, self.begin)
        self.transfer_out = (
            self.call_grid_state_true,
            m.load_centers,
            load,
            *m.relax,
            self.call_grid_status,
        )

    def begin(self):
        self.call_grid_flags()
        self.grid_scan()
        self.call_grid_compact()
        self.call_work()
        self.grid.embedding_counts.zero_()
        self.call_grid_embedding()
        self.embedding_order()
        self.embedding_scan()
        self.call_grid_state_false()

    def __call__(self):
        self.call_grid_expand()
        self.call_hex_tangent()
        if self.factor_call is not None:
            self.factor_call()
        self.call_support()
        self.row_scan()
        self.call_columns()
        self.call_numeric()
        self.call_contact()
        self.call_finish()

    def finish_solve(self):
        self.call_grid_lift()
        self.call_grid_expand()
        self.fraction.fill_(1)
        self.call_hex_step_bound()
        self.call_scale_step()

    def allocate_fraction(self, *, native=False):
        if native:
            import tilelang.language as T

        allocate = T.Tensor if native else gpu.ones
        self.fraction = allocate((1,), dtype="float32")

