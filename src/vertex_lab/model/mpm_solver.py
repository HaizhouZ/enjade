"""Direct grid BSR ownership and device-only variable numbering."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.assembly.bsr.runtime import Assembly
from vertex_lab.assembly.preparation import operation
from vertex_lab.common import preparation as device
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.model.mpm_data import MpmGrid
from vertex_lab.solver.data import BsrOperator, PcgWorkspace
from vertex_lab.solver.run import DeviceRun


class MpmBSR:
    def __init__(self, bridge):
        self.bridge = bridge
        p, w, m = bridge.pcg, bridge.world, bridge.mpm
        cfg = m.settings
        size, surface = bridge.nodes, bridge.surface
        grid_n = cfg.nodes**3
        self.nodes = nodes = size + bridge.fem_count + 2 * p.bodies
        self.soft = size + bridge.fem_count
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
        p.blocks = blocks
        p.cache_blocks = 2048
        while 2048 + 40 * p.cache_blocks > shared:
            p.cache_blocks //= 2
        capacity = nodes * nodes
        if 9 * capacity >= 1 << 29:
            raise ValueError("Grid BSR references exceed the encoded range")
        p.operator = self.operator = BsrOperator(
            rows=gpu.zeros(4 * nodes + 1, dtype=gpu.int32),
            metadata=gpu.empty((capacity, 2), dtype=gpu.int32),
            coefficients=gpu.empty(9 * capacity),
            inverse=gpu.empty((3 * nodes, 6)),
            bounds=gpu.empty(blocks + 1, dtype=gpu.int32),
            unit_start=gpu.empty(3 * nodes, dtype=gpu.int32),
            unit_size=gpu.empty(3 * nodes, dtype=gpu.int32),
            cache_control=gpu.full(1, p.cache_blocks, dtype=gpu.int32),
        )
        p.workspace = PcgWorkspace(
            rhs=gpu.empty(3 * nodes),
            history=gpu.zeros(3 * nodes),
            exchange=gpu.empty(3 * nodes),
            work=gpu.empty((2, 5, blocks)),
            solution=gpu.zeros(3 * nodes),
            residual=gpu.empty(3 * nodes),
            soft_solution=gpu.empty((nodes, 3)),
            error=p.diagnostic.view(-1)[:1],
        )
        p.program = kernel("solver.pcg_kernels.pcg_program")
        p.solve_args = arguments_for(
            p.program,
            self.operator,
            p.workspace,
            dict(
                cache_size=p.cache_blocks,
                iterations=p.inner,
                soft=self.soft,
            ),
        )
        # Geometry incidence is independent of the packed solve numbering.
        a, slots = p.arrays, bridge.batch.contact_slots.tensors
        n = p.geometry_n
        p.contact_pool = 1 << ((8 * p.cap).bit_length() - 1)
        p.row_pool = 0
        reserve = p.contact_pool // (2 * n)
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        integers = p.local.values["AllI"][0]
        a.update(
            contact_offsets=integers[p.local.layout[Field.contact_offsets] :][: n + 1],
            corner_births=integers[p.local.layout[Field.contact_inc] :][: 4 * p.cap],
            contact_sources=gpu.empty(8 * p.cap, dtype=gpu.int32),
            contact_ends=gpu.empty(n, dtype=gpu.int32),
            reserve=gpu.empty(4 * n, dtype=gpu.int32),
            cursor=bridge.batch.storage["cursor"].view(-1),
            corner_work=slots["order_work"].view(-1),
            old_offsets=slots["order_offsets"].view(-1)[: 2 * n],
            arena=gpu.empty(2 * p.contact_pool // 8, dtype=gpu.int8),
            factors=gpu.empty((32, p.nt)),
            forces=gpu.empty((12, p.nt)),
            contact_inputs=bridge.batch.contact_slots.inputs[0],
            error=p.workspace.error,
        )
        operation("arena")(a["arena"], p.contact_pool, 8, n * reserve)
        operation("intervals")(
            a["contact_offsets"],
            a["contact_ends"],
            a["reserve"],
            self.operator.rows,
            reserve,
            0,
        )
        p.local.values.update(
            ContactSources=a["contact_sources"].view(1, -1),
            ContactEnds=a["contact_ends"].view(1, -1),
        )
        self.indices = Assembly(p, indices_only=True)
        flags = gpu.empty(grid_n + 1, dtype=gpu.int32)
        keys = gpu.empty((4 * surface, 1), dtype=gpu.uint32)
        embedding_counts = gpu.zeros(size + 1, dtype=gpu.int32)
        degrees = gpu.empty(nodes + 1, dtype=gpu.int32)
        self.grid_scan = device.Scan(flags)
        self.embedding_order = device.Order(keys)
        self.embedding_scan = device.Scan(embedding_counts)
        self.row_scan = device.Scan(degrees)
        self.data = MpmGrid(
            integers=w.args[0].view(-1),
            scalars=w.args[1].view(-1),
            positions=w.args[2].view(w.n, 3),
            velocity=w.velocity,
            target=w.target,
            displacement=w.args[3].view(w.n, 3),
            solver_displacement=p.displacement,
            mass=m.grid_mass,
            grid_velocity=m.grid_v,
            grid_target=m.target,
            full_positions=gpu.empty((grid_n, 3)),
            full_displacement=gpu.empty((grid_n, 3)),
            flags=flags,
            prefix=self.grid_scan.result,
            grid_ids=gpu.full(size, -1, dtype=gpu.int32),
            grid_map=gpu.full(grid_n, -1, dtype=gpu.int32),
            ids=bridge.ids,
            weights=bridge.weights,
            mapped=gpu.empty_like(bridge.ids),
            keys=keys,
            embedding_counts=embedding_counts,
            embedding_offsets=self.embedding_scan.result,
            embedding_sources=self.embedding_order.result,
            initial=bridge.surface_initial,
            stretch=m.stretch,
            centers=m.centers,
            cache=bridge.cache,
            status=m.status,
            counts=bridge.batch.storage["count"],
            layout=gpu.zeros(3, dtype=gpu.int32),
            bits=gpu.empty((nodes, (nodes + 31) // 32), dtype=gpu.uint32),
            degrees=degrees,
            offsets=self.row_scan.result,
            body_rhs=p.residual.view(-1),
            rhs=p.workspace.rhs,
            solution=p.workspace.solution,
            residual=p.workspace.residual,
            error=p.workspace.error,
        )
        values = (
            self.indices.data.named_values()
            | self.data.named_values()
            | self.operator.named_values()
        )
        values.update(
            nn=cfg.nodes,
            h=cfg.spacing,
            dt=cfg.dt,
            boundary=cfg.boundary,
            soft=p.soft,
            fem=bridge.fem_count,
            bodies=p.bodies,
            membranes=len(p.local.plan["records"][0]),
            MembraneHistory=p.local.values["Prior0"].view(-1, 4),
            BendingHistory=p.local.values["Prior1"].view(-1, 2),
        )
        # Rigid records can be empty, but their shapes remain explicit to the ABI.
        if not p.bodies:
            for name, shape, dtype in (
                ("BodyMode", (0,), gpu.int32),
                ("BodyMass", (0, 10), gpu.float32),
                ("BodyInverse", (0, 6, 6), gpu.float32),
                ("BodyRanges", (1,), gpu.int32),
                ("BodyPartial", (0, 27), gpu.float32),
                ("Pose", (0, 7), gpu.float32),
                ("JointIds", (0, 3), gpu.int32),
                ("JointJacobian", (0, 13, 12), gpu.float32),
                ("JointWeight", (0, 13), gpu.float32),
                ("JointOffsets", (1,), gpu.int32),
                ("JointEntries", (0,), gpu.int32),
                ("JointPartial", (0, 27), gpu.float32),
            ):
                values[name] = gpu.zeros(shape, dtype=dtype)
        values.update({f"g{k}": value for k, value in enumerate(cfg.gravity)})
        self.calls = {}
        for name, operation_name, choices in (
            *(
                (mode, "mpm_preparation.grid_program", (mode,))
                for mode in (
                    "flags",
                    "compact",
                    "embedding",
                    "expand",
                    "lift",
                    "status",
                )
            ),
            ("begin", "mpm_preparation.state_program", (False,)),
            ("load", "mpm_preparation.state_program", (True,)),
            ("contact", "mpm_bsr.contact_program", (w.model.analytic_collision,)),
            *(
                (
                    mode,
                    "mpm_bsr." + mode + "_program",
                    (w.model.analytic_collision,) if mode == "numeric" else (),
                )
                for mode in ("work", "support", "columns", "numeric", "finish")
            ),
        ):
            program = kernel("model." + operation_name, *choices)
            self.calls[name] = program, arguments_for(program, values)
        self.factors = None
        if p.nt:
            program = kernel("assembly.bsr.material.factors_program")
            self.factors = program, arguments_for(program, values)
        self.tangent = bind(
            kernel("model.mpm_fem.hex_tangent_program"),
            scalars=(cfg.nodes, cfg.spacing, m.parameters),
        )
        self.bound = bind(
            kernel("model.mpm_fem.hex_step_bound_program"),
            scalars=(cfg.nodes, cfg.spacing),
        )
        self.fraction = gpu.ones(1)
        self.scale = kernel("model.mpm_fem.scale_step_program")
        owned = (
            list(values.values()) + list(vars(p.workspace).values()) + [self.fraction]
        )
        for preparation in (
            self.grid_scan,
            self.embedding_order,
            self.embedding_scan,
            self.row_scan,
        ):
            owned.extend(
                value
                for _, args in preparation.calls
                for value in args
                if isinstance(value, gpu.Tensor)
            )
        self.tensors = [value for value in owned if isinstance(value, gpu.Tensor)]
        bridge.batch.storage.update(
            {"mpm_bsr_" + str(k): v for k, v in enumerate(self.tensors)}
        )
        bridge.batch.storage.update({"mpm_assembly_" + k: v for k, v in a.items()})

    def call(self, name):
        program, args = self.calls[name]
        program(*args)

    def retire(self):
        self.indices.retire()

    def refresh(self):
        self.indices.refresh()

    def begin(self):
        with gpu.trace("stage/mpm/grid_prepare"):
            self.call("flags")
            self.grid_scan()
            self.call("compact")
            self.call("work")
            self.data.embedding_counts.zero_()
            self.call("embedding")
            self.embedding_order()
            self.embedding_scan()
            self.call("begin")

    def __call__(self):
        with gpu.trace("stage/mpm/bulk"):
            self.call("expand")
            s = self.data
            self.tangent(s.full_positions, s.stretch, s.centers, s.cache, s.status)
            if self.factors is not None:
                program, args = self.factors
                program(*args)
        with gpu.trace("stage/mpm/assembly"):
            self.call("support")
            self.row_scan()
            self.call("columns")
            self.call("numeric")
            self.call("contact")
            self.call("finish")

    def finish_solve(self):
        with gpu.trace("stage/mpm/domain_bound"):
            self.call("lift")
            self.call("expand")
            self.fraction.fill_(1)
            s = self.data
            self.bound(s.full_positions, s.full_displacement, s.centers, self.fraction)
            self.scale(s.displacement, s.solver_displacement, self.fraction)

    def finish(self):
        self.call("load")


class MpmDeviceRun(DeviceRun):
    """The same device-owned frame loop, enclosing complete particle transfers."""

    def __init__(self, mpm, *, controller=None, record=0):
        self.mpm = mpm
        bridge = mpm.fem_contact
        tensors = [mpm.x, mpm.v, mpm.F, mpm.G, mpm.status, *bridge.state_tensors()]
        if mpm.plastic_volume is not None:
            tensors.append(mpm.plastic_volume)
        super().__init__(
            bridge.simulation,
            controller=controller,
            record=record,
            advance=bridge.step,
            tensors=tensors,
        )

    def result(self):
        status = super().result()
        self.mpm.steps = status["completed"]
        return status
