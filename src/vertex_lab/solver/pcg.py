"""Sole local solver: current-contact BSR assembly and RF/PCG."""

# ruff: noqa: E741
import ctypes

import numpy as np
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.library import artifact_directory
from vertex_lab.assembly.plan import Assembly, ContactIndex, material_plan
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import SolverVectors


class PCG:
    def __getattr__(self, name):
        return getattr(self.local, name)

    def __init__(self, batch, inner, *, residual_forwarding=True):
        self.batch = batch
        self.local = local = batch.compact_local
        self.inner = int(inner)
        self.residual_forwarding = bool(residual_forwarding)
        self.pcg_group = batch.worlds
        self.body_owner = getattr(local, "body_owner", None)
        self.bodies = len(batch.worlds[0].model.bodies)
        if batch.size != 1:
            raise ValueError("PCG requires contiguous one-world batches")
        self.soft = soft = batch.worlds[0].model.soft_vertex_count
        self.nodes = self.n = nodes = soft + 2 * self.bodies
        self.dofs = n = nodes * 3
        self.geometry_n = local.n
        if local.plan["spec"].nz:
            raise ValueError("PCG does not yet assemble tetrahedral materials")
        if nodes == 0:
            raise ValueError("PCG requires at least one solver node")
        # These published vectors are also the existing rigid/state-transition ABI.
        self.residual = gpu.zeros((nodes, 3, 1), device="cuda")
        self.displacement = gpu.zeros_like(self.residual)
        self.history = gpu.zeros_like(self.residual)
        self.direction = gpu.zeros_like(self.residual)
        self.action = gpu.zeros_like(self.residual)
        self.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32, device="cuda")
        self.body_product_offset = 0
        self.products_count = max(1, self.bodies)
        self.products = gpu.zeros((1, self.products_count, 1), device="cuda")
        self.soft_result = local.values["AllD"].view(1, local.n, 3)
        self.vectors = SolverVectors.from_owner(
            self,
            (
                "residual",
                "displacement",
                "direction",
                "action",
                "diagnostic",
                "products",
            ),
        )
        local.values.update(self.vectors.named_values())
        if self.body_owner is not None:
            self.body_owner.bind_pcg(self)
        for name in (
            "residual",
            "displacement",
            "history",
            "direction",
            "action",
            "diagnostic",
            "products",
        ):
            batch.storage["bsr_" + name] = getattr(self, name)
        world = batch.worlds[0]
        plan = world.preparation.get(
            "material-plan",
            (world.input_key, world.material_revision, soft),
            lambda: material_plan(local, soft),
            reuse=lambda: local._run("tables"),
        )
        self.arrays = {}

        def array(name, value=None, *, shape=None, dtype=gpu.float32):
            tensor = (
                (
                    value
                    if isinstance(value, gpu.Tensor)
                    else gpu.tensor(value, device="cuda")
                )
                if value is not None
                else gpu.empty(shape, dtype=dtype, device="cuda")
            )
            self.arrays[name] = tensor
            return tensor

        for name, value in plan.items():
            if name not in ("records", "static_capacity"):
                array(name, value)
        records = [
            array(f"record{k}", value) for k, value in enumerate(plan["records"])
        ]
        self.nt = nt = sum(len(r) for r in records)
        self.tasks = len(plan["pairs"])
        # An all-to-all bound is finite and covers every legal current contact.
        # The tighter contact bound counts up to eight generalized corner nodes.
        capacity = min(
            nodes * nodes,
            len(plan["material_cols"]) + 64 * self.cap + (2 * self.bodies) ** 2,
        )
        if capacity < nodes * nodes:
            static = plan["static_capacity"]
            required = (
                static
                + 128 * self.cap
                + 2 * self.bodies * (1 << (max(8, 2 * self.bodies) - 1).bit_length())
            )
            capacity = min(nodes * nodes, 1 << (required - 1).bit_length())
        self.capacity = capacity
        words = (nodes + 31) // 32
        for name, shape in {
            "bits": (nodes, words),
            "degrees": (nodes,),
            "rowptr": (4 * nodes + 1,),
            "metadata": (capacity, 2),
            "destinations": (self.tasks, 6),
            "active": (soft + 1,),
            "contact_sources": (8 * self.cap,),
            "reserve": (4 * self.geometry_n,),
            "contact_ends": (self.geometry_n,),
        }.items():
            array(name, shape=shape, dtype=gpu.int32)
        self.arrays["columns"] = self.arrays["metadata"][:, 0]
        self.arrays["refs"] = self.arrays["metadata"][:, 1]
        integers = local.values["AllI"][0]
        slots = batch.contact_slots.tensors
        for name, tensor in {
            "contact_offsets": integers[local.layout[Field.contact_offsets] :][
                : self.geometry_n + 1
            ],
            "corner_births": integers[local.layout[Field.contact_inc] :][
                : 4 * self.cap
            ],
            "cursor": batch.storage["cursor"].view(-1),
            "corner_work": slots["order_work"].view(-1),
            "old_offsets": slots["order_offsets"].view(-1)[: 2 * self.geometry_n],
        }.items():
            self.arrays[name] = tensor
        from vertex_lab.assembly.preparation import operation

        for mode in ("bits", "degrees"):
            operation("support", mode)(
                self.arrays["material_rows"],
                self.arrays["material_cols"],
                self.arrays["bits"],
                self.arrays["degrees"],
            )
        self.contact_pool = 1 << ((8 * self.cap).bit_length() - 1)
        self.row_pool = (
            capacity if capacity == nodes * nodes else 1 << (capacity.bit_length() - 1)
        )
        reserve = self.contact_pool // (2 * self.geometry_n) if self.geometry_n else 0
        reserve = 1 << (reserve.bit_length() - 1) if reserve >= 8 else 0
        for name, pool, unit, occupied in (
            ("arena", self.contact_pool, 8, self.geometry_n * reserve),
            ("bsr_arena", self.row_pool, min(8, self.row_pool), 0),
        ):
            tree = array(
                name,
                shape=(
                    2
                    if name == "bsr_arena" and capacity == nodes * nodes
                    else 2 * pool // unit,
                ),
                dtype=gpu.int8,
            )
            operation("arena")(tree, pool, unit, occupied)
        local.values.update(
            ContactSources=self.arrays["contact_sources"].view(1, -1),
            ContactEnds=self.arrays["contact_ends"].view(1, -1),
        )
        operation("intervals")(
            self.arrays["contact_offsets"],
            self.arrays["contact_ends"],
            self.arrays["reserve"],
            self.arrays["rowptr"],
            reserve,
            int(capacity == nodes * nodes),
        )
        coefficient_count = 6 * capacity + (
            (9 * (self.tasks + nodes * (nodes - soft)) + 1) & ~1
        )
        if coefficient_count > (1 << 29):
            raise ValueError(
                "BSR coefficient addresses exceed the encoded reference range"
            )
        for name, shape in {
            "coefficients": (coefficient_count,),
            "inverse": (n, 6),
            "rhs": (n,),
            "factors": (32, nt),
            "forces": (12, nt),
            "exchange": (n,),
            "output": (n,),
            "history_out": (n,),
            "residual_out": (n,),
            "reductions": (5,),
        }.items():
            array(name, shape=shape)
        self.arrays["contact_inputs"] = batch.contact_slots.inputs[0]
        self.arrays["error"] = self.diagnostic.reshape(-1)[:1]
        device = gpu.device_properties(self.residual.device)
        full = soft // 96
        remaining = n - full * 288
        first_mixed = min(remaining, 288 - 3 * (soft % 2))
        self.blocks = full + (
            1 + (remaining - first_mixed + 287) // 288 if remaining else 0
        )
        maximum = max(
            288 if full else 0, first_mixed, min(288, remaining - first_mixed)
        )
        partition_step = 0.0
        if self.blocks < device.multi_processor_count <= soft + self.bodies:
            step = (soft + self.bodies) / device.multi_processor_count
            units = [int(k * step) for k in range(device.multi_processor_count)] + [
                soft + self.bodies
            ]
            proposal = [min(unit, soft) * 3 + max(unit - soft, 0) * 6 for unit in units]
            extent = max(last - first for first, last in zip(proposal, proposal[1:]))
            if extent <= 288:
                self.blocks = device.multi_processor_count
                maximum = extent
                partition_step = step
        array("bounds", shape=(self.blocks + 1,), dtype=gpu.int32)
        self.shared = 4 * (maximum + 5 * (288 // 32) + 5)
        base_shared = self.shared
        self.cache_blocks = min(2048, (maximum // 3) * nodes)
        self.shared += 40 * self.cache_blocks
        array("work", shape=(2 * self.blocks * 5,))
        array("unit_start", shape=(n,), dtype=gpu.int32)
        array("unit_size", shape=(n,), dtype=gpu.int32)
        operation("work_plan")(
            self.arrays["bounds"],
            self.arrays["unit_start"],
            self.arrays["unit_size"],
            soft,
            first_mixed,
            partition_step,
        )
        array("unused", np.array([self.cache_blocks], np.int32))
        native_names = [
            "Q32",
            "GeometryScale",
            "MaterialScale",
            None,
            "Geo0",
            "Geo0Tail",
            "Mat0",
            "Mat0Tail",
            "Prior0",
            None,
            "Geo1",
            "Mat1",
            "Mat1Tail",
            "Prior1",
        ]
        native_ptrs = [
            (
                records[0] if i == 3 else records[1] if i == 9 else local.values[name]
            ).data_ptr()
            for i, name in enumerate(native_names)
        ]
        array("native_args", np.array(native_ptrs, np.uint64))
        s = self.spec = Assembly()
        names = dict(
            q="AllQ",
            prior0="Prior0",
            prior1="Prior1",
            F="AllF",
            I="AllI",
            ids="SlotIds",
            weights="SlotWeights",
            response="ContactResponse",
            data="ContactData",
            pose="BodyPose",
            plane_state="PlaneState",
            plane_active="PlaneActive",
            plane_depth="PlaneDepth",
            plane_table="PlaneTable",
            body_mass="BodyMassMatrix",
            body_mode="BodyMode",
            body_plane="BodyPlaneTangent",
            joint_ids="JointIds",
            joint_jac="JointJacobian",
            joint_weight="JointWeight",
            body_inverse="BodyInverse",
            body_ranges="BodyRanges",
            joint_offsets="JointOffsets",
            joint_entries="JointEntries",
            body_partial="BodyPartial",
            joint_partial="JointPartial",
        )
        for field, name in names.items():
            if name in local.values:
                setattr(s, field, local.values[name].data_ptr())
        fields = dict(
            elements="elements",
            offsets="offsets",
            inc="inc",
            native_args="native_args",
            resident_offsets="active",
            resident_elements="factors",
            resident_inc="forces",
            contact_inputs="contact_inputs",
            contact_sources="contact_sources",
            contact_ends="contact_ends",
            block_targets="rowptr",
            block_sources="refs",
        )
        for field, name in fields.items():
            setattr(s, field, self.arrays[name].data_ptr())
        I = batch.worlds[0].header
        s.coff = self.arrays["contact_offsets"].data_ptr()
        s.cinc = self.arrays["corner_births"].data_ptr()
        slots = batch.contact_slots.tensors
        s.slot_rows = slots["rows"].data_ptr()
        for field, value in dict(
            membrane_elements=len(records[0]),
            native_nf=self.nf,
            native_ni=self.ni,
            joints=len(batch.worlds[0].model.joints),
            soft=soft,
            cap=self.cap,
            body_offset=int(I[Field.vertex_body]),
            mass_offset=int(I[Field.particle_mass]),
            inertia_offset=int(I[Field.inertia]),
            old_offset=int(I[Field.old_q]),
            area_offset=int(I[Field.contact_area])
            if I[Field.contact_area_enabled]
            else 0,
            planes=local.values["PlaneState"].shape[0],
            geometry_n=self.geometry_n,
        ).items():
            setattr(s, field, value)
        s.dt = float(np.float32(batch.worlds[0].initial_dt))
        s.length_scale = float(np.float32(batch.worlds[0].model.units_per_meter))
        suffix = "_analytic" if batch.worlds[0].model.analytic_collision else ""
        self.assembly = ctypes.CDLL(
            str(artifact_directory() / f"live_assemble{suffix}.so")
        )
        self.assembly.live_contact_refresh.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        index = self.contact_index = ContactIndex()
        sources = dict(
            keys=slots["keys"],
            rows=slots["rows"],
            counts=batch.storage["count"],
            control=slots["control"],
            seen=slots["seen"],
            corner_counts=batch.storage["degrees"],
            free=slots["free"],
            free_count=slots["free_count"],
            previous=slots["previous"],
            rank=slots["order_rank"],
            plane_counts=batch.nonlocal_step.complete.plane.counts,
        )
        for name in (
            "cursor",
            "corner_work",
            "old_offsets",
            "bits",
            "degrees",
            "material_rows",
            "material_cols",
            "reserve",
            "arena",
        ):
            sources[name] = self.arrays[name]
        for name, tensor in sources.items():
            setattr(index, name, tensor.data_ptr())
        index.nodes, index.words, index.pool = nodes, words, self.contact_pool
        self.assembly.live_assemble.argtypes = (
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            + [ctypes.c_void_p] * 14
            + [ctypes.c_int] * 2
            + [ctypes.c_void_p] * 6
        )
        self.solver = ctypes.CDLL(str(artifact_directory() / "pcg.so"))
        self.solver.launch.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.solver.resources.argtypes = [ctypes.c_int, ctypes.c_void_p]
        resources = np.zeros(4, np.int32)
        while True:
            code = self.solver.resources(self.shared, resources.ctypes.data)
            if code and self.cache_blocks == 0:
                raise ValueError(f"Live BSR resource query failed: {code}")
            if not code and resources[3] * device.multi_processor_count >= self.blocks:
                break
            if self.cache_blocks == 0:
                raise ValueError(
                    f"Live BSR cooperative occupancy insufficient: {resources.tolist()}"
                )
            self.cache_blocks //= 2
            self.shared = base_shared + 40 * self.cache_blocks
        self.arrays["unused"].fill_(self.cache_blocks)
        self.resources = resources.tolist()
        a = self.arrays
        inputs = [
            a[k]
            for k in (
                "rowptr",
                "columns",
                "coefficients",
                "bounds",
                "refs",
                "unused",
                "unused",
                "unused",
                "inverse",
                "unit_start",
                "unit_size",
                "rhs",
            )
        ] + [self.history]
        outputs = [
            a[k]
            for k in (
                "exchange",
                "work",
                "reductions",
                "output",
                "history_out",
                "residual_out",
            )
        ]
        self.solve_args = [ctypes.c_void_p(t.data_ptr()) for t in inputs + outputs] + [
            ctypes.c_int(n),
            ctypes.c_int(self.inner - int(self.residual_forwarding)),
        ]
        self.solve_args += [
            ctypes.c_void_p(t.data_ptr())
            for t in (self.displacement, self.soft_result, self.history, self.residual)
        ] + [ctypes.c_int(soft)]
        self.solve_args.append(ctypes.c_void_p(a["error"].data_ptr()))
        self.argv = (ctypes.c_void_p * len(self.solve_args))(
            *[ctypes.addressof(x) for x in self.solve_args]
        )
        self.assembly_args = (
            [ctypes.addressof(s), nt, self.tasks]
            + [
                a[k].data_ptr()
                for k in (
                    "pairs",
                    "contributions",
                    "sources",
                    "material_rows",
                    "material_cols",
                    "bits",
                    "degrees",
                    "rowptr",
                    "columns",
                    "refs",
                    "destinations",
                    "coefficients",
                    "inverse",
                    "rhs",
                )
            ]
            + [
                nodes,
                self.row_pool,
                self.residual.data_ptr(),
                a["error"].data_ptr(),
                slots["control"].data_ptr(),
                a["bsr_arena"].data_ptr(),
                batch.storage["count"].data_ptr(),
            ]
        )
        batch.contact_slots.kernels["retire"] = self.retire_contacts
        batch.storage.update(
            {"live_bsr_" + k: v for k, v in a.items() if k != "contact_inputs"}
        )

    def current_contact_sources(self):
        """Diagnostic host view; never called during GPU execution/capture."""
        return self.arrays["contact_sources"]

    def retire_contacts(self):
        code = self.assembly.live_contact_refresh(
            ctypes.addressof(self.spec),
            ctypes.addressof(self.contact_index),
            4,
            gpu.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"Contact retirement failed: {code}")

    def refresh_contacts(self):
        for stage, name in enumerate(
            ("support_reset", "support_counts", "support_emit", "support_order")
        ):
            with gpu.trace("stage/contact_refresh/" + name):
                code = self.assembly.live_contact_refresh(
                    ctypes.addressof(self.spec),
                    ctypes.addressof(self.contact_index),
                    stage,
                    gpu.current_stream().cuda_stream,
                )
                if code:
                    raise RuntimeError(f"Contact support publication failed: {code}")

    def initialize(self, *args):
        self.diagnostic.zero_()
        if not self.residual_forwarding:
            self.history.zero_()
        local = self.local
        if not local.contact_response_ready:
            local._run("contact_response")
            if hasattr(local, "contact_area"):
                local.contact_area.apply()
        local.contact_response_ready = False
        if self.body_owner is not None:
            self.body_owner.initialize()
        code = self.assembly.live_assemble(
            *self.assembly_args, gpu.current_stream().cuda_stream
        )
        if code:
            raise RuntimeError(f"Live BSR assembly launch failed: {code}")

    def solve(self):
        code = self.solver.launch(
            self.argv, self.blocks, self.shared, gpu.current_stream().cuda_stream
        )
        if code:
            raise RuntimeError(f"Live BSR solve launch failed: {code}")

    def begin_frame(self):
        self.history.zero_()

    def normalized_history(self):
        history = self.history.numpy()
        norm = np.linalg.norm(history, axis=(0, 1))
        return history / np.where(norm > 0, norm, 1)

    def __call__(self, *args):
        if self.material_revisions != tuple(
            w.material_revision for w in self.pcg_group
        ):
            raise RuntimeError("Reinstall PCG after material changes")
        with gpu.trace("stage/bsr/assembly"):
            self.initialize(*args)
        with gpu.trace("stage/pcg/solve"):
            self.solve()


def prepare_local_pcg(simulation, inner=5, *, residual_forwarding=False):
    """Build the sole BSR solver; validation belongs to its public installer."""
    if inner < 1:
        raise ValueError("inner must be positive")
    if any(len(w.model.data["tet_indices"]) for w in simulation.worlds):
        raise ValueError("PCG does not yet assemble tetrahedral materials")
    # BSR consumes contiguous world-owned arrays through the existing batching API.
    simulation.group_size = 1
    simulation._group()
    for (group, _, stages), batch in zip(simulation.groups, simulation.runtime_batches):
        local = batch.compact_local
        if group[0].model.bodies:
            from vertex_lab.model.body_runtime import RigidBodies

            batch.rigid_bodies = local.body_owner = RigidBodies(batch)
        # Existing nonlocal owners keep the same local object and buffers.
        local.pcg = PCG(batch, inner, residual_forwarding=residual_forwarding)
        assert stages["local"] is local
    return simulation
