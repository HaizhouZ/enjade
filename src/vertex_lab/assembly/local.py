# ruff: noqa: E741
"""Runtime assembly ownership, material/contact inputs and direct plane state."""

import hashlib
import time

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import argument_names
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.assembly.preparation import build_compact_static_plan
from vertex_lab.common.launch import bind
from vertex_lab.common.packing import reorder_model


class PlaneStore:
    def __init__(self, batch):
        w = batch.worlds[0]
        self.batch = batch
        self.planes = len(w.model.planes)
        self.layout = tuple(map(int, w.header))
        self.i = batch.args[0].view(batch.size, w.ni)
        self.f = batch.args[1].view(batch.size, w.nf)
        self.q = batch.args[2].view(batch.size, w.n, 3)
        self.status = batch.storage["count"]
        shapes = {
            "plane_state": (self.planes, w.n, 8 if w.model.analytic_collision else 4),
            "plane_active": (self.planes, w.n),
            "plane_depth": (self.planes, w.n),
            "plane_old_normals": (self.planes, 3),
        }
        for key, shape in shapes.items():
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    setattr(
                        world,
                        key,
                        gpu.zeros(
                            shape,
                            device="cuda",
                            dtype=gpu.int32 if key == "plane_active" else gpu.float32,
                        ),
                    )
                values.append(getattr(world, key))
            axis = -1 if key != "plane_old_normals" else 0
            combined = gpu.stack(values, dim=axis)
            batch.storage[key] = combined
            for index, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined.select(combined.ndim - 1 if axis == -1 else 0, index),
                )
            setattr(self, key, combined)
        self.table = gpu.empty((batch.size, self.planes, 22), device="cuda")
        self.counts = gpu.zeros((batch.size,), dtype=gpu.int32, device="cuda")
        for index, world in enumerate(batch.worlds):
            world.plane_table = self.table[index]
            world.direct_contacts = True
        batch.storage.update(plane_table=self.table, plane_counts=self.counts)
        self.prepare_table = load_kernel("assembly.plane_store.plane_table_program")
        self.publish = load_kernel("assembly.plane_store.plane_count_program")

    def bind(self, local):
        local.values.update(
            PlaneState=self.plane_state,
            PlaneActive=self.plane_active,
            PlaneDepth=self.plane_depth,
            PlaneTable=self.table,
        )

    @property
    def bytes(self):
        return sum(
            (
                t.numel() * t.element_size()
                for t in (
                    self.plane_state,
                    self.plane_active,
                    self.plane_depth,
                    self.plane_old_normals,
                    self.table,
                    self.counts,
                )
            )
        )


class CompactLocal:
    def __init__(self, group, args, status, *, plane_store=None, contact_slots=None):
        started = time.perf_counter()
        self.worlds = len(group)
        w = group[0]
        self.n, self.ni, self.nf, self.cap = (w.n, w.ni, w.nf, w.cap)
        self.layout = tuple(map(int, w.header))
        payloads = []
        for world in group:
            model, _, _ = reorder_model(world.model, world.vertex_order)
            payload = dict(model.data, reference=model.rest)
            payloads.append(payload)
        self.plan = w.preparation.get(
            "compact-plan",
            (
                tuple(x.input_key for x in group),
                tuple(x.material_revision for x in group),
            ),
            lambda: build_compact_static_plan(
                payloads, args[0].view(len(group), -1), args[1].view(len(group), -1)
            ),
        )
        self.material_revisions = tuple((x.material_revision for x in group))
        self.values = dict(
            zip(
                ("AllI", "AllF", "AllQ", "AllD", "Factors", "AllLam", "AllKs"),
                (x.view(self.worlds, -1) for x in args),
            )
        )
        self.values["Status"] = status
        self.contact_slots = contact_slots
        self.contact_response_ready = False
        if contact_slots is not None:
            contact_slots.bind(self)
        if plane_store is not None:
            plane_store.bind(self)
        self.kernels, self.hashes = ({}, {})
        reps = {f"GRep{k}": x for k, x in enumerate(self.plan["greps"])}
        reps.update({f"MRep{k}": x for k, x in enumerate(self.plan["mreps"])})
        dtype = self.plan["metadata"]["id_dtype"]
        reps["BendGeoIds"] = self.plan["gi"][1]
        spec = self.plan["spec"]
        W, N, C = self.worlds, self.n, self.cap
        geometry_counts = tuple(len(x) for x in self.plan["greps"])
        material_counts = tuple(len(x) for x in self.plan["mreps"])
        element_counts = spec.nt, spec.ne, spec.nz
        self.values["MaterialCounts"] = gpu.tensor(
            [geometry_counts, material_counts, (spec.nt, spec.ne, spec.nz)],
            dtype=gpu.int32,
        )
        self.values["GeometryScale"] = self.plan["geometry_scale"]
        self.values["MaterialScale"] = self.plan["material_scale"]

        def allocate(name, shape, dtype="float32"):
            if name not in self.values:
                self.values[name] = gpu.zeros(
                    tuple(
                        int(x)
                        if name in ("Q32", "PlaneState", "PlaneActive", "PlaneDepth")
                        else max(1, int(x))
                        for x in shape
                    ),
                    device="cuda",
                    dtype=getattr(gpu, dtype),
                )

        allocate("BodyPose", (1, 1, 7))
        self.values["BodyPrior"] = self.values["BodyPose"]
        allocate("BodyPlaneTangent", (1, 1, 6))
        allocate("PatchVertices", (1, 1, 1, 1), "int32")
        allocate("PatchCounts", (1, 1, 1), "int32")
        allocate("Q32", (N, W, 4))
        allocate("Error", (1,), "int32")
        for kind in range(3):
            ng, nm, ne = (
                geometry_counts[kind],
                material_counts[kind],
                element_counts[kind],
            )
            allocate(f"Geo{kind}", (ng, W, (4, 2, 8)[kind]))
            allocate(f"Mat{kind}", (nm, W, 2 if kind == 1 else 4))
            allocate(
                f"Mat{kind}Tail",
                (nm, W, 1 if kind == 1 else 2),
                "uint32" if kind == 1 else "float32",
            )
            allocate(f"GRep{kind}", (ng,), "int32")
            allocate(f"MRep{kind}", (nm,), "int32")
            allocate(f"Prior{kind}", (ne, W, 2 if kind == 1 else 4))
            if kind != 1:
                allocate(f"Geo{kind}Tail", (ng, W))
        allocate("Prior2Tail", (spec.nz, W, 2))
        allocate("BendGeoIds", (spec.ne,), self.plan["metadata"]["id_dtype"])
        for name, data in reps.items():
            if data.numel():
                if name != "BendGeoIds":
                    self.values[name].copy_(data)
                else:
                    load_kernel("common.storage_kernels.cast_program", "int32", dtype)(
                        data, self.values[name]
                    )
        planes = plane_store.planes if plane_store is not None else 0
        self.values.update(plane_count=planes)
        if plane_store is None:
            allocate(
                "PlaneState",
                (1, N, 8 if w.model.analytic_collision else 4, W),
                "float32",
            )
            allocate("PlaneActive", (1, N, W), "int32")
            allocate("PlaneDepth", (1, N, W), "float32")
            allocate("PlaneTable", (W, 1, 22), "float32")
        self._register(
            "tables", load_kernel("model.material_tables.material_tables_program")
        )
        self._register(
            "prior",
            load_kernel(
                "model.material_tables.material_prior_program",
                self.plan["metadata"]["id_dtype"],
            ),
        )

        self._register(
            "contact_response",
            bind(
                load_kernel(
                    "contact.contact_slots.slot_response_program",
                    128,
                    w.model.analytic_collision,
                ),
                scalars=(max(max(1, (N + 127) // 128), min((C + 127) // 128, 128)),),
            ),
        )
        self.setup_seconds = time.perf_counter() - started

    def _register(self, name, kernel):
        self.kernels[name] = (kernel, argument_names(kernel))
        self.hashes[name] = hashlib.sha256(
            kernel.get_kernel_source().encode()
        ).hexdigest()

    def _run(self, name):
        kernel, names = self.kernels[name]
        kernel(*(self.values[key] for key in names))

    def prepare(self, *args):
        self.values["Error"].zero_()
        self._run("tables")
        self._run("prior")

    def __call__(self, *args):
        return self.pcg()

    @property
    def bytes(self):
        return sum(
            (
                x.numel() * x.element_size()
                for k, x in self.values.items()
                if isinstance(x, gpu.Tensor)
                and k
                not in (
                    "AllI",
                    "AllF",
                    "AllQ",
                    "AllD",
                    "Factors",
                    "AllLam",
                    "AllKs",
                    "Status",
                )
            )
        )
