# ruff: noqa: E741
"""Runtime assembly ownership, material/contact inputs and direct plane state."""

import torch
from vertex_lab.aot.kernel_api import make_plane_table, make_plane_count
import hashlib
import time
import numpy as np
from vertex_lab.assembly.plan import build_compact_static_plan
from vertex_lab.aot.kernel_api import make_material_tables, make_material_prior
from vertex_lab.aot.kernel_api import make_slot_response
from vertex_lab.aot.kernel_api import make_generic_local
from vertex_lab.common.vertex_ordering import reorder_model
from vertex_lab.aot.dispatch import argument_names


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
                        torch.zeros(
                            shape,
                            device="cuda",
                            dtype=torch.int32
                            if key == "plane_active"
                            else torch.float32,
                        ),
                    )
                values.append(getattr(world, key))
            axis = -1 if key != "plane_old_normals" else 0
            combined = torch.stack(values, dim=axis)
            batch.storage[key] = combined
            for index, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined.select(combined.ndim - 1 if axis == -1 else 0, index),
                )
            setattr(self, key, combined)
        self.table = torch.empty((batch.size, self.planes, 22), device="cuda")
        self.counts = torch.zeros((batch.size,), dtype=torch.int32, device="cuda")
        for index, world in enumerate(batch.worlds):
            world.plane_table = self.table[index]
            world.direct_contacts = True
        batch.storage.update(plane_table=self.table, plane_counts=self.counts)
        self.prepare_table = make_plane_table()
        self.publish = make_plane_count()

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
            if world.nc == 1:
                payload["particle_colors"] = np.zeros(world.n, dtype=np.int32)
            payloads.append(payload)
        self.plan = build_compact_static_plan(payloads)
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
        self.kernels, self.bindings, self.hashes = ({}, {}, {})
        reps = {f"GRep{k}": x for k, x in enumerate(self.plan["greps"])}
        reps.update({f"MRep{k}": x for k, x in enumerate(self.plan["mreps"])})
        reps["BendGeoIds"] = self.plan["gi"][1].astype(
            self.plan["metadata"]["id_dtype"]
        )
        spec = self.plan["spec"]
        W, N, C = (self.worlds, self.n, self.cap)
        geometry_counts = tuple((len(x) for x in self.plan["greps"]))
        material_counts = tuple((len(x) for x in self.plan["mreps"]))
        element_counts = (spec.nt, spec.ne, spec.nz)
        self.values["MaterialCounts"] = torch.tensor(
            [geometry_counts, material_counts, element_counts],
            dtype=torch.int32,
            device="cuda",
        )
        self.values["GeometryScale"] = torch.tensor(
            spec.scales, dtype=torch.float32, device="cuda"
        )
        scales = np.ones((3, 6), dtype=np.float32)
        for kind, values in enumerate(self.plan["mat_scales"]):
            scales[kind, : len(values)] = values
        self.values["MaterialScale"] = torch.as_tensor(scales, device="cuda")

        def allocate(name, shape, dtype="float32"):
            if name not in self.values:
                self.values[name] = torch.zeros(
                    tuple((max(1, int(x)) for x in shape)),
                    device="cuda",
                    dtype=getattr(torch, dtype),
                )

        for name in (
            "PcgInv",
            "PcgResidual",
            "PcgDirection",
            "PcgAction",
            "PcgDisplacement",
            "PcgProducts",
            "RFHistory",
            "RFImage",
            "RFSeed",
        ):
            allocate(name, (1, 1, 1))
        allocate("InitMaterial", (1, 1, 1, 1))
        allocate("BodyPose", (1, 1, 1))
        self.values["BodyPrior"] = self.values["BodyPose"]
        allocate("BodyPlaneTangent", (1, 1, 6))
        allocate("RFScalars", (1, 1), "float64")
        allocate("PcgDiagnostic", (1, 1), "int32")
        allocate("PatchVertices", (1, 1, 1, 1), "int32")
        allocate("PatchCounts", (1, 1, 1), "int32")
        allocate("Q32", (N, W, 4))
        allocate("Error", (1,), "int32")
        allocate("ContactH", (1, N, 6, W), "float32")
        allocate("ContactPrevious", (1, C * 4, 2, W), "float32")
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
            if data.size:
                self.values[name].copy_(torch.as_tensor(data, device="cuda"))
        planes = plane_store.planes if plane_store is not None else 0
        self.values.update(plane_count=planes, product_offset=0)
        if plane_store is None:
            allocate(
                "PlaneState",
                (1, N, 8 if w.model.analytic_collision else 4, W),
                "float32",
            )
            allocate("PlaneActive", (1, N, W), "int32")
            allocate("PlaneDepth", (1, N, W), "float32")
            allocate("PlaneTable", (W, 1, 22), "float32")
        config = dict(
            n=N,
            worlds=W,
            ni=self.ni,
            nf=self.nf,
            cap=C,
            layout=self.layout,
            geo_counts=geometry_counts,
            mat_counts=material_counts,
            element_counts=element_counts,
            geometry_scales=spec.scales,
            material_scales=self.plan["mat_scales"],
            id_dtype=self.plan["metadata"]["id_dtype"],
            colors=w.nc,
            planes=planes,
        )
        self._register(
            "tables",
            make_material_tables(
                worlds=W,
                nf=self.nf,
                layout=self.layout,
                geo_counts=geometry_counts,
                mat_counts=material_counts,
                geometry_scales=spec.scales,
                material_scales=self.plan["mat_scales"],
            ),
        )
        self._register(
            "prior",
            make_material_prior(
                n=N,
                worlds=W,
                ni=self.ni,
                nf=self.nf,
                layout=self.layout,
                geo_counts=geometry_counts,
                element_counts=element_counts,
                geometry_scales=spec.scales,
                id_dtype=self.plan["metadata"]["id_dtype"],
            ),
        )
        from vertex_lab.aot.kernel_api import make_compact_apply

        apply_kernel = make_compact_apply(
            self.worlds, self.n, self.ni, self.nf, self.layout
        )
        self.kernels["apply"] = (
            apply_kernel,
            (
                "AllI",
                "AllF",
                "AllQ",
                "AllD",
                "Factors",
                "Q32",
                "Error",
                "Status",
                "color",
            ),
        )
        self.hashes["apply"] = hashlib.sha256(
            apply_kernel.get_kernel_source().encode()
        ).hexdigest()
        self.kernels["prediction_apply"] = self.kernels["apply"]
        self.hashes["prediction_apply"] = self.hashes["apply"]
        from vertex_lab.aot.kernel_api import make_indexed_apply

        max_color = max(
            (int(np.bincount(payload["particle_colors"]).max()) for payload in payloads)
        )
        prescribed = [
            np.flatnonzero((a["particle_flags"] & 1 == 0) | (a["particle_mass"] == 0))
            for a in payloads
        ]
        max_prescribed = max(1, max(map(len, prescribed)))
        allocate("PrescribedIds", (W, max_prescribed), "int32")
        self.values["PrescribedCounts"] = torch.tensor(
            list(map(len, prescribed)), dtype=torch.int32, device="cuda"
        )
        for index, ids in enumerate(prescribed):
            self.values["PrescribedIds"][index, : len(ids)].copy_(
                torch.as_tensor(ids, dtype=torch.int32, device="cuda")
            )
        apply_kernel = make_indexed_apply(
            self.worlds,
            self.n,
            self.ni,
            self.nf,
            self.layout,
            max_color,
            max_prescribed,
            contiguous=w.vertex_order == "color_spatial",
        )
        self.kernels["apply"] = (
            apply_kernel,
            self.kernels["apply"][1][:-1]
            + ("PrescribedIds", "PrescribedCounts", "color"),
        )
        self.hashes["apply"] = hashlib.sha256(
            apply_kernel.get_kernel_source().encode()
        ).hexdigest()
        self._register(
            "contact_response",
            make_slot_response(
                n=N,
                worlds=W,
                ni=self.ni,
                cap=C,
                colors=w.nc,
                bodies=len(w.model.bodies),
                analytic=w.model.analytic_collision,
            ),
        )
        self.local_names = []
        self.active_blocks = {}
        for grouping in self.plan["groups"]:
            name = f"generic_{grouping.material_kinds}"
            cfg = config | dict(
                blocks=grouping.blocks,
                steps=grouping.steps,
                sentinel=self.plan["metadata"]["sentinel"],
                material_kinds=grouping.material_kinds,
            )
            self._register(name, make_generic_local(**cfg))
            self.bindings[name] = {
                k: torch.as_tensor(v, device="cuda") for k, v in grouping.arrays.items()
            }
            self.local_names.append(name)
            self.active_blocks[name] = grouping.active_blocks
        self.local_names.sort(key=lambda name: name != "generic_4")
        self.fork = torch.cuda.Event()
        self.streams = {name: torch.cuda.Stream() for name in self.local_names}
        self.done = {name: torch.cuda.Event() for name in self.local_names}
        self.setup_seconds = time.perf_counter() - started

    def _register(self, name, kernel):
        self.kernels[name] = (kernel, argument_names(kernel))
        self.hashes[name] = hashlib.sha256(
            kernel.get_kernel_source().encode()
        ).hexdigest()

    def _run(self, name, color=0):
        prerequisite = getattr(self, "init_prerequisites", {}).get(name)
        if prerequisite is not None:
            self._run(prerequisite, color)
        kernel, names = self.kernels[name]
        values = self.values | self.bindings.get(name, {})
        kernel(
            *(
                color
                if key == "color"
                else self.active_blocks[name][color]
                if key == "active_blocks"
                else values[key]
                for key in names
            )
        )

    def prepare(self, *args):
        self.values["Error"].zero_()
        self._run("tables")
        self._run("prior")

    def refresh(self, *args):
        pass

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        if hasattr(self, "pcg"):
            return self.pcg(i, f, q, d, factors, lam, ks, color)
        return self._assemble(i, f, q, d, factors, lam, ks, color)

    def _assemble(self, i, f, q, d, factors, lam, ks, color):
        if not self.contact_response_ready:
            self._run("contact_response", color)
            if hasattr(self, "contact_area"):
                self.contact_area.apply()
        self.contact_response_ready = False
        self._dispatch_local(color)

    def _dispatch_local(self, color, suffix=""):
        # A single producer has no parallel sibling: keep its dependencies on
        # the caller stream instead of materializing redundant graph events.
        if len(self.local_names) <= 1:
            for name in self.local_names:
                self._run(name + suffix, color)
            return
        main = torch.cuda.current_stream()
        self.fork.record(main)
        for name in self.local_names:
            stream = self.streams[name]
            stream.wait_event(self.fork)
            with torch.cuda.stream(stream):
                self._run(name + suffix, color)
                self.done[name].record(stream)
        for event in self.done.values():
            main.wait_event(event)

    def apply(self, *args):
        self._run("apply", args[-1])

    def prediction_apply(self, *args):
        self._run("prediction_apply", -1)

    @property
    def bytes(self):
        return sum(
            (
                x.numel() * x.element_size()
                for k, x in self.values.items()
                if k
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
        ) + sum(
            (
                x.numel() * x.element_size()
                for b in self.bindings.values()
                for x in b.values()
            )
        )
