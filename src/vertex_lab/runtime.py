# ruff: noqa: E741
"""Continuous deformable simulation. Numerical device work is TileLang.

Torch owns storage/transfers and stream submission only. No Newton/Warp runtime.
"""

from collections import defaultdict
import copy
import time
import numpy as np
import torch
from .packing import pack, FLOAT
from .model import Model
from .tile_worlds import make_world_stage
from .tile_runtime import make_state, make_detect, make_contacts, make_health
from .spatial import build_tree
from .tile_spatial import make_refit, make_query
from .tile_history import make_history_index
from .runtime_batch import RuntimeBatch, layout


def device(x, dtype=None):
    return torch.as_tensor(np.array(x), dtype=dtype, device="cuda")


class World:
    def __init__(
        self,
        model: Model,
        positions=None,
        velocities=None,
        dt=1 / 240,
        gravity=(0, 0, -9.81),
        sparse_apply=False,
        compact_assembly=False,
        vertex_order="original",
    ):
        self.sparse_apply = bool(sparse_apply)
        self.material_revision = 0
        self.model = model.clone()
        self.model.validate()
        from .vertex_ordering import reorder_model

        self.vertex_order = vertex_order
        model, self.storage_order, self.public_order = reorder_model(
            model, vertex_order
        )
        self.n = len(model.rest)
        self.nc = int(model.data["particle_colors"].max()) + 1
        self.cap = model.contact.capacity
        self.blocks = max(
            1,
            (np.bincount(model.data["particle_colors"]).max() + 39) // 40,
            (self.n + 319) // 320,
        )
        q_public = np.array(
            self.model.rest if positions is None else positions, dtype=np.float32
        )
        v_public = (
            np.zeros_like(q_public)
            if velocities is None
            else np.array(velocities, dtype=np.float32)
        )
        if (
            q_public.shape != (self.n, 3)
            or v_public.shape != q_public.shape
            or not np.isfinite(q_public).all()
            or not np.isfinite(v_public).all()
        ):
            raise ValueError("Invalid initial state")
        q = q_public[self.storage_order].copy()
        vel = v_public[self.storage_order].copy()
        a = copy.deepcopy(model.data)
        a.update(
            reference=q.copy(),
            old_q=q.copy(),
            inertia=q.copy(),
            dt=np.float32(dt),
            dat_eps=np.float32(model.contact.dat_epsilon),
            dat_gamma=np.float32(model.contact.dat_gamma),
            dat_candidates=np.zeros((self.cap, 5), np.int32),
            contact_ids=np.zeros((self.cap, 4), np.int32),
            contact_weights=np.zeros((self.cap, 4), np.float32),
            contact_normals=np.zeros((self.cap, 3), np.float32),
            contact_params=np.zeros((self.cap, 7), np.float32),
            contact_slip_offset=np.zeros((self.cap, 3), np.float32),
        )
        ints, floats = pack(a, tet_state=compact_assembly)
        ints[2:4] = 0
        self.header = ints[:64].copy()
        self.ni, self.nf = len(ints), len(floats)
        self.args = [
            device(ints),
            device(floats),
            device(q),
            torch.zeros((self.n, 3), device="cuda"),
            torch.ones(self.n, device="cuda"),
            torch.zeros((self.cap, 3), device="cuda"),
            torch.zeros(self.cap, device="cuda"),
        ]
        self.velocity = device(vel)
        self.force = torch.zeros_like(self.velocity)
        self.target = device(q)
        self.gravity = device(gravity, dtype=torch.float32)
        self.rest = device(model.rest)
        self.planes = device(
            model.planes if len(model.planes) else np.zeros((1, 4), np.float32)
        )
        c = model.contact
        self.settings = device(
            [
                c.radius,
                c.margin,
                c.friction,
                c.damping,
                c.alpha,
                c.beta,
                c.gamma,
                c.stiffness,
                c.rest_exclusion,
                c.radius if c.plane_radius < 0 else c.plane_radius,
                c.margin if c.plane_margin < 0 else c.plane_margin,
                c.friction if c.plane_friction < 0 else c.plane_friction,
                c.damping if c.plane_damping < 0 else c.plane_damping,
                float(c.plane_frozen),
            ],
            dtype=torch.float32,
        )
        self.count = torch.zeros(3, dtype=torch.int32, device="cuda")
        self.keys = torch.full((self.cap, 3), -1, dtype=torch.int32, device="cuda")
        self.oldkeys = torch.full_like(self.keys, -1)
        self.oldnormals = torch.zeros((self.cap, 3), device="cuda")
        self.oldlam = torch.zeros_like(self.oldnormals)
        self.oldk = torch.zeros(self.cap, device="cuda")
        self.oldcount = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.degrees = torch.zeros(self.n + 1, dtype=torch.int32, device="cuda")
        self.cursor = torch.zeros(self.n, dtype=torch.int32, device="cuda")
        self.state_kernels = {
            s: make_state(self.n, self.ni, self.nf, s)
            for s in ("predict", "reference", "velocity", "drive")
        }
        self.plane_detector = make_detect(
            self.n, 0, 0, len(model.planes), self.ni, self.nf, self.cap, 2, False
        )
        self.trees = []
        self.tree_specs = []
        if c.self_contact:
            for kind, primitives in enumerate(
                (a["tri_indices"], a["edge_indices"][:, 2:])
            ):
                if not len(primitives):
                    continue
                tree, levels = build_tree(model.rest, primitives)
                nn = len(tree)
                nodes = device(tree)
                bounds = torch.empty((nn, 2, 3), device="cuda")
                refits = [
                    (
                        make_refit(
                            self.n, self.ni, self.nf, nn, len(ids), kind, i == 0
                        ),
                        device(ids),
                    )
                    for i, ids in enumerate(levels)
                ]
                query = make_query(
                    self.n, len(a["edge_indices"]), self.ni, self.nf, nn, self.cap, kind
                )
                self.trees.append((nodes, bounds, refits, query))
                self.tree_specs.append((kind, nn, tuple(len(ids) for ids in levels)))
        self.hash_size = 1 << (2 * self.cap - 1).bit_length()
        self.history_table = torch.full(
            (self.hash_size,), self.cap, dtype=torch.int32, device="cuda"
        )
        self.history_index = make_history_index(self.cap, self.hash_size)
        self.contact_kernels = {
            s: make_contacts(
                self.n, self.ni, self.nf, self.cap, s, membership=self.sparse_apply
            )
            for s in ("clear", "history", "prefix", "scatter")
        }
        self.health = make_health(self.n, self.cap)
        self.initial = (q_public.copy(), vel[self.public_order].copy())

    def state(self, mode):
        I, F, Q, D, Factors, _, _ = self.args
        self.state_kernels[mode](
            I, F, Q, D, self.velocity, self.force, self.target, Factors, self.gravity
        )

    def refresh(self, first=False, predict=False):
        I, F, Q, _, _, Lam, K = self.args
        predict = predict and self.model.contact.swept_prediction
        # Overflow status is sticky for the full frame, even if later refreshes fit.
        self.count[:2].zero_()
        for nodes, bounds, refits, query in self.trees:
            for kernel, ids in refits:
                kernel(I, F, Q, nodes, ids, bounds, int(predict))
            query(
                I,
                F,
                Q,
                self.rest,
                self.count,
                self.keys,
                self.settings,
                nodes,
                bounds,
                int(predict),
            )
        if len(self.model.planes):
            self.plane_detector(
                I,
                F,
                Q,
                self.rest,
                self.planes,
                self.count,
                self.keys,
                self.settings,
                int(predict),
            )
        contact_args = (
            I,
            F,
            self.count,
            self.keys,
            self.oldkeys,
            self.oldnormals,
            self.oldlam,
            self.oldk,
            self.oldcount,
            Lam,
            K,
            self.degrees,
            self.cursor,
            self.settings,
            int(first),
            self.history_table,
        )
        for mode in ("clear", "history", "prefix", "scatter"):
            self.contact_kernels[mode](*contact_args)

    def snapshot_history(self):
        I, F, _, _, _, Lam, K = self.args
        self.oldkeys.copy_(self.keys)
        start = int(self.header[FLOAT["contact_normals"]])
        self.oldnormals.copy_(F[start : start + self.cap * 3].view(self.cap, 3))
        self.oldlam.copy_(Lam)
        self.oldk.copy_(K)
        self.oldcount.copy_(I[3:4])
        self.history_table.fill_(self.cap)
        self.history_index(self.oldkeys, self.oldcount, self.history_table, self.count)

    def positions(self):
        return self.args[2].detach().cpu().numpy()[self.public_order].copy()

    def velocities(self):
        return self.velocity.detach().cpu().numpy()[self.public_order].copy()

    def set_kinematics(self, positions, velocities):
        """Set public-ID state before stepping; internal device arrays use storage IDs."""
        q, v = np.asarray(positions, np.float32), np.asarray(velocities, np.float32)
        if (
            q.shape != (self.n, 3)
            or v.shape != q.shape
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid kinematics")
        self.args[2].copy_(device(q[self.storage_order]))
        self.velocity.copy_(device(v[self.storage_order]))

    def set_forces(self, forces):
        x = np.asarray(forces, dtype=np.float32)
        if x.shape != (self.n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid external force")
        self.force.copy_(device(x[self.storage_order]))

    def set_targets(self, positions):
        x = np.asarray(positions, dtype=np.float32)
        if x.shape != (self.n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid targets")
        self.target.copy_(device(x[self.storage_order]))

    def update_contact(self, **values):
        """Update coefficients in place; capacity/topology changes require replacement."""
        allowed = {
            "radius",
            "margin",
            "friction",
            "damping",
            "alpha",
            "beta",
            "gamma",
            "stiffness",
            "rest_exclusion",
        }
        if not set(values) <= allowed:
            raise ValueError("Capacity/self-contact changes require replace_world")
        contact = copy.deepcopy(self.model.contact)
        for key, value in values.items():
            setattr(contact, key, float(value))
        contact.validate()
        self.settings.copy_(
            device(
                [
                    contact.radius,
                    contact.margin,
                    contact.friction,
                    contact.damping,
                    contact.alpha,
                    contact.beta,
                    contact.gamma,
                    contact.stiffness,
                    contact.rest_exclusion,
                    contact.radius
                    if contact.plane_radius < 0
                    else contact.plane_radius,
                    contact.margin
                    if contact.plane_margin < 0
                    else contact.plane_margin,
                    contact.friction
                    if contact.plane_friction < 0
                    else contact.plane_friction,
                    contact.damping
                    if contact.plane_damping < 0
                    else contact.plane_damping,
                    float(contact.plane_frozen),
                ],
                dtype=torch.float32,
            )
        )
        self.model.contact = contact

    def update_material(self, key, values):
        allowed = {
            "tri_materials",
            "tet_materials",
            "edge_bending_properties",
            "tri_poses",
            "tet_poses",
            "edge_rest_angle",
            "edge_rest_length",
            "tri_areas",
        }
        if key not in allowed:
            raise ValueError(
                "Topology changes require replace_world; unsupported material field"
            )
        x = np.asarray(values, np.float32)
        if x.shape != self.model.data[key].shape or not np.isfinite(x).all():
            raise ValueError("Invalid material field shape/value")
        if key in ("tri_poses", "tet_poses") and np.any(np.linalg.det(x) <= 0):
            raise ValueError("Reference matrices must have positive determinant")
        if key not in ("tri_poses", "tet_poses", "edge_rest_angle") and np.any(x < 0):
            raise ValueError("Negative material coefficient")
        start = int(self.header[FLOAT[key]])
        self.args[1][start : start + x.size].copy_(device(x.ravel()))
        self.model.data[key] = x.copy()
        self.material_revision += 1


class Simulation:
    def __init__(
        self,
        models,
        dt=1 / 240,
        sweeps=10,
        substeps=1,
        gravity=(0, 0, -9.81),
        group_size=8,
        sparse_apply=False,
        search_reuse=True,
        local_dat=True,
        cache_slack=0.001,
        cache_capacity=0,
        local_schedule="contiguous",
        fused_history=True,
        dat_fused=False,
        pipeline="compact2",
        vertex_order="original",
    ):
        if (
            not np.isfinite(dt)
            or dt <= 0
            or sweeps < 1
            or substeps < 1
            or group_size < 1
        ):
            raise ValueError("Invalid step budget")
        if not np.isfinite(cache_slack) or cache_slack < 0 or cache_capacity < 0:
            raise ValueError("Invalid search cache settings")
        if local_schedule not in (
            "original",
            "tiled",
            "contracted",
            "indexed",
            "soa",
            "positions",
            "contiguous",
        ):
            raise ValueError("Unknown local schedule")
        if pipeline not in (
            "split",
            "compact2",
            "deferred",
            "neighborhood",
            "deferred_neighborhood",
            "offsets",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "cooperative",
            "stream",
            "linearized",
            "element_assembly",
            "incidence",
            "incidence_expanded",
            "element_access",
            "local_staged",
            "components",
            "components_prefetch",
            "inplace",
            "inplace_split",
        ):
            raise ValueError("Unknown color pipeline")
        if pipeline != "split" and (
            local_schedule != "contiguous" or sparse_apply or dat_fused
        ):
            raise ValueError(
                "Reorganized pipeline requires contiguous local and separate dense DAT/apply"
            )
        if pipeline in ("cooperative", "inplace", "inplace_split") and not local_dat:
            raise ValueError("Selected pipeline requires prepared DAT geometry")
        self.pipeline = pipeline
        if vertex_order != "original" and pipeline not in (
            "split",
            "compact2",
            "offsets",
            "inplace",
            "inplace_split",
        ):
            raise ValueError(
                "Physical ordering currently supports compact2/split/offsets/inplace/inplace_split"
            )
        if vertex_order != "original" and local_schedule != "contiguous":
            raise ValueError("Physical ordering requires the contiguous local schedule")
        self.vertex_order = vertex_order
        self.local_schedule = local_schedule
        self.fused_history = bool(fused_history)
        self.dat_fused = bool(dat_fused)
        if self.dat_fused and local_schedule == "positions":
            raise ValueError(
                "Position-layout publication requires the separate apply stage"
            )
        if self.dat_fused and not local_dat:
            raise ValueError("DAT fusion requires reference geometry preparation")
        self.local_dat = bool(local_dat)
        self.search_reuse = bool(search_reuse)
        self.cache_slack = float(cache_slack)
        self.cache_capacity = int(cache_capacity)
        self.dt = float(dt)
        self.sweeps = int(sweeps)
        self.substeps = int(substeps)
        self.gravity = gravity
        self.group_size = group_size
        # Legacy pipeline option; compact2 always builds DAT endpoint membership.
        self.sparse_apply = bool(sparse_apply)
        self.worlds = [
            World(
                m,
                dt=self.dt,
                gravity=gravity,
                sparse_apply=self.sparse_apply
                or self.dat_fused
                or self.pipeline in ("inplace", "inplace_split", "compact2"),
                compact_assembly=self.pipeline
                in ("assembly", "bound", "serial", "compact2"),
                vertex_order=self.vertex_order,
            )
            for m in models
        ]
        if not self.worlds:
            raise ValueError("Need at least one world")
        self.time = 0.0
        self.failed = False
        self._group()

    def _group(self):
        buckets = defaultdict(list)
        for w in self.worlds:
            key = layout(w)
            if self.pipeline == "compact2":
                import hashlib

                digest = hashlib.sha256()
                for name in (
                    "tri_indices",
                    "edge_indices",
                    "tet_indices",
                    "particle_colors",
                ):
                    digest.update(w.model.data[name].tobytes())
                key += (digest.digest(),)
            buckets[key].append(w)
        self.graph = None
        self.groups = []
        self.runtime_batches = []
        for key, worlds in buckets.items():
            n, ni, nf, cap, nc, blocks = key[:6]
            batches = []
            start = 0
            while start < len(worlds):
                size = min(self.group_size, len(worlds) - start)
                if self.pipeline == "compact2":
                    size = 1 << (min(size, 8).bit_length() - 1)
                batches.append(worlds[start : start + size])
                start += size
            for group in batches:
                args = [torch.stack([w.args[i] for w in group]) for i in range(7)]
                for i, w in enumerate(group):
                    w.args = [a[i] for a in args]
                stages = {
                    s: make_world_stage(
                        len(group),
                        n,
                        ni,
                        nf,
                        cap,
                        cap,
                        s,
                        blocks=blocks,
                        prepared=True,
                        sparse=self.sparse_apply,
                        color_capacity=blocks * 40,
                    )
                    for s in ("local", "dat", "apply", "prediction_apply", "dual")
                    if s != "local" or self.pipeline != "compact2"
                }
                if self.local_schedule != "original" and self.pipeline != "compact2":
                    extent = max(
                        int(np.bincount(w.model.data["particle_colors"]).max())
                        for w in group
                    )
                    row = (
                        128
                        if self.pipeline == "serial"
                        else 32
                        if self.pipeline in ("four", "four_symmetric")
                        else 16
                    )
                    jobs = max(
                        (extent + row - 1) // row, (n + row * 8 - 1) // (row * 8)
                    )
                    stages["local"] = make_world_stage(
                        len(group),
                        n,
                        ni,
                        nf,
                        cap,
                        cap,
                        "local",
                        vertices=row,
                        blocks=jobs,
                        prepared=True,
                        inferred=True,
                        contracted_bending=self.local_schedule
                        in ("contracted", "indexed", "soa", "positions", "contiguous"),
                        reuse_indices=self.local_schedule
                        in ("indexed", "soa", "positions", "contiguous"),
                        contiguous=self.local_schedule == "contiguous",
                        static_layout=tuple(int(x) for x in group[0].header)
                        if self.pipeline
                        in (
                            "offsets",
                            "assembly",
                            "bound",
                            "serial",
                            "contact_serial",
                            "symmetric",
                            "four",
                            "four_symmetric",
                        )
                        else None,
                        compact_assembly=self.pipeline
                        in ("assembly", "bound", "serial", "compact2"),
                        bind_assembly=self.pipeline in ("bound", "serial"),
                        adjacency=1
                        if self.pipeline == "serial"
                        else 4
                        if self.pipeline in ("four", "four_symmetric")
                        else 8,
                        serial_contacts=self.pipeline == "contact_serial",
                        symmetric=self.pipeline in ("symmetric", "four_symmetric"),
                    )
                if self.local_schedule in ("soa", "positions"):
                    from .local_access import RestLocal

                    stages["local"] = RestLocal(
                        group, positions=self.local_schedule == "positions"
                    )
                    if self.local_schedule == "positions":
                        stages["apply"] = stages["local"].apply
                        stages["prediction_apply"] = stages["local"].apply
                    stages["local_prepare"] = stages["local"].prepare
                if self.local_dat:
                    from .local_dat import LocalDAT

                    stages["dat"] = LocalDAT(len(group), n, ni, nf, cap)
                if self.dat_fused:
                    from .tile_dat_apply import DATApply

                    stages["dat_apply"] = DATApply(
                        len(group), n, ni, nf, cap, blocks * 40, stages["dat"].geometry
                    )
                if self.pipeline in (
                    "incidence",
                    "incidence_expanded",
                    "element_access",
                ):
                    from .incidence_local import IncidenceLocal

                    stages["local"] = IncidenceLocal(
                        group,
                        expanded=self.pipeline == "incidence_expanded",
                        element_corners=self.pipeline == "element_access",
                    )
                    stages["local_prepare"] = stages["local"].prepare
                if self.pipeline in ("components", "components_prefetch"):
                    from .local_components import ComponentsLocal

                    stages["local"] = ComponentsLocal(
                        group, prefetch=self.pipeline == "components_prefetch"
                    )
                if self.pipeline == "local_staged":
                    from .local_staged import StagedLocal

                    stages["local"] = StagedLocal(group)
                if self.pipeline == "neighborhood":
                    from .material_neighborhood import NeighborhoodLocal

                    stages["local"] = NeighborhoodLocal(group)
                if self.pipeline in ("deferred", "deferred_neighborhood"):
                    from .deferred_apply import DeferredSweep

                    stages["sweep"] = DeferredSweep(
                        group,
                        stages["dat"],
                        stages["apply"],
                        neighborhood=self.pipeline == "deferred_neighborhood",
                    )
                if self.pipeline == "element_assembly":
                    from .element_assembly import ElementAssembly

                    stages["local"] = ElementAssembly(group)
                    stages["sweep_prepare"] = stages["local"].prepare
                if self.pipeline == "linearized":
                    from .linearized_material import LinearizedLocal

                    stages["local"] = LinearizedLocal(group, compact=True)
                    stages["sweep_prepare"] = stages["local"].prepare
                if self.pipeline == "stream":
                    from .material_stream import StreamLocal

                    stages["local"] = StreamLocal(group)
                if self.pipeline == "cooperative":
                    from .cooperative_sweep import CooperativeSweep

                    stages["sweep"] = CooperativeSweep(group)
                if self.pipeline == "inplace":
                    from .inplace_color import InplaceSweep

                    stages["sweep"] = InplaceSweep(group, stages["dat"].geometry)
                    stages["sweep_prepare"] = stages["sweep"].prepare
                if self.pipeline == "inplace_split":
                    from .inplace_split import InplaceSplitSweep

                    stages["sweep"] = InplaceSplitSweep(group, stages["dat"].geometry)
                self.groups.append((group, args, stages, nc))
                self.runtime_batches.append(
                    RuntimeBatch(
                        group,
                        args,
                        self.search_reuse,
                        self.cache_slack,
                        self.cache_capacity,
                        compact_assembly=self.pipeline
                        in ("assembly", "bound", "serial", "compact2"),
                    )
                )

                if self.pipeline == "compact2":
                    from .compact_local import CompactLocal

                    local = CompactLocal(
                        group,
                        args,
                        self.runtime_batches[-1].storage["count"],
                        oracle=getattr(self, "_compact_oracle", False),
                    )
                    self.runtime_batches[-1].compact_local = local
                    stages["local"] = local
                    stages["material_prepare"] = local.prepare
                    stages["contact_prepare"] = local.refresh
                    stages["apply"] = local.apply
                    stages["prediction_apply"] = local.prediction_apply

    def _advance(self):
        for _ in range(self.substeps):
            for (_, args, stages, nc), batch in zip(self.groups, self.runtime_batches):
                batch.state("predict")
                if "material_prepare" in stages:
                    stages["material_prepare"](*args)
                else:
                    batch.prepare_material()
                if "local_prepare" in stages:
                    stages["local_prepare"](*args)
                batch.refresh(predict=True)
                stages["dat"](*args, 0)
                stages["prediction_apply"](*args, 0)
                for sweep in range(self.sweeps):
                    if sweep == 0 or not self.fused_history:
                        batch.state("reference")
                    batch.refresh(first=sweep == 0)
                    if "contact_prepare" in stages:
                        stages["contact_prepare"](*args)
                    if "sweep_prepare" in stages:
                        stages["sweep_prepare"](*args)
                    if "sweep" in stages:
                        stages["sweep"](*args, nc)
                    else:
                        for color in range(nc):
                            for name in (
                                ("local", "dat_apply")
                                if self.dat_fused
                                else ("local", "dat", "apply")
                            ):
                                stages[name](*args, color)
                    if self.fused_history:
                        batch.finish_sweep(reference=sweep + 1 < self.sweeps)
                    else:
                        stages["dual"](*args, 0)
                        batch.snapshot_history()
                batch.state("velocity")
                batch.health()

    def step(self):
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if self.pipeline == "compact2" and any(
            batch.compact_local.material_revisions
            != tuple(w.material_revision for w in batch.worlds)
            for batch in self.runtime_batches
        ):
            recapture = self.graph is not None
            self._group()
            if recapture:
                self.enable_graph()
        begin = time.perf_counter()
        for batch in self.runtime_batches:
            batch.storage["count"][:, 2:].zero_()
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        # Public completion boundary; no CPU readback between colors/sweeps.
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        statuses = np.concatenate(
            [
                batch.storage["count"].cpu().numpy()[:, 2]
                for batch in self.runtime_batches
            ]
        )
        for status in statuses:
            if status & 4:
                self.failed = True
                raise RuntimeError(
                    "Search cache capacity overflow; result invalid. Increase cache_capacity and reset."
                )
            if status & 1:
                self.failed = True
                raise RuntimeError(
                    "Contact/candidate capacity overflow; result invalid. Increase capacity and reset."
                )
            if status & 2:
                self.failed = True
                raise FloatingPointError("Nonfinite dynamic state; result invalid")
        self.time += self.dt * self.substeps
        return {
            "advance_seconds": elapsed,
            "complete_seconds": time.perf_counter() - begin,
            "world_substeps": len(self.worlds) * self.substeps,
            "physical_time": self.time,
        }

    def enable_graph(self):
        """Capture fixed-capacity complete steps; preserve state during warmup/capture."""
        tensors = []
        for w in self.worlds:
            tensors.extend(
                w.args
                + [
                    w.velocity,
                    w.count,
                    w.keys,
                    w.oldkeys,
                    w.oldnormals,
                    w.oldlam,
                    w.oldk,
                    w.oldcount,
                    w.degrees,
                    w.cursor,
                    w.history_table,
                ]
            )
        saved = [t.clone() for t in tensors]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._advance()
        torch.cuda.current_stream().wait_stream(stream)
        for t, x in zip(tensors, saved):
            t.copy_(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._advance()
        for t, x in zip(tensors, saved):
            t.copy_(x)
        self.graph = graph

    def replace_world(self, index, model, positions, velocities):
        """Explicit topology/material replacement; history cold-starts in that world."""
        self.worlds[index] = World(
            model,
            positions,
            velocities,
            self.dt,
            self.gravity,
            sparse_apply=self.sparse_apply
            or self.dat_fused
            or self.pipeline in ("inplace", "inplace_split", "compact2"),
            compact_assembly=self.pipeline
            in ("assembly", "bound", "serial", "compact2"),
            vertex_order=self.vertex_order,
        )
        self._group()

    def reset(self):
        old = self.worlds
        self.worlds = [
            World(
                w.model,
                *w.initial,
                self.dt,
                self.gravity,
                sparse_apply=self.sparse_apply
                or self.dat_fused
                or self.pipeline in ("inplace", "inplace_split", "compact2"),
                compact_assembly=self.pipeline
                in ("assembly", "bound", "serial", "compact2"),
                vertex_order=self.vertex_order,
            )
            for w in old
        ]
        self._group()
        self.failed = False
        self.time = 0.0
