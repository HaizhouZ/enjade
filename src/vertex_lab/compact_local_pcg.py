"""Explicit single-color PCG replacement of compact local, no outer changes."""

import torch
from vertex_lab.kernel_api import make_generic_local
from vertex_lab.kernel_api import make_local_vectors, make_local_reduce
from .packing import INT
from .compact_local_layout import (
    action_layout,
    world_lane_tile,
    material_world_lane_tile,
)
from .compact_local_pcg_plan import build_local_patches


class LocalPCG:
    def __getattr__(self, name):
        return getattr(self.local, name)

    def __init__(self, local, group, inner, *, action_factory=None):
        self.local = local
        if inner < 1 or any(w.nc != 1 for w in group):
            raise ValueError("Local PCG requires one color and a positive inner budget")
        self.inner = int(inner)
        self.extra_operator = None
        self.pcg_group = group
        W, G, spec = self.worlds, self.local.n, self.plan["spec"]
        self.body_owner = getattr(local, "body_owner", None)
        self.bodies = len(group[0].model.bodies)
        N = self.n = group[0].model.soft_vertex_count + 2 * self.bodies
        self.geometry_n = G
        self.cached_contacts = self.contact_slots is not None and getattr(
            self.contact_slots.batch, "mesh_contacts", True
        )
        self.body_inverse = (
            self.body_owner.inverse
            if self.bodies
            else torch.zeros((1, 1, 1, 1), device="cuda")
        )
        self.inverse = torch.zeros((N, 6, W), device="cuda")
        self.residual = torch.zeros((N, 3, W), device="cuda")
        self.direction = torch.zeros_like(self.residual)
        self.action = torch.zeros_like(self.residual)
        self.displacement = torch.zeros_like(self.residual)
        self.material_world_tile = material_world_lane_tile(W)
        vector_tile = 128 // world_lane_tile(W)
        self.patch_groups = [
            build_local_patches(g, self.plan["metadata"]["sentinel"])
            if self.material_world_tile > 1
            and g.material_kinds == 3
            and 2 * g.blocks >= 128
            else g
            for g in self.plan["groups"]
        ]
        self.group_centers = [
            1 if g.material_kinds and 2 * g.blocks < 128 else 8
            for g in self.patch_groups
        ]
        self.products_count = sum(
            (16 // centers) * int(g.active_blocks[0])
            for g, centers in zip(self.patch_groups, self.group_centers)
        )
        self.body_product_offset = self.products_count
        self.products_count = max(
            self.products_count + self.bodies,
            (N - self.bodies + vector_tile - 1) // vector_tile,
        )
        self.products = torch.zeros((1, self.products_count, W), device="cuda")
        self.scalars = torch.zeros((3, W), device="cuda")
        self.diagnostic = torch.zeros((W, 3), device="cuda", dtype=torch.int32)
        self.values.update(
            PcgInv=self.inverse,
            PcgResidual=self.residual,
            PcgDirection=self.direction,
            PcgAction=self.action,
            PcgDisplacement=self.displacement,
            PcgProducts=self.products,
            PcgDiagnostic=self.diagnostic,
        )
        self.rf_dummy = {
            key: self.values[key]
            for key in ("RFHistory", "RFImage", "RFSeed", "RFScalars")
        }
        self.sm_count = torch.cuda.get_device_properties(
            self.inverse.device
        ).multi_processor_count
        self.material_configs = {}
        self.action_layouts = {}
        offset = 0
        for grouping, centers in zip(self.patch_groups, self.group_centers):
            name = f"generic_{grouping.material_kinds}"
            self.bindings[name] = {
                k: torch.as_tensor(v, device="cuda") for k, v in grouping.arrays.items()
            }
            for mode, suffix in (("init", ""), ("action", "_action")):
                target = name + suffix
                self.bindings[target] = self.bindings[name] | {
                    "InitMaterial": self.values["InitMaterial"],
                    "product_offset": offset,
                }
                self.active_blocks[target] = grouping.active_blocks
                config = dict(
                    n=G,
                    solver_n=N,
                    bodies=self.bodies,
                    worlds=W,
                    world_tile=self.material_world_tile,
                    ni=self.ni,
                    nf=self.nf,
                    cap=self.cap,
                    layout=self.layout,
                    geo_counts=tuple(map(len, self.plan["greps"])),
                    mat_counts=tuple(map(len, self.plan["mreps"])),
                    element_counts=(spec.nt, spec.ne, spec.nz),
                    geometry_scales=spec.scales,
                    material_scales=self.plan["mat_scales"],
                    id_dtype=self.plan["metadata"]["id_dtype"],
                    sentinel=self.plan["metadata"]["sentinel"],
                    material_kinds=grouping.material_kinds,
                    centers=centers,
                    cached_contacts=self.cached_contacts,
                    contact_parts=max(4, 128 // (centers * self.material_world_tile))
                    if centers < 8
                    else 2,
                    colors=1,
                    blocks=grouping.blocks,
                    steps=grouping.steps,
                    planes=self.values["PlaneTable"].shape[1]
                    if group[0].model.planes.size
                    else 0,
                    products_count=self.products_count,
                    product_offset=offset,
                    patch_capacity=(
                        grouping.arrays["PatchVertices"].shape[-1]
                        if "PatchVertices" in grouping.arrays
                        else 0
                    ),
                )
                self.material_configs[name] = config
                schedule = action_layout(
                    grouping.steps,
                    centers,
                    self.material_world_tile,
                    config["contact_parts"],
                )
                self.action_layouts[name] = dict(
                    material_parts=schedule.material_parts,
                    contact_parts=schedule.contact_parts,
                )
                factory = (
                    action_factory
                    if mode == "action" and action_factory is not None
                    else make_generic_local
                )
                if mode == "init":
                    self._register_initialization(target, config)
                else:
                    self._register(
                        target,
                        factory(**(config | self.action_layouts[name]), pcg="action"),
                    )
            offset += (16 // centers) * int(grouping.active_blocks[0])
        self.vector_kernels = {
            mode: make_local_vectors(N, W, self.products_count, mode, self.bodies, G)
            for mode in ("update", "final", "direction")
        }
        self.reduce_kernels = {
            mode: make_local_reduce(
                W,
                self.products_count,
                (N - self.bodies + vector_tile - 1) // vector_tile
                if mode == "update"
                else self.body_product_offset + self.bodies,
                mode,
            )
            for mode in ("init", "action", "update")
        }
        self.vector_args = (
            self.inverse,
            self.values["AllD"].view(W, G, 3),
            self.displacement,
            self.residual,
            self.direction,
            self.action,
            self.products,
            self.scalars,
            self.diagnostic,
            self.body_inverse,
        )
        if self.body_owner is not None:
            self.body_owner.bind_pcg(self)
        if self.cached_contacts:
            from vertex_lab.kernel_api import make_contact_action

            self.bindings["contact_action"] = {"jobs": max(1, 128 // W)}
            if self.body_owner is None:
                # The scene-independent slot ABI keeps a pose argument. Soft-only
                # directions bypass body ownership and never access this buffer.
                self.bindings["contact_action"]["BodyPose"] = torch.zeros(
                    (W, 1, 7), device="cuda"
                )
            self._register(
                "contact_action",
                make_contact_action(
                    W,
                    G,
                    group[0].model.soft_vertex_count,
                    self.bodies,
                    self.ni,
                    self.cap,
                    self.layout,
                ),
            )

    def _register_initialization(self, name, config, *, rf=False):
        """Give material and cooperative contact phases separate register budgets."""
        if (
            config["contact_parts"] <= 2
            or 2 * int(self.active_blocks[name][0]) < self.sm_count
        ):
            self._register(name, make_generic_local(**config, pcg="init", rf=rf))
            return
        if not hasattr(self, "init_material"):
            self.init_material = torch.empty(
                (self.geometry_n, 12, 2, self.worlds), device="cuda"
            )
            self.values["InitMaterialScratch"] = self.init_material
            self.local.init_prerequisites = {}
        self.bindings[name] = self.bindings[name] | {"InitMaterial": self.init_material}
        target = name + "_material_init"
        if target not in self.kernels:
            # Material publication does not consume RF. Keep its unused ABI
            # buffers valid even after RF replaces the owner's solver values.
            self.bindings[target] = self.bindings[name] | self.rf_dummy
            self.active_blocks[target] = self.active_blocks[name]
            self._register(
                target,
                make_generic_local(
                    **(config | dict(centers=8, patch_capacity=0)),
                    pcg="init",
                    init_phase="material",
                ),
            )
        self._register(
            name,
            make_generic_local(**config, pcg="init", rf=rf, init_phase="contact"),
        )
        self.local.init_prerequisites[name] = target

    def bind_residual_forwarding(self, rf):
        """RF owns buffers; specialize only the existing material epilogues."""
        if self.extra_operator is not None:
            raise ValueError(
                "Residual forwarding is not yet supported by the condensed MPM operator"
            )
        self.rf_owner = rf
        if self.body_owner is not None:
            self.body_owner.bind_rf(rf)
        # Ordinary action kernels keep their inert, one-element RF arguments.
        dummy = {
            name: self.values[name]
            for name in ("RFHistory", "RFImage", "RFSeed", "RFScalars")
        }
        for name in self.material_configs:
            self.bindings[name + "_action"] = self.bindings[name + "_action"] | dummy
        self.values.update(
            RFHistory=rf.history,
            RFImage=rf.image,
            RFSeed=rf.seed_parts,
            RFScalars=rf.rf_scalars,
        )
        for name, config in self.material_configs.items():
            self._register_initialization(name, config, rf=True)
            target = name + "_rf_action"
            self.bindings[target] = self.bindings[name] | {
                "InitMaterial": self.values["InitMaterial"],
                "product_offset": config["product_offset"],
            }
            self.active_blocks[target] = self.active_blocks[name]
            self._register(
                target,
                make_generic_local(
                    **(config | self.action_layouts[name]), pcg="action", rf=True
                ),
            )

    def initialize_rf(self, *args):
        self.diagnostic.zero_()
        self.local._assemble(*args)
        if self.body_owner is not None:
            self.body_owner.local("init", rf=hasattr(self, "rf_owner"))

    def prepare_contact_action(self):
        if self.cached_contacts and (
            self.body_owner is None
            or getattr(self.body_owner.batch, "mesh_contacts", True)
        ):
            with torch.cuda.nvtx.range("stage/local_pcg/contact_action"):
                self.local._run("contact_action")

    def recycled_action(self):
        self.prepare_contact_action()
        self.local._dispatch_local(0, "_rf_action")
        if self.body_owner is not None:
            self.body_owner.local("action", rf=True, contact_prepared=True)

    def initialize(self, *args):
        self.diagnostic.zero_()
        self.local._assemble(*args)
        if self.body_owner is not None:
            self.body_owner.local("init", rf=hasattr(self, "rf_owner"))
        if self.extra_operator is not None:
            self.extra_operator.initialize()
        self.reduce_kernels["init"](self.products, self.scalars, 0)

    def matrix_action(self, reduce=True):
        if self.extra_operator is not None:
            self.extra_operator.lift_direction()
        self.prepare_contact_action()
        self.local._dispatch_local(0, "_action")
        if self.body_owner is not None:
            self.body_owner.local("action", contact_prepared=True)
        if self.extra_operator is not None:
            self.extra_operator.action()
        if reduce:
            self.reduce_kernels["action"](self.products, self.scalars, 0)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        if color != 0:
            raise ValueError("Local PCG only accepts its single color")
        if self.material_revisions != tuple(
            w.material_revision for w in self.pcg_group
        ):
            raise RuntimeError("Reinstall local PCG after material changes")
        with torch.cuda.nvtx.range("stage/local_pcg/assembly"):
            self.initialize(i, f, q, d, factors, lam, ks, color)
        self.solve()

    def solve(self):
        """Use the freshly initialized system without assembling it twice."""
        for iteration in range(self.inner):
            with torch.cuda.nvtx.range("stage/local_pcg/action"):
                self.matrix_action()
            with torch.cuda.nvtx.range("stage/local_pcg/update"):
                self.vector_kernels[
                    "final" if iteration + 1 == self.inner else "update"
                ](*self.vector_args, iteration % 2)
            if iteration + 1 < self.inner:
                with torch.cuda.nvtx.range("stage/local_pcg/direction"):
                    self.reduce_kernels["update"](
                        self.products, self.scalars, iteration % 2
                    )
                    self.vector_kernels["direction"](*self.vector_args, iteration % 2)

        if self.extra_operator is not None:
            self.extra_operator.limit_step()


def install_local_pcg(simulation, inner=5):
    """Change only color data and local. Install before advancing/capturing.

    Rebuilding via the existing runtime is necessary because its unchanged
    kernels specialize on color count. No nonlocal method is wrapped/replaced.
    """
    if simulation.graph is not None or simulation.time != 0:
        raise ValueError("Install local PCG before the first step and graph capture")
    if inner < 1:
        raise ValueError("inner must be positive")
    for w in simulation.worlds:
        integers = w.args[0]
        n = w.n
        integers[1] = 1
        w.header[1] = 1
        for field in ("particle_colors",):
            start = int(w.header[INT[field]])
            integers[start : start + n].zero_()
        for field in ("color_offsets", "update_offsets"):
            start = int(w.header[INT[field]])
            integers[start : start + w.nc + 1].fill_(n)
            integers[start] = 0
        for field in ("color_ids", "update_ids"):
            start = int(w.header[INT[field]])
            integers[start : start + n].copy_(
                torch.arange(n, device="cuda", dtype=torch.int32)
            )
        w.nc = 1
        w.blocks = max(1, (n + 39) // 40, (n + 319) // 320)
    simulation._group()
    for (group, _, stages, _), batch in zip(
        simulation.groups, simulation.runtime_batches
    ):
        local = batch.compact_local
        if group[0].model.bodies:
            from .body_runtime import RigidBodies

            batch.rigid_bodies = local.body_owner = RigidBodies(batch)
        # Existing nonlocal owners keep the same local object and buffers.
        local.pcg = LocalPCG(local, group, inner)
        assert stages["local"] is local
    return simulation
