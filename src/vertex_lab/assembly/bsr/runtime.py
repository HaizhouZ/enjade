"""BSR assembly ownership and one-time binding of precompiled device stages."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.assembly.bsr.data import AssemblyData
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for


class Assembly:
    def __init__(self, solver, *, indices_only=False):
        self.solver = solver
        local, batch, arrays = solver.local, solver.batch, solver.arrays
        slots = batch.contact_slots.tensors
        n, cap = solver.geometry_n, solver.cap
        fields = {}
        for field, name in {
            "integers": "AllI",
            "scalars": "AllF",
            "positions": "AllQ",
            "aligned": "Q32",
            "ids": "SlotIds",
            "weights": "SlotWeights",
            "contact_data": "ContactData",
            "pose": "BodyPose",
            "plane_state": "PlaneState",
            "plane_active": "PlaneActive",
            "plane_depth": "PlaneDepth",
            "plane_table": "PlaneTable",
            "body_mass": "BodyMassMatrix",
            "body_mode": "BodyMode",
            "body_inverse": "BodyInverse",
            "body_ranges": "BodyRanges",
            "body_partial": "BodyPartial",
            "joint_ids": "JointIds",
            "joint_jacobian": "JointJacobian",
            "joint_weight": "JointWeight",
            "joint_offsets": "JointOffsets",
            "joint_entries": "JointEntries",
            "joint_partial": "JointPartial",
        }.items():
            if name in local.values:
                fields[field] = local.values[name]
        aliases = {
            "incidence": "inc",
            "rows": "rowptr",
            "births": "corner_births",
            "inputs": "contact_inputs",
            "row_arena": "bsr_arena",
        }
        for field in AssemblyData.schema():
            name = aliases.get(field, field)
            if name in arrays:
                fields[field] = arrays[name]
        for field, name in {
            "control": "control",
            "keys": "keys",
            "contact_rows": "rows",
            "rank": "order_rank",
            "seen": "seen",
            "previous": "previous",
            "free": "free",
            "free_count": "free_count",
        }.items():
            fields[field] = slots[name]
        fields.update(
            counts=batch.storage["count"],
            corner_counts=batch.storage["degrees"],
            plane_counts=batch.nonlocal_step.complete.plane.counts,
            residual=solver.residual,
        )
        shapes = {
            "positions": (n, 3),
            "aligned": (n, 4),
            "elements": (solver.nt, 17),
            "keys": (2, cap),
            "ids": (4, cap),
            "weights": (4, cap),
            "contact_data": (-1, cap),
            "pose": (-1, 7),
            "plane_state": (
                local.values["PlaneState"].shape[0],
                n,
                8 if batch.worlds[0].model.analytic_collision else 4,
            ),
            "plane_active": (-1, n),
            "plane_depth": (-1, n),
            "plane_table": (-1, 22),
            "body_mass": (-1, 10),
            "body_inverse": (-1, 6, 6),
            "body_partial": (-1, 27),
            "joint_ids": (-1, 3),
            "joint_jacobian": (-1, 13, 12),
            "joint_weight": (-1, 13),
            "joint_partial": (-1, 27),
        }
        for field, tensor in fields.items():
            if field == "elements":
                tensor = tensor.view(gpu.uint32)
            elif field == "bits":
                tensor = tensor.view(gpu.uint32)
            if field in shapes:
                tensor = tensor.view(shapes[field])
            elif field not in (
                "metadata",
                "pairs",
                "destinations",
                "factors",
                "forces",
                "inverse",
                "inputs",
                "bits",
            ):
                tensor = tensor.view(-1)
            fields[field] = tensor
        self.data = AssemblyData(**fields)
        values = self.data.named_values() | {
            "MembraneHistory": local.values["Prior0"].view(-1, 4),
            "BendingHistory": local.values["Prior1"].view(-1, 2),
            "soft": solver.soft,
            "membranes": len(local.plan["records"][0]),
            "tasks": solver.tasks,
            "dt": float(batch.worlds[0].initial_dt),
        }
        self.support = {}
        for mode in (
            "retire",
            "reset",
            "counts",
            "emit",
            "order",
            "prefix",
            "columns",
            "destinations",
            "references",
        ):
            if indices_only and mode not in (
                "retire",
                "reset",
                "counts",
                "emit",
                "order",
            ):
                continue
            if mode == "destinations" and not solver.tasks:
                continue
            program = kernel(
                "assembly.bsr.support.support_program",
                *((mode, True) if indices_only else (mode,)),
            )
            pool = solver.contact_pool if mode == "counts" else solver.row_pool
            self.support[mode] = (
                program,
                arguments_for(program, values | dict(pool=pool)),
            )
        self.numeric = []
        if indices_only:
            return
        analytic = batch.worlds[0].model.analytic_collision
        for name, enabled, choices in (
            ("material.factors", solver.nt, ()),
            ("numeric.material", solver.tasks, (analytic,)),
            ("numeric.contact", solver.soft, (analytic,)),
            ("numeric.body", solver.bodies, (analytic,)),
            ("numeric.publish", True, ()),
        ):
            if enabled:
                program = kernel("assembly.bsr." + name + "_program", *choices)
                self.numeric.append((program, arguments_for(program, values)))

    def stage(self, name):
        program, args = self.support[name]
        program(*args)

    def retire(self):
        self.stage("retire")

    def refresh(self):
        for name in ("reset", "counts", "emit", "order"):
            with gpu.trace("stage/contact_refresh/support_" + name):
                self.stage(name)

    def __call__(self):
        for name in ("prefix", "columns", "destinations", "references"):
            if name in self.support:
                self.stage(name)
        for program, args in self.numeric:
            program(*args)
