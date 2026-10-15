# ruff: noqa: E741
"""Ownership of PCG prediction and plane state."""

from types import SimpleNamespace

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.solver.data import IntegrationState


class VertexComplete:
    def __init__(self, batch, local):
        self.batch, self.local = (batch, local)
        w, W = (batch.worlds[0], batch.size)
        plane = batch.plane_store
        if plane is None:
            plane = SimpleNamespace(planes=0)
            for name, shape, dtype in (
                (
                    "plane_state",
                    (0, w.n, 8 if w.model.analytic_collision else 4, W),
                    gpu.float32,
                ),
                ("plane_active", (0, w.n, W), gpu.int32),
                ("plane_depth", (0, w.n, W), gpu.float32),
                ("table", (W, 0, 22), gpu.float32),
                ("plane_old_normals", (W, 0, 3), gpu.float32),
                ("counts", (W,), gpu.int32),
            ):
                value = gpu.zeros(shape, dtype=dtype, device="cuda")
                setattr(plane, name, value)
                batch.storage["plane_empty_" + name] = value
        self.plane = plane
        self.values = dict(
            I=batch.args[0].view(W, w.ni),
            F=batch.args[1].view(W, w.nf),
            Q=batch.args[2].view(W, w.n, 3),
            D=batch.args[3].view(W, w.n, 3),
            Factors=batch.args[4].view(W, w.n),
            Q32=local.values["Q32"],
            Error=local.values["Error"],
            Status=batch.storage["count"],
            State=plane.plane_state,
            Active=plane.plane_active,
            Depth=plane.plane_depth,
            Table=plane.table,
            PreviousNormals=plane.plane_old_normals,
            PlaneCounts=plane.counts,
            Degrees=batch.storage["degrees"],
            Cursor=batch.storage["cursor"],
            Anchor=batch.args[2].view(W, w.n, 3),
        )
        self.predict_kernel = bind(
            load_kernel(
                "solver.vertex_kernels.predict_planes_program",
                int(batch.swept_prediction),
                256,
            ),
            views={
                0: (W, w.ni),
                1: (W, w.nf),
                2: (W, w.n, 3),
                3: (W, w.n, 3),
                4: (W, w.n, 3),
                5: (W, w.n, 3),
                6: (W, w.n, 3),
                7: (W, w.n),
                8: (W, 3),
            },
        )
        self.parallel_predict = None

    def configure_bodies(self, bodies):
        b, p = self.batch, self.plane
        w, W = b.worlds[0], b.size
        i, f, q, d, factors, _, _ = b.args
        state = IntegrationState(
            integers=i.view(W, w.ni),
            scalars=f.view(W, w.nf),
            positions=q.view(W, w.n, 3),
            displacement=d.view(W, w.n, 3),
            velocity=b.velocity.view(W, w.n, 3),
            force=b.force.view(W, w.n, 3),
            target=b.target.view(W, w.n, 3),
            factors=factors.view(W, w.n),
            gravity=b.gravity.view(W, 3),
        )
        program = load_kernel(
            "solver.vertex_kernels.predict_planes_program",
            int(b.swept_prediction),
            256,
            1,
        )
        self.parallel_predict = (
            program,
            arguments_for(
                program,
                state,
                bodies.update_values(),
                dict(Table=p.table, PlaneCounts=p.counts),
            ),
        )

    def predict(self):
        b, p = (self.batch, self.plane)
        if p.planes:
            p.prepare_table(
                p.f,
                b.storage["planes"],
                b.storage["settings"],
                p.plane_old_normals,
                p.table,
                p.counts,
                p.layout[Field.dt],
            )
        if self.parallel_predict is not None:
            program, args = self.parallel_predict
            program(*args)
            return
        i, f, q, d, factors, _, _ = b.args
        self.predict_kernel(
            i,
            f,
            q,
            d,
            b.velocity,
            b.force,
            b.target,
            factors,
            b.gravity,
            p.table,
            p.counts,
        )
