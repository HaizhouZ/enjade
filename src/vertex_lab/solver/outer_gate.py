"""Device-controlled outer loop; no frozen-PCG convergence test."""

import math

import numpy as np

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field


class OuterGate:
    def __init__(self, owner, force_atol, torque_atol, gap_atol):
        tolerances = (force_atol, torque_atol, gap_atol)
        if not all(
            math.isfinite(x) and 0 <= x <= np.finfo(gpu.float32).max for x in tolerances
        ):
            raise ValueError(
                "Outer absolute tolerances must be finite, nonnegative FP32 values"
            )
        self.owner = owner
        b = owner.batch
        p = b.compact_local.pcg
        w = b.worlds[0]
        self.pcg = p
        self.tolerances = tolerances
        self.state = gpu.zeros(4, dtype=gpu.int32, device=owner.q.device)
        self.metrics = gpu.zeros((b.size, 4), device=owner.q.device)
        self.streams = [gpu.Stream(device=owner.q.device) for _ in range(2)]
        self.local = b.compact_local
        self.measure_kernel = load_kernel(
            "solver.convergence.outer_metrics_program", w.model.analytic_collision
        )
        self.control_kernel = load_kernel("solver.convergence.outer_control_program")
        slots = b.contact_slots.tensors
        plane = owner.complete.plane
        j = owner.bodies.joints if owner.bodies is not None else None

        def dummy(n):
            return gpu.empty((b.size, 0, n), device=owner.q.device)

        self.measure_args = (
            p.residual,
            owner.trial,
            owner.anchor,
            b.args[1].view(b.size, w.nf),
            *(slots[k] for k in ("ids", "weights", "data", "state", "rows")),
            b.storage["count"],
            plane.plane_state,
            plane.plane_active,
            plane.plane_depth,
            plane.table,
            j.response if j else dummy(13),
            j.multiplier if j else dummy(12),
            j.params if j else dummy(3),
            self.metrics,
            b.args[0].view(b.size, w.ni),
            self.local.values["BodyPose"],
            self.local.values["BodyPrior"],
            w.model.soft_vertex_count,
            int(w.header[Field.old_q]),
            w.model.units_per_meter,
        )
        b.storage.update(outer_gate_state=self.state, outer_gate_metrics=self.metrics)

    def control(self, mode, maximum, handle=0):
        self.control_kernel(
            self.metrics,
            self.pcg.diagnostic,
            self.owner.batch.storage["count"],
            self.state,
            *self.tolerances,
            mode,
            maximum,
            handle,
        )

    def remaining(self, prepare, solve_finish, maximum):
        if maximum <= 1:
            self.control(0, maximum)
            return
        if not gpu.is_current_stream_capturing():
            self.control(0, maximum)
            for _ in range(1, maximum):
                prepare()
                self.measure_kernel(*self.measure_args)
                self.control(1, maximum)
                active = bool(self.state[0].item())
                if active:
                    solve_finish()
                self.control(2, maximum)
                if not active:
                    break
            return
        with gpu.conditional(
            "While", self.streams[0], lambda h: self.control(0, maximum, h)
        ) as loop:
            prepare()
            self.measure_kernel(*self.measure_args)
            with gpu.conditional(
                "If", self.streams[1], lambda h: self.control(1, maximum, h)
            ):
                solve_finish()
            self.control(2, maximum, loop)
