"""Device-controlled outer loop; no frozen-PCG convergence test."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field

from contextlib import contextmanager
import math
import torch


def checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA conditional graph operation failed: {result[0]}")
    return result[1:]


class OuterGate:
    def __init__(self, owner, force_atol, torque_atol, gap_atol):
        tolerances = (force_atol, torque_atol, gap_atol)
        if not all(
            math.isfinite(x) and 0 <= x <= torch.finfo(torch.float32).max
            for x in tolerances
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
        self.state = torch.zeros(4, dtype=torch.int32, device=owner.q.device)
        self.metrics = torch.zeros((b.size, 4), device=owner.q.device)
        self.streams = [torch.cuda.Stream(device=owner.q.device) for _ in range(2)]
        self.local = b.compact_local
        # First outer, WHILE assembly and nested IF solve belong to distinct
        # capture graphs. Their material forks must not merge those graphs.
        self.material_streams = (
            [
                (
                    torch.cuda.Event(),
                    {
                        name: torch.cuda.Stream(device=owner.q.device)
                        for name in self.local.local_names
                    },
                    {name: torch.cuda.Event() for name in self.local.local_names},
                )
                for _ in range(2)
            ]
            if len(self.local.local_names) > 1
            else None
        )
        self.measure_kernel = load_kernel(
            "solver.convergence.outer_metrics_program", w.model.analytic_collision
        )
        self.control_kernel = load_kernel("solver.convergence.outer_control_program")
        slots = b.contact_slots.tensors
        plane = owner.complete.plane
        j = owner.bodies.joints if owner.bodies is not None else None

        def dummy(n):
            return torch.empty((b.size, 0, n), device=owner.q.device)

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

    @contextmanager
    def conditional(self, kind, stream_index, prepare=None):
        from cuda.bindings import runtime as cu

        parent = torch.cuda.current_stream().cuda_stream
        graph = checked(cu.cudaStreamGetCaptureInfo(parent))[2]
        (handle,) = checked(cu.cudaGraphConditionalHandleCreate(graph, 1, 1))
        if prepare is not None:
            prepare(int(handle))
        deps = checked(cu.cudaStreamGetCaptureInfo(parent))[3]
        params = cu.cudaGraphNodeParams()
        params.type = cu.cudaGraphNodeType.cudaGraphNodeTypeConditional
        params.conditional.handle = handle
        params.conditional.type = getattr(
            cu.cudaGraphConditionalNodeType, "cudaGraphCondType" + kind
        )
        params.conditional.size = 1
        (node,) = checked(cu.cudaGraphAddNode(graph, deps, None, len(deps), params))
        stream = self.streams[stream_index]
        checked(
            cu.cudaStreamBeginCaptureToGraph(
                stream.cuda_stream,
                params.conditional.phGraph_out[0],
                None,
                None,
                0,
                cu.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed,
            )
        )
        previous = None
        if self.material_streams is not None:
            previous = (self.local.fork, self.local.streams, self.local.done)
            self.local.fork, self.local.streams, self.local.done = (
                self.material_streams[stream_index]
            )
        try:
            with torch.cuda.stream(stream):
                yield int(handle)
        finally:
            if previous is not None:
                self.local.fork, self.local.streams, self.local.done = previous
            checked(cu.cudaStreamEndCapture(stream.cuda_stream))
        checked(
            cu.cudaStreamUpdateCaptureDependencies(
                parent,
                [node],
                None,
                1,
                cu.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies,
            )
        )

    def remaining(self, prepare, solve_finish, maximum):
        self.control(0, maximum)
        if maximum <= 1:
            return
        if not torch.cuda.is_current_stream_capturing():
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
        with self.conditional("While", 0) as loop:
            prepare()
            self.measure_kernel(*self.measure_args)
            with self.conditional("If", 1, lambda h: self.control(1, maximum, h)):
                solve_finish()
            self.control(2, maximum, loop)
