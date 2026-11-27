"""Probe the response law separately from fused publication and slot mutation.

Mathematical plane-force checks live in check_contact_normal.py. This probe
checks publication against the same law without reintroducing a runtime kernel.
"""

import numpy as np
import cutlass
from cutlass import cute

import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact_area import _evaluate_response_values
from vertex_lab.model.body_math import relative_position


@cute.kernel
def _response_probe(Q: cute.Tensor, Pose: cute.Tensor, Ids: cute.Tensor,
                    Weights: cute.Tensor, Data: cute.Tensor, State: cute.Tensor,
                    Area: cute.Tensor, Rows: cute.Tensor, Out: cute.Tensor, Compliance: cute.Tensor,
                    Tangent: cute.Tensor, form: cutlass.Constexpr):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(Out, mode=[0]):
        slot = cutlass.Int32(Rows[row])
        area = cutlass.Float32(Area[slot])
        x = cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
        data = cute.make_rmem_tensor(cute.make_ordered_layout((16,), order=(0,)), cutlass.Float32)
        state = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
        relative_position(Data, Pose, Q, Ids, Weights, 0, slot, x)
        for k in cutlass.range_constexpr(16):
            data[k] = Data[0, k, slot]
        for k in cutlass.range_constexpr(3):
            data[3 + k] = State[0, slot, 4 + k]
        for k in cutlass.range_constexpr(4):
            state[k] = State[0, slot, k]
        response = cute.make_rmem_tensor(cute.make_layout((9,)), cutlass.Float32)
        response.fill(0.0)
        compliance = cutlass.Float32(Compliance[slot])
        if compliance > 0 and area > 0:
            tangent = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            for k in cutlass.range_constexpr(2):
                tangent[k] = Tangent[slot, k]
            _evaluate_response_values(x, data, state, State[0, slot, 7], response,
                                      form, compliance, tangent)
        for k in cutlass.range_constexpr(9):
            Out[row, k] = response[k] * area


@cute.jit
def response_probe(Q: cute.Tensor, Pose: cute.Tensor, Ids: cute.Tensor,
                   Weights: cute.Tensor, Data: cute.Tensor, State: cute.Tensor,
                   Area: cute.Tensor, Rows: cute.Tensor, Out: cute.Tensor, Compliance: cute.Tensor,
                   Tangent: cute.Tensor, form: cutlass.Constexpr, stream: cuda.CUstream):
    _response_probe(Q, Pose, Ids, Weights, Data, State, Area, Rows, Out, Compliance, Tangent, form).launch(
        grid=[(cute.size(Out, mode=[0]) + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream
    )


def response_inputs(solver, world=0):
    slots = solver.contact
    history = slots.history
    count = int(solver.integration.status[world, 1])
    live = history.rows.numpy()[world, :count].astype(np.int64)
    pose = slots.trial_pose[world : world + 1]
    cap = history.ids.shape[2]
    if count == 0:
        return live, np.empty((0, 9), dtype=np.float32)
    output = gpu.empty((count, 9))
    area = slots.area_weight[world] if slots.area_enabled else gpu.ones((cap,))
    response_probe(
        solver.integration.trial[world].as_cute(1), pose.as_cute(2),
        history.ids[world : world + 1].as_cute(2), history.weights[world : world + 1].as_cute(2),
        history.data[world : world + 1].as_cute(2), history.state[world : world + 1].as_cute(2),
        area.as_cute(0), history.rows[world].as_cute(0), output.as_cute(1),
        slots.compliance[world].as_cute(0), slots.tangent_compliance[world].as_cute(1),
        int(solver.integration.integers[world, Field.contact_normal_form]), gpu.current_stream().native_handle,
    )
    return live, output.numpy()
