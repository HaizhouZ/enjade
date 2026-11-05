"""Probe the response law separately from fused publication and slot mutation.

Mathematical plane-force checks live in check_contact_normal.py. This probe
checks publication against the same law without reintroducing a runtime kernel.
"""

import numpy as np
import tilelang.language.common as T

from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.common.math import sym_index
from vertex_lab.contact.contact_area import ContactAlgo
from vertex_lab.model.body_math import relative_position


@jit
def response_probe(n, cap, bodies, fields):
    contact = ContactAlgo.__new__(ContactAlgo)

    @T.prim_func
    def main(
        Q: T.Tensor((n, 3), "float32"),
        Pose: T.Tensor((1, bodies, 7), "float32"),
        Ids: T.Tensor((1, 4, cap), "int32"),
        Weights: T.Tensor((1, 4, cap), "float32"),
        Data: T.Tensor((1, fields, cap), "float32"),
        State: T.Tensor((1, cap, 8), "float32"),
        Area: T.Tensor((cap,), "float32"),
        Out: T.Tensor((cap, 14), "float32"),
    ):
        with T.Kernel(T.ceildiv(cap, 128), threads=128) as block:
            for lane in T.Parallel(128):
                slot = block * 128 + lane
                if slot < cap:
                    x = T.alloc_local((3,), "float32")
                    data = T.alloc_local((16,), "float32")
                    state = T.alloc_local((4,), "float32")
                    response = T.alloc_local((5,), "float32")
                    relative_position(Data, Pose, Q, Ids, Weights, 0, slot, x)
                    for k in T.unroll(16):
                        data[k] = Data[0, k, slot]
                    for k in T.unroll(3):
                        data[3 + k] = State[0, slot, 4 + k]
                    for k in T.unroll(4):
                        state[k] = State[0, slot, k]
                    contact.evaluate_response_values(
                        x, data, state, State[0, slot, 7], response
                    )
                    for k in T.unroll(5):
                        response[k] *= Area[slot]
                        Out[slot, 9 + k] = response[k]
                    for k in T.unroll(3):
                        Out[slot, k] = response[k]
                        for j in T.unroll(k, 3):
                            Out[slot, 3 + sym_index(k, j, 3)] = T.ieee_fmaf(
                                response[4],
                                data[3 + k] * data[3 + j],
                                response[3] if k == j else T.float32(0),
                            )

    return main


def response_inputs(solver, world=0):
    slots = solver.contact
    history = slots.history
    count = int(solver.integration.status[world, 1])
    live = history.rows.numpy()[world, :count].astype(np.int64)
    pose = slots.trial_pose[world : world + 1]
    cap = history.ids.shape[2]
    output = gpu.zeros((cap, 14))
    area = slots.area_weight[world] if slots.area_enabled else gpu.ones((cap,))
    response_probe(solver.integration.trial.shape[1], cap, pose.shape[1], history.data.shape[1])(
        solver.integration.trial[world], pose,
        history.ids[world : world + 1], history.weights[world : world + 1],
        history.data[world : world + 1], history.state[world : world + 1],
        area, output,
    )
    return live, output.numpy()[live, :9]
