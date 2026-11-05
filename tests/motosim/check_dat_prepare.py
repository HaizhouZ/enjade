"""Fused DAT preparation matches separately launched production stages."""

import numpy as np

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, SearchData
from vertex_lab.contact.dat_refine import DATCandidateDetectionAlgo
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData


def check(worlds):
    n, bodies, ni, original_ni, nf = 8, 1, 1364236, 53516, 69716
    integers = gpu.zeros((worlds, ni), dtype=gpu.int32)
    integers[:, Field.vertex_body] = 64
    integers[:, 64:64+n] = 0
    integers[:, Field.reference] = 64
    integers[:, Field.dat_gamma] = 100
    scalars = gpu.zeros((worlds, nf))
    scalars[:, 100] = 0.85
    curve = gpu.zeros((worlds, n, 5))
    for w in range(worlds):
        for v in range(n):
            scalars[w, 64 + 3 * v + 2] = 0.01 * (v + 1)
            curve[w, v, 2] = -0.1 * (w + 1)
            curve[w, v, 3] = 0.03 * (v + 1)
    table = gpu.zeros((worlds, 1, 22))
    table[:, 0, 2] = 1
    state = DATCandidateDetectionAlgo.__new__(DATCandidateDetectionAlgo)
    state.integration = IntegrationData(
        integers=gpu.ones((worlds, original_ni), dtype=gpu.int32),
        scalars=scalars, positions=gpu.zeros((worlds, n, 3)),
        displacement=gpu.zeros((worlds, n, 3)), factors=gpu.zeros((worlds, n)),
        status=gpu.ones((worlds, 3), dtype=gpu.int32),
    )
    state.candidates = ContactCandidatesData(integers, None, None, None,
                                            gpu.zeros((worlds,), dtype=gpu.int32))
    state.iteration = DATIterationData()
    state.iteration.Previous = gpu.zeros((worlds, n+bodies))
    state.iteration.Next = gpu.zeros((worlds, n+bodies))
    state.iteration.Caps = gpu.zeros((worlds, n+bodies))
    state.body = RigidBodyStateData.__new__(RigidBodyStateData)
    state.body.curve = curve
    state.body.factor = gpu.zeros((worlds, bodies))
    state.body.anchor = gpu.zeros((worlds, bodies, 7))
    state.body.motion = gpu.zeros((worlds, bodies, 6))
    state.plane_data = PlaneStateData(table=table)
    state.plane_count = 1
    state.search_data = SearchData()
    state.search_data.Sizes = gpu.ones((worlds, 2), dtype=gpu.int32)
    kernels = programs().contact.dat_refine
    initialize = kernels.bind_kernel_initialize_dat(state)
    planes = kernels.bind_kernel_planes(state, False)
    publish = kernels.bind_kernel_publish(state, False)
    prepare = kernels.bind_kernel_prepare(state, 32, True, False)
    outputs = (state.iteration.Previous, state.iteration.Next, state.iteration.Caps,
               state.integration.factors, state.body.factor, state.candidates.ActiveCount,
               state.integration.integers, state.integration.status, state.search_data.Sizes)
    saved = [x.clone() for x in outputs]
    initialize()
    planes()
    publish()
    reference = [x.clone() for x in outputs]
    for x, old in zip(outputs, saved):
        x.copy_(old)
    prepare()
    for x, expected in zip(outputs, reference):
        np.testing.assert_allclose(x.numpy(), expected.numpy(), rtol=0, atol=0)
    assert (state.body.factor.numpy() > 0).all() and (state.body.factor.numpy() < 1).all()
    if worlds > 1:
        assert np.unique(state.body.factor.numpy()).size == worlds
    integers[:, Field.rigid_dat_disabled] = 1
    prepare()
    np.testing.assert_array_equal(state.body.factor.numpy(), 1)
    integers[:, 64:64+n] = -1
    integers[:, Field.soft_vertex_count] = n
    state.integration.displacement[:, :, 2] = -0.2
    prepare()
    assert (state.integration.factors.numpy() > 0).all()
    assert (state.integration.factors.numpy() < 1).all()
    print(f"PASS W{worlds}: fused/separate packed stride, rigid switch and soft plane")


if __name__ == '__main__':
    for worlds in (1, 8):
        check(worlds)
