"""Fused DAT preparation matches separately launched production stages."""

from functools import partial
import cuda.bindings.driver as cuda
from cutlass import cute
import numpy as np

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData, SearchData
from vertex_lab.contact.runtime_dat import DATRefinementAlgo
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
    state = DATRefinementAlgo.__new__(DATRefinementAlgo)
    state.integration = IntegrationData()
    state.integration.integers = gpu.ones((worlds, original_ni), dtype=gpu.int32)
    state.integration.scalars = scalars
    state.integration.positions = gpu.zeros((worlds, n, 3))
    state.integration.displacement = gpu.zeros((worlds, n, 3))
    state.integration.factors = gpu.zeros((worlds, n))
    state.integration.status = gpu.ones((worlds, 3), dtype=gpu.int32)
    state.candidates = ContactCandidatesData(
        integers, gpu.empty((worlds, 0, 10)), gpu.empty((worlds, 0, 8)),
        gpu.empty((worlds, 0), dtype=gpu.int32), gpu.zeros((worlds,), dtype=gpu.int32),
    )
    state.iteration = DATIterationData()
    state.iteration.Previous = gpu.zeros((worlds, n+bodies))
    state.iteration.Next = gpu.zeros((worlds, n+bodies))
    state.iteration.Caps = gpu.zeros((worlds, n+bodies))
    state.body = RigidBodyStateData.__new__(RigidBodyStateData)
    state.body.curve = curve
    state.body.factor = gpu.zeros((worlds, bodies))
    state.body.anchor = gpu.zeros((worlds, bodies, 7))
    state.body.motion = gpu.zeros((worlds, bodies, 6))
    state.plane_data = PlaneStateData()
    state.plane_data.table = table
    state.plane_count = 1
    state.search_data = SearchData()
    state.search_data.Sizes = gpu.ones((worlds, 2), dtype=gpu.int32)
    kernels = programs().contact.dat_refine
    initialize = partial(kernels.initialize_dat,
        cute.runtime.from_dlpack(state.candidates.ActiveCount).mark_layout_dynamic(leading_dim=state.candidates.ActiveCount.ndim - 1),
        cute.runtime.from_dlpack(state.integration.integers).mark_layout_dynamic(leading_dim=state.integration.integers.ndim - 1),
        cute.runtime.from_dlpack(state.integration.status).mark_layout_dynamic(leading_dim=state.integration.status.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(leading_dim=state.iteration.Caps.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(leading_dim=state.iteration.Next.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Previous).mark_layout_dynamic(leading_dim=state.iteration.Previous.ndim - 1),
        cute.runtime.from_dlpack(state.search_data.Sizes).mark_layout_dynamic(leading_dim=state.search_data.Sizes.ndim - 1),
        cuda.CUstream(gpu.current_stream().cuda_stream))
    planes = partial(kernels.planes(False),
        cute.runtime.from_dlpack(state.body.anchor).mark_layout_dynamic(leading_dim=state.body.anchor.ndim - 1),
        cute.runtime.from_dlpack(state.body.curve).mark_layout_dynamic(leading_dim=state.body.curve.ndim - 1),
        cute.runtime.from_dlpack(state.body.motion).mark_layout_dynamic(leading_dim=state.body.motion.ndim - 1),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(leading_dim=state.candidates.I.ndim - 1),
        cute.runtime.from_dlpack(state.integration.displacement).mark_layout_dynamic(leading_dim=state.integration.displacement.ndim - 1),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(leading_dim=state.integration.factors.ndim - 1),
        cute.runtime.from_dlpack(state.integration.scalars).mark_layout_dynamic(leading_dim=state.integration.scalars.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(leading_dim=state.iteration.Caps.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(leading_dim=state.iteration.Next.ndim - 1),
        cute.runtime.from_dlpack(state.plane_data.table).mark_layout_dynamic(leading_dim=state.plane_data.table.ndim - 1),
        state.plane_count,
        bodies,
        cuda.CUstream(gpu.current_stream().cuda_stream))
    publish = partial(kernels.publish,
        cute.runtime.from_dlpack(state.body.factor).mark_layout_dynamic(leading_dim=state.body.factor.ndim - 1),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(leading_dim=state.candidates.I.ndim - 1),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(leading_dim=state.integration.factors.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(leading_dim=state.iteration.Next.ndim - 1),
        cuda.CUstream(gpu.current_stream().cuda_stream))
    prepare = partial(kernels.prepare(False),
        cute.runtime.from_dlpack(state.body.anchor).mark_layout_dynamic(leading_dim=state.body.anchor.ndim - 1),
        cute.runtime.from_dlpack(state.body.curve).mark_layout_dynamic(leading_dim=state.body.curve.ndim - 1),
        cute.runtime.from_dlpack(state.body.factor).mark_layout_dynamic(leading_dim=state.body.factor.ndim - 1),
        cute.runtime.from_dlpack(state.body.motion).mark_layout_dynamic(leading_dim=state.body.motion.ndim - 1),
        cute.runtime.from_dlpack(state.candidates.ActiveCount).mark_layout_dynamic(leading_dim=state.candidates.ActiveCount.ndim - 1),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(leading_dim=state.candidates.I.ndim - 1),
        cute.runtime.from_dlpack(state.integration.displacement).mark_layout_dynamic(leading_dim=state.integration.displacement.ndim - 1),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(leading_dim=state.integration.factors.ndim - 1),
        cute.runtime.from_dlpack(state.integration.integers).mark_layout_dynamic(leading_dim=state.integration.integers.ndim - 1),
        cute.runtime.from_dlpack(state.integration.scalars).mark_layout_dynamic(leading_dim=state.integration.scalars.ndim - 1),
        cute.runtime.from_dlpack(state.integration.status).mark_layout_dynamic(leading_dim=state.integration.status.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(leading_dim=state.iteration.Caps.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(leading_dim=state.iteration.Next.ndim - 1),
        cute.runtime.from_dlpack(state.iteration.Previous).mark_layout_dynamic(leading_dim=state.iteration.Previous.ndim - 1),
        cute.runtime.from_dlpack(state.plane_data.table).mark_layout_dynamic(leading_dim=state.plane_data.table.ndim - 1),
        cute.runtime.from_dlpack(state.search_data.Sizes).mark_layout_dynamic(leading_dim=state.search_data.Sizes.ndim - 1),
        32,
        True,
        state.plane_count,
        bodies,
        cuda.CUstream(gpu.current_stream().cuda_stream))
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
