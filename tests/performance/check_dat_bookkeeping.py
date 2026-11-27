"""Exact DAT initialization, publication and contact reset across world strides."""

import numpy as np
from cuda.bindings import driver as cuda
from cutlass import cute

from tests.motosim.dat_fixture import propagation
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.contact.runtime import ContactAlgo
from vertex_lab.contact.data import ContactCandidatesData, ContactHistoryData, DATIterationData, SearchData
from vertex_lab.contact.runtime_dat import DATRefinementAlgo
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData


def run(worlds, n):
    cap, bodies = 32, 2
    header = max(f for f in vars(Field).values() if isinstance(f, int)) + 1
    ni, nf, extent = header + n, 8, n + bodies
    integers = rt.zeros((worlds, ni), dtype=rt.int32)
    scalars = rt.full((worlds, nf), 0.5)
    counts = rt.full((worlds, 3), 7, dtype=rt.int32)
    sizes = rt.full((worlds, 2), 7, dtype=rt.int32)
    previous, next_, caps = (rt.full((worlds, extent), 0.5) for _ in range(3))
    factors = rt.full((worlds, n), 0.5)
    body_factors = rt.full((worlds, bodies), 0.5)
    active_count = rt.full((worlds,), 7, dtype=rt.int32)
    acceptance = DATRefinementAlgo.__new__(DATRefinementAlgo)
    acceptance.integration = IntegrationData()
    acceptance.integration.integers, acceptance.integration.scalars = integers, scalars
    acceptance.integration.positions = rt.zeros((worlds, n, 3))
    acceptance.integration.factors, acceptance.integration.status = factors, counts
    acceptance.candidates = ContactCandidatesData(
        integers, rt.zeros((worlds, cap, 10)), rt.full((worlds, cap, 8), 0.5),
        rt.zeros((worlds, cap), dtype=rt.int32), active_count,
    )
    acceptance.iteration = DATIterationData()
    acceptance.iteration.Previous, acceptance.iteration.Next, acceptance.iteration.Caps = previous, next_, caps
    acceptance.search_data = SearchData()
    acceptance.search_data.Sizes, acceptance.search_data.capacity = sizes, cap
    acceptance.body = RigidBodyStateData.__new__(RigidBodyStateData)
    acceptance.body.factor = body_factors
    kernels = programs().contact.dat_refine
    kernels.initialize_dat(
        cute.runtime.from_dlpack(active_count).mark_layout_dynamic(leading_dim=0),
        cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(counts).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(caps).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(next_).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(previous).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(sizes).mark_layout_dynamic(leading_dim=1),
        cuda.CUstream(rt.current_stream().cuda_stream))
    np.testing.assert_array_equal(counts.numpy()[:, :2], 0)
    np.testing.assert_array_equal(counts.numpy()[:, 2], 7)
    np.testing.assert_array_equal(sizes.numpy(), 0)
    np.testing.assert_array_equal(previous.numpy(), 0)
    np.testing.assert_array_equal(next_.numpy(), 1)
    np.testing.assert_array_equal(caps.numpy(), 1)
    np.testing.assert_array_equal(active_count.numpy(), 0)
    np.testing.assert_array_equal(integers[:, Field.contact_count].numpy(), 0)
    np.testing.assert_array_equal(integers[:, Field.candidate_count].numpy(), 0)
    counts[:, 0] = cap + 5
    kernels.header(cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=1),
                   cute.runtime.from_dlpack(counts).mark_layout_dynamic(leading_dim=1),
                   cap, cuda.CUstream(rt.current_stream().cuda_stream))
    np.testing.assert_array_equal(integers[:, Field.candidate_count].numpy(), cap)
    values = dict(I=integers, F=scalars, Coefficients=acceptance.candidates.Coefficients,
                  Previous=previous, Next=next_, Caps=caps, Active=acceptance.candidates.Active,
                  ActiveCount=active_count, Factors=factors, BodyFactors=body_factors,
                  Count=counts, jobs=8)
    for passes in (1, 2, 8):
        previous.zero_()
        call, _ = propagation(values, passes)
        call()
        np.testing.assert_array_equal(previous.numpy(), 0 if passes == 1 else caps.numpy())
        np.testing.assert_array_equal(next_.numpy(), caps.numpy())
        np.testing.assert_array_equal(factors.numpy(), caps.numpy()[:, :n])
        np.testing.assert_array_equal(body_factors.numpy(), caps.numpy()[:, n:])
        np.testing.assert_array_equal(integers[:, Field.candidate_count].numpy(), cap)

    contact = ContactAlgo.__new__(ContactAlgo)
    contact.integration = acceptance.integration
    contact.integration.trial = contact.integration.positions
    contact.history = ContactHistoryData.__new__(ContactHistoryData)
    contact.history.control = rt.full((worlds, 4), 7, dtype=rt.int32)
    contact.history.rows = rt.empty((worlds, cap), dtype=rt.int32)
    contact.history.control[0, 0] = 2147483647
    contact.history.numeric_slots = rt.full((worlds, cap+1), 7, dtype=rt.int32)
    contact.history.numeric_counts = rt.full((worlds, n+1), 7, dtype=rt.int32)
    contact.degrees = rt.full((worlds, n+1), 7, dtype=rt.int32)
    contact.cursor = rt.full((worlds, n), 7, dtype=rt.int32)
    contact.jobs = 1
    counts[:, 2] = 8
    sizes.fill_(19)
    programs().contact.contact_area.clear_reset(
        cute.runtime.from_dlpack(contact.cursor).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.degrees).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.history.control).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.history.numeric_counts).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.history.numeric_slots).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.history.rows).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(counts).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(contact.integration.trial).mark_layout_dynamic(leading_dim=2),
        contact.jobs, cuda.CUstream(rt.current_stream().cuda_stream))
    np.testing.assert_array_equal(counts.numpy()[:, :2], 0)
    assert int(contact.history.control[0, 0].item()) == 2147483647
    np.testing.assert_array_equal(contact.history.control.numpy()[1:, 0], 8)
    np.testing.assert_array_equal(contact.history.control.numpy()[:, 1], 7)
    np.testing.assert_array_equal(contact.history.control.numpy()[:, 2:], 0)
    np.testing.assert_array_equal(contact.degrees.numpy(), 0)
    np.testing.assert_array_equal(contact.cursor.numpy(), 0)
    np.testing.assert_array_equal(contact.history.numeric_counts.numpy(), 0)
    np.testing.assert_array_equal(contact.history.numeric_slots.numpy()[:, cap], 0)
    assert int(counts[0, 2].item()) == 10
    np.testing.assert_array_equal(counts.numpy()[1:, 2], 8)
    np.testing.assert_array_equal(sizes.numpy(), 19)
    print(f"PASS packed W{worlds}, N{n}: exact init/accept/clear; overflow and cache preserved", flush=True)


if __name__ == "__main__":
    for worlds, n in ((1, 129), (8, 129), (8, 2025)):
        run(worlds, n)
