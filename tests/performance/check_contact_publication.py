"""Published contacts and BSR incidence vs independent frozen-response oracles."""

import numpy as np

from tests.body.check_rigid import box
from tests.performance.contact_response_reference import response_inputs
from vertex_lab.model.scene import cloth
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import Simulation, SolverSettings


def check(analytic, area):
    model = cloth(5, size=0.06, height=0.5203, pinned=False, ground=False)
    model.contact.capacity = 1024
    model.contact.reference_area = 1e-4 if area else 0
    rigid = box("static")
    if analytic:
        rigid.primitives = [Primitive.sphere(0.02)]
    model = model.with_bodies([rigid])
    sim = Simulation([model] * 8, sweeps=3, cache_capacity=4096,
                     solver_options=SolverSettings(inner=5, residual_forwarding=True))
    totals = [0, 0, 0]
    for solver in sim.solvers:
        slots = solver.contact
        history = slots.history
        data = solver.assembly.data
        owners = model.data.vertex_body.numpy()
        originals = solver.refresh_calls

        def compare(first, solver=solver, slots=slots, history=history, data=data,
                    owners=owners, originals=originals):
            if not area:
                slots.response.fill_(float("nan"))
                history.data[:, 6:12].fill_(float("nan"))
            for call in originals[first]:
                call()
            cap = history.ids.shape[2]
            count = int(solver.integration.status[0, 1])
            live = history.rows.numpy()[0, :count].astype(np.int64)
            ids = history.ids.numpy()[0][:, live].T
            keys = history.keys.numpy()[0]
            assert len(set(map(tuple, keys[:, live].T))) == count
            sources = [[] for _ in range(data.geometry_n)]
            for slot, corners in zip(live.tolist(), ids):
                for corner, vertex in enumerate(corners):
                    if vertex >= 0:
                        sources[vertex].append(slot * 4 + corner)
            offsets = solver.assembly.local.contact_offsets.numpy()[0]
            ends = data.contact_ends.numpy()[0]
            entries = data.contact_sources.numpy()[0]
            for vertex, codes in enumerate(sources):
                expected = sorted(codes, key=lambda code: (*keys[:, code // 4], code % 4))
                assert entries[offsets[vertex]:ends[vertex]].tolist() == expected
            # Each live contact's complete soft/rigid coupling must occur in the bitset.
            bits = data.bits.numpy().view(np.uint32)
            expected_bits = np.zeros_like(bits)
            parts = data.body_dofs // 3
            material_rows = solver.assembly.material.rows.numpy()
            material_columns = solver.assembly.material.columns.numpy()
            for row in range(bits.shape[0]):
                peers = (material_columns[material_rows[row]:material_rows[row + 1]]
                         if row < data.soft else
                         range(data.soft + parts * ((row - data.soft) // parts),
                               data.soft + parts * ((row - data.soft) // parts + 1)))
                for column in peers:
                    if column != row or row >= data.soft:
                        expected_bits[row, column // 32] |= np.uint32(1) << np.uint32(column % 32)
            for corners in ids:
                nodes = set()
                for vertex in corners:
                    if vertex >= 0:
                        body = owners[vertex]
                        if body < 0:
                            nodes.add(int(vertex))
                        else:
                            nodes.update(data.soft + parts * int(body) + k for k in range(parts))
                for row in nodes:
                    for col in nodes:
                        if row != col or row >= data.soft:
                            expected_bits[row, col // 32] |= np.uint32(1) << np.uint32(col % 32)
            np.testing.assert_array_equal(bits, expected_bits)
            reference_rows, expected = response_inputs(solver)
            np.testing.assert_array_equal(reference_rows, live)
            np.testing.assert_allclose(slots.inputs.numpy()[0, live, 8:17], expected,
                                       rtol=2e-5, atol=2e-5)
            if not area:
                assert np.isnan(history.data[0, 6:12].numpy()).all()
                assert np.isnan(slots.response.numpy()[0][:, live]).all()
            births = int(history.control[0, 2])
            totals[0] += count
            totals[1] += births
            totals[2] += count - births

        solver.refresh_calls = ((lambda c=compare: c(0),), (lambda c=compare: c(1),))
    for _ in range(16):
        sim.step()
    assert all(value > 0 for value in totals), totals
    for solver in sim.solvers:
        assert not solver.assembly.data.diagnostic.numpy().any()
    print(dict(analytic=analytic, area=area, worlds=8, checked=totals[0],
               births=totals[1], survivors=totals[2]), flush=True)


if __name__ == "__main__":
    for analytic in (False, True):
        for area in (False, True):
            check(analytic, area)
