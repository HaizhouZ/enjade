"""Published contacts and BSR incidence vs independent frozen-response oracles."""

import numpy as np

from tests.body.check_rigid import box
from tests.performance.contact_response_reference import response_inputs
from enjade.common import runtime as gpu
from enjade.model.scene import cloth
from enjade.model.primitive import Primitive
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def fixture(analytic, area, height):
    model = cloth(5, size=0.06, height=height, pinned=False, ground=False)
    model.contact.capacity = 1024
    model.contact.reference_area = 1e-4 if area else 0
    rigid = box("static")
    if analytic:
        rigid.primitives = (Primitive.sphere(0.02),)
    model = model.with_bodies([rigid])
    sim = Simulation(model, num_envs=8, cfg=SimulationCfg(sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=True)), cache_capacity=4096,
                     )
    return sim, model


def check_initial_overlap():
    sim, _ = fixture(False, False, 0.5203)
    try:
        sim.step()
    except RuntimeError:
        assert sim.failed
        assert all(int(s.integration.status[0, 2]) & 32 for s in sim.solvers)
    else:
        raise AssertionError("DAT accepted the overlapping initial anchor")


def check(analytic, area):
    # Start outside the 2 mm radius so publication sees an accepted contact.
    sim, model = fixture(analytic, area, 0.525)
    totals = [0, 0, 0]
    for solver in sim.solvers:
        slots = solver.contact
        history = slots.history
        data = solver.assembly.data
        assert isinstance(model.data.vertex_body, gpu.Tensor)
        owners = model.data.vertex_body.numpy()
        def refresh(first, original=solver.refresh_outer, slots=slots, history=history):
            if not area:
                history.data[:, 6:12].fill_(float("nan"))
            original(first)

        def compare(first, solver=solver, slots=slots, history=history, data=data,
                    owners=owners, original=solver.assemble_outer):
            # FB publishes after bulk compliance is available, inside assembly.
            original(first)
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
            births = int(history.control[0, 2])
            totals[0] += count
            totals[1] += births
            totals[2] += count - births

        solver.refresh_outer = refresh
        solver.assemble_outer = compare
    for _ in range(16):
        sim.step()
    assert all(value > 0 for value in totals), totals
    for solver in sim.solvers:
        assert not solver.assembly.data.diagnostic.numpy().any()
    print(dict(analytic=analytic, area=area, worlds=8, checked=totals[0],
               births=totals[1], survivors=totals[2]), flush=True)


if __name__ == "__main__":
    check_initial_overlap()
    for analytic in (False, True):
        for area in (False, True):
            check(analytic, area)
