from dataclasses import dataclass
from typing import Any

"""CPU/GPU quadrature oracles independent of contact search."""

# ruff: noqa: E402, E741
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.aot.dispatch import programs

sys.path.insert(0, ".")
import numpy as np

from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.contact.runtime import ContactAlgo
from vertex_lab.contact.data import ContactHistoryData
from vertex_lab.solver.data import AssemblyData, IntegrationData
from vertex_lab.model.cloth import rectangular_cloth_mesh
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.scene import ContactSettings
from vertex_lab.model.mesh import incidence


@dataclass
class PcgFixture:
    diagnostic: Any
    residual_forwarding: Any
    body_owner: Any
    assembly: Any


def fixture(duplicate):
    n = 8
    cap = 8
    ids = np.full((cap, 4), -1, np.int32)
    weights = np.zeros((cap, 4), np.float32)
    normal = np.zeros((cap, 3), np.float32)
    specs = [
        ([0, 4], [1, -1], [0, 0, 1]),
        ([0, 6], [1, -1], [0, 0, 1]),
        ([0, 4], [1, -1], [0, 0, -1]),
        ([1, 2], [1, -1], [0, 0, 1]),
        ([5, 0, 1, 3], [1, -0.2, -0.3, -0.5], [0, 0, 1]),
    ]
    if duplicate:
        specs.append(specs[0])
    count = len(specs)
    for r, (v, w, norm) in enumerate(specs):
        ids[r, : len(v)] = v
        weights[r, : len(v)] = w
        normal[r] = norm
    tri = np.array([[0, 1, 3], [0, 3, 2]], np.int32)
    to, ti = (v.numpy() for v in incidence(tri, n))
    co, ci = (v.numpy() for v in incidence(ids[:count], n))
    slots = np.array([6, 1, 7, 2, 4, 0, 5, 3], np.int32)
    ci = 4 * slots[ci // 4] + ci % 4
    area = np.array([2, 1, 1, 2, 1, 1, 1, 1], np.float32)
    component = np.array([0, 0, 0, 0, 1, 1, 2, 2], np.int32)
    layout = np.zeros(64, np.int32)
    ints = list(layout)
    offset = len(layout)
    for key, arr in [
        (Field.tri_indices, tri),
        (Field.tri_offsets, to),
        (Field.tri_inc, ti),
        (Field.contact_offsets, co),
        (Field.contact_inc, ci),
        (Field.contact_component, component),
    ]:
        layout[key] = offset
        ints.extend(arr.ravel())
        offset += arr.size
    layout[Field.body_count] = 2
    layout[Field.soft_vertex_count] = 4
    layout[Field.contact_area_enabled] = 1
    layout[Field.contact_area] = 0
    q = np.zeros((n, 3), np.float32)
    q[:4] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    # Independent grouping oracle: this fixture's material normals are +z.
    groups = {}
    own = []
    for r in range(count):
        corners = []
        both = any(
            ids[r, c] < 4 and ids[r, c] >= 0 and weights[r, c] > 0 for c in range(4)
        ) and any(
            ids[r, c] < 4 and ids[r, c] >= 0 and weights[r, c] < 0 for c in range(4)
        )
        for c in range(4):
            v = ids[r, c]
            w = weights[r, c]
            if not 0 <= v < 4 or w == 0:
                continue
            other = [
                component[ids[r, j]]
                for j in range(4)
                if ids[r, j] >= 0 and weights[r, j] * w < 0
            ]
            assert len(set(other)) == 1
            group = (v, other[0], bool(normal[r, 2] * w >= 0))
            groups[group] = groups.get(group, 0) + abs(w)
            corners.append((group, abs(w), 0.5 if both else 1.0))
        own.append(corners)
    expected = np.array(
        [
            sum(area[g[0]] * w * factor / groups[g] for g, w, factor in corners)
            for corners in own
        ]
    )
    # Slot IDs are sparse and reordered: current row extent is not a slot bound.
    ids, weights, normal = [x[np.argsort(slots)] for x in (ids, weights, normal)]
    ints[: len(layout)] = layout
    I = rt.tensor(np.array(ints, np.int32)[None], device="cuda")
    F = rt.tensor(area[None], device="cuda")
    history = np.zeros((1, cap, 8), np.float32)
    history[0, :, 4:7] = normal
    rows = slots[None]
    counts = np.array([[0, count, 0]], np.int32)
    response = rt.ones((1, 5, cap), device="cuda")
    actual = rt.zeros((1, cap), device="cuda")
    inputs = rt.full((1, cap, 20), float("nan"), device="cuda")
    sources = np.zeros((1, 8 * cap), np.int32)
    sources[0, : len(ci)] = ci
    contact = ContactAlgo.__new__(ContactAlgo)
    contact.integration = IntegrationData(
        integers=I, scalars=F, positions=rt.tensor(q[None], device="cuda"),
        anchor=rt.tensor(q[None], device="cuda"),
        status=rt.tensor(counts, device="cuda"),
    )
    contact.history = ContactHistoryData.__new__(ContactHistoryData)
    contact.history.ids = rt.tensor(ids.T[None].copy(), device="cuda")
    contact.history.weights = rt.tensor(weights.T[None].copy(), device="cuda")
    contact.history.state = rt.tensor(history, device="cuda")
    contact.history.rows = rt.tensor(rows, device="cuda")
    contact.history.numeric_slots = rt.zeros((1, cap + 1), dtype=rt.int32, device="cuda")
    contact.assembly_data = AssemblyData(
        contact_sources=rt.tensor(sources, dtype=rt.int32, device="cuda"),
        contact_ends=rt.tensor(co[None, 1:], dtype=rt.int32, device="cuda"),
    )
    contact.response = response
    contact.area_weight = actual
    contact.inputs = inputs
    contact.area_jobs = max(1, min((cap + 127) // 128, (n + 127) // 128))
    programs().contact.contact_area.bind_kernel_contact_area(contact)()
    result = actual.numpy()[0, slots[:count]]
    np.testing.assert_allclose(result, expected, rtol=2e-6)
    np.testing.assert_allclose(
        response.numpy()[0][:, slots[:count]],
        np.broadcast_to(expected, (5, count)),
        rtol=2e-6,
    )
    np.testing.assert_array_equal(response.numpy()[0][:, slots[count:]], 1)
    packed = inputs.numpy()[0]
    active = slots[:count]
    np.testing.assert_array_equal(packed[active, :4].view(np.int32), ids[active])
    np.testing.assert_array_equal(packed[active, 4:8], weights[active])
    np.testing.assert_array_equal(packed[active, 8:11], response.numpy()[0, :3, active])
    k = np.zeros((count, 6), np.float32)
    k[:, [0, 3, 5]] = result[:, None]
    k[:, 5] += result
    np.testing.assert_array_equal(packed[active, 11:17], k)
    assert np.isnan(packed[slots[count:], :17]).all()
    return result


def check_response_order():
    from unittest.mock import MagicMock

    from vertex_lab.solver.pcg_step import PCGAlgo

    calls = []

    def work(name):
        tensor = MagicMock()
        tensor.__getitem__.return_value = tensor
        tensor.zero_.side_effect = lambda: calls.append(name)
        return tensor

    assembly = PcgFixture(
        diagnostic=work("diagnostic"),
        residual_forwarding=True,
        body_owner=None,
        assembly=lambda: calls.append("assembly"),
    )
    owner = PcgFixture(
        diagnostic=None,
        residual_forwarding=True,
        body_owner=work("history"),
        assembly=assembly,
    )
    PCGAlgo.initialize(owner)
    assert calls == ["diagnostic"]
    print("PASS PCG initialization leaves assembly and published response unchanged")



def main():
    masses = []
    for grid in [5, 11, 21]:
        q, t = rectangular_cloth_mesh((0, 0, 0), n=grid, size=0.1)
        m = ShellMaterial().create_model(
            q, t, contact=ContactSettings(reference_area=25e-6)
        )
        a, c = (v.numpy() for v in m.contact_areas()[:2])
        masses.append(a.sum() * m.contact.reference_area)
        cm = m.to_length_unit("cm")
        ac, cc = (v.numpy() for v in cm.contact_areas()[:2])
        np.testing.assert_allclose(a, ac, rtol=3e-6)
        np.testing.assert_array_equal(c, cc)
    np.testing.assert_allclose(masses, 0.01, rtol=2e-6)
    before = fixture(False)
    after = fixture(True)
    np.testing.assert_allclose(before.sum(), after.sum(), rtol=2e-6)
    np.testing.assert_allclose(before[0], after[0] + after[-1], rtol=2e-6)
    np.testing.assert_allclose(before[1:], after[1:-1], rtol=2e-6)
    print(
        "PASS rest area refinement/units; GPU partition vs independent oracle; duplicate conservation; separate opponents/sides; soft-soft half weighting; force and Hessian scaling"
    )


# The plane path does not use the mesh-contact response buffer. Verify its
# actual force/Hessian macro independently, including a nonzero multiplier.
import tilelang.language.common as T

from vertex_lab.aot.backend import jit
from vertex_lab.common.math import sym_index



from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.model.body import (
    RigidBodySystemAlgo, RigidBodyStateData,
    chunk_worlds, n as body_n, chunk_ni, chunk_nf, chunk_bodies,
    plane_storage, plane_vertices, plane_channels,
)


def rigid_plane_context(I, F, Q, state, active, depth, table, pose, tangent):
    body = RigidBodySystemAlgo.__new__(RigidBodySystemAlgo)
    body.integration = IntegrationData(integers=I, scalars=F, positions=Q)
    body.data = RigidBodyStateData.__new__(RigidBodyStateData)
    body.data.trial = pose
    body.data.points = None
    body.data.plane_tangent = tangent
    body.plane_data = PlaneStateData(state=state, active=active, depth=depth, table=table)
    body.planes = 1
    body.soft_n = 0
    return body


@jit
def plane_program():
    @T.prim_func
    def main(
        I: T.Tensor((chunk_worlds, chunk_ni), "int32"),
        F: T.Tensor((chunk_worlds, chunk_nf), "float32"),
        Q: T.Tensor((chunk_worlds, body_n, 3), "float32"),
        State: T.Tensor((plane_storage, body_n, 4, chunk_worlds), "float32"),
        Active: T.Tensor((plane_storage, body_n, chunk_worlds), "int32"),
        Depth: T.Tensor((plane_storage, body_n, chunk_worlds), "float32"),
        Table: T.Tensor((chunk_worlds, plane_storage, 22), "float32"),
        Pose: T.Tensor((chunk_worlds, chunk_bodies, 7), "float32"),
        Tangent: T.Tensor((chunk_worlds, plane_vertices, plane_channels), "float32"),
        Out: T.Tensor((body_n, 12), "float32"),
    ):
        body = rigid_plane_context(I, F, Q, State, Active, Depth, Table, Pose, Tangent)
        with T.Kernel(T.ceildiv(body_n, 32), threads=32) as block:
            for lane in T.Parallel(32):
                v = block * 32 + lane
                if v < body_n:
                    accum = T.alloc_local((27,), "float32")
                    for i in T.unroll(27):
                        accum[i] = 0
                    body.plane(v, 0, 0, accum, False)
                    for i in T.unroll(3):
                        Out[v, i] = accum[i]
                        for j in T.unroll(3):
                            Out[v, 3 + 3 * i + j] = Tangent[0, v, sym_index(i, j, 3)]
    return main


def plane_probe(n, layout, f, q, state, active, depth, table, out):
    integers = rt.tensor(np.array(layout, np.int32)[None])
    pose = rt.zeros((1, 1, 7))
    tangent = rt.zeros((1, n, 6))
    plane_program()(integers, f.view(1, 4*n), q.view(1, n, 3), state, active,
                    depth, table, pose, tangent, out)

def check_plane():
    totals = []
    for grid in [2, 5]:
        q, t = rectangular_cloth_mesh((0, 0, 0), n=grid, size=0.1)
        m = ShellMaterial().create_model(
            q, t, contact=ContactSettings(reference_area=25e-6)
        )
        area, _ = (v.numpy() for v in m.contact_areas()[:2])
        n = len(q)
        layout = [0] * 64
        layout[Field.contact_area] = 3 * n
        layout[Field.contact_area_enabled] = 1
        q = q.numpy()
        f = np.r_[q.astype(np.float32).ravel(), area]
        x = q.astype(np.float32)
        x[:, 2] = -0.0001
        st = np.zeros((1, n, 4, 1), np.float32)
        st[0, :, 2, 0] = 0.01
        st[0, :, 3, 0] = 1600
        table = np.zeros((1, 1, 22), np.float32)
        table[0, 0, 2] = 1
        table[0, 0, 21] = 1
        out = rt.zeros((n, 12), device="cuda")
        plane_probe(n, tuple(layout),
            rt.tensor(f, device="cuda"),
            rt.tensor(x, device="cuda"),
            rt.tensor(st, device="cuda"),
            rt.ones((1, n, 1), device="cuda", dtype=rt.int32),
            rt.zeros((1, n, 1), device="cuda"),
            rt.tensor(table, device="cuda"),
            out,
        )
        result = out.numpy()
        np.testing.assert_allclose(result[:, 2], area * 0.17, rtol=2e-6)
        np.testing.assert_allclose(result[:, 11], area * 1600, rtol=2e-6)
        totals.append(result[:, 2].sum())
    np.testing.assert_allclose(totals, [68, 68], rtol=2e-6)
    print(
        "PASS actual plane macro: area-weighted multiplier, force and Hessian; total force invariant on 2x2/5x5 grids"
    )


if __name__ == "__main__":
    main()
    check_plane()
    check_response_order()
