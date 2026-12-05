"""Native contact Jacobian reduction against assembled generalized columns."""
import numpy as np
from solver_helpers import probe_library
from cutlass import cute
import cuda.bindings.driver as cuda
from enjade.common import runtime as gpu
from enjade.common.fields import Field


def check(dofs):
    rng = np.random.default_rng(167+dofs)
    count, soft = 96, (6 if dofs else 12)
    width = 3*soft+2*dofs
    bulk = np.exp(rng.uniform(2, 10, (2, width))).astype("float32")
    bulk[:, 3:6] = 0  # Prescribed soft vertex.
    if dofs:
        bulk[1, 3*soft+dofs:] = 0  # Prescribed second body in one world.
    pose = rng.normal(size=(2, 2, 7)).astype("float32")
    basis = rng.normal(size=(2, 2, 12, 12)).astype("float32")
    ids = rng.integers(-1, 12, (count, 4), dtype=np.int32)
    x = rng.normal(size=(count, 31)).astype("float32")
    x[:, 4:7] /= np.linalg.norm(x[:, 4:7], axis=1)[:, None]
    ids[:3] = [[0, 0, -1, -1], [6, 6, -1, -1], [6, 7, 8, 0]]
    x[:2, :4] = [1, -1, 0, 0]
    x[:2, 10:13] = x[:2, 7:10]
    x[:2, 22:25] = x[:2, 19:22]
    layout = np.zeros((2, 77), np.int32)
    layout[:, Field.vertex_body] = 65
    layout[:, Field.soft_vertex_count] = soft
    layout[:, 65:] = [-1]*6+[0]*3+[1]*3
    out = gpu.zeros((2, count))
    fields = [gpu.tensor(a) for a in (layout, bulk, pose, basis)]
    fields += [gpu.zeros((2, 12, 3)), gpu.tensor(ids), gpu.tensor(x), out]
    tensors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim - 1) for t in fields]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    module = probe_library()
    kernel = module[f"probe_{dofs}"]
    kernel(*tensors, stream)
    expected = np.zeros((2, count))
    separate = np.zeros_like(expected)
    for w in range(2):
        inverse = np.divide(1., bulk[w].astype(float), out=np.zeros(width), where=bulk[w] > 0)
        for i in range(count):
            columns = np.zeros((4, width))
            n = x[i, 4:7].astype(float)
            for c, v in enumerate(ids[i]):
                if v < 0:
                    continue
                if v < soft:
                    columns[c, 3*v:3*v+3] = x[i, c]*n
                else:
                    b = (v-soft)//3
                    point = x[i, 7+3*c:10+3*c].astype(float)
                    material = x[i, 19+3*c:22+3*c].astype(float)
                    if dofs == 6:
                        local = np.r_[n, np.cross(point-pose[w, b, :3], n)]
                    else:
                        map_to_world = np.kron(np.r_[1., material][None], np.eye(3))
                        local = n @ map_to_world @ basis[w, b].astype(float)
                    columns[c, 3*soft+dofs*b:3*soft+dofs*(b+1)] = x[i, c]*local
            expected[w, i] = columns.sum(axis=0)**2 @ inverse
            separate[w, i] = (columns**2).sum(axis=0) @ inverse
    np.testing.assert_allclose(out.numpy(), expected, atol=2e-7, rtol=6e-6)
    np.testing.assert_array_equal(out.numpy()[:, :2], 0)
    assert np.max(np.abs(expected-separate)) > .001, "Fixture must detect squaring corners before combining"
    print(f"PASS {dofs} DOFs: 192 rows, shared-column cancellation, mixed contacts, prescribed columns, current body basis")


def test_compliance_probe():
    for dofs in (0, 6, 12):
        check(dofs)
