"""Native contact Jacobian reduction against assembled generalized columns."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import tilelang.language.common as T
from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact_area import ContactAlgo
from vertex_lab.solver.data import IntegrationData, AssemblyData
from vertex_lab.model.rigid_data import RigidBodyStateData


def owner(I, Bulk, Pose, Basis):
    obj = ContactAlgo.__new__(ContactAlgo)
    obj.integration = IntegrationData(integers=I, trial=T.Tensor((2, 12, 3), "float32"))
    obj.assembly_data = AssemblyData(bulk_diagonal=Bulk)
    obj.body = RigidBodyStateData.__new__(RigidBodyStateData)
    obj.body.trial, obj.body.basis = Pose, Basis
    return obj


@jit
def probe(count, dofs):
    width = 36 if dofs == 0 else 18+2*dofs
    @T.prim_func
    def main(I: T.Tensor((2, 77), "int32"),
             Bulk: T.Tensor((2, width), "float32"),
             Pose: T.Tensor((2, 2, 7), "float32"),
             Basis: T.Tensor((2, 2, 12, 12), "float32"),
             IDs: T.Tensor((count, 4), "int32"),
             X: T.Tensor((count, 31), "float32"),
             Out: T.Tensor((2, count), "float32")):
        obj = owner(I, Bulk, Pose, Basis)
        with T.Kernel(T.ceildiv(count, 32), 2, threads=32) as (block, world):
            for lane in T.Parallel(32):
                row = block*32+lane
                if row < count:
                    ids = T.alloc_local((4,), "int32")
                    weights = T.alloc_local((4,), "float32")
                    normal = T.alloc_local((3,), "float32")
                    points = T.alloc_local((4, 3), "float32")
                    material = T.alloc_local((4, 3), "float32")
                    for c in T.unroll(4):
                        ids[c], weights[c] = IDs[row, c], X[row, c]
                        for k in T.unroll(3):
                            points[c, k] = X[row, 7+3*c+k]
                            material[c, k] = X[row, 19+3*c+k]
                    for k in T.unroll(3):
                        normal[k] = X[row, 4+k]
                    Out[world, row] = obj.normal_compliance(world, ids, weights, normal, points, material, dofs)
    return main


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
    probe(count, dofs)(*[gpu.tensor(a) for a in (layout, bulk, pose, basis, ids, x)], out)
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


if __name__ == "__main__":
    for dofs in (0, 6, 12):
        check(dofs)

    import tilelang
    from vertex_lab.aot.backend import _compile_flags, _pass_configs
    from vertex_lab.aot.declarations import Entry
    from vertex_lab.contact.contact_area import evaluate_mesh_program
    from check_normal_complementarity import reference

    entry = Entry((0, False), "jit", "contact.contact_area.evaluate_mesh_program", evaluate_mesh_program)
    function, fields = entry.lower()
    kernel = tilelang.compile(function, target="cuda", execution_backend="tvm_ffi",
                             compile_flags=_compile_flags, pass_configs=_pass_configs)
    n, cap = 8, 4
    header = np.zeros((1, 65), "int32")
    header[0, Field.contact_area_enabled] = 1
    points = np.zeros((1, n, 3), "float32")
    points[0, :4, 2] = [.005, .008, .0101, .007]
    ids = np.full((1, 4, cap), -1, "int32")
    ids[0, 0], ids[0, 1] = np.arange(4), np.arange(4)+4
    weights = np.zeros((1, 4, cap), "float32")
    weights[0, :2] = [[1], [-1]]
    state = np.zeros((1, cap, 8), "float32")
    state[0, :, 2] = [2, 0, 1, 4]
    state[0, :, 3] = 1000
    state[0, :, 6] = 1
    state[0, :, 7] = [1, .5, 1, 1]
    data = np.zeros((1, 16, cap), "float32")
    data[0, 12], data[0, 14], data[0, 15] = .5, .002, .01
    area = np.array([[.2, 3, 1, 0]], "float32")
    bulk = np.full((1, 3*n), 4000, "float32")
    args = {
        "first": 0,
        "integration.integers": gpu.tensor(header),
        "integration.trial": gpu.tensor(points),
        "integration.status": gpu.tensor(np.array([[0, cap, 0]], "int32")),
        "assembly_data.bulk_diagonal": gpu.tensor(bulk),
        "assembly_data.diagnostic": gpu.zeros((1, 3), dtype=gpu.int32),
        "history.ids": gpu.tensor(ids), "history.weights": gpu.tensor(weights),
        "history.rows": gpu.tensor(np.array([[3, 1, 0, 2]], "int32")),
        "history.state": gpu.tensor(state), "history.data": gpu.tensor(data),
        "history.numeric_slots": gpu.zeros((1, cap+1), dtype=gpu.int32),
        "area_weight": gpu.tensor(area), "inputs": gpu.empty((1, cap, 20)),
        "compliance": gpu.empty((1, cap)), "tangent_compliance": gpu.empty((1,cap,2)),
    }
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.numeric_slots"].zero_()
        kernel(*(args[name] for name in fields))
        actual = args["inputs"].numpy()[0]
        loaded = []
        for i in range(cap):
            np.testing.assert_array_equal(actual[i, :4].view("int32"), ids[0, :, i])
            np.testing.assert_array_equal(actual[i, 4:8], weights[0, :, i])
            force, kn = 0., 0.
            if area[0, i] > 0:
                depth = float(data[0, 15, i])-float(points[0, i, 2])
                gap = -(depth if depth < 0 else depth-float(data[0, 14, i]))
                seed = state[0, i, 2]
                row = reference(np.array([[gap, seed, float(area[0, i])*2/4000]]), form == 2)[0]
                force = row[0]*float(area[0, i])*float(state[0, i, 7])
                kn = row[1]*float(area[0, i])*float(state[0, i, 7])
            np.testing.assert_allclose(actual[i, 8:11], [0, 0, force], rtol=2e-5, atol=1e-5)
            np.testing.assert_allclose(actual[i, 16], kn, rtol=2e-5, atol=1e-5)
            np.testing.assert_array_equal(actual[i, 17:20], 0)
            if force != 0 or kn != 0:
                loaded.append(i)
        slots = args["history.numeric_slots"].numpy()[0]
        np.testing.assert_array_equal(np.sort(slots[:slots[-1]]), loaded)
        np.testing.assert_array_equal(args["history.state"].numpy(), state)
        np.testing.assert_array_equal(args["assembly_data.diagnostic"].numpy(), 0)
    print("PASS native mesh publication: physical area conversion, episode, frozen force/matrix, zero area, numerical slots and unchanged history")

    # Exercise the actual recovery entry, not a second copy of its scalar helper.
    from vertex_lab.contact.recovery import mesh_program, planes_program
    recover_function, recover_fields = Entry((0, False), "jit", "contact.recovery.mesh_program", mesh_program).lower()
    recover_kernel = tilelang.compile(recover_function, target="cuda", execution_backend="tvm_ffi",
                                     compile_flags=_compile_flags, pass_configs=_pass_configs)
    direction = np.zeros((n, 3, 1), "float32")
    direction[:4, 2, 0] = [.0002, -.0001, .0001, 0]
    args["assembly.displacement"] = gpu.tensor(direction)
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.numeric_slots"].zero_()
        kernel(*(args[name] for name in fields))
        frozen = args["inputs"].numpy().copy()
        recover_kernel(*(args[name] for name in recover_fields))
        recovered = args["inputs"].numpy()[0, :, 17:20]
        for i in range(cap):
            force, expected_p = 0., 0.
            if area[0, i] > 0:
                depth = float(data[0, 15, i])-float(points[0, i, 2])
                gap = -(depth if depth < 0 else depth-float(data[0, 14, i]))
                seed = state[0, i, 2]
                coefficients = reference(np.array([[gap, seed, float(area[0, i])*2/4000]]), form == 2)[0]
                force = max(0., float(frozen[0, i, 10])-float(frozen[0, i, 16])*float(direction[i, 2, 0]))/float(area[0, i])
                if coefficients[3] > 0:
                    expected_p = force/coefficients[3]
            np.testing.assert_allclose(recovered[i], [0, 0, force], rtol=3e-5, atol=2e-5)
        np.testing.assert_array_equal(args["history.state"].numpy(), state)
    print("PASS actual mesh recovery: selected increment, frozen derivative, physical-area force and unchanged physical history until completion")
    frozen = args["inputs"].numpy().copy()
    args["first"] = 1
    args["history.numeric_slots"].zero_()
    kernel(*(args[name] for name in fields))
    np.testing.assert_array_equal(args["inputs"].numpy()[:,:,:17], frozen[:,:,:17])
    np.testing.assert_array_equal(args["history.state"].numpy(), state)
    args["first"] = 0
    print("PASS frame entry and outer read identical physical history, no mapping")

    for dofs in (0, 6, 12):
        for analytic in ((False,) if dofs == 0 else (False, True)):
            for factory in (mesh_program, planes_program):
                Entry((dofs, analytic), "jit", factory.__name__, factory).lower()
    print("PASS all native recovery variants lower")

    from vertex_lab.contact.contact_area import evaluate_planes_program
    function, fields = Entry((0, False), "jit", "contact.contact_area.evaluate_planes_program", evaluate_planes_program).lower()
    kernel = tilelang.compile(function, target="cuda", execution_backend="tvm_ffi",
                             compile_flags=_compile_flags, pass_configs=_pass_configs)
    table = np.zeros((1, 2, 22), "float32")
    table[0, :, :3] = [[0, 0, 1], [.6, 0, .8]]
    active = np.ones((2, n, 1), "int32")
    active[0, 3] = 0
    args.update({
        "plane_data.table": gpu.tensor(table),
        "plane_data.active": gpu.tensor(active),
        "plane_data.compliance": gpu.empty((2, n, 1)),
        "plane_data.depth": gpu.zeros((2, n, 1)),
        "plane_data.state": gpu.zeros((2, n, 4, 1)),
        "plane_data.tangent_compliance": gpu.zeros((2,n,2,1)),
        "integration.scalars": gpu.zeros((1, 2*n)),
    })
    bulk[0, 0:3] = [1000, 2000, 3000]
    bulk[0, 3:6] = 0
    args["assembly_data.bulk_diagonal"].copy_(bulk)
    header[0, Field.contact_area_enabled] = 0
    header[0, Field.collision_thickness] = n
    args["integration.integers"].copy_(header)
    plane_state = np.zeros((2, n, 4, 1), 'float32')
    plane_state[:, :, :3, 0] = table[0, :, None, :3]*2
    args["plane_data.state"].copy_(plane_state)
    kernel(*(args[name] for name in fields))
    expected = np.zeros((2, n, 1))
    for p in range(2):
        for v in range(n):
            diag = bulk[0, 3*v:3*v+3].astype(float)
            expected[p, v, 0] = (np.divide(table[0, p, :3].astype(float)**2, diag,
                                          out=np.zeros(3), where=diag > 0).sum()
                                  if active[p, v, 0] else 0)
    np.testing.assert_allclose(args["plane_data.compliance"].numpy(), expected, rtol=2e-6, atol=1e-10)
    tangent_expected=np.zeros((2,n,2,1))
    for p in range(2):
        normal=table[0,p,:3].astype(float)
        axis=np.eye(3)[np.argmin(abs(normal))];t=np.cross(normal,axis);t/=np.linalg.norm(t)
        basis=np.array([t,np.cross(normal,t)])
        for v in range(n):
            diag=bulk[0,3*v:3*v+3].astype(float)
            if active[p,v,0]:tangent_expected[p,v,:,0]=np.divide(basis*basis,diag,out=np.zeros((2,3)),where=diag>0).sum(axis=1)
    np.testing.assert_allclose(args["plane_data.tangent_compliance"].numpy(),tangent_expected,rtol=2e-6,atol=1e-10)
    np.testing.assert_array_equal(args["plane_data.state"].numpy(), plane_state)
    print("PASS directional plane compliance; physical history unchanged")
    for dofs in (6, 12):
        for analytic in (False, True):
            for factory in (evaluate_mesh_program, evaluate_planes_program):
                function, fields = Entry((dofs, analytic), "jit", factory.__name__, factory).lower()
                assert not any("inverse" in name for name in fields)
    print("PASS native plane compliance; all mesh/plane 6D/ABD analytic variants lower with no inverse operand")
