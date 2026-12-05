"""Native contact Jacobian reduction against assembled generalized columns."""
import numpy as np
from cutlass import cute
import cuda.bindings.driver as cuda
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.aot.dispatch import programs


def reference(x,fb):
    g,f,s=x.T;y=s*f;r=np.hypot(g,y)
    if fb:
        a=np.zeros_like(g);b=s.copy();phi=np.zeros_like(g);live=r>0
        a[live]=1-g[live]/r[live];b[live]=s[live]*(1-y[live]/r[live]);phi[live]=r[live]-g[live]-y[live]
    else:
        active=g<=y;a=active.astype(float);b=s*~active;phi=-np.minimum(g,y)
    d=1.01*b+.01*a*a*s
    return np.c_[f+phi/d,a/d,phi,a,b,d]


def test_contact_compliance():

    from enjade.contact.contact_area import evaluate_mesh

    native = programs().contact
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
        "area_weight": gpu.tensor(area), "inputs": gpu.empty((1, cap, 20)), "predictor": gpu.zeros((1, 1, 1)),
        "compliance": gpu.empty((1, cap)), "tangent_compliance": gpu.empty((1,cap,2)),
    }
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.numeric_slots"].zero_()
        native.contact_area.evaluate_mesh(0, False)(
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")],
            None, None, None,
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("compliance", "history.data", "history.ids", "history.numeric_slots",
                           "history.rows", "history.state", "history.weights", "inputs", "predictor",
                           "integration.integers", "integration.status", "integration.trial", "tangent_compliance")],
            128,
            cuda.CUstream(gpu.current_stream().cuda_stream))
        actual = args["inputs"].numpy()[0]
        loaded = []
        for i in range(cap):
            np.testing.assert_array_equal(actual[i, :4].view("int32"), ids[0, :, i])
            np.testing.assert_array_equal(actual[i, 4:8], weights[0, :, i])
            force, kn = 0., 0.
            if area[0, i] > 0:
                depth = float(data[0, 15, i])-float(points[0, i, 2])
                gap = -depth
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
    from enjade.contact.recovery import mesh, planes

    direction = np.zeros((n, 3, 1), "float32")
    direction[:4, 2, 0] = [.0002, -.0001, .0001, 0]
    args["assembly.displacement"] = gpu.tensor(direction)
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args["integration.integers"].copy_(header)
        args["history.numeric_slots"].zero_()
        native.contact_area.evaluate_mesh(0, False)(
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")],
            None, None, None,
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("compliance", "history.data", "history.ids", "history.numeric_slots",
                           "history.rows", "history.state", "history.weights", "inputs", "predictor",
                           "integration.integers", "integration.status", "integration.trial", "tangent_compliance")],
            128,
            cuda.CUstream(gpu.current_stream().cuda_stream))
        frozen = args["inputs"].numpy().copy()
        native.recovery.mesh(0, False)(
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("integration.integers", "integration.trial", "assembly.displacement",
                           "integration.status", "history.rows", "history.state", "history.data",
                           "inputs", "predictor", "area_weight")],
            None, None, None, None, cuda.CUstream(gpu.current_stream().cuda_stream))
        recovered = args["inputs"].numpy()[0, :, 17:20]
        for i in range(cap):
            force, expected_p = 0., 0.
            if area[0, i] > 0:
                depth = float(data[0, 15, i])-float(points[0, i, 2])
                gap = -depth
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
    native.contact_area.evaluate_mesh(0, False)(
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("area_weight", "assembly_data.bulk_diagonal", "assembly_data.diagnostic")],
            None, None, None,
            *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
              for name in ("compliance", "history.data", "history.ids", "history.numeric_slots",
                           "history.rows", "history.state", "history.weights", "inputs", "predictor",
                           "integration.integers", "integration.status", "integration.trial", "tangent_compliance")],
            128,
            cuda.CUstream(gpu.current_stream().cuda_stream))
    np.testing.assert_array_equal(args["inputs"].numpy()[:,:,:17], frozen[:,:,:17])
    np.testing.assert_array_equal(args["history.state"].numpy(), state)
    args["first"] = 0
    print("PASS frame entry and outer read identical physical history, no mapping")

    expected_variants = {(0, False), (6, False), (6, True), (12, False), (12, True)}
    for factory, exported in ((mesh, native.recovery.mesh), (planes, native.recovery.planes)):
        assert set(factory.aot_choices) == expected_variants
        for variant in expected_variants:
            assert exported(*variant) is not None
    print("PASS all native recovery variants available")

    from enjade.contact.contact_area import evaluate_planes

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
    native.contact_area.evaluate_planes(0, False)(
        *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
          for name in ("assembly_data.bulk_diagonal", "assembly_data.diagnostic")],
        None, None, None,
        *[cute.runtime.from_dlpack(args[name]).mark_layout_dynamic(leading_dim=args[name].ndim-1)
          for name in ("integration.integers", "integration.trial", "plane_data.active",
                       "plane_data.compliance", "plane_data.state", "plane_data.table",
                       "plane_data.tangent_compliance")],
        cuda.CUstream(gpu.current_stream().cuda_stream))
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
    import inspect
    for factory, exported in ((evaluate_mesh, native.contact_area.evaluate_mesh),
                              (evaluate_planes, native.contact_area.evaluate_planes)):
        assert set(factory.aot_choices) == expected_variants
        assert not any("inverse" in name for name in inspect.signature(factory).parameters)
        for variant in expected_variants:
            assert exported(*variant) is not None
    print("PASS native plane compliance; all mesh/plane variants available with no inverse operand")
