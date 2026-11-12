"""Physical normal forms, saturated tangent and history transport contracts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import tilelang.language.common as T
from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.response import (
    projected_force, project_recovered_force, warmstart_force,
)
from check_normal_complementarity import reference
from vertex_lab.common.fields import Field
from vertex_lab.common.views import leading_slice
from vertex_lab.solver.data import IntegrationData
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.solver.vertex_kernels import VertexCompleteAlgo


@jit
def response_probe(count, form):
    @T.prim_func
    def main(X: T.Tensor((count, 16), "float32"),
             Y: T.Tensor((count, 10), "float32")):
        with T.Kernel(T.ceildiv(count, 32), threads=32) as block:
            for lane in T.Parallel(32):
                i = block * 32 + lane
                if i < count:
                    n = T.alloc_local((3,), "float32")
                    slip = T.alloc_local((3,), "float32")
                    lam = T.alloc_local((3,), "float32")
                    f = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        n[k] = X[i, k]
                        slip[k] = X[i, 3+k]
                        lam[k] = X[i, 6+k]
                    fn, ns, kt, kn = projected_force(
                        n, slip, lam, X[i, 9], X[i, 10], X[i, 11],
                        X[i, 12], f, form, X[i, 13],
                    )
                    Y[i, 3] = fn
                    Y[i, 4] = ns
                    Y[i, 5] = kt
                    Y[i, 6] = T.if_then_else(form != 0 or fn > 0, kn, 0.0)
                    for k in T.unroll(3):
                        Y[i, k] = f[k]
                        # Frozen response to a purely normal selected increment.
                        f[k] -= T.if_then_else(form != 0 or fn > 0, kn, 0.0) * X[i, 14] * n[k]
                    project_recovered_force(n, X[i, 12], f)
                    for k in T.unroll(3):
                        Y[i, 7+k] = f[k]
    return main


@jit
def history_probe(count, inplace):
    @T.prim_func
    def main(X: T.Tensor((count, 16), "float32"),
             Flags: T.Tensor((count, 3), "int32"),
             Y: T.Tensor((count, 5), "float32")):
        with T.Kernel(T.ceildiv(count, 32), threads=32) as block:
            for lane in T.Parallel(32):
                i = block * 32 + lane
                if i < count:
                    h = T.alloc_local((4,), "float32")
                    old = T.alloc_local((3,), "float32")
                    n = T.alloc_local((3,), "float32")
                    f = T.alloc_local((3,), "float32")
                    for k in T.unroll(4):
                        h[k] = X[i, k]
                    for k in T.unroll(3):
                        old[k] = X[i, 4+k]
                        n[k] = X[i, 7+k]
                    stiffness = warmstart_force(
                        h, old, n, Flags[i, 0] != 0, Flags[i, 1],
                        (X[i, 10], X[i, 11], X[i, 12], X[i, 13]),
                        h if inplace else f, Flags[i, 2] != 0,
                    )
                    for k in T.unroll(3):
                        Y[i, k] = h[k] if inplace else f[k]
                    Y[i, 3] = stiffness
                    Y[i, 4] = 0.0
    return main


def plane_owner(I, F, Table, State, Active, Depth, Multiplier):
    owner = VertexCompleteAlgo.__new__(VertexCompleteAlgo)
    owner.integration = IntegrationData(integers=I, scalars=F)
    owner.plane = PlaneStateData(table=Table, state=State, active=Active, depth=Depth)
    return owner


@jit
def plane_history_probe(count):
    @T.prim_func
    def main(I: T.Tensor((2, 65+count), "int32"),
             F: T.Tensor((2, 4*count), "float32"),
             Table: T.Tensor((2, 1, 22), "float32"),
             State: T.Tensor((1, count, 4, 2), "float32"),
             Active: T.Tensor((1, count, 2), "int32"),
             Depth: T.Tensor((1, count, 2), "float32"),
             Multiplier: T.Tensor((1, count, 2), "float32")):
        owner = plane_owner(I, F, Table, State, Active, Depth, Multiplier)
        with T.Kernel(T.ceildiv(count, 32), 2, threads=32) as (block, world):
            for lane in T.Parallel(32):
                v = block*32+lane
                if v < count:
                    position = T.alloc_local((3,), "float32")
                    live = T.alloc_local((1,), "int32")
                    for k in T.unroll(3):
                        position[k] = 0
                    owner.complete_plane(leading_slice(I, world), 1, position,
                                         v, world, live, None, None)
    return main


def cone(force, normal, friction):
    ln = normal @ force
    tangent = force - ln * normal
    ln = max(0., ln)
    return ln*normal + tangent*min(1., friction*ln/max(np.linalg.norm(tangent), 1e-30))


def check_responses():
    rng = np.random.default_rng(165)
    count = 260
    x = np.zeros((count, 16), "float32")
    normals = rng.normal(size=(count, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:4] = [0, 0, 1]
    x[:, :3] = normals
    x[:, 3:6] = rng.normal(size=(count, 3))*.003
    x[:, 6:9] = rng.normal(size=(count, 3))*2 + normals*3
    x[:, 9] = rng.uniform(-.02, .02, count)
    x[:, 10] = rng.uniform(0, .003, count)
    x[:, 11] = np.exp(rng.uniform(4, 9, count))
    x[:, 12] = rng.uniform(0, 1, count)
    x[:, 13] = np.exp(rng.uniform(-6, -2, count))
    x[:, 14] = rng.uniform(-.003, .003, count)
    # Zero history, separation, then closing: rows stay eligible for reevaluation.
    x[:4, 3:11] = 0
    x[:4, 9] = [-.001, .001, 0, -.001]
    x[3, 8] = 2
    x[4:8, 12] = 0
    # A negative affine intercept must retain the response that can recover compression.
    x[4, :15] = [0, 0, 1, 0, 0, 0, 0, 0, 1, -.0005, 0, 1000, .5, .025, -.002]
    x[5, :15] = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1000, .5, .025, -.002]
    x[:, 15] = rng.uniform(0, 10, count)
    x[:6, 15] = [0, 0, 0, 2, 1, 0]
    results = []
    for form in range(2):
        tensor = gpu.tensor(x)
        out = gpu.zeros((count, 10))
        response_probe(count, form)(tensor, out)
        actual = out.numpy()
        np.testing.assert_array_equal(tensor.numpy(), x)
        for i, row in enumerate(x.astype(float)):
            n, slip, lam = row[:3], row[3:6], row[6:9]
            depth, offset, penalty, mu, compliance, step, normal_multiplier = row[9:]
            effective = depth if depth < 0 else depth-offset
            old_normal = n@lam
            if form == 0:
                fn, kn = max(0., old_normal+penalty*effective), penalty
            else:
                raw = reference(np.array([[-effective, max(old_normal,0), compliance]]), form == 2)[0]
                fn, kn = raw[0], raw[1]
            if form == 0 and fn == 0:
                kn = 0
            ns = n@slip
            tangent = lam-old_normal*n-penalty*(slip-ns*n)
            limit, length = mu*max(fn, 0.), np.linalg.norm(tangent)
            ratio = min(1., limit/max(length, 1e-30))
            kt = penalty*ratio if limit > 0 else 0
            force = fn*n+ratio*tangent
            expected = np.r_[force, fn, ns, kt, kn, cone(force-kn*step*n, n, mu)]
            np.testing.assert_allclose(actual[i], expected, atol=8e-4, rtol=3e-5)
            eigenvalues = np.linalg.eigvalsh(kt*np.eye(3)+(kn-kt)*np.outer(n, n))
            assert eigenvalues.min() >= -max(kn, kt)*2e-7-1e-8
        if form == 0:
            assert actual[0, 3] == 0 and actual[1, 3] > 0
            assert actual[0, 5] == actual[0, 6] == 0
        if form == 1:
            assert actual[5, 3] == 0 and actual[5, 6] > 0 and actual[5, 9] > 0
        results.append(actual)
        print(f"PASS form {form}: {count} rows, normal/tangent split, projection, zero curvature and reactivation")
    # New normal response is independent of the tangent penalty.
    other = x.copy()
    other[:, 11] *= 4
    for form in (1,):
        out = gpu.zeros((count, 10))
        response_probe(count, form)(gpu.tensor(other), out)
        np.testing.assert_array_equal(out.numpy()[:, [3, 6]], results[form][:, [3, 6]])
        prescribed = x.copy()
        prescribed[:, 13] = 0
        response_probe(count, form)(gpu.tensor(prescribed), out)
        np.testing.assert_array_equal(out.numpy()[:, [0, 1, 2, 3, 5, 6, 7, 8, 9]], 0)
    print("PASS tangent-penalty changes leave new normal force and response bitwise unchanged")


def check_history():
    rng = np.random.default_rng(166)
    count = 256
    x = np.zeros((count, 16), "float32")
    x[:, :3] = rng.normal(size=(count, 3))*3
    x[:, 3] = rng.uniform(0, 1e4, count)
    x[:, 4:7] = [0, 0, 1]
    normals = rng.normal(size=(count, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals[:8] = [0, 0, 1]
    x[:, 7:10] = normals
    x[:, 10:14] = [.5, .95, .99, 1000]
    x[:8, :3] = [2, 0, 3]
    x[:8, 3] = 2000
    x[8, :3] = [2, 0, 0]
    flags = rng.integers(0, 2, (count, 3), dtype=np.int32)
    flags[:8] = [(live, first, preserve) for live in (0, 1) for first in (0, 1) for preserve in (0, 1)]
    x[:, 14] = rng.uniform(0, 20, count)
    x[:8, 14] = 7
    expected = np.zeros((count, 5))
    for i, row in enumerate(x.astype(float)):
        h, old, n = row[:4], row[4:7], row[7:10]
        mu, alpha, gamma, initial = row[10:14]
        live, first, preserve = flags[i]
        expected[i, 3] = initial
        if live and old@n > .5:
            ln = max(0., h[:3]@old)
            t = h[:3]-ln*old
            t -= (t@n)*n
            t *= min(1., mu*ln/max(np.linalg.norm(t), 1e-30))
            decay = alpha*gamma if first and not(preserve and ln > 0) else 1.
            expected[i, :3] = decay*(ln*n+t)
            expected[i, 3] = max(initial, h[3]*(gamma if first else 1.))
    values = []
    for inplace in (False, True):
        tensor = gpu.tensor(x)
        out = gpu.zeros((count, 5))
        history_probe(count, inplace)(tensor, gpu.tensor(flags), out)
        values.append(out.numpy())
        np.testing.assert_array_equal(tensor.numpy(), x)
        np.testing.assert_allclose(values[-1], expected, atol=1e-3, rtol=2e-6)
    np.testing.assert_array_equal(*values)
    np.testing.assert_array_equal(values[0][4], values[0][5])
    np.testing.assert_allclose(values[0][6, :3], .95*.99*values[0][7, :3], atol=1e-6)
    assert values[0][6, 3] == values[0][7, 3]
    print("PASS 256 history cases: frame/outer, loaded/zero/new/invalid, common cone, unchanged tangent penalty, in-place/out-of-place equality")


def check_plane_entry():
    n = 8
    layout = np.zeros((2, 65+n), np.int32)
    layout[:, Field.particle_flags] = 65
    layout[:, Field.collision_thickness] = 3*n
    layout[:, 65:] = 1
    layout[1, Field.preserve_contact_force] = 1
    table = np.zeros((2, 1, 22), "float32")
    table[:, 0, [2, 6]] = 1
    table[:, 0, 3] = .002
    table[:, 0, 8] = .5
    table[:, 0, 10] = .95
    table[:, 0, 12:15] = [.99, 1000, .01]
    history = np.zeros((1, n, 4, 2), "float32")
    history[0, :, :, :] = np.array([1, 0, 3, 2000])[:, None]
    active = np.ones((1, n, 2), np.int32)
    active[:, -1] = 0
    state, depth = gpu.tensor(history), gpu.zeros((1, n, 2))
    multiplier = gpu.tensor(np.full((1, n, 2), 7, "float32"))
    plane_history_probe(n)(gpu.tensor(layout), gpu.zeros((2, 4*n)),
                           gpu.tensor(table), state, gpu.tensor(active), depth, multiplier)
    np.testing.assert_array_equal(multiplier.numpy(), 7)
    result = state.numpy()
    np.testing.assert_allclose(result[0, :-1, :3, 0], np.tile([.9405, 0, 2.8215], (n-1, 1)), atol=1e-6)
    np.testing.assert_allclose(result[0, :-1, :3, 1], np.tile([1, 0, 3], (n-1, 1)), atol=1e-6)
    np.testing.assert_array_equal(result[0, :-1, 3, :], 1980)
    np.testing.assert_array_equal(result[0, -1, :3, :], 0)
    np.testing.assert_array_equal(result[0, -1, 3, :], 1000)
    np.testing.assert_allclose(depth.numpy(), .002, atol=1e-8)
    from vertex_lab.model.scene import ContactSettings
    from dataclasses import asdict
    for decay in (False, True):
        settings = ContactSettings(force_decay=decay)
        settings.validate()
        assert ContactSettings(**asdict(settings)).force_decay is decay
        assert settings.packed() == ContactSettings().packed()
    print("PASS actual two-world plane frame entry: header selects force-only decay; new contacts, prior depth and penalty unchanged; configuration serializes")


def check_preparation_identity():
    from vertex_lab.common.prepare import InitializationAlgo
    from vertex_lab.model.scene import Model
    model = Model.mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]],
                       collision_thickness=.0005)
    preparation = InitializationAlgo()
    assert model.contact.normal_form == "fb" and not model.contact.force_decay
    model.contact.normal_form = "al"
    model.contact.force_decay = True
    old = preparation.identify(model, model.rest, .01, 1024)
    model.contact.force_decay = False
    new = preparation.identify(model, model.rest, .01, 1024)
    assert old != new, "Different force-history policies must not share input headers"
    model.contact.force_decay = True
    assert preparation.identify(model, model.rest, .01, 1024) == old
    for form in ("minmap", "fb"):
        model.contact.normal_form = form
        model.contact.validate()
        assert preparation.identify(model, model.rest, .01, 1024) != old
    model.contact.normal_form = "al"
    assert preparation.identify(model, model.rest, .01, 1024) == old
    print("PASS preparation identity distinguishes decay and normal forms, reuses identical settings")



def check_plane_recovery():
    import tilelang
    from vertex_lab.aot.declarations import Entry
    from vertex_lab.aot.backend import _compile_flags, _pass_configs
    from vertex_lab.contact.recovery import planes_program
    function, fields = Entry((0, False), 'jit', 'contact.recovery.planes_program', planes_program).lower()
    kernel = tilelang.compile(function, target='cuda', execution_backend='tvm_ffi',
                             compile_flags=_compile_flags, pass_configs=_pass_configs)
    n = 6
    header = np.zeros((1, 65), 'int32')
    header[0, Field.collision_thickness] = 3*n
    header[0, Field.contact_area_enabled] = 1
    header[0, Field.contact_area] = 4*n
    scalars = np.zeros((1, 5*n), 'float32')
    scalars[0, 4*n:] = [1, .2, 3, 1, 1, 1]
    points = np.zeros((1, n, 3), 'float32')
    points[0, :, 2] = [-.001, .002, -.002, 0, .004, -.001]
    direction = np.zeros((n, 3, 1), 'float32')
    direction[:, 0, 0] = .0001
    direction[:, 2, 0] = [.0002, -.0003, .0001, -.0001, 0, .001]
    table = np.zeros((1, 1, 22), 'float32')
    table[0, 0, 2] = 1
    table[0, 0, 8] = .5
    table[0, 0, 9] = .1
    state = np.zeros((1, n, 4, 1), 'float32')
    state[0, :, 0, 0], state[0, :, 2, 0], state[0, :, 3, 0] = .3, 7, 1000
    seed = np.array([0, 2, .1, 0, 0, 4], 'float32').reshape(1, n, 1)
    compliance = np.full((1, n, 1), .001, 'float32')
    data = {
        'integration.integers': header, 'integration.scalars': scalars,
        'integration.trial': points, 'assembly.displacement': direction,
        'plane.table': table, 'plane.state': state, 'plane.depth': np.zeros((1, n, 1), 'float32'),
        'plane.active': np.ones((1, n, 1), 'int32'), 'plane.compliance': compliance,
        'plane.tangent_compliance': np.full((1,n,2,1),.001,'float32'), 'plane.recovered': np.zeros((1, n, 3, 1), 'float32'),
    }
    args = {key: gpu.tensor(value) for key, value in data.items()}
    for form in (1, 2):
        header[0, Field.contact_normal_form] = form
        args['integration.integers'].copy_(header)
        kernel(*(args[name] for name in fields))
        actual = args['plane.recovered'].numpy()[0, :, :, 0]
        for i in range(n):
            gap, p, scale = float(points[0, i, 2]), float(state[0,i,2,0]), float(compliance[0, i, 0])*float(scalars[0, 4*n+i])
            row = reference(np.array([[gap, p, scale]]), form == 2)[0]
            fn, kn, w = row[0], row[1], row[3]
            tangent = min(.3, .5*max(fn, 0))
            kt = 1000*min(1., .5*max(fn, 0)/.3)
            if form == 2:
                from fb_reference import reference as physical
                F,K,*_=physical(np.array([gap,0.,0.]),np.full(3,scale),np.array([7.,0.,-.3]),.5)
                fn,kn,tangent,kt=F[0],K[0],-F[2],K[2]
            eta = .1 if fn > 0 and gap < 0 else 0.
            f = np.array([tangent-kt*float(direction[i, 0, 0]), 0,
                          fn-eta*gap-(kn+eta)*float(direction[i, 2, 0])])
            expected = cone(f, np.array([0, 0, 1]), .5)
            np.testing.assert_allclose(actual[i], expected, rtol=3e-5, atol=3e-5)
        np.testing.assert_array_equal(args['plane.state'].numpy(), state)
    print('PASS actual plane recovery: physical history, area compliance, saturated tangent, damping and selected displacement')


def check_native_runtime():
    from vertex_lab.model.scene import Model, ContactSettings
    from vertex_lab.solver.runtime import Simulation, SolverSettings
    for area in (0., .01):
        model=Model.mesh([[0,0,.0001],[.1,0,.0001],[0,.1,.0001]],[[0,1,2]],
                         planes=[(0,0,1,0)],contact=ContactSettings(normal_form='fb',force_decay=False,reference_area=area))
        # Reference-area contact retains its existing no-line-search boundary.
        sim=Simulation([model],dt=.01,sweeps=5,solver_options=SolverSettings(inner=10,linesearch=area == 0.))
        sim.graph=None
        solver=sim.solvers[0]
        assert not hasattr(solver.contact.history,'normal_multiplier')
        assert not hasattr(solver.plane.data,'normal_multiplier')
        sim.step()
        assert np.isfinite(sim.worlds[0].positions()).all()
        assert np.isfinite(solver.plane.data.state.numpy()).all()
        print('PASS native FB complete one-step wiring, area=',area)


if __name__ == "__main__":
    check_responses()
    check_history()
    check_plane_entry()
    check_plane_recovery()
    check_preparation_identity()
    check_native_runtime()
